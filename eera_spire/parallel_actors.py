"""High-Throughput Multi-Process & Multi-Threaded SpireHost Actor Pool.

Maximizes single-GPU game environment parallelism by:
  1. Partitioning ``num_envs`` (e.g. 16-48 real C# ``SpireHost`` processes per GPU VM) across
     ``num_actor_procs`` Python worker subprocesses (``spawn`` context, bypassing the GIL for
     ``build_eera_from_host_frame`` + ``encode_observation``).
  2. Stepping all ``SpireHost`` pipes inside each actor subprocess concurrently via a persistent
     ``ThreadPoolExecutor`` so C# game transitions execute simultaneously across all CPU cores.
  3. Splitting actor subprocesses into 2 Ping-Pong cohorts so Cohort A's C# simulation + Python
     feature encoding overlaps 100% with Cohort B's GPU inference.
  4. Reusing the exact same warm ``SpireHost`` pool for fast deterministic A10 panel evaluation
     (zero cold-JIT startup and zero duplicate RAM allocation).
  5. Automatic slot-level ``HostError`` / crash recovery so a transient single-host failure can
     never interrupt a multi-hour GPU training run.
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from eera_spire.builder_host import (
    ActionCycleGuard,
    build_eera_from_host_frame,
    character_ids,
    default_host_reset_flags,
    extract_v6_step_history_vec,
    make_host_process,
    seed_to_wire,
)
from eera_spire.effect_catalog import get_default_eera_catalog
from eera_spire.eval_panels import EvalEpisodeResult, EvalJob, summarize_eval_results
from eera_spire.macro_teacher import should_capture_macro_payload
from eera_spire.model import (
    V6_HIST_FEAT_DIM,
    V6_HIST_LEN,
    EERANetwork,
    EncodedObs,
    collate_encoded_observations,
    encode_observation,
)

from spire.host import HostError
from spire.proto import ResetCmd
from spire.rewards import Facts, frame_facts
from spire.schema import G, Result


@dataclass
class InitialSlotObs:
    characters: tuple[str, ...]
    seed: str
    n_seats: int
    encoded: EncodedObs
    facts: Facts
    macro_payload: bytes | None = None


@dataclass
class TrainSlotStepReply:
    crashed: bool
    episode_done: bool
    term_facts: Facts | None
    ep_stats: dict[str, Any] | None
    # State ready for the NEXT decision (either next step of same ep, or step 0 of replacement ep)
    next_characters: tuple[str, ...]
    next_seed: str
    next_n_seats: int
    next_encoded: EncodedObs
    next_facts: Facts
    next_macro_payload: bytes | None = None


def _actor_worker_main(
    conn: Connection,
    worker_id: int,
    n_local: int,
    host_dir: str | None,
    dotnet_bin: str | None,
    num_attr_buckets: int,
) -> None:
    """Persistent actor subprocess managing ``n_local`` real headless SpireHost processes."""
    cat = get_default_eera_catalog()
    flags = default_host_reset_flags()
    hosts = [
        make_host_process(
            host_dir=host_dir,
            dotnet_bin=dotnet_bin,
            name=f"actor{worker_id}_h{j}",
            processor_count=1,
        )
        for j in range(n_local)
    ]
    guards = [ActionCycleGuard() for _ in range(n_local)]
    cur_chars: list[tuple[str, ...]] = [("IRONCLAD",)] * n_local
    cur_seed: list[str] = ["000000000000"] * n_local
    cur_frame: list[Any] = [None] * n_local
    cur_obs: list[Any] = [None] * n_local
    cur_hist: list[np.ndarray] = [
        np.zeros((V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32) for _ in range(n_local)
    ]
    cur_decisions: list[int] = [0] * n_local
    cur_eval_job: list[EvalJob | None] = [None] * n_local

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, n_local))

    def _boot_train_episode(
        j: int,
        chars: tuple[str, ...],
        s_str: str,
        ascension: int,
        max_dec_per_seat: int,
    ) -> InitialSlotObs:
        cids = character_ids(chars, cat)
        cap = max_dec_per_seat * len(cids)
        cur_chars[j] = chars
        cur_seed[j] = s_str
        cur_decisions[j] = 0
        cur_hist[j].fill(0.0)
        cur_obs[j] = None
        guards[j].clear()

        attempt_seed = s_str
        for attempt in range(4):
            try:
                f0 = hosts[j].reset_with(
                    ResetCmd(
                        characters=cids,
                        ascension=ascension,
                        seed=seed_to_wire(attempt_seed),
                        flags=flags,
                        max_decisions=cap,
                    )
                )
                if not f0.is_terminal:
                    cur_frame[j] = f0
                    cur_seed[j] = attempt_seed
                    facts0 = frame_facts(f0)
                    allowed0 = guards[j].observe(f0)
                    obs0 = build_eera_from_host_frame(f0, cat, validate=False)
                    cur_obs[j] = obs0
                    enc0 = encode_observation(
                        obs0,
                        cat,
                        num_attr_buckets,
                        allowed_mask=allowed0,
                        v6_hist_seq=cur_hist[j].copy(),
                    )
                    mp0 = bytes(f0.payload)
                    return InitialSlotObs(
                        characters=chars,
                        seed=attempt_seed,
                        n_seats=len(cids),
                        encoded=enc0,
                        facts=facts0,
                        macro_payload=mp0,
                    )
            except (HostError, OSError):
                pass
            # Deterministic non-benchmark fallback perturbation only on rare bad reset
            attempt_seed = f"ZZ99{worker_id:02d}{j:02d}{attempt:04d}"[:12]

        raise RuntimeError(f"Actor {worker_id} slot {j} failed to reset SpireHost after 4 attempts.")

    def _step_train_slot(args_tuple: tuple[int, int, int, tuple[str, ...], str, int, int]) -> TrainSlotStepReply:
        j, a_idx, engine_row, rep_chars, rep_seed, ascension, max_dec_per_seat = args_tuple
        if cur_obs[j] is not None:
            prev_fl = int(cur_frame[j].gvals[G.TOTAL_FLOOR]) if cur_frame[j] is not None else 0
            h_vec = extract_v6_step_history_vec(cur_obs[j], a_idx, prev_fl)
            cur_hist[j][:-1] = cur_hist[j][1:]
            cur_hist[j][-1] = h_vec
        guards[j].record(a_idx)
        prev_chars = cur_chars[j]
        prev_seed = cur_seed[j]
        cur_decisions[j] += 1
        ep_decs = cur_decisions[j]

        try:
            f_next = hosts[j].step(engine_row)
        except (HostError, OSError):
            init_obs = _boot_train_episode(j, rep_chars, rep_seed, ascension, max_dec_per_seat)
            return TrainSlotStepReply(
                crashed=True,
                episode_done=True,
                term_facts=None,
                ep_stats=None,
                next_characters=init_obs.characters,
                next_seed=init_obs.seed,
                next_n_seats=init_obs.n_seats,
                next_encoded=init_obs.encoded,
                next_facts=init_obs.facts,
                next_macro_payload=init_obs.macro_payload,
            )

        if f_next.is_terminal:
            tfacts = frame_facts(f_next)
            is_win = int(f_next.result) == int(Result.WIN)
            stats = {
                "characters": prev_chars,
                "seed": prev_seed,
                "lineup": "+".join(prev_chars),
                "n_players": len(prev_chars),
                "win": int(is_win),
                "floor": int(f_next.gvals[G.TOTAL_FLOOR]),
                "combats": int(f_next.gvals[G.COMBATS_WON]),
                "elites": int(f_next.gvals[G.ELITES_WON]),
                "bosses": int(f_next.gvals[G.BOSSES_WON]),
                "decisions": ep_decs,
            }
            init_obs = _boot_train_episode(j, rep_chars, rep_seed, ascension, max_dec_per_seat)
            return TrainSlotStepReply(
                crashed=False,
                episode_done=True,
                term_facts=tfacts,
                ep_stats=stats,
                next_characters=init_obs.characters,
                next_seed=init_obs.seed,
                next_n_seats=init_obs.n_seats,
                next_encoded=init_obs.encoded,
                next_facts=init_obs.facts,
                next_macro_payload=init_obs.macro_payload,
            )

        cur_frame[j] = f_next
        nfacts = frame_facts(f_next)
        allowed = guards[j].observe(f_next)
        obs = build_eera_from_host_frame(f_next, cat, validate=False)
        cur_obs[j] = obs
        enc = encode_observation(
            obs,
            cat,
            num_attr_buckets,
            allowed_mask=allowed,
            v6_hist_seq=cur_hist[j].copy(),
        )
        mp_next = bytes(f_next.payload)
        return TrainSlotStepReply(
            crashed=False,
            episode_done=False,
            term_facts=None,
            ep_stats=None,
            next_characters=prev_chars,
            next_seed=prev_seed,
            next_n_seats=len(prev_chars),
            next_encoded=enc,
            next_facts=nfacts,
            next_macro_payload=mp_next,
        )

    def _reset_eval_slot(args_tuple: tuple[int, EvalJob | None, int]) -> tuple[bool, EncodedObs | None, dict[str, Any] | None]:
        j, jb, max_dec_per_seat = args_tuple
        guards[j].clear()
        cur_decisions[j] = 0
        cur_hist[j].fill(0.0)
        cur_obs[j] = None
        cur_eval_job[j] = jb
        if jb is None:
            cur_frame[j] = None
            return (False, None, None)

        cids = character_ids(jb.characters, cat)
        cap = max_dec_per_seat * len(cids)
        try:
            f0 = hosts[j].reset_with(
                ResetCmd(
                    characters=cids,
                    ascension=jb.ascension,
                    seed=seed_to_wire(jb.seed),
                    flags=flags,
                    max_decisions=cap,
                )
            )
        except (HostError, OSError):
            res = asdict(
                EvalEpisodeResult(
                    job_id=jb.job_id,
                    panel_name=jb.panel_name,
                    lineup="+".join(jb.characters),
                    n_players=len(jb.characters),
                    ascension=jb.ascension,
                    seed=jb.seed,
                    win=False,
                    result_code=int(Result.LOSS),
                    total_floor=1,
                    combats_won=0,
                    elites_won=0,
                    bosses_won=0,
                    decisions=0,
                    pwin_init=0.0,
                )
            )
            cur_eval_job[j] = None
            return (True, None, res)

        if f0.is_terminal:
            res = asdict(
                EvalEpisodeResult(
                    job_id=jb.job_id,
                    panel_name=jb.panel_name,
                    lineup="+".join(jb.characters),
                    n_players=len(jb.characters),
                    ascension=jb.ascension,
                    seed=jb.seed,
                    win=(int(f0.result) == int(Result.WIN)),
                    result_code=int(f0.result),
                    total_floor=int(f0.gvals[G.TOTAL_FLOOR]),
                    combats_won=int(f0.gvals[G.COMBATS_WON]),
                    elites_won=int(f0.gvals[G.ELITES_WON]),
                    bosses_won=int(f0.gvals[G.BOSSES_WON]),
                    decisions=0,
                    pwin_init=0.0,
                )
            )
            cur_eval_job[j] = None
            return (True, None, res)

        cur_frame[j] = f0
        allowed0 = guards[j].observe(f0)
        obs0 = build_eera_from_host_frame(f0, cat, validate=False)
        cur_obs[j] = obs0
        enc0 = encode_observation(
            obs0,
            cat,
            num_attr_buckets,
            allowed_mask=allowed0,
            v6_hist_seq=cur_hist[j].copy(),
        )
        return (False, enc0, None)

    def _step_eval_slot(
        args_tuple: tuple[int, int, int, EvalJob | None, int],
    ) -> tuple[bool, EncodedObs | None, dict[str, Any] | None, bool]:
        """Step active eval slot ``j``; if terminal and ``next_jb`` is provided, immediately boot ``next_jb``."""
        j, a_idx, engine_row, next_jb, max_dec_per_seat = args_tuple
        jb = cur_eval_job[j]
        assert jb is not None
        if cur_obs[j] is not None:
            prev_fl = int(cur_frame[j].gvals[G.TOTAL_FLOOR]) if cur_frame[j] is not None else 0
            h_vec = extract_v6_step_history_vec(cur_obs[j], a_idx, prev_fl)
            cur_hist[j][:-1] = cur_hist[j][1:]
            cur_hist[j][-1] = h_vec
        guards[j].record(a_idx)
        cur_decisions[j] += 1

        try:
            f_next = hosts[j].step(engine_row)
        except (HostError, OSError):
            prev_f = cur_frame[j]
            done_res = asdict(
                EvalEpisodeResult(
                    job_id=jb.job_id,
                    panel_name=jb.panel_name,
                    lineup="+".join(jb.characters),
                    n_players=len(jb.characters),
                    ascension=jb.ascension,
                    seed=jb.seed,
                    win=False,
                    result_code=int(Result.LOSS),
                    total_floor=max(1, int(prev_f.gvals[G.TOTAL_FLOOR])) if prev_f is not None else 1,
                    combats_won=int(prev_f.gvals[G.COMBATS_WON]) if prev_f is not None else 0,
                    elites_won=int(prev_f.gvals[G.ELITES_WON]) if prev_f is not None else 0,
                    bosses_won=int(prev_f.gvals[G.BOSSES_WON]) if prev_f is not None else 0,
                    decisions=cur_decisions[j],
                    pwin_init=0.0,
                )
            )
            if next_jb is not None:
                imm_done, next_enc, imm_res = _reset_eval_slot((j, next_jb, max_dec_per_seat))
                if imm_done and imm_res is not None:
                    # Extremely rare immediate terminal on step 0: caller handles list
                    return (True, None, {"primary": done_res, "extra": imm_res}, False)
                return (True, next_enc, done_res, True)
            cur_eval_job[j] = None
            cur_frame[j] = None
            cur_obs[j] = None
            return (True, None, done_res, False)

        if f_next.is_terminal:
            done_res = asdict(
                EvalEpisodeResult(
                    job_id=jb.job_id,
                    panel_name=jb.panel_name,
                    lineup="+".join(jb.characters),
                    n_players=len(jb.characters),
                    ascension=jb.ascension,
                    seed=jb.seed,
                    win=(int(f_next.result) == int(Result.WIN)),
                    result_code=int(f_next.result),
                    total_floor=int(f_next.gvals[G.TOTAL_FLOOR]),
                    combats_won=int(f_next.gvals[G.COMBATS_WON]),
                    elites_won=int(f_next.gvals[G.ELITES_WON]),
                    bosses_won=int(f_next.gvals[G.BOSSES_WON]),
                    decisions=cur_decisions[j],
                    pwin_init=0.0,
                )
            )
            if next_jb is not None:
                imm_done, next_enc, imm_res = _reset_eval_slot((j, next_jb, max_dec_per_seat))
                if imm_done and imm_res is not None:
                    return (True, None, {"primary": done_res, "extra": imm_res}, False)
                return (True, next_enc, done_res, True)
            cur_eval_job[j] = None
            cur_frame[j] = None
            cur_obs[j] = None
            return (True, None, done_res, False)

        cur_frame[j] = f_next
        allowed = guards[j].observe(f_next)
        obs = build_eera_from_host_frame(f_next, cat, validate=False)
        cur_obs[j] = obs
        enc = encode_observation(
            obs,
            cat,
            num_attr_buckets,
            allowed_mask=allowed,
            v6_hist_seq=cur_hist[j].copy(),
        )
        return (False, enc, None, True)

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "CLOSE":
                conn.send(("OK", None))
                break
            elif cmd == "RESET_TRAIN":
                # payload: list of (chars, seed_str, ascension, max_dec_per_seat) of len n_local
                tasks = [
                    (j, payload[j][0], payload[j][1], payload[j][2], payload[j][3])
                    for j in range(n_local)
                ]
                out = list(pool.map(lambda t: _boot_train_episode(*t), tasks))
                conn.send(("OK", out))
            elif cmd == "STEP_TRAIN":
                # payload: list of (j, a_idx, engine_row, rep_chars, rep_seed, ascension, max_dec_per_seat)
                out = list(pool.map(_step_train_slot, payload))
                conn.send(("OK", out))
            elif cmd == "RESET_EVAL":
                # payload: list of (j, EvalJob | None, max_dec_per_seat)
                out = list(pool.map(_reset_eval_slot, payload))
                conn.send(("OK", out))
            elif cmd == "STEP_EVAL":
                # payload: list of (j, a_idx, engine_row, next_jb, max_dec_per_seat) for active slots only
                out = list(pool.map(_step_eval_slot, payload))
                conn.send(("OK", out))
            else:
                raise ValueError(f"Unknown actor RPC command: {cmd!r}")
    finally:
        pool.shutdown(wait=True)
        for h in hosts:
            try:
                h.close()
            except Exception:
                pass
        conn.close()


class ParallelHostActorPool:
    """Manages ``num_envs`` parallel SpireHosts across ``num_actor_procs`` spawned worker processes."""

    def __init__(
        self,
        num_envs: int,
        *,
        num_actor_procs: int | None = None,
        host_dir: str | Path | None = None,
        dotnet_bin: str | Path | None = None,
        num_attr_buckets: int = 16384,
    ) -> None:
        self.num_envs = max(1, int(num_envs))
        if num_actor_procs is None:
            if self.num_envs <= 4:
                n_procs = 1
            else:
                import os

                cores = max(2, os.cpu_count() or 2)
                n_procs = min(cores, max(2, self.num_envs // 6))
        else:
            n_procs = max(1, min(int(num_actor_procs), self.num_envs))

        # Ensure balanced slot slicing across actor processes
        self.num_actor_procs = n_procs
        self.slot_ranges: list[tuple[int, int]] = []
        base = self.num_envs // n_procs
        rem = self.num_envs % n_procs
        cur = 0
        for w in range(n_procs):
            cnt = base + (1 if w < rem else 0)
            self.slot_ranges.append((cur, cur + cnt))
            cur += cnt

        # Split actor processes into 2 Ping-Pong cohorts when >= 2 actor processes exist
        if n_procs >= 2:
            mid = n_procs // 2
            self.cohorts: list[list[int]] = [list(range(0, mid)), list(range(mid, n_procs))]
        else:
            self.cohorts = [[0]]

        import os
        import sys

        main_mod = sys.modules.get("__main__")
        main_file = getattr(main_mod, "__file__", None) if main_mod is not None else None
        if main_mod is not None and main_file is not None and not os.path.isfile(str(main_file)):
            try:
                delattr(main_mod, "__file__")
            except Exception:
                pass

        ctx = mp.get_context("spawn")
        self.conns: list[Connection] = []
        self.procs: list[mp.Process] = []
        hdir_str = str(host_dir) if host_dir is not None else None
        dbin_str = str(dotnet_bin) if dotnet_bin is not None else None

        for w, (s0, s1) in enumerate(self.slot_ranges):
            parent_conn, child_conn = ctx.Pipe(duplex=True)
            p = ctx.Process(
                target=_actor_worker_main,
                args=(child_conn, w, s1 - s0, hdir_str, dbin_str, num_attr_buckets),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self.conns.append(parent_conn)
            self.procs.append(p)

    def reset_train_all(
        self,
        specs: Sequence[tuple[tuple[str, ...], str, int, int]],
    ) -> list[InitialSlotObs]:
        """Reset all ``num_envs`` slots in parallel across all actor subprocesses."""
        assert len(specs) == self.num_envs
        for w, (s0, s1) in enumerate(self.slot_ranges):
            self.conns[w].send(("RESET_TRAIN", list(specs[s0:s1])))
        results: list[InitialSlotObs] = []
        for w in range(self.num_actor_procs):
            status, out = self.conns[w].recv()
            if status != "OK":
                raise RuntimeError(f"Actor {w} RESET_TRAIN failed: {status}")
            results.extend(out)
        return results

    def send_cohort_step(
        self,
        cohort_idx: int,
        per_worker_payloads: dict[int, list[tuple[int, int, int, tuple[str, ...], str, int, int]]],
    ) -> None:
        for w in self.cohorts[cohort_idx]:
            self.conns[w].send(("STEP_TRAIN", per_worker_payloads[w]))

    def recv_cohort_step(self, cohort_idx: int) -> dict[int, list[TrainSlotStepReply]]:
        replies: dict[int, list[TrainSlotStepReply]] = {}
        for w in self.cohorts[cohort_idx]:
            status, out = self.conns[w].recv()
            if status != "OK":
                raise RuntimeError(f"Actor {w} STEP_TRAIN failed: {status}")
            replies[w] = out
        return replies

    @torch.no_grad()
    def evaluate_jobs(
        self,
        net: EERANetwork,
        jobs: Sequence[EvalJob],
        *,
        device: torch.device | str = "cpu",
        temperature: float = 0.0,
        max_decisions_per_seat: int = 2200,
    ) -> dict[str, Any]:
        """Evaluate ``jobs`` across all ``num_envs`` warm SpireHosts in parallel subprocesses."""
        import time

        if not jobs:
            return {"total": 0, "wins": 0, "win_rate": 0.0, "panels": {}, "episodes": []}

        dev = torch.device(device)
        was_training = net.training
        net.eval()
        use_amp = dev.type == "cuda"
        has_native_bf16 = (
            use_amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8
        )
        amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16

        t0 = time.time()
        job_queue = list(jobs)
        q_cursor = 0

        active_enc: list[EncodedObs | None] = [None] * self.num_envs
        active_pwin0: list[float] = [-1.0] * self.num_envs
        active_job_id: list[str | None] = [None] * self.num_envs
        pwin_by_job: dict[str, float] = {}
        results: list[EvalEpisodeResult] = []

        def _pop_next_job() -> EvalJob | None:
            nonlocal q_cursor
            if q_cursor >= len(job_queue):
                return None
            jb = job_queue[q_cursor]
            q_cursor += 1
            return jb

        def _ingest_result_dict(rd: dict[str, Any]) -> None:
            if "primary" in rd and "extra" in rd:
                _ingest_result_dict(rd["primary"])
                _ingest_result_dict(rd["extra"])
                return
            jid = rd["job_id"]
            rd_copy = dict(rd)
            if jid in pwin_by_job:
                rd_copy["pwin_init"] = pwin_by_job[jid]
            results.append(EvalEpisodeResult(**rd_copy))
            if len(results) % 50 == 0 or len(results) == len(job_queue):
                print(
                    f"  [WarmPool Eval] {len(results)}/{len(job_queue)} episodes in {time.time()-t0:.1f}s "
                    f"(mean_floor={np.mean([r.total_floor for r in results]):.2f}, "
                    f"mean_decisions={np.mean([r.decisions for r in results]):.1f})",
                    flush=True,
                )

        try:
            # 1. Assign initial wave across all warm slots
            for w, (s0, s1) in enumerate(self.slot_ranges):
                payload = []
                for g_slot in range(s0, s1):
                    jb = _pop_next_job()
                    active_job_id[g_slot] = jb.job_id if jb is not None else None
                    active_pwin0[g_slot] = -1.0
                    payload.append((g_slot - s0, jb, max_decisions_per_seat))
                self.conns[w].send(("RESET_EVAL", payload))

            for w, (s0, s1) in enumerate(self.slot_ranges):
                status, out = self.conns[w].recv()
                if status != "OK":
                    raise RuntimeError(f"Actor {w} RESET_EVAL failed")
                for local_j, (imm_done, enc0, res_d) in enumerate(out):
                    g_slot = s0 + local_j
                    if imm_done and res_d is not None:
                        _ingest_result_dict(res_d)
                        active_enc[g_slot] = None
                        active_job_id[g_slot] = None
                    else:
                        active_enc[g_slot] = enc0

            # 2. Batched GPU inference + parallel multi-process host stepping
            while any(e is not None for e in active_enc):
                ready_slots: list[int] = []
                enc_batch: list[EncodedObs] = []
                for g_slot in range(self.num_envs):
                    e = active_enc[g_slot]
                    if e is not None:
                        ready_slots.append(g_slot)
                        enc_batch.append(e)

                batch_t = collate_encoded_observations(enc_batch, device=dev)
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                    out = net(batch_t)

                logits_np = out.action_logits.float().cpu().numpy()
                pwin_np = torch.sigmoid(out.pwin_logit.float()).cpu().numpy()

                per_worker_cmds: dict[int, list[tuple[int, int, int, EvalJob | None, int]]] = {
                    w: [] for w in range(self.num_actor_procs)
                }
                pending_next_job: dict[int, EvalJob | None] = {}

                # Map global slot -> worker id
                slot_to_w: list[tuple[int, int]] = [(-1, -1)] * self.num_envs
                for w, (s0, s1) in enumerate(self.slot_ranges):
                    for g_s in range(s0, s1):
                        slot_to_w[g_s] = (w, g_s - s0)

                for b_i, g_slot in enumerate(ready_slots):
                    enc_cur = active_enc[g_slot]
                    assert enc_cur is not None
                    n_a = len(enc_cur.act_rows)
                    row_logits = logits_np[b_i, :n_a]
                    jid = active_job_id[g_slot]
                    if jid is not None and active_pwin0[g_slot] < 0.0:
                        pw = float(pwin_np[b_i])
                        active_pwin0[g_slot] = pw
                        pwin_by_job[jid] = pw

                    if temperature <= 1e-6:
                        chosen_idx = int(np.argmax(row_logits))
                    else:
                        scaled = (row_logits - np.max(row_logits)) / temperature
                        probs = np.exp(scaled)
                        probs /= probs.sum()
                        chosen_idx = int(np.random.choice(n_a, p=probs))

                    engine_row = int(enc_cur.act_rows[chosen_idx])
                    # Pre-pop replacement job only when queue still has jobs? Wait: we only pop a
                    # replacement job if the episode ACTUALLY terminates! Otherwise we would over-pop!
                    w_id, local_j = slot_to_w[g_slot]
                    per_worker_cmds[w_id].append((local_j, chosen_idx, engine_row, None, max_decisions_per_seat))
                    pending_next_job[g_slot] = None

                active_workers = [w for w, cmds in per_worker_cmds.items() if cmds]
                for w in active_workers:
                    self.conns[w].send(("STEP_EVAL", per_worker_cmds[w]))

                newly_freed_by_worker: dict[int, list[tuple[int, EvalJob | None, int]]] = {}
                for w in active_workers:
                    status, w_out = self.conns[w].recv()
                    if status != "OK":
                        raise RuntimeError(f"Actor {w} STEP_EVAL failed")
                    s0, _ = self.slot_ranges[w]
                    for cmd_tuple, (is_done, next_enc, res_d, _still_active) in zip(per_worker_cmds[w], w_out):
                        local_j = cmd_tuple[0]
                        g_slot = s0 + local_j
                        if is_done:
                            if res_d is not None:
                                _ingest_result_dict(res_d)
                            next_jb = _pop_next_job()
                            if next_jb is not None:
                                active_job_id[g_slot] = next_jb.job_id
                                active_pwin0[g_slot] = -1.0
                                newly_freed_by_worker.setdefault(w, []).append(
                                    (local_j, next_jb, max_decisions_per_seat)
                                )
                                active_enc[g_slot] = None
                            else:
                                active_enc[g_slot] = None
                                active_job_id[g_slot] = None
                        else:
                            active_enc[g_slot] = next_enc

                # Immediately boot newly assigned jobs in parallel across freed slots
                if newly_freed_by_worker:
                    for w, r_cmds in newly_freed_by_worker.items():
                        self.conns[w].send(("RESET_EVAL", r_cmds))
                    for w, r_cmds in newly_freed_by_worker.items():
                        status, r_out = self.conns[w].recv()
                        if status != "OK":
                            raise RuntimeError(f"Actor {w} RESET_EVAL refill failed")
                        s0, _ = self.slot_ranges[w]
                        for (local_j, _, _), (imm_done, enc0, res_d) in zip(r_cmds, r_out):
                            g_slot = s0 + local_j
                            if imm_done and res_d is not None:
                                _ingest_result_dict(res_d)
                                active_enc[g_slot] = None
                                active_job_id[g_slot] = None
                            else:
                                active_enc[g_slot] = enc0
        finally:
            if was_training:
                net.train()

        results.sort(key=lambda r: r.job_id)
        return summarize_eval_results(results, elapsed_sec=max(1e-6, time.time() - t0))

    def close(self) -> None:
        for w, c in enumerate(self.conns):
            try:
                c.send(("CLOSE", None))
                c.recv()
            except Exception:
                pass
            try:
                c.close()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.join(timeout=3.0)
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
        self.conns.clear()
        self.procs.clear()
