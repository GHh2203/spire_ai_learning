"""Official Ascension 10 (A10) Benchmark Panel Loader, Seed Blacklist & Batched Evaluator.

Enforces strict physical seed isolation across all 18 official A10 1P panels
(6 characters x {dev1000, blind1000, dread1000} = 18,000 seeds) plus the official
2P/3P/4P Co-op A10 splits (``training_project/configs/coop_234p_a10_splits.json``),
and evaluates any ``EERANetwork`` checkpoint deterministically (greedy argmax) on
real headless ``SpireHost`` workers.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from eera_spire.builder_host import (
    PLAYABLE_CHARACTERS,
    ActionCycleGuard,
    build_eera_from_host_frame,
    canonical_seed,
    character_ids,
    default_host_reset_flags,
    extract_v6_step_history_vec,
    make_host_process,
    seed_to_wire,
)
from eera_spire.effect_catalog import EERACatalog, get_default_eera_catalog
from eera_spire.model import (
    V6_HIST_FEAT_DIM,
    V6_HIST_LEN,
    EERAModelConfig,
    EERANetwork,
    align_state_dict_to_network,
    collate_encoded_observations,
    encode_observation,
)

from spire.proto import ResetCmd
from spire.schema import G, Result


REPO_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_PANELS_DIR = REPO_ROOT / "training_project" / "spirenet" / "eval" / "panels"
COOP_SPLITS_PATH = REPO_ROOT / "training_project" / "configs" / "coop_234p_a10_splits.json"


@dataclass(frozen=True)
class EvalJob:
    """Single deterministic evaluation episode specification."""

    job_id: str
    characters: tuple[str, ...]
    seed: str
    ascension: int = 10
    panel_name: str = ""


@dataclass
class EvalEpisodeResult:
    job_id: str
    panel_name: str
    lineup: str
    n_players: int
    ascension: int
    seed: str
    win: bool
    result_code: int
    total_floor: int
    combats_won: int
    elites_won: int
    bosses_won: int
    decisions: int
    pwin_init: float


def wilson_interval(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Two-sided 95% Wilson score confidence interval for binomial win rate."""
    if total <= 0:
        return (0.0, 0.0)
    p = wins / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))
    return (max(0.0, center - half), min(1.0, center + half))


def load_all_benchmark_seeds(
    panels_dir: Path = OFFICIAL_PANELS_DIR,
    coop_splits_path: Path = COOP_SPLITS_PATH,
) -> frozenset[str]:
    """Load every official benchmark seed (dev + blind + dread + coop) for physical isolation."""
    blacklist: set[str] = set()
    if panels_dir.is_dir():
        for p in sorted(panels_dir.glob("*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            for s in data.get("seeds", ()):
                blacklist.add(canonical_seed(str(s)))
    if coop_splits_path.is_file():
        cdata = json.loads(coop_splits_path.read_text(encoding="utf-8"))
        for split_entries in (cdata.get("splits") or {}).values():
            for row in split_entries:
                if "seed" in row:
                    blacklist.add(canonical_seed(str(row["seed"])))
    return frozenset(blacklist)


def load_official_1p_a10_jobs(
    split: str = "dev1000",
    characters: Sequence[str] = PLAYABLE_CHARACTERS,
    limit_per_character: int | None = None,
    panels_dir: Path = OFFICIAL_PANELS_DIR,
) -> list[EvalJob]:
    """Load official ``<CHAR>-a10-<split>.json`` jobs across all 6 characters."""
    jobs: list[EvalJob] = []
    for ch in characters:
        cname = ch.upper()
        pfile = panels_dir / f"{cname}-a10-{split}.json"
        if not pfile.is_file():
            raise FileNotFoundError(f"Official A10 panel not found: {pfile}")
        pdata = json.loads(pfile.read_text(encoding="utf-8"))
        seeds = [canonical_seed(s) for s in pdata["seeds"]]
        if limit_per_character is not None:
            seeds = seeds[:limit_per_character]
        for idx, s in enumerate(seeds):
            jobs.append(
                EvalJob(
                    job_id=f"{cname}_{split}_{idx:04d}",
                    characters=(cname,),
                    seed=s,
                    ascension=10,
                    panel_name=f"{cname}-a10-{split}",
                )
            )
    return jobs


def load_official_coop_a10_jobs(
    split: str = "val",
    limit: int | None = None,
    include_fool_teams: bool = True,
    coop_splits_path: Path = COOP_SPLITS_PATH,
    panels_dir: Path = OFFICIAL_PANELS_DIR,
) -> list[EvalJob]:
    """Load 2P/3P/4P A10 Co-op benchmark jobs (plus deterministic FOOL Co-op pairings)."""
    jobs: list[EvalJob] = []
    if coop_splits_path.is_file():
        cdata = json.loads(coop_splits_path.read_text(encoding="utf-8"))
        rows = list((cdata.get("splits") or {}).get(split, ()))
        if limit is not None:
            rows = rows[:limit]
        for row in rows:
            chars = tuple(str(c).upper() for c in row["characters"])
            jobs.append(
                EvalJob(
                    job_id=str(row["id"]),
                    characters=chars,
                    seed=canonical_seed(str(row["seed"])),
                    ascension=int(row.get("ascension", 10)),
                    panel_name=f"COOP-{len(chars)}P-a10-{split}",
                )
            )

    if include_fool_teams:
        fool_panel_split = "dev1000" if split == "val" else "blind1000"
        fool_panel = panels_dir / f"FOOL-a10-{fool_panel_split}.json"
        if fool_panel.is_file():
            fseeds = [canonical_seed(s) for s in json.loads(fool_panel.read_text(encoding="utf-8"))["seeds"]]
            fool_lineups = [
                ("IRONCLAD", "FOOL"),
                ("SILENT", "DEFECT", "FOOL"),
                ("IRONCLAD", "REGENT", "NECROBINDER", "FOOL"),
            ]
            n_each = min(len(fseeds) // 3, (limit // 3) if limit else 16)
            n_each = max(1, n_each) if (limit is None or limit >= 3) else 0
            cursor = 0
            for lu in fool_lineups:
                for k in range(n_each):
                    s = fseeds[cursor]
                    cursor += 1
                    jobs.append(
                        EvalJob(
                            job_id=f"coop_fool_{len(lu)}p_{k:03d}",
                            characters=lu,
                            seed=s,
                            ascension=10,
                            panel_name=f"COOP-{len(lu)}P-a10-{split}",
                        )
                    )
    return jobs


@torch.no_grad()
def evaluate_jobs_on_hosts(
    net: EERANetwork,
    jobs: Sequence[EvalJob],
    *,
    device: torch.device | str = "cpu",
    num_envs: int = 4,
    temperature: float = 0.0,
    max_decisions_per_seat: int = 2200,
    host_dir: str | Path | None = None,
    dotnet_bin: str | Path | None = None,
    catalog: EERACatalog | None = None,
    external_hosts: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic (or temperature-scaled) evaluation of ``jobs`` across parallel SpireHosts."""
    import concurrent.futures
    import threading
    from spire.host import HostError

    if not jobs:
        return {"total": 0, "wins": 0, "win_rate": 0.0, "panels": {}, "episodes": []}

    cat = catalog or get_default_eera_catalog()
    dev = torch.device(device)
    was_training = net.training
    net.eval()

    flags = default_host_reset_flags()
    use_amp = dev.type == "cuda"
    has_native_bf16 = (
        use_amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8
    )
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16

    owns_hosts = external_hosts is None
    if external_hosts is not None:
        n_workers = max(1, min(len(external_hosts), int(num_envs), len(jobs)))
        hosts = list(external_hosts[:n_workers])
    else:
        n_workers = max(1, min(int(num_envs), len(jobs)))
        hosts = [
            make_host_process(host_dir=host_dir, dotnet_bin=dotnet_bin, name=f"eval_host_{i}", processor_count=1)
            for i in range(n_workers)
        ]

    results: list[EvalEpisodeResult] = []
    job_queue = list(jobs)
    q_cursor = 0
    q_lock = threading.Lock()

    active_job: list[EvalJob | None] = [None] * n_workers
    active_frame: list[Any] = [None] * n_workers
    active_obs: list[Any] = [None] * n_workers
    active_hist: list[np.ndarray] = [
        np.zeros((V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32) for _ in range(n_workers)
    ]
    active_steps: list[int] = [0] * n_workers
    active_pwin0: list[float] = [0.0] * n_workers
    guards = [ActionCycleGuard() for _ in range(n_workers)]

    t0 = time.time()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=n_workers)
    try:
        def _pop_job() -> EvalJob | None:
            nonlocal q_cursor
            with q_lock:
                if q_cursor >= len(job_queue):
                    return None
                jb = job_queue[q_cursor]
                q_cursor += 1
                return jb

        def _record_result(res: EvalEpisodeResult) -> None:
            with q_lock:
                results.append(res)
                n_done = len(results)
                if n_done % 50 == 0 or n_done == len(job_queue):
                    print(
                        f"  [Eval Progress] {n_done}/{len(job_queue)} episodes in {time.time()-t0:.1f}s "
                        f"(mean_floor={np.mean([r.total_floor for r in results]):.2f}, "
                        f"mean_decisions={np.mean([r.decisions for r in results]):.1f})",
                        flush=True,
                    )

        def _assign_next(slot: int) -> None:
            guards[slot].clear()
            active_hist[slot].fill(0.0)
            active_obs[slot] = None
            while True:
                jb = _pop_job()
                if jb is None:
                    active_job[slot] = None
                    active_frame[slot] = None
                    active_obs[slot] = None
                    return
                cids = character_ids(jb.characters, cat)
                wseed = seed_to_wire(jb.seed)
                cap = max_decisions_per_seat * len(cids)
                try:
                    f = hosts[slot].reset_with(
                        ResetCmd(
                            characters=cids,
                            ascension=jb.ascension,
                            seed=wseed,
                            flags=flags,
                            max_decisions=cap,
                        )
                    )
                except (HostError, OSError):
                    try:
                        f = hosts[slot].reset_with(
                            ResetCmd(
                                characters=cids,
                                ascension=jb.ascension,
                                seed=wseed,
                                flags=flags,
                                max_decisions=cap,
                            )
                        )
                    except Exception:
                        _record_result(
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
                        continue
                if f.is_terminal:
                    _record_result(
                        EvalEpisodeResult(
                            job_id=jb.job_id,
                            panel_name=jb.panel_name,
                            lineup="+".join(jb.characters),
                            n_players=len(jb.characters),
                            ascension=jb.ascension,
                            seed=jb.seed,
                            win=(int(f.result) == int(Result.WIN)),
                            result_code=int(f.result),
                            total_floor=int(f.gvals[G.TOTAL_FLOOR]),
                            combats_won=int(f.gvals[G.COMBATS_WON]),
                            elites_won=int(f.gvals[G.ELITES_WON]),
                            bosses_won=int(f.gvals[G.BOSSES_WON]),
                            decisions=0,
                            pwin_init=0.0,
                        )
                    )
                    continue
                active_job[slot] = jb
                active_frame[slot] = f
                active_steps[slot] = 0
                active_pwin0[slot] = -1.0
                active_hist[slot].fill(0.0)
                return

        list(executor.map(_assign_next, range(n_workers)))

        def _step_one(args_tuple: tuple[int, int]) -> None:
            s, engine_row = args_tuple
            jb = active_job[s]
            assert jb is not None
            try:
                f_next = hosts[s].step(engine_row)
            except (HostError, OSError):
                _record_result(
                    EvalEpisodeResult(
                        job_id=jb.job_id,
                        panel_name=jb.panel_name,
                        lineup="+".join(jb.characters),
                        n_players=len(jb.characters),
                        ascension=jb.ascension,
                        seed=jb.seed,
                        win=False,
                        result_code=int(Result.LOSS),
                        total_floor=max(1, int(active_frame[s].gvals[G.TOTAL_FLOOR])) if active_frame[s] is not None else 1,
                        combats_won=int(active_frame[s].gvals[G.COMBATS_WON]) if active_frame[s] is not None else 0,
                        elites_won=int(active_frame[s].gvals[G.ELITES_WON]) if active_frame[s] is not None else 0,
                        bosses_won=int(active_frame[s].gvals[G.BOSSES_WON]) if active_frame[s] is not None else 0,
                        decisions=active_steps[s],
                        pwin_init=max(0.0, active_pwin0[s]),
                    )
                )
                _assign_next(s)
                return

            active_steps[s] += 1
            if f_next.is_terminal:
                _record_result(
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
                        decisions=active_steps[s],
                        pwin_init=active_pwin0[s],
                    )
                )
                _assign_next(s)
            else:
                active_frame[s] = f_next

        while any(j is not None for j in active_job):
            ready_slots: list[int] = []
            enc_batch = []
            obs_rows = []

            for s in range(n_workers):
                if active_job[s] is None:
                    continue
                allowed = guards[s].observe(active_frame[s])
                obs = build_eera_from_host_frame(active_frame[s], cat, validate=False)
                active_obs[s] = obs
                enc = encode_observation(
                    obs,
                    cat,
                    net.cfg.num_attr_buckets,
                    allowed_mask=allowed,
                    v6_hist_seq=active_hist[s].copy(),
                )
                enc_batch.append(enc)
                obs_rows.append(enc.act_rows)
                ready_slots.append(s)

            batch_t = collate_encoded_observations(enc_batch, device=dev)
            with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                out = net(batch_t)

            logits_cpu = out.action_logits.float().cpu().numpy()
            pwin_cpu = torch.sigmoid(out.pwin_logit.float()).cpu().numpy()

            step_tasks: list[tuple[int, int]] = []
            for b_i, s in enumerate(ready_slots):
                rows_arr = obs_rows[b_i]
                n_a = len(rows_arr)
                row_logits = logits_cpu[b_i, :n_a]
                if active_pwin0[s] < 0.0:
                    active_pwin0[s] = float(pwin_cpu[b_i])

                if temperature <= 1e-6:
                    chosen_idx = int(np.argmax(row_logits))
                else:
                    scaled = (row_logits - np.max(row_logits)) / temperature
                    probs = np.exp(scaled)
                    probs /= probs.sum()
                    chosen_idx = int(np.random.choice(n_a, p=probs))

                if active_obs[s] is not None:
                    prev_fl = int(active_frame[s].gvals[G.TOTAL_FLOOR]) if active_frame[s] is not None else 0
                    h_vec = extract_v6_step_history_vec(active_obs[s], chosen_idx, prev_fl)
                    active_hist[s][:-1] = active_hist[s][1:]
                    active_hist[s][-1] = h_vec
                guards[s].record(chosen_idx)
                step_tasks.append((s, int(rows_arr[chosen_idx])))

            # Step all active SpireHost processes concurrently across OS pipes!
            list(executor.map(_step_one, step_tasks))
    finally:
        executor.shutdown(wait=True)
        if owns_hosts:
            for h in hosts:
                try:
                    h.close()
                except Exception:
                    pass
        if was_training:
            net.train()

    results.sort(key=lambda r: r.job_id)
    elapsed = max(1e-6, time.time() - t0)
    return summarize_eval_results(results, elapsed_sec=elapsed)


def merge_eval_reports(
    reports: Sequence[dict[str, Any]],
    elapsed_sec: float | None = None,
) -> dict[str, Any]:
    """Merge sharded ``evaluate_jobs_on_hosts`` reports from multiple GPU workers deterministically."""
    seen: dict[str, EvalEpisodeResult] = {}
    max_el = 0.0
    for rep in reports:
        max_el = max(max_el, float(rep.get("elapsed_sec", 0.0)))
        for ep_d in rep.get("episodes", ()):
            er = EvalEpisodeResult(**ep_d)
            seen[er.job_id] = er
    merged_list = [seen[k] for k in sorted(seen.keys())]
    return summarize_eval_results(merged_list, elapsed_sec=(elapsed_sec if elapsed_sec is not None else max_el))


def summarize_eval_results(
    results: Sequence[EvalEpisodeResult],
    elapsed_sec: float = 0.0,
) -> dict[str, Any]:
    total = len(results)
    wins = sum(1 for r in results if r.win)
    ci_lo, ci_hi = wilson_interval(wins, total)

    by_panel: dict[str, list[EvalEpisodeResult]] = {}
    for r in results:
        by_panel.setdefault(r.panel_name or r.lineup, []).append(r)

    panels_summary: dict[str, Any] = {}
    for pname, group in sorted(by_panel.items()):
        n_g = len(group)
        w_g = sum(1 for r in group if r.win)
        lo_g, hi_g = wilson_interval(w_g, n_g)
        panels_summary[pname] = {
            "episodes": n_g,
            "wins": w_g,
            "win_rate": w_g / max(1, n_g),
            "wilson_95": [lo_g, hi_g],
            "mean_floor": float(np.mean([r.total_floor for r in group])),
            "max_floor": int(max(r.total_floor for r in group)),
            "mean_combats_won": float(np.mean([r.combats_won for r in group])),
            "mean_elites_won": float(np.mean([r.elites_won for r in group])),
            "mean_bosses_won": float(np.mean([r.bosses_won for r in group])),
            "mean_decisions": float(np.mean([r.decisions for r in group])),
        }

    return {
        "total": total,
        "wins": wins,
        "win_rate": wins / max(1, total),
        "wilson_95": [ci_lo, ci_hi],
        "mean_floor": float(np.mean([r.total_floor for r in results])) if results else 0.0,
        "max_floor": int(max((r.total_floor for r in results), default=0)),
        "mean_combats_won": float(np.mean([r.combats_won for r in results])) if results else 0.0,
        "mean_elites_won": float(np.mean([r.elites_won for r in results])) if results else 0.0,
        "mean_bosses_won": float(np.mean([r.bosses_won for r in results])) if results else 0.0,
        "elapsed_sec": elapsed_sec,
        "panels": panels_summary,
        "episodes": [asdict(r) for r in results],
    }


def load_eera_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
    use_ema: bool = True,
) -> EERANetwork:
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    cfg_dict = dict(ckpt.get("model_config", {}))
    state = ckpt.get("ema_state_dict") if (use_ema and "ema_state_dict" in ckpt) else ckpt["model_state_dict"]
    if "enable_v6_adapters" not in cfg_dict and any(k.startswith("v6_") for k in state):
        cfg_dict["enable_v6_adapters"] = True
    mcfg = EERAModelConfig(**cfg_dict)
    net = EERANetwork(mcfg).to(device)
    net.load_state_dict(align_state_dict_to_network(net, state))
    net.eval()
    return net


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate EERA V5.3 checkpoint on official STS2 A10 panels.")
    ap.add_argument("--checkpoint", type=str, required=True, help="Path to EERA .pt checkpoint")
    ap.add_argument("--split", type=str, default="blind1000", choices=["dev1000", "blind1000", "dread1000"])
    ap.add_argument("--limit-per-char", type=int, default=None, help="Optional seed cap per character")
    ap.add_argument("--include-coop", action="store_true", help="Also evaluate 2P/3P/4P A10 Co-op benchmark")
    ap.add_argument("--coop-limit", type=int, default=None)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-dir", type=str, default=None)
    ap.add_argument("--dotnet", type=str, default=None)
    ap.add_argument("--out", type=str, required=True, help="Output JSON report path")
    args = ap.parse_args()

    net = load_eera_checkpoint(args.checkpoint, device=args.device, use_ema=True)
    jobs = load_official_1p_a10_jobs(split=args.split, limit_per_character=args.limit_per_char)
    if args.include_coop:
        coop_split = "val" if args.split == "dev1000" else "test"
        jobs.extend(load_official_coop_a10_jobs(split=coop_split, limit=args.coop_limit))

    summary = evaluate_jobs_on_hosts(
        net,
        jobs,
        device=args.device,
        num_envs=args.num_envs,
        temperature=0.0,
        host_dir=args.host_dir,
        dotnet_bin=args.dotnet,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[A10 Eval Complete] episodes={summary['total']} wins={summary['wins']} "
        f"win_rate={summary['win_rate']*100:.2f}% mean_floor={summary['mean_floor']:.2f} "
        f"max_floor={summary['max_floor']} bosses_won={summary['mean_bosses_won']:.3f} -> {out_path}"
    )
    for pname, ps in summary["panels"].items():
        print(
            f"  {pname:<26} | win={ps['win_rate']*100:5.2f}% ({ps['wins']}/{ps['episodes']}) "
            f"| floor={ps['mean_floor']:5.2f} (max {ps['max_floor']:2d}) | elites={ps['mean_elites_won']:.2f} | bosses={ps['mean_bosses_won']:.2f}"
        )


if __name__ == "__main__":
    main()
