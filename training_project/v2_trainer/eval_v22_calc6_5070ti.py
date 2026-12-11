"""使用原生 Linux .NET 9.0.23 Calc6r6 (34 表) 无头 SpireHost + 8 宿主并发 + Batched bf16
在 RTX 5070 Ti GPU 上评估官方旗舰 v2.2 权重 DEFECT-s48d12-h15-v104813-ema.pt (27.86M, 12L, defect_detail_v1).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
if str(ADVISOR_SERVER) not in sys.path:
    sys.path.insert(0, str(ADVISOR_SERVER))

import infer as advisor_infer
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import CreatureCol, CreatureKind, G, MsgType, Result, Table

SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_SEED_INDEX = {c: i for i, c in enumerate(SEED_ALPHABET)}


def seed_to_wire(seed: str) -> int:
    """精确复刻 SeedHelper base-34 (无 I/O) 12 位种子转 uint64 wire 整数."""
    s = seed.upper().replace("O", "0").replace("I", "1").strip()
    if len(s) != 12 or any(c not in _SEED_INDEX for c in s):
        raise ValueError(f"not a 12-character game seed: {seed!r}")
    x = 0
    for c in s:
        x = x * len(SEED_ALPHABET) + _SEED_INDEX[c]
    return x


def extract_room_and_foes(fr: advisor_infer.Frame, vocab: Any) -> tuple[str, list[str]]:
    room_name = ""
    if len(fr.gvals) > int(G.ROOM_TYPE):
        rid = int(fr.gvals[int(G.ROOM_TYPE)])
        rcat = vocab.categories.get("enum:RoomType")
        if rcat is not None and 0 <= rid < len(rcat.entries):
            room_name = rcat.entries[rid]
    foes: list[str] = []
    creatures = fr.tables[int(Table.CREATURES)]
    if creatures is not None and len(creatures) > 0:
        mcat = vocab.categories.get("creature_model") or vocab.categories.get("monster")
        for row in creatures:
            kind = int(row[int(CreatureCol.KIND)])
            alive = int(row[int(CreatureCol.ALIVE)])
            if kind not in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and alive:
                mid = int(row[int(CreatureCol.MODEL_ID)])
                if mcat is not None and 0 <= mid < len(mcat.entries):
                    foes.append(mcat.entries[mid])
                else:
                    foes.append(f"ID_{mid}")
    return room_name, foes


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 5070 Ti + 原生 Linux .NET 9 Calc6r6 (34表) v2.2 27.86M 旗舰盲测")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--panel", type=str, default="training_project/spirenet/eval/panels/DEFECT-a10-blind1000.json")
    ap.add_argument("--host-dll", type=str, default="/home/gaohan/spire_host_linux/release/SpireHost.dll")
    ap.add_argument("--dotnet", type=str, default="/home/gaohan/.dotnet9/dotnet")
    ap.add_argument("--game-dir", type=str, default="/home/gaohan/spire_host_linux/game")
    ap.add_argument("--limit-seeds", type=int, default=50)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default="training_project/results_5070ti/real_sts2_v22_27m_calc6_blind50.json")
    args = ap.parse_args()

    ckpt_path = (REPO_ROOT / args.checkpoint).resolve()
    panel_data = json.loads((REPO_ROOT / args.panel).read_text(encoding="utf-8"))
    seeds: list[str] = list(panel_data["seeds"])[: args.limit_seeds]
    ascension = int((panel_data.get("ascensions") or [10])[0])

    eng = advisor_infer.AdvisorEngine(ckpt_path, device=args.device, ux_guard=False)
    m = eng.model
    reset_flags = int(m.reset_flags)
    defect_cid = int(m.vocab.id("character", "DEFECT"))
    n_params = sum(p.numel() for p in m.net.parameters())
    print(
        f"[v2.2 Eval] Loaded {ckpt_path.name} ({n_params/1e6:.2f}M params, reset_flags={reset_flags}, "
        f"expected_n_tables={m.expected_n_tables}) on {m.device}"
    )

    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": args.game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "2",
    }

    procs = [
        subprocess.Popen(
            [args.dotnet, args.host_dll, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )
        for _ in range(args.envs)
    ]

    def send_and_recv(proc: subprocess.Popen, msg: bytes) -> advisor_infer.Frame:
        assert proc.stdin is not None and proc.stdout is not None
        write_message(proc.stdin, msg)
        raw = read_message(proc.stdout)
        if raw is None:
            err_txt = ""
            if proc.stderr is not None:
                try:
                    err_txt = proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
                except Exception:
                    pass
            raise EOFError(f"SpireHost unexpected EOF (rc={proc.poll()}): {err_txt}")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            err_code = int(fr.gvals[0]) if len(fr.gvals) > 0 else -1
            raise RuntimeError(f"SpireHost returned ERROR frame (code={err_code})")
        return fr

    def make_reset_bytes(sd: str) -> bytes:
        return encode_reset(
            ResetCmd(
                characters=(defect_cid,),
                ascension=ascension,
                seed=seed_to_wire(sd),
                flags=reset_flags,
            )
        )

    next_seed_idx = 0
    active_seeds: list[str | None] = [None] * args.envs
    active_frames: list[advisor_infer.Frame | None] = [None] * args.envs
    active_states: list[Any] = [m.make_trackers() for _ in range(args.envs)]
    active_steps: list[int] = [0] * args.envs
    active_last_floor: list[int] = [0] * args.envs
    active_last_room: list[str] = [""] * args.envs
    active_last_foes: list[list[str]] = [[] for _ in range(args.envs)]

    episodes: list[dict[str, Any]] = []
    total_decisions = 0
    t0 = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            init_futs = []
            for i in range(args.envs):
                if next_seed_idx < len(seeds):
                    sd = seeds[next_seed_idx]
                    next_seed_idx += 1
                    active_seeds[i] = sd
                    active_states[i] = m.make_trackers()
                    active_steps[i] = 0
                    active_last_floor[i] = 0
                    active_last_room[i] = ""
                    active_last_foes[i] = []
                    init_futs.append((i, pool.submit(send_and_recv, procs[i], make_reset_bytes(sd))))
            for i, fut in init_futs:
                active_frames[i] = fut.result()

            while any(s is not None for s in active_seeds):
                obs_slots: list[int] = []
                obs_frames: list[advisor_infer.Frame] = []
                obs_states: list[Any] = []

                reset_futs = []
                for i in range(args.envs):
                    if active_seeds[i] is None:
                        continue
                    fr = active_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else active_last_floor[i]
                        if fl <= 0:
                            fl = active_last_floor[i]
                        won = int(fr.result) == int(Result.WIN)
                        ep_rec = {
                            "seed": active_seeds[i],
                            "win": won,
                            "floor": fl,
                            "decisions": active_steps[i],
                            "room_type": active_last_room[i],
                            "foes": active_last_foes[i],
                            "bosses_won": int(fr.gvals[G.BOSSES_WON]) if len(fr.gvals) > int(G.BOSSES_WON) else 0,
                            "elites_won": int(fr.gvals[G.ELITES_WON]) if len(fr.gvals) > int(G.ELITES_WON) else 0,
                        }
                        episodes.append(ep_rec)
                        wins_now = sum(1 for e in episodes if e["win"])
                        print(
                            f"  [{len(episodes):2d}/{len(seeds)}] seed={ep_rec['seed']} "
                            f"{'WIN ' if won else 'LOSS'} floor={fl:2d} ({ep_rec['room_type']}:{ep_rec['foes']}) "
                            f"running_wr={wins_now}/{len(episodes)} ({100.0*wins_now/len(episodes):.1f}%)",
                            flush=True,
                        )
                        if next_seed_idx < len(seeds):
                            sd = seeds[next_seed_idx]
                            next_seed_idx += 1
                            active_seeds[i] = sd
                            active_states[i] = m.make_trackers()
                            active_steps[i] = 0
                            active_last_floor[i] = 0
                            active_last_room[i] = ""
                            active_last_foes[i] = []
                            reset_futs.append((i, pool.submit(send_and_recv, procs[i], make_reset_bytes(sd))))
                        else:
                            active_seeds[i] = None
                            active_frames[i] = None
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            active_last_floor[i] = int(fr.gvals[G.TOTAL_FLOOR])
                        rm, foes = extract_room_and_foes(fr, m.vocab)
                        if rm:
                            active_last_room[i] = rm
                        if foes:
                            active_last_foes[i] = foes
                        obs_slots.append(i)
                        obs_frames.append(fr)
                        obs_states.append(active_states[i])

                for i, fut in reset_futs:
                    active_frames[i] = fut.result()

                if not obs_slots:
                    continue

                acts, _, _, _, samps = m.forward_batch_with_trunk(
                    obs_frames,
                    obs_states,
                    want_g=False,
                    use_bf16=True,
                    mutate_states=True,
                    return_samples=True,
                )

                step_futs = []
                for idx_in_batch, env_i in enumerate(obs_slots):
                    fr = obs_frames[idx_in_batch]
                    act = int(acts[idx_in_batch])
                    st = obs_states[idx_in_batch]
                    if st.history is not None:
                        st.history.record(fr, samps[idx_in_batch], act)
                    if st.cycle is not None:
                        st.cycle.record(fr, act)
                    active_steps[env_i] += 1
                    total_decisions += 1
                    step_futs.append((env_i, pool.submit(send_and_recv, procs[env_i], encode_step(fr.step_id, act))))

                for env_i, fut in step_futs:
                    active_frames[env_i] = fut.result()
    finally:
        quit_bytes = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, quit_bytes)
                p.wait(timeout=3)
            except Exception:
                p.kill()

    elapsed = round(time.time() - t0, 2)
    wins = sum(1 for e in episodes if e["win"])
    n_ep = len(episodes)
    losses = [e for e in episodes if not e["win"]]
    # 按种子原始顺序排序
    seed_order = {s: idx for idx, s in enumerate(seeds)}
    episodes.sort(key=lambda e: seed_order.get(e["seed"], 9999))
    losses.sort(key=lambda e: seed_order.get(e["seed"], 9999))

    report = {
        "device": str(m.device),
        "gpu_name": torch.cuda.get_device_name(0) if m.device.type == "cuda" else "CPU",
        "runtime": "Native Linux .NET 9.0.23 (ext4) + Calc6r6 34-Table SpireHost (v0.115.0)",
        "checkpoint": ckpt_path.name,
        "params": n_params,
        "reset_flags": reset_flags,
        "expected_n_tables": m.expected_n_tables,
        "num_parallel_hosts": args.envs,
        "n_episodes": n_ep,
        "wins": wins,
        "losses": len(losses),
        "win_rate": round(wins / max(1, n_ep), 4),
        "mean_floor": round(sum(e["floor"] for e in episodes) / max(1, n_ep), 2),
        "total_decisions": total_decisions,
        "elapsed_s": elapsed,
        "decisions_per_sec": round(total_decisions / max(0.01, elapsed), 1),
        "loss_episodes": losses,
        "all_episodes": episodes,
    }
    out_p = (REPO_ROOT / args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "all_episodes"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
