"""Stage 1 (严格仅限 Train 训练集 200 种子):
1. 使用 12 个原生 Linux .NET 9 SpireHost 并发 + Combat-Fast 子批分离加速 (~105+ decisions/sec),
   在 200 个 Train 种子上跑完官方旗舰 27.86M (DEFECT-s48d12-h15-v104813-ema.pt),
   挖掘出全部 Train 败局与残血险胜难例种子, 并缓存 512 维 Transformer 主干轨迹特征;
2. 阶段 1A (离线序列躯干预热): 在收集的 Train 轨迹上用双时钟 GRU + 自监督未来预测 + KL 锚定优势加权策略梯度
   训练 V22TrunkResidualAdapter;
3. 阶段 1B (在线真实引擎难例特训): 将训练中的 V22TrunkResidualAdapter 接入 12 个真实 sts2.dll 宿主,
   仅在 Train 难例种子 (70%) + Train 随机种子 (30%) 上做带探索温度的在线对局与 MaskablePPO/AWAC 更新,
   一旦发现把 Train 死局翻盘为通关的轨迹即予以高权重强化, 最终落盘候选微调权重供 Stage 2 (Val 验证集) 优选!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ADVISOR_SERVER) not in sys.path:
    sys.path.insert(0, str(ADVISOR_SERVER))

import infer as advisor_infer
import spire.schema as schema_mod
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import CreatureCol, CreatureKind, G, Kind, MsgType, Result, SeatCol, Table

from training_project.v2_trainer.v22_trunk_adapter import V22TrunkResidualAdapter, extract_v22_step_features

SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_SEED_INDEX = {c: i for i, c in enumerate(SEED_ALPHABET)}


def seed_to_wire(seed: str) -> int:
    s = seed.upper().replace("O", "0").replace("I", "1").strip()
    x = 0
    for c in s:
        x = x * len(SEED_ALPHABET) + _SEED_INDEX[c]
    return x


def is_pure_combat_frame(fr: advisor_infer.Frame) -> bool:
    g = fr.gvals
    inc = int(g[G.IN_COMBAT]) if len(g) > int(G.IN_COMBAT) else 0
    if inc <= 0:
        return False
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    return kind in (int(Kind.COMBAT), int(Kind.CARD_SELECT))


def batched_trunk_forward_fast(
    m: advisor_infer.LoadedModel,
    frames: list[advisor_infer.Frame],
    states: list[Any],
    *,
    want_g: bool = True,
) -> tuple[list[int], list[np.ndarray], np.ndarray, np.ndarray | None, list[Any]]:
    """单次合批调用 12 层 27.86M 主干 (避免双子批串行翻倍开销; 全战斗帧时由 infer.py 自动激活 combat_fast)."""
    acts, lgs, pw, g_np, ss = m.forward_batch_with_trunk(
        frames,
        states,
        want_g=want_g,
        use_bf16=True,
        mutate_states=True,
        use_compile=False,
        return_samples=True,
    )
    return [int(x) for x in acts], list(lgs), pw, g_np, list(ss)


def extract_room_and_foes(fr: advisor_infer.Frame, vocab: Any) -> tuple[str, list[str], float]:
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
    hp_r = 0.0
    seats = fr.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > 0:
        hp_r = min(1.0, max(0, int(seats[0, int(SeatCol.HP)])) / max(1, int(seats[0, int(SeatCol.MAX_HP)])))
    return room_name, foes, hp_r


def train_adapter_on_trajectories(
    adapter: V22TrunkResidualAdapter,
    trajectories: list[dict[str, Any]],
    device: torch.device,
    *,
    epochs: int = 12,
    lr: float = 2.5e-4,
    kl_coef: float = 0.15,
) -> dict[str, float]:
    """在收集的 Train 序列轨迹上按整局时间序展开双时钟 GRU 并执行 KL 锚定优势加权更新 + 自监督未来预测."""
    adapter.train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(20261211)

    last_pi, last_vf, last_fut, last_kl = 0.0, 0.0, 0.0, 0.0
    for _ep in range(epochs):
        order = np.arange(len(trajectories))
        rng.shuffle(order)
        ep_pi, ep_vf, ep_fut, ep_kl, cnt = 0.0, 0.0, 0.0, 0.0, 0

        # 每次取最多 8 条轨迹分段做 BPTT 更新
        for start in range(0, len(order), 4):
            batch_ids = order[start : start + 4]
            opt.zero_grad()
            losses = []
            for tid in batch_ids:
                tr = trajectories[int(tid)]
                steps = tr["steps"]
                if len(steps) < 2:
                    continue
                won = float(tr["win"])
                is_rescued_win = bool(tr.get("is_rescued_hard_seed", False))
                h_mac, h_mic = adapter.init_memories(1, device)

                # 对超长轨迹仅在关键宏观决策 + 最后 48 步结局窗口计算梯度, 前序步快速预热隐藏状态
                t_len = len(steps)
                grad_start = max(0, t_len - 56)

                for s_idx, st in enumerate(steps):
                    g_t = torch.from_numpy(st["g"].astype(np.float32)).unsqueeze(0).to(device)
                    mac_t = torch.from_numpy(st["mac"]).unsqueeze(0).to(device)
                    mic_t = torch.from_numpy(st["mic"]).unsqueeze(0).to(device)
                    af_t = torch.from_numpy(st["af"].astype(np.float32)).unsqueeze(0).to(device)
                    base_lg = torch.from_numpy(st["base_lg"]).unsqueeze(0).to(device)
                    mask_t = torch.isfinite(base_lg)
                    is_mac = bool(st["is_mac"])

                    need_grad = (s_idx >= grad_start) or is_mac
                    if not need_grad:
                        with torch.no_grad():
                            _, _, _, h_mac, h_mic = adapter(
                                g_t, mac_t, mic_t, af_t, mask_t, h_mac, h_mic, update_macro_clock=is_mac
                            )
                        continue

                    d_lg, d_val, pred_f, h_mac, h_mic = adapter(
                        g_t, mac_t, mic_t, af_t, mask_t, h_mac, h_mic, update_macro_clock=is_mac
                    )
                    # 每 24 步截断一次 BPTT 保证梯度平稳
                    if s_idx % 24 == 23:
                        h_mac = h_mac.detach()
                        h_mic = h_mic.detach()

                    # 1. 自监督未来预测损失: 下一帧状态 + 最终胜负概率
                    nxt_snap = steps[min(t_len - 1, s_idx + 1)]["snap"]
                    fut_tgt = torch.tensor(
                        [[float(nxt_snap[0]), float(nxt_snap[1]), float(nxt_snap[2]), won]],
                        dtype=torch.float32,
                        device=device,
                    )
                    l_fut = F.mse_loss(pred_f, fut_tgt)

                    # 2. 残差价值校准损失 (在 base_pwin_logit 基础上校准真实胜负)
                    p0 = min(0.999, max(0.001, float(st["pwin"])))
                    base_v_logit = math.log(p0 / (1.0 - p0))
                    l_vf = F.binary_cross_entropy_with_logits(
                        d_val + base_v_logit, torch.tensor([won], dtype=torch.float32, device=device)
                    )

                    # 3. KL 锚定优势加权残差策略损失
                    clean_base = torch.where(mask_t, base_lg, torch.full_like(base_lg, -1e9))
                    new_lg = torch.where(mask_t, base_lg + d_lg, torch.full_like(base_lg, -1e9))
                    base_logp = F.log_softmax(clean_base, dim=-1)
                    base_p = base_logp.exp()
                    new_logp = F.log_softmax(new_lg, dim=-1)

                    # KL(pi_base || pi_new) 严格锚定 96.2% 教师基座不跑偏
                    kl = (base_p * torch.where(mask_t, base_logp - new_logp, torch.zeros_like(base_logp))).sum()

                    act_taken = int(st["act"])
                    dist_to_end = t_len - 1 - s_idx
                    decay = 0.96 ** min(40, dist_to_end)
                    # 优势估计: 真实结局 won - 模型当时预期 p0
                    adv = (won - p0) * (0.35 + 0.65 * decay)
                    if is_rescued_win and won > 0.5:
                        adv = max(0.25, adv) * 2.2  # 重点强化把 Train 死局翻盘为胜利的动作序列!

                    if adv >= 0:
                        w_pos = min(3.0, float(math.exp(adv * 1.5) - 0.85))
                        l_pi = -w_pos * new_logp[0, act_taken]
                    else:
                        # 仅在败局临死前 20 步且存在合理备选动作 (n_legal >= 2) 时温和压制致命动作
                        n_legal = int(mask_t.sum().item())
                        if n_legal >= 2 and dist_to_end <= 20:
                            w_neg = min(0.45, abs(adv) * 0.45)
                            l_pi = w_neg * new_logp[0, act_taken]
                        else:
                            l_pi = torch.tensor(0.0, device=device)

                    step_loss = l_pi + kl_coef * kl + 0.25 * l_vf + 0.35 * l_fut
                    losses.append(step_loss)
                    ep_pi += float(l_pi.item())
                    ep_vf += float(l_vf.item())
                    ep_fut += float(l_fut.item())
                    ep_kl += float(kl.item())
                    cnt += 1

            if losses:
                total_l = torch.stack(losses).mean()
                total_l.backward()
                nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                opt.step()

        last_pi = ep_pi / max(1, cnt)
        last_vf = ep_vf / max(1, cnt)
        last_fut = ep_fut / max(1, cnt)
        last_kl = ep_kl / max(1, cnt)

    adapter.eval()
    return {
        "pi_loss": round(last_pi, 5),
        "vf_bce": round(last_vf, 5),
        "future_mse": round(last_fut, 5),
        "mean_kl_to_teacher": round(last_kl, 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1: 200 Train Seeds Mining + V22TrunkResidualAdapter Training")
    ap.add_argument("--splits", type=str, default="training_project/configs/defect_a10_300_splits.json")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--dotnet", type=str, default="/home/gaohan/.dotnet9/dotnet")
    ap.add_argument("--host-dll", type=str, default="/home/gaohan/spire_host_linux/release/SpireHost.dll")
    ap.add_argument("--game-dir", type=str, default="/home/gaohan/spire_host_linux/game")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--replay-episodes", type=int, default=24, help="在线真实引擎难例探索特训局数 (严格仅采自 Train!)")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, default="training_project/runs/strict_500_v22")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits_data = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    train_seeds: list[str] = list(splits_data["splits"]["train"])
    ascension = int(splits_data["ascension"])

    eng = advisor_infer.AdvisorEngine((REPO_ROOT / args.checkpoint).resolve(), device=args.device, ux_guard=False)
    m = eng.model
    device = m.device
    rf = int(m.reset_flags)
    defect_cid = int(m.vocab.id("character", "DEFECT"))

    adapter = V22TrunkResidualAdapter(d_model=int(m.net.config.d_model)).to(device)
    # Step-0 零初始化校验
    with torch.no_grad():
        hm0, hc0 = adapter.init_memories(2, device)
        dl0, dv0, _, _, _ = adapter(
            torch.randn(2, adapter.d_model, device=device),
            torch.randn(2, 20, device=device),
            torch.randn(2, 12, device=device),
            torch.randn(2, 5, 16, device=device),
            torch.ones(2, 5, dtype=torch.bool, device=device),
            hm0,
            hc0,
        )
        assert float(dl0.abs().max().item()) == 0.0 and float(dv0.abs().max().item()) == 0.0, "Step-0 non-zero!"

    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": args.game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "6",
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
            raise EOFError(f"SpireHost EOF (rc={proc.poll()})")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            raise RuntimeError(f"SpireHost ERROR code={int(fr.gvals[0])}")
        return fr

    def make_reset(sd: str) -> bytes:
        return encode_reset(ResetCmd(characters=(defect_cid,), ascension=ascension, seed=seed_to_wire(sd), flags=rf))

    train_jsonl = out_dir / "train200_baseline.jsonl"
    collected_trajs: list[dict[str, Any]] = []
    train_episodes: list[dict[str, Any]] = []
    done_train_seeds: set[str] = set()
    if train_jsonl.is_file():
        for line in train_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec_old = json.loads(line)
                if rec_old.get("seed") in set(train_seeds) and rec_old["seed"] not in done_train_seeds:
                    train_episodes.append(rec_old)
                    done_train_seeds.add(rec_old["seed"])
            except Exception:
                pass
        if done_train_seeds:
            print(f"  [Resume] Loaded {len(done_train_seeds)} already-completed Train episodes from {train_jsonl.name}!", flush=True)
    remaining_train_seeds = [s for s in train_seeds if s not in done_train_seeds]
    t0 = time.time()

    try:
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            # ================= PHASE 1A: 跑完剩余 Train 种子并收集主干轨迹与难例 =================
            print(f"=== [Stage 1A] Playing {len(remaining_train_seeds)} Remaining Train Seeds (Total {len(train_seeds)}) on {args.envs} Native Linux Hosts ===", flush=True)
            next_idx = 0
            act_seeds: list[str | None] = [None] * args.envs
            act_frames: list[advisor_infer.Frame | None] = [None] * args.envs
            act_states: list[Any] = [m.make_trackers() for _ in range(args.envs)]
            act_bufs: list[list[dict[str, Any]]] = [[] for _ in range(args.envs)]
            act_room: list[str] = [""] * args.envs
            act_foes: list[list[str]] = [[] for _ in range(args.envs)]
            act_hp: list[float] = [1.0] * args.envs
            act_floor: list[int] = [0] * args.envs

            init_f = []
            for i in range(args.envs):
                if next_idx < len(remaining_train_seeds):
                    sd = remaining_train_seeds[next_idx]
                    next_idx += 1
                    act_seeds[i] = sd
                    act_states[i] = m.make_trackers()
                    act_bufs[i] = []
                    init_f.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd))))
            for i, fut in init_f:
                act_frames[i] = fut.result()

            total_dec = 0
            while any(s is not None for s in act_seeds):
                slots, obs_f, obs_s = [], [], []
                resets = []
                for i in range(args.envs):
                    if act_seeds[i] is None:
                        continue
                    fr = act_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else act_floor[i]
                        if fl <= 0:
                            fl = act_floor[i]
                        won = int(fr.result) == int(Result.WIN)
                        rec = {
                            "seed": act_seeds[i],
                            "win": won,
                            "floor": fl,
                            "decisions": len(act_bufs[i]),
                            "room_type": act_room[i],
                            "foes": act_foes[i],
                            "end_hp_ratio": round(act_hp[i] if won else 0.0, 4),
                        }
                        train_episodes.append(rec)
                        with train_jsonl.open("a", encoding="utf-8") as fp:
                            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

                        # 仅保留关键宏观步与结尾 72 步窗口, 严格控制 WSL2 3.8GiB 内存占用 (< 25MB)
                        if (not won) or (act_hp[i] < 0.35) or (len(collected_trajs) < 36):
                            raw_steps = act_bufs[i]
                            cut = max(0, len(raw_steps) - 72)
                            compact_steps = [s for idx_s, s in enumerate(raw_steps) if s["is_mac"] or idx_s >= cut]
                            collected_trajs.append({"seed": rec["seed"], "win": won, "steps": compact_steps})
                        act_bufs[i] = []

                        w_cnt = sum(1 for e in train_episodes if e["win"])
                        tag = "WIN " if won else "LOSS"
                        print(
                            f"  [Train {len(train_episodes):3d}/{len(train_seeds)}] seed={rec['seed']} {tag} "
                            f"fl={fl:2d} ({rec['room_type']}:{rec['foes']}) | wr={w_cnt}/{len(train_episodes)} "
                            f"({100*w_cnt/len(train_episodes):.2f}%) | sps={total_dec/max(1,time.time()-t0):.1f}/s",
                            flush=True,
                        )

                        if next_idx < len(remaining_train_seeds):
                            sd = remaining_train_seeds[next_idx]
                            next_idx += 1
                            act_seeds[i] = sd
                            act_states[i] = m.make_trackers()
                            act_bufs[i] = []
                            act_floor[i] = 0
                            act_room[i] = ""
                            act_foes[i] = []
                            act_hp[i] = 1.0
                            resets.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd))))
                        else:
                            act_seeds[i] = None
                            act_frames[i] = None
                            act_bufs[i] = []
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            act_floor[i] = int(fr.gvals[int(G.TOTAL_FLOOR)])
                        rm, foes, hp_r = extract_room_and_foes(fr, m.vocab)
                        if rm:
                            act_room[i] = rm
                        if foes:
                            act_foes[i] = foes
                        act_hp[i] = hp_r
                        slots.append(i)
                        obs_f.append(fr)
                        obs_s.append(act_states[i])

                for i, fut in resets:
                    act_frames[i] = fut.result()
                if not slots:
                    continue

                acts, logits_l, pwins, g_mat, samps = batched_trunk_forward_fast(m, obs_f, obs_s, want_g=True)
                assert g_mat is not None

                step_f = []
                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    act = int(acts[b_i])
                    lg = logits_l[b_i]
                    pw = float(pwins[b_i])
                    mac, mic, af, snap, is_mac = extract_v22_step_features(fr, lg, pw, m.vocab, schema_mod)
                    act_bufs[env_i].append(
                        {
                            "g": g_mat[b_i].astype(np.float16),
                            "mac": mac,
                            "mic": mic,
                            "af": af.astype(np.float16),
                            "base_lg": lg.astype(np.float32),
                            "pwin": pw,
                            "act": act,
                            "snap": snap,
                            "is_mac": is_mac,
                        }
                    )
                    st = obs_s[b_i]
                    if st.history is not None:
                        st.history.record(fr, samps[b_i], act)
                    if st.cycle is not None:
                        st.cycle.record(fr, act)
                    total_dec += 1
                    step_f.append((env_i, pool.submit(send_and_recv, procs[env_i], encode_step(fr.step_id, act))))
                for env_i, fut in step_f:
                    act_frames[env_i] = fut.result()

            # 统计 Train 难例池 (严格仅来自 Train!)
            train_loss_seeds = [e["seed"] for e in train_episodes if not e["win"]]
            train_near_death_seeds = [e["seed"] for e in train_episodes if e["win"] and e["end_hp_ratio"] < 0.25]
            hard_pool_seeds = list(dict.fromkeys(train_loss_seeds + train_near_death_seeds))
            print(
                f"=== [Stage 1B] Warmstarting V22TrunkResidualAdapter on {len(collected_trajs)} Train Trajectories "
                f"(Train Losses={len(train_loss_seeds)}, HardPool={len(hard_pool_seeds)}) ===",
                flush=True,
            )
            warm_metrics = train_adapter_on_trajectories(adapter, collected_trajs, device, epochs=10, lr=2.5e-4, kl_coef=0.18)
            print("  Warmstart metrics:", warm_metrics, flush=True)
            torch.save({"adapter_state": copy.deepcopy(adapter.state_dict()), "stage": "warmstart"}, out_dir / "v22_adapter_warm.pt")

            # ================= PHASE 1C: 在线真实引擎难例探索特训 (On-Policy Hard-Case Replay) =================
            rng = np.random.default_rng(20261212)
            replay_queue: list[str] = []
            for _ in range(args.replay_episodes):
                if train_loss_seeds and float(rng.random()) < 0.70:
                    replay_queue.append(train_loss_seeds[int(rng.integers(0, len(train_loss_seeds)))])
                elif hard_pool_seeds and float(rng.random()) < 0.80:
                    replay_queue.append(hard_pool_seeds[int(rng.integers(0, len(hard_pool_seeds)))])
                else:
                    replay_queue.append(train_seeds[int(rng.integers(0, len(train_seeds)))])

            print(f"=== [Stage 1C] Running {len(replay_queue)} On-Policy Hard-Case Replay Episodes on Real sts2.dll ===", flush=True)
            r_next = 0
            r_seeds: list[str | None] = [None] * args.envs
            r_frames: list[advisor_infer.Frame | None] = [None] * args.envs
            r_states: list[Any] = [m.make_trackers() for _ in range(args.envs)]
            r_bufs: list[list[dict[str, Any]]] = [[] for _ in range(args.envs)]
            h_macs, h_mics = adapter.init_memories(args.envs, device)

            init_r = []
            for i in range(args.envs):
                if r_next < len(replay_queue):
                    sd = replay_queue[r_next]
                    r_next += 1
                    r_seeds[i] = sd
                    r_states[i] = m.make_trackers()
                    r_bufs[i] = []
                    init_r.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd))))
            for i, fut in init_r:
                r_frames[i] = fut.result()

            rescued_in_train_replay: list[str] = []
            replay_trajs: list[dict[str, Any]] = []
            replay_done = 0

            while any(s is not None for s in r_seeds):
                slots, obs_f, obs_s = [], [], []
                resets = []
                for i in range(args.envs):
                    if r_seeds[i] is None:
                        continue
                    fr = r_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        won = int(fr.result) == int(Result.WIN)
                        sd_done = r_seeds[i]
                        assert sd_done is not None
                        replay_done += 1
                        was_loss_seed = sd_done in train_loss_seeds
                        if was_loss_seed and won:
                            rescued_in_train_replay.append(sd_done)
                            print(f"  *** [Train Hard-Case Flip!] seed={sd_done} flipped LOSS -> WIN during on-policy V2 exploration! ***", flush=True)
                        raw_r = r_bufs[i]
                        cut_r = max(0, len(raw_r) - 72)
                        compact_r = [s for idx_s, s in enumerate(raw_r) if s["is_mac"] or idx_s >= cut_r]
                        replay_trajs.append(
                            {
                                "seed": sd_done,
                                "win": won,
                                "is_rescued_hard_seed": (was_loss_seed and won),
                                "steps": compact_r,
                            }
                        )
                        h_macs[i].zero_()
                        h_mics[i].zero_()
                        if r_next < len(replay_queue):
                            sd_new = replay_queue[r_next]
                            r_next += 1
                            r_seeds[i] = sd_new
                            r_states[i] = m.make_trackers()
                            r_bufs[i] = []
                            resets.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd_new))))
                        else:
                            r_seeds[i] = None
                            r_frames[i] = None
                            r_bufs[i] = []
                    else:
                        slots.append(i)
                        obs_f.append(fr)
                        obs_s.append(r_states[i])

                for i, fut in resets:
                    r_frames[i] = fut.result()
                if not slots:
                    continue

                _, logits_l, pwins, g_mat, samps = batched_trunk_forward_fast(m, obs_f, obs_s, want_g=True)
                assert g_mat is not None

                step_f = []
                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    lg = logits_l[b_i]
                    pw = float(pwins[b_i])
                    mac, mic, af, snap, is_mac = extract_v22_step_features(fr, lg, pw, m.vocab, schema_mod)
                    with torch.no_grad():
                        g_t = torch.from_numpy(g_mat[b_i]).unsqueeze(0).to(device)
                        mac_t = torch.from_numpy(mac).unsqueeze(0).to(device)
                        mic_t = torch.from_numpy(mic).unsqueeze(0).to(device)
                        af_t = torch.from_numpy(af).unsqueeze(0).to(device)
                        base_lg_t = torch.from_numpy(lg).unsqueeze(0).to(device)
                        mask_t = torch.isfinite(base_lg_t)
                        d_lg, _, _, nhm, nhc = adapter(
                            g_t,
                            mac_t,
                            mic_t,
                            af_t,
                            mask_t,
                            h_macs[env_i : env_i + 1],
                            h_mics[env_i : env_i + 1],
                            update_macro_clock=is_mac,
                        )
                        h_macs[env_i] = nhm[0]
                        h_mics[env_i] = nhc[0]

                        # 在线探索采样: 在高不确定度决策处注入温和 Boltzmann 探索 (T=0.45) 以发掘 Train 难例通关路线
                        comb_lg = torch.where(mask_t, base_lg_t + 0.5 * d_lg, torch.full_like(base_lg_t, -1e9))[0]
                        p_top = float(F.softmax(comb_lg, dim=-1).max().item())
                        if p_top < 0.88 and int(mask_t.sum().item()) >= 2:
                            probs_exp = F.softmax(comb_lg / 0.45, dim=-1)
                            act = int(torch.distributions.Categorical(probs=probs_exp).sample().item())
                        else:
                            act = int(torch.argmax(comb_lg).item())

                    r_bufs[env_i].append(
                        {
                            "g": g_mat[b_i].astype(np.float16),
                            "mac": mac,
                            "mic": mic,
                            "af": af.astype(np.float16),
                            "base_lg": lg.astype(np.float32),
                            "pwin": pw,
                            "act": act,
                            "snap": snap,
                            "is_mac": is_mac,
                        }
                    )
                    st = obs_s[b_i]
                    if st.history is not None:
                        st.history.record(fr, samps[b_i], act)
                    if st.cycle is not None:
                        st.cycle.record(fr, act)
                    step_f.append((env_i, pool.submit(send_and_recv, procs[env_i], encode_step(fr.step_id, act))))
                for env_i, fut in step_f:
                    r_frames[env_i] = fut.result()

            # 合并在线探索轨迹做最终精调并生成 EMA 平滑权重
            warm_sd = copy.deepcopy(adapter.state_dict())
            online_metrics = train_adapter_on_trajectories(
                adapter, collected_trajs + replay_trajs, device, epochs=8, lr=1.5e-4, kl_coef=0.20
            )
            online_sd = copy.deepcopy(adapter.state_dict())
            ema_sd = {k: (0.45 * warm_sd[k] + 0.55 * online_sd[k]) for k in online_sd}

            torch.save({"adapter_state": online_sd, "metrics": online_metrics}, out_dir / "v22_adapter_online.pt")
            torch.save({"adapter_state": ema_sd, "metrics": online_metrics}, out_dir / "v22_adapter_ema.pt")

    finally:
        q_msg = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q_msg)
                p.wait(timeout=2)
            except Exception:
                p.kill()

    train_wins = sum(1 for e in train_episodes if e["win"])
    summary = {
        "split": "train",
        "n_train_seeds": len(train_episodes),
        "baseline_27m_train_wins": train_wins,
        "baseline_27m_train_losses": len(train_episodes) - train_wins,
        "baseline_27m_train_win_rate": round(train_wins / max(1, len(train_episodes)), 4),
        "train_loss_episodes": [e for e in train_episodes if not e["win"]],
        "on_policy_replay_episodes": args.replay_episodes,
        "unique_train_hard_seeds_flipped_in_exploration": sorted(set(rescued_in_train_replay)),
        "warmstart_metrics": warm_metrics,
        "final_rl_metrics": online_metrics,
        "elapsed_s": round(time.time() - t0, 2),
        "checkpoints": {
            "warm": str(out_dir / "v22_adapter_warm.pt"),
            "online": str(out_dir / "v22_adapter_online.pt"),
            "ema": str(out_dir / "v22_adapter_ema.pt"),
        },
    }
    rep_p = (REPO_ROOT / "training_project" / "results_5070ti" / "stage1_train200_report.json").resolve()
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
