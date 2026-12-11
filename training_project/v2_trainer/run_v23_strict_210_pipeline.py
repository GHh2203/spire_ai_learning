"""V2.3 严格零泄露三阶段完整训练、验证选型与独立盲测流水线 (run_v23_strict_210_pipeline).

实验协议 (Train 80 / Val 50 / Blind Test 80, SHA-256 零重叠):
  - Stage 1 (严格仅限 Train = dev1000[0:80]):
      收集 V2.3 24 维因果轨迹 + 24 局真引擎在线宏观探索特训, 按五项 V2.3 塑形奖励与低战损/低辅助 Loss 系数
      训练 V23MacroShapedAdapter (输出 v23_adapter_ema.pt 与学习到的 8 维因果权重报告);
  - Stage 2 (严格仅限 Val = dev1000[80:130]):
      复用确定性 Val-Baseline 缓存, 评估 V2.3 + 按幕校准 Boss-CVaR 并冻结 val_v23_frozen_config.json;
  - Stage 3 (严格仅限 Blind Test = blind1000[50:130]):
      只读加载冻结配置, 在 80 局未见盲测种子上评估 Arm B (27.86M + V2.3) 与 Arm C (27.86M + V2.3 + Boss-CVaR),
      并专项输出此前 3 局盲测败局 (PBR6BF8JAYB9 / 4G72DUPCF941 / Q4SGAJZ7UQ87) 的前后对照结果!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
for p in (str(REPO_ROOT), str(ADVISOR_SERVER)):
    if p not in sys.path:
        sys.path.insert(0, p)

import infer as advisor_infer
import spire.schema as schema_mod
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import G, Kind, MsgType, Result
from training_project.v2_trainer.real_engine_boss_cvar_search import seed_to_wire
from training_project.v2_trainer.v22_eval_and_search_core import (
    V22BossGateConfig,
    batched_trunk_forward_fast,
    evaluate_boss_cvar_panel_from_prefixes,
    evaluate_panel_v22,
    exact_mcnemar_paired,
    extract_room_foes_hp,
    wilson_ci_95,
)
from training_project.v2_trainer.v23_macro_shaped_adapter import (
    V23MacroShapedAdapter,
    V23RewardShapingConfig,
    extract_v23_step_features,
    train_v23_adapter_batched,
)


def collect_v23_trajectories_on_train(
    m: advisor_infer.LoadedModel,
    seed_queue: list[str],
    *,
    ascension: int,
    envs: int,
    adapter: V23MacroShapedAdapter | None,
    alpha: float,
    explore_macro: bool,
    train_loss_set: set[str],
    shaping_cfg: V23RewardShapingConfig,
    dotnet: str = "/home/gaohan/.dotnet9/dotnet",
    host_dll: str = "/home/gaohan/spire_host_linux/release/SpireHost.dll",
    game_dir: str = "/home/gaohan/spire_host_linux/game",
    tag_label: str = "V23-Train",
) -> tuple[list[dict[str, Any]], list[str]]:
    """在 7 个原生 Linux 宿主上并发采样 V2.3 24 维因果轨迹 (严格仅限 Train 种子!)."""
    device = m.device
    rf = int(m.reset_flags)
    defect_cid = int(m.vocab.id("character", "DEFECT"))
    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "6",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "2",
    }
    procs = [
        subprocess.Popen(
            [dotnet, host_dll, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )
        for _ in range(envs)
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

    trajs: list[dict[str, Any]] = []
    rescued_hard: list[str] = []
    next_idx = 0
    act_seeds: list[str | None] = [None] * envs
    act_frames: list[advisor_infer.Frame | None] = [None] * envs
    act_states: list[Any] = [m.make_trackers() for _ in range(envs)]
    act_bufs: list[list[dict[str, Any]]] = [[] for _ in range(envs)]
    act_floor: list[int] = [0] * envs
    h_macs, h_mics = (
        adapter.init_memories(envs, device)
        if adapter is not None
        else (torch.zeros(envs, 36, device=device), torch.zeros(envs, 48, device=device))
    )

    t0 = time.time()
    total_dec = 0
    try:
        with ThreadPoolExecutor(max_workers=envs) as pool:
            init_f = []
            for i in range(envs):
                if next_idx < len(seed_queue):
                    sd = seed_queue[next_idx]
                    next_idx += 1
                    act_seeds[i] = sd
                    act_states[i] = m.make_trackers()
                    act_bufs[i] = []
                    init_f.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd))))
            for i, fut in init_f:
                act_frames[i] = fut.result()

            while any(s is not None for s in act_seeds):
                slots, obs_f, obs_s = [], [], []
                resets = []
                for i in range(envs):
                    if act_seeds[i] is None:
                        continue
                    fr = act_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else act_floor[i]
                        if fl <= 0:
                            fl = act_floor[i]
                        won = int(fr.result) == int(Result.WIN)
                        sd_done = act_seeds[i]
                        assert sd_done is not None
                        is_rescue = (sd_done in train_loss_set) and won
                        if is_rescue:
                            rescued_hard.append(sd_done)
                            print(f"  *** [{tag_label} Hard-Case Flip!] seed={sd_done} LOSS -> WIN (fl={fl})! ***", flush=True)

                        # 保留全部宏观步 + 结尾 76 步窗口, 保证诅咒/抓牌/路线/留药全链路状态转移连续精确!
                        raw_steps = act_bufs[i]
                        cut = max(0, len(raw_steps) - 76)
                        compact_steps = [s for idx_s, s in enumerate(raw_steps) if s["is_mac"] or idx_s >= cut]
                        trajs.append(
                            {
                                "seed": sd_done,
                                "win": won,
                                "floor": fl,
                                "is_rescued_hard_seed": is_rescue,
                                "steps": compact_steps,
                            }
                        )
                        w_cnt = sum(1 for t in trajs if t["win"])
                        print(
                            f"  [{tag_label} {len(trajs):2d}/{len(seed_queue)}] seed={sd_done} "
                            f"{'WIN ' if won else 'LOSS'} fl={fl:2d} | wr={w_cnt}/{len(trajs)} "
                            f"| sps={total_dec/max(1,time.time()-t0):.1f}/s",
                            flush=True,
                        )

                        h_macs[i].zero_()
                        h_mics[i].zero_()
                        act_bufs[i] = []
                        if next_idx < len(seed_queue):
                            sd_new = seed_queue[next_idx]
                            next_idx += 1
                            act_seeds[i] = sd_new
                            act_states[i] = m.make_trackers()
                            act_floor[i] = 0
                            resets.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd_new))))
                        else:
                            act_seeds[i] = None
                            act_frames[i] = None
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            act_floor[i] = int(fr.gvals[int(G.TOTAL_FLOOR)])
                        slots.append(i)
                        obs_f.append(fr)
                        obs_s.append(act_states[i])

                for i, fut in resets:
                    act_frames[i] = fut.result()
                if not slots:
                    continue

                base_acts, logits_l, pwins, g_mat, samps = batched_trunk_forward_fast(m, obs_f, obs_s, want_g=True)
                assert g_mat is not None

                step_f = []
                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    lg = logits_l[b_i]
                    pw = float(pwins[b_i])
                    mac, mic, af, snap, is_mac, facts = extract_v23_step_features(
                        fr, lg, pw, m.vocab, schema_mod, shaping_cfg
                    )
                    if adapter is None or alpha <= 0.0:
                        act = int(base_acts[b_i])
                    else:
                        with torch.no_grad():
                            g_t = torch.from_numpy(g_mat[b_i]).unsqueeze(0).to(device)
                            mac_t = torch.from_numpy(mac).unsqueeze(0).to(device)
                            mic_t = torch.from_numpy(mic).unsqueeze(0).to(device)
                            af_t = torch.from_numpy(af).unsqueeze(0).to(device)
                            base_t = torch.from_numpy(lg).unsqueeze(0).to(device)
                            mask_t = torch.isfinite(base_t)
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
                            comb_lg = torch.where(mask_t, base_t + float(alpha) * d_lg, torch.full_like(base_t, -1e9))[0]
                            if explore_macro and int(mask_t.sum().item()) >= 2:
                                kind_cur = int(fr.gvals[G.KIND]) if len(fr.gvals) > int(G.KIND) else 0
                                is_key_macro = kind_cur in (
                                    int(Kind.EVENT),
                                    int(Kind.CARD_REWARD),
                                    int(Kind.SHOP),
                                    int(Kind.MAP),
                                    int(Kind.REST),
                                )
                                p_top = float(F.softmax(comb_lg, dim=-1).max().item())
                                temp = 0.55 if is_key_macro else (0.42 if p_top < 0.85 else 0.0)
                                if temp > 0.0:
                                    probs_e = F.softmax(comb_lg / temp, dim=-1)
                                    act = int(torch.distributions.Categorical(probs=probs_e).sample().item())
                                else:
                                    act = int(torch.argmax(comb_lg).item())
                            else:
                                act = int(torch.argmax(comb_lg).item())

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
                            "facts": facts,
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
    finally:
        q_msg = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q_msg)
                p.wait(timeout=2)
            except Exception:
                p.kill()

    return trajs, sorted(set(rescued_hard))


def main() -> None:
    ap = argparse.ArgumentParser(description="V2.3 5-Item Macro-Shaped Strict 210-Seed Pipeline")
    ap.add_argument("--splits", type=str, default="training_project/configs/defect_a10_210_splits.json")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--envs", type=int, default=7)
    ap.add_argument("--search-workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, default="training_project/runs/strict_500_v22")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = (REPO_ROOT / "training_project" / "results_5070ti").resolve()
    res_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    train_seeds: list[str] = list(splits["splits"]["train"])
    val_seeds: list[str] = list(splits["splits"]["val"])
    test_seeds: list[str] = list(splits["splits"]["test"])
    ascension = int(splits["ascension"])
    assert not (set(train_seeds) & set(val_seeds))
    assert not (set(train_seeds) & set(test_seeds))
    assert not (set(val_seeds) & set(test_seeds))

    eng = advisor_infer.AdvisorEngine((REPO_ROOT / args.checkpoint).resolve(), device=args.device, ux_guard=False)
    m = eng.model
    device = m.device

    shaping_cfg = V23RewardShapingConfig()
    adapter = V23MacroShapedAdapter(d_model=int(m.net.config.d_model)).to(device)
    with torch.no_grad():
        hm0, hc0 = adapter.init_memories(2, device)
        dl0, dv0, _, _, _ = adapter(
            torch.randn(2, adapter.d_model, device=device),
            torch.randn(2, adapter.macro_dim, device=device),
            torch.randn(2, adapter.micro_dim, device=device),
            torch.randn(2, 5, adapter.act_feat_dim, device=device),
            torch.ones(2, 5, dtype=torch.bool, device=device),
            hm0,
            hc0,
        )
        assert float(dl0.abs().max().item()) == 0.0 and float(dv0.abs().max().item()) == 0.0, "V2.3 Step-0 non-zero!"

    t_all = time.time()

    # ===================== STAGE 1: TRAIN (80 SEEDS, ZERO LEAKAGE) =====================
    train_base_jsonl = out_dir / "train200_baseline.jsonl"
    train_base_eps: list[dict[str, Any]] = []
    if train_base_jsonl.is_file():
        seen_tr: set[str] = set()
        for ln in train_base_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                if obj.get("seed") in set(train_seeds) and obj["seed"] not in seen_tr:
                    train_base_eps.append(obj)
                    seen_tr.add(obj["seed"])
    train_loss_seeds = [e["seed"] for e in train_base_eps if not e["win"]]
    train_hard_wins = [e["seed"] for e in train_base_eps if e["win"] and float(e.get("end_hp_ratio", 1.0)) < 0.32]
    normal_train_wins = [s for s in train_seeds if s not in set(train_loss_seeds + train_hard_wins)]

    # 选取全部 Train 败局 + 全部 Train 残血险胜局 + 20 局代表性 Train 胜局做 V2.3 24 维特征离线预热
    warm_seed_queue = list(dict.fromkeys(train_loss_seeds + train_hard_wins + normal_train_wins[:20]))
    print(
        f"=== [V2.3 Stage 1A] Collecting 24-dim Macro-Causal Trajectories on {len(warm_seed_queue)} Train Seeds "
        f"(Train Losses={len(train_loss_seeds)}, HardWins={len(train_hard_wins)}) ===",
        flush=True,
    )
    warm_trajs, _ = collect_v23_trajectories_on_train(
        m,
        warm_seed_queue,
        ascension=ascension,
        envs=args.envs,
        adapter=None,
        alpha=0.0,
        explore_macro=False,
        train_loss_set=set(train_loss_seeds),
        shaping_cfg=shaping_cfg,
        tag_label="V23-WarmCollect",
    )

    print("=== [V2.3 Stage 1B] Batched GPU Shaped-Reward Training (5 Macro Rules + Low Attrition/Aux Loss) ===", flush=True)
    warm_metrics = train_v23_adapter_batched(adapter, warm_trajs, device, shaping_cfg, epochs=14, lr=4.5e-4)
    print("  V2.3 Warmstart metrics:", json.dumps(warm_metrics, ensure_ascii=False), flush=True)
    warm_sd = copy.deepcopy(adapter.state_dict())

    # 21 局真引擎在线宏观探索特训 (重点针对 Train 败局与事件/选牌/路线探索, 严格仅采自 Train!)
    rng = np.random.default_rng(20261213)
    replay_queue: list[str] = []
    hard_pool = list(dict.fromkeys(train_loss_seeds + train_hard_wins))
    for i in range(21):
        if train_loss_seeds and i < 10:
            replay_queue.append(train_loss_seeds[i % len(train_loss_seeds)])
        elif hard_pool and float(rng.random()) < 0.65:
            replay_queue.append(hard_pool[int(rng.integers(0, len(hard_pool)))])
        else:
            replay_queue.append(train_seeds[int(rng.integers(0, len(train_seeds)))])

    print(f"=== [V2.3 Stage 1C] Running {len(replay_queue)} On-Policy Macro-Shaped RL Episodes on Real sts2.dll ===", flush=True)
    replay_trajs, rescued_train_seeds = collect_v23_trajectories_on_train(
        m,
        replay_queue,
        ascension=ascension,
        envs=args.envs,
        adapter=adapter,
        alpha=0.55,
        explore_macro=True,
        train_loss_set=set(train_loss_seeds),
        shaping_cfg=shaping_cfg,
        tag_label="V23-OnPolicyRL",
    )
    final_metrics = train_v23_adapter_batched(
        adapter, warm_trajs + replay_trajs, device, shaping_cfg, epochs=12, lr=2.8e-4
    )
    print("  V2.3 Final RL metrics:", json.dumps(final_metrics, ensure_ascii=False), flush=True)
    online_sd = copy.deepcopy(adapter.state_dict())
    ema_sd = {k: (0.35 * warm_sd[k] + 0.65 * online_sd[k]) for k in online_sd}
    adapter.load_state_dict(ema_sd)
    adapter.eval()

    v23_ckpt_path = out_dir / "v23_adapter_ema.pt"
    torch.save(
        {
            "adapter_state": ema_sd,
            "version": "v2.3_macro_shaped",
            "shaping_config": shaping_cfg.__dict__,
            "warm_metrics": warm_metrics,
            "final_metrics": final_metrics,
            "rescued_train_seeds": rescued_train_seeds,
        },
        v23_ckpt_path,
    )

    # ===================== STAGE 2: VAL (50 SEEDS, HYPERPARAMETER SELECTION) =====================
    gate_cfg = V22BossGateConfig(
        top_m=3,
        num_universes=3,
        rollout_horizon=10,
        prob_gate=0.66,
        min_second_prob=0.16,
        act12_boss_hp_gate=0.36,
        act12_boss_pwin_gate=0.56,
        boss_hp_gate=0.48,
        boss_pwin_gate=0.80,
        max_searches_per_episode=7,
        cvar_alpha=0.50,
        cvar_weight=0.55,
        prior_coef=0.06,
    )
    print(f"=== [V2.3 Stage 2] Evaluating on {len(val_seeds)} Validation Seeds ===", flush=True)
    val_base_eps, _ = evaluate_panel_v22(
        m,
        val_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=args.envs,
        jsonl_path=out_dir / "val100_baseline.jsonl",
        reuse_cached_jsonl=True,
        label="Val-Official27M",
    )

    cand_alpha = 0.45
    val_v23_eps, val_v23_pref = evaluate_panel_v22(
        m,
        val_seeds,
        ascension=ascension,
        adapter=adapter,
        alpha=cand_alpha,
        gate_cfg=gate_cfg,
        envs=args.envs,
        jsonl_path=out_dir / "val50_v23_a45.jsonl",
        label=f"Val-V2.3(a={cand_alpha})",
    )
    # 若 alpha=0.45 在验证集出现任何胜场退化则自动回退评估保守权重 alpha=0.25 (严格在 Val 上决定!)
    val_base_w = sum(1 for e in val_base_eps if e["win"])
    val_v23_w = sum(1 for e in val_v23_eps if e["win"])
    selected_alpha = cand_alpha
    if val_v23_w < val_base_w:
        print(f"  [Val Guard] alpha={cand_alpha} had {val_v23_w}/{len(val_seeds)} < {val_base_w}; testing conservative alpha=0.25 on Val", flush=True)
        eps_25, pref_25 = evaluate_panel_v22(
            m,
            val_seeds,
            ascension=ascension,
            adapter=adapter,
            alpha=0.25,
            gate_cfg=gate_cfg,
            envs=args.envs,
            jsonl_path=out_dir / "val50_v23_a25.jsonl",
            label="Val-V2.3(a=0.25)",
        )
        if sum(1 for e in eps_25 if e["win"]) >= val_v23_w:
            selected_alpha = 0.25
            val_v23_eps, val_v23_pref = eps_25, pref_25
            val_v23_w = sum(1 for e in val_v23_eps if e["win"])

    val_full_eps = evaluate_boss_cvar_panel_from_prefixes(
        m,
        val_v23_eps,
        val_v23_pref,
        ascension=ascension,
        adapter=adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        label="Val-Full-V2.3+CVaR",
        max_search_workers=args.search_workers,
    )
    val_full_w = sum(1 for e in val_full_eps if e["win"])

    frozen_v23 = {
        "version": "v2.3_macro_shaped",
        "selected_on_split": "val",
        "n_val_seeds": len(val_seeds),
        "adapter_ckpt": str(v23_ckpt_path),
        "selected_v23_alpha": selected_alpha,
        "shaping_config": shaping_cfg.__dict__,
        "boss_gate_config": gate_cfg.__dict__,
        "val_wins": {"official_27m": val_base_w, "v23_adapter": val_v23_w, "v23_plus_cvar": val_full_w},
    }
    (out_dir / "val_v23_frozen_config.json").write_text(json.dumps(frozen_v23, indent=2, ensure_ascii=False), encoding="utf-8")

    # ===================== STAGE 3: HELD-OUT BLIND TEST (80 SEEDS, LOCKED) =====================
    print(f"=== [V2.3 Stage 3] Locked Final Showdown on {len(test_seeds)} Blind Test Seeds ===", flush=True)
    test_arm_a_eps, _ = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=args.envs,
        jsonl_path=out_dir / "test200_arm_a_baseline.jsonl",
        reuse_cached_jsonl=True,
        label="Test-ArmA-Official27M",
    )

    test_arm_b_eps, test_arm_b_pref = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        envs=args.envs,
        jsonl_path=out_dir / "test80_v23_arm_b.jsonl",
        label=f"Test-ArmB-V2.3(a={selected_alpha})",
    )

    test_arm_c_eps = evaluate_boss_cvar_panel_from_prefixes(
        m,
        test_arm_b_eps,
        test_arm_b_pref,
        ascension=ascension,
        adapter=adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        label="Test-ArmC-FullV2.3+CVaR",
        max_search_workers=args.search_workers,
    )

    n_te = len(test_seeds)
    wa = sum(1 for e in test_arm_a_eps if e["win"])
    wb = sum(1 for e in test_arm_b_eps if e["win"])
    wc = sum(1 for e in test_arm_c_eps if e["win"])

    prev_4_losses = ["PBR6BF8JAYB9", "4G72DUPCF941", "Q4SGAJZ7UQ87", "KVS8QK2HBRCH"]
    map_a = {e["seed"]: e for e in test_arm_a_eps}
    map_b = {e["seed"]: e for e in test_arm_b_eps}
    map_c = {e["seed"]: e for e in test_arm_c_eps}
    focus_seeds_audit = {
        sd: {
            "official_27m": {"win": map_a[sd]["win"], "floor": map_a[sd]["floor"]},
            "v23_adapter_only": {"win": map_b[sd]["win"], "floor": map_b[sd]["floor"]},
            "v23_plus_boss_cvar": {"win": map_c[sd]["win"], "floor": map_c[sd]["floor"]},
        }
        for sd in prev_4_losses
        if sd in map_a
    }

    full_report = {
        "experiment": "V2.3_5Item_Macro_Shaped_Strict_210_Split",
        "zero_leakage_verified": True,
        "shaping_rules_active": {
            "1_tiered_curse_potential": True,
            "2_pre_boss_potion_conservation_with_lethal_exempt": True,
            "3_dynamic_deck_bloat_and_duplicate_penalty": True,
            "4_elite_bonus_act1_only_act23_zero": {"act1": shaping_cfg.act1_elite_bonus, "act2_act3": shaping_cfg.act23_elite_bonus},
            "5_lowered_attrition_and_aux_losses": {
                "hp_coef": shaping_cfg.hp_coef,
                "vf_coef": shaping_cfg.vf_coef,
                "fut_coef": shaping_cfg.fut_coef,
                "kl_coef": shaping_cfg.kl_coef,
            },
        },
        "stage1_train80": {
            "n_train_seeds": len(train_seeds),
            "rescued_train_hard_seeds": rescued_train_seeds,
            "warmstart_metrics": warm_metrics,
            "final_rl_metrics": final_metrics,
        },
        "stage2_val50": {
            "n_val_seeds": len(val_seeds),
            "selected_alpha": selected_alpha,
            "official_27m_wins": val_base_w,
            "v23_adapter_wins": val_v23_w,
            "v23_plus_boss_cvar_wins": val_full_w,
            "vs_official_mcnemar": exact_mcnemar_paired(val_base_eps, val_full_eps),
        },
        "stage3_blind_test80": {
            "n_test_seeds": n_te,
            "arm_a_official_27m": {
                "wins": wa,
                "losses": n_te - wa,
                "win_rate": round(wa / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wa, n_te),
            },
            "arm_b_v23_macro_adapter": {
                "alpha": selected_alpha,
                "wins": wb,
                "losses": n_te - wb,
                "win_rate": round(wb / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wb, n_te),
                "vs_official_mcnemar": exact_mcnemar_paired(test_arm_a_eps, test_arm_b_eps),
                "loss_episodes": [e for e in test_arm_b_eps if not e["win"]],
            },
            "arm_c_full_v23_plus_boss_cvar": {
                "wins": wc,
                "losses": n_te - wc,
                "win_rate": round(wc / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wc, n_te),
                "vs_official_mcnemar": exact_mcnemar_paired(test_arm_a_eps, test_arm_c_eps),
                "vs_v23_only_mcnemar": exact_mcnemar_paired(test_arm_b_eps, test_arm_c_eps),
                "loss_episodes": [e for e in test_arm_c_eps if not e["win"]],
            },
            "previous_4_blind_losses_audit": focus_seeds_audit,
        },
        "elapsed_s": round(time.time() - t_all, 2),
    }

    rep_p = res_dir / "v23_macro_shaped_210_report.json"
    rep_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(full_report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
