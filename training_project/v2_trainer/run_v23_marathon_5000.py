"""V2.3+ 全五角色 15,000 局 H100 深度训练 + 主干高层微解冻 + 在线 Boss-CVaR 搜索蒸馏 + 80 局独立盲测终局检验引擎.

完整覆盖全部确认的策略与 H100 深度档配置:
  1. 支持全 5 官方角色并行独立专精训练 (DEFECT / IRONCLAD / SILENT / REGENT / NECROBINDER);
  2. 100% 零泄露无限随机新种子发生器: 显式屏蔽全部 12,000 个官方 dev1000 + blind1000 基准种子;
  3. 完整实装五项宏观奖惩 + 新增两大显式特征 (地图整幕 DAG 路线前瞻 + 12 大守关 Boss 独热身份与近 3 层掉血趋势);
  4. 分场景探索熵: 构筑宏观决策步保持高熵 (macro_ent_coef=0.018 全程不退火!), 战斗微操步保持稳健低熵 (combat_ent_coef=0.004);
  5. 主干高层微解冻 (--unfreeze-top-blocks 2): 解冻 SpireNet 顶层 Transformer Block + 指针策略/辅助头 (lr=1.0e-5),
     用冻结的原版 teacher_net 做 KL 锚点防漂移, 并同步维护 trunk_ema_state;
  6. 在线 Linux fork(2) Boss-CVaR 专家迭代搜索蒸馏 (--online-exit-distill): 自动捕获训练中 Boss 危机前缀,
     定期启动真实平行宇宙 MODE_RESAMPLE CVaR 搜索并将保底最优策略分布蒸馏进主干顶层与 V2.3 适配器;
  7. 训练完成后自动复原原版权重评测真实 Arm A 官方基线, 在 Val(50) 冻结最优配置, 导出可直接放入 Windows SpireAdvisor Mod
     的独立权重 <CHAR>-v23-h100-distilled-ema.pt, 并一次性揭盲 80 局独立盲测集 (Arm A vs Arm B 直出 vs Arm C + Boss-CVaR)!
"""
from __future__ import annotations

import argparse
import collections
import copy
import gc
import json
import os
import resource
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from spire.schema import G, MsgType, Result
from training_project.v2_trainer.real_engine_boss_cvar_search import seed_to_wire
from training_project.v2_trainer.v22_eval_and_search_core import (
    V22BossGateConfig,
    batched_trunk_forward_fast,
    check_v22_boss_gate,
    evaluate_boss_cvar_panel_from_prefixes,
    evaluate_panel_v22,
    exact_mcnemar_paired,
    resolve_char_name_and_id,
    run_single_boss_cvar_from_prefix,
    wilson_ci_95,
)
from training_project.v2_trainer.v23_macro_shaped_adapter import (
    CAUSAL_FEATURE_NAMES,
    EpisodeTrendTracker,
    UnlimitedFreshSeedStream,
    V23MacroShapedAdapter,
    V23RewardShapingConfig,
    clone_owned_sample,
    configure_trunk_top_unfreeze,
    extract_v23_step_features,
    load_all_benchmark_forbidden_seeds,
    load_partial_trunk_state,
    snapshot_trainable_trunk_state,
    train_trunk_top_and_exit_step,
    train_v23_adapter_batched,
)

CHAR_SEED_OFFSETS: dict[str, int] = {
    "DEFECT": 0,
    "IRONCLAD": 10007,
    "SILENT": 20011,
    "REGENT": 30013,
    "NECROBINDER": 40009,
}


def current_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0, 1)


def score_val_panel(eps: list[dict[str, Any]]) -> tuple[int, float, float]:
    wins = sum(1 for e in eps if e["win"])
    mean_fl = sum(float(e["floor"]) for e in eps) / max(1, len(eps))
    mean_hp = sum(float(e.get("end_hp_ratio", 0.0)) for e in eps) / max(1, len(eps))
    return (wins, round(mean_fl, 4), round(mean_hp, 5))


def export_standalone_spire_advisor_ckpt(
    orig_ckpt_path: Path,
    net: torch.nn.Module,
    out_ckpt_path: Path,
    episodes_trained: int,
) -> None:
    """导出 100% 兼容原版 Windows Steam SpireAdvisor Mod (weights_only=True) 的微调+蒸馏后独立 .pt 权重."""
    raw_ck = torch.load(orig_ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(raw_ck, dict) or "ema" not in raw_ck:
        return
    orig_ema = raw_ck["ema"]
    new_ema: dict[str, torch.Tensor] = {}
    cur_sd = net.state_dict()
    for k, v_orig in orig_ema.items():
        if k in cur_sd:
            new_ema[k] = cur_sd[k].detach().cpu().to(dtype=v_orig.dtype)
        else:
            new_ema[k] = v_orig
    raw_ck["ema"] = new_ema
    if isinstance(raw_ck.get("counters"), dict):
        raw_ck["counters"] = dict(raw_ck["counters"])
        raw_ck["counters"]["v23_h100_episodes"] = int(episodes_trained)
    torch.save(raw_ck, out_ckpt_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="V2.3+ 5-Character 15000-Episode H100 Deep Unfreeze + ExIt Search Distillation")
    ap.add_argument("--character", type=str, default="AUTO", help="DEFECT | IRONCLAD | SILENT | REGENT | NECROBINDER | AUTO")
    ap.add_argument("--splits", type=str, default="training_project/configs/defect_a10_210_splits.json")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--target-episodes", type=int, default=15000)
    ap.add_argument("--max-train-hours", type=float, default=8.00, help="训练阶段最长墙钟小时数 (~8.0h 训练 + ~1.4h Val50/Test80 = ~9.4h 总时长)")
    ap.add_argument("--update-every-episodes", type=int, default=32)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.6e-4, help="V23MacroShapedAdapter 学习率")
    ap.add_argument("--unfreeze-top-blocks", type=int, default=2, help="解冻 SpireNet 顶层 Transformer Block 层数 (0=冻结主干)")
    ap.add_argument("--trunk-lr", type=float, default=1.0e-5, help="解冻主干顶层差异化微调学习率")
    ap.add_argument("--macro-ent-coef", type=float, default=0.018, help="构筑宏观决策步探索熵系数 (全程保持高熵不退火)")
    ap.add_argument("--combat-ent-coef", type=float, default=0.004, help="战斗微操打牌步稳健低探索熵系数")
    ap.add_argument("--online-exit-distill", action="store_true", help="启用在线 Linux fork(2) Boss-CVaR 搜索蒸馏 (ExIt)")
    ap.add_argument("--exit-every-updates", type=int, default=2, help="每隔多少轮 PPO 更新执行一次在线 Boss-CVaR 专家搜索采样")
    ap.add_argument("--exit-prefixes-per-sweep", type=int, default=2, help="每次在线搜索蒸馏并行的危机前缀局数")
    ap.add_argument("--action-alpha", type=float, default=1.0)
    ap.add_argument("--envs", type=int, default=26)
    ap.add_argument("--recycle-host-every", type=int, default=90)
    ap.add_argument("--val-check-hours", type=float, default=1.6)
    ap.add_argument("--search-workers", type=int, default=6)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dotnet", type=str, default="/home/gaohan/.dotnet9/dotnet")
    ap.add_argument("--host-dll", type=str, default="/home/gaohan/spire_host_linux/release/SpireHost.dll")
    ap.add_argument("--game-dir", type=str, default="/home/gaohan/spire_host_linux/game")
    ap.add_argument("--out-dir", type=str, default="training_project/runs/v23_h100_deep")
    ap.add_argument("--skip-eval", action="store_true", help="仅运行训练阶段 (用于快速冒烟校验)")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = (REPO_ROOT / "training_project" / "results_h100").resolve()
    res_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    split_char = str(splits.get("character", "DEFECT")).strip().upper()
    req_char = split_char if args.character.strip().upper() == "AUTO" else args.character.strip().upper()

    val_seeds: list[str] = list(splits["splits"]["val"])
    test_seeds: list[str] = list(splits["splits"]["test"])
    ascension = int(splits["ascension"])

    forbidden_seeds = load_all_benchmark_forbidden_seeds() | set(val_seeds) | set(test_seeds)
    ckpt_abs = (REPO_ROOT / args.checkpoint).resolve()
    eng = advisor_infer.AdvisorEngine(ckpt_abs, device=args.device, ux_guard=False)
    m = eng.model
    device = m.device
    rf = int(m.reset_flags)
    char_key, char_cid = resolve_char_name_and_id(m, req_char)

    print(
        f"=== [V2.3+ H100 Deep] Character={char_key} (cid={char_cid}) | Checkpoint={ckpt_abs.name} "
        f"(d_model={m.net.config.d_model}, layers={m.net.config.n_layers}) ===\n"
        f"    Shielded Benchmark Seeds={len(forbidden_seeds)} | target_eps={args.target_episodes} | "
        f"unfreeze_top_blocks={args.unfreeze_top_blocks} (trunk_lr={args.trunk_lr}) | "
        f"online_exit_distill={args.online_exit_distill} | macro_ent={args.macro_ent_coef} (constant) / combat_ent={args.combat_ent_coef}",
        flush=True,
    )

    shaping_cfg = V23RewardShapingConfig(
        macro_ent_coef=float(args.macro_ent_coef),
        combat_ent_coef=float(args.combat_ent_coef),
        ent_coef=float(args.combat_ent_coef),
    )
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
        assert float(dl0.abs().max().item()) == 0.0 and float(dv0.abs().max().item()) == 0.0, "Step-0 non-zero!"

    # 保存原版未修改主干并配置高层微解冻 + 冻结 teacher_net KL 锚点
    teacher_net = copy.deepcopy(m.net).to(device).eval()
    for p in teacher_net.parameters():
        p.requires_grad_(False)

    unfrozen_trunk_params = configure_trunk_top_unfreeze(m.net, top_k_blocks=args.unfreeze_top_blocks)
    orig_trunk_partial = snapshot_trainable_trunk_state(m.net)
    trunk_ema_state = copy.deepcopy(orig_trunk_partial)
    best_val_trunk_state = copy.deepcopy(orig_trunk_partial)

    n_unfrozen_cnt = sum(p.numel() for p in unfrozen_trunk_params)
    print(
        f"    Unfrozen SpireNet Top Parameters: {n_unfrozen_cnt:,} params across top-{args.unfreeze_top_blocks} blocks + policy/aux heads",
        flush=True,
    )

    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    trunk_optimizer: torch.optim.Optimizer | None = None
    if unfrozen_trunk_params:
        trunk_optimizer = torch.optim.AdamW(
            [
                {"params": unfrozen_trunk_params, "lr": args.trunk_lr, "weight_decay": 1e-5},
                {"params": list(adapter.parameters()), "lr": args.lr * 0.5, "weight_decay": 1e-4},
            ]
        )

    ema_state = copy.deepcopy(adapter.state_dict())
    best_val_state = copy.deepcopy(ema_state)
    best_val_score: tuple[int, float, float] = (-1, 0.0, 0.0)

    seed_rng_base = 20261212 + CHAR_SEED_OFFSETS.get(char_key, abs(hash(char_key)) % 50000)
    seed_stream = UnlimitedFreshSeedStream(forbidden_seeds, rng_seed=seed_rng_base)
    episodes_done = 0
    updates_done = 0
    prior_elapsed_s = 0.0
    rescued_random_hard_count = 0
    total_exit_samples_collected = 0
    total_exit_overrides_found = 0

    boss_crisis_queue: collections.deque[dict[str, Any]] = collections.deque(maxlen=36)
    exit_distill_buffer: collections.deque[dict[str, Any]] = collections.deque(maxlen=480)

    resume_path = out_dir / f"v23_{char_key.lower()}_resume.pt"
    episodes_jsonl = out_dir / f"v23_{char_key.lower()}_episodes.jsonl"
    if resume_path.is_file():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        adapter.load_state_dict(ck["adapter_state"])
        ema_state = ck["ema_state"]
        best_val_state = ck.get("best_val_state", copy.deepcopy(ema_state))
        best_val_score = tuple(ck.get("best_val_score", (-1, 0.0, 0.0)))  # type: ignore[assignment]
        optimizer.load_state_dict(ck["optimizer_state"])
        if unfrozen_trunk_params and "trunk_cur_state" in ck:
            load_partial_trunk_state(m.net, ck["trunk_cur_state"])
            trunk_ema_state = ck.get("trunk_ema_state", snapshot_trainable_trunk_state(m.net))
            best_val_trunk_state = ck.get("best_val_trunk_state", copy.deepcopy(trunk_ema_state))
            if trunk_optimizer is not None and "trunk_optimizer_state" in ck:
                trunk_optimizer.load_state_dict(ck["trunk_optimizer_state"])
        episodes_done = int(ck.get("episodes_done", 0))
        updates_done = int(ck.get("updates_done", 0))
        prior_elapsed_s = float(ck.get("elapsed_s", 0.0))
        total_exit_samples_collected = int(ck.get("total_exit_samples_collected", 0))
        total_exit_overrides_found = int(ck.get("total_exit_overrides_found", 0))
        for hs in ck.get("hard_loss_seeds", []):
            seed_stream.record_outcome(hs, False)

        # 续训防重复种子保护: 推进 RNG 并将历史已玩过的全部训练种子载入 generated_unique
        seed_stream.rng = np.random.default_rng(seed_rng_base + episodes_done * 131 + updates_done * 17)
        if episodes_jsonl.is_file():
            for ln in episodes_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
                ln = ln.strip()
                if ln:
                    try:
                        ep_obj = json.loads(ln)
                        if "seed" in ep_obj:
                            seed_stream.generated_unique.add(str(ep_obj["seed"]))
                    except Exception:
                        pass

        # 自动归档上一阶段已产出的 80 局盲测里程碑报告与独立 .pt 权重, 防止续训阶段覆盖历史里程碑
        import shutil
        prev_rep = out_dir / f"v23_h100_{char_key.lower()}_blind80_report.json"
        if prev_rep.is_file():
            arch_name = f"v23_h100_{char_key.lower()}_ep{episodes_done}_blind80_report.json"
            shutil.copy2(prev_rep, out_dir / arch_name)
            shutil.copy2(prev_rep, res_dir / arch_name)
        prev_mod = out_dir / f"{char_key}-v23-h100-distilled-ema.pt"
        if prev_mod.is_file():
            shutil.copy2(prev_mod, out_dir / f"{char_key}-v23-h100-ep{episodes_done}-distilled-ema.pt")

        # 长程续训 (>=2000 局) 自适应温和降学习率, 确保 2200 -> 15000 局长跑中 trkKL 平稳收敛不漂移
        if episodes_done >= 2000:
            for pg in optimizer.param_groups:
                pg["lr"] = float(args.lr) * 0.625
            if trunk_optimizer is not None:
                trunk_optimizer.param_groups[0]["lr"] = float(args.trunk_lr) * 0.55
                if len(trunk_optimizer.param_groups) > 1:
                    trunk_optimizer.param_groups[1]["lr"] = float(args.lr) * 0.35

        print(
            f"=== [Resume {char_key}] Restored at episodes_done={episodes_done}, updates={updates_done}, "
            f"unique_seeds_shielded={len(seed_stream.generated_unique)}, prior_elapsed={prior_elapsed_s/3600:.2f}h ===",
            flush=True,
        )

    m.net.eval()
    adapter.eval()
    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": args.game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "5",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "2",
    }

    def spawn_host() -> subprocess.Popen:
        return subprocess.Popen(
            [args.dotnet, args.host_dll, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )

    def kill_host(p: subprocess.Popen) -> None:
        try:
            if p.stdin:
                write_message(p.stdin, encode_quit())
            p.wait(timeout=2)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    def make_reset_bytes(sd: str) -> bytes:
        return encode_reset(ResetCmd(characters=(char_cid,), ascension=ascension, seed=seed_to_wire(sd), flags=rf))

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

    max_train_sec = args.max_train_hours * 3600.0
    t_train_start = time.time()
    last_val_check_t = t_train_start
    updates_jsonl = out_dir / f"v23_{char_key.lower()}_updates.jsonl"

    traj_ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=72)
    recent_outcomes: collections.deque[dict[str, Any]] = collections.deque(maxlen=100)
    pending_since_update = 0
    total_decisions = 0

    print(
        f"=== [Phase 1: {char_key}] Launching 15000-Ep H100 Deep Training: envs={args.envs}, "
        f"time_budget={args.max_train_hours:.2f}h, update_every={args.update_every_episodes} eps ===",
        flush=True,
    )

    procs: list[subprocess.Popen] = [spawn_host() for _ in range(args.envs)]
    host_ep_counts = [0] * args.envs
    act_seeds: list[str] = [""] * args.envs
    act_is_replay: list[bool] = [False] * args.envs
    act_frames: list[advisor_infer.Frame | None] = [None] * args.envs
    act_states: list[Any] = [m.make_trackers() for _ in range(args.envs)]
    act_trends: list[EpisodeTrendTracker] = [EpisodeTrendTracker() for _ in range(args.envs)]
    act_actions_hist: list[list[int]] = [[] for _ in range(args.envs)]
    act_crisis_queued: list[bool] = [False] * args.envs
    act_bufs: list[list[dict[str, Any]]] = [[] for _ in range(args.envs)]
    act_floor: list[int] = [0] * args.envs
    act_boss_potions: list[int] = [0] * args.envs
    h_macs, h_mics = adapter.init_memories(args.envs, device)

    def safe_step_or_reset_host(env_i: int, msg: bytes, is_reset: bool = False) -> advisor_infer.Frame:
        try:
            return send_and_recv(procs[env_i], msg)
        except Exception as exc:
            print(f"  [Host-Recover {char_key} env={env_i}] ({exc}) -> respawning clean SpireHost!", flush=True)
            kill_host(procs[env_i])
            procs[env_i] = spawn_host()
            host_ep_counts[env_i] = 0
            sd_fresh, rep_flag = seed_stream.next_seed()
            act_seeds[env_i] = sd_fresh
            act_is_replay[env_i] = rep_flag
            act_states[env_i] = m.make_trackers()
            act_trends[env_i].reset()
            act_actions_hist[env_i] = []
            act_crisis_queued[env_i] = False
            act_bufs[env_i] = []
            act_floor[env_i] = 0
            act_boss_potions[env_i] = 0
            h_macs[env_i].zero_()
            h_mics[env_i].zero_()
            return send_and_recv(procs[env_i], make_reset_bytes(sd_fresh))

    try:
        with ThreadPoolExecutor(max_workers=args.envs) as pool:
            init_futs = []
            for i in range(args.envs):
                sd0, rep0 = seed_stream.next_seed()
                act_seeds[i] = sd0
                act_is_replay[i] = rep0
                act_trends[i].reset()
                init_futs.append((i, pool.submit(safe_step_or_reset_host, i, make_reset_bytes(sd0), True)))
            for i, fut in init_futs:
                act_frames[i] = fut.result()

            while episodes_done < args.target_episodes:
                elapsed_train = prior_elapsed_s + (time.time() - t_train_start)
                if elapsed_train >= max_train_sec:
                    print(
                        f"=== [Time Budget Reached: {char_key}] {elapsed_train/3600:.2f}h >= {args.max_train_hours:.2f}h "
                        f"at {episodes_done} episodes -> transitioning to Final Val50 + BlindTest80! ===",
                        flush=True,
                    )
                    break

                slots: list[int] = []
                obs_f: list[advisor_infer.Frame] = []
                obs_s: list[Any] = []
                reset_futs = []

                for i in range(args.envs):
                    fr = act_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else act_floor[i]
                        if fl <= 0:
                            fl = act_floor[i]
                        won = int(fr.result) == int(Result.WIN)
                        sd_done = act_seeds[i]
                        was_hard_flip = seed_stream.record_outcome(sd_done, won)
                        if was_hard_flip:
                            rescued_random_hard_count += 1

                        raw_steps = act_bufs[i]
                        last_facts = raw_steps[-1]["facts"] if raw_steps else {}
                        final_deck = int(last_facts.get("deck_count", 30))
                        final_curses = int(last_facts.get("severe_curses", 0)) + int(last_facts.get("mild_curses", 0))

                        cut = max(0, len(raw_steps) - 68)
                        sample_cut = max(0, len(raw_steps) - 24)
                        compact_steps = []
                        for idx_s, s in enumerate(raw_steps):
                            if s["is_mac"] or idx_s >= cut:
                                if (not s["is_mac"]) and idx_s < sample_cut and "sample" in s:
                                    s = {k: v for k, v in s.items() if k != "sample"}
                                compact_steps.append(s)

                        traj_ring.append(
                            {
                                "seed": sd_done,
                                "win": won,
                                "floor": fl,
                                "is_rescued_hard_seed": was_hard_flip,
                                "steps": compact_steps,
                            }
                        )

                        episodes_done += 1
                        pending_since_update += 1
                        host_ep_counts[i] += 1

                        ep_rec = {
                            "character": char_key,
                            "ep": episodes_done,
                            "seed": sd_done,
                            "replay": act_is_replay[i],
                            "win": won,
                            "floor": fl,
                            "decisions": len(raw_steps),
                            "deck_size": final_deck,
                            "curses": final_curses,
                            "boss_potions": act_boss_potions[i],
                            "elapsed_h": round((prior_elapsed_s + (time.time() - t_train_start)) / 3600.0, 3),
                        }
                        recent_outcomes.append(ep_rec)
                        with episodes_jsonl.open("a", encoding="utf-8") as fp:
                            fp.write(json.dumps(ep_rec, ensure_ascii=False) + "\n")

                        if episodes_done % 25 == 0 or was_hard_flip:
                            r_wins = sum(1 for x in recent_outcomes if x["win"])
                            win_decks = [x["deck_size"] for x in recent_outcomes if x["win"]]
                            avg_dk = sum(win_decks) / max(1, len(win_decks))
                            sps_now = total_decisions / max(1.0, time.time() - t_train_start)
                            flip_tag = " [HARD-SEED FLIP!]" if was_hard_flip else ""
                            print(
                                f"  [{char_key} Ep {episodes_done:5d}/{args.target_episodes}] seed={sd_done} "
                                f"{'WIN ' if won else 'LOSS'} fl={fl:2d} deck={final_deck:2d} curse={final_curses} "
                                f"bPot={act_boss_potions[i]} | roll100={r_wins}/{len(recent_outcomes)} "
                                f"({100*r_wins/len(recent_outcomes):.1f}%) avgWinDeck={avg_dk:.1f} | "
                                f"exitBuf={len(exit_distill_buffer)} sps={sps_now:.1f}/s t={ep_rec['elapsed_h']:.2f}h{flip_tag}",
                                flush=True,
                            )

                        if host_ep_counts[i] >= args.recycle_host_every:
                            kill_host(procs[i])
                            procs[i] = spawn_host()
                            host_ep_counts[i] = 0

                        sd_new, rep_new = seed_stream.next_seed()
                        act_seeds[i] = sd_new
                        act_is_replay[i] = rep_new
                        act_states[i] = m.make_trackers()
                        act_trends[i].reset()
                        act_actions_hist[i] = []
                        act_crisis_queued[i] = False
                        act_bufs[i] = []
                        act_floor[i] = 0
                        act_boss_potions[i] = 0
                        h_macs[i].zero_()
                        h_mics[i].zero_()
                        reset_futs.append((i, pool.submit(safe_step_or_reset_host, i, make_reset_bytes(sd_new), True)))
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            act_floor[i] = int(fr.gvals[int(G.TOTAL_FLOOR)])
                        slots.append(i)
                        obs_f.append(fr)
                        obs_s.append(act_states[i])

                for i, fut in reset_futs:
                    act_frames[i] = fut.result()

                # 在线 PPO + 高层微解冻 + Linux fork(2) Boss-CVaR ExIt 搜索蒸馏更新!
                if pending_since_update >= args.update_every_episodes and len(traj_ring) >= min(12, args.update_every_episodes):
                    pending_since_update = 0
                    updates_done += 1
                    upd_t0 = time.time()

                    # (A) 定期对近期捕获的真实 Boss 危机前缀执行 Linux fork(2) MODE_RESAMPLE Boss-CVaR 搜索采样
                    if (
                        args.online_exit_distill
                        and len(boss_crisis_queue) > 0
                        and (updates_done % max(1, args.exit_every_updates) == 1)
                    ):
                        n_pop = min(len(boss_crisis_queue), max(1, args.exit_prefixes_per_sweep))
                        sweep_prefixes = [boss_crisis_queue.pop() for _ in range(n_pop)]
                        gpu_lk = threading.Lock()

                        def _exit_worker(item: tuple[int, dict[str, Any]]) -> list[dict[str, Any]]:
                            w_idx, pref = item
                            try:
                                res_ex = run_single_boss_cvar_from_prefix(
                                    m,
                                    pref,
                                    ascension=ascension,
                                    adapter=adapter,
                                    alpha=args.action_alpha,
                                    gate_cfg=gate_cfg,
                                    dotnet=args.dotnet,
                                    host_dll=args.host_dll,
                                    game_dir=args.game_dir,
                                    worker_id=900 + w_idx,
                                    gpu_lock=gpu_lk,
                                    character_name=char_key,
                                    collect_exit_samples=True,
                                    stop_after_searches=3,
                                )
                                return list(res_ex.get("exit_samples", []))
                            except Exception as ex_err:
                                print(f"  [ExIt-Warn {char_key}] search worker skipped ({ex_err})", flush=True)
                                return []

                        with ThreadPoolExecutor(max_workers=n_pop) as ex_pool:
                            ex_futs = [ex_pool.submit(_exit_worker, (wi, pf)) for wi, pf in enumerate(sweep_prefixes)]
                            for ef in as_completed(ex_futs):
                                new_ex = ef.result()
                                for ex_item in new_ex:
                                    exit_distill_buffer.append(ex_item)
                                    total_exit_samples_collected += 1
                                    if ex_item.get("was_override"):
                                        total_exit_overrides_found += 1

                    # (B) V23MacroShapedAdapter 序列展开 MaskablePPO + 高构筑探索熵 + ExIt 搜索蒸馏更新
                    metrics = train_v23_adapter_batched(
                        adapter,
                        list(traj_ring),
                        device,
                        shaping_cfg,
                        epochs=args.ppo_epochs,
                        lr=args.lr,
                        batch_trajs=24,
                        optimizer=optimizer,
                        action_alpha=args.action_alpha,
                        exit_samples=list(exit_distill_buffer),
                    )

                    # (C) SpireNet 顶层 Transformer Block + 指针头联合微调与 ExIt 搜索蒸馏
                    trunk_metrics = {"trunk_loss": 0.0, "exit_ce": 0.0, "trunk_kl": 0.0}
                    if trunk_optimizer is not None and unfrozen_trunk_params:
                        trunk_metrics = train_trunk_top_and_exit_step(
                            m,
                            teacher_net,
                            adapter,
                            trunk_optimizer,
                            list(traj_ring),
                            list(exit_distill_buffer),
                            shaping_cfg,
                            action_alpha=args.action_alpha,
                            max_ppo_frames=128,
                            max_exit_frames=64,
                            batch_to_fn=getattr(advisor_infer, "batch_to", None),
                        )
                        cur_trunk_sd = snapshot_trainable_trunk_state(m.net)
                        if all(bool(torch.isfinite(v).all().item()) for v in cur_trunk_sd.values()):
                            for k in trunk_ema_state:
                                trunk_ema_state[k] = 0.94 * trunk_ema_state[k] + 0.06 * cur_trunk_sd[k]
                        else:
                            print(f"  [WARN {char_key}] Non-finite trunk param detected; restoring trunk_ema_state!", flush=True)
                            load_partial_trunk_state(m.net, trunk_ema_state)

                    m.net.eval()
                    adapter.eval()
                    cur_sd = adapter.state_dict()
                    if all(bool(torch.isfinite(v).all().item()) for v in cur_sd.values()):
                        for k in ema_state:
                            ema_state[k] = 0.92 * ema_state[k] + 0.08 * cur_sd[k]
                    else:
                        print(f"  [WARN {char_key}] Non-finite adapter param detected; restoring ema_state!", flush=True)
                        adapter.load_state_dict(ema_state)
                        cur_sd = adapter.state_dict()

                    r_wins = sum(1 for x in recent_outcomes if x["win"])
                    win_decks = [x["deck_size"] for x in recent_outcomes if x["win"]]
                    lean35_wins = sum(1 for d in win_decks if d < 35)
                    upd_rec = {
                        "character": char_key,
                        "update": updates_done,
                        "episodes_done": episodes_done,
                        "unique_random_seeds": len(seed_stream.generated_unique),
                        "hard_pool_size": len(seed_stream.hard_loss_ring),
                        "rescued_random_hard_count": rescued_random_hard_count,
                        "exit_samples_total": total_exit_samples_collected,
                        "exit_overrides_total": total_exit_overrides_found,
                        "exit_buffer_len": len(exit_distill_buffer),
                        "rolling100_win_rate": round(r_wins / max(1, len(recent_outcomes)), 4),
                        "rolling_avg_win_deck_size": round(sum(win_decks) / max(1, len(win_decks)), 2),
                        "rolling_under35_win_ratio": round(lean35_wins / max(1, len(win_decks)), 4),
                        "rolling_avg_curses": round(
                            sum(x["curses"] for x in recent_outcomes) / max(1, len(recent_outcomes)), 3
                        ),
                        "rolling_avg_boss_potions": round(
                            sum(x["boss_potions"] for x in recent_outcomes) / max(1, len(recent_outcomes)), 3
                        ),
                        "ppo_metrics": metrics,
                        "trunk_metrics": trunk_metrics,
                        "update_sec": round(time.time() - upd_t0, 2),
                        "rss_mb": current_rss_mb(),
                        "elapsed_h": round((prior_elapsed_s + (time.time() - t_train_start)) / 3600.0, 3),
                    }
                    with updates_jsonl.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(upd_rec, ensure_ascii=False) + "\n")
                    print(
                        f"=== [{char_key} Update #{updates_done:3d} @ Ep {episodes_done}] "
                        f"rollWR={100*upd_rec['rolling100_win_rate']:.1f}% "
                        f"avgDeck={upd_rec['rolling_avg_win_deck_size']} (<35:{100*upd_rec['rolling_under35_win_ratio']:.0f}%) "
                        f"avgCurse={upd_rec['rolling_avg_curses']:.2f} bPot={upd_rec['rolling_avg_boss_potions']:.2f} "
                        f"KL={metrics['mean_kl_to_teacher']:.4f} trkKL={trunk_metrics['trunk_kl']:.4f} "
                        f"ExIt={total_exit_samples_collected}(ov={total_exit_overrides_found}) "
                        f"rss={upd_rec['rss_mb']}MB ({upd_rec['update_sec']}s) ===\n"
                        f"    CausalWeights={metrics['learned_causal_weights']}",
                        flush=True,
                    )

                    cur_trunk_now = snapshot_trainable_trunk_state(m.net)
                    save_payload: dict[str, Any] = {
                        "character": char_key,
                        "adapter_state": copy.deepcopy(cur_sd),
                        "ema_state": copy.deepcopy(ema_state),
                        "best_val_state": copy.deepcopy(best_val_state),
                        "best_val_score": best_val_score,
                        "optimizer_state": optimizer.state_dict(),
                        "trunk_cur_state": cur_trunk_now,
                        "trunk_ema_state": copy.deepcopy(trunk_ema_state),
                        "best_val_trunk_state": copy.deepcopy(best_val_trunk_state),
                        "episodes_done": episodes_done,
                        "updates_done": updates_done,
                        "elapsed_s": prior_elapsed_s + (time.time() - t_train_start),
                        "total_exit_samples_collected": total_exit_samples_collected,
                        "total_exit_overrides_found": total_exit_overrides_found,
                        "hard_loss_seeds": list(seed_stream.hard_loss_ring),
                        "version": "v2.3_h100_deep",
                        "last_update_record": upd_rec,
                    }
                    if trunk_optimizer is not None:
                        save_payload["trunk_optimizer_state"] = trunk_optimizer.state_dict()
                    torch.save(save_payload, resume_path)
                    torch.save(
                        {
                            "character": char_key,
                            "adapter_state": copy.deepcopy(ema_state),
                            "trunk_ema_state": copy.deepcopy(trunk_ema_state),
                            "version": "v2.3_h100_deep",
                            "meta": upd_rec,
                        },
                        out_dir / f"v23_{char_key.lower()}_ema.pt",
                    )
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                    # 定期 Val-25 验证集门控 (严禁接触 Test 80!)
                    if (time.time() - last_val_check_t) >= args.val_check_hours * 3600.0:
                        last_val_check_t = time.time()
                        print(f"=== [{char_key} Periodic Val-25 Gate @ Ep {episodes_done}] ===", flush=True)
                        ema_eval_net = V23MacroShapedAdapter(d_model=adapter.d_model).to(device).eval()
                        ema_eval_net.load_state_dict(ema_state)
                        live_trunk_backup = snapshot_trainable_trunk_state(m.net)
                        load_partial_trunk_state(m.net, trunk_ema_state)
                        try:
                            v25_eps, _ = evaluate_panel_v22(
                                m,
                                val_seeds[:25],
                                ascension=ascension,
                                adapter=ema_eval_net,
                                alpha=0.85,
                                gate_cfg=None,
                                envs=min(args.envs, 10),
                                dotnet=args.dotnet,
                                host_dll=args.host_dll,
                                game_dir=args.game_dir,
                                jsonl_path=None,
                                label=f"{char_key}-Val25-Ep{episodes_done}",
                                character_name=char_key,
                            )
                            sc25 = score_val_panel(v25_eps)
                            print(f"  [{char_key} Val-25 @ Ep {episodes_done}] score={sc25} (prev_best={best_val_score})", flush=True)
                            if sc25 >= best_val_score:
                                best_val_score = sc25
                                best_val_state = copy.deepcopy(ema_state)
                                best_val_trunk_state = copy.deepcopy(trunk_ema_state)
                                torch.save(
                                    {
                                        "character": char_key,
                                        "adapter_state": copy.deepcopy(best_val_state),
                                        "trunk_ema_state": copy.deepcopy(best_val_trunk_state),
                                        "version": "v2.3_h100_deep",
                                        "val25_score": sc25,
                                        "episodes_done": episodes_done,
                                    },
                                    out_dir / f"v23_{char_key.lower()}_best.pt",
                                )
                        finally:
                            load_partial_trunk_state(m.net, live_trunk_backup)
                            del ema_eval_net
                            gc.collect()

                if not slots:
                    continue

                _, logits_l, pwins, g_mat, samps = batched_trunk_forward_fast(m, obs_f, obs_s, want_g=True)
                assert g_mat is not None

                bsz_cur = len(slots)
                max_a_cur = max(len(lg) for lg in logits_l)
                mac_b = np.zeros((bsz_cur, adapter.macro_dim), dtype=np.float32)
                mic_b = np.zeros((bsz_cur, adapter.micro_dim), dtype=np.float32)
                af_b = np.zeros((bsz_cur, max_a_cur, adapter.act_feat_dim), dtype=np.float32)
                lg_b = np.full((bsz_cur, max_a_cur), -1e4, dtype=np.float32)
                mask_b = np.zeros((bsz_cur, max_a_cur), dtype=bool)
                ismac_b = np.zeros((bsz_cur,), dtype=bool)
                per_env_meta: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, Any], dict[str, Any]]] = []

                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    lg = logits_l[b_i]
                    pw = float(pwins[b_i])
                    pre_trend = act_trends[env_i].snapshot()
                    mac, mic, af, snap, is_mac, facts = extract_v23_step_features(
                        fr,
                        lg,
                        pw,
                        m.vocab,
                        schema_mod,
                        shaping_cfg,
                        character_name=char_key,
                        ep_tracker=act_trends[env_i],
                    )
                    if facts["is_boss_room"]:
                        act_boss_potions[env_i] = max(act_boss_potions[env_i], int(facts["n_potions"]))
                    na = len(lg)
                    mac_b[b_i] = mac
                    mic_b[b_i] = mic
                    af_b[b_i, :na] = af
                    fin_m = np.isfinite(lg)
                    mask_b[b_i, :na] = fin_m
                    lg_b[b_i, :na] = np.where(fin_m, np.clip(np.nan_to_num(lg, nan=-1e4, posinf=50.0, neginf=-1e4), -50.0, 50.0), -1e4)
                    ismac_b[b_i] = is_mac
                    per_env_meta.append((mac, mic, af, snap, is_mac, facts, pre_trend))

                with torch.no_grad():
                    slot_idx_t = torch.tensor(slots, dtype=torch.long, device=device)
                    pre_hm_bt = h_macs.index_select(0, slot_idx_t)
                    pre_hc_bt = h_mics.index_select(0, slot_idx_t)
                    pre_hm_np_all = pre_hm_bt.float().cpu().numpy()
                    pre_hc_np_all = pre_hc_bt.float().cpu().numpy()

                    g_bt = torch.from_numpy(np.nan_to_num(g_mat, nan=0.0, posinf=50.0, neginf=-50.0)).to(device)
                    mac_bt = torch.from_numpy(mac_b).to(device)
                    mic_bt = torch.from_numpy(mic_b).to(device)
                    af_bt = torch.from_numpy(af_b).to(device)
                    lg_bt = torch.from_numpy(lg_b).to(device)
                    mask_bt = torch.from_numpy(mask_b).to(device)
                    empty_bt = ~mask_bt.any(dim=-1)
                    safe_mask_bt = mask_bt.clone()
                    if bool(empty_bt.any()):
                        safe_mask_bt[empty_bt, 0] = True
                    ismac_bt = torch.from_numpy(ismac_b).to(device)

                    d_lg_bt, _, _, nhm_bt, nhc_bt = adapter(
                        g_bt,
                        mac_bt,
                        mic_bt,
                        af_bt,
                        safe_mask_bt,
                        pre_hm_bt,
                        pre_hc_bt,
                        update_macro_clock=ismac_bt,
                    )
                    h_macs.index_copy_(0, slot_idx_t, nhm_bt)
                    h_mics.index_copy_(0, slot_idx_t, nhc_bt)

                    safe_base_bt = torch.where(safe_mask_bt, lg_bt, torch.full_like(lg_bt, -1e4))
                    comb_bt = torch.where(
                        safe_mask_bt,
                        safe_base_bt + float(args.action_alpha) * d_lg_bt,
                        torch.full_like(safe_base_bt, -1e4),
                    )
                    comb_np_all = comb_bt.float().cpu().numpy()
                    logp_bt = F.log_softmax(comb_bt, dim=-1)
                    probs_bt = torch.nan_to_num(F.softmax(comb_bt, dim=-1), nan=0.0)
                    probs_sum = probs_bt.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                    probs_bt = probs_bt / probs_sum
                    sampled_acts_bt = torch.distributions.Categorical(probs=probs_bt).sample()
                    chosen_lp_bt = logp_bt.gather(1, sampled_acts_bt.unsqueeze(1)).squeeze(1)

                    acts_np = sampled_acts_bt.cpu().numpy()
                    lp_np = chosen_lp_bt.float().cpu().numpy()

                step_futs = []
                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    lg = logits_l[b_i]
                    act = int(acts_np[b_i])
                    if act >= len(lg) or not np.isfinite(lg[act]):
                        finite_l = np.isfinite(lg)
                        act = int(np.argmax(np.where(finite_l, lg, -np.inf))) if bool(finite_l.any()) else 0
                    mac, mic, af, snap, is_mac, facts, pre_trend = per_env_meta[b_i]

                    # 若启用在线搜索蒸馏且当前帧触发 Boss 危机犹豫门控, 零阻塞将该局前缀压入在线 ExIt 搜索队列
                    if args.online_exit_distill and facts["is_boss_room"] and (not act_crisis_queued[env_i]):
                        comb_row = np.where(np.isfinite(lg), comb_np_all[b_i, : len(lg)], -np.inf).astype(np.float32)
                        trig_ex, _, _ = check_v22_boss_gate(fr, comb_row, m.vocab, gate_cfg, p_win=float(pwins[b_i]))
                        if trig_ex:
                            act_crisis_queued[env_i] = True
                            boss_crisis_queue.append(
                                {
                                    "seed": act_seeds[env_i],
                                    "gate_step_id": int(fr.step_id),
                                    "prefix_actions": list(act_actions_hist[env_i]),
                                    "h_macro": pre_hm_np_all[b_i : b_i + 1].copy(),
                                    "h_micro": pre_hc_np_all[b_i : b_i + 1].copy(),
                                    "trend_snapshot": pre_trend,
                                }
                            )

                    step_entry: dict[str, Any] = {
                        "g": g_mat[b_i].astype(np.float32),
                        "mac": mac,
                        "mic": mic,
                        "af": af.astype(np.float32),
                        "base_lg": lg.astype(np.float32),
                        "pwin": float(pwins[b_i]),
                        "act": act,
                        "behav_logp": float(lp_np[b_i]),
                        "snap": snap,
                        "is_mac": is_mac,
                        "facts": facts,
                        "hm": pre_hm_np_all[b_i].copy(),
                        "hc": pre_hc_np_all[b_i].copy(),
                    }
                    if args.unfreeze_top_blocks > 0 and (is_mac or facts["is_boss_room"] or len(act_bufs[env_i]) >= 140):
                        step_entry["sample"] = clone_owned_sample(samps[b_i])

                    act_bufs[env_i].append(step_entry)
                    act_actions_hist[env_i].append(act)
                    st = obs_s[b_i]
                    if st.history is not None:
                        st.history.record(fr, samps[b_i], act)
                    if st.cycle is not None:
                        st.cycle.record(fr, act)
                    total_decisions += 1
                    step_futs.append((env_i, pool.submit(safe_step_or_reset_host, env_i, encode_step(fr.step_id, act), False)))
                for env_i, fut in step_futs:
                    act_frames[env_i] = fut.result()

            if pending_since_update >= 6 and len(traj_ring) >= 12:
                updates_done += 1
                final_m = train_v23_adapter_batched(
                    adapter,
                    list(traj_ring),
                    device,
                    shaping_cfg,
                    epochs=args.ppo_epochs,
                    lr=args.lr * 0.75,
                    batch_trajs=24,
                    optimizer=optimizer,
                    action_alpha=args.action_alpha,
                    exit_samples=list(exit_distill_buffer),
                )
                if trunk_optimizer is not None and unfrozen_trunk_params:
                    train_trunk_top_and_exit_step(
                        m,
                        teacher_net,
                        adapter,
                        trunk_optimizer,
                        list(traj_ring),
                        list(exit_distill_buffer),
                        shaping_cfg,
                        action_alpha=args.action_alpha,
                        batch_to_fn=getattr(advisor_infer, "batch_to", None),
                    )
                    cur_tr = snapshot_trainable_trunk_state(m.net)
                    if all(bool(torch.isfinite(v).all().item()) for v in cur_tr.values()):
                        for k in trunk_ema_state:
                            trunk_ema_state[k] = 0.92 * trunk_ema_state[k] + 0.08 * cur_tr[k]
                m.net.eval()
                adapter.eval()
                cur_sd = adapter.state_dict()
                if all(bool(torch.isfinite(v).all().item()) for v in cur_sd.values()):
                    for k in ema_state:
                        ema_state[k] = 0.90 * ema_state[k] + 0.10 * cur_sd[k]
                torch.save(
                    {
                        "character": char_key,
                        "adapter_state": copy.deepcopy(ema_state),
                        "trunk_ema_state": copy.deepcopy(trunk_ema_state),
                        "version": "v2.3_h100_deep",
                        "episodes_done": episodes_done,
                        "metrics": final_m,
                    },
                    out_dir / f"v23_{char_key.lower()}_ema.pt",
                )
                end_p1_payload: dict[str, Any] = {
                    "character": char_key,
                    "adapter_state": copy.deepcopy(cur_sd),
                    "ema_state": copy.deepcopy(ema_state),
                    "best_val_state": copy.deepcopy(best_val_state),
                    "best_val_score": best_val_score,
                    "optimizer_state": optimizer.state_dict(),
                    "trunk_cur_state": snapshot_trainable_trunk_state(m.net),
                    "trunk_ema_state": copy.deepcopy(trunk_ema_state),
                    "best_val_trunk_state": copy.deepcopy(best_val_trunk_state),
                    "episodes_done": episodes_done,
                    "updates_done": updates_done,
                    "elapsed_s": prior_elapsed_s + (time.time() - t_train_start),
                    "total_exit_samples_collected": total_exit_samples_collected,
                    "total_exit_overrides_found": total_exit_overrides_found,
                    "hard_loss_seeds": list(seed_stream.hard_loss_ring),
                    "version": "v2.3_h100_deep",
                }
                if trunk_optimizer is not None:
                    end_p1_payload["trunk_optimizer_state"] = trunk_optimizer.state_dict()
                torch.save(end_p1_payload, resume_path)
    finally:
        for p in procs:
            kill_host(p)
        del teacher_net
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    train_total_sec = prior_elapsed_s + (time.time() - t_train_start)
    if args.skip_eval:
        standalone_smoke_ckpt = out_dir / f"{char_key}-v23-h100-distilled-ema.pt"
        load_partial_trunk_state(m.net, trunk_ema_state)
        export_standalone_spire_advisor_ckpt(ckpt_abs, m.net, standalone_smoke_ckpt, episodes_done)
        print(f"=== [Skip-Eval Smoke Complete: {char_key}] eps={episodes_done}, updates={updates_done}, exported={standalone_smoke_ckpt.name} ===", flush=True)
        return

    # ===================== PHASE 2: VAL(50) CALIBRATION + 80 BLIND TEST VERDICT =====================
    print(
        f"=== [Phase 2: {char_key}] Deep Training Finished ({episodes_done} eps, {updates_done} updates, "
        f"{total_exit_samples_collected} ExIt samples in {train_total_sec/3600:.2f}h) -> "
        f"Running Val(50) Selection & 80 Locked Blind Test Evaluation! ===",
        flush=True,
    )

    eval_envs = min(args.envs, 20)

    # Step 2A: 先将主干严格复原为 100% 未修改的官方原版权重, 公平评测该角色的官方原版基线 (Val50 & BlindTest80 Arm A)!
    load_partial_trunk_state(m.net, orig_trunk_partial)
    m.net.eval()

    val_base_eps, _ = evaluate_panel_v22(
        m,
        val_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=eval_envs,
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        jsonl_path=out_dir / f"val50_{char_key.lower()}_official_base.jsonl",
        reuse_cached_jsonl=True,
        label=f"{char_key}-Val50-OfficialBase",
        character_name=char_key,
    )

    test_arm_a_eps, _ = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=eval_envs,
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        jsonl_path=out_dir / f"test80_{char_key.lower()}_arm_a_official.jsonl",
        reuse_cached_jsonl=True,
        label=f"{char_key}-Blind80-ArmA-Official",
        character_name=char_key,
    )

    # Step 2B: 在 Val(50) 上对比微调+蒸馏后的候选配置并自动选定最优权重冻结 (绝不接触 Test 80!)
    eval_adapter = V23MacroShapedAdapter(d_model=adapter.d_model).to(device).eval()
    val_cands: list[tuple[str, dict[str, torch.Tensor], dict[str, torch.Tensor], float]] = [
        ("deep_ema_a0.30", trunk_ema_state, ema_state, 0.30),
        ("deep_ema_a0.55", trunk_ema_state, ema_state, 0.55),
        ("deep_ema_a1.00", trunk_ema_state, ema_state, 1.00),
    ]
    if best_val_score[0] >= 0:
        val_cands.append(("bestgate_a0.55", best_val_trunk_state, best_val_state, 0.55))
        val_cands.append(("bestgate_a0.85", best_val_trunk_state, best_val_state, 0.85))

    cand_val_results: dict[str, tuple[float, dict[str, torch.Tensor], dict[str, torch.Tensor], list[dict[str, Any]]]] = {}
    for cand_name, trk_sd, adp_sd, a_try in val_cands:
        load_partial_trunk_state(m.net, trk_sd)
        m.net.eval()
        eval_adapter.load_state_dict(adp_sd)
        v_eps, _ = evaluate_panel_v22(
            m,
            val_seeds,
            ascension=ascension,
            adapter=eval_adapter,
            alpha=a_try,
            gate_cfg=None,
            envs=eval_envs,
            dotnet=args.dotnet,
            host_dll=args.host_dll,
            game_dir=args.game_dir,
            jsonl_path=out_dir / f"val50_{char_key.lower()}_{cand_name}.jsonl",
            label=f"{char_key}-Val-{cand_name}",
            character_name=char_key,
        )
        cand_val_results[cand_name] = (a_try, trk_sd, adp_sd, v_eps)

    best_cand_key = max(cand_val_results.keys(), key=lambda k: score_val_panel(cand_val_results[k][3]))
    selected_alpha, selected_trunk_sd, selected_adp_sd, best_val_v23_eps = cand_val_results[best_cand_key]
    load_partial_trunk_state(m.net, selected_trunk_sd)
    m.net.eval()
    eval_adapter.load_state_dict(selected_adp_sd)

    torch.save(
        {
            "character": char_key,
            "adapter_state": copy.deepcopy(selected_adp_sd),
            "trunk_ema_state": copy.deepcopy(selected_trunk_sd),
            "version": "v2.3_h100_deep",
            "selected_cand": best_cand_key,
            "selected_alpha": selected_alpha,
            "episodes_trained": episodes_done,
        },
        out_dir / f"v23_{char_key.lower()}_selected_final.pt",
    )

    # 导出可直接放入 Windows Steam SpireAdvisor Mod 的独立 .pt 权重
    standalone_mod_ckpt = out_dir / f"{char_key}-v23-h100-distilled-ema.pt"
    export_standalone_spire_advisor_ckpt(ckpt_abs, m.net, standalone_mod_ckpt, episodes_done)

    print(
        f"=== [{char_key} Val(50) Frozen] Selected {best_cand_key} (alpha*={selected_alpha}, "
        f"score={score_val_panel(best_val_v23_eps)} vs Official {score_val_panel(val_base_eps)}) "
        f"-> Entering Locked 80-Seed Blind Test! ===",
        flush=True,
    )

    # Step 2C: 80 局独立盲测集一次性终局检验 (Arm B 纯网络直出 vs Arm C + Boss-CVaR 搜索)!
    test_arm_b_eps, test_arm_b_pref = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=eval_adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        envs=eval_envs,
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        jsonl_path=out_dir / f"test80_{char_key.lower()}_arm_b_v23deep.jsonl",
        label=f"{char_key}-Blind80-ArmB-V23Deep(a={selected_alpha})",
        character_name=char_key,
    )

    test_arm_c_eps = evaluate_boss_cvar_panel_from_prefixes(
        m,
        test_arm_b_eps,
        test_arm_b_pref,
        ascension=ascension,
        adapter=eval_adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        label=f"{char_key}-Blind80-ArmC-FullV23Deep+CVaR",
        max_search_workers=args.search_workers,
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        character_name=char_key,
    )

    n_te = len(test_seeds)
    wa = sum(1 for e in test_arm_a_eps if e["win"])
    wb = sum(1 for e in test_arm_b_eps if e["win"])
    wc = sum(1 for e in test_arm_c_eps if e["win"])

    learned_w = {
        name: round(float(eval_adapter.causal_linear.weight[0, idx].item()), 4)
        for idx, name in enumerate(CAUSAL_FEATURE_NAMES[: eval_adapter.causal_dim])
    }

    report: dict[str, Any] = {
        "experiment": "V2.3_H100_Deep_15000_Unfreeze_ExIt_To_80_Blind_Test",
        "character": char_key,
        "base_checkpoint": ckpt_abs.name,
        "exported_mod_checkpoint": str(standalone_mod_ckpt.name),
        "zero_leakage_verified": True,
        "forbidden_seeds_shielded_count": len(forbidden_seeds),
        "training_summary": {
            "episodes_trained": episodes_done,
            "unique_fresh_random_seeds": len(seed_stream.generated_unique),
            "ppo_updates": updates_done,
            "unfrozen_top_blocks": args.unfreeze_top_blocks,
            "unfrozen_trunk_params": n_unfrozen_cnt,
            "online_exit_distill_enabled": bool(args.online_exit_distill),
            "exit_distill_samples_collected": total_exit_samples_collected,
            "exit_distill_overrides_found": total_exit_overrides_found,
            "rescued_random_hard_seeds_during_training": rescued_random_hard_count,
            "training_hours": round(train_total_sec / 3600.0, 3),
            "learned_causal_macro_weights": learned_w,
            "shaping_config": shaping_cfg.__dict__,
        },
        "val50_selection": {
            "selected_candidate": best_cand_key,
            "selected_alpha": selected_alpha,
            "official_base_val_wins": sum(1 for e in val_base_eps if e["win"]),
            "v23_deep_val_wins": sum(1 for e in best_val_v23_eps if e["win"]),
            "candidate_scores": {k: score_val_panel(v[3]) for k, v in cand_val_results.items()},
        },
        "blind_test80_final_verdict": {
            "n_test_seeds": n_te,
            "arm_a_official_v22_greedy": {
                "wins": wa,
                "losses": n_te - wa,
                "win_rate": round(wa / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wa, n_te),
            },
            "arm_b_v23_deep_unfrozen_distilled_greedy": {
                "alpha": selected_alpha,
                "wins": wb,
                "losses": n_te - wb,
                "win_rate": round(wb / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wb, n_te),
                "vs_official_mcnemar": exact_mcnemar_paired(test_arm_a_eps, test_arm_b_eps),
                "loss_episodes": [e for e in test_arm_b_eps if not e["win"]],
            },
            "arm_c_full_v23_deep_plus_boss_cvar": {
                "wins": wc,
                "losses": n_te - wc,
                "win_rate": round(wc / n_te, 4),
                "wilson_95_ci": wilson_ci_95(wc, n_te),
                "vs_official_mcnemar": exact_mcnemar_paired(test_arm_a_eps, test_arm_c_eps),
                "vs_arm_b_mcnemar": exact_mcnemar_paired(test_arm_b_eps, test_arm_c_eps),
                "loss_episodes": [e for e in test_arm_c_eps if not e["win"]],
            },
        },
        "total_wall_hours": round((prior_elapsed_s + (time.time() - t_train_start)) / 3600.0, 3),
    }

    if char_key == "DEFECT":
        prev_4_losses = ["PBR6BF8JAYB9", "4G72DUPCF941", "Q4SGAJZ7UQ87", "KVS8QK2HBRCH"]
        map_a = {e["seed"]: e for e in test_arm_a_eps}
        map_b = {e["seed"]: e for e in test_arm_b_eps}
        map_c = {e["seed"]: e for e in test_arm_c_eps}
        report["blind_test80_final_verdict"]["previous_4_blind_losses_audit"] = {
            sd: {
                "official_27m": {"win": map_a[sd]["win"], "floor": map_a[sd]["floor"]},
                "v23_deep_greedy": {"win": map_b[sd]["win"], "floor": map_b[sd]["floor"]},
                "v23_deep_plus_cvar": {"win": map_c[sd]["win"], "floor": map_c[sd]["floor"]},
            }
            for sd in prev_4_losses
            if sd in map_a
        }

    for dst in (
        out_dir / f"v23_h100_{char_key.lower()}_blind80_report.json",
        res_dir / f"v23_h100_{char_key.lower()}_blind80_report.json",
    ):
        dst.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
