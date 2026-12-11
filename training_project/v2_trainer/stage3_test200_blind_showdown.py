"""Stage 3 (严格隔离的独立盲测集 Test 200 种子 = DEFECT-a10-blind1000.json[50:250]):
只读加载 Stage 2 在验证集上冻结的 val100_frozen_config.json (严禁任何测试集调参!),
在完全未见过的 200 个独立盲测种子上执行一次性三方同种子终局对决:
  - Arm A: 官方最强旗舰基座 DEFECT-s48d12-h15-v104813-ema.pt (27.86M, 12L, 34表 Calc6 贪心)
  - Arm B: 27.86M + 仅在 Train(200) 训练、Val(100) 优选冻结的 V22TrunkResidualAdapter
  - Arm C: 27.86M + V2 Adapter + 真引擎 Linux fork(2) MODE_RESAMPLE Boss 战门控 CVaR 信念搜索器
输出完整 Wilson 95% 置信区间、配对胜负转移矩阵及精确 McNemar p 值!
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
for p in (str(REPO_ROOT), str(ADVISOR_SERVER)):
    if p not in sys.path:
        sys.path.insert(0, p)

import infer as advisor_infer
from training_project.v2_trainer.v22_eval_and_search_core import (
    V22BossGateConfig,
    evaluate_boss_cvar_panel_from_prefixes,
    evaluate_panel_v22,
    exact_mcnemar_paired,
    wilson_ci_95,
)
from training_project.v2_trainer.v22_trunk_adapter import V22TrunkResidualAdapter


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Locked 200 Blind Test Seeds Showdown")
    ap.add_argument("--splits", type=str, default="training_project/configs/defect_a10_300_splits.json")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--frozen-config", type=str, default="training_project/runs/strict_500_v22/val100_frozen_config.json")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--search-workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, default="training_project/runs/strict_500_v22")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    test_seeds: list[str] = list(splits["splits"]["test"])
    train_set = set(splits["splits"]["train"])
    val_set = set(splits["splits"]["val"])
    assert not (set(test_seeds) & train_set), "FATAL: Test/Train seed leak!"
    assert not (set(test_seeds) & val_set), "FATAL: Test/Val seed leak!"

    ascension = int(splits["ascension"])
    frozen = json.loads((REPO_ROOT / args.frozen_config).read_text(encoding="utf-8"))
    selected_alpha = float(frozen["selected_v2_alpha"])
    gate_cfg = V22BossGateConfig(**frozen["boss_gate_config"])

    eng = advisor_infer.AdvisorEngine((REPO_ROOT / args.checkpoint).resolve(), device=args.device, ux_guard=False)
    m = eng.model
    device = m.device

    adapter = V22TrunkResidualAdapter(d_model=int(m.net.config.d_model)).to(device).eval()
    ack = torch.load((REPO_ROOT / frozen["adapter_ckpt"]).resolve(), map_location=device, weights_only=False)
    adapter.load_state_dict(ack["adapter_state"])

    t0 = time.time()
    print(f"=== [Stage 3.1] Arm A: Official 27.86M Flagship Baseline on {len(test_seeds)} Locked Blind Test Seeds ===", flush=True)
    arm_a_eps, arm_a_prefixes = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=gate_cfg if selected_alpha <= 0.0 else None,
        envs=args.envs,
        jsonl_path=out_dir / "test200_arm_a_baseline.jsonl",
        label="Test-ArmA-Official27M",
    )

    if selected_alpha > 0.0:
        print(
            f"=== [Stage 3.2] Arm B: 27.86M + Val-Frozen V2 Adapter (alpha={selected_alpha}) on {len(test_seeds)} Blind Test Seeds ===",
            flush=True,
        )
        arm_b_eps, arm_b_prefixes = evaluate_panel_v22(
            m,
            test_seeds,
            ascension=ascension,
            adapter=adapter,
            alpha=selected_alpha,
            gate_cfg=gate_cfg,
            envs=args.envs,
            jsonl_path=out_dir / "test200_arm_b_v2.jsonl",
            label="Test-ArmB-V2Adapter",
        )
    else:
        print("=== [Stage 3.2] Val-Frozen V2 alpha == 0.0 -> Arm B equals Arm A identically ===", flush=True)
        arm_b_eps, arm_b_prefixes = arm_a_eps, arm_a_prefixes

    print(
        f"=== [Stage 3.3] Arm C: Full System (V2 + Linux fork(2) MODE_RESAMPLE Boss-CVaR Search) on {len(test_seeds)} Blind Test Seeds ===",
        flush=True,
    )
    arm_c_eps = evaluate_boss_cvar_panel_from_prefixes(
        m,
        arm_b_eps,
        arm_b_prefixes,
        ascension=ascension,
        adapter=adapter if selected_alpha > 0.0 else None,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        label="Test-ArmC-FullV2+CVaR",
        max_search_workers=args.search_workers,
    )

    n_test = len(test_seeds)
    wa = sum(1 for e in arm_a_eps if e["win"])
    wb = sum(1 for e in arm_b_eps if e["win"])
    wc = sum(1 for e in arm_c_eps if e["win"])

    report = {
        "split": "test",
        "n_test_seeds": n_test,
        "zero_leakage_verified": True,
        "frozen_val_config": frozen,
        "arm_a_official_27m_greedy": {
            "wins": wa,
            "losses": n_test - wa,
            "win_rate": round(wa / n_test, 4),
            "wilson_95_ci": wilson_ci_95(wa, n_test),
            "mean_floor": round(sum(float(e["floor"]) for e in arm_a_eps) / n_test, 2),
            "loss_episodes": [e for e in arm_a_eps if not e["win"]],
        },
        "arm_b_ours_v2_adapter": {
            "alpha": selected_alpha,
            "wins": wb,
            "losses": n_test - wb,
            "win_rate": round(wb / n_test, 4),
            "wilson_95_ci": wilson_ci_95(wb, n_test),
            "mean_floor": round(sum(float(e["floor"]) for e in arm_b_eps) / n_test, 2),
            "vs_official_mcnemar": exact_mcnemar_paired(arm_a_eps, arm_b_eps),
            "loss_episodes": [e for e in arm_b_eps if not e["win"]],
        },
        "arm_c_ours_full_v2_plus_boss_cvar": {
            "wins": wc,
            "losses": n_test - wc,
            "win_rate": round(wc / n_test, 4),
            "wilson_95_ci": wilson_ci_95(wc, n_test),
            "mean_floor": round(sum(float(e["floor"]) for e in arm_c_eps) / n_test, 2),
            "vs_official_mcnemar": exact_mcnemar_paired(arm_a_eps, arm_c_eps),
            "vs_v2_only_mcnemar": exact_mcnemar_paired(arm_b_eps, arm_c_eps),
            "loss_episodes": [e for e in arm_c_eps if not e["win"]],
        },
        "elapsed_s": round(time.time() - t0, 2),
    }
    rep_p = (REPO_ROOT / "training_project" / "results_5070ti" / "stage3_test200_blind_report.json").resolve()
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
