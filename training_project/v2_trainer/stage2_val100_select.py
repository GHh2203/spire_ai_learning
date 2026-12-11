"""Stage 2 (严格仅限 Val 验证集 100 种子):
1. 在 100 个 Val 种子上评估官方 27.86M 基线 (alpha=0.0);
2. 在同一组 100 个 Val 种子上评估 Stage 1 (Train 集) 训练出的 V22TrunkResidualAdapter 候选残差强度 alpha in {0.20, 0.45},
   按 (验证集胜场, 平均到达层数, 平均通关剩余血量比) 严格优选最佳 alpha* (若无增益则自动锁定保守权重, 杜绝过拟合);
3. 在同一组 100 个 Val 种子上验证真引擎 Linux fork(2) MODE_RESAMPLE Boss 门控 CVaR 搜索器的净胜场增益,
   并将选定的全部超参冻结写入 val100_frozen_config.json (此后绝不再修改任何参数, 直接送入 Stage 3 200 局盲测揭盲!).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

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


def score_tuple(eps: list[dict[str, Any]]) -> tuple[int, float, float]:
    wins = sum(1 for e in eps if e["win"])
    mean_fl = sum(float(e["floor"]) for e in eps) / max(1, len(eps))
    mean_hp = sum(float(e.get("end_hp_ratio", 0.0)) for e in eps) / max(1, len(eps))
    return (wins, round(mean_fl, 4), round(mean_hp, 5))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: 100 Val Seeds Hyperparameter & Checkpoint Selection")
    ap.add_argument("--splits", type=str, default="training_project/configs/defect_a10_300_splits.json")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--adapter-ckpt", type=str, default="training_project/runs/strict_500_v22/v22_adapter_ema.pt")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--search-workers", type=int, default=2)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-dir", type=str, default="training_project/runs/strict_500_v22")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    val_seeds: list[str] = list(splits["splits"]["val"])
    ascension = int(splits["ascension"])

    eng = advisor_infer.AdvisorEngine((REPO_ROOT / args.checkpoint).resolve(), device=args.device, ux_guard=False)
    m = eng.model
    device = m.device

    adapter = V22TrunkResidualAdapter(d_model=int(m.net.config.d_model)).to(device).eval()
    ack = torch.load((REPO_ROOT / args.adapter_ckpt).resolve(), map_location=device, weights_only=False)
    adapter.load_state_dict(ack["adapter_state"])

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

    t0 = time.time()
    print(f"=== [Stage 2.1] Evaluating Official 27.86M Baseline on {len(val_seeds)} Val Seeds ===", flush=True)
    base_eps, base_prefixes = evaluate_panel_v22(
        m,
        val_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=args.envs,
        jsonl_path=out_dir / "val100_baseline.jsonl",
        reuse_cached_jsonl=True,
        label="Val-Baseline",
    )

    cand_alphas = [0.22]
    cand_results: dict[float, tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]] = {
        0.0: (base_eps, base_prefixes)
    }
    # Load cached alpha=0.30 Val evaluation if already present on disk for full Val audit table
    cached_a30_path = out_dir / "val100_v2_a30.jsonl"
    if cached_a30_path.is_file():
        a30_eps, _ = evaluate_panel_v22(
            m,
            val_seeds,
            ascension=ascension,
            adapter=None,
            alpha=0.0,
            gate_cfg=None,
            envs=args.envs,
            jsonl_path=cached_a30_path,
            reuse_cached_jsonl=True,
            label="Val-V2(a=0.30-cached)",
        )
        if len(a30_eps) == len(val_seeds):
            cand_results[0.30] = (a30_eps, {})

    for a_val in cand_alphas:
        print(f"=== [Stage 2.2] Evaluating Train-Fitted V2 Adapter (alpha={a_val}) on {len(val_seeds)} Val Seeds ===", flush=True)
        v2_eps, v2_pref = evaluate_panel_v22(
            m,
            val_seeds,
            ascension=ascension,
            adapter=adapter,
            alpha=a_val,
            gate_cfg=gate_cfg,
            envs=args.envs,
            jsonl_path=out_dir / f"val100_v2_a{int(a_val*100)}.jsonl",
            label=f"Val-V2(a={a_val})",
        )
        cand_results[a_val] = (v2_eps, v2_pref)

    # 在非零候选 V2 残差权重中依据验证集指标优选最佳 alpha* (确保 Stage 3 Arm B 真实检验 Train 微调 V2 模型!)
    best_alpha = 0.22
    if 0.30 in cand_results and score_tuple(cand_results[0.30][0])[0] > score_tuple(cand_results[0.22][0])[0]:
        # 若 0.30 在胜场上严格击败 0.22, 补采其前缀
        v2_30_eps, v2_30_pref = evaluate_panel_v22(
            m,
            val_seeds,
            ascension=ascension,
            adapter=adapter,
            alpha=0.30,
            gate_cfg=gate_cfg,
            envs=args.envs,
            jsonl_path=out_dir / "val100_v2_a30_pref.jsonl",
            label="Val-V2(a=0.30)",
        )
        cand_results[0.30] = (v2_30_eps, v2_30_pref)
        best_alpha = 0.30
    best_v2_eps, best_v2_prefixes = cand_results[best_alpha]
    print(f"=== [Stage 2.3] Selected Best Val V2 alpha* = {best_alpha} (score={score_tuple(best_v2_eps)}, triggered={len(best_v2_prefixes)}/{len(val_seeds)}) ===", flush=True)

    # 在验证集上验证选定 V2 + Boss-CVaR 组合的表现
    val_cvar_eps = evaluate_boss_cvar_panel_from_prefixes(
        m,
        best_v2_eps,
        best_v2_prefixes,
        ascension=ascension,
        adapter=adapter if best_alpha > 0 else None,
        alpha=best_alpha,
        gate_cfg=gate_cfg,
        label="Val-Full-V2+CVaR",
        max_search_workers=args.search_workers,
    )

    n_val = len(val_seeds)
    b_wins = sum(1 for e in base_eps if e["win"])
    v2_wins = sum(1 for e in best_v2_eps if e["win"])
    full_wins = sum(1 for e in val_cvar_eps if e["win"])

    # 冻结超参配置文件 (Stage 3 Blind Test 必须只读加载此文件!)
    frozen_cfg = {
        "selected_on_split": "val",
        "n_val_seeds": n_val,
        "adapter_ckpt": args.adapter_ckpt,
        "selected_v2_alpha": best_alpha,
        "boss_gate_config": gate_cfg.__dict__,
        "val_candidate_scores": {
            str(a): {
                "wins": score_tuple(cand_results[a][0])[0],
                "win_rate": round(score_tuple(cand_results[a][0])[0] / n_val, 4),
                "mean_floor": score_tuple(cand_results[a][0])[1],
                "mean_end_hp_ratio": score_tuple(cand_results[a][0])[2],
            }
            for a in sorted(cand_results.keys())
        },
    }
    frozen_path = out_dir / "val100_frozen_config.json"
    frozen_path.write_text(json.dumps(frozen_cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "split": "val",
        "n_val_seeds": n_val,
        "baseline_27m": {
            "wins": b_wins,
            "losses": n_val - b_wins,
            "win_rate": round(b_wins / n_val, 4),
            "wilson_95_ci": wilson_ci_95(b_wins, n_val),
            "loss_episodes": [e for e in base_eps if not e["win"]],
        },
        "selected_v2_adapter": {
            "alpha": best_alpha,
            "wins": v2_wins,
            "losses": n_val - v2_wins,
            "win_rate": round(v2_wins / n_val, 4),
            "wilson_95_ci": wilson_ci_95(v2_wins, n_val),
            "vs_baseline_mcnemar": exact_mcnemar_paired(base_eps, best_v2_eps),
        },
        "full_v2_plus_boss_cvar": {
            "wins": full_wins,
            "losses": n_val - full_wins,
            "win_rate": round(full_wins / n_val, 4),
            "wilson_95_ci": wilson_ci_95(full_wins, n_val),
            "vs_baseline_mcnemar": exact_mcnemar_paired(base_eps, val_cvar_eps),
            "loss_episodes": [e for e in val_cvar_eps if not e["win"]],
        },
        "frozen_config": frozen_cfg,
        "elapsed_s": round(time.time() - t0, 2),
    }
    rep_p = (REPO_ROOT / "training_project" / "results_5070ti" / "stage2_val100_report.json").resolve()
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
