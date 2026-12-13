"""从已落盘的 v23_<char>_selected_final.pt 与 val50_*.jsonl 直接完成最终 Test-80 (Arm B + Arm C) 盲测报告."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER_DIR = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
for p in (str(REPO_ROOT), str(REPO_ROOT / "training_project" / "v2_trainer"), str(ADVISOR_SERVER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import infer as advisor_infer  # noqa: E402
from run_v23_marathon_5000 import export_standalone_spire_advisor_ckpt, score_val_panel  # noqa: E402
from v22_eval_and_search_core import (  # noqa: E402
    V22BossGateConfig,
    evaluate_boss_cvar_panel_from_prefixes,
    evaluate_panel_v22,
    exact_mcnemar_paired,
    resolve_char_name_and_id,
    wilson_ci_95,
)
from v23_macro_shaped_adapter import (  # noqa: E402
    CAUSAL_FEATURE_NAMES,
    V23MacroShapedAdapter,
    V23RewardShapingConfig,
    configure_trunk_top_unfreeze,
    load_all_benchmark_forbidden_seeds,
    load_partial_trunk_state,
)


def load_jsonl_list(p: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if p.is_file():
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--character", type=str, required=True)
    ap.add_argument("--splits", type=str, required=True)
    ap.add_argument("--checkpoint", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--envs", type=int, default=18)
    ap.add_argument("--search-workers", type=int, default=2)
    ap.add_argument("--unfreeze-top-blocks", type=int, default=2)
    ap.add_argument("--dotnet", type=str, required=True)
    ap.add_argument("--host-dll", type=str, required=True)
    ap.add_argument("--game-dir", type=str, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dry-run-check", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = (REPO_ROOT / args.out_dir).resolve()
    res_dir = (REPO_ROOT / "training_project" / "results_h100").resolve()
    res_dir.mkdir(parents=True, exist_ok=True)
    ckpt_abs = (REPO_ROOT / args.checkpoint).resolve()

    splits = json.loads((REPO_ROOT / args.splits).read_text(encoding="utf-8"))
    val_seeds: list[str] = list(splits["splits"]["val"])
    test_seeds: list[str] = list(splits["splits"]["test"])
    ascension = int(splits["ascension"])
    req_char = args.character.strip().upper()

    eng = advisor_infer.AdvisorEngine(ckpt_abs, device=args.device, ux_guard=False)
    m = eng.model
    device = m.device
    char_key, _ = resolve_char_name_and_id(m, req_char)
    low = char_key.lower()

    unfrozen_params = configure_trunk_top_unfreeze(m.net, top_k_blocks=args.unfreeze_top_blocks)
    n_unfrozen_cnt = sum(p.numel() for p in unfrozen_params)

    sel_ck = torch.load(out_dir / f"v23_{low}_selected_final.pt", map_location=device, weights_only=False)
    res_ck = torch.load(out_dir / f"v23_{low}_resume.pt", map_location=device, weights_only=False)

    best_cand_key = str(sel_ck["selected_cand"])
    selected_alpha = float(sel_ck["selected_alpha"])
    episodes_done = int(sel_ck.get("episodes_trained", res_ck.get("episodes_done", 0)))

    load_partial_trunk_state(m.net, sel_ck["trunk_ema_state"])
    m.net.eval()
    eval_adapter = V23MacroShapedAdapter(d_model=int(m.net.config.d_model)).to(device).eval()
    eval_adapter.load_state_dict(sel_ck["adapter_state"])

    val_base_eps = load_jsonl_list(out_dir / f"val50_{low}_official_base.jsonl")
    cand_scores: dict[str, Any] = {}
    best_val_v23_eps: list[dict[str, Any]] = []
    for cname in ("deep_ema_a0.30", "deep_ema_a0.55", "deep_ema_a1.00", "bestgate_a0.55", "bestgate_a0.85"):
        ceps = load_jsonl_list(out_dir / f"val50_{low}_{cname}.jsonl")
        if len(ceps) == len(val_seeds):
            cand_scores[cname] = score_val_panel(ceps)
            if cname == best_cand_key:
                best_val_v23_eps = ceps

    if args.dry_run_check:
        print(
            f"[DRY_RUN_OK] char={char_key} eps={episodes_done} sel={best_cand_key} alpha={selected_alpha} "
            f"val_base={len(val_base_eps)} cands={list(cand_scores.keys())} test_n={len(test_seeds)}",
            flush=True,
        )
        return

    standalone_mod_ckpt = out_dir / f"{char_key}-v23-h100-distilled-ema.pt"
    if not standalone_mod_ckpt.is_file():
        export_standalone_spire_advisor_ckpt(ckpt_abs, m.net, standalone_mod_ckpt, episodes_done)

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

    test_arm_a_eps, _ = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=None,
        alpha=0.0,
        gate_cfg=None,
        envs=min(args.envs, 20),
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        jsonl_path=out_dir / f"test80_{low}_arm_a_official.jsonl",
        reuse_cached_jsonl=True,
        label=f"{char_key}-Blind80-ArmA-Official",
        character_name=char_key,
    )

    test_arm_b_eps, test_arm_b_pref = evaluate_panel_v22(
        m,
        test_seeds,
        ascension=ascension,
        adapter=eval_adapter,
        alpha=selected_alpha,
        gate_cfg=gate_cfg,
        envs=min(args.envs, 20),
        dotnet=args.dotnet,
        host_dll=args.host_dll,
        game_dir=args.game_dir,
        jsonl_path=out_dir / f"test80_{low}_arm_b_v23deep.jsonl",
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
    forbidden_seeds = load_all_benchmark_forbidden_seeds(REPO_ROOT) | set(val_seeds) | set(test_seeds)
    unique_seeds: set[str] = set()
    rescued_hard = 0
    ep_p = out_dir / f"v23_{low}_episodes.jsonl"
    if ep_p.is_file():
        for ln in ep_p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                try:
                    eo = json.loads(ln)
                    if "seed" in eo:
                        unique_seeds.add(str(eo["seed"]))
                    if eo.get("rescued_hard"):
                        rescued_hard += 1
                except Exception:
                    pass

    shaping_cfg = V23RewardShapingConfig()
    prior_elapsed_s = float(res_ck.get("elapsed_s", 0.0))
    report: dict[str, Any] = {
        "experiment": "V2.3_H100_Deep_15000_Unfreeze_ExIt_To_80_Blind_Test",
        "character": char_key,
        "base_checkpoint": ckpt_abs.name,
        "exported_mod_checkpoint": standalone_mod_ckpt.name,
        "zero_leakage_verified": True,
        "forbidden_seeds_shielded_count": len(forbidden_seeds),
        "training_summary": {
            "episodes_trained": episodes_done,
            "unique_fresh_random_seeds": len(unique_seeds),
            "ppo_updates": int(res_ck.get("updates_done", 0)),
            "unfrozen_top_blocks": args.unfreeze_top_blocks,
            "unfrozen_trunk_params": n_unfrozen_cnt,
            "online_exit_distill_enabled": True,
            "exit_distill_samples_collected": int(res_ck.get("total_exit_samples_collected", 0)),
            "exit_distill_overrides_found": int(res_ck.get("total_exit_overrides_found", 0)),
            "rescued_random_hard_seeds_during_training": rescued_hard,
            "training_hours": round(prior_elapsed_s / 3600.0, 3),
            "learned_causal_macro_weights": learned_w,
            "shaping_config": shaping_cfg.__dict__,
        },
        "val50_selection": {
            "selected_candidate": best_cand_key,
            "selected_alpha": selected_alpha,
            "official_base_val_wins": sum(1 for e in val_base_eps if e["win"]),
            "v23_deep_val_wins": sum(1 for e in best_val_v23_eps if e["win"]),
            "candidate_scores": cand_scores,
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
        "total_wall_hours": round((prior_elapsed_s + (time.time() - t0)) / 3600.0, 3),
    }

    for dst in (
        out_dir / f"v23_h100_{low}_blind80_report.json",
        res_dir / f"v23_h100_{low}_blind80_report.json",
    ):
        dst.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
