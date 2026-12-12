"""实时汇总 GBU H100 集群上全 5 官方角色多阶段接力训练进度与历次 80 局盲测里程碑榜单."""
from __future__ import annotations

import json
from pathlib import Path

CHARS = ("DEFECT", "IRONCLAD", "SILENT", "REGENT", "NECROBINDER")


def tail_last_json(p: Path) -> dict | None:
    if not p.is_file():
        return None
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    for ln in reversed(lines[-10:]):
        try:
            return json.loads(ln)
        except Exception:
            continue
    return None


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    runs_dir = root / "runs"
    res_dir = root / "training_project" / "results_h100"

    print("=" * 116)
    print(f"{'CHAR':<13} | {'EPISODES':<12} | {'ROLL100 WR':<11} | {'AVG DECK (<35%)':<17} | {'ExIt(OV)':<11} | {'LATEST BLIND80 (A->B->C)'}")
    print("-" * 116)
    for ch in CHARS:
        low = ch.lower()
        c_dir = runs_dir / f"v23_h100_{low}"
        upd = tail_last_json(c_dir / f"v23_{low}_updates.jsonl")
        ep = tail_last_json(c_dir / f"v23_{low}_episodes.jsonl")
        rep_p = res_dir / f"v23_h100_{low}_blind80_report.json"
        if not rep_p.is_file():
            rep_p = c_dir / f"v23_h100_{low}_blind80_report.json"

        cur_ep = int(ep["ep"]) if ep else 0
        ep_str = f"{cur_ep}/15000" if ep else "starting..."
        if upd:
            wr_s = f"{100*upd.get('rolling100_win_rate', 0):.1f}%"
            dk_s = f"{upd.get('rolling_avg_win_deck_size', 0):.1f} ({100*upd.get('rolling_under35_win_ratio', 0):.0f}%)"
            ex_s = f"{upd.get('exit_samples_total', 0)}({upd.get('exit_overrides_total', 0)})"
        else:
            wr_s, dk_s, ex_s = "-", "-", "0(0)"

        if rep_p.is_file():
            rep = json.loads(rep_p.read_text(encoding="utf-8"))
            rep_ep = int(rep.get("training_summary", {}).get("episodes_trained", 0))
            v = rep["blind_test80_final_verdict"]
            wa = v["arm_a_official_v22_greedy"]["wins"]
            wb = v["arm_b_v23_deep_unfrozen_distilled_greedy"]["wins"]
            wc = v["arm_c_full_v23_deep_plus_boss_cvar"]["wins"]
            tag = "" if cur_ep <= rep_ep + 5 else " [training+]"
            blind_s = f"@Ep{rep_ep}: {wa}-> {wb}-> {wc}/80 ({100*wc/80:.2f}%){tag}"
        else:
            blind_s = "in-training / testing"

        print(f"{ch:<13} | {ep_str:<12} | {wr_s:<11} | {dk_s:<17} | {ex_s:<11} | {blind_s}")
    print("=" * 116)


if __name__ == "__main__":
    main()
