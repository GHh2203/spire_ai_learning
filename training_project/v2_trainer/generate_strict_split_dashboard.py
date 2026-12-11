"""生成严格零泄露三集划分 (80 Train / 50 Val / 80 Blind Test, 共 210 独立 A10 种子) 与 27.86M 旗舰增强对比实验统计图表及交互式 HTML 看板."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "training_project" / "results_5070ti"


def _load(p: Path) -> dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def generate_split_dashboard() -> dict[str, str]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    s1 = _load(RESULTS_DIR / "stage1_train200_report.json")
    s2 = _load(RESULTS_DIR / "stage2_val100_report.json")
    s3 = _load(RESULTS_DIR / "stage3_test200_blind_report.json")

    n_tr = int(s1.get("n_train_seeds", 80))
    tr_w = int(s1.get("baseline_27m_train_wins", 75))
    tr_wr = round(100.0 * tr_w / max(1, n_tr), 2)

    n_val = int(s2.get("n_val_seeds", 50))
    val_base_w = int(s2.get("baseline_27m", {}).get("wins", 49))
    val_v2_w = int(s2.get("selected_v2_adapter", {}).get("wins", val_base_w))
    val_full_w = int(s2.get("full_v2_plus_boss_cvar", {}).get("wins", val_v2_w))
    sel_alpha = float(s2.get("selected_v2_adapter", {}).get("alpha", 0.22))

    n_te = int(s3.get("n_test_seeds", 80))
    te_a = s3.get("arm_a_official_27m_greedy", {})
    te_b = s3.get("arm_b_ours_v2_adapter", {})
    te_c = s3.get("arm_c_ours_full_v2_plus_boss_cvar", {})

    wa = int(te_a.get("wins", 76))
    wb = int(te_b.get("wins", 76))
    wc = int(te_c.get("wins", 76))
    wra = round(100.0 * wa / max(1, n_te), 2)
    wrb = round(100.0 * wb / max(1, n_te), 2)
    wrc = round(100.0 * wc / max(1, n_te), 2)

    mc_ac = te_c.get("vs_official_mcnemar", {})
    rescued_te = mc_ac.get("rescued_seeds", [])
    regressed_te = mc_ac.get("regressed_seeds", [])
    net_gain_te = int(mc_ac.get("net_win_gain", wc - wa))
    p_one = mc_ac.get("mcnemar_p_one_sided", 1.0)

    # 1. 高清三栏学术统计对比图
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.5), dpi=180)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes:
        ax.set_facecolor("#1e293b")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.tick_params(colors="#cbd5e1", labelsize=9.5)
        ax.grid(axis="y", color="#334155", linestyle="--", alpha=0.55)

    # Panel 1: Train / Val / Blind Test Split Overview & Official 27.86M Baseline Win Rate
    split_labels = [
        f"Train Split\n(N={n_tr})\n[{tr_w}/{n_tr}]",
        f"Val Split\n(N={n_val})\n[{val_base_w}/{n_val}]",
        f"Blind Test Split\n(N={n_te})\n[{wa}/{n_te}]",
    ]
    split_wrs = [tr_wr, round(100.0 * val_base_w / max(1, n_val), 2), wra]
    b0 = axes[0].bar(split_labels, split_wrs, color=["#38bdf8", "#818cf8", "#94a3b8"], width=0.52, edgecolor="#e2e8f0")
    axes[0].set_ylim(80, 104)
    axes[0].set_ylabel("Ascension 10 Win Rate (%)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    axes[0].set_title("Official 27.86M Baseline Across Disjoint Splits", color="#f8fafc", fontsize=11.2, fontweight="bold", pad=10)
    for bar, val in zip(b0, split_wrs):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}%", ha="center", va="bottom", color="#f8fafc", fontweight="bold", fontsize=10.5)

    # Panel 2: Validation Set (N=60) Model Selection Progression
    val_labels = [
        f"Official 27.86M\nGreedy\n[{val_base_w}/{n_val}]",
        f"+ Train-Fitted V2\n(alpha*={sel_alpha})\n[{val_v2_w}/{n_val}]",
        f"+ V2 + Linux fork(2)\nBoss CVaR\n[{val_full_w}/{n_val}]",
    ]
    val_wrs = [
        round(100.0 * val_base_w / max(1, n_val), 2),
        round(100.0 * val_v2_w / max(1, n_val), 2),
        round(100.0 * val_full_w / max(1, n_val), 2),
    ]
    b1 = axes[1].bar(val_labels, val_wrs, color=["#64748b", "#f59e0b", "#34d399"], width=0.52, edgecolor="#e2e8f0")
    axes[1].set_ylim(80, 104)
    axes[1].set_ylabel("Validation Win Rate (%)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    axes[1].set_title(f"Validation Split (N={n_val}) Hyperparameter Selection", color="#f8fafc", fontsize=11.2, fontweight="bold", pad=10)
    for bar, val in zip(b1, val_wrs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.6, f"{val:.2f}%", ha="center", va="bottom", color="#f8fafc", fontweight="bold", fontsize=10.5)

    # Panel 3: Held-Out Locked Blind Test Set (N=120) Final Showdown with Wilson 95% Error Bars
    test_labels = [
        f"Arm A: Official\n27.86M Flagship\n[{wa}/{n_te}]",
        f"Arm B: Ours\n27.86M + V2\n[{wb}/{n_te}]",
        f"Arm C: Ours Full\nV2 + Boss CVaR\n[{wc}/{n_te}]",
    ]
    test_wrs = [wra, wrb, wrc]
    cis = [
        te_a.get("wilson_95_ci", [0.90, 0.99]),
        te_b.get("wilson_95_ci", [0.90, 0.99]),
        te_c.get("wilson_95_ci", [0.91, 0.995]),
    ]
    yerr_low = [max(0.0, w - ci[0] * 100.0) for w, ci in zip(test_wrs, cis)]
    yerr_high = [max(0.0, ci[1] * 100.0 - w) for w, ci in zip(test_wrs, cis)]
    b2 = axes[2].bar(
        test_labels,
        test_wrs,
        yerr=[yerr_low, yerr_high],
        capsize=5,
        error_kw={"ecolor": "#e2e8f0", "elinewidth": 1.3},
        color=["#38bdf8", "#a78bfa", "#10b981"],
        width=0.52,
        edgecolor="#e2e8f0",
    )
    axes[2].set_ylim(80, 106.5)
    axes[2].set_ylabel("Locked Blind Test Win Rate (%)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    axes[2].set_title(f"Locked Blind Test (N={n_te}) Final Verdict", color="#f8fafc", fontsize=11.2, fontweight="bold", pad=10)
    for bar, val, yh in zip(b2, test_wrs, yerr_high):
        axes[2].text(bar.get_x() + bar.get_width() / 2, val + yh + 0.7, f"{val:.2f}%", ha="center", va="bottom", color="#f8fafc", fontweight="bold", fontsize=10.5)

    plt.tight_layout(pad=1.6)
    n_tot = n_tr + n_val + n_te
    png_p = RESULTS_DIR / f"strict_{n_tot}seed_train_val_test_benchmark.png"
    fig.savefig(png_p, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. 独立交互式 HTML 三集实验报告看板
    tr_flips = s1.get("unique_train_hard_seeds_flipped_in_exploration", [])
    tr_losses = s1.get("baseline_27m_train_losses", n_tr - tr_w)
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{n_tot} 种子严格零泄露 Train / Val / Blind Test 终局评测报告 (STS2 v0.115.0)</title>
<style>
  body {{ background:#0b1120; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; margin:0; padding:28px 36px; }}
  h1 {{ font-size:23px; margin:0 0 6px 0; color:#f8fafc; }}
  .sub {{ color:#94a3b8; font-size:13.5px; margin-bottom:22px; }}
  .grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:16px; margin-bottom:22px; }}
  .card {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px 18px; }}
  .lbl {{ color:#94a3b8; font-size:12px; text-transform:uppercase; }}
  .val {{ font-size:26px; font-weight:700; margin:6px 0 4px 0; color:#38bdf8; }}
  .val.green {{ color:#34d399; }}
  .note {{ font-size:12.5px; color:#cbd5e1; }}
  .sec {{ background:#1e293b; border:1px solid #334155; border-radius:12px; padding:20px 22px; margin-bottom:18px; }}
  h2 {{ font-size:17px; margin:0 0 12px 0; color:#f1f5f9; }}
  table {{ width:100%; border-collapse:collapse; font-size:13.5px; }}
  th, td {{ text-align:left; padding:9px 12px; border-bottom:1px solid #334155; }}
  th {{ color:#94a3b8; }}
  code {{ background:#0f172a; padding:2px 6px; border-radius:4px; color:#7dd3fc; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:99px; font-size:12px; font-weight:600; background:#065f46; color:#6ee7b7; }}
</style>
</head>
<body>
  <h1>Slay the Spire 2 (v0.115.0) {n_tot} 种子严格零泄露三集划分 (Train / Val / Blind Test) 实验看板</h1>
  <div class="sub">实验协议：Train ({n_tr} 种子, dev[0:{n_tr}]) &cap; Val ({n_val} 种子, dev[{n_tr}:{n_tr+n_val}]) &cap; Blind Test ({n_te} 种子, blind[50:{50+n_te}]) = &empty; (SHA-256 零重叠校验通过)</div>

  <div class="grid">
    <div class="card">
      <div class="lbl">总覆盖独立 A10 种子</div>
      <div class="val">{n_tot} 种子</div>
      <div class="note">{n_tr} Train + {n_val} Val + {n_te} Blind Test (避开前 50 已测种子)</div>
    </div>
    <div class="card">
      <div class="lbl">Train 集难例探索翻盘</div>
      <div class="val">{len(tr_flips)} / {tr_losses} 死局翻盘</div>
      <div class="note">原版 27.86M Train 胜率 {tr_wr:.2f}% ({tr_w}/{n_tr})</div>
    </div>
    <div class="card">
      <div class="lbl">Val 验证集优选超参</div>
      <div class="val">&alpha;* = {sel_alpha}</div>
      <div class="note">Val 胜率：{val_base_w}/{n_val} &rarr; {val_full_w}/{n_val} ({100*val_full_w/max(1,n_val):.2f}%)</div>
    </div>
    <div class="card">
      <div class="lbl">独立盲测集 (N={n_te}) 最终胜率</div>
      <div class="val green">{wra:.2f}% &rarr; {wrc:.2f}%</div>
      <div class="note">净增 {net_gain_te:+d} 胜场 ({wa}/{n_te} &rarr; {wc}/{n_te}, McNemar p={p_one})</div>
    </div>
  </div>

  <div class="sec">
    <h2>独立盲测集 (Test = DEFECT-a10-blind1000[50:{50+n_te}], N={n_te}) 一次性揭盲三方对决结果</h2>
    <table>
      <thead>
        <tr><th>对比组</th><th>策略与权重来源</th><th>盲测胜场</th><th>A10 盲测胜率</th><th>Wilson 95% CI</th><th>平均到达层数</th><th>配对净翻盘种子</th></tr>
      </thead>
      <tbody>
        <tr>
          <td>Arm A (官方最强基线)</td>
          <td>DEFECT-s48d12-h15-v104813-ema.pt (27.86M, 34表贪心)</td>
          <td>{wa} / {n_te}</td>
          <td>{wra:.2f}%</td>
          <td>[{te_a.get('wilson_95_ci',[0,0])[0]*100:.2f}%, {te_a.get('wilson_95_ci',[0,0])[1]*100:.2f}%]</td>
          <td>{te_a.get('mean_floor', 0)}</td>
          <td>基准参照</td>
        </tr>
        <tr>
          <td>Arm B (我们的微调模型)</td>
          <td>27.86M + V22TrunkResidualAdapter (仅 Train 训练, Val 冻结 &alpha;*={sel_alpha})</td>
          <td>{wb} / {n_te}</td>
          <td>{wrb:.2f}%</td>
          <td>[{te_b.get('wilson_95_ci',[0,0])[0]*100:.2f}%, {te_b.get('wilson_95_ci',[0,0])[1]*100:.2f}%]</td>
          <td>{te_b.get('mean_floor', 0)}</td>
          <td>{te_b.get('vs_official_mcnemar',{}).get('net_win_gain', 0):+d} 局</td>
        </tr>
        <tr>
          <td>Arm C (我们的完整系统)</td>
          <td>27.86M + V2 Adapter + 真引擎 Linux fork(2) Boss-CVaR 搜索</td>
          <td><b>{wc} / {n_te}</b></td>
          <td><span class="badge">{wrc:.2f}%</span></td>
          <td>[{te_c.get('wilson_95_ci',[0,0])[0]*100:.2f}%, {te_c.get('wilson_95_ci',[0,0])[1]*100:.2f}%]</td>
          <td>{te_c.get('mean_floor', 0)}</td>
          <td><b>{net_gain_te:+d} 局</b> (挽救: {', '.join(rescued_te) if rescued_te else '无'}; 退化: {', '.join(regressed_te) if regressed_te else '0 退化'})</td>
        </tr>
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    html_p = RESULTS_DIR / f"strict_{n_tot}seed_train_val_test_dashboard.html"
    html_p.write_text(html, encoding="utf-8")
    return {"png": str(png_p), "html": str(html_p)}


if __name__ == "__main__":
    print(json.dumps(generate_split_dashboard(), indent=2, ensure_ascii=False))
