"""构建严格零泄露的 2~4 人 A10 多角色联机评测集 (Val 96 局每小时快速验收 + Blind Test 360 局 + 带飞失误队友 96 局).

严格隔离准则:
  1. 物理拉黑全部 12,000 个官方 dev1000/blind1000 种子以及全部 5 个单人职业 *_a10_210_splits.json 种子;
  2. Val 面板共 96 局 (2P x 32 + 3P x 32 + 4P x 32, 恰好被 8 张 H100 整除, 每卡分片 12 局, <1 分钟即可完成每小时验收!);
  3. Blind Test 面板共 360 局 (2P x 120 + 3P x 120 + 4P x 120), 覆盖异职业互补、同职业叠罗汉、脆皮输出+前排辅助等全阵容;
  4. Human-Carry 压力盲测面板共 96 局 (2P x 32 + 3P x 32 + 4P x 32), 固定 1 个座位为高温带噪失误玩家, 检验 AI 兜底能力.
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from training_project.v2_trainer.v23_macro_shaped_adapter import (
    STS2_SEED_ALPHABET,
    load_all_benchmark_forbidden_seeds,
)

ALL_5_CHARS: tuple[str, ...] = ("DEFECT", "IRONCLAD", "SILENT", "REGENT", "NECROBINDER")


def load_all_existing_split_seeds() -> set[str]:
    forb = set(load_all_benchmark_forbidden_seeds())
    cfg_dir = REPO_ROOT / "training_project" / "configs"
    if cfg_dir.is_dir():
        for p in sorted(cfg_dir.glob("*.json")):
            if p.name == "coop_234p_a10_splits.json":
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                sp = data.get("splits", {})
                if isinstance(sp, dict):
                    for arr in sp.values():
                        if isinstance(arr, list):
                            for item in arr:
                                if isinstance(item, str):
                                    forb.add(item)
                                elif isinstance(item, dict) and "seed" in item:
                                    forb.add(str(item["seed"]))
            except Exception:
                pass
    return forb


def build_diverse_lineups(n_seats: int, count: int, rng: np.random.Generator) -> list[list[str]]:
    """生成覆盖全 5 职业均衡分布的多样化阵容列表 (80% 异职业互补阵容 + 20% 含重复职业阵容), 并随机打乱座位号."""
    distinct_combos = [list(c) for c in itertools.combinations(ALL_5_CHARS, n_seats)]
    all_tuples = [list(c) for c in itertools.product(ALL_5_CHARS, repeat=n_seats)]
    repeat_combos = [c for c in all_tuples if len(set(c)) < n_seats]

    out: list[list[str]] = []
    for i in range(count):
        if i % 5 == 4 and repeat_combos:
            base = list(repeat_combos[(i // 5) % len(repeat_combos)])
        else:
            base = list(distinct_combos[i % len(distinct_combos)])
        perm = rng.permutation(len(base))
        out.append([base[int(k)] for k in perm])
    return out


def generate_coop_splits(out_path: Path | None = None) -> dict[str, Any]:
    forbidden = load_all_existing_split_seeds()
    rng = np.random.default_rng(2026121208)
    used = set(forbidden)

    def next_seed() -> str:
        while True:
            s = "".join(STS2_SEED_ALPHABET[int(x)] for x in rng.integers(0, len(STS2_SEED_ALPHABET), size=12))
            if s not in used:
                used.add(s)
                return s

    def make_panel(per_seat_cnt: int, noisy_partner: bool = False) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for n_seats in (2, 3, 4):
            lineups = build_diverse_lineups(n_seats, per_seat_cnt, rng)
            for idx, lineup in enumerate(lineups):
                rec: dict[str, Any] = {
                    "id": f"{'carry' if noisy_partner else 'coop'}_{n_seats}p_{idx:03d}",
                    "seed": next_seed(),
                    "n_seats": n_seats,
                    "characters": lineup,
                    "ascension": 10,
                }
                if noisy_partner:
                    rec["noisy_seat"] = int(idx % n_seats)
                items.append(rec)
        return items

    val_panel = make_panel(32, noisy_partner=False)         # 96 games (32 x 2P/3P/4P)
    test_panel = make_panel(120, noisy_partner=False)       # 360 games (120 x 2P/3P/4P)
    carry_test_panel = make_panel(32, noisy_partner=True)   # 96 games (32 x 2P/3P/4P)

    payload: dict[str, Any] = {
        "name": "sts2_coop_234p_a10_zero_leakage_v1",
        "ascension": 10,
        "shielded_prior_seeds": len(forbidden),
        "counts": {
            "val": len(val_panel),
            "test": len(test_panel),
            "carry_test": len(carry_test_panel),
        },
        "splits": {
            "val": val_panel,
            "test": test_panel,
            "carry_test": carry_test_panel,
        },
    }
    target = out_path or (REPO_ROOT / "training_project" / "configs" / "coop_234p_a10_splits.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = generate_coop_splits()
    print(f"Generated Co-op Zero-Leakage Splits: {res['counts']} (shielded={res['shielded_prior_seeds']})")
