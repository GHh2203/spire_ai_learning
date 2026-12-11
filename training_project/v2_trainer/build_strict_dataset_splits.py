"""构建零数据泄露 (Zero-Leakage) 的 210 种子《杀戮尖塔 2》Ascension 10 三集标准划分 (超过此前 50 局盲测 4.2 倍规模):
  - Train (训练集, 80 种子): DEFECT-a10-dev1000.json[0:80]     -> 仅用于挖掘训练难例与在线微调 27.86M V2 残差适配器
  - Val   (验证集, 50 种子): DEFECT-a10-dev1000.json[80:130]   -> 仅用于优选 V2 残差强度 alpha 与 Boss-CVaR 搜索超参
  - Test  (盲测集, 80 种子): DEFECT-a10-blind1000.json[50:130] -> 完全隔离的独立终局盲测集 (同时避开此前测过的 [0:50]!),
                                                                 仅在全部训练与验证超参冻结后一次性揭盲评测!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PANELS_DIR = REPO_ROOT / "training_project" / "spirenet" / "eval" / "panels"
OUT_PATH = REPO_ROOT / "training_project" / "configs" / "defect_a10_210_splits.json"


def canonical_seed(s: str) -> str:
    return s.upper().replace("O", "0").replace("I", "1").strip()


def sha256_list(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()


def build_splits(
    n_train: int = 80,
    n_val: int = 50,
    n_test: int = 80,
    blind_offset: int = 50,
    write_default: bool = True,
) -> dict:
    dev_panel = json.loads((PANELS_DIR / "DEFECT-a10-dev1000.json").read_text(encoding="utf-8"))
    blind_panel = json.loads((PANELS_DIR / "DEFECT-a10-blind1000.json").read_text(encoding="utf-8"))

    dev_seeds = [canonical_seed(s) for s in dev_panel["seeds"]]
    blind_seeds = [canonical_seed(s) for s in blind_panel["seeds"]]

    previously_inspected = set(blind_seeds[:blind_offset])
    train_seeds = dev_seeds[:n_train]
    val_seeds = dev_seeds[n_train : n_train + n_val]
    test_seeds = blind_seeds[blind_offset : blind_offset + n_test]

    s_train, s_val, s_test = set(train_seeds), set(val_seeds), set(test_seeds)
    assert len(s_train) == n_train and len(s_val) == n_val and len(s_test) == n_test
    assert not (s_train & s_val), "Train/Val overlap!"
    assert not (s_train & s_test), "Train/Test overlap!"
    assert not (s_val & s_test), "Val/Test overlap!"
    assert not (s_test & previously_inspected), "Test overlaps previously inspected blind[:50]!"

    payload = {
        "name": f"DEFECT-A10-Strict-{n_train+n_val+n_test}-Split-v01150",
        "character": "DEFECT",
        "ascension": 10,
        "counts": {
            "train": n_train,
            "val": n_val,
            "test": n_test,
            "total": n_train + n_val + n_test,
        },
        "fingerprints_sha256": {
            "train": sha256_list(train_seeds),
            "val": sha256_list(val_seeds),
            "test": sha256_list(test_seeds),
        },
        "leakage_checks": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
            "test_prev_blind50_overlap": 0,
        },
        "splits": {
            "train": train_seeds,
            "val": val_seeds,
            "test": test_seeds,
        },
    }
    if write_default:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


if __name__ == "__main__":
    d = build_splits()
    print(json.dumps({k: v for k, v in d.items() if k != "splits"}, indent=2, ensure_ascii=False))
