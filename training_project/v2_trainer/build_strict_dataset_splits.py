"""构建全 5 官方角色零数据泄露 (Zero-Leakage) 的 210 种子《杀戮尖塔 2》Ascension 10 三集标准划分:
  - Train (训练集, 80 种子): <CHAR>-a10-dev1000.json[0:80]     -> 仅用于挖掘训练难例或离线基线诊断
  - Val   (验证集, 50 种子): <CHAR>-a10-dev1000.json[80:130]   -> 仅用于优选 V2.3 残差强度 alpha 与训练中途门控
  - Test  (盲测集, 80 种子): <CHAR>-a10-blind1000.json[50:130] -> 完全隔离的独立终局盲测集 (避开 [:50]),
                                                                  仅在全部训练与验证超参冻结后一次性揭盲评测!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PANELS_DIR = REPO_ROOT / "training_project" / "spirenet" / "eval" / "panels"
CONFIGS_DIR = REPO_ROOT / "training_project" / "configs"

OFFICIAL_FIVE_CHARACTERS: tuple[str, ...] = (
    "DEFECT",
    "IRONCLAD",
    "SILENT",
    "REGENT",
    "NECROBINDER",
)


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
    character: str = "DEFECT",
) -> dict:
    char_up = character.strip().upper()
    dev_panel = json.loads((PANELS_DIR / f"{char_up}-a10-dev1000.json").read_text(encoding="utf-8"))
    blind_panel = json.loads((PANELS_DIR / f"{char_up}-a10-blind1000.json").read_text(encoding="utf-8"))

    dev_raw = dev_panel["seeds"] if isinstance(dev_panel, dict) and "seeds" in dev_panel else dev_panel
    blind_raw = blind_panel["seeds"] if isinstance(blind_panel, dict) and "seeds" in blind_panel else blind_panel

    dev_seeds = [canonical_seed(x["seed"] if isinstance(x, dict) else str(x)) for x in dev_raw]
    blind_seeds = [canonical_seed(x["seed"] if isinstance(x, dict) else str(x)) for x in blind_raw]

    previously_inspected = set(blind_seeds[:blind_offset])
    train_seeds = dev_seeds[:n_train]
    val_seeds = dev_seeds[n_train : n_train + n_val]
    test_seeds = blind_seeds[blind_offset : blind_offset + n_test]

    s_train, s_val, s_test = set(train_seeds), set(val_seeds), set(test_seeds)
    assert len(s_train) == n_train and len(s_val) == n_val and len(s_test) == n_test
    assert not (s_train & s_val), f"{char_up}: Train/Val overlap!"
    assert not (s_train & s_test), f"{char_up}: Train/Test overlap!"
    assert not (s_val & s_test), f"{char_up}: Val/Test overlap!"
    assert not (s_test & previously_inspected), f"{char_up}: Test overlaps previously inspected blind[:50]!"

    payload = {
        "name": f"{char_up}-A10-Strict-{n_train+n_val+n_test}-Split-v01150",
        "character": char_up,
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
        CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = CONFIGS_DIR / f"{char_up.lower()}_a10_210_splits.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def build_all_five_character_splits() -> dict[str, dict]:
    return {ch: build_splits(character=ch, write_default=True) for ch in OFFICIAL_FIVE_CHARACTERS}


if __name__ == "__main__":
    all_sp = build_all_five_character_splits()
    for ch, d in all_sp.items():
        print(ch, json.dumps({k: v for k, v in d.items() if k != "splits"}, ensure_ascii=False))
