"""Losslessly migrate a full or slim SpireNet checkpoint across a same-layout append-only vocab update.

Usage (from py/)::

    python -B scripts/migrate_vocab.py \
        --in ../checkpoints/old.pt --out ../checkpoints/new.pt \
        --old-vocab /path/to/old/vocab.json \
        --new-vocab ../host/vocab/vocab.json \
        --new-catalog ../host/vocab/catalog.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spire.vocab_migration import migrate_checkpoint_vocab


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="src", type=Path, required=True, help="Input checkpoint .pt (full or slim EMA)")
    ap.add_argument("--out", dest="dst", type=Path, required=True, help="Output checkpoint .pt (must not exist)")
    ap.add_argument("--old-vocab", type=Path, required=True, help="Old vocab.json matching the input checkpoint")
    ap.add_argument("--old-catalog", type=Path, default=None, help="Optional old catalog.json for extra hash check")
    ap.add_argument("--new-vocab", type=Path, required=True, help="New append-only vocab.json with same TokenLayout")
    ap.add_argument("--new-catalog", type=Path, default=None, help="New catalog.json matching --new-vocab")
    ap.add_argument(
        "--removal-ratings",
        type=Path,
        default=None,
        help="Optional new removal-ratings.json (validated against --new-vocab; updates tokenizer.removal_ratings)",
    )
    ap.add_argument(
        "--basename-paths",
        action="store_true",
        default=None,
        help="Store bare filenames (vocab.json / catalog.json) in extra metadata (default: automatic for slim checkpoints)",
    )
    a = ap.parse_args(argv)
    info = migrate_checkpoint_vocab(
        a.src,
        a.dst,
        old_vocab_path=a.old_vocab,
        new_vocab_path=a.new_vocab,
        new_catalog_path=a.new_catalog,
        old_catalog_path=a.old_catalog,
        removal_ratings_path=a.removal_ratings,
        basename_paths=a.basename_paths,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
