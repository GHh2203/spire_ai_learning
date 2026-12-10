"""Boss-door deck telemetry: the per-stage sums an actor reports and their interval summary."""
from __future__ import annotations

from typing import Any, Mapping

BOSS_DOOR_STAGES = ("act1", "act2", "act3_b1", "act3_b2", "all")
BOSS_DOOR_SUM_KEYS = (
    "n",
    "deck_size_sum",
    "prefer_copies_sum",
    "prefer_upgraded_sum",
    "total_upgraded_sum",
    "deck_le28_n",
    "basic_copies_sum",
    "avoid_copies_sum",
)


def summarize_boss_doors(sums: Mapping[str, Mapping[str, int]]) -> dict[str, dict[str, Any]]:
    """Convert raw per-stage Boss-door deck sums into compact interval summaries with means."""
    out: dict[str, dict[str, Any]] = {}
    for st in BOSS_DOOR_STAGES:
        b = sums.get(st)
        if not b:
            continue
        n = int(b.get("n", 0))
        if n <= 0:
            continue
        out[st] = {
            "n": n,
            "deck_size_mean": round(b["deck_size_sum"] / n, 2),
            "prefer_copies_mean": round(b["prefer_copies_sum"] / n, 2),
            "prefer_upgraded_mean": round(b["prefer_upgraded_sum"] / n, 2),
            "total_upgraded_mean": round(b["total_upgraded_sum"] / n, 2),
            "deck_le28_rate": round(b["deck_le28_n"] / n, 4),
            "basic_copies_mean": round(b["basic_copies_sum"] / n, 2),
            "avoid_copies_mean": round(b["avoid_copies_sum"] / n, 2),
        }
    return out
