"""Catalog-driven deck-concentration & low-pick-rate telemetry for eval games.jsonl (section 26 item 2).

Reports two concentration metrics per eval run:
  1. Act-3 Boss A door deck share by character mechanic family (automatically resolved from
     ``vocab.json`` + ``catalog.json`` via :func:`spire.mechanics.discover_mechanic_groups`
     and catalog attributes): share of door decks containing >=1 card (and >=2 cards), plus
     mean copies per door deck.
  2. Count (and list) of Common draftable cards whose empirical take rate
     (``door_copies / door_run_offers``) is ``<= thresh`` (default 2%).

Zero hardcoded card lists live inside ``spire/``; this standalone reporting tool lives under
``py/scripts/`` and reads the host ``vocab.json`` and ``catalog.json``.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from spire.host import REPO
from spire.mechanics import discover_mechanic_groups, draftable_card_pools
from spire.vocab import Catalog, Vocab


def _base_card(name: str) -> str:
    return str(name).split("+", 1)[0].upper()


def build_character_families(
    character: str,
    vocab: Vocab,
    catalog: Catalog,
) -> list[tuple[str, set[str]]]:
    """Build character mechanic families purely from v0.114.0 catalog & discover_mechanic_groups."""
    ch = character.upper()
    char_id = vocab.id("character", ch)
    cards = vocab["card"].entries
    pools = draftable_card_pools(vocab, catalog)
    pool_ids = [int(i) for i in pools.get(char_id, ()).tolist()]
    gmap: dict[str, set[str]] = {
        gname: {cards[int(i)] for i in arr.tolist()}
        for gname, arr in discover_mechanic_groups(vocab, catalog).get(char_id, ())
    }

    def _by_pred(pred) -> set[str]:
        out: set[str] = set()
        for cid in pool_ids:
            rec = catalog.entry("card", cid, 0) or {}
            if pred(cards[cid], rec):
                out.add(cards[cid])
        return out

    if ch == "REGENT":
        forge_blade = set(gmap.get("forge", set())) | set(gmap.get("blade", set()))
        # Star payoffs: cards spending stars (star_cost > 0 or spend-star text) or scaling on stars
        star_payoff = _by_pred(
            lambda nm, r: (
                int(r.get("star_cost", -1) or -1) > 0
                or "singlestaricon" in str(r.get("text") or "").lower()
                or "staricons" in str(r.get("text") or "").lower()
            )
        )
        minion = _by_pred(lambda nm, r: "minion" in str(r.get("text") or "").lower())
        strength_vigor = _by_pred(
            lambda nm, r: (
                ("strength" in str(r.get("text") or "").lower() and "lose" not in str(r.get("text") or "").lower())
                or "vigor" in str(r.get("text") or "").lower()
            )
        )
        return [
            ("forge_blade", forge_blade),
            ("star_payoff", star_payoff),
            ("minion", minion),
            ("strength_vigor", strength_vigor),
        ]

    if ch == "NECROBINDER":
        return [
            ("doom", set(gmap.get("doom", set()))),
            ("osty_summon", set(gmap.get("osty", set())) | set(gmap.get("summon", set()))),
            ("soul", set(gmap.get("soul", set()))),
            ("ethereal", set(gmap.get("ethereal", set()))),
            ("exhaust", set(gmap.get("exhaust", set()))),
        ]

    if ch == "IRONCLAD":
        exhaust = _by_pred(
            lambda nm, r: (
                "exhaust" in str(r.get("text") or "").lower()
                or any(str(k).lower() == "exhaust" for k in (r.get("keywords") or ()))
            )
        )
        block_payoff = _by_pred(
            lambda nm, r: (
                "block" in str(r.get("text") or "").lower()
                and str(r.get("type") or "") in ("Power", "Attack")
            )
        )
        return [
            ("strength", set(gmap.get("strength", set()))),
            ("exhaust", exhaust),
            ("hploss", set(gmap.get("hploss", set()))),
            ("vulnerable", set(gmap.get("vulnerable", set()))),
            ("strike", set(gmap.get("strike", set()))),
            ("block_payoff", block_payoff),
        ]

    # Generic fallback: top 5 discovered mechanic groups
    return [(g, set(s)) for g, s in list(gmap.items())[:5]]


def analyze_concentration(
    games_path: Path,
    character: str,
    vocab: Vocab,
    catalog: Catalog,
    *,
    common_thresh: float = 0.02,
    min_offers: int = 20,
) -> dict[str, Any]:
    ch = character.upper()
    char_id = vocab.id("character", ch)
    cards = vocab["card"].entries
    pools = draftable_card_pools(vocab, catalog)
    pool_ids = [int(i) for i in pools.get(char_id, ()).tolist()]
    common_cards = sorted(
        cards[cid]
        for cid in pool_ids
        if str((catalog.entry("card", cid, 0) or {}).get("rarity", "")) == "Common"
    )
    families = build_character_families(ch, vocab, catalog)

    rows = [json.loads(line) for line in games_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    door_rows = [r for r in rows if r.get("act3_door_deck") is not None]
    n_games = len(rows)
    n_door = len(door_rows)

    # 1. Act-3 door deck share by mechanism family
    fam_stats: dict[str, dict[str, Any]] = {}
    for fname, fcards in families:
        if n_door == 0:
            fam_stats[fname] = {"pool_n": len(fcards), "ge1_pct": 0.0, "ge2_pct": 0.0, "mean_copies": 0.0}
            continue
        counts = [
            sum(1 for c in (r.get("act3_door_deck") or []) if _base_card(c) in fcards)
            for r in door_rows
        ]
        ge1 = sum(1 for k in counts if k >= 1)
        ge2 = sum(1 for k in counts if k >= 2)
        fam_stats[fname] = {
            "pool_n": len(fcards),
            "ge1_pct": round(100.0 * ge1 / n_door, 1),
            "ge2_pct": round(100.0 * ge2 / n_door, 1),
            "mean_copies": round(sum(counts) / n_door, 2),
        }

    # 2. Commonly offered cards (offered >= min_offers times across the full eval, all rarities)
    # Take rate = door_copies / door_offers (computed over Act-3-door-reaching runs to avoid
    # Act-1/2 death bias), eligibility = total offers across the full eval >= min_offers.
    offers_all: Counter[str] = Counter()
    offers_door: Counter[str] = Counter()
    copies_door: Counter[str] = Counter()
    has_offers = any(r.get("card_reward_offers") for r in rows)
    for r in rows:
        for o in (r.get("card_reward_offers") or []):
            for x in (o.get("cards") or []):
                offers_all[_base_card(x)] += 1
    for r in door_rows:
        for o in (r.get("card_reward_offers") or []):
            for x in (o.get("cards") or []):
                offers_door[_base_card(x)] += 1
        for x in (r.get("act3_door_deck") or []):
            copies_door[_base_card(x)] += 1

    offered_rows = []
    for cname, off_tot in sorted(offers_all.items()):
        if off_tot < min_offers:
            continue
        off_d = offers_door[cname]
        cop_d = copies_door[cname]
        rate = (cop_d / off_d) if off_d > 0 else None
        offered_rows.append({
            "card": cname,
            "offers_total": off_tot,
            "offers_door": off_d,
            "door_copies": cop_d,
            "rate": rate,
        })

    eligible = [x for x in offered_rows if x["rate"] is not None]
    low_offered = [x for x in eligible if x["rate"] <= common_thresh]
    low_offered.sort(key=lambda x: (x["rate"], x["card"]))
    top_offered = sorted(eligible, key=lambda x: (-x["rate"], x["card"]))[:5]

    return {
        "character": ch,
        "games": n_games,
        "door_reached": n_door,
        "has_offers": has_offers,
        "families": fam_stats,
        "min_offers": min_offers,
        "offered_ge_min_total": len(eligible),
        "common_thresh": common_thresh,
        "offered_le_thresh_count": len(low_offered),
        "offered_le_thresh": [
            {
                "card": x["card"],
                "offers": x["offers_total"],
                "offers_door": x["offers_door"],
                "copies": x["door_copies"],
                "pct": round(100.0 * x["rate"], 2),
            }
            for x in low_offered
        ],
        "offered_top5": [
            {
                "card": x["card"],
                "offers": x["offers_total"],
                "copies": x["door_copies"],
                "pct": round(100.0 * x["rate"], 1),
            }
            for x in top_offered
        ],
    }


def format_one_line(res: dict[str, Any]) -> str:
    fparts = [
        f"{k}={v['ge1_pct']:.1f}%({v['mean_copies']:.2f})"
        for k, v in res["families"].items()
    ]
    low_names = ",".join(f"{x['card']}({x['pct']:.1f}%)" for x in res["offered_le_thresh"]) or "none"
    return (
        f"CONCENTRATION {res['character']} door={res['door_reached']}/{res['games']} | "
        + " ".join(fparts)
        + f" | offered>={res['min_offers']} & <=2%: {res['offered_le_thresh_count']}/{res['offered_ge_min_total']} [{low_names}]"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Deck concentration & low-pick commonly-offered card analyzer")
    ap.add_argument("--games", required=True, type=Path)
    ap.add_argument("--character", required=True, type=str)
    ap.add_argument("--vocab-json", type=Path, default=REPO / "host" / "vocab" / "vocab.json")
    ap.add_argument("--catalog-json", type=Path, default=REPO / "host" / "vocab" / "catalog.json")
    ap.add_argument("--common-thresh", type=float, default=0.02)
    ap.add_argument("--min-offers", type=int, default=150)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    v = Vocab.load(args.vocab_json)
    c = Catalog.load(args.catalog_json, v)
    res = analyze_concentration(
        args.games, args.character, v, c,
        common_thresh=args.common_thresh, min_offers=args.min_offers,
    )
    print(format_one_line(res))
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
