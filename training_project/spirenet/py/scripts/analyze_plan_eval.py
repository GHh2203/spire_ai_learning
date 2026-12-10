#!/usr/bin/env python3
"""Plan-Conditioned Evaluation Analyzer, Exogenous Baseline-Offer Slicer & Act-3 Door Telemetry (§10b / §13 ④).

Compares a plan-conditioned ``games.jsonl`` (candidate) against a free-policy ``games.jsonl``
(baseline) on matched seeds:
  * Slices "main-archetype key card not offered" STRICTLY on the exogenous baseline arm's
    ``card_reward_offers`` by default (``--slice-source base``), refusing silent fallback to
    endogenous ``final_deck`` unless ``--allow-final-deck-fallback`` is explicitly requested.
  * Summarizes per-plan Act-3 Boss A door reach, deck size, plan-card count, plan share,
    entering HP fraction, and door-conditioned win rate (resolving exact plan card sets via
    ``--plans-json`` + ``spire.plans.PlanLibrary``).
  * Summarizes inference-time plan selection diagnostics.

IMPORTANT: Character key-card presets exist strictly inside this measurement tool (never inside
``spire/`` training or inference modules).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PY_ROOT = Path(__file__).resolve().parents[1]
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

from spire.evalpanel import mcnemar_exact, wilson_interval  # noqa: E402
from spire.mechanics import discover_mechanic_groups  # noqa: E402
from spire.host import real_host_spec  # noqa: E402
from spire.metrics import canonical_lineup  # noqa: E402
from spire.plans import PlanLibrary  # noqa: E402
from spire.vocab import Catalog, Vocab  # noqa: E402

DEFAULT_KEY_CARDS: dict[str, tuple[str, ...]] = {
    "FOOL": ("MYTHIC_FORM", "WAH_SYMPHONY", "MOTIF", "WAH_CHO_KI"),
    "SILENT": ("ACCELERANT", "NOXIOUS_FUMES", "DEADLY_POISON", "BOUNCING_FLASK"),
}

SLICE_SOURCES = ("base", "cand", "auto")


class MissingOfferLogError(ValueError):
    """Raised when required exogenous ``card_reward_offers`` are missing and fallback is disallowed."""


@dataclass(frozen=True)
class ResolvedPlan:
    """Resolved named plan with its exact normalized uppercase card-name set."""

    id: int
    name: str
    cards: frozenset[str]
    mode: str = "prefer"


def load_games_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_win(row: Mapping[str, Any]) -> bool:
    if "win" in row:
        return bool(row["win"])
    return str(row.get("result", "")).lower() == "win"


def _pair_key(row: Mapping[str, Any]) -> tuple[str, str, int]:
    seed = str(row.get("seed", row.get("seed_id", "")))
    lineup = canonical_lineup(str(row.get("lineup", ""))) if row.get("lineup") else ""
    asc = int(row.get("ascension", 0))
    return seed, lineup, asc


def _infer_character(rows: Sequence[Mapping[str, Any]]) -> str:
    chars = Counter()
    for r in rows:
        lu = str(r.get("lineup", "")).strip().upper()
        if lu:
            for part in lu.split("+"):
                if part:
                    chars[part] += 1
    if not chars:
        return "FOOL"
    return chars.most_common(1)[0][0]


def _normalize_card(name: Any) -> str:
    if isinstance(name, Mapping):
        raw = str(name.get("card") or name.get("name") or "")
    else:
        raw = str(name)
    return raw.split("+", 1)[0].strip().upper()


def _normalize_deck_list(val: Any) -> list[str] | None:
    if not isinstance(val, list):
        return None
    cards: list[str] = []
    for item in val:
        if isinstance(item, Mapping):
            cname = _normalize_card(item)
            cnt = int(item.get("count", 1))
            if cname:
                cards.extend([cname] * max(1, cnt))
        else:
            cname = _normalize_card(item)
            if cname:
                cards.append(cname)
    return cards


def _extract_final_deck_cards(row: Mapping[str, Any]) -> list[str] | None:
    for k in ("final_deck", "deck", "deck_cards"):
        cards = _normalize_deck_list(row.get(k))
        if cards is not None:
            return cards
    return None


def _load_vocab_and_catalog(
    *,
    vocab_dir: Path | None = None,
    vocab_json: Path | None = None,
    catalog_json: Path | None = None,
    host_config: Path | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
) -> tuple[Vocab | None, Catalog | None]:
    if vocab is not None:
        return vocab, catalog
    vpath = vocab_json
    cpath = catalog_json
    if vocab_dir is not None:
        if vpath is None:
            vpath = vocab_dir / "vocab.json"
        if cpath is None:
            cand_cat = vocab_dir / "catalog.json"
            if cand_cat.is_file():
                cpath = cand_cat
    if vpath is None and host_config is not None:
        spec = real_host_spec(host_config)
        vpath = spec.vocab
        if cpath is None:
            cpath = spec.catalog
    if vpath is None:
        return None, catalog
    v = Vocab.load(vpath)
    c = catalog if catalog is not None else (Catalog.load(cpath, v) if cpath is not None else None)
    return v, c


def resolved_plans_from_library(lib: PlanLibrary, vocab: Vocab) -> dict[int, ResolvedPlan]:
    """Convert a resolved :class:`spire.plans.PlanLibrary` into ``{plan_id: ResolvedPlan}``."""
    card_entries = vocab["card"].entries
    out: dict[int, ResolvedPlan] = {}
    for p in lib.plans:
        cset = frozenset(_normalize_card(card_entries[cid]) for cid in p.card_ids if 0 <= cid < len(card_entries))
        out[int(p.id)] = ResolvedPlan(id=int(p.id), name=str(p.name), cards=cset, mode=str(p.mode))
    return out


def load_catalog_mechanic_groups(
    character: str,
    *,
    vocab_dir: Path | None = None,
    vocab_json: Path | None = None,
    catalog_json: Path | None = None,
    host_config: Path | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
) -> dict[str, frozenset[str]]:
    """Auto-discover catalog mechanic groups for ``character`` via :func:`spire.mechanics.discover_mechanic_groups`."""
    v, c = _load_vocab_and_catalog(
        vocab_dir=vocab_dir,
        vocab_json=vocab_json,
        catalog_json=catalog_json,
        host_config=host_config,
        vocab=vocab,
        catalog=catalog,
    )
    if v is None or c is None or "character" not in v.categories or "card" not in v.categories:
        return {}
    ch_name = character.strip().upper()
    ch_entries = v["character"].entries
    ch_id = v.id("character", ch_name)
    if ch_id < 2 or ch_id >= len(ch_entries) or ch_entries[ch_id] != ch_name:
        return {}
    card_entries = v["card"].entries
    discovered = discover_mechanic_groups(v, c).get(ch_id, ())
    out: dict[str, frozenset[str]] = {}
    for gname, arr in discovered:
        cset = frozenset(
            _normalize_card(card_entries[int(cid)])
            for cid in arr.tolist()
            if 0 <= int(cid) < len(card_entries)
        )
        if cset:
            out[str(gname)] = cset
    return out


def load_resolved_plans(
    plans_json: Path,
    *,
    vocab_dir: Path | None = None,
    vocab_json: Path | None = None,
    catalog_json: Path | None = None,
    host_config: Path | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
) -> dict[int, ResolvedPlan]:
    """Load plan definitions from ``plans_json`` and resolve each plan's exact card-name set.

    When vocab/catalog are provided (directly, via ``vocab_dir`` / ``vocab_json`` + ``catalog_json``,
    or via ``host_config``), delegates resolution to :meth:`spire.plans.PlanLibrary.load` so
    ``mechanic_groups`` and ``exclude_groups`` match training bit-for-bit. If no vocab/catalog is
    supplied, only plans defined purely via explicit ``include_cards`` (no mechanic groups) can be
    resolved directly; otherwise raises ``ValueError`` with instructions.
    """
    vocab, catalog = _load_vocab_and_catalog(
        vocab_dir=vocab_dir,
        vocab_json=vocab_json,
        catalog_json=catalog_json,
        host_config=host_config,
        vocab=vocab,
        catalog=catalog,
    )

    if vocab is not None:
        lib = PlanLibrary.load(plans_json, vocab, catalog)
        return resolved_plans_from_library(lib, vocab)

    raw = json.loads(plans_json.read_text(encoding="utf-8"))
    raw_plans = raw.get("plans")
    if not isinstance(raw_plans, list) or not raw_plans:
        raise ValueError(f"{plans_json}: missing non-empty 'plans' list")
    uses_groups = any(bool(p.get("mechanic_groups")) or bool(p.get("exclude_groups")) for p in raw_plans)
    if uses_groups:
        raise ValueError(
            f"{plans_json} uses mechanic_groups/exclude_groups and requires vocab+catalog to resolve via "
            f"spire.plans.PlanLibrary. Pass --vocab-dir <dir> (or --vocab-json + --catalog-json, or --host-config <toml>)."
        )
    out: dict[int, ResolvedPlan] = {}
    for p in raw_plans:
        pid = int(p["id"])
        name = str(p["name"])
        mode = str(p.get("mode", "prefer"))
        inc = {_normalize_card(c) for c in (p.get("include_cards") or ()) if _normalize_card(c)}
        exc = {_normalize_card(c) for c in (p.get("exclude_cards") or ()) if _normalize_card(c)}
        out[pid] = ResolvedPlan(id=pid, name=name, cards=frozenset(inc - exc), mode=mode)
    return out


def load_seed_set(path: Path) -> frozenset[str]:
    """Load a seed panel JSON (``{"seeds": [...]}``) or plain JSON list of seed strings."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    seeds = raw["seeds"] if isinstance(raw, Mapping) and "seeds" in raw else raw
    if not isinstance(seeds, list):
        raise ValueError(f"{path}: expected a panel object with 'seeds' or a JSON list of seed strings")
    return frozenset(str(s) for s in seeds)


def _count_offer_hits(row: Mapping[str, Any], key_cards: set[str], max_act: int) -> int | None:
    offers = row.get("card_reward_offers")
    if not isinstance(offers, list):
        return None
    hits = 0
    for o in offers:
        if int(o.get("act", 0)) <= max_act:
            for c in o.get("cards", ()):
                if _normalize_card(c) in key_cards:
                    hits += 1
    return hits


def _count_deck_hits(row: Mapping[str, Any], key_cards: set[str]) -> int | None:
    deck = _extract_final_deck_cards(row)
    if deck is None:
        return None
    return sum(1 for c in deck if c in key_cards)


def count_key_card_hits_for_pair(
    cand_row: Mapping[str, Any],
    base_row: Mapping[str, Any],
    key_cards: set[str],
    *,
    max_act: int = 2,
    slice_source: str = "base",
    allow_final_deck_fallback: bool = False,
) -> tuple[int | None, str]:
    """Count occurrences of ``key_cards`` offered in Acts ``1..max_act``.

    Returns ``(hit_count, source_label)``.
    * ``slice_source="base"`` (default): strictly uses ``base.card_reward_offers`` (exogenous to
      candidate plan switches); NEVER falls back to ``cand`` offers or ``final_deck`` unless
      ``allow_final_deck_fallback=True`` (which still only reads ``base`` final deck).
    * ``slice_source="cand"``: uses ``cand.card_reward_offers`` (and optional ``cand`` final deck).
    * ``slice_source="auto"``: prefers ``base.card_reward_offers``, else ``cand.card_reward_offers``,
      else ``final_deck`` ONLY when ``allow_final_deck_fallback=True``.
    """
    if slice_source not in SLICE_SOURCES:
        raise ValueError(f"invalid slice_source {slice_source!r}; expected one of {SLICE_SOURCES}")

    if slice_source == "base":
        hits = _count_offer_hits(base_row, key_cards, max_act)
        if hits is not None:
            return hits, "base.card_reward_offers"
        if allow_final_deck_fallback:
            dhits = _count_deck_hits(base_row, key_cards)
            if dhits is not None:
                return dhits, "base.final_deck_fallback"
        return None, "missing_base_offers"

    if slice_source == "cand":
        hits = _count_offer_hits(cand_row, key_cards, max_act)
        if hits is not None:
            return hits, "cand.card_reward_offers"
        if allow_final_deck_fallback:
            dhits = _count_deck_hits(cand_row, key_cards)
            if dhits is not None:
                return dhits, "cand.final_deck_fallback"
        return None, "missing_cand_offers"

    # slice_source == "auto"
    for side, row in (("base", base_row), ("cand", cand_row)):
        hits = _count_offer_hits(row, key_cards, max_act)
        if hits is not None:
            return hits, f"{side}.card_reward_offers"
    if allow_final_deck_fallback:
        for side, row in (("base", base_row), ("cand", cand_row)):
            dhits = _count_deck_hits(row, key_cards)
            if dhits is not None:
                return dhits, f"{side}.final_deck_fallback"
    return None, "unavailable"


def wilson_win_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Win count, win rate (%), and 95% Wilson CI (%) for a standalone set of games."""
    n = len(rows)
    if n == 0:
        return {
            "games": 0,
            "wins": 0,
            "win_rate_pct": None,
            "wilson_lo_pct": None,
            "wilson_hi_pct": None,
        }
    wins = sum(_is_win(r) for r in rows)
    lo, hi = wilson_interval(wins, n)
    return {
        "games": n,
        "wins": wins,
        "win_rate_pct": round(100.0 * wins / n, 2),
        "wilson_lo_pct": round(100.0 * lo, 2),
        "wilson_hi_pct": round(100.0 * hi, 2),
    }


def paired_win_stats(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {
            "pairs": 0,
            "cand_wins": 0,
            "base_wins": 0,
            "cand_win_rate_pct": None,
            "cand_wilson_ci_pct": [None, None],
            "base_win_rate_pct": None,
            "base_wilson_ci_pct": [None, None],
            "diff_pp": None,
            "gained": 0,
            "lost": 0,
            "both": 0,
            "neither": 0,
            "mcnemar_z": 0.0,
            "mcnemar_p": 1.0,
        }
    gained = lost = both = neither = 0
    for c, b in pairs:
        cw, bw = _is_win(c), _is_win(b)
        if cw and bw:
            both += 1
        elif cw and not bw:
            gained += 1
        elif not cw and bw:
            lost += 1
        else:
            neither += 1
    cand_w = both + gained
    base_w = both + lost
    c_lo, c_hi = wilson_interval(cand_w, n)
    b_lo, b_hi = wilson_interval(base_w, n)
    disc = gained + lost
    z = (gained - lost) / math.sqrt(disc) if disc > 0 else 0.0
    p = mcnemar_exact(gained, lost)
    return {
        "pairs": n,
        "cand_wins": cand_w,
        "base_wins": base_w,
        "cand_win_rate_pct": round(100.0 * cand_w / n, 2),
        "cand_wilson_ci_pct": [round(100.0 * c_lo, 2), round(100.0 * c_hi, 2)],
        "base_win_rate_pct": round(100.0 * base_w / n, 2),
        "base_wilson_ci_pct": [round(100.0 * b_lo, 2), round(100.0 * b_hi, 2)],
        "diff_pp": round(100.0 * (cand_w - base_w) / n, 2),
        "gained": gained,
        "lost": lost,
        "both": both,
        "neither": neither,
        "mcnemar_z": round(z, 3),
        "mcnemar_p": round(p, 6),
    }


def _slice_by_key_cards(
    pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    key_cards: Sequence[str],
    *,
    max_act: int = 2,
    slice_source: str = "base",
    allow_final_deck_fallback: bool = False,
    strict_slice_source: bool = True,
) -> dict[str, Any]:
    kset = {c.strip().upper() for c in key_cards if c.strip()}
    missing: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    at_most_one: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    offered: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    sources: Counter[str] = Counter()
    unclassified = 0

    for c, b in pairs:
        hits, src = count_key_card_hits_for_pair(
            c,
            b,
            kset,
            max_act=max_act,
            slice_source=slice_source,
            allow_final_deck_fallback=allow_final_deck_fallback,
        )
        sources[src] += 1
        if hits is None:
            unclassified += 1
            continue
        if hits == 0:
            missing.append((c, b))
        else:
            offered.append((c, b))
        if hits <= 1:
            at_most_one.append((c, b))

    if strict_slice_source and pairs and not allow_final_deck_fallback and unclassified > 0:
        n_pairs = len(pairs)
        if slice_source == "base":
            raise MissingOfferLogError(
                f"Exogenous baseline offer logs missing: {unclassified}/{n_pairs} paired baseline rows lack "
                f"'card_reward_offers' (slice_source='base' refuses silent fallback to candidate offers or "
                f"endogenous final_deck). Re-run baseline with updated spire.habit_eval (which always logs "
                f"card_reward_offers), or explicitly pass --slice-source auto (or --slice-source auto "
                f"--allow-final-deck-fallback for legacy diagnostics)."
            )
        if slice_source == "cand":
            raise MissingOfferLogError(
                f"Candidate offer logs missing: {unclassified}/{n_pairs} paired candidate rows lack "
                f"'card_reward_offers' (slice_source='cand' refuses silent final_deck fallback). "
                f"Pass --allow-final-deck-fallback only for legacy diagnostics."
            )
        raise MissingOfferLogError(
            f"Offer logs missing on both arms: {unclassified}/{n_pairs} paired rows lack "
            f"'card_reward_offers' on both base and cand (refusing silent endogenous final_deck fallback). "
            f"Pass --allow-final-deck-fallback explicitly for legacy diagnostics."
        )

    return {
        "key_cards": list(key_cards),
        "max_act": int(max_act),
        "slice_source": slice_source,
        "allow_final_deck_fallback": bool(allow_final_deck_fallback),
        "sources": dict(sorted(sources.items())),
        "unclassified": unclassified,
        "missing": paired_win_stats(missing),
        "at_most_one": paired_win_stats(at_most_one),
        "offered": paired_win_stats(offered),
    }


def _plan_display_name(plan_id: int | None, resolved_plans: Mapping[int, ResolvedPlan] | None) -> str:
    if plan_id is None:
        return "all"
    if plan_id == 0:
        return "free"
    if resolved_plans and plan_id in resolved_plans:
        return resolved_plans[plan_id].name
    return f"plan_{plan_id}"


def _summarize_act3_group(
    reached_rows: Sequence[Mapping[str, Any]],
    *,
    denom_games: int,
    plan_id: int | None,
    plan_name: str,
    resolved_plans: Mapping[int, ResolvedPlan] | None,
    mechanic_groups: Mapping[str, frozenset[str]] | None = None,
    arm_reached_total: int | None = None,
    group_total_games: int | None = None,
) -> dict[str, Any]:
    n_reached = len(reached_rows)
    wins = sum(_is_win(r) for r in reached_rows)
    deck_sizes: list[int] = []
    hp_fracs: list[float] = []
    own_plan_cards: list[int] = []
    own_plan_shares: list[float] = []
    per_plan_lists: dict[str, list[int]] = (
        {p.name: [] for _, p in sorted(resolved_plans.items())} if resolved_plans else {}
    )
    mech_counts: dict[str, list[int]] = (
        {g: [] for g in sorted(mechanic_groups)} if mechanic_groups else {}
    )
    mech_shares: dict[str, list[float]] = (
        {g: [] for g in sorted(mechanic_groups)} if mechanic_groups else {}
    )
    other_counts: list[int] = []
    other_shares: list[float] = []
    mech_union: frozenset[str] = (
        frozenset().union(*mechanic_groups.values()) if mechanic_groups else frozenset()
    )
    union_cards: frozenset[str] = (
        frozenset().union(*(p.cards for p in resolved_plans.values())) if resolved_plans else frozenset()
    )
    target_cards: frozenset[str] | None = None
    if resolved_plans:
        if plan_id is not None and plan_id >= 1 and plan_id in resolved_plans:
            target_cards = resolved_plans[plan_id].cards
        elif union_cards:
            target_cards = union_cards

    deck_logged = 0
    for r in reached_rows:
        deck = _normalize_deck_list(r.get("act3_door_deck"))
        dsize_raw = r.get("act3_door_deck_size")
        dsize = int(dsize_raw) if dsize_raw is not None else (len(deck) if deck is not None else None)
        if dsize is not None:
            deck_sizes.append(dsize)
        hp_raw = r.get("act3_door_hp_frac")
        if hp_raw is not None:
            hp_fracs.append(float(hp_raw))
        if deck is not None:
            deck_logged += 1
            eff_size = dsize if (dsize is not None and dsize > 0) else len(deck)
            if target_cards is not None:
                hits = sum(1 for c in deck if c in target_cards)
                own_plan_cards.append(hits)
                if eff_size > 0:
                    own_plan_shares.append(hits / float(eff_size))
            if resolved_plans:
                for _, p in sorted(resolved_plans.items()):
                    per_plan_lists[p.name].append(sum(1 for c in deck if c in p.cards))
            if mechanic_groups:
                for gname, gcards in sorted(mechanic_groups.items()):
                    gh = sum(1 for c in deck if c in gcards)
                    mech_counts[gname].append(gh)
                    if eff_size > 0:
                        mech_shares[gname].append(gh / float(eff_size))
                oh = sum(1 for c in deck if c not in mech_union)
                other_counts.append(oh)
                if eff_size > 0:
                    other_shares.append(oh / float(eff_size))

    mech_comp: dict[str, dict[str, float | None]] = {}
    if mechanic_groups and deck_logged > 0:
        for gname in sorted(mechanic_groups):
            vals = mech_counts[gname]
            shs = mech_shares[gname]
            mech_comp[gname] = {
                "mean_cards": round(float(np.mean(vals)), 2) if vals else None,
                "mean_share": round(float(np.mean(shs)), 4) if shs else None,
            }
        mech_comp["other"] = {
            "mean_cards": round(float(np.mean(other_counts)), 2) if other_counts else None,
            "mean_share": round(float(np.mean(other_shares)), 4) if other_shares else None,
        }

    out: dict[str, Any] = {
        "plan_id": plan_id,
        "plan_name": plan_name,
        "reached_count": n_reached,
        "reached_pct": round(100.0 * n_reached / denom_games, 2) if denom_games > 0 else None,
        "wins": wins,
        "act3_door_win_rate_pct": round(100.0 * wins / n_reached, 2) if n_reached > 0 else None,
        "deck_logged_count": deck_logged,
        "mean_deck_size": round(float(np.mean(deck_sizes)), 2) if deck_sizes else None,
        "median_deck_size": round(float(np.median(deck_sizes)), 2) if deck_sizes else None,
        "mean_plan_cards": round(float(np.mean(own_plan_cards)), 2) if own_plan_cards else None,
        "mean_plan_share": round(float(np.mean(own_plan_shares)), 4) if own_plan_shares else None,
        "mean_hp_frac": round(float(np.mean(hp_fracs)), 4) if hp_fracs else None,
        "per_plan_cards": {
            pname: round(float(np.mean(vals)), 2) for pname, vals in per_plan_lists.items() if vals
        },
    }
    if mech_comp:
        out["mechanic_group_composition"] = mech_comp
    if arm_reached_total is not None:
        out["reached_share_pct"] = round(100.0 * n_reached / arm_reached_total, 2) if arm_reached_total > 0 else None
    if group_total_games is not None:
        out["group_games"] = group_total_games
        out["group_reached_pct"] = round(100.0 * n_reached / group_total_games, 2) if group_total_games > 0 else None
    return out


def summarize_act3_door(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]],
    *,
    resolved_plans: Mapping[int, ResolvedPlan] | None = None,
    mechanic_groups: Mapping[str, frozenset[str]] | None = None,
) -> dict[str, Any]:
    """Summarize Act-3 Boss A door deck size, plan-card count/share, catalog mechanic-group composition, HP, and door WR."""
    cand_has = any("act3_door_reached" in r for r in cand_rows)
    base_has = any("act3_door_reached" in r for r in base_rows)
    plan_names_meta: dict[str, str] = {"0": "free"}
    if resolved_plans:
        for pid, p in sorted(resolved_plans.items()):
            plan_names_meta[str(pid)] = p.name

    if not cand_has and not base_has:
        return {
            "has_act3_door_data": False,
            "plans_resolved": bool(resolved_plans),
            "mechanic_groups_resolved": bool(mechanic_groups),
            "plan_names": plan_names_meta,
            "cand_total_games": len(cand_rows),
            "base_total_games": len(base_rows),
        }

    cand_reached = [r for r in cand_rows if bool(r.get("act3_door_reached"))]
    base_reached = [r for r in base_rows if bool(r.get("act3_door_reached"))]

    # Group cand reached games by active act3_door_plan (falling back to final_plan or 0 if omitted)
    by_door_plan: dict[int, list[Mapping[str, Any]]] = {}
    for r in cand_reached:
        dp = r.get("act3_door_plan")
        pid = int(dp) if dp is not None else int(r.get("final_plan", 0))
        by_door_plan.setdefault(pid, []).append(r)

    door_plan_stats: dict[str, Any] = {}
    for pid in sorted(by_door_plan):
        door_plan_stats[str(pid)] = _summarize_act3_group(
            by_door_plan[pid],
            denom_games=len(cand_rows),
            plan_id=pid,
            plan_name=_plan_display_name(pid, resolved_plans),
            resolved_plans=resolved_plans,
            mechanic_groups=mechanic_groups,
            arm_reached_total=len(cand_reached),
        )

    # Also group all cand games by final_plan (when final_plan is recorded) to show per-plan reach rate
    final_plan_stats: dict[str, Any] = {}
    if any("final_plan" in r for r in cand_rows):
        by_final_all: dict[int, list[Mapping[str, Any]]] = {}
        for r in cand_rows:
            if "final_plan" in r:
                by_final_all.setdefault(int(r["final_plan"]), []).append(r)
        for pid in sorted(by_final_all):
            grp = by_final_all[pid]
            grp_reached = [r for r in grp if bool(r.get("act3_door_reached"))]
            final_plan_stats[str(pid)] = _summarize_act3_group(
                grp_reached,
                denom_games=len(grp),
                plan_id=pid,
                plan_name=_plan_display_name(pid, resolved_plans),
                resolved_plans=resolved_plans,
                mechanic_groups=mechanic_groups,
                group_total_games=len(grp),
            )

    return {
        "has_act3_door_data": True,
        "plans_resolved": bool(resolved_plans),
        "mechanic_groups_resolved": bool(mechanic_groups),
        "mechanic_group_names": sorted(mechanic_groups) if mechanic_groups else [],
        "plan_names": plan_names_meta,
        "cand_total_games": len(cand_rows),
        "base_total_games": len(base_rows),
        "base": _summarize_act3_group(
            base_reached,
            denom_games=len(base_rows),
            plan_id=0,
            plan_name="free",
            resolved_plans=resolved_plans,
            mechanic_groups=mechanic_groups,
        ) if base_has else None,
        "cand_overall": _summarize_act3_group(
            cand_reached,
            denom_games=len(cand_rows),
            plan_id=None,
            plan_name="all",
            resolved_plans=resolved_plans,
            mechanic_groups=mechanic_groups,
        ) if cand_has else None,
        "cand_by_door_plan": door_plan_stats,
        "cand_by_final_plan": final_plan_stats,
    }


def summarize_plan_diagnostics(
    cand_rows: Sequence[Mapping[str, Any]],
    *,
    resolved_plans: Mapping[int, ResolvedPlan] | None = None,
) -> dict[str, Any]:
    n_total = len(cand_rows)
    plan_rows = [r for r in cand_rows if "final_plan" in r]
    if not plan_rows:
        return {"has_plan_data": False, "games": n_total}

    n_plan = len(plan_rows)
    by_final: dict[int, list[Mapping[str, Any]]] = {}
    switched_rows: list[Mapping[str, Any]] = []
    unswitched_rows: list[Mapping[str, Any]] = []
    total_switches = 0
    cr_spreads: list[float] = []
    all_spreads: list[float] = []

    for r in plan_rows:
        fp = int(r["final_plan"])
        by_final.setdefault(fp, []).append(r)
        sw = int(r.get("plan_switches", 0))
        total_switches += sw
        if sw > 0:
            switched_rows.append(r)
        else:
            unswitched_rows.append(r)
        for ev in r.get("plan_history") or ():
            sc = ev.get("scores")
            if isinstance(sc, list) and len(sc) >= 2:
                spread = float(max(sc) - min(sc))
                all_spreads.append(spread)
                if str(ev.get("kind", "")).upper() == "CARD_REWARD":
                    cr_spreads.append(spread)

    final_dist: dict[str, Any] = {}
    for fp in sorted(by_final):
        rs = by_final[fp]
        ws = sum(_is_win(x) for x in rs)
        wlo, whi = wilson_interval(ws, len(rs))
        entry: dict[str, Any] = {
            "count": len(rs),
            "pct": round(100.0 * len(rs) / n_plan, 2),
            "wins": ws,
            "win_rate_pct": round(100.0 * ws / len(rs), 2),
            "wilson_ci_pct": [round(100.0 * wlo, 2), round(100.0 * whi, 2)],
        }
        if resolved_plans is not None or fp == 0:
            entry["plan_name"] = _plan_display_name(fp, resolved_plans)
            if resolved_plans is not None and fp in resolved_plans:
                entry["plan_mode"] = resolved_plans[fp].mode
        final_dist[str(fp)] = entry

    sw_wins = sum(_is_win(x) for x in switched_rows)
    unsw_wins = sum(_is_win(x) for x in unswitched_rows)
    ban_screens = sum(int(r.get("plan_ban_screens", 0)) for r in plan_rows)
    ban_actions = sum(int(r.get("plan_ban_actions_masked", 0)) for r in plan_rows)

    out_diag: dict[str, Any] = {
        "has_plan_data": True,
        "games": n_plan,
        "final_plan_distribution": final_dist,
        "switched_games": len(switched_rows),
        "switched_pct": round(100.0 * len(switched_rows) / n_plan, 2),
        "mean_switches_per_game": round(total_switches / n_plan, 3),
        "switched_wins": sw_wins,
        "switched_win_rate_pct": round(100.0 * sw_wins / len(switched_rows), 2) if switched_rows else None,
        "unswitched_games": len(unswitched_rows),
        "unswitched_wins": unsw_wins,
        "unswitched_win_rate_pct": round(100.0 * unsw_wins / len(unswitched_rows), 2) if unswitched_rows else None,
        "card_reward_eval_screens": len(cr_spreads),
        "card_reward_mean_value_spread": round(float(np.mean(cr_spreads)), 4) if cr_spreads else None,
        "card_reward_median_value_spread": round(float(np.median(cr_spreads)), 4) if cr_spreads else None,
        "all_eval_screens": len(all_spreads),
        "all_mean_value_spread": round(float(np.mean(all_spreads)), 4) if all_spreads else None,
    }
    if any("plan_ban_screens" in r for r in plan_rows) or ban_screens > 0:
        out_diag["plan_ban_screens"] = ban_screens
        out_diag["plan_ban_actions_masked"] = ban_actions
    return out_diag


def _analyze_arm_or_pair(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]] | None,
    *,
    char_resolved: str,
    resolved_keys: Sequence[str],
    include_accelerant: bool,
    max_act: int,
    slice_source: str,
    allow_final_deck_fallback: bool,
    strict_slice_source: bool,
    resolved_plans: Mapping[int, ResolvedPlan] | None,
    mechanic_groups: Mapping[str, frozenset[str]] | None,
) -> dict[str, Any]:
    if base_rows is None:
        return {
            "standalone": True,
            "cand_summary": wilson_win_stats(cand_rows),
            "plan_diagnostics": summarize_plan_diagnostics(cand_rows, resolved_plans=resolved_plans),
            "act3_door": summarize_act3_door(
                cand_rows, (), resolved_plans=resolved_plans, mechanic_groups=mechanic_groups
            ),
        }

    cmap = {_pair_key(r): r for r in cand_rows}
    bmap = {_pair_key(r): r for r in base_rows}
    common = sorted(set(cmap) & set(bmap))
    pairs = [(cmap[k], bmap[k]) for k in common]
    cand_matched = [c for c, _ in pairs] if pairs else list(cand_rows)
    base_matched = [b for _, b in pairs] if pairs else list(base_rows)

    out: dict[str, Any] = {
        "standalone": False,
        "unmatched_cand": len(cmap) - len(common),
        "unmatched_base": len(bmap) - len(common),
        "cand_summary": wilson_win_stats(cand_matched),
        "base_summary": wilson_win_stats(base_matched),
        "overall": paired_win_stats(pairs),
        "key_card_slices": _slice_by_key_cards(
            pairs,
            resolved_keys,
            max_act=max_act,
            slice_source=slice_source,
            allow_final_deck_fallback=allow_final_deck_fallback,
            strict_slice_source=strict_slice_source,
        ),
        "plan_diagnostics": summarize_plan_diagnostics(cand_matched, resolved_plans=resolved_plans),
        "act3_door": summarize_act3_door(
            cand_matched, base_matched, resolved_plans=resolved_plans, mechanic_groups=mechanic_groups
        ),
    }
    if include_accelerant:
        out["accelerant_slice"] = _slice_by_key_cards(
            pairs,
            ("ACCELERANT",),
            max_act=max_act,
            slice_source=slice_source,
            allow_final_deck_fallback=allow_final_deck_fallback,
            strict_slice_source=strict_slice_source,
        )
    return out


def analyze_plan_eval(
    cand_rows: Sequence[Mapping[str, Any]],
    base_rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    character: str | None = None,
    key_cards: Sequence[str] | None = None,
    max_act: int = 2,
    slice_source: str = "base",
    allow_final_deck_fallback: bool = False,
    strict_slice_source: bool = True,
    resolved_plans: Mapping[int, ResolvedPlan] | None = None,
    mechanic_groups: Mapping[str, frozenset[str]] | None = None,
    plans_json: Path | None = None,
    vocab_dir: Path | None = None,
    vocab_json: Path | None = None,
    catalog_json: Path | None = None,
    host_config: Path | None = None,
    vocab: Vocab | None = None,
    catalog: Catalog | None = None,
    hard_seeds: Sequence[str] | set[str] | frozenset[str] | None = None,
    hard_label: str = "hard",
) -> dict[str, Any]:
    if slice_source not in SLICE_SOURCES:
        raise ValueError(f"invalid slice_source {slice_source!r}; expected one of {SLICE_SOURCES}")
    v_loaded, c_loaded = _load_vocab_and_catalog(
        vocab_dir=vocab_dir,
        vocab_json=vocab_json,
        catalog_json=catalog_json,
        host_config=host_config,
        vocab=vocab,
        catalog=catalog,
    )
    if resolved_plans is None and plans_json is not None:
        resolved_plans = load_resolved_plans(plans_json, vocab=v_loaded, catalog=c_loaded)

    char_resolved = (character or _infer_character(cand_rows or (base_rows or ()))).upper()
    if mechanic_groups is None and v_loaded is not None and c_loaded is not None:
        mechanic_groups = load_catalog_mechanic_groups(char_resolved, vocab=v_loaded, catalog=c_loaded) or None

    if key_cards is not None and len(key_cards) > 0:
        resolved_keys = tuple(c.strip().upper() for c in key_cards if c.strip())
    else:
        resolved_keys = DEFAULT_KEY_CARDS.get(char_resolved, DEFAULT_KEY_CARDS["FOOL"])
    include_acc = char_resolved == "SILENT" and ("ACCELERANT" in resolved_keys or key_cards is None)

    core = _analyze_arm_or_pair(
        cand_rows,
        base_rows,
        char_resolved=char_resolved,
        resolved_keys=resolved_keys,
        include_accelerant=include_acc,
        max_act=max_act,
        slice_source=slice_source,
        allow_final_deck_fallback=allow_final_deck_fallback,
        strict_slice_source=strict_slice_source,
        resolved_plans=resolved_plans,
        mechanic_groups=mechanic_groups,
    )
    out: dict[str, Any] = {
        "character": char_resolved,
        "max_act": int(max_act),
        "slice_source": slice_source,
        "allow_final_deck_fallback": bool(allow_final_deck_fallback),
        **core,
    }
    if hard_seeds is not None:
        hset = {str(s) for s in hard_seeds}
        cand_h = [r for r in cand_rows if str(r.get("seed", r.get("seed_id", ""))) in hset]
        base_h = (
            [r for r in base_rows if str(r.get("seed", r.get("seed_id", ""))) in hset]
            if base_rows is not None else None
        )
        out["hard_subset"] = {
            "label": str(hard_label),
            "target_seeds": len(hset),
            **_analyze_arm_or_pair(
                cand_h,
                base_h,
                char_resolved=char_resolved,
                resolved_keys=resolved_keys,
                include_accelerant=include_acc,
                max_act=max_act,
                slice_source=slice_source,
                allow_final_deck_fallback=allow_final_deck_fallback,
                strict_slice_source=strict_slice_source,
                resolved_plans=resolved_plans,
                mechanic_groups=mechanic_groups,
            ),
        }
    return out


def _fmt_stat_row(name: str, st: Mapping[str, Any]) -> str:
    n = int(st["pairs"])
    if n == 0:
        return f"| {name} | 0 | - | - | - | +0/-0 | 0.00 | 1.0000 |"
    return (
        f"| {name} | {n} | {st['cand_win_rate_pct']:.1f}% ({st['cand_wins']}/{n}) | "
        f"{st['base_win_rate_pct']:.1f}% ({st['base_wins']}/{n}) | "
        f"{st['diff_pp']:+.1f} pp | +{st['gained']}/-{st['lost']} | "
        f"{st['mcnemar_z']:+.2f} | {st['mcnemar_p']:.4f} |"
    )


def _fmt_wilson_line(label: str, st: Mapping[str, Any]) -> str:
    n = int(st["games"])
    if n == 0:
        return f"- `{label}`: 0 games"
    return (
        f"- `{label}`: **{st['win_rate_pct']:.2f}%** ({st['wins']}/{n}), "
        f"95% Wilson CI **[{st['wilson_lo_pct']:.2f}%, {st['wilson_hi_pct']:.2f}%]**"
    )


def _fmt_act3_row(
    label: str,
    st: Mapping[str, Any],
    *,
    show_per_plan: bool,
    denom_display: int | None = None,
    union_star: bool = False,
) -> str:
    rc = int(st["reached_count"])
    pct = st.get("reached_pct")
    if denom_display is not None:
        reached_s = f"{rc}/{denom_display} ({pct:.1f}%)" if pct is not None else f"{rc}/{denom_display}"
    else:
        reached_s = f"{rc} ({pct:.1f}%)" if pct is not None else str(rc)
    wr = f"{st['act3_door_win_rate_pct']:.1f}% ({st['wins']}/{rc})" if st.get("act3_door_win_rate_pct") is not None else "-"
    deck_s = f"{st['mean_deck_size']:.1f}" if st.get("mean_deck_size") is not None else "-"
    star = "*" if union_star else ""
    pc_s = f"{st['mean_plan_cards']:.1f}{star}" if st.get("mean_plan_cards") is not None else "-"
    ps_s = f"{100.0 * st['mean_plan_share']:.1f}%{star}" if st.get("mean_plan_share") is not None else "-"
    hp_s = f"{st['mean_hp_frac']:.3f}" if st.get("mean_hp_frac") is not None else "-"
    if show_per_plan:
        pp = st.get("per_plan_cards") or {}
        pp_s = ", ".join(f"{k}={v:.1f}" for k, v in pp.items()) if pp else "-"
        return f"| {label} | {reached_s} | {wr} | {deck_s} | {pc_s} | {ps_s} | {hp_s} | {pp_s} |"
    return f"| {label} | {reached_s} | {wr} | {deck_s} | {pc_s} | {ps_s} | {hp_s} |"


def _fmt_mech_comp_lines(
    a3: Mapping[str, Any],
    *,
    cand_label: str,
    base_label: str,
) -> list[str]:
    groups = list(a3.get("mechanic_group_names") or ())
    if not groups:
        return []
    cols = [*groups, "other"]
    rows_to_show: list[tuple[str, Mapping[str, Any]]] = []
    if a3.get("base") is not None and a3["base"].get("mechanic_group_composition"):
        rows_to_show.append((f"`{base_label} (base)`", a3["base"]))
    if a3.get("cand_overall") is not None and a3["cand_overall"].get("mechanic_group_composition"):
        rows_to_show.append((f"`{cand_label} (all)`", a3["cand_overall"]))
    for pid_str, st in (a3.get("cand_by_door_plan") or {}).items():
        if st.get("mechanic_group_composition"):
            pname = st.get("plan_name", "")
            lbl = f"`plan={pid_str} ({pname})`" if pname else f"`plan={pid_str}`"
            rows_to_show.append((lbl, st))
    if not rows_to_show:
        return []
    lines = [
        "",
        "#### Act-3 Door Deck Composition (Catalog Mechanic Groups)",
        "| Arm / Plan | Reached | Mean Deck | " + " | ".join(cols) + " |",
        "|---|---|---|" + "|".join(["---"] * len(cols)) + "|",
    ]
    for lbl, st in rows_to_show:
        mc = st["mechanic_group_composition"]
        rc = int(st["reached_count"])
        deck_s = f"{st['mean_deck_size']:.1f}" if st.get("mean_deck_size") is not None else "-"
        cells: list[str] = []
        for g in cols:
            gm = mc.get(g)
            if gm and gm.get("mean_cards") is not None and gm.get("mean_share") is not None:
                cells.append(f"{gm['mean_cards']:.2f} ({100.0 * gm['mean_share']:.1f}%)")
            else:
                cells.append("-")
        lines.append(f"| {lbl} | {rc} | {deck_s} | " + " | ".join(cells) + " |")
    return lines


def format_report_markdown(
    report: Mapping[str, Any],
    *,
    cand_label: str = "plan",
    base_label: str = "free",
) -> str:
    standalone = bool(report.get("standalone"))
    char = report["character"]
    max_act = report["max_act"]
    if standalone:
        lines: list[str] = [f"### Plan-Conditioned Evaluation Report (`{cand_label}`, standalone)"]
        lines.append(f"Character: `{char}`")
        if "cand_summary" in report:
            lines.append(_fmt_wilson_line(cand_label, report["cand_summary"]))
    else:
        lines = [f"### Plan-Conditioned Evaluation Report (`{cand_label}` vs `{base_label}`)"]
        kc = report["key_card_slices"]
        src_str = ", ".join(f"{k}={v}" for k, v in kc["sources"].items()) or "none"
        req_src = report.get("slice_source", kc.get("slice_source", "base"))
        fallback_note = " (NOTE: final-deck fallback used; offer logs absent)" if any(
            "fallback" in k for k in kc["sources"]
        ) else ""
        lines.append(
            f"Character: `{char}` | Key cards (Acts 1-{max_act}): `{', '.join(kc['key_cards'])}` | "
            f"Slice mode: `{req_src}` ({src_str}){fallback_note}"
        )
        if report.get("unmatched_cand") or report.get("unmatched_base"):
            lines.append(
                f"Unmatched games excluded from pairing: cand={report['unmatched_cand']}, base={report['unmatched_base']}"
            )
        if "cand_summary" in report:
            lines.append(_fmt_wilson_line(cand_label, report["cand_summary"]))
        if "base_summary" in report:
            lines.append(_fmt_wilson_line(base_label, report["base_summary"]))
        lines.append("")
        lines.append("| Slice | Pairs | Cand WR | Base WR | Diff | +G/-L | McNemar z | Exact p |")
        lines.append("|---|---|---|---|---|---|---|---|")
        lines.append(_fmt_stat_row("**Overall**", report["overall"]))
        lines.append(_fmt_stat_row(f"Key cards NOT offered (Acts 1-{max_act})", kc["missing"]))
        lines.append(_fmt_stat_row(f"<= 1 key card offered (Acts 1-{max_act})", kc["at_most_one"]))
        lines.append(_fmt_stat_row(f"Key cards offered (Acts 1-{max_act})", kc["offered"]))
        if "accelerant_slice" in report:
            acc = report["accelerant_slice"]
            lines.append(_fmt_stat_row(f"`ACCELERANT` NOT offered (Acts 1-{max_act})", acc["missing"]))
            lines.append(_fmt_stat_row(f"`ACCELERANT` offered (Acts 1-{max_act})", acc["offered"]))

    # Optional hard-seed subset section (e.g. hard609)
    hs = report.get("hard_subset")
    if isinstance(hs, Mapping):
        hlbl = hs.get("label", "hard")
        lines.append("")
        lines.append(f"#### Hard-Seed Subset (`{hlbl}`, target={hs.get('target_seeds', 0)} seeds)")
        if "cand_summary" in hs:
            lines.append(_fmt_wilson_line(f"{cand_label} [{hlbl}]", hs["cand_summary"]))
        if not hs.get("standalone"):
            if "base_summary" in hs:
                lines.append(_fmt_wilson_line(f"{base_label} [{hlbl}]", hs["base_summary"]))
            lines.append("")
            lines.append("| Slice | Pairs | Cand WR | Base WR | Diff | +G/-L | McNemar z | Exact p |")
            lines.append("|---|---|---|---|---|---|---|---|")
            lines.append(_fmt_stat_row(f"**{hlbl} Overall**", hs["overall"]))
            hkc = hs["key_card_slices"]
            lines.append(_fmt_stat_row(f"{hlbl} Key cards NOT offered (Acts 1-{max_act})", hkc["missing"]))
            if "accelerant_slice" in hs:
                hacc = hs["accelerant_slice"]
                lines.append(_fmt_stat_row(f"{hlbl} `ACCELERANT` NOT offered (Acts 1-{max_act})", hacc["missing"]))
                lines.append(_fmt_stat_row(f"{hlbl} `ACCELERANT` offered (Acts 1-{max_act})", hacc["offered"]))

    # Act-3 Door Deck Telemetry section
    a3 = report.get("act3_door")
    if isinstance(a3, Mapping) and a3.get("has_act3_door_data"):
        plans_resolved = bool(a3.get("plans_resolved"))
        lines.append("")
        lines.append("#### Act-3 Door Deck Telemetry (by Active Door Plan)")
        if not plans_resolved:
            lines.append("_Note: `--plans-json` (with `--vocab-dir` if mechanic groups are used) not supplied; plan-card counts omitted._")
        if plans_resolved:
            lines.append("| Arm / Plan | Reached (% games) | Door WR | Mean Deck | Mean Plan Cards | Plan Share | Mean HP | Per-Plan Cards |")
            lines.append("|---|---|---|---|---|---|---|---|")
        else:
            lines.append("| Arm / Plan | Reached (% games) | Door WR | Mean Deck | Mean Plan Cards | Plan Share | Mean HP |")
            lines.append("|---|---|---|---|---|---|---|")
        if a3.get("base") is not None:
            lines.append(_fmt_act3_row(
                f"`{base_label} (base)`",
                a3["base"],
                show_per_plan=plans_resolved,
                denom_display=int(a3["base_total_games"]),
                union_star=plans_resolved,
            ))
        if a3.get("cand_overall") is not None:
            lines.append(_fmt_act3_row(
                f"`{cand_label} (all)`",
                a3["cand_overall"],
                show_per_plan=plans_resolved,
                denom_display=int(a3["cand_total_games"]),
                union_star=plans_resolved,
            ))
        for pid_str, st in (a3.get("cand_by_door_plan") or {}).items():
            pid = int(pid_str)
            pname = st.get("plan_name", "")
            lbl = f"`plan={pid} ({pname})`" if pname else f"`plan={pid}`"
            lines.append(_fmt_act3_row(
                lbl,
                st,
                show_per_plan=plans_resolved,
                denom_display=None,
                union_star=(plans_resolved and pid == 0),
            ))
        if plans_resolved:
            lines.append(
                "_\\*For base, candidate overall, and `plan=0 (free)`, Plan Cards / Plan Share count cards matching the "
                "union of all named plans; for `plan=1..K`, they count cards matching that plan's own card set._"
            )

        lines.extend(_fmt_mech_comp_lines(a3, cand_label=cand_label, base_label=base_label))

        by_final = a3.get("cand_by_final_plan") or {}
        if by_final:
            lines.append("")
            lines.append("#### Act-3 Door Reach & Deck Telemetry (by Final Plan)")
            if plans_resolved:
                lines.append("| Final Plan | Reached / Plan Games | Door WR | Mean Deck | Mean Plan Cards | Plan Share | Mean HP | Per-Plan Cards |")
                lines.append("|---|---|---|---|---|---|---|---|")
            else:
                lines.append("| Final Plan | Reached / Plan Games | Door WR | Mean Deck | Mean Plan Cards | Plan Share | Mean HP |")
                lines.append("|---|---|---|---|---|---|---|")
            for pid_str, st in by_final.items():
                pid = int(pid_str)
                pname = st.get("plan_name", "")
                lbl = f"`plan={pid} ({pname})`" if pname else f"`plan={pid}`"
                lines.append(_fmt_act3_row(
                    lbl,
                    st,
                    show_per_plan=plans_resolved,
                    denom_display=int(st.get("group_games", st["reached_count"])),
                    union_star=(plans_resolved and pid == 0),
                ))

    diag = report["plan_diagnostics"]
    lines.append("")
    lines.append("#### Plan Behavior Diagnostics")
    if not diag.get("has_plan_data"):
        lines.append("No plan-selection fields (`final_plan`, `plan_switches`, `plan_history`) found in candidate rows.")
        return "\n".join(lines)

    sw_wr = f"{diag['switched_win_rate_pct']:.1f}% ({diag['switched_wins']}/{diag['switched_games']})" if diag["switched_games"] else "-"
    unsw_wr = f"{diag['unswitched_win_rate_pct']:.1f}% ({diag['unswitched_wins']}/{diag['unswitched_games']})" if diag["unswitched_games"] else "-"
    spread_s = (
        f"{diag['card_reward_mean_value_spread']:.4f} (median {diag['card_reward_median_value_spread']:.4f} across {diag['card_reward_eval_screens']} CARD_REWARD screens)"
        if diag["card_reward_mean_value_spread"] is not None else "n/a"
    )
    lines.append(
        f"- Games switching plan: **{diag['switched_pct']:.1f}%** ({diag['switched_games']}/{diag['games']}; "
        f"mean {diag['mean_switches_per_game']:.2f} switches/game)"
    )
    lines.append(f"- Win rate: switched {sw_wr} vs unswitched {unsw_wr}")
    lines.append(f"- Mean `V(s, plan)` spread (`max - min`) on `CARD_REWARD`: {spread_s}")
    if "plan_ban_screens" in diag:
        lines.append(
            f"- Ban mask activity: **{diag['plan_ban_screens']}** screens, "
            f"**{diag['plan_ban_actions_masked']}** actions masked"
        )
    lines.append("")
    lines.append("| Final Plan | Games | Share | Wins | Win Rate | 95% Wilson CI |")
    lines.append("|---|---|---|---|---|---|")
    for fp, info in diag["final_plan_distribution"].items():
        pname = info.get("plan_name")
        pmode = info.get("plan_mode")
        if pname and pmode == "ban":
            lbl = f"`plan={fp} ({pname} [ban])`"
        elif pname:
            lbl = f"`plan={fp} ({pname})`"
        else:
            lbl = f"`plan={fp}`"
        ci = info.get("wilson_ci_pct")
        ci_s = f"[{ci[0]:.1f}%, {ci[1]:.1f}%]" if ci and ci[0] is not None else "-"
        lines.append(
            f"| {lbl} | {info['count']} | {info['pct']:.1f}% | {info['wins']} | {info['win_rate_pct']:.1f}% | {ci_s} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cand", type=Path, required=True, help="Candidate (plan-conditioned or ban-world) games.jsonl")
    ap.add_argument("--base", type=Path, default=None, help="Optional baseline (free policy) games.jsonl for paired diff")
    ap.add_argument("--character", choices=("FOOL", "SILENT"), default=None,
                    help="Character preset for default key cards (default: inferred from lineup)")
    ap.add_argument("--key-cards", type=str, default=None,
                    help="Comma-separated key card names overriding built-in character defaults")
    ap.add_argument("--max-act", type=int, default=2, help="Maximum 1-based act included in offer check (default: 2)")
    ap.add_argument("--slice-source", choices=SLICE_SOURCES, default="base",
                    help="Offer log arm used for key-card slicing: 'base' (default, strictly exogenous), "
                         "'cand', or 'auto' (base then cand)")
    ap.add_argument("--allow-final-deck-fallback", action="store_true",
                    help="Explicitly permit endogenous final_deck fallback when card_reward_offers are absent "
                         "(legacy diagnostics only; disabled by default)")
    ap.add_argument("--plans-json", type=Path, default=None,
                    help="Plan specification JSON (e.g. configs/silent_ban_poison_v01140.json) for Act-3 door plan stats")
    ap.add_argument("--vocab-dir", type=Path, default=None,
                    help="Directory containing vocab.json and catalog.json for resolving plans & catalog mechanic groups")
    ap.add_argument("--vocab-json", type=Path, default=None, help="Explicit vocab.json path")
    ap.add_argument("--catalog-json", type=Path, default=None, help="Explicit catalog.json path")
    ap.add_argument("--host-config", type=Path, default=None,
                    help="Optional host TOML config providing vocab & catalog paths")
    ap.add_argument("--hard-seeds", type=Path, default=None,
                    help="Optional hard-seed panel JSON (e.g. hard609.json) to report paired diff & Wilson CI on that subset")
    ap.add_argument("--hard-label", type=str, default=None, help="Display label for --hard-seeds subset")
    ap.add_argument("--cand-label", type=str, default=None)
    ap.add_argument("--base-label", type=str, default=None)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    cand_rows = load_games_jsonl(args.cand)
    base_rows = load_games_jsonl(args.base) if args.base is not None else None
    key_cards = [c.strip() for c in args.key_cards.split(",") if c.strip()] if args.key_cards else None
    hard_seeds = load_seed_set(args.hard_seeds) if args.hard_seeds is not None else None
    hard_label = args.hard_label or (args.hard_seeds.stem if args.hard_seeds is not None else "hard")
    try:
        report = analyze_plan_eval(
            cand_rows,
            base_rows,
            character=args.character,
            key_cards=key_cards,
            max_act=args.max_act,
            slice_source=args.slice_source,
            allow_final_deck_fallback=args.allow_final_deck_fallback,
            plans_json=args.plans_json,
            vocab_dir=args.vocab_dir,
            vocab_json=args.vocab_json,
            catalog_json=args.catalog_json,
            host_config=args.host_config,
            hard_seeds=hard_seeds,
            hard_label=hard_label,
        )
    except MissingOfferLogError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    cand_label = args.cand_label or args.cand.parent.name or args.cand.stem
    base_label = args.base_label or (args.base.parent.name or args.base.stem if args.base is not None else "free")
    print(format_report_markdown(report, cand_label=cand_label, base_label=base_label))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
