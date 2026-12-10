"""Catalog-mechanic plan conditioning: config, library, advisor, annealing, and telemetry.

Zero hardcoded card names, mechanic names, or archetype lists exist in this module: all plan
definitions are loaded from external JSON files and resolved against auto-discovered catalog
mechanic groups (:func:`spire.mechanics.discover_mechanic_groups`) and draftable card pools.

Shared ``cond[:, 0]`` (int16) bit-packing contract:
- low byte (bits 0..7): ascension (``val & 0xFF``)
- high byte (bits 8..15): plan_id (``(val >> 8) & 0xFF``), ``0`` = free / unconditioned,
  ``1..K`` = named plans (``K <= MAX_PLAN_SLOTS = 15``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .mechanics import discover_mechanic_groups, draftable_card_pools
from .metrics import COUNTED, EpisodeRecord
from .proto import Frame
from .schema import ActionCol, CardCol, G, Kind, OptionCol, OptionKind, SeatCol, Table, Verb
from .tokenize import CYCLE_BAN_SLOTS
from .vocab import Catalog, Vocab

PLAN_ASC_MASK = 0xFF
PLAN_ID_SHIFT = 8
MAX_PLAN_SLOTS = 15
PLAN_MODES = frozenset(("prefer", "ban"))

_PICK = int(Verb.PICK_OFFER_CARD)
_CHOOSE = int(Verb.CHOOSE_OPTION)
_SKIP = int(Verb.SKIP)
_PROCEED = int(Verb.PROCEED)
_DISCARD_POTION = int(Verb.DISCARD_POTION)
_CARD_REWARD = int(Kind.CARD_REWARD)
_SHOP = int(Kind.SHOP)
_OPT_ALT = int(OptionKind.CARD_REWARD_ALT)
_OPT_SHOP = int(OptionKind.SHOP_ENTRY)
_A_VERB = int(ActionCol.VERB)
_A_SRC_T = int(ActionCol.SRC_TABLE)
_A_SRC_R = int(ActionCol.SRC_ROW)
_T_CARDS = int(Table.CARDS)
_T_OPTIONS = int(Table.OPTIONS)
_C_ID = int(CardCol.CARD_ID)
_O_KIND = int(OptionCol.KIND)
_O_KEY = int(OptionCol.KEY_ID)
_O_REF_T = int(OptionCol.REF_TABLE)
_O_REF_R = int(OptionCol.REF_ROW)
_S_CHAR = int(SeatCol.CHARACTER_ID)
_S_DECK = int(SeatCol.DECK_COUNT)

_TOP_KEYS = frozenset(("character", "plans", "comment", "version"))
_PLAN_KEYS = frozenset(("id", "name", "mode", "weight", "mechanic_groups", "exclude_groups", "include_cards", "exclude_cards"))


def pack_plan_cond(cond_val: int, plan_id: int) -> int:
    """Pack ``plan_id`` (0..15) into the high byte of ``cond[:, 0]`` preserving ascension in the low byte."""
    pid = int(plan_id)
    assert 0 <= pid <= MAX_PLAN_SLOTS, f"plan_id {pid} outside 0..{MAX_PLAN_SLOTS}"
    return (int(cond_val) & PLAN_ASC_MASK) | (pid << PLAN_ID_SHIFT)


def unpack_plan_cond(cond_val: int) -> tuple[int, int]:
    """Unpack ``(ascension, plan_id)`` from ``cond[:, 0]``."""
    v = int(cond_val)
    return v & PLAN_ASC_MASK, (v >> PLAN_ID_SHIFT) & PLAN_ASC_MASK


def unpack_plan_ids(cond0: NDArray[Any]) -> NDArray[np.int32]:
    """Vectorized extraction of ``plan_id`` (int32) from ``cond[:, 0]``."""
    return (np.asarray(cond0, dtype=np.int32) >> PLAN_ID_SHIFT) & PLAN_ASC_MASK


@dataclass(frozen=True)
class PlanConfig:
    """Training configuration for plan-conditioned runs (default OFF = bit-identical to p11/p12)."""

    file: str = ""
    p_free: float = 0.35
    p_pivot: float = 0.35
    pivot_floor_min: int = 4
    pivot_floor_max: int = 28
    pivot_from_free: bool = True
    teach_bonus: float = 0.0
    teach_fade_updates: int = 0
    teach_start_update: int = 0
    teach_shop: bool = False
    deck_cap: int = 0
    seed: int = 0
    commit_eps: float = 0.0
    teach_hold_until_follow: float = 0.0
    teach_follow_window: int = 2000
    teach_follow_min_judged: int = 500
    plan_lr_mult: float = 1.0

    def __post_init__(self) -> None:
        assert isinstance(self.file, str), f"plans.file must be str, got {self.file!r}"
        assert math.isfinite(self.p_free) and 0.0 <= self.p_free <= 1.0, f"plans.p_free {self.p_free}"
        assert math.isfinite(self.p_pivot) and 0.0 <= self.p_pivot <= 1.0, f"plans.p_pivot {self.p_pivot}"
        assert (isinstance(self.pivot_floor_min, int) and not isinstance(self.pivot_floor_min, bool)
                and self.pivot_floor_min >= 0), f"plans.pivot_floor_min {self.pivot_floor_min}"
        assert (isinstance(self.pivot_floor_max, int) and not isinstance(self.pivot_floor_max, bool)
                and self.pivot_floor_max >= self.pivot_floor_min), \
            f"plans.pivot_floor_max ({self.pivot_floor_max}) < pivot_floor_min ({self.pivot_floor_min})"
        assert isinstance(self.pivot_from_free, bool), f"plans.pivot_from_free {self.pivot_from_free!r}"
        assert math.isfinite(self.teach_bonus) and self.teach_bonus >= 0.0, f"plans.teach_bonus {self.teach_bonus}"
        assert (isinstance(self.teach_fade_updates, int) and not isinstance(self.teach_fade_updates, bool)
                and self.teach_fade_updates >= 0), f"plans.teach_fade_updates {self.teach_fade_updates}"
        assert (isinstance(self.teach_start_update, int) and not isinstance(self.teach_start_update, bool)
                and self.teach_start_update >= 0), f"plans.teach_start_update {self.teach_start_update}"
        assert isinstance(self.teach_shop, bool), f"plans.teach_shop {self.teach_shop!r}"
        assert (isinstance(self.deck_cap, int) and not isinstance(self.deck_cap, bool)
                and self.deck_cap >= 0), f"plans.deck_cap {self.deck_cap}"
        assert isinstance(self.seed, int) and not isinstance(self.seed, bool), f"plans.seed {self.seed!r}"
        assert math.isfinite(self.commit_eps) and 0.0 <= self.commit_eps < 1.0, \
            f"plans.commit_eps {self.commit_eps} outside [0, 1)"
        assert math.isfinite(self.teach_hold_until_follow) and 0.0 <= self.teach_hold_until_follow <= 1.0, \
            f"plans.teach_hold_until_follow {self.teach_hold_until_follow} outside [0, 1]"
        assert (isinstance(self.teach_follow_window, int) and not isinstance(self.teach_follow_window, bool)
                and self.teach_follow_window >= 1), f"plans.teach_follow_window {self.teach_follow_window}"
        assert (isinstance(self.teach_follow_min_judged, int) and not isinstance(self.teach_follow_min_judged, bool)
                and self.teach_follow_min_judged >= 0), f"plans.teach_follow_min_judged {self.teach_follow_min_judged}"
        assert math.isfinite(self.plan_lr_mult) and self.plan_lr_mult > 0.0, \
            f"plans.plan_lr_mult {self.plan_lr_mult} must be finite > 0"

    @property
    def on(self) -> bool:
        return bool(self.file)

    @property
    def teaching_on(self) -> bool:
        return self.on and self.teach_bonus > 0.0

    @property
    def commit_on(self) -> bool:
        return self.on and self.commit_eps > 0.0

    @property
    def hold_on(self) -> bool:
        return self.teaching_on and self.teach_hold_until_follow > 0.0


def plan_teach_scale(cfg: PlanConfig, update: int) -> float:
    """Linear annealing schedule for plan teaching advantage bonus.

    Returns ``cfg.teach_bonus`` when ``teach_fade_updates <= 0`` or ``update <= teach_start_update``,
    linearly decays to ``0.0`` over ``teach_fade_updates``, clamped at ``>= 0.0``.
    """
    if not cfg.on or cfg.teach_bonus <= 0.0:
        return 0.0
    if cfg.teach_fade_updates <= 0 or update <= cfg.teach_start_update:
        return float(cfg.teach_bonus)
    elapsed = update - cfg.teach_start_update
    if elapsed >= cfg.teach_fade_updates:
        return 0.0
    return float(cfg.teach_bonus) * max(0.0, 1.0 - elapsed / cfg.teach_fade_updates)


@dataclass(frozen=True)
class PlanSpec:
    """One resolved named plan (1-indexed id, mode 'prefer'|'ban', weight, resolved draftable card vocab ids)."""

    id: int
    name: str
    weight: float
    card_ids: frozenset[int]
    mode: str = "prefer"
    mechanic_groups: tuple[str, ...] = ()
    exclude_groups: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanLibrary:
    """Resolved plan definitions for one character, loaded from an external JSON specification."""

    character: str
    char_id: int
    plans: tuple[PlanSpec, ...]
    probs: NDArray[np.float64]
    shop_card_keys: frozenset[int] = frozenset()

    @property
    def k(self) -> int:
        return len(self.plans)

    @property
    def has_ban_plans(self) -> bool:
        return any(p.mode == "ban" for p in self.plans)

    @property
    def has_prefer_plans(self) -> bool:
        return any(p.mode == "prefer" for p in self.plans)

    def by_id(self, plan_id: int) -> PlanSpec | None:
        if 1 <= plan_id <= len(self.plans):
            return self.plans[plan_id - 1]
        return None

    def is_ban_plan(self, plan_id: int) -> bool:
        spec = self.by_id(plan_id)
        return spec is not None and spec.mode == "ban"

    def plan_name(self, plan_id: int) -> str:
        if plan_id == 0:
            return "free"
        spec = self.by_id(plan_id)
        return spec.name if spec is not None else str(plan_id)

    def plan_names_dict(self) -> dict[str, str]:
        return {"0": "free", **{str(p.id): p.name for p in self.plans}}

    def plan_modes_dict(self) -> dict[str, str]:
        return {"0": "free", **{str(p.id): p.mode for p in self.plans}}

    def applies_to(self, characters: Sequence[int]) -> bool:
        return any(int(c) == self.char_id for c in characters)

    def ban_action_rows(
        self,
        frame: Frame,
        existing_bans: Sequence[int],
        plan_id: int,
        *,
        shop_card_keys: frozenset[int] | None = None,
    ) -> tuple[int, ...]:
        """Return legal action rows that take a card in ``plan.card_ids`` under a ``mode == "ban"`` plan.

        Covers ``CARD_REWARD`` (``Verb.PICK_OFFER_CARD``) and ``SHOP`` (``Verb.CHOOSE_OPTION`` on a
        ``SHOP_ENTRY`` option with ``KEY_ID in ("CHARACTER_CARD", "COLORLESS_CARD")`` and
        ``REF_TABLE == Table.CARDS``).

        Safety invariant: NEVER returns rows whose banning on top of ``existing_bans`` would leave
        zero legal actions on ``frame`` (returns ``()`` instead).
        """
        if plan_id <= 0:
            return ()
        plan = self.by_id(plan_id)
        if plan is None or plan.mode != "ban":
            return ()
        g = frame.gvals
        kind = int(g[G.KIND])
        if kind != _CARD_REWARD and kind != _SHOP:
            return ()
        seat = int(g[G.ACTING_SEAT])
        seats = frame.table(Table.SEATS)
        if not (0 <= seat < len(seats)):
            return ()
        if int(seats[seat, _S_CHAR]) != self.char_id:
            return ()
        n_act = frame.n_actions
        if n_act <= 1:
            return ()
        existing_set = {int(b) for b in existing_bans if 0 <= int(b) < n_act}
        remaining_before = n_act - len(existing_set)
        if remaining_before <= 1:
            return ()

        acts = frame.actions
        cards = frame.table(Table.CARDS)
        card_ids = plan.card_ids
        cand: list[int] = []

        if kind == _CARD_REWARD:
            for r in range(n_act):
                if r in existing_set:
                    continue
                if int(acts[r, _A_VERB]) == _PICK and int(acts[r, _A_SRC_T]) == _T_CARDS:
                    sr = int(acts[r, _A_SRC_R])
                    if 0 <= sr < len(cards) and int(cards[sr, _C_ID]) in card_ids:
                        cand.append(r)
        else:
            skeys = self.shop_card_keys if shop_card_keys is None else shop_card_keys
            if not skeys:
                return ()
            opts = frame.table(Table.OPTIONS)
            for r in range(n_act):
                if r in existing_set:
                    continue
                if int(acts[r, _A_VERB]) == _CHOOSE and int(acts[r, _A_SRC_T]) == _T_OPTIONS:
                    sr = int(acts[r, _A_SRC_R])
                    if not (0 <= sr < len(opts)):
                        continue
                    if int(opts[sr, _O_KIND]) != _OPT_SHOP:
                        continue
                    if int(opts[sr, _O_KEY]) not in skeys:
                        continue
                    if int(opts[sr, _O_REF_T]) != _T_CARDS:
                        continue
                    rr = int(opts[sr, _O_REF_R])
                    if 0 <= rr < len(cards) and int(cards[rr, _C_ID]) in card_ids:
                        cand.append(r)

        if not cand or len(cand) >= remaining_before:
            return ()
        return tuple(cand)

    def sample_plan(self, rng: np.random.Generator, *, exclude: int = 0) -> int:
        """Sample a plan id in ``1..K`` weighted by ``PlanSpec.weight``, optionally excluding ``exclude``."""
        if exclude <= 0:
            idx = int(rng.choice(len(self.plans), p=self.probs))
            return self.plans[idx].id
        cands = [p for p in self.plans if p.id != exclude]
        if not cands:
            return 0
        w = np.asarray([p.weight for p in cands], dtype=np.float64)
        w = w / w.sum()
        idx = int(rng.choice(len(cands), p=w))
        return cands[idx].id

    @classmethod
    def load(cls, path: str | Path, vocab: Vocab, catalog: Catalog | None) -> "PlanLibrary":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data, vocab, catalog, source=str(p))

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        vocab: Vocab,
        catalog: Catalog | None,
        *,
        source: str = "<dict>",
    ) -> "PlanLibrary":
        if not isinstance(data, Mapping):
            raise ValueError(f"{source}: expected a JSON object")
        unknown = set(data) - _TOP_KEYS
        if unknown:
            raise ValueError(f"{source}: unknown top-level keys {sorted(unknown)}")
        character = data.get("character")
        if not isinstance(character, str) or not character:
            raise ValueError(f"{source}: missing non-empty 'character'")
        if "character" not in vocab.categories:
            raise ValueError(f"{source}: vocab lacks 'character' category")
        char_entries = vocab["character"].entries
        char_id = vocab.id("character", character)
        if char_id < 2 or char_id >= len(char_entries) or char_entries[char_id] != character:
            raise ValueError(f"{source}: unknown character {character!r} in vocab")

        raw_plans = data.get("plans")
        if not isinstance(raw_plans, list) or not raw_plans:
            raise ValueError(f"{source}: 'plans' must be a non-empty list")
        if len(raw_plans) > MAX_PLAN_SLOTS:
            raise ValueError(f"{source}: {len(raw_plans)} plans exceeds MAX_PLAN_SLOTS={MAX_PLAN_SLOTS}")

        pools = draftable_card_pools(vocab, catalog)
        draftable = frozenset(int(x) for x in pools[char_id].tolist())
        discovered = discover_mechanic_groups(vocab, catalog).get(char_id, ())
        group_map: dict[str, frozenset[int]] = {gname: frozenset(int(x) for x in arr.tolist()) for gname, arr in discovered}
        card_entries = vocab["card"].entries

        def _resolve_card(cname: str, pname: str) -> int:
            if not isinstance(cname, str) or not cname:
                raise ValueError(f"{source} plan {pname!r}: invalid card name {cname!r}")
            cid = vocab.id("card", cname)
            if cid < 2 or cid >= len(card_entries) or card_entries[cid] != cname:
                raise ValueError(f"{source} plan {pname!r}: unknown card {cname!r} in vocab")
            return cid

        specs: list[PlanSpec] = []
        seen_names: set[str] = set()
        for item in raw_plans:
            if not isinstance(item, Mapping):
                raise ValueError(f"{source}: each plan entry must be an object")
            bad_k = set(item) - _PLAN_KEYS
            if bad_k:
                raise ValueError(f"{source}: unknown plan keys {sorted(bad_k)}")
            pid = item.get("id")
            if isinstance(pid, bool) or not isinstance(pid, int):
                raise ValueError(f"{source}: plan id must be an int, got {pid!r}")
            name = item.get("name")
            if not isinstance(name, str) or not name or name == "free":
                raise ValueError(f"{source}: invalid plan name {name!r}")
            if name in seen_names:
                raise ValueError(f"{source}: duplicate plan name {name!r}")
            seen_names.add(name)
            mode = item.get("mode", "prefer")
            if not isinstance(mode, str) or mode not in PLAN_MODES:
                raise ValueError(f"{source} plan {name!r}: mode must be one of {sorted(PLAN_MODES)}, got {mode!r}")
            w = item.get("weight", 1.0)
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"{source} plan {name!r}: weight must be finite > 0, got {w!r}")

            mg = item.get("mechanic_groups", [])
            eg = item.get("exclude_groups", [])
            ic = item.get("include_cards", [])
            ec = item.get("exclude_cards", [])
            for fld_name, fld_val in (("mechanic_groups", mg), ("exclude_groups", eg),
                                      ("include_cards", ic), ("exclude_cards", ec)):
                if not isinstance(fld_val, list) or not all(isinstance(s, str) and s for s in fld_val):
                    raise ValueError(f"{source} plan {name!r}: {fld_name} must be a list of non-empty strings")

            cards: set[int] = set()
            for gname in mg:
                if gname not in group_map:
                    raise ValueError(
                        f"{source} plan {name!r}: unknown mechanic group {gname!r} for {character} "
                        f"(available: {sorted(group_map)})"
                    )
                cards.update(group_map[gname])
            for gname in eg:
                if gname not in group_map:
                    raise ValueError(
                        f"{source} plan {name!r}: unknown exclude group {gname!r} for {character} "
                        f"(available: {sorted(group_map)})"
                    )
                cards.difference_update(group_map[gname])
            for cname in ic:
                cid = _resolve_card(cname, name)
                if cid not in draftable:
                    raise ValueError(f"{source} plan {name!r}: include_cards entry {cname!r} is not draftable for {character}")
                cards.add(cid)
            for cname in ec:
                cid = _resolve_card(cname, name)
                cards.discard(cid)

            invalid = cards - draftable
            if invalid:
                raise ValueError(f"{source} plan {name!r}: non-draftable card ids resolved: {sorted(invalid)}")
            if len(cards) < 3:
                raise ValueError(
                    f"{source} plan {name!r}: resolved only {len(cards)} draftable cards (minimum 3 required)"
                )
            specs.append(PlanSpec(
                id=pid, name=name, weight=float(w), card_ids=frozenset(cards), mode=mode,
                mechanic_groups=tuple(mg), exclude_groups=tuple(eg),
            ))

        specs.sort(key=lambda s: s.id)
        expected_ids = list(range(1, len(specs) + 1))
        actual_ids = [s.id for s in specs]
        if actual_ids != expected_ids:
            raise ValueError(f"{source}: plan ids must be contiguous 1..{len(specs)}, got {actual_ids}")
        weights = np.asarray([s.weight for s in specs], dtype=np.float64)
        probs = weights / weights.sum()
        return cls(
            character=character,
            char_id=char_id,
            plans=tuple(specs),
            probs=probs,
            shop_card_keys=_shop_buy_card_keys(vocab),
        )


def _shop_buy_card_keys(vocab: Vocab) -> frozenset[int]:
    """Vocab ids in ``shop_section`` corresponding to purchasable cards (excluding removal/relic/potion)."""
    if "shop_section" not in vocab.categories:
        return frozenset()
    entries = vocab["shop_section"].entries
    out: list[int] = []
    for name in ("CHARACTER_CARD", "COLORLESS_CARD"):
        idx = vocab.id("shop_section", name)
        if 0 <= idx < len(entries) and entries[idx] == name:
            out.append(idx)
    return frozenset(out)


def stamp_plan_ban_history(
    history: NDArray[np.int16],
    frame: Frame,
    plan_lib: PlanLibrary,
    plan_id: int,
    *,
    allow_evict_soft_potion: bool = False,
) -> tuple[tuple[int, ...], int]:
    """Merge ``mode == "ban"`` action rows into ``history[-CYCLE_BAN_SLOTS:]`` in place.

    Preserves existing cycle/commit bans, enforces the safety invariant (never leaves zero legal
    actions), and respects ``CYCLE_BAN_SLOTS``. When ``allow_evict_soft_potion=True`` (used when
    scoring ``V(s, ban)`` candidates on a copied history buffer), soft ``DISCARD_POTION`` bans
    yield slots to plan bans so the history matches training ``CycleBan.observe`` bit-for-bit.

    Returns ``(applied_plan_ban_rows, capacity_hits)``.
    """
    if plan_id <= 0 or not plan_lib.is_ban_plan(plan_id):
        return (), 0
    slots = history[-CYCLE_BAN_SLOTS:]
    if int(slots[0]) < 0:  # removal rule single-row encoding (never CARD_REWARD / SHOP)
        return (), 0
    n_act = frame.n_actions
    if n_act <= 1:
        return (), 0
    cur = [int(v) - 1 for v in slots.tolist() if int(v) > 0 and 0 <= int(v) - 1 < n_act]
    cur = list(dict.fromkeys(cur))

    if allow_evict_soft_potion:
        acts = frame.actions
        core = [r for r in cur if int(acts[r, _A_VERB]) != _DISCARD_POTION]
        soft = [r for r in cur if int(acts[r, _A_VERB]) == _DISCARD_POTION]
        cand = plan_lib.ban_action_rows(frame, core, plan_id)
        if not cand:
            return (), 0
        rem = max(0, CYCLE_BAN_SLOTS - len(core))
        applied = list(cand[:rem])
        cap_hits = len(cand) - len(applied)
        merged = list(core) + applied
        pot_cap = min(CYCLE_BAN_SLOTS, max(0, n_act - 1))
        for r in soft:
            if r not in merged and len(merged) < pot_cap:
                merged.append(r)
        slots[:] = 0
        if merged:
            slots[:len(merged)] = [r + 1 for r in merged]
        return tuple(applied), cap_hits

    cand = plan_lib.ban_action_rows(frame, cur, plan_id)
    if not cand:
        return (), 0
    rem = min(max(0, CYCLE_BAN_SLOTS - len(cur)), max(0, n_act - 1 - len(cur)))
    applied = list(cand[:rem])
    cap_hits = len(cand) - len(applied)
    if not applied:
        return (), cap_hits
    merged = list(cur) + applied
    slots[:] = 0
    slots[:len(merged)] = [r + 1 for r in merged]
    return tuple(applied), cap_hits


class PlanAdvisor:
    """Actor-side plan-conditioned macro choice grader (returns +1, -1, or 0)."""

    def __init__(self, library: PlanLibrary, vocab: Vocab, *, teach_shop: bool = False, deck_cap: int = 0) -> None:
        self.library = library
        self.teach_shop = bool(teach_shop)
        self.deck_cap = int(deck_cap)
        self._skip_key = (
            vocab.id("card_reward_alt", "SKIP") if "card_reward_alt" in vocab.categories else -1
        )
        self._shop_card_keys = _shop_buy_card_keys(vocab)

    def ban_action_rows(self, frame: Frame, existing_bans: Sequence[int], plan_id: int) -> tuple[int, ...]:
        """Delegate to :meth:`PlanLibrary.ban_action_rows` with this advisor's resolved shop keys."""
        return self.library.ban_action_rows(frame, existing_bans, plan_id, shop_card_keys=self._shop_card_keys)

    def judge(self, frame: Frame, bans: Sequence[int], chosen_action: int, plan_id: int) -> int:
        """Grade ``chosen_action`` at ``frame`` under ``plan_id``.

        Returns:
        - ``+1``: picked an offered plan card (at ``CARD_REWARD`` or optional ``SHOP``) when an
          alternative choice existed;
        - ``-1``: picked an off-plan card or skipped/proceeded while a legal plan card was offered;
        - ``0``: plan inactive (``plan_id == 0``), ``mode == "ban"`` plan, deck at ``deck_cap``,
          unrelated screen/action (e.g. potion discard, reroll, relic/removal), or no plan vs
          non-plan choice available.
        """
        if plan_id <= 0:
            return 0
        plan = self.library.by_id(plan_id)
        if plan is None or plan.mode != "prefer":
            return 0
        g = frame.gvals
        kind = int(g[G.KIND])
        if kind != _CARD_REWARD and not (self.teach_shop and kind == _SHOP):
            return 0
        seat = int(g[G.ACTING_SEAT])
        seats = frame.table(Table.SEATS)
        if not (0 <= seat < len(seats)):
            return 0
        if int(seats[seat, _S_CHAR]) != self.library.char_id:
            return 0
        if self.deck_cap > 0 and int(seats[seat, _S_DECK]) >= self.deck_cap:
            return 0
        n_act = frame.n_actions
        if not (0 <= chosen_action < n_act):
            return 0
        banned_set = set(int(b) for b in bans) if bans else ()
        if chosen_action in banned_set:
            return 0

        acts = frame.actions
        cards = frame.table(Table.CARDS)
        card_ids = plan.card_ids

        if kind == _CARD_REWARD:
            plan_rows: set[int] = set()
            other_rows: set[int] = set()
            opts = frame.table(Table.OPTIONS)
            for r in range(n_act):
                if r in banned_set:
                    continue
                v = int(acts[r, _A_VERB])
                if v == _PICK and int(acts[r, _A_SRC_T]) == _T_CARDS:
                    sr = int(acts[r, _A_SRC_R])
                    if 0 <= sr < len(cards):
                        if int(cards[sr, _C_ID]) in card_ids:
                            plan_rows.add(r)
                        else:
                            other_rows.add(r)
                elif v == _SKIP:
                    other_rows.add(r)
                elif v == _CHOOSE and int(acts[r, _A_SRC_T]) == _T_OPTIONS and self._skip_key >= 0:
                    sr = int(acts[r, _A_SRC_R])
                    if (0 <= sr < len(opts) and int(opts[sr, _O_KIND]) == _OPT_ALT
                            and int(opts[sr, _O_KEY]) == self._skip_key):
                        other_rows.add(r)
            if not plan_rows or not other_rows:
                return 0
            if chosen_action in plan_rows:
                return 1
            if chosen_action in other_rows:
                return -1
            return 0

        # SHOP (teach_shop=True)
        plan_rows = set()
        other_rows = set()
        opts = frame.table(Table.OPTIONS)
        for r in range(n_act):
            if r in banned_set:
                continue
            v = int(acts[r, _A_VERB])
            if v == _PROCEED:
                other_rows.add(r)
            elif v == _CHOOSE and int(acts[r, _A_SRC_T]) == _T_OPTIONS:
                sr = int(acts[r, _A_SRC_R])
                if not (0 <= sr < len(opts)):
                    continue
                if int(opts[sr, _O_KIND]) != _OPT_SHOP:
                    continue
                if self._shop_card_keys and int(opts[sr, _O_KEY]) not in self._shop_card_keys:
                    continue
                if int(opts[sr, _O_REF_T]) != _T_CARDS:
                    continue
                rr = int(opts[sr, _O_REF_R])
                if 0 <= rr < len(cards):
                    if int(cards[rr, _C_ID]) in card_ids:
                        plan_rows.add(r)
                    else:
                        other_rows.add(r)
        if not plan_rows or not other_rows:
            return 0
        if chosen_action in plan_rows:
            return 1
        if chosen_action in other_rows:
            return -1
        return 0


    def card_reward_partition(
        self,
        frame: Frame,
        bans: Sequence[int],
        plan_id: int,
        legal: NDArray[np.bool_] | None = None,
    ) -> tuple[NDArray[np.int64], bool]:
        """Return ``(plan_rows, has_other)`` for an eligible ``CARD_REWARD`` frame under ``plan_id``."""
        empty = np.empty(0, dtype=np.int64)
        if plan_id <= 0:
            return empty, False
        plan = self.library.by_id(plan_id)
        if plan is None or plan.mode != "prefer":
            return empty, False
        g = frame.gvals
        if int(g[G.KIND]) != _CARD_REWARD:
            return empty, False
        seat = int(g[G.ACTING_SEAT])
        seats = frame.table(Table.SEATS)
        if not (0 <= seat < len(seats)):
            return empty, False
        if int(seats[seat, _S_CHAR]) != self.library.char_id:
            return empty, False
        if self.deck_cap > 0 and int(seats[seat, _S_DECK]) >= self.deck_cap:
            return empty, False
        n_act = frame.n_actions
        banned_set = set(int(b) for b in bans) if bans else ()
        acts = frame.actions
        cards = frame.table(Table.CARDS)
        opts = frame.table(Table.OPTIONS)
        card_ids = plan.card_ids
        plan_rows: list[int] = []
        has_other = False
        for r in range(n_act):
            if r in banned_set:
                continue
            if legal is not None and (r >= len(legal) or not bool(legal[r])):
                continue
            v = int(acts[r, _A_VERB])
            if v == _PICK and int(acts[r, _A_SRC_T]) == _T_CARDS:
                sr = int(acts[r, _A_SRC_R])
                if 0 <= sr < len(cards):
                    if int(cards[sr, _C_ID]) in card_ids:
                        plan_rows.append(r)
                    else:
                        has_other = True
            elif v == _SKIP:
                has_other = True
            elif v == _CHOOSE and int(acts[r, _A_SRC_T]) == _T_OPTIONS and self._skip_key >= 0:
                sr = int(acts[r, _A_SRC_R])
                if (0 <= sr < len(opts) and int(opts[sr, _O_KIND]) == _OPT_ALT
                        and int(opts[sr, _O_KEY]) == self._skip_key):
                    has_other = True
        if not plan_rows or not has_other:
            return empty, False
        return np.asarray(plan_rows, dtype=np.int64), True

    def steer(
        self,
        frame: Frame,
        bans: Sequence[int],
        logits: NDArray[Any],
        logq: NDArray[Any],
        action: int,
        plan_id: int,
        eps: float,
        rng: np.random.Generator,
    ) -> tuple[int, float, float, float, float | None, bool | None]:
        """Exact behaviour-commitment mixture ``b = (1 - eps) q + eps U_F`` at eligible ``CARD_REWARD`` frames.

        Returns ``(action, log_b(action), t_keep, t_add, policy_prob, policy_followed)``.
        When inactive (free plan, non-CARD_REWARD, deck at cap, or no plan vs non-plan choice), returns
        ``(action, float(logq[action]), 1.0, 0.0, None, None)``.
        """
        if plan_id <= 0 or eps <= 0.0:
            return action, float(logq[action]), 1.0, 0.0, None, None
        legal = np.isfinite(logits)
        plan_rows, has_other = self.card_reward_partition(frame, bans, plan_id, legal=legal)
        if not len(plan_rows) or not has_other:
            return action, float(logq[action]), 1.0, 0.0, None, None
        policy_prob = float(np.clip(np.exp(logq[plan_rows]).sum(), 0.0, 1.0))
        policy_followed = bool((plan_rows == action).any())
        if float(rng.random()) < eps:
            action = int(plan_rows[int(rng.integers(len(plan_rows)))])
        t_keep = 1.0 - eps
        t_add = eps / len(plan_rows) if bool((plan_rows == action).any()) else 0.0
        log_add = math.log(t_add) if t_add > 0.0 else -math.inf
        logb = float(np.logaddexp(math.log1p(-eps) + float(logq[action]), log_add))
        return action, logb, t_keep, t_add, policy_prob, policy_followed


@dataclass
class PlannedEpisodeRecord(EpisodeRecord):
    """Training :class:`EpisodeRecord` subclass emitted when plan conditioning is active."""

    plan_init: int = 0
    plan_final: int = 0
    pivoted: bool = False


class PlanStats:
    """Actor-side per-interval telemetry accumulator for plan-conditioned runs."""

    def __init__(self, library: PlanLibrary) -> None:
        self.library = library
        self._reset()

    def _reset(self) -> None:
        keys = [str(i) for i in range(self.library.k + 1)]
        pkeys = [str(p.id) for p in self.library.plans]
        self.plan_steps: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_wins: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_losses: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_nonpivoted_wins: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_nonpivoted_losses: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_pivoted_wins: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_pivoted_losses: dict[str, int] = dict.fromkeys(keys, 0)
        self.plan_pivots: int = 0
        self.plan_teach_judged: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_teach_followed: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_commit_steps: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_policy_followed: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_policy_prob_sum: dict[str, float] = dict.fromkeys(pkeys, 0.0)
        self.plan_ban_steps: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_ban_actions_masked: dict[str, int] = dict.fromkeys(pkeys, 0)
        self.plan_ban_capacity_hits: int = 0

    def record_step(self, plan_id: int) -> None:
        k = str(int(plan_id))
        self.plan_steps[k] = self.plan_steps.get(k, 0) + 1

    def record_ban(self, plan_id: int, n_masked: int, capacity_hits: int = 0) -> None:
        k = str(int(plan_id))
        if n_masked > 0:
            self.plan_ban_steps[k] = self.plan_ban_steps.get(k, 0) + 1
            self.plan_ban_actions_masked[k] = self.plan_ban_actions_masked.get(k, 0) + int(n_masked)
        if capacity_hits > 0:
            self.plan_ban_capacity_hits += int(capacity_hits)

    def record_pivot(self, old_plan: int, new_plan: int) -> None:
        del old_plan, new_plan
        self.plan_pivots += 1

    def record_teach(self, plan_id: int, followed: bool) -> None:
        k = str(int(plan_id))
        self.plan_teach_judged[k] = self.plan_teach_judged.get(k, 0) + 1
        if followed:
            self.plan_teach_followed[k] = self.plan_teach_followed.get(k, 0) + 1

    def record_policy_commit(self, plan_id: int, policy_followed: bool, policy_prob: float) -> None:
        k = str(int(plan_id))
        self.plan_commit_steps[k] = self.plan_commit_steps.get(k, 0) + 1
        if policy_followed:
            self.plan_policy_followed[k] = self.plan_policy_followed.get(k, 0) + 1
        self.plan_policy_prob_sum[k] = self.plan_policy_prob_sum.get(k, 0.0) + float(policy_prob)

    def record_episode(self, final_plan: int, result: str, *, pivoted: bool = False) -> None:
        if result not in COUNTED:
            return
        k = str(int(final_plan))
        if result == "win":
            self.plan_wins[k] = self.plan_wins.get(k, 0) + 1
            if pivoted:
                self.plan_pivoted_wins[k] = self.plan_pivoted_wins.get(k, 0) + 1
            else:
                self.plan_nonpivoted_wins[k] = self.plan_nonpivoted_wins.get(k, 0) + 1
        else:
            self.plan_losses[k] = self.plan_losses.get(k, 0) + 1
            if pivoted:
                self.plan_pivoted_losses[k] = self.plan_pivoted_losses.get(k, 0) + 1
            else:
                self.plan_nonpivoted_losses[k] = self.plan_nonpivoted_losses.get(k, 0) + 1

    def take(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "plan_names": self.library.plan_names_dict(),
            "plan_steps": dict(self.plan_steps),
            "plan_wins": dict(self.plan_wins),
            "plan_losses": dict(self.plan_losses),
            "plan_nonpivoted_wins": dict(self.plan_nonpivoted_wins),
            "plan_nonpivoted_losses": dict(self.plan_nonpivoted_losses),
            "plan_pivoted_wins": dict(self.plan_pivoted_wins),
            "plan_pivoted_losses": dict(self.plan_pivoted_losses),
            "plan_pivots": self.plan_pivots,
            "plan_teach_judged": dict(self.plan_teach_judged),
            "plan_teach_followed": dict(self.plan_teach_followed),
        }
        if any(self.plan_commit_steps.values()):
            out["plan_commit_steps"] = dict(self.plan_commit_steps)
            out["plan_policy_followed"] = dict(self.plan_policy_followed)
            out["plan_policy_prob_sum"] = dict(self.plan_policy_prob_sum)
        if self.library.has_ban_plans or any(self.plan_ban_steps.values()) or self.plan_ban_capacity_hits:
            out["plan_ban_steps"] = dict(self.plan_ban_steps)
            out["plan_ban_actions_masked"] = dict(self.plan_ban_actions_masked)
            out["plan_ban_capacity_hits"] = self.plan_ban_capacity_hits
        self._reset()
        return out


def merge_plan_reports(
    reports: Sequence[Mapping[str, Any]],
    totals: dict[str, Any],
) -> dict[str, Any]:
    """Fold actor-report ``plans`` intervals into cumulative ``totals`` and return the supervisor summary."""
    iv_steps: dict[str, int] = {}
    iv_wins: dict[str, int] = {}
    iv_losses: dict[str, int] = {}
    iv_np_wins: dict[str, int] = {}
    iv_np_losses: dict[str, int] = {}
    iv_pv_wins: dict[str, int] = {}
    iv_pv_losses: dict[str, int] = {}
    iv_judged: dict[str, int] = {}
    iv_followed: dict[str, int] = {}
    iv_commit: dict[str, int] = {}
    iv_pol_followed: dict[str, int] = {}
    iv_pol_prob_sum: dict[str, float] = {}
    iv_ban_steps: dict[str, int] = {}
    iv_ban_actions: dict[str, int] = {}
    iv_ban_cap_hits = 0
    iv_pivots = 0
    names: dict[str, str] = dict(totals.get("plan_names", {}))

    t_steps: dict[str, int] = totals.setdefault("plan_steps", {})
    t_wins: dict[str, int] = totals.setdefault("plan_wins", {})
    t_losses: dict[str, int] = totals.setdefault("plan_losses", {})
    t_np_wins: dict[str, int] = totals.setdefault("plan_nonpivoted_wins", {})
    t_np_losses: dict[str, int] = totals.setdefault("plan_nonpivoted_losses", {})
    t_pv_wins: dict[str, int] = totals.setdefault("plan_pivoted_wins", {})
    t_pv_losses: dict[str, int] = totals.setdefault("plan_pivoted_losses", {})
    t_judged: dict[str, int] = totals.setdefault("plan_teach_judged", {})
    t_followed: dict[str, int] = totals.setdefault("plan_teach_followed", {})
    t_commit: dict[str, int] = totals.setdefault("plan_commit_steps", {})
    t_pol_followed: dict[str, int] = totals.setdefault("plan_policy_followed", {})
    t_pol_prob_sum: dict[str, float] = totals.setdefault("plan_policy_prob_sum", {})
    t_ban_steps: dict[str, int] = totals.setdefault("plan_ban_steps", {})
    t_ban_actions: dict[str, int] = totals.setdefault("plan_ban_actions_masked", {})
    totals.setdefault("plan_ban_capacity_hits", 0)
    totals.setdefault("plan_pivots", 0)

    saw_ban_key = False
    saw_pivot_split = False
    for r in reports:
        p = r.get("plans")
        if not p:
            continue
        names.update(p.get("plan_names", {}))
        iv_pivots += int(p.get("plan_pivots", 0))
        if "plan_ban_steps" in p or "plan_ban_actions_masked" in p or "plan_ban_capacity_hits" in p:
            saw_ban_key = True
        if "plan_nonpivoted_wins" in p or "plan_pivoted_wins" in p:
            saw_pivot_split = True
        iv_ban_cap_hits += int(p.get("plan_ban_capacity_hits", 0))
        for src, iv_dst, tot_dst in (
            ("plan_steps", iv_steps, t_steps),
            ("plan_wins", iv_wins, t_wins),
            ("plan_losses", iv_losses, t_losses),
            ("plan_nonpivoted_wins", iv_np_wins, t_np_wins),
            ("plan_nonpivoted_losses", iv_np_losses, t_np_losses),
            ("plan_pivoted_wins", iv_pv_wins, t_pv_wins),
            ("plan_pivoted_losses", iv_pv_losses, t_pv_losses),
            ("plan_teach_judged", iv_judged, t_judged),
            ("plan_teach_followed", iv_followed, t_followed),
            ("plan_commit_steps", iv_commit, t_commit),
            ("plan_policy_followed", iv_pol_followed, t_pol_followed),
            ("plan_ban_steps", iv_ban_steps, t_ban_steps),
            ("plan_ban_actions_masked", iv_ban_actions, t_ban_actions),
        ):
            for k, v in p.get(src, {}).items():
                vi = int(v)
                iv_dst[k] = iv_dst.get(k, 0) + vi
                tot_dst[k] = tot_dst.get(k, 0) + vi
        for k, v in p.get("plan_policy_prob_sum", {}).items():
            vf = float(v)
            iv_pol_prob_sum[k] = iv_pol_prob_sum.get(k, 0.0) + vf
            t_pol_prob_sum[k] = t_pol_prob_sum.get(k, 0.0) + vf

    totals["plan_names"] = names
    totals["plan_pivots"] = int(totals["plan_pivots"]) + iv_pivots
    totals["plan_ban_capacity_hits"] = int(totals["plan_ban_capacity_hits"]) + iv_ban_cap_hits

    def _rates(w: Mapping[str, int], l: Mapping[str, int]) -> dict[str, float | None]:
        keys = sorted(set(w) | set(l), key=lambda x: int(x) if x.isdigit() else 999)
        return {k: (round(w.get(k, 0) / (w.get(k, 0) + l.get(k, 0)), 4) if (w.get(k, 0) + l.get(k, 0)) > 0 else None)
                for k in keys}

    def _follow(j: Mapping[str, int], f: Mapping[str, int]) -> dict[str, float | None]:
        keys = sorted(set(j) | set(f), key=lambda x: int(x) if x.isdigit() else 999)
        return {k: (round(f.get(k, 0) / j.get(k, 0), 4) if j.get(k, 0) > 0 else None) for k in keys}

    def _prob_mean(n_map: Mapping[str, int], s_map: Mapping[str, float]) -> dict[str, float | None]:
        keys = sorted(set(n_map) | set(s_map), key=lambda x: int(x) if x.isdigit() else 999)
        return {k: (round(s_map.get(k, 0.0) / n_map.get(k, 0), 4) if n_map.get(k, 0) > 0 else None) for k in keys}

    has_commit = bool(any(t_commit.values()) or any(iv_commit.values()))
    iv_commit_block: dict[str, Any] = (
        {
            "plan_commit_steps": iv_commit,
            "plan_policy_follow_rate": _follow(iv_commit, iv_pol_followed),
            "plan_policy_prob_mean": _prob_mean(iv_commit, iv_pol_prob_sum),
        }
        if has_commit else {}
    )
    tot_commit_block: dict[str, Any] = (
        {
            "plan_commit_steps": dict(t_commit),
            "plan_policy_follow_rate": _follow(t_commit, t_pol_followed),
            "plan_policy_prob_mean": _prob_mean(t_commit, t_pol_prob_sum),
        }
        if has_commit else {}
    )

    has_ban = bool(saw_ban_key or any(t_ban_steps.values()) or any(iv_ban_steps.values()) or totals["plan_ban_capacity_hits"])
    iv_ban_block: dict[str, Any] = (
        {
            "plan_ban_steps": iv_ban_steps,
            "plan_ban_actions_masked": iv_ban_actions,
            "plan_ban_capacity_hits": iv_ban_cap_hits,
        }
        if has_ban else {}
    )
    tot_ban_block: dict[str, Any] = (
        {
            "plan_ban_steps": dict(t_ban_steps),
            "plan_ban_actions_masked": dict(t_ban_actions),
            "plan_ban_capacity_hits": int(totals["plan_ban_capacity_hits"]),
        }
        if has_ban else {}
    )

    has_pivot_split = bool(saw_pivot_split or any(t_np_wins.values()) or any(t_np_losses.values())
                           or any(t_pv_wins.values()) or any(t_pv_losses.values()))
    iv_split_block: dict[str, Any] = (
        {
            "plan_nonpivoted_win_rate": _rates(iv_np_wins, iv_np_losses),
            "plan_pivoted_win_rate": _rates(iv_pv_wins, iv_pv_losses),
        }
        if has_pivot_split else {}
    )
    tot_split_block: dict[str, Any] = (
        {
            "plan_nonpivoted_wins": dict(t_np_wins),
            "plan_nonpivoted_losses": dict(t_np_losses),
            "plan_nonpivoted_win_rate": _rates(t_np_wins, t_np_losses),
            "plan_pivoted_wins": dict(t_pv_wins),
            "plan_pivoted_losses": dict(t_pv_losses),
            "plan_pivoted_win_rate": _rates(t_pv_wins, t_pv_losses),
        }
        if has_pivot_split else {}
    )

    return {
        "plan_names": names,
        "plan_steps": iv_steps,
        "plan_wins": iv_wins,
        "plan_losses": iv_losses,
        "plan_win_rate": _rates(iv_wins, iv_losses),
        "plan_pivots": iv_pivots,
        "plan_teach_judged": iv_judged,
        "plan_teach_followed": iv_followed,
        "plan_teach_follow_rate": _follow(iv_judged, iv_followed),
        **iv_split_block,
        **iv_commit_block,
        **iv_ban_block,
        "totals": {
            "plan_steps": dict(t_steps),
            "plan_wins": dict(t_wins),
            "plan_losses": dict(t_losses),
            "plan_win_rate": _rates(t_wins, t_losses),
            "plan_pivots": int(totals["plan_pivots"]),
            "plan_teach_judged": dict(t_judged),
            "plan_teach_followed": dict(t_followed),
            "plan_teach_follow_rate": _follow(t_judged, t_followed),
            **tot_split_block,
            **tot_commit_block,
            **tot_ban_block,
        },
    }
