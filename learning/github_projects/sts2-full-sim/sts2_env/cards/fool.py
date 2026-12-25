"""Fool (6th STS2 playable character) cards, powers, relics, potions, and Tarot tokens.

Data-driven from ``spire-advisor/vocab/catalog.json`` for exact costs, base/upgraded
stats, keywords, and target types across all 91 Fool class cards, 8 Fool relics,
3 Fool potions, and 27 Fool/Tarot token & status cards.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sts2_env.cards.base import CardInstance, _get_next_id
from sts2_env.cards.registry import (
    register_effect,
    register_playability_hook,
)
from sts2_env.core.card_pools import FOOL_CARD_POOL
from sts2_env.core.creature import Creature, register_power_class
from sts2_env.core.damage import apply_damage, calculate_block, calculate_damage
from sts2_env.core.enums import (
    CardId,
    CardRarity,
    CardTag,
    CardType,
    CombatSide,
    OrbType,
    PowerId,
    PowerStackType,
    PowerType,
    RelicRarity,
    TargetType,
    ValueProp,
)
from sts2_env.core.hooks import fire_after_block_gained
from sts2_env.potions.base import register_potion_effect
from sts2_env.powers.base import PowerInstance
from sts2_env.relics.base import RelicId, RelicInstance, RelicPool
from sts2_env.relics.registry import register_relic

if False:  # TYPE_CHECKING
    from sts2_env.core.combat import CombatState


# ---------------------------------------------------------------------------
# Catalog metadata loader
# ---------------------------------------------------------------------------

_RARITY_MAP = {
    "Basic": CardRarity.BASIC,
    "Common": CardRarity.COMMON,
    "Uncommon": CardRarity.UNCOMMON,
    "Rare": CardRarity.RARE,
    "Ancient": CardRarity.ANCIENT,
    "Status": CardRarity.STATUS,
    "Curse": CardRarity.CURSE,
    "Event": CardRarity.EVENT,
    "Quest": CardRarity.QUEST,
    "Token": CardRarity.STATUS,
}

_TYPE_MAP = {
    "Attack": CardType.ATTACK,
    "Skill": CardType.SKILL,
    "Power": CardType.POWER,
    "Status": CardType.STATUS,
    "Curse": CardType.CURSE,
    "Quest": CardType.QUEST,
}

_TARGET_MAP = {
    "None": TargetType.NONE,
    "Self": TargetType.SELF,
    "AnyEnemy": TargetType.ANY_ENEMY,
    "AllEnemies": TargetType.ALL_ENEMIES,
    "RandomEnemy": TargetType.RANDOM_ENEMY,
    "AnyAlly": TargetType.ANY_ALLY,
    "AnyPlayer": TargetType.ANY_ALLY,
    "AllAllies": TargetType.ALL_ALLIES,
}

SHOOT_CARDS: frozenset[CardId] = frozenset({
    CardId.BLOSSOM_SHOT,
    CardId.DIVINE_SHOT,
    CardId.FOOLISH_SHOT,
    CardId.HEAVY_SHOT,
    CardId.HOBBLING_SHOT,
    CardId.MELODIC_SHOT,
    CardId.QUICK_SHOT,
    CardId.RAIN_SHOT,
    CardId.REPEAT_SHOT,
    CardId.SKY_SHOT,
    CardId.THE_SHOT,
    CardId.TRICK_SHOT,
    CardId.TWIN_SHOT,
})

TAROT_CARD_IDS: tuple[CardId, ...] = (
    CardId.DEATH,
    CardId.JUDGEMENT,
    CardId.JUSTICE,
    CardId.STRENGTH,
    CardId.TEMPERANCE,
    CardId.THE_CHARIOT,
    CardId.THE_DEVIL,
    CardId.THE_EMPEROR,
    CardId.THE_EMPRESS,
    CardId.THE_FOOL,
    CardId.THE_HANGED_MAN,
    CardId.THE_HERMIT,
    CardId.THE_HIEROPHANT,
    CardId.THE_HIGH_PRIESTESS,
    CardId.THE_LOVERS,
    CardId.THE_MAGICIAN,
    CardId.THE_MOON,
    CardId.THE_STAR,
    CardId.THE_SUN,
    CardId.THE_TOWER,
    CardId.THE_WORLD,
    CardId.WHEEL_OF_FORTUNE,
)

ALL_FOOL_MODULE_CARDS: tuple[CardId, ...] = (
    FOOL_CARD_POOL
    + TAROT_CARD_IDS
    + (CardId.SADNESS, CardId.JOY, CardId.THE_SHOT, CardId.AMNESIA, CardId.SLOTH)
)


@lru_cache(maxsize=1)
def _load_fool_catalog_specs() -> dict[str, list[dict[str, Any]]]:
    repo_root = Path(__file__).resolve().parents[5]
    vocab_dir = repo_root / "learning" / "github_projects" / "spire-advisor" / "vocab"
    vocab = json.loads((vocab_dir / "vocab.json").read_text())
    catalog = json.loads((vocab_dir / "catalog.json").read_text())
    entries = vocab["categories"]["card"]["entries"]
    specs: dict[str, list[dict[str, Any]]] = {}
    for k, val in catalog["categories"]["card"].items():
        cname = entries[int(k)]
        specs[cname] = val if isinstance(val, list) else [val]
    return specs


def _make_fool_catalog_card(card_id: CardId, upgraded: bool = False) -> CardInstance:
    specs = _load_fool_catalog_specs().get(card_id.name)
    if not specs:
        return CardInstance(
            card_id=card_id,
            cost=1,
            card_type=CardType.SKILL,
            target_type=TargetType.SELF,
            rarity=CardRarity.COMMON,
            upgraded=upgraded,
            instance_id=_get_next_id(),
        )
    spec = specs[1] if (upgraded and len(specs) > 1) else specs[0]
    raw_vars = spec.get("vars", {})
    vars_dict = {k.lower(): int(v.get("base", 0)) for k, v in raw_vars.items() if isinstance(v, dict)}
    dmg = raw_vars.get("Damage", raw_vars.get("CalculatedDamage", {})).get("base")
    blk = raw_vars.get("Block", raw_vars.get("CalculatedBlock", {})).get("base")
    kws = frozenset(str(k).lower() for k in spec.get("keywords", []))
    tags: set[Any] = set()
    if card_id == CardId.STRIKE_FOOL:
        tags.add(CardTag.STRIKE)
    elif card_id == CardId.DEFEND_FOOL:
        tags.add(CardTag.DEFEND)
    if card_id in SHOOT_CARDS:
        tags.add(CardTag.SHOOT)
    cost = int(spec.get("energy_cost", 0))
    costs_x = bool(spec.get("costs_x", False))
    return CardInstance(
        card_id=card_id,
        cost=max(0, cost) if not ("unplayable" in kws or cost < 0) else -1,
        card_type=_TYPE_MAP.get(spec.get("type", "Skill"), CardType.SKILL),
        target_type=_TARGET_MAP.get(spec.get("target_type", "Self"), TargetType.SELF),
        rarity=_RARITY_MAP.get(spec.get("rarity", "Common"), CardRarity.COMMON),
        base_damage=int(dmg) if dmg is not None else None,
        base_block=int(blk) if blk is not None else None,
        upgraded=upgraded,
        keywords=kws,
        tags=tags,
        effect_vars=vars_dict,
        has_energy_cost_x=costs_x,
        instance_id=_get_next_id(),
    )


def create_fool_starter_deck() -> list[CardInstance]:
    deck: list[CardInstance] = []
    for _ in range(5):
        deck.append(_make_fool_catalog_card(CardId.STRIKE_FOOL))
    for _ in range(4):
        deck.append(_make_fool_catalog_card(CardId.DEFEND_FOOL))
    deck.append(_make_fool_catalog_card(CardId.FOOLISH_SHOT))
    return deck


# ---------------------------------------------------------------------------
# Quiver, Arrow, Melody & Sadness Runtime State
# ---------------------------------------------------------------------------

def _owner(card: CardInstance, combat: CombatState) -> Creature:
    return (
        getattr(card, "owner", None)
        or getattr(getattr(combat, "active_card_source", None), "owner", None)
        or combat.primary_player
    )


def _quiver(owner: Creature, combat: CombatState) -> dict[str, Any]:
    store = getattr(combat, "_fool_quivers", None)
    if store is None:
        store = {}
        setattr(combat, "_fool_quivers", store)
    key = id(owner)
    if key not in store:
        store[key] = {
            "max_arrows": 1,
            "impaled": {},  # enemy_id -> list[int] hit counters
            "sadness_created": 0,
            "last_spent_stretch": 0,
            "dislodged_this_turn": 0,
        }
    q = store[key]
    # Reclaim arrows from dead enemies automatically
    dead_keys = [
        eid for eid, (_, enemy_ref) in list(q["impaled"].items())
        if enemy_ref.is_dead
    ]
    for eid in dead_keys:
        del q["impaled"][eid]
    return q


def get_available_arrows(owner: Creature, combat: CombatState) -> int:
    q = _quiver(owner, combat)
    stuck = sum(len(counters) for counters, _ in q["impaled"].values())
    return max(0, int(q["max_arrows"]) - stuck)


def get_impaled_count(owner: Creature, target: Creature, combat: CombatState) -> int:
    q = _quiver(owner, combat)
    entry = q["impaled"].get(id(target))
    if not entry:
        return 0
    return len(entry[0])


def is_enemy_impaled(target: Creature, combat: CombatState) -> bool:
    if target.get_power_amount(PowerId.IMPALED) > 0:
        return True
    store = getattr(combat, "_fool_quivers", None) or {}
    return any(id(target) in q["impaled"] and len(q["impaled"][id(target)][0]) > 0 for q in store.values())


def _sync_impaled_power(target: Creature, combat: CombatState) -> None:
    store = getattr(combat, "_fool_quivers", None) or {}
    total_stuck = 0
    for q in store.values():
        entry = q["impaled"].get(id(target))
        if entry:
            total_stuck += len(entry[0])
    existing = target.powers.get(PowerId.IMPALED)
    if total_stuck <= 0:
        if existing is not None:
            del target.powers[PowerId.IMPALED]
    else:
        if existing is None:
            target.apply_power(PowerId.IMPALED, total_stuck)
        else:
            existing.amount = total_stuck


def dislodge_arrow(owner: Creature, target: Creature, combat: CombatState, count: int = 1) -> int:
    q = _quiver(owner, combat)
    entry = q["impaled"].get(id(target))
    if not entry or not entry[0]:
        return 0
    counters, _ = entry
    removed = 0
    while counters and removed < count:
        counters.pop(0)
        removed += 1
    if not counters:
        del q["impaled"][id(target)]
    _sync_impaled_power(target, combat)
    if removed > 0:
        for _ in range(removed):
            q["dislodged_this_turn"] += 1
            if q["dislodged_this_turn"] == 1:
                yah = owner.get_power_amount(PowerId.YAH)
                if yah > 0:
                    combat.gain_energy(owner, yah)
            for relic in combat.relics_for_creature(owner):
                if relic.relic_id == RelicId.TWINE:
                    _gain_resolved_block(owner, 4, combat)
    return removed


def _tick_impaled_on_hit(owner: Creature, target: Creature, combat: CombatState) -> None:
    if target.is_dead:
        _quiver(owner, combat)
        _sync_impaled_power(target, combat)
        return
    q = _quiver(owner, combat)
    entry = q["impaled"].get(id(target))
    if not entry or not entry[0]:
        return
    counters, _ = entry
    new_counters = []
    dislodged_now = 0
    for c in counters:
        if c - 1 <= 0:
            dislodged_now += 1
        else:
            new_counters.append(c - 1)
    if new_counters:
        q["impaled"][id(target)] = (new_counters, target)
    else:
        del q["impaled"][id(target)]
    _sync_impaled_power(target, combat)
    for _ in range(dislodged_now):
        q["dislodged_this_turn"] += 1
        if q["dislodged_this_turn"] == 1:
            yah = owner.get_power_amount(PowerId.YAH)
            if yah > 0:
                combat.gain_energy(owner, yah)
        for relic in combat.relics_for_creature(owner):
            if relic.relic_id == RelicId.TWINE:
                _gain_resolved_block(owner, 4, combat)


def _gain_resolved_block(creature: Creature, block: int, combat: CombatState) -> int:
    if block <= 0:
        return 0
    before = creature.block
    creature.gain_block(block)
    gained = creature.block - before
    if gained > 0:
        fire_after_block_gained(creature, gained, combat, ValueProp.MOVE, combat.active_card_play_token)
    return gained


def _gain_fool_card_block(card: CardInstance, combat: CombatState, raw_block: int | None = None, times: int = 1) -> int:
    owner = _owner(card, combat)
    base_b = raw_block if raw_block is not None else (card.base_block or 0)
    stretch = owner.get_power_amount(PowerId.STRETCH)
    q = _quiver(owner, combat)
    total = 0
    for idx in range(times):
        b = calculate_block(base_b, owner, ValueProp.MOVE, combat, card_source=card)
        if idx == 0 and stretch > 0:
            b += stretch
            q["last_spent_stretch"] = stretch
            owner.powers.pop(PowerId.STRETCH, None)
        total += _gain_resolved_block(owner, b, combat)
    return total


def _deal_fool_attack(
    card: CardInstance,
    combat: CombatState,
    target: Creature,
    base_dmg: int | None = None,
    hits: int = 1,
) -> int:
    owner = _owner(card, combat)
    raw = base_dmg if base_dmg is not None else (card.base_damage or 0)
    total_dealt = 0
    for _ in range(max(1, hits)):
        if target.is_dead or owner.is_dead:
            break
        dmg = calculate_damage(raw, owner, target, ValueProp.MOVE, combat)
        serrated = owner.get_power_amount(PowerId.SERRATED_ARROWS)
        if serrated > 0 and is_enemy_impaled(target, combat):
            dmg = int(dmg * (1.0 + serrated / 100.0))
        hp_before = target.current_hp
        apply_damage(target, dmg, ValueProp.MOVE, combat, owner)
        total_dealt += max(0, hp_before - target.current_hp)
        _tick_impaled_on_hit(owner, target, combat)
    return total_dealt


def _shoot_arrow_at(
    card: CardInstance,
    combat: CombatState,
    target: Creature,
    base_dmg: int | None = None,
    hits: int = 1,
    aim_mult: int = 1,
) -> int:
    owner = _owner(card, combat)
    if get_available_arrows(owner, combat) <= 0 or target.is_dead:
        return 0
    q = _quiver(owner, combat)
    raw = base_dmg if base_dmg is not None else (card.base_damage or 0)
    aim = owner.get_power_amount(PowerId.AIM)
    if aim > 0:
        raw += aim * aim_mult
        owner.powers.pop(PowerId.AIM, None)
    quietus = owner.get_power_amount(PowerId.QUIETUS)
    if quietus > 0:
        owner.powers.pop(PowerId.QUIETUS, None)
    honing = owner.get_power_amount(PowerId.HONING)
    dislike = target.get_power_amount(PowerId.DISLIKE_YOU)

    # Impale arrow on target before resolving shot damage
    entry = q["impaled"].get(id(target))
    if entry is None:
        q["impaled"][id(target)] = ([3], target)
    else:
        entry[0].append(3)
    _sync_impaled_power(target, combat)

    exp_dmg = owner.get_power_amount(PowerId.EXPLOSIVE_ARROWS)
    if exp_dmg > 0:
        for foe in list(combat.hittable_enemies):
            d = calculate_damage(exp_dmg, owner, foe, ValueProp.UNPOWERED, combat)
            apply_damage(foe, d, ValueProp.UNPOWERED, combat, owner)

    cov = owner.get_power_amount(PowerId.COVERING_FIRE)
    if cov > 0:
        for ally in combat.get_player_allies_of(owner):
            if ally.is_alive:
                _gain_resolved_block(ally, cov, combat)

    # Return Whistling Arrows from discard to hand
    pstate = combat.combat_player_state_for(owner)
    if pstate is not None:
        whistling = [c for c in list(pstate.discard) if c.card_id == CardId.WHISTLING_ARROWS]
        for wc in whistling:
            if len(pstate.hand) < 10:
                pstate.discard.remove(wc)
                pstate.hand.append(wc)

    total_dealt = 0
    for h_idx in range(max(1, hits)):
        if target.is_dead or owner.is_dead:
            break
        dmg = calculate_damage(raw, owner, target, ValueProp.MOVE, combat)
        if quietus > 0:
            dmg *= quietus
        if honing > 0:
            dmg = int(dmg * (1.0 + honing / 100.0))
        if dislike > 0:
            dmg = int(dmg * (1.0 + dislike / 100.0))
        serrated = owner.get_power_amount(PowerId.SERRATED_ARROWS)
        if serrated > 0:
            dmg = int(dmg * (1.0 + serrated / 100.0))
        hp_before = target.current_hp
        apply_damage(target, dmg, ValueProp.MOVE, combat, owner)
        total_dealt += max(0, hp_before - target.current_hp)
        if h_idx > 0:
            _tick_impaled_on_hit(owner, target, combat)
    if target.is_dead:
        _quiver(owner, combat)
        _sync_impaled_power(target, combat)
    return total_dealt


def _active_melody_count(owner: Creature) -> int:
    return sum(
        1 for pid in (PowerId.WAH_MELODY, PowerId.CHO_MELODY, PowerId.KI_MELODY)
        if owner.get_power_amount(pid) > 0
    )


def _grant_melody(owner: Creature, melody_pid: PowerId, combat: CombatState) -> None:
    had_all = _active_melody_count(owner) == 3
    owner.apply_power(melody_pid, 1)
    if melody_pid == PowerId.WAH_MELODY:
        vc = owner.get_power_amount(PowerId.VIOLENT_CHORD)
        if vc > 0:
            for foe in list(combat.hittable_enemies):
                d = calculate_damage(vc, owner, foe, ValueProp.UNPOWERED, combat)
                apply_damage(foe, d, ValueProp.UNPOWERED, combat, owner)
    elif melody_pid == PowerId.CHO_MELODY:
        sp = owner.get_power_amount(PowerId.SONG_PATH)
        if sp > 0:
            _gain_resolved_block(owner, sp, combat)
    elif melody_pid == PowerId.KI_MELODY:
        tune = owner.get_power_amount(PowerId.TUNE)
        pstate = combat.combat_player_state_for(owner)
        if tune > 0 and pstate is not None:
            candidates = [c for c in pstate.hand if not c.upgraded and c.card_type not in (CardType.STATUS, CardType.CURSE)]
            for c in candidates[:tune]:
                upgraded = _make_fool_catalog_card(c.card_id, upgraded=True) if c.card_id in ALL_FOOL_MODULE_CARDS else None
                c.upgraded = True
                if upgraded is not None:
                    c.base_damage = upgraded.base_damage
                    c.base_block = upgraded.base_block
                    c.cost = upgraded.cost
                    c.effect_vars.update(upgraded.effect_vars)
    motif = owner.get_power_amount(PowerId.MOTIF)
    if motif > 0:
        combat.draw_cards_for_creature(owner, motif)
    if not had_all and _active_melody_count(owner) == 3:
        lullaby = owner.get_power_amount(PowerId.LULLABY)
        if lullaby > 0:
            _gain_resolved_block(owner, lullaby, combat)
        for relic in combat.relics_for_creature(owner):
            if relic.relic_id == RelicId.CONDUCTORS_BATON:
                owner.apply_power(PowerId.CONDUCTORS_BATON_GUARD, 1)


def _trigger_card_melodies(card: CardInstance, owner: Creature, combat: CombatState) -> None:
    name = card.card_id.name
    parts = name.split("_")
    if "WAH" in parts:
        _grant_melody(owner, PowerId.WAH_MELODY, combat)
    if "CHO" in parts:
        _grant_melody(owner, PowerId.CHO_MELODY, combat)
    if "KI" in parts:
        _grant_melody(owner, PowerId.KI_MELODY, combat)


def _add_sadness_to_hand(owner: Creature, combat: CombatState, count: int = 1) -> None:
    pstate = combat.combat_player_state_for(owner)
    if pstate is None or count <= 0:
        return
    q = _quiver(owner, combat)
    for _ in range(count):
        s = _make_fool_catalog_card(CardId.SADNESS)
        s.owner = owner
        if len(pstate.hand) < 10:
            pstate.hand.append(s)
        else:
            pstate.discard.append(s)
        q["sadness_created"] += 1
        aiw = owner.get_power_amount(PowerId.ALL_IS_WELL)
        if aiw > 0:
            _gain_resolved_block(owner, aiw, combat)
        for relic in combat.relics_for_creature(owner):
            if relic.relic_id == RelicId.FERTILIZER:
                owner.apply_power(PowerId.STRENGTH, 1)


def _add_joy_to_hand(target_player: Creature, combat: CombatState, count: int = 1, upgraded: bool = False) -> None:
    pstate = combat.combat_player_state_for(target_player)
    if pstate is None or count <= 0:
        return
    for _ in range(count):
        j = _make_fool_catalog_card(CardId.JOY, upgraded=upgraded)
        j.owner = target_player
        if len(pstate.hand) < 10:
            pstate.hand.append(j)
        else:
            pstate.discard.append(j)


# ---------------------------------------------------------------------------
# Fool Powers Registration
# ---------------------------------------------------------------------------

class _SimpleFoolCounterPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER


class _EndOfTurnClearPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_turn_end(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            owner.powers.pop(self.power_id, None)


class _DislikeYouPower(PowerInstance):
    power_type = PowerType.DEBUFF
    stack_type = PowerStackType.COUNTER

    def after_turn_end(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            owner.powers.pop(self.power_id, None)


class _ConductorsBatonGuardPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.SINGLE

    def modify_damage_multiplicative(self, owner: Creature, dealer: Creature | None, target: Creature, props: ValueProp) -> float:
        if target is owner and props.is_powered_attack():
            return 0.75
        return 1.0

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            owner.powers.pop(self.power_id, None)


class _ArcheryPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            _quiver(owner, combat)["dislodged_this_turn"] = 0
            owner.apply_power(PowerId.AIM, self.amount)


class _HiddenRootsPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            owner.apply_power(PowerId.STRETCH, self.amount)


class _EnnuiPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            _add_sadness_to_hand(owner, combat, 1)
            combat.draw_cards_for_creature(owner, self.amount)


class _EcstasyPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            pstate = combat.combat_player_state_for(owner)
            if pstate is not None:
                sad = [c for c in pstate.hand if c.card_id == CardId.SADNESS]
                for c in sad[: self.amount]:
                    idx = pstate.hand.index(c)
                    j = _make_fool_catalog_card(CardId.JOY)
                    j.owner = owner
                    pstate.hand[idx] = j


class _MythicFormPower(PowerInstance):
    power_type = PowerType.BUFF
    stack_type = PowerStackType.COUNTER

    def after_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            pstate = combat.combat_player_state_for(owner)
            if pstate is not None:
                for _ in range(self.amount):
                    if len(pstate.hand) < 10:
                        idx = combat.rng.next_int(0, len(TAROT_CARD_IDS))
                        tc = _make_fool_catalog_card(TAROT_CARD_IDS[idx])
                        tc.owner = owner
                        pstate.hand.append(tc)


for _pid in (
    PowerId.AIM,
    PowerId.STRETCH,
    PowerId.IMPALED,
    PowerId.HONING,
    PowerId.SERRATED_ARROWS,
    PowerId.ALL_IS_WELL,
    PowerId.SONG_PATH,
    PowerId.VIOLENT_CHORD,
    PowerId.COVERING_FIRE,
    PowerId.EXPLOSIVE_ARROWS,
    PowerId.LOST_LUTE,
    PowerId.LULLABY,
    PowerId.MOTIF,
    PowerId.SIMPLETON,
    PowerId.TUNE,
    PowerId.YAH,
):
    register_power_class(_pid, lambda amt, p=_pid: _SimpleFoolCounterPower(p, amt))

for _pid in (
    PowerId.QUIETUS,
    PowerId.WAH_MELODY,
    PowerId.CHO_MELODY,
    PowerId.KI_MELODY,
    PowerId.ENCORE,
    PowerId.KI_VERSE,
    PowerId.SHOW_OFF,
    PowerId.CHO_BARBS,
):
    register_power_class(_pid, lambda amt, p=_pid: _EndOfTurnClearPower(p, amt))

register_power_class(PowerId.DISLIKE_YOU, lambda amt: _DislikeYouPower(PowerId.DISLIKE_YOU, amt))
register_power_class(PowerId.CONDUCTORS_BATON_GUARD, lambda amt: _ConductorsBatonGuardPower(PowerId.CONDUCTORS_BATON_GUARD, amt))
register_power_class(PowerId.HIDDEN_ROOTS, lambda amt: _HiddenRootsPower(PowerId.HIDDEN_ROOTS, amt))
register_power_class(PowerId.ENNUI, lambda amt: _EnnuiPower(PowerId.ENNUI, amt))


# ---------------------------------------------------------------------------
# Fool Relics Registration (8)
# ---------------------------------------------------------------------------

@register_relic
class SongBow(RelicInstance):
    relic_id = RelicId.SONG_BOW
    rarity = RelicRarity.STARTER
    pool = RelicPool.FOOL

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER:
            _quiver(owner, combat)["dislodged_this_turn"] = 0
            if combat.round_number == 1:
                owner.apply_power(PowerId.AIM, 6)


@register_relic
class BizarreLamp(RelicInstance):
    relic_id = RelicId.BIZARRE_LAMP
    rarity = RelicRarity.COMMON
    pool = RelicPool.FOOL

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER and combat.round_number == 1:
            _add_joy_to_hand(owner, combat, 1)
            _add_sadness_to_hand(owner, combat, 1)


@register_relic
class ConductorsBaton(RelicInstance):
    relic_id = RelicId.CONDUCTORS_BATON
    rarity = RelicRarity.RARE
    pool = RelicPool.FOOL


@register_relic
class ExerciseMat(RelicInstance):
    relic_id = RelicId.EXERCISE_MAT
    rarity = RelicRarity.COMMON
    pool = RelicPool.FOOL

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER and combat.round_number == 1:
            owner.apply_power(PowerId.STRETCH, 6)


@register_relic
class Fertilizer(RelicInstance):
    relic_id = RelicId.FERTILIZER
    rarity = RelicRarity.UNCOMMON
    pool = RelicPool.FOOL


@register_relic
class Ocarina(RelicInstance):
    relic_id = RelicId.OCARINA
    rarity = RelicRarity.UNCOMMON
    pool = RelicPool.FOOL

    def before_side_turn_start(self, owner: Creature, side: CombatSide, combat: CombatState) -> None:
        if side == CombatSide.PLAYER and combat.round_number == 1:
            pstate = combat.combat_player_state_for(owner)
            if pstate is not None and len(pstate.hand) < 10:
                melody_cards = [
                    cid for cid in FOOL_CARD_POOL
                    if any(tag in cid.name.split("_") for tag in ("WAH", "CHO", "KI"))
                ]
                pick = melody_cards[combat.rng.next_int(0, len(melody_cards))]
                c = _make_fool_catalog_card(pick)
                c.owner = owner
                pstate.hand.append(c)


@register_relic
class Twine(RelicInstance):
    relic_id = RelicId.TWINE
    rarity = RelicRarity.UNCOMMON
    pool = RelicPool.FOOL


@register_relic
class WhittlingKnife(RelicInstance):
    relic_id = RelicId.WHITTLING_KNIFE
    rarity = RelicRarity.COMMON
    pool = RelicPool.FOOL

    def after_shuffle(self, owner: Creature, combat: CombatState) -> None:
        owner.apply_power(PowerId.AIM, 5)


# ---------------------------------------------------------------------------
# Fool Potions Registration (3)
# ---------------------------------------------------------------------------

def _use_precision_potion(combat: CombatState, user: Creature, target: Creature | None) -> None:
    user.apply_power(PowerId.AIM, 21)


def _use_bottled_song(combat: CombatState, user: Creature, target: Creature | None) -> None:
    pstate = combat.combat_player_state_for(user)
    if pstate is None:
        return
    for prefix in ("WAH_", "CHO_", "KI_"):
        pool = [cid for cid in FOOL_CARD_POOL if cid.name.startswith(prefix)]
        if pool and len(pstate.hand) < 10:
            c = _make_fool_catalog_card(pool[combat.rng.next_int(0, len(pool))])
            c.owner = user
            c.cost = 0
            pstate.hand.append(c)


def _use_crystalline_euphoria(combat: CombatState, user: Creature, target: Creature | None) -> None:
    _add_joy_to_hand(user, combat, 3)
    pstate = combat.combat_player_state_for(user)
    if pstate is not None:
        rem = max(0, 10 - len(pstate.hand))
        if rem > 0:
            _add_sadness_to_hand(user, combat, rem)


register_potion_effect("PrecisionPotion", _use_precision_potion)
register_potion_effect("BottledSong", _use_bottled_song)
register_potion_effect("CrystallineEuphoria", _use_crystalline_euphoria)


# ---------------------------------------------------------------------------
# Shoot Playability Hooks
# ---------------------------------------------------------------------------

def _requires_arrow(card: CardInstance, owner_state: object, combat: CombatState, owner: Creature) -> bool:
    if owner.get_power_amount(PowerId.ENCORE) > 0:
        rem = getattr(owner, "_encore_plays_left", 1)
        if rem <= 0:
            return False
    return get_available_arrows(owner, combat) >= 1


for _scid in SHOOT_CARDS:
    register_playability_hook(_scid)(_requires_arrow)


# ---------------------------------------------------------------------------
# Card Effect Dispatcher for all Fool, Sadness/Joy, and Tarot cards
# ---------------------------------------------------------------------------

def _execute_fool_card(card: CardInstance, combat: CombatState, target: Creature | None) -> None:
    owner = _owner(card, combat)
    cid = card.card_id
    ev = card.effect_vars
    pstate = combat.combat_player_state_for(owner)

    # Trigger Wah / Cho / Ki melodies automatically by card identity
    _trigger_card_melodies(card, owner, combat)

    # Basic & core attacks / blocks
    if cid == CardId.STRIKE_FOOL:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        return
    if cid == CardId.DEFEND_FOOL:
        _gain_fool_card_block(card, combat)
        return
    if cid in (CardId.FOOLISH_SHOT, CardId.QUICK_SHOT, CardId.SKY_SHOT, CardId.DIVINE_SHOT, CardId.THE_SHOT):
        if target is not None:
            _shoot_arrow_at(card, combat, target)
        return
    if cid == CardId.TWIN_SHOT:
        if target is not None:
            _shoot_arrow_at(card, combat, target, hits=ev.get("hitcount", 2))
        return
    if cid == CardId.HEAVY_SHOT:
        if target is not None:
            _shoot_arrow_at(card, combat, target, aim_mult=ev.get("aimmultiplier", 3))
        return
    if cid == CardId.HOBBLING_SHOT:
        if target is not None:
            _shoot_arrow_at(card, combat, target)
            amt = ev.get("power", 1)
            if target.is_alive:
                target.apply_power(PowerId.WEAK, amt)
                target.apply_power(PowerId.VULNERABLE, amt)
        return
    if cid == CardId.TRICK_SHOT:
        if target is not None:
            _shoot_arrow_at(card, combat, target)
            combat.draw_cards_for_creature(owner, ev.get("cards", 2))
        return
    if cid == CardId.BLOSSOM_SHOT:
        if target is not None:
            dealt = _shoot_arrow_at(card, combat, target)
            if dealt > 0:
                owner.apply_power(PowerId.STRETCH, dealt)
        return
    if cid == CardId.RAIN_SHOT:
        if target is not None:
            dealt = _shoot_arrow_at(card, combat, target)
            if dealt > 0:
                for foe in list(combat.hittable_enemies):
                    if foe is not target and foe.is_alive:
                        apply_damage(foe, dealt, ValueProp.UNPOWERED, combat, owner)
        return
    if cid == CardId.REPEAT_SHOT:
        if target is not None and pstate is not None:
            x = max(1, getattr(card, "energy_spent", pstate.energy))
            _shoot_arrow_at(card, combat, target, hits=x)
        return
    if cid == CardId.MELODIC_SHOT:
        if target is not None:
            hits = 1 + _active_melody_count(owner)
            _shoot_arrow_at(card, combat, target, hits=hits)
        return

    # Impale / Dislodge synergy cards
    if cid == CardId.RECALL:
        if target is not None and is_enemy_impaled(target, combat):
            dislodge_arrow(owner, target, combat, 1)
        return
    if cid == CardId.UPROOT:
        if target is not None and is_enemy_impaled(target, combat):
            if dislodge_arrow(owner, target, combat, 1) > 0:
                target.apply_power(PowerId.VULNERABLE, ev.get("vulnerablepower", 3))
        return
    if cid == CardId.WREST:
        if target is not None and is_enemy_impaled(target, combat):
            if dislodge_arrow(owner, target, combat, 1) > 0:
                combat.draw_cards_for_creature(owner, ev.get("cards", 2))
        return
    if cid == CardId.EPIC_RETRIEVAL:
        if target is not None:
            _deal_fool_attack(card, combat, target)
            if target.is_alive and is_enemy_impaled(target, combat):
                if dislodge_arrow(owner, target, combat, 1) > 0:
                    combat.gain_energy(owner, ev.get("energy", 3))
        return
    if cid == CardId.BOW_SMACK:
        if target is not None:
            was_imp = is_enemy_impaled(target, combat)
            _deal_fool_attack(card, combat, target)
            if was_imp:
                combat.gain_energy(owner, ev.get("energy", 1))
        return
    if cid == CardId.KI_HOP:
        if target is not None:
            was_imp = is_enemy_impaled(target, combat)
            _deal_fool_attack(card, combat, target)
            if was_imp:
                combat.draw_cards_for_creature(owner, ev.get("cards", 2))
        return
    if cid == CardId.NAIL:
        if target is not None and is_enemy_impaled(target, combat):
            _deal_fool_attack(card, combat, target)
            amt = ev.get("power", 2)
            if target.is_alive:
                target.apply_power(PowerId.WEAK, amt)
                target.apply_power(PowerId.VULNERABLE, amt)
        return
    if cid == CardId.WAH_HAMMER:
        if target is not None:
            mult = 2 if is_enemy_impaled(target, combat) else 1
            _deal_fool_attack(card, combat, target, base_dmg=(card.base_damage or 9) * mult)
        return

    # Aim / Stretch / Quiver / Buff skills & powers
    if cid == CardId.NOCK:
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 5))
        return
    if cid == CardId.ARROW_STAB:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 6))
        return
    if cid == CardId.BRACE:
        x = max(1, getattr(card, "energy_spent", 1))
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 8) * x)
        return
    if cid == CardId.QUIETUS:
        owner.apply_power(PowerId.QUIETUS, ev.get("quietuspower", 2))
        return
    if cid == CardId.QUIVER:
        _quiver(owner, combat)["max_arrows"] += ev.get("repeat", 1)
        return
    if cid == CardId.ARCHERY:
        owner.powers[PowerId.AIM] = owner.powers.get(PowerId.AIM) or _ArcheryPower(PowerId.AIM, 0)
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 6))
        return
    if cid == CardId.HONING:
        owner.apply_power(PowerId.HONING, ev.get("honingpower", 100))
        return
    if cid == CardId.SERRATED_ARROWS:
        owner.apply_power(PowerId.SERRATED_ARROWS, ev.get("serratedarrowspower", 50))
        return
    if cid == CardId.EXPLOSIVE_ARROWS:
        owner.apply_power(PowerId.EXPLOSIVE_ARROWS, ev.get("explosivearrowspower", 8))
        return
    if cid == CardId.COVERING_FIRE:
        owner.apply_power(PowerId.COVERING_FIRE, ev.get("coveringfirepower", 8))
        return
    if cid == CardId.ALL_IS_WELL:
        owner.apply_power(PowerId.ALL_IS_WELL, ev.get("alliswellpower", 4))
        return
    if cid == CardId.SONG_PATH:
        owner.apply_power(PowerId.SONG_PATH, ev.get("songpathpower", 4))
        return
    if cid == CardId.VIOLENT_CHORD:
        owner.apply_power(PowerId.VIOLENT_CHORD, ev.get("violentchordpower", 7))
        return
    if cid == CardId.HIDDEN_ROOTS:
        owner.apply_power(PowerId.HIDDEN_ROOTS, ev.get("hiddenrootspower", 3))
        return
    if cid == CardId.ENNUI:
        owner.apply_power(PowerId.ENNUI, ev.get("ennuipower", 2))
        return
    if cid == CardId.LULLABY:
        owner.apply_power(PowerId.LULLABY, ev.get("lullabypower", 12))
        return
    if cid == CardId.MOTIF:
        owner.apply_power(PowerId.MOTIF, ev.get("motifpower", 1))
        return
    if cid == CardId.TUNE:
        owner.apply_power(PowerId.TUNE, ev.get("cards", 1))
        return
    if cid == CardId.YAH:
        owner.apply_power(PowerId.YAH, ev.get("energy", 1))
        return
    if cid == CardId.MYTHIC_FORM:
        p = _MythicFormPower(PowerId.GENERIC, 1)
        owner.powers[PowerId.GENERIC] = p
        return

    # Melody & Block / Attack cards
    if cid == CardId.CHO_FIRM:
        times = 2 if get_available_arrows(owner, combat) > 0 else 1
        _gain_fool_card_block(card, combat, times=times)
        return
    if cid == CardId.CHO_LIMBS:
        _gain_fool_card_block(card, combat, times=2)
        return
    if cid == CardId.CHO_READY:
        _gain_fool_card_block(card, combat)
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 3))
        return
    if cid == CardId.CHO_BARBS:
        _gain_fool_card_block(card, combat)
        owner.apply_power(PowerId.THORNS, ev.get("chobarbspower", 2))
        return
    if cid == CardId.CHO_KI:
        _gain_fool_card_block(card, combat)
        spent = _quiver(owner, combat).get("last_spent_stretch", 0)
        if spent > 0:
            owner.apply_power(PowerId.STRETCH, spent)
        return
    if cid == CardId.DEEP_STRETCH:
        owner.apply_power(PowerId.STRETCH, ev.get("stretchpower", 7))
        combat.draw_cards_for_creature(owner, ev.get("cards", 1))
        return
    if cid == CardId.BOUNCE:
        owner.apply_power(PowerId.STRETCH, ev.get("stretchpower", 8))
        return
    if cid == CardId.HARMONIC_SHIELD:
        extra = ev.get("calculationextra", 4) * _active_melody_count(owner)
        _gain_fool_card_block(card, combat, raw_block=(card.base_block or 4) + extra)
        return
    if cid == CardId.WHISTLING_ARROWS:
        _gain_fool_card_block(card, combat)
        return
    if cid == CardId.YOGA:
        amt = ev.get("stretchpower", 6)
        owner.apply_power(PowerId.STRETCH, amt)
        for ally in combat.get_player_allies_of(owner):
            if ally.is_alive:
                ally.apply_power(PowerId.STRETCH, amt)
        return
    if cid == CardId.ENRAPTURE:
        ally = target if (target is not None and target is not owner) else (combat.get_player_allies_of(owner)[0] if combat.get_player_allies_of(owner) else owner)
        ally.apply_power(PowerId.STRENGTH, ev.get("vigorpower", 6))
        ally.apply_power(PowerId.STRETCH, ev.get("stretchpower", 6))
        return

    if cid == CardId.RHYTHM_STRIKE:
        if target is not None:
            _deal_fool_attack(card, combat, target, hits=1 + _active_melody_count(owner))
        return
    if cid == CardId.STEADY_CADENCE:
        if target is not None:
            _deal_fool_attack(card, combat, target)
            mc = _active_melody_count(owner)
            if mc > 0:
                combat.draw_cards_for_creature(owner, mc)
        return
    if cid == CardId.WAH_SWEEP:
        for foe in list(combat.hittable_enemies):
            _deal_fool_attack(card, combat, foe)
        return
    if cid == CardId.WAH_BLAST:
        hits = 2 if (owner.get_power_amount(PowerId.CHO_MELODY) > 0 or owner.get_power_amount(PowerId.KI_MELODY) > 0) else 1
        for _ in range(hits):
            for foe in list(combat.hittable_enemies):
                _deal_fool_attack(card, combat, foe)
        return
    if cid == CardId.WAH_CHO:
        _gain_fool_card_block(card, combat)
        if target is not None:
            _deal_fool_attack(card, combat, target)
        return
    if cid == CardId.WAH_CHO_KI:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        _gain_fool_card_block(card, combat)
        combat.draw_cards_for_creature(owner, ev.get("cards", 1))
        return
    if cid == CardId.WAH_KI:
        if target is not None:
            _deal_fool_attack(card, combat, target, hits=ev.get("hitcount", 2))
        return
    if cid == CardId.WAH_TOUCH:
        if target is not None:
            _deal_fool_attack(card, combat, target)
            if target.is_alive:
                target.apply_power(PowerId.VULNERABLE, ev.get("vulnerablepower", 1))
        return
    if cid == CardId.WAH_SYMPHONY:
        bonus_count = 0
        if pstate is not None:
            all_piles = list(pstate.hand) + list(pstate.draw) + list(pstate.discard)
            bonus_count = sum(1 for c in all_piles if ("CHO" in c.card_id.name.split("_") or "KI" in c.card_id.name.split("_")))
        raw = ev.get("calculationbase", 6) + ev.get("extradamage", 4) * bonus_count
        for foe in list(combat.hittable_enemies):
            _deal_fool_attack(card, combat, foe, base_dmg=raw)
        return
    if cid == CardId.CODA:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        return
    if cid == CardId.TIMBER:
        if target is not None:
            _deal_fool_attack(card, combat, target)
            if target.is_dead:
                aoe = ev.get("onkilldamage", 30)
                for foe in list(combat.hittable_enemies):
                    _deal_fool_attack(card, combat, foe, base_dmg=aoe)
        return
    if cid == CardId.DISLIKE_YOU:
        if target is not None:
            _deal_fool_attack(card, combat, target)
            if target.is_alive:
                target.apply_power(PowerId.DISLIKE_YOU, ev.get("dislikeyoupower", 50))
        return

    # Sadness & Joy cards
    if cid == CardId.JOY:
        combat.gain_energy(owner, ev.get("energy", 1))
        combat.draw_cards_for_creature(owner, ev.get("cards", 1))
        return
    if cid == CardId.JEST:
        _gain_fool_card_block(card, combat)
        _add_sadness_to_hand(owner, combat, ev.get("cards", 1))
        return
    if cid == CardId.SORROWFUL_STRIKE:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        _add_sadness_to_hand(owner, combat, ev.get("cards", 1))
        return
    if cid == CardId.RUMMAGE:
        combat.draw_cards_for_creature(owner, ev.get("cards", 3))
        _add_sadness_to_hand(owner, combat, 1)
        return
    if cid == CardId.VITRIOL:
        if target is not None:
            target.apply_power(PowerId.WEAK, ev.get("weakpower", 2))
        _add_sadness_to_hand(owner, combat, ev.get("cards", 2))
        return
    if cid == CardId.BRIGHTEN_UP:
        _add_sadness_to_hand(owner, combat, ev.get("sadness", 2))
        _add_joy_to_hand(owner, combat, ev.get("joy", 2))
        return
    if cid == CardId.SELF_DEPRECATE:
        _add_sadness_to_hand(owner, combat, ev.get("sadness", 1))
        for ally in combat.get_player_allies_of(owner):
            if ally.is_alive:
                _add_joy_to_hand(ally, combat, ev.get("joy", 1))
        return
    if cid == CardId.ANGUISH:
        if target is not None:
            created = _quiver(owner, combat)["sadness_created"]
            raw = ev.get("calculationbase", 6) + ev.get("extradamage", 6) * created
            _deal_fool_attack(card, combat, target, base_dmg=raw)
        return
    if cid == CardId.PUNCH_OF_JOY:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        if pstate is not None:
            sad = [c for c in pstate.hand if c.card_id == CardId.SADNESS]
            for c in sad[: ev.get("cards", 1)]:
                idx = pstate.hand.index(c)
                j = _make_fool_catalog_card(CardId.JOY)
                j.owner = owner
                pstate.hand[idx] = j
        return
    if cid == CardId.GROWTH:
        _gain_fool_card_block(card, combat)
        if pstate is not None:
            sad = [c for c in pstate.hand if c.card_id == CardId.SADNESS]
            if sad:
                idx = pstate.hand.index(sad[0])
                cp = _make_fool_catalog_card(CardId.GROWTH, upgraded=card.upgraded)
                cp.owner = owner
                pstate.hand[idx] = cp
        return
    if cid == CardId.OPTIMISM:
        if pstate is not None:
            sad = [c for c in list(pstate.hand) if c.card_id == CardId.SADNESS]
            for c in sad:
                pstate.hand.remove(c)
                pstate.exhaust.append(c)
            if sad:
                combat.draw_cards_for_creature(owner, len(sad))
        return
    if cid == CardId.MOURNING_BLOW:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        _add_sadness_to_hand(owner, combat, 1)
        return

    # Utility & Tarot cards
    if cid == CardId.KI_WHIP:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        owner.apply_power(PowerId.ENERGIZED, ev.get("energy", 2))
        return
    if cid == CardId.KI_REST:
        owner.apply_power(PowerId.ENERGIZED, ev.get("energy", 4))
        return
    if cid == CardId.KI_CHANT:
        combat.draw_cards_for_creature(owner, 1)
        return
    if cid == CardId.LOCKED_IN and pstate is not None:
        shots = [c for c in pstate.draw if c.card_id in SHOOT_CARDS]
        if shots and len(pstate.hand) < 10:
            pick = shots[0]
            pstate.draw.remove(pick)
            pstate.hand.append(pick)
        return
    if cid == CardId.BLOT_OUT_THE_SKY and pstate is not None:
        pool = [c for c in FOOL_CARD_POOL if c in SHOOT_CARDS]
        if pool and len(pstate.hand) < 10:
            c = _make_fool_catalog_card(pool[combat.rng.next_int(0, len(pool))])
            c.owner = owner
            c.cost = 0
            pstate.hand.append(c)
        return
    if cid == CardId.FLORESCENCE and pstate is not None:
        others = [c for c in pstate.hand if c is not card]
        if others:
            idx = pstate.hand.index(others[0])
            ts = _make_fool_catalog_card(CardId.THE_SHOT, upgraded=card.upgraded)
            ts.owner = owner
            pstate.hand[idx] = ts
        return
    if cid == CardId.ENCORE:
        combat.gain_energy(owner, ev.get("energy", 1))
        combat.draw_cards_for_creature(owner, ev.get("cards", 2))
        return
    if cid == CardId.SHOW_OFF:
        owner.apply_power(PowerId.AIM, ev.get("aimpower", 5))
        return

    # Tarot Token effects
    if cid == CardId.THE_CHARIOT:
        for foe in list(combat.hittable_enemies):
            _deal_fool_attack(card, combat, foe)
        return
    if cid == CardId.JUSTICE:
        if target is not None:
            _deal_fool_attack(card, combat, target)
        return
    if cid == CardId.JUDGEMENT:
        if target is not None and target.current_hp <= ev.get("threshold", 30):
            apply_damage(target, target.current_hp + target.block + 999, ValueProp.UNBLOCKABLE | ValueProp.UNPOWERED, combat, owner)
        return
    if cid == CardId.TEMPERANCE:
        _gain_fool_card_block(card, combat)
        return
    if cid == CardId.STRENGTH:
        owner.apply_power(PowerId.STRENGTH, ev.get("strengthpower", 4))
        return
    if cid == CardId.THE_EMPEROR:
        combat.gain_energy(owner, ev.get("energy", 3))
        return
    if cid == CardId.THE_EMPRESS:
        if target is not None:
            amt = ev.get("power", 3)
            target.apply_power(PowerId.WEAK, amt)
            target.apply_power(PowerId.VULNERABLE, amt)
        return
    if cid in (CardId.THE_HIGH_PRIESTESS, CardId.THE_HERMIT):
        combat.draw_cards_for_creature(owner, ev.get("cards", 3))
        return
    if cid == CardId.THE_SUN:
        combat.draw_cards_for_creature(owner, ev.get("cards", 2))
        combat.gain_energy(owner, ev.get("energy", 2))
        return
    if cid == CardId.THE_MOON and pstate is not None:
        from sts2_env.cards.factory import create_card
        while len(pstate.hand) < 10:
            sh = create_card(CardId.SHIV, upgraded=card.upgraded)
            sh.owner = owner
            pstate.hand.append(sh)
        return
    if cid == CardId.THE_MAGICIAN:
        for _ in range(ev.get("repeat", 3)):
            combat.channel_orb(owner, OrbType.LIGHTNING)
        return
    if cid == CardId.WHEEL_OF_FORTUNE and pstate is not None:
        for hc in list(pstate.hand):
            if hc is not card:
                pstate.hand.remove(hc)
                pstate.discard.append(hc)
        combat.draw_cards_for_creature(owner, ev.get("cards", 7))
        return

    # Generic fallback using catalog stats so every card resolves cleanly
    if card.base_damage is not None:
        if card.target_type == TargetType.ALL_ENEMIES:
            for foe in list(combat.hittable_enemies):
                _deal_fool_attack(card, combat, foe)
        elif target is not None:
            _deal_fool_attack(card, combat, target)
    if card.base_block is not None:
        _gain_fool_card_block(card, combat)
    if "cards" in ev and card.card_type == CardType.SKILL:
        combat.draw_cards_for_creature(owner, ev["cards"])


for _cid in ALL_FOOL_MODULE_CARDS:
    register_effect(_cid)(_execute_fool_card)

    _fn_name = f"make_{_cid.name.lower()}"
    if _fn_name not in globals():
        def _mk(upgraded: bool = False, *, _c: CardId = _cid) -> CardInstance:
            return _make_fool_catalog_card(_c, upgraded=upgraded)
        _mk.__name__ = _fn_name
        globals()[_fn_name] = _mk
