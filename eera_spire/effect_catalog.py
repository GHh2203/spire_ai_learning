"""EERA Catalog & Ordered Effect Sequence Extractor.

Parses ``spire-advisor/vocab/vocab.json`` and ``catalog.json`` to provide:
  1. Unified semantic identity indexing ``(kind, identity_name) -> int`` across all
     6 characters, monsters, relics, potions, powers, orbs, map nodes, and options.
  2. Automatic extraction of ordered ``Effect`` sequences (trigger, operation, target,
     value, condition, repeat, duration, sequence) for every catalog object, matching
     ``idea/EERA.md`` Sections 3, 4.1, and 5.1.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from eera_spire.schema import ENTITY_KINDS, Effect


@dataclass(frozen=True)
class CardMechanicProfile:
    """Catalog-derived functional roles and mechanic synergy tags (zero hardcoded card lists)."""

    card_type: str
    rarity: str
    base_cost: int
    costs_x: bool
    is_basic_filler: bool
    is_curse_or_status: bool
    is_waste: bool
    is_attack: bool
    is_skill: bool
    is_power: bool
    is_block: bool
    is_aoe: bool
    is_draw: bool
    is_energy: bool
    is_scaling: bool
    is_exhaust_engine: bool
    is_team_support: bool
    mech_tags: frozenset[str]


TRIGGERS: tuple[str, ...] = (
    "<PAD>",
    "play",
    "use",
    "select",
    "passive",
    "turn_start",
    "turn_end",
    "combat_start",
    "combat_end",
    "on_draw",
    "on_discard",
    "on_exhaust",
    "on_shuffle",
    "on_shoot",
    "on_impale",
    "on_dislodge",
    "on_melody",
    "on_sadness",
    "on_block",
    "on_hit",
    "on_kill",
    "on_summon",
    "on_channel",
)
TRIGGER_TO_ID: dict[str, int] = {t: i for i, t in enumerate(TRIGGERS)}

OPERATIONS: tuple[str, ...] = (
    "<PAD>",
    "attack",
    "shoot_attack",
    "gain_block",
    "draw_cards",
    "discard_cards",
    "exhaust_cards",
    "retain_cards",
    "upgrade_cards",
    "transform_cards",
    "gain_energy",
    "gain_stars",
    "channel_orb",
    "evoke_orb",
    "gain_orb_slots",
    "summon",
    "apply_vulnerable",
    "apply_weak",
    "apply_frail",
    "apply_poison",
    "apply_doom",
    "apply_strength",
    "apply_dexterity",
    "apply_focus",
    "apply_aim",
    "apply_quietus",
    "apply_stretch",
    "apply_thorns",
    "apply_artifact",
    "apply_power",
    "dislodge",
    "gain_arrow",
    "create_sadness",
    "create_joy",
    "create_tarot",
    "create_shiv",
    "create_card",
    "lose_hp",
    "heal_hp",
    "gain_gold",
    "extra_turn",
    "execute_kill",
    "play_card_free",
)
OPERATION_TO_ID: dict[str, int] = {o: i for i, o in enumerate(OPERATIONS)}

EFFECT_TARGETS: tuple[str, ...] = (
    "<PAD>",
    "selected",
    "self",
    "all_enemies",
    "random_enemy",
    "ally",
    "all_allies",
    "hand",
    "draw_pile",
    "discard_pile",
    "none",
)
TARGET_TO_ID: dict[str, int] = {t: i for i, t in enumerate(EFFECT_TARGETS)}

VALUE_REFS: tuple[str, ...] = (
    "<PAD>",
    "none",
    "shown(Damage)",
    "shown(Block)",
    "shown(Cards)",
    "shown(Energy)",
    "shown(Stars)",
    "shown(Summon)",
    "shown(VulnerablePower)",
    "shown(WeakPower)",
    "shown(PoisonPower)",
    "shown(DoomPower)",
    "shown(StrengthPower)",
    "shown(DexterityPower)",
    "shown(AimPower)",
    "shown(QuietusPower)",
    "shown(StretchPower)",
    "shown(Power)",
    "shown(Heal)",
    "shown(HpLoss)",
    "const(1)",
    "const(2)",
    "const(3)",
    "var(X)",
)
VALUE_TO_ID: dict[str, int] = {v: i for i, v in enumerate(VALUE_REFS)}

CONDITIONS: tuple[str, ...] = (
    "<PAD>",
    "True",
    "has_arrow",
    "target_impaled",
    "has_melody",
    "all_melodies",
    "on_kill",
    "hp_threshold",
    "has_orb",
    "has_sadness",
)
CONDITION_TO_ID: dict[str, int] = {c: i for i, c in enumerate(CONDITIONS)}

DURATIONS: tuple[str, ...] = (
    "<PAD>",
    "event",
    "turn",
    "next_turn",
    "combat",
    "permanent",
)
DURATION_TO_ID: dict[str, int] = {d: i for i, d in enumerate(DURATIONS)}


def _clean_text(raw: str) -> str:
    if not raw:
        return ""
    # Strip rich-text tags like [gold]...[/gold] and [blue]...[/blue]
    s = re.sub(r"\[/?[a-zA-Z0-9_]+\]", "", raw)
    # Normalize inner diff/percent/icon placeholders before expanding plural/cond macros
    s = re.sub(r"\{[a-zA-Z0-9_]*:energyIcons\([^}]*\)\}", "EnergyIcons", s)
    s = re.sub(r"\{([a-zA-Z0-9_]*):(diff|percentMore|percentLess)\([^}]*\)\}", r"\1", s)
    # Expand STS2 plural/cond macros {Var:plural:sing|plur} and {Var:cond:pred?branchA|branchB}
    for _ in range(3):
        s_new = re.sub(r"\{[a-zA-Z0-9_]*:plural:[^|{}]*\|([^{}]*)\}", r"\1", s)
        s_new = re.sub(r"\{[a-zA-Z0-9_]*:cond:[^?{}]*\?([^{}|]*)\|[^{}]*\}", r"\1", s_new)
        if s_new == s:
            break
        s = s_new
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def _map_target_type(raw_tgt: str, clause_low: str) -> str:
    if "all enemies" in clause_low:
        return "all_enemies"
    if "random enemy" in clause_low or "random enemies" in clause_low:
        return "random_enemy"
    if "all allies" in clause_low or "all players" in clause_low:
        return "all_allies"
    if "another player" in clause_low or "other players" in clause_low or "an ally" in clause_low:
        return "ally"
    mapping = {
        "AnyEnemy": "selected",
        "AllEnemies": "all_enemies",
        "RandomEnemy": "random_enemy",
        "Self": "self",
        "AnyAlly": "ally",
        "AnyPlayer": "ally",
        "AllAllies": "all_allies",
        "None": "none",
    }
    return mapping.get(raw_tgt, "self")


def _detect_trigger(text_low: str, default_trigger: str) -> str:
    if "at the start of your turn" in text_low:
        return "turn_start"
    if "at the end of your turn" in text_low:
        return "turn_end"
    if "at the start of each combat" in text_low or "start each combat" in text_low:
        return "combat_start"
    if "at the end of combat" in text_low or "after combat" in text_low:
        return "combat_end"
    if "whenever you shoot" in text_low:
        return "on_shoot"
    if "whenever you impale" in text_low:
        return "on_impale"
    if "whenever you dislodge" in text_low or "first time you dislodge" in text_low:
        return "on_dislodge"
    if "melody" in text_low and ("whenever you gain" in text_low or "when you gain" in text_low):
        return "on_melody"
    if "whenever you create a sadness" in text_low:
        return "on_sadness"
    if "whenever you shuffle" in text_low:
        return "on_shuffle"
    if "whenever you draw" in text_low or "when drawn" in text_low:
        return "on_draw"
    if "whenever you discard" in text_low or "when discarded" in text_low:
        return "on_discard"
    if "whenever you exhaust" in text_low or "when exhausted" in text_low:
        return "on_exhaust"
    if "whenever you gain block" in text_low or "next time you gain block" in text_low:
        return "on_block"
    if "whenever you attack" in text_low or "whenever you apply a debuff" in text_low:
        return "on_hit"
    if "whenever an enemy dies" in text_low:
        return "on_kill"
    if "whenever you summon" in text_low:
        return "on_summon"
    if "whenever you channel" in text_low:
        return "on_channel"
    return default_trigger


def _detect_condition(clause_low: str, full_low: str) -> str:
    if "shoot an arrow" in clause_low or "shoot an arrow" in full_low:
        return "has_arrow"
    if (
        "if the enemy is impaled" in clause_low
        or "to impaled enemies" in clause_low
        or "impaled enemies" in clause_low
    ):
        return "target_impaled"
    if "every melody" in clause_low:
        return "all_melodies"
    if ("if you have a" in clause_low and "melody" in clause_low) or ('"wah"' in clause_low) or ("“wah”" in clause_low):
        return "has_melody"
    if "if this kills" in clause_low or "enemy dies this turn" in clause_low:
        return "on_kill"
    if "or less hp" in clause_low:
        return "hp_threshold"
    if "if you have an arrow" in clause_low:
        return "has_arrow"
    return "True"


def _detect_repeat(clause_low: str, vars_dict: dict[str, Any]) -> int:
    if "x times" in clause_low:
        return -1
    if "twice" in clause_low or "an additional time" in clause_low or "an extra time" in clause_low:
        return 2
    if "three times" in clause_low or "3 copies" in clause_low:
        return 3
    if "HitCount" in vars_dict and isinstance(vars_dict["HitCount"], dict):
        return max(1, int(vars_dict["HitCount"].get("base", 1)))
    if "Repeat" in vars_dict and isinstance(vars_dict["Repeat"], dict):
        return max(1, int(vars_dict["Repeat"].get("base", 1)))
    return 1


def _parse_effects_from_spec(
    spec: dict[str, Any],
    default_trigger: str = "play",
) -> list[Effect]:
    raw_text = str(spec.get("text") or "")
    cleaned = _clean_text(raw_text)
    if not cleaned:
        return []

    raw_tgt = str(spec.get("target_type", "Self"))
    vars_dict = spec.get("vars", {}) if isinstance(spec.get("vars"), dict) else {}
    full_low = cleaned.lower()
    base_trigger = _detect_trigger(full_low, default_trigger)
    duration = "combat" if spec.get("type") == "Power" else ("next_turn" if "next turn" in full_low else ("turn" if "this turn" in full_low else "event"))

    # Split into ordered clauses by newline and period
    clauses = [
        c.strip()
        for line in cleaned.split("\n")
        for c in line.split(".")
        if c.strip() and not c.strip().startswith("(")
    ]

    effects: list[Effect] = []
    seq = 0

    def _emit(op: str, tgt: str, val: str, cond: str, rep: int, trig: str = base_trigger, dur: str = duration) -> None:
        nonlocal seq
        effects.append(
            Effect(
                trigger=trig if trig in TRIGGER_TO_ID else "play",
                operation=op if op in OPERATION_TO_ID else "apply_power",
                target=tgt if tgt in TARGET_TO_ID else "self",
                value=val if val in VALUE_TO_ID else "none",
                condition=cond if cond in CONDITION_TO_ID else "True",
                repeat=rep,
                duration=dur if dur in DURATION_TO_ID else "event",
                sequence=seq,
            )
        )
        seq += 1

    for clause in clauses:
        cl = clause.lower()
        cond = _detect_condition(cl, full_low)
        rep = _detect_repeat(cl, vars_dict)
        tgt = _map_target_type(raw_tgt, cl)

        if "shoot" in cl and "damage" in cl:
            _emit("shoot_attack", tgt, "shown(Damage)", "has_arrow", rep)
        elif "deal" in cl and "damage" in cl:
            _emit("attack", tgt, "shown(Damage)", cond, rep)
        elif ("they take" in cl or "enemy takes" in cl or "enemies take" in cl) and "damage" in cl:
            if "more damage" in cl or "double attack damage" in cl:
                amp_val = (
                    "shown(VulnerablePower)"
                    if "vulnerable" in cl
                    else ("shown(WeakPower)" if "weak" in cl else "shown(Power)")
                )
                _emit("apply_power", "all_enemies" if "enemies" in cl else "selected", amp_val, cond, 1, dur=duration)
            else:
                _emit("attack", "selected", "shown(Damage)", cond, rep)
        elif "take " in cl and "damage" in cl and "enemies" not in cl and "more damage" not in cl and "less damage" not in cl:
            _emit("lose_hp", "self", "shown(HpLoss)", cond, 1)

        if "dislodge" in cl:
            _emit("dislodge", tgt if tgt != "self" else "selected", "const(1)", "target_impaled", 1)

        if (("gain" in cl or "give" in cl) and "block" in cl) or ("double your block" in cl) or ("less damage from enemies" in cl):
            blk_tgt = "all_allies" if ("allies" in cl or "all players" in cl) else ("ally" if "another player" in cl else "self")
            _emit("gain_block", blk_tgt, "shown(Block)", cond, rep)
        if "block is not removed" in cl:
            _emit("retain_cards", "self", "shown(Block)", cond, 1, dur="combat")
        if "plating" in cl and ("gain" in cl or "apply" in cl):
            _emit("gain_block", "self", "shown(Power)", cond, 1, dur="combat")
        if "intangible" in cl and ("gain" in cl or "apply" in cl):
            _emit("apply_artifact", "self", "shown(Power)", cond, 1, dur="turn")

        if ("draw" in cl and "card" in cl and "fewer" not in cl) or ("gains sly" in cl):
            _emit("draw_cards", "self", "shown(Cards)", cond, 1)

        if "apply" in cl or "give" in cl or "gain" in cl:
            if "vulnerable" in cl:
                _emit("apply_vulnerable", tgt, "shown(VulnerablePower)", cond, 1, dur="turn")
            if "weak" in cl:
                _emit("apply_weak", tgt, "shown(WeakPower)", cond, 1, dur="turn")
            if "frail" in cl:
                _emit("apply_frail", tgt, "shown(Power)", cond, 1, dur="turn")
            if "poison" in cl:
                _emit("apply_poison", tgt, "shown(PoisonPower)", cond, 1, dur="combat")
            if "doom" in cl:
                _emit("apply_doom", tgt, "shown(DoomPower)", cond, 1, dur="combat")
            if "strength" in cl or "vigor" in cl:
                _emit("apply_strength", "ally" if "another player" in cl else "self", "shown(StrengthPower)", cond, 1, dur="combat")
            if "dexterity" in cl:
                _emit("apply_dexterity", "self", "shown(DexterityPower)", cond, 1, dur="combat")
            if "focus" in cl:
                _emit("apply_focus", "self", "shown(Power)", cond, 1, dur="combat")
            if "aim" in cl:
                _emit("apply_aim", "self", "shown(AimPower)", cond, rep, dur="combat")
            if "quietus" in cl or ("next shot" in cl and ("double" in cl or "triple" in cl)):
                _emit("apply_quietus", "self", "shown(QuietusPower)", cond, 1, dur="turn")
            if "stretch" in cl and "regain" not in cl:
                _emit("apply_stretch", "all_allies" if "all players" in cl else ("ally" if "another player" in cl else "self"), "shown(StretchPower)", cond, 1, dur="combat")
            if "thorns" in cl:
                _emit("apply_thorns", "self", "shown(Power)", cond, 1, dur="turn")
            if "artifact" in cl:
                _emit("apply_artifact", "self", "shown(Power)", cond, 1, dur="combat")

        if ("loses " in cl or "lose " in cl) and ("strength" in cl or "dexterity" in cl):
            if "all enemies" in cl:
                _emit("apply_weak", "all_enemies", "shown(StrengthPower)", cond, 1, dur=duration)
            elif "enemy" in cl or "enemies" in cl or "it loses" in cl:
                _emit("apply_weak", "selected", "shown(StrengthPower)", cond, 1, dur=duration)
            else:
                _emit("apply_frail", "self", "shown(StrengthPower)", cond, 1, dur="combat")

        if "poison is triggered" in cl:
            _emit("apply_poison", "all_enemies", "shown(PoisonPower)", cond, max(2, rep), dur="combat")

        if "channel" in cl:
            _emit("channel_orb", "self", "const(1)", cond, rep)
        if "evoke" in cl:
            _emit("evoke_orb", "self", "const(1)", cond, rep)
        if "orb slot" in cl:
            _emit("gain_orb_slots", "self", "const(1)", cond, 1)
        if "summon" in cl and "sovereign blade" not in cl:
            _emit("summon", "self", "shown(Summon)", cond, 1)
        if "forge" in cl:
            _emit("apply_strength", "all_allies" if "all allies" in cl else "self", "shown(Power)", cond, 1, dur="combat")
        if "star" in cl and "gain" in cl:
            _emit("gain_stars", "self", "shown(Stars)", cond, 1)
        if (("energyicons" in cl or "{energy" in raw_text.lower()) and "gain" in cl) or ("double your energy" in cl):
            _emit("gain_energy", "all_allies" if "all players" in cl else "self", "shown(Energy)", cond, 2 if "double" in cl else 1)
        if "additional arrow" in cl or ("gain" in cl and ("arrow" in cl or "arrows" in cl)):
            _emit("gain_arrow", "self", "const(1)", cond, rep, dur="combat")
        if "sadness" in cl and ("add" in cl or "create" in cl or "into sadness" in cl):
            _emit("create_sadness", "hand", "const(1)", cond, 1)
        if "joy" in cl and ("add" in cl or "into joy" in cl):
            _emit("create_joy", "all_allies" if "allies" in cl else "hand", "const(1)", cond, 1)
        if "tarot" in cl:
            _emit("create_tarot", "hand", "const(1)", cond, 1)
        if "shiv" in cl:
            _emit("create_shiv", "hand", "const(1)", cond, 1)

        if (
            "played an additional time" in cl
            or "played an extra time" in cl
            or "gains replay" in cl
            or "add replay" in cl
            or "play a copy" in cl
            or "free to play" in cl
            or "cost 0 " in cl
            or "costs 0 " in cl
            or (("play " in cl or "played against" in cl) and ("in your hand" in cl or "from your hand" in cl))
        ):
            pf_tgt = "ally" if ("another player" in cl or "other players" in cl or "they play" in cl) else "self"
            _emit("play_card_free", pf_tgt, "shown(Energy)", cond, rep, dur=duration)

        if (
            ("into your hand" in cl or "to their draw pile" in cl or "top of your draw pile" in cl or "return it to your hand" in cl)
            and not any(k in cl for k in ("sadness", "joy", "tarot", "shiv"))
        ):
            cr_tgt = "ally" if "their draw pile" in cl else ("draw_pile" if "draw pile" in cl else "hand")
            cr_cond = "has_arrow" if "shoot" in cl else cond
            _emit("create_card", cr_tgt, "shown(Cards)", cr_cond, rep)
        elif "procure " in cl and "potion" in cl:
            _emit("create_card", "self", "const(1)", cond, 1)

        if "gain" in cl and "gold" in cl:
            _emit("gain_gold", "self", "const(1)", cond, 1)
        if ("exhaust" in cl and ("hand" in cl or "card" in cl or "sadness" in cl or "skill" in cl)) or ("remove a card from your deck" in cl):
            _emit("exhaust_cards", "hand", "const(1)", cond, 1)
        if "discard" in cl and ("hand" in cl or "card" in cl):
            _emit("discard_cards", "hand", "const(1)", cond, 1)
        if "upgrade" in cl:
            _emit("upgrade_cards", "hand", "const(1)", cond, 1)
        if "transform" in cl:
            _emit("transform_cards", "hand", "const(1)", cond, 1)
        if "lose" in cl and "hp" in cl:
            _emit("lose_hp", "self", "shown(HpLoss)", cond, 1)
        if "heal" in cl:
            _emit("heal_hp", "self", "shown(Heal)", cond, 1)
        if "extra turn" in cl:
            _emit("extra_turn", "self", "const(1)", cond, 1)
        if "set their hp to 0" in cl:
            _emit("execute_kill", "selected", "none", "hp_threshold", 1)

    if not effects and str(spec.get("type", "")) not in ("Curse", "Status", "Quest"):
        _emit("apply_power", _map_target_type(raw_tgt, full_low), "shown(Power)", "True", 1)

    return effects


class EERACatalog:
    """Central knowledge & ordered-effect registry for all STS2 entities."""

    def __init__(self, vocab_dir: Path | None = None) -> None:
        if vocab_dir is None:
            import os

            env_dir = os.environ.get("SPIREHOST_VOCAB_DIR")
            host_vocab = Path("/home/antigravity/spire_host_linux/release/vocab")
            if env_dir and Path(env_dir).is_dir():
                vocab_dir = Path(env_dir)
            elif host_vocab.is_dir():
                vocab_dir = host_vocab
            else:
                repo_root = Path(__file__).resolve().parents[1]
                vocab_dir = repo_root / "learning" / "github_projects" / "spire-advisor" / "vocab"
        self.vocab_dir = vocab_dir
        self.vocab_raw = json.loads((vocab_dir / "vocab.json").read_text())
        self.catalog_raw = json.loads((vocab_dir / "catalog.json").read_text())
        self._cat_entries: dict[str, list[str]] = {
            cat_name: list(info.get("entries", []))
            for cat_name, info in self.vocab_raw.get("categories", {}).items()
        }

        # Build unified (kind, identity_name) -> int_id table (0 = PAD, 1 = UNK)
        self.identity_to_id: dict[tuple[str, str], int] = {
            ("<PAD>", "<PAD>"): 0,
            ("<UNK>", "<UNK>"): 1,
        }
        self._register_vocab_identities()

        # Precompute ordered Effect lists, static attributes, and universal mechanic synergy tags
        self._card_effects: dict[tuple[str, int], list[Effect]] = {}
        self._card_static_attrs: dict[tuple[str, int], dict[str, Any]] = {}
        self._card_mech_profiles: dict[tuple[str, int], CardMechanicProfile] = {}
        self._relic_effects: dict[str, list[Effect]] = {}
        self._relic_mech_tags: dict[str, frozenset[str]] = {}
        self._potion_effects: dict[str, list[Effect]] = {}
        self._potion_static_attrs: dict[str, dict[str, Any]] = {}
        self._power_effects: dict[str, list[Effect]] = {}
        self._default_card_profile = CardMechanicProfile(
            card_type="Skill",
            rarity="Common",
            base_cost=1,
            costs_x=False,
            is_basic_filler=False,
            is_curse_or_status=False,
            is_waste=False,
            is_attack=False,
            is_skill=True,
            is_power=False,
            is_block=False,
            is_aoe=False,
            is_draw=False,
            is_energy=False,
            is_scaling=False,
            is_exhaust_engine=False,
            is_team_support=False,
            mech_tags=frozenset(),
        )
        self._precompute_catalog()

    def vocab_entry(self, category: str, idx: int) -> str:
        entries = self._cat_entries.get(category)
        if entries and 0 <= idx < len(entries):
            return entries[idx]
        return "<UNK>"

    def vocab_id(self, category: str, name: str) -> int:
        entries = self._cat_entries.get(category, [])
        try:
            return entries.index(name)
        except ValueError:
            return 1

    def _add_identity(self, kind: str, name: str) -> int:
        key = (kind, name.upper())
        if key not in self.identity_to_id:
            self.identity_to_id[key] = len(self.identity_to_id)
        return self.identity_to_id[key]

    def _register_vocab_identities(self) -> None:
        cats = self.vocab_raw.get("categories", {})
        mapping = [
            ("player", "character"),
            ("card", "card"),
            ("monster", "monster"),
            ("pet", "monster"),
            ("relic", "relic"),
            ("potion", "potion"),
            ("orb", "orb"),
            ("arrow", "enum:ArrowStatus"),
            ("power", "power"),
            ("intent", "enum:IntentType"),
            ("parameter", "var_name"),
            ("map_node", "enum:MapPointType"),
            ("map_node", "enum:RoomType"),
            ("shop_item", "shop_section"),
            ("option", "event"),
            ("option", "event_option_key"),
            ("option", "rest_option"),
            ("option", "enum:RewardType"),
            ("option", "card_reward_alt"),
            ("option", "confirm_key"),
            ("option", "encounter"),
            ("cell", "enum:CrystalSphereItemType"),
            ("run_context", "encounter"),
            ("run_context", "act"),
        ]
        for kind, vcat in mapping:
            entries = cats.get(vcat, {}).get("entries", [])
            for name in entries:
                if name not in ("<PAD>", "<UNK>"):
                    self._add_identity(kind, name)

        # Standard structural identities for map_node, intent, parameter, shop_item, option
        for rtype in ("MONSTER", "ELITE", "BOSS", "REST_SITE", "REST", "SHOP", "TREASURE", "EVENT", "UNKNOWN", "START"):
            self._add_identity("map_node", rtype)
        for itype in ("ATTACK", "MULTI_ATTACK", "DEFEND", "BUFF", "DEBUFF", "HEAL", "UNKNOWN", "SLEEP", "STUN", "SUMMON"):
            self._add_identity("intent", itype)
        for ptype in ("DAMAGE_PREVIEW", "BLOCK_PREVIEW", "HEAL_PREVIEW", "INCOMING_DAMAGE"):
            self._add_identity("parameter", ptype)
        for stype in ("SHOP_CARD", "SHOP_RELIC", "SHOP_POTION", "SHOP_REMOVE"):
            self._add_identity("shop_item", stype)
        for otype in ("END_TURN", "SKIP_REWARD", "LEAVE_SHOP", "HEAL", "SMITH", "MEND", "CONFIRM", "OPTION"):
            self._add_identity("option", otype)
        self._add_identity("run_context", "RUN_STATE")

    @property
    def num_identities(self) -> int:
        return len(self.identity_to_id) + 128  # headroom for dynamic identities

    def get_identity_id(self, kind: str, name: str) -> int:
        return self.identity_to_id.get((kind, name.upper()), 1)

    @staticmethod
    def _extract_mechanic_tags(
        name_upper: str,
        spec: dict[str, Any],
        effects: list[Effect],
        *,
        is_card: bool,
    ) -> frozenset[str]:
        """Extract universal catalog-driven mechanic tags (zero hardcoded card names)."""
        tags: set[str] = set()
        text_low = _clean_text(str(spec.get("text") or "")).lower()
        kw_low = {str(kw).lower() for kw in (spec.get("keywords") or [])}
        parts = set(name_upper.split("_"))
        ctype = str(spec.get("type", ""))
        raw_cost = int(spec.get("energy_cost", 1)) if spec.get("energy_cost") is not None else 1
        costs_x = bool(spec.get("costs_x"))

        spec_tags = {str(t) for t in (spec.get("tags") or ())}
        ops = {e.operation for e in effects}
        trigs = {e.trigger for e in effects}
        conds = {e.condition for e in effects}

        if ("exhaust_cards" in ops) or ("on_exhaust" in trigs) or ("exhaust" in kw_low) or ((not is_card) and "exhaust" in text_low):
            tags.add("exhaust")
        if ("apply_strength" in ops) or any(e.repeat >= 2 or e.repeat == -1 for e in effects) or ((not is_card) and "strength" in text_low):
            tags.add("strength_multihit")
        if ("lose_hp" in ops) or ("lose hp" in text_low):
            tags.add("self_hp_loss")
        if ("on_block" in trigs) or ("apply_dexterity" in ops) or ("retain_cards" in ops and "block" in text_low) or ((not is_card) and "dexterity" in text_low):
            tags.add("block_slam")
        if ("apply_poison" in ops) or ("poison" in text_low):
            tags.add("poison")
        if ("create_shiv" in ops) or ("shiv" in text_low) or (is_card and not costs_x and raw_cost == 0 and ctype == "Attack"):
            tags.add("shiv_zero_cost")
        if ("discard_cards" in ops) or ("on_discard" in trigs) or ("on_shuffle" in trigs) or ("sly" in kw_low) or ((not is_card) and "discard" in text_low):
            tags.add("discard_draw")

        # Keep legacy coarse tag for 100% Step-0 weight compatibility, plus split Producer / Consumer / Payoff sub-tags
        is_shoot = ("Shoot" in spec_tags) or ("shoot_attack" in ops)
        is_arrow_gen = (
            ("gain_arrow" in ops)
            or ("additional arrow" in text_low)
            or ("return" in text_low and "arrow" in text_low)
            or ("regain" in text_low and "arrow" in text_low)
        )
        is_arrow_payoff = (
            bool(ops & {"apply_aim", "apply_quietus", "dislodge"})
            or bool(trigs & {"on_shoot", "on_impale", "on_dislodge"})
            or ("target_impaled" in conds)
            or ("impaled" in text_low)
        )
        if is_shoot or is_arrow_gen or is_arrow_payoff or ("has_arrow" in conds) or ("arrow" in text_low):
            tags.add("arrow_impale")
        if is_shoot:
            tags.add("arrow_shoot")
        if is_arrow_gen:
            tags.add("arrow_gen")
        if is_arrow_payoff:
            tags.add("arrow_aim_payoff")
        if ("apply_stretch" in ops) or ("stretch" in text_low):
            tags.add("stretch_gen")

        orb_ev = str(spec.get("orb_evoke_type", "None"))
        if (orb_ev not in ("", "None")) or bool(ops & {"channel_orb", "evoke_orb", "gain_orb_slots", "apply_focus"}) or ("on_channel" in trigs) or ("focus" in text_low):
            tags.add("orb_focus")
        star_cost = int(spec.get("star_cost", -1)) if spec.get("star_cost") is not None else -1
        if star_cost >= 0 or bool(spec.get("star_x")) or ("gain_stars" in ops) or bool(re.search(r"\bstars?\b", text_low)):
            tags.add("stars")
        if bool(spec.get("adds_pet") or spec.get("spawns_pets")) or ("summon" in ops) or ("on_summon" in trigs) or ("osty" in text_low) or ("summon" in text_low and "sovereign blade" not in text_low):
            tags.add("summon_pet")
        if bool(ops & {"apply_doom", "execute_kill"}) or ("doom" in text_low):
            tags.add("doom")
        if ("soul" in text_low) or ("forge" in text_low) or ("sovereign blade" in text_low):
            tags.add("soul_forge")

        is_wah = ("Wah" in spec_tags) or ("WAH" in parts)
        is_cho = ("Cho" in spec_tags) or ("CHO" in parts)
        is_ki = ("Ki" in spec_tags) or ("KI" in parts)
        is_mel_payoff = ("on_melody" in trigs) or bool(conds & {"has_melody", "all_melodies"}) or ("melody" in text_low and not (is_wah or is_cho or is_ki))
        if is_wah or is_cho or is_ki or is_mel_payoff or ("melody" in text_low):
            tags.add("melody")
        if is_wah:
            tags.add("melody_note_wah")
        if is_cho:
            tags.add("melody_note_cho")
        if is_ki:
            tags.add("melody_note_ki")
        if is_mel_payoff:
            tags.add("melody_payoff")

        is_sad_gen = "create_sadness" in ops
        is_sad_payoff = ("on_sadness" in trigs) or ("has_sadness" in conds) or ("sadness" in text_low and not is_sad_gen)
        if bool(ops & {"create_sadness", "create_joy", "create_tarot"}) or is_sad_payoff or ("sadness" in text_low) or ("tarot" in text_low):
            tags.add("sadness_joy_tarot")
        if is_sad_gen:
            tags.add("sadness_gen")
        if is_sad_payoff:
            tags.add("sadness_payoff")

        if ctype == "Power" or ("power card" in text_low) or ("whenever you play a power" in text_low):
            tags.add("power_matter")
        if bool(ops & {"apply_vulnerable", "apply_weak"}):
            tags.add("vuln_weak")
        if ("apply_weak" in ops) or ("intangible" in text_low) or ("plating" in text_low) or (("loses " in text_low or "lose " in text_low) and "strength" in text_low and ("enemy" in text_low or "enemies" in text_low)):
            tags.add("boss_mitigation")
        if ("retain" in kw_low) or ("retain_cards" in ops):
            tags.add("retain")
        return frozenset(tags)

    @classmethod
    def _build_card_profile(cls, cname: str, spec: dict[str, Any], effects: list[Effect]) -> CardMechanicProfile:
        ctype = str(spec.get("type", "Skill"))
        rarity = str(spec.get("rarity", "Common"))
        costs_x = bool(spec.get("costs_x"))
        raw_cost = int(spec.get("energy_cost", 1)) if spec.get("energy_cost") is not None else 1
        base_cost = max(0, raw_cost) if (not costs_x and raw_cost >= 0) else 1

        is_basic = bool(spec.get("is_basic_strike_or_defend"))
        is_curse_status = ctype in ("Curse", "Status") or rarity in ("Curse", "Status")
        is_waste = is_basic or is_curse_status
        is_attack = ctype == "Attack"
        is_skill = ctype == "Skill"
        is_power = ctype == "Power"

        ops = {e.operation for e in effects}
        trigs = {e.trigger for e in effects}
        is_block = bool(spec.get("gains_block")) or ("gain_block" in ops)
        is_aoe = (str(spec.get("target_type", "")) == "AllEnemies") or any(
            e.target == "all_enemies"
            and e.operation in ("attack", "shoot_attack", "apply_poison", "apply_doom", "apply_vulnerable", "apply_weak")
            for e in effects
        )
        is_draw = "draw_cards" in ops
        is_energy = bool(ops & {"gain_energy", "gain_stars", "play_card_free"})
        is_scaling = is_power or any(
            e.operation
            in (
                "apply_strength",
                "apply_dexterity",
                "apply_focus",
                "apply_aim",
                "apply_poison",
                "apply_doom",
                "gain_orb_slots",
                "channel_orb",
                "summon",
                "gain_arrow",
            )
            or e.duration in ("combat", "permanent")
            for e in effects
        )
        is_exhaust_engine = ("exhaust_cards" in ops) or ("on_exhaust" in trigs)
        is_team_support = any(e.target in ("ally", "all_allies") for e in effects)
        mtags = cls._extract_mechanic_tags(cname, spec, effects, is_card=True)
        return CardMechanicProfile(
            card_type=ctype,
            rarity=rarity,
            base_cost=base_cost,
            costs_x=costs_x,
            is_basic_filler=is_basic,
            is_curse_or_status=is_curse_status,
            is_waste=is_waste,
            is_attack=is_attack,
            is_skill=is_skill,
            is_power=is_power,
            is_block=is_block,
            is_aoe=is_aoe,
            is_draw=is_draw,
            is_energy=is_energy,
            is_scaling=is_scaling,
            is_exhaust_engine=is_exhaust_engine,
            is_team_support=is_team_support,
            mech_tags=mtags,
        )

    def _precompute_catalog(self) -> None:
        v_cats = self.vocab_raw["categories"]
        c_cats = self.catalog_raw["categories"]

        # Cards (level 0 and level 1)
        card_names = v_cats["card"]["entries"]
        for k, val in c_cats.get("card", {}).items():
            cname = card_names[int(k)].upper()
            levels = val if isinstance(val, list) else [val]
            for lv_idx, spec in enumerate(levels):
                effs = _parse_effects_from_spec(spec, default_trigger="play")
                prof = self._build_card_profile(cname, spec, effs)
                self._card_effects[(cname, lv_idx)] = effs
                self._card_mech_profiles[(cname, lv_idx)] = prof
                s_attrs: dict[str, Any] = {
                    "card_type": str(spec.get("type", "Skill")),
                    "rarity": str(spec.get("rarity", "Common")),
                    "pool": str(spec.get("pool", "UNKNOWN")),
                    "target_type": str(spec.get("target_type", "Self")),
                }
                if spec.get("costs_x"):
                    s_attrs["costs_x"] = True
                for kw in spec.get("keywords", []):
                    s_attrs[f"kw_{str(kw).lower()}"] = True
                for vname, vinfo in (spec.get("vars") or {}).items():
                    if isinstance(vinfo, dict) and "base" in vinfo:
                        s_attrs[f"var_{vname.lower()}"] = float(vinfo["base"])
                # Exact catalog-driven tags for Fool Shoot / Melody / Payoff mechanics
                spec_tags = {str(t) for t in (spec.get("tags") or ())}
                parts = cname.split("_")
                if "WAH" in parts or "Wah" in spec_tags:
                    s_attrs["melody_wah"] = True
                if "CHO" in parts or "Cho" in spec_tags:
                    s_attrs["melody_cho"] = True
                if "KI" in parts or "Ki" in spec_tags:
                    s_attrs["melody_ki"] = True
                if "Shoot" in spec_tags:
                    s_attrs["tag_shoot"] = True
                if "arrow_gen" in prof.mech_tags:
                    s_attrs["role_arrow_gen"] = True
                if "arrow_aim_payoff" in prof.mech_tags:
                    s_attrs["role_arrow_payoff"] = True
                if "boss_mitigation" in prof.mech_tags:
                    s_attrs["role_boss_mitig"] = True
                self._card_static_attrs[(cname, lv_idx)] = s_attrs

        # Relics
        relic_names = v_cats["relic"]["entries"]
        for k, val in c_cats.get("relic", {}).items():
            rname = relic_names[int(k)].upper()
            spec = val[0] if isinstance(val, list) else val
            reff = _parse_effects_from_spec(spec, default_trigger="passive")
            self._relic_effects[rname] = reff
            self._relic_mech_tags[rname] = self._extract_mechanic_tags(rname, spec, reff, is_card=False)

        # Potions (NOTE: per EERA 4.2, potions keep generic attributes while ordered effect template may be empty or optional)
        potion_names = v_cats["potion"]["entries"]
        for k, val in c_cats.get("potion", {}).items():
            pname = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", potion_names[int(k)]).upper()
            raw_pname = potion_names[int(k)].upper()
            spec = val[0] if isinstance(val, list) else val
            p_attrs: dict[str, Any] = {
                "rarity": str(spec.get("rarity", "Common")),
                "target_type": str(spec.get("target_type", "Self")),
            }
            for vname, vinfo in (spec.get("vars") or {}).items():
                if isinstance(vinfo, dict) and "base" in vinfo:
                    p_attrs[f"var_{vname.lower()}"] = float(vinfo["base"])
            self._potion_static_attrs[pname] = p_attrs
            self._potion_static_attrs[raw_pname] = p_attrs
            # Keep empty default ordered template for potions per EERA Section 4.2
            self._potion_effects[pname] = []
            self._potion_effects[raw_pname] = []

        # Powers
        power_names = v_cats["power"]["entries"]
        for k, val in c_cats.get("power", {}).items():
            pw_name = power_names[int(k)].upper()
            spec = val[0] if isinstance(val, list) else val
            self._power_effects[pw_name] = _parse_effects_from_spec(spec, default_trigger="passive")
            short_name = pw_name.removesuffix("_POWER")
            if short_name not in self._power_effects:
                self._power_effects[short_name] = self._power_effects[pw_name]

    def card_effects(self, card_name: str, upgraded: bool = False) -> list[Effect]:
        key = (card_name.upper(), 1 if upgraded else 0)
        if key in self._card_effects:
            return self._card_effects[key]
        return self._card_effects.get((card_name.upper(), 0), [])

    def card_static_attrs(self, card_name: str, upgraded: bool = False) -> dict[str, Any]:
        key = (card_name.upper(), 1 if upgraded else 0)
        if key in self._card_static_attrs:
            return dict(self._card_static_attrs[key])
        return dict(self._card_static_attrs.get((card_name.upper(), 0), {}))

    def card_mechanic_profile(self, card_name: str, upgraded: bool = False) -> CardMechanicProfile:
        key = (card_name.upper(), 1 if upgraded else 0)
        if key in self._card_mech_profiles:
            return self._card_mech_profiles[key]
        return self._card_mech_profiles.get((card_name.upper(), 0), self._default_card_profile)

    def relic_effects(self, relic_name: str) -> list[Effect]:
        clean = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", relic_name).upper()
        return self._relic_effects.get(clean, self._relic_effects.get(relic_name.upper(), []))

    def relic_mechanic_tags(self, relic_name: str) -> frozenset[str]:
        clean = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", relic_name).upper()
        return self._relic_mech_tags.get(clean, self._relic_mech_tags.get(relic_name.upper(), frozenset()))

    def potion_static_attrs(self, potion_name: str) -> dict[str, Any]:
        clean = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", potion_name).upper()
        return dict(self._potion_static_attrs.get(clean, self._potion_static_attrs.get(potion_name.upper(), {})))

    def potion_effects(self, potion_name: str) -> list[Effect]:
        return []

    def power_effects(self, power_name: str) -> list[Effect]:
        return self._power_effects.get(power_name.upper(), [])


@lru_cache(maxsize=1)
def get_default_eera_catalog() -> EERACatalog:
    return EERACatalog()
