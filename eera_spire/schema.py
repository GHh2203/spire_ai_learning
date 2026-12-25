"""Core EERA (Entity · Effect · Relation · Action) data structures and invariant checks.

Implements the specification in ``idea/EERA.md`` Sections 3, 4, 6, and 7 for both
real headless ``SpireHost`` (1-4P, all 6 characters) and Python simulation fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


RELATIONS: tuple[str, ...] = (
    "owner",
    "attached_to",
    "of",
    "for",
    "ref",
    "route",
)
REL_TO_ID: dict[str, int] = {r: i for i, r in enumerate(RELATIONS)}

ENTITY_KINDS: tuple[str, ...] = (
    "player",
    "card",
    "monster",
    "pet",
    "relic",
    "potion",
    "orb",
    "arrow",
    "power",
    "intent",
    "parameter",
    "map_node",
    "shop_item",
    "option",
    "cell",
    "run_context",
)
KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ENTITY_KINDS)}

VERBS: tuple[str, ...] = (
    # Real SpireHost wire protocol verbs (spire.schema.Verb 1..15)
    "END_TURN",
    "UNDO_END_TURN",
    "PLAY_CARD",
    "USE_POTION",
    "DISCARD_POTION",
    "TRAVEL",
    "SELECT_CARD",
    "CONFIRM_SELECTION",
    "CANCEL",
    "SKIP",
    "CHOOSE_OPTION",
    "PICK_OFFER_CARD",
    "PROCEED",
    "OPEN_CHEST",
    "CRYSTAL_CLICK",
    # Simulator / legacy aliases
    "PICK_CARD",
    "SKIP_REWARD",
    "REROLL_REWARD",
    "BUY_ITEM",
    "REMOVE_CARD",
    "LEAVE_SHOP",
    "REST_HEAL",
    "REST_SMITH",
    "REST_MEND",
    "REST_OTHER",
    "CHOOSE_EVENT",
    "PICK_BOSS_RELIC",
    "CHOOSE_CARD",
    "CONFIRM_CHOICE",
)
VERB_TO_ID: dict[str, int] = {v: i for i, v in enumerate(VERBS)}

DECISION_TYPES: tuple[str, ...] = (
    "MAP",
    "COMBAT",
    "CARD_SELECT",
    "REWARD",
    "CARD_REWARD",
    "EVENT",
    "SHOP",
    "REST",
    "REST_SITE",
    "TREASURE",
    "CONFIRM",
    "BUNDLE",
    "CRYSTAL",
    "BOSS_RELIC",
)
MACRO_DECISIONS: frozenset[str] = frozenset({
    "MAP",
    "REWARD",
    "CARD_REWARD",
    "EVENT",
    "SHOP",
    "REST",
    "REST_SITE",
    "TREASURE",
    "BUNDLE",
    "BOSS_RELIC",
})


@dataclass(slots=True)
class Effect:
    """Single ordered effect clause belonging to an Entity (EERA Section 3)."""

    trigger: str
    operation: str
    target: str
    value: str = "none"
    condition: str = "True"
    repeat: int = 1
    duration: str = "event"
    sequence: int = 0


@dataclass(slots=True)
class Entity:
    """A concrete object instance in the current frame (EERA Section 3)."""

    kind: str
    identity: str
    attributes: dict[str, float | int | str | bool] = field(default_factory=dict)
    effects: list[Effect] = field(default_factory=list)
    links: list[tuple[str, int]] = field(default_factory=list)
    coverage: str = "full"
    # Group routing metadata: 0..3 for player seats, -1 for public/shared board
    owner_group: int = -1
    # True ONLY for target-specific preview parameter entities held out of shared trunk
    is_target_preview: bool = False
    # Optional V6.0 continuous side-adapter vector (18-dim; ignored when enable_v6_adapters=False)
    v6_vec: tuple[float, ...] | None = None


@dataclass(slots=True)
class Action:
    """A single legal action row in engine order (EERA Section 3)."""

    row: int
    verb: str
    actor: int
    source: int | None = None
    target: int | None = None
    previews: list[int] = field(default_factory=list)
    flags: int = 0
    aux: int = 0
    # Optional simulator execution payload (never fed to the neural network)
    engine_action: dict[str, Any] | None = None


@dataclass(slots=True)
class Observation:
    """Complete single-step EERA observation (EERA Section 3)."""

    step: int
    decision: str
    ego: int
    entities: list[Entity]
    identities: dict[int, str]
    actions: list[Action]
    n_players: int = 1
    in_combat: bool = False


def validate_bindings(obs: Observation) -> None:
    """Verify all entity, relation, preview, and action bindings (EERA Section 7)."""
    n_ent = len(obs.entities)
    if n_ent == 0:
        raise ValueError("Observation has empty entities list")
    if not (0 <= obs.ego < n_ent):
        raise ValueError(f"Invalid ego index {obs.ego} for {n_ent} entities")
    if obs.entities[obs.ego].kind != "player":
        raise ValueError(f"Ego entity #{obs.ego} must be kind='player', got {obs.entities[obs.ego].kind!r}")

    for idx, ent in enumerate(obs.entities):
        if ent.kind not in KIND_TO_ID:
            raise ValueError(f"Entity #{idx} has unknown kind {ent.kind!r}")
        for rel_name, dst in ent.links:
            if rel_name not in REL_TO_ID:
                raise ValueError(f"Entity #{idx} has unknown relation {rel_name!r}")
            if not (0 <= dst < n_ent):
                raise ValueError(f"Entity #{idx} relation {rel_name!r} points out of bounds to {dst}/{n_ent}")
        if ent.is_target_preview:
            if ent.kind != "parameter":
                raise ValueError(f"Target preview #{idx} must have kind='parameter'")
            rel_names = {r for r, _ in ent.links}
            if "of" not in rel_names or "for" not in rel_names:
                raise ValueError(f"Target preview parameter #{idx} missing 'of' or 'for' relation: {ent.links}")

    if not obs.actions:
        raise ValueError("Observation must have at least 1 legal action")

    for act_i, act in enumerate(obs.actions):
        if act.verb not in VERB_TO_ID:
            raise ValueError(f"Action #{act_i} has unknown verb {act.verb!r}")
        if not (0 <= act.actor < n_ent) or obs.entities[act.actor].kind != "player":
            raise ValueError(f"Action #{act_i} actor={act.actor} must index a player entity")
        if act.source is not None and not (0 <= act.source < n_ent):
            raise ValueError(f"Action #{act_i} source={act.source} out of bounds")
        if act.target is not None and not (0 <= act.target < n_ent):
            raise ValueError(f"Action #{act_i} target={act.target} out of bounds")
        for p_idx in act.previews:
            if not (0 <= p_idx < n_ent):
                raise ValueError(f"Action #{act_i} preview={p_idx} out of bounds")
            if obs.entities[p_idx].kind != "parameter":
                raise ValueError(f"Action #{act_i} preview #{p_idx} is not a parameter entity")
