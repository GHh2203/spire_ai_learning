"""Real SpireHost binary Frame -> EERA Observation builder.

Translates unmodified STS2 headless ``SpireHost`` frames (1-4P, all 6 characters,
Calc4 + PubV2 + StructRef + Forecast trailers) directly into ``eera_spire.schema.Observation``
following ``idea/EERA.md`` Sections 3-7:

  1. Strict public visibility: never reads ``frame.hdraw`` or ``G_TERMINAL_ONLY``.
  2. Missing vs known-zero separation: ``-1`` wire sentinels are omitted rather than zeroed.
  3. Instance vs multiset separation: hand/offer/known-pos cards keep distinct instance slots,
     while unordered draw/discard/exhaust/deck piles stay count-merged multisets.
  4. Target-preview holdout: ``VARS`` rows with ``TARGET_ROW >= 0`` become ``parameter``
     entities with ``is_target_preview=True`` and ``links=[('of', src), ('for', tgt)]``,
     bound to matching legal ``Action.previews``; non-targeted ``VARS`` rows keep
     ``is_target_preview=False`` so general item parameters (e.g. Fire Potion Damage=20)
     propagate into their owner during Stage 1-2.
  5. Cross-phase map topology: preserves ``MAP_NODES`` + ``MAP_EDGES`` (``route`` links) +
     exact ``ROUTE`` DAG lookahead stats + Act Boss identity across all macro screens
     (``MAP``, ``EVENT``, ``CARD_REWARD``, ``REWARD``, ``SHOP``, ``REST``, ``TREASURE``,
     ``BUNDLE``, and non-combat ``CARD_SELECT``).
"""

from __future__ import annotations

import hashlib
import os
import secrets
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Ensure SpireHost wire-protocol package is importable
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SPIRENET_PY = _REPO_ROOT / "training_project" / "spirenet" / "py"
if str(_SPIRENET_PY) not in sys.path and _SPIRENET_PY.is_dir():
    sys.path.insert(0, str(_SPIRENET_PY))

from spire.host import HostConfig, HostProcess
from spire.proto import Frame, ResetCmd
from spire.schema import (
    GLOBAL_OFFSET,
    MULTISET_ZONES,
    ActionCol,
    ArrowCol,
    Calc6HandFlag,
    CardCol,
    CardSelectSub,
    CardXCalcCol,
    CardXCalcFlag,
    CellCol,
    CostFlag,
    CreatureCol,
    CreatureKind,
    FoeCalc5Col,
    FoeCalc5Flag,
    FoeCalc6Col,
    FoeCalc6Flag,
    FoeCol,
    FoeFlag,
    ForecastCol,
    G,
    HandFlag,
    IntentCol,
    ItemZone,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    OptionCol,
    OptionFlag,
    OptionKind,
    OrbCol,
    PotCalcCol,
    PotCalcFlag,
    PotionCol,
    PotionFlag,
    PowerCol,
    PubCardRowExtraCol,
    PubCardRowExtraFlag,
    PubFoePassiveCol,
    PubFoePassiveFlag,
    PubMapNodeOddsCol,
    PubRunCol,
    RefCategory,
    RefCol,
    RelicCol,
    RelicFlag,
    RouteCol,
    SeatCol,
    StructRefCol,
    StructRefRole,
    Table,
    TurnCalc6Col,
    TurnCalc6Flag,
    TurnCol,
    TurnFlag,
    VarCol,
    VarFlag,
    Verb,
    Zone,
    reset_flags_for,
)

from eera_spire.effect_catalog import EERACatalog, get_default_eera_catalog
from eera_spire.schema import Action, Entity, Observation, validate_bindings


PLAYABLE_CHARACTERS: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "REGENT",
    "NECROBINDER",
    "FOOL",
)

SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
SEED_LEN = 12
_SEED_INDEX = {c: i for i, c in enumerate(SEED_ALPHABET)}

_KIND_NAMES: dict[int, str] = {int(k): k.name for k in Kind}
_VERB_NAMES: dict[int, str] = {int(v): v.name for v in Verb if int(v) > 0}
_ZONE_NAMES: dict[int, str] = {int(z): z.name for z in Zone}
_MAP_STATE_NAMES: dict[int, str] = {int(s): s.name for s in MapNodeState}

_OPTION_KEY_CAT: dict[int, str] = {
    int(OptionKind.EVENT_OPTION): "event_option_key",
    int(OptionKind.REST_OPTION): "rest_option",
    int(OptionKind.REWARD_ITEM): "enum:RewardType",
    int(OptionKind.SHOP_ENTRY): "shop_section",
    int(OptionKind.CARD_REWARD_ALT): "card_reward_alt",
    int(OptionKind.CONFIRM_CHOICE): "confirm_key",
}

_REF_CAT_VOCAB: dict[int, str] = {
    int(RefCategory.CARD): "card",
    int(RefCategory.RELIC): "relic",
    int(RefCategory.POTION): "potion",
    int(RefCategory.POWER): "power",
    int(RefCategory.ENCHANTMENT): "enchantment",
    int(RefCategory.AFFLICTION): "affliction",
    int(RefCategory.ORB): "orb",
    int(RefCategory.MONSTER): "monster",
    int(RefCategory.EVENT): "event",
}


def canonical_seed(seed: str) -> str:
    return seed.upper().replace("O", "0").replace("I", "1").strip()


def random_seed_str(rng: np.random.Generator | None = None) -> str:
    if rng is None:
        return "".join(secrets.choice(SEED_ALPHABET) for _ in range(SEED_LEN))
    return "".join(SEED_ALPHABET[int(i)] for i in rng.integers(0, len(SEED_ALPHABET), SEED_LEN))


def seed_to_wire(seed: str | int | None) -> int | None:
    if seed is None:
        return None
    if isinstance(seed, (int, np.integer)):
        return int(seed)
    s = canonical_seed(str(seed))
    if len(s) != SEED_LEN or any(c not in _SEED_INDEX for c in s):
        raise ValueError(f"Invalid 12-char STS2 seed: {seed!r}")
    val = 0
    base = len(SEED_ALPHABET)
    for ch in s:
        val = val * base + _SEED_INDEX[ch]
    return val


def _hypergeom_at_least_one(total_n: int, matching_m: int, draw_k: int) -> float:
    """Exact probability of drawing >= 1 matching card in ``draw_k`` draws without replacement from ``total_n``."""
    if draw_k <= 0 or matching_m <= 0 or total_n <= 0:
        return 0.0
    if draw_k >= total_n or matching_m >= total_n or (total_n - matching_m) < draw_k:
        return 1.0
    prob_zero = 1.0
    rem_non_match = total_n - matching_m
    for i in range(draw_k):
        prob_zero *= float(rem_non_match - i) / float(total_n - i)
    return float(max(0.0, min(1.0, 1.0 - prob_zero)))


def extract_v6_step_history_vec(
    obs: Observation,
    chosen_act_idx: int,
    total_floor: int = 0,
) -> np.ndarray:
    """Build 12-dim float32 episodic history step summary for V6.0 8-step GRU side-adapter."""
    vec = np.zeros(12, dtype=np.float32)
    vec[0] = 1.0  # valid history step marker
    vec[1] = 1.0 if obs.in_combat else 0.0
    vec[2] = float(min(1.0, max(0.0, float(total_floor) / 52.0)))

    if 0 <= obs.ego < len(obs.entities):
        ego_attrs = obs.entities[obs.ego].attributes
        hp_r = ego_attrs.get("hp_ratio")
        if isinstance(hp_r, (int, float)) and not isinstance(hp_r, bool):
            vec[3] = float(min(1.5, max(0.0, float(hp_r))))
        if obs.in_combat:
            erg = ego_attrs.get("energy", 0.0)
            if isinstance(erg, (int, float)) and not isinstance(erg, bool):
                vec[4] = float(min(2.0, max(0.0, float(erg) / 3.0)))
        else:
            gold = ego_attrs.get("gold", 0.0)
            if isinstance(gold, (int, float)) and not isinstance(gold, bool):
                vec[4] = float(min(2.0, max(0.0, float(gold) / 300.0)))

    if 0 <= chosen_act_idx < len(obs.actions):
        act = obs.actions[chosen_act_idx]
        vname = act.verb
        if vname == "PLAY_CARD":
            vec[5] = 1.0
        elif vname == "END_TURN":
            vec[6] = 1.0
        elif vname in ("USE_POTION", "DISCARD_POTION"):
            vec[7] = 1.0
        elif vname == "TRAVEL":
            vec[8] = 1.0
        elif vname in ("PICK_OFFER_CARD", "PICK_CARD", "SELECT_CARD", "CHOOSE_CARD"):
            vec[9] = 1.0

        if act.source is not None and 0 <= act.source < len(obs.entities):
            src = obs.entities[act.source]
            skind = src.kind
            if skind == "card":
                ctype = str(src.attributes.get("card_type", ""))
                if ctype == "Attack":
                    vec[10] = 1.0
                elif ctype in ("Skill", "Power"):
                    vec[11] = 1.0
            elif skind == "map_node":
                ident = src.identity.upper()
                if ident in ("ELITE", "MONSTER", "BOSS"):
                    vec[10] = 1.0
                elif ident in ("REST", "REST_SITE", "SHOP", "EVENT", "TREASURE"):
                    vec[11] = 1.0
            elif skind in ("potion", "relic", "shop_item"):
                vec[11] = 1.0
    return vec


def default_host_reset_flags(*, map_in_combat: bool = True) -> int:
    """Standard public reset flags enabling Forecast, Calc3-Calc6, MapInCombat, StructRef, and PubV2 (134216475)."""
    return reset_flags_for(
        forecast=True,
        calc=True,
        map_in_combat=map_in_combat,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
        calc4=True,
        calc5=True,
        calc6=True,
    )


def resolve_host_paths(
    host_dir: str | Path | None = None,
    dotnet_bin: str | Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Locate ``(dotnet_exe, spire_host_dll, game_dir, vocab_dir)`` on devbox or Colab."""
    if host_dir is not None:
        hdir = Path(host_dir)
    elif os.environ.get("SPIREHOST_ROOT"):
        hdir = Path(os.environ["SPIREHOST_ROOT"])
    elif Path("/content/spire_host_linux").is_dir():
        hdir = Path("/content/spire_host_linux")
    else:
        hdir = Path("/home/antigravity/spire_host_linux")

    if dotnet_bin is not None:
        dotnet = Path(dotnet_bin)
    elif os.environ.get("DOTNET9_BIN"):
        dotnet = Path(os.environ["DOTNET9_BIN"])
    elif (Path.home() / ".dotnet9" / "dotnet").is_file():
        dotnet = Path.home() / ".dotnet9" / "dotnet"
    elif Path("/content/.dotnet9/dotnet").exists():
        dotnet = Path("/content/.dotnet9/dotnet")
    else:
        dotnet = Path.home() / ".dotnet9" / "dotnet"

    host_dll = hdir / "release" / "SpireHost.dll"
    game_dir = hdir / "game"
    vocab_dir = hdir / "release" / "vocab"
    return dotnet, host_dll, game_dir, vocab_dir


def make_host_process(
    host_dir: str | Path | None = None,
    dotnet_bin: str | Path | None = None,
    name: str = "host0",
    processor_count: int = 2,
) -> HostProcess:
    """Create a low-memory headless Linux SpireHost subprocess."""
    dotnet, host_dll, game_dir, _ = resolve_host_paths(host_dir, dotnet_bin)
    cfg = HostConfig(
        command=(str(dotnet), str(host_dll), "--serve"),
        env={
            "LD_PRELOAD": "",
            "DOTNET_ROLL_FORWARD": "Major",
            "SPIREHOST_GAME_DIR": str(game_dir),
            "DOTNET_TC_QuickJit": "0",
            "DOTNET_GCConserveMemory": "9",
            "DOTNET_EnableDiagnostics": "0",
            "DOTNET_PROCESSOR_COUNT": str(processor_count),
        },
        start_timeout=180.0,
        reset_timeout=60.0,
        step_timeout=30.0,
        name=name,
        transport="stdio",
    )
    return HostProcess(cfg)


def character_ids(names: Sequence[str], catalog: EERACatalog | None = None) -> tuple[int, ...]:
    cat = catalog or get_default_eera_catalog()
    out: list[int] = []
    for n in names:
        cid = cat.vocab_id("character", n.upper())
        if cid <= 1:
            raise ValueError(f"Unknown playable character {n!r}")
        out.append(cid)
    return tuple(out)


_COMMIT_SELECT_SUBS = frozenset((int(CardSelectSub.DECK_UPGRADE), int(CardSelectSub.DECK_ENCHANT)))


class ActionCycleGuard:
    """Per-environment room-local guard preventing zero-progress UI/menu loops (EERA 5.3 & 7.5).

    Tracks byte-exact public state hashes (``frame.payload[GLOBAL_OFFSET:]``, excluding volatile
    header counters) within the current ``(episode, act, floor, row, col, room, in_combat, round)``
    scope. Any action that closes a deterministic cycle back to an identical public state is masked
    on subsequent visits to that state, alongside ``UNDO_END_TURN``, ``CANCEL`` on committed
    upgrade/enchant prompts, and ``DISCARD_POTION`` when empty potion slots remain.
    Always leaves at least one legal action unmasked.
    """

    def __init__(self) -> None:
        self.clear()

    def clear(self) -> None:
        self._scope: tuple[int, ...] | None = None
        self._path: list[tuple[bytes, int]] = []
        self._positions: dict[bytes, int] = {}
        self._bans: dict[bytes, set[int]] = {}
        self._last_key: bytes | None = None

    def observe(self, frame: Frame) -> np.ndarray:
        """Return boolean ``allowed_mask`` of shape ``[n_actions]`` (at least one True)."""
        n_act = int(frame.n_actions)
        if n_act <= 1:
            self._last_key = None
            return np.ones(max(1, n_act), dtype=np.bool_)[:n_act]

        g = frame.gvals
        scope = (
            int(frame.episode_id),
            int(g[G.ACT_INDEX]),
            int(g[G.TOTAL_FLOOR]),
            int(g[G.CUR_ROW]),
            int(g[G.CUR_COL]),
            int(g[G.ROOM_TYPE]),
            int(g[G.IN_COMBAT]),
            int(g[G.COMBAT_ROUND]),
        )
        if scope != self._scope:
            self.clear()
            self._scope = scope

        key = hashlib.blake2b(memoryview(frame.payload)[GLOBAL_OFFSET:], digest_size=16).digest()
        self._last_key = key

        if key in self._positions:
            idx = self._positions[key]
            loop_act = self._path[idx][1]
            self._bans.setdefault(key, set()).add(loop_act)
            for old_k, _ in self._path[idx:]:
                self._positions.pop(old_k, None)
            del self._path[idx:]

        banned: set[int] = set(self._bans.get(key, ()))
        acts = frame.table(Table.ACTIONS)
        verbs = acts[:, ActionCol.VERB]

        # 1) Prevent multiplayer END_TURN <-> UNDO_END_TURN ping-pong
        for r in np.flatnonzero(verbs == int(Verb.UNDO_END_TURN)).tolist():
            banned.add(int(r))

        # 2) Prevent REST SMITH -> CANCEL -> REST no-upgrade loops
        if int(g[G.KIND]) == int(Kind.CARD_SELECT) and int(g[G.KIND_SUB]) in _COMMIT_SELECT_SUBS:
            for r in np.flatnonzero(verbs == int(Verb.CANCEL)).tolist():
                banned.add(int(r))

        # 3) Prevent gratuitous DISCARD_POTION when seat still has open potion capacity & no offer potion
        disc_rows = np.flatnonzero(verbs == int(Verb.DISCARD_POTION))
        if disc_rows.size > 0:
            pots = frame.table(Table.POTIONS)
            seats = frame.table(Table.SEATS)
            has_offer = len(pots) > 0 and bool((pots[:, PotionCol.ZONE] == int(ItemZone.OFFER)).any())
            if not has_offer and len(seats) > 0:
                for r in disc_rows.tolist():
                    s_id = int(acts[int(r), ActionCol.SEAT])
                    if 0 <= s_id < len(seats):
                        cap = int(seats[s_id, SeatCol.POTION_SLOTS])
                        owned = int(
                            ((pots[:, PotionCol.ZONE] == int(ItemZone.OWNED)) & (pots[:, PotionCol.SEAT] == s_id)).sum()
                        ) if len(pots) > 0 else 0
                        if owned < cap:
                            banned.add(int(r))

        allowed = np.ones(n_act, dtype=np.bool_)
        if banned:
            valid_bans = [b for b in banned if 0 <= b < n_act]
            if len(valid_bans) < n_act:
                allowed[valid_bans] = False
            else:
                # Never mask all legal actions: keep at least one unmasked
                keep = min(valid_bans)
                for b in valid_bans:
                    if b != keep:
                        allowed[b] = False
        return allowed

    def record(self, chosen_action_idx: int) -> None:
        """Record the chosen action index ``0..n_actions-1`` after ``observe``."""
        if self._last_key is not None:
            self._positions[self._last_key] = len(self._path)
            self._path.append((self._last_key, int(chosen_action_idx)))
            self._last_key = None


def build_eera_from_host_frame(
    frame: Frame,
    catalog: EERACatalog | None = None,
    *,
    validate: bool = True,
) -> Observation:
    """Convert a live SpireHost ``OBS`` ``Frame`` into an EERA ``Observation``."""
    if not frame.is_obs:
        raise ValueError(f"build_eera_from_host_frame requires an OBS frame, got msg_type={frame.msg_type}")

    cat = catalog or get_default_eera_catalog()
    g = frame.gvals
    tables = frame.tables

    kind_code = int(g[G.KIND])
    decision_name = _KIND_NAMES.get(kind_code, "EVENT")
    n_seats = max(1, int(g[G.N_SEATS]))
    acting_seat = int(g[G.ACTING_SEAT])
    in_combat = bool(g[G.IN_COMBAT])
    cur_row = int(g[G.CUR_ROW])

    entities: list[Entity] = []
    identities: dict[int, str] = {}
    table_row_to_ent: dict[tuple[int, int], int] = {}

    def _add_entity(ent: Entity) -> int:
        idx = len(entities)
        entities.append(ent)
        identities[idx] = ent.identity
        return idx

    # Optional trailer tables (never HDRAW)
    turn_tab = frame.calc_table(0) if frame.cc_rows is not None else None
    foe_tab = frame.calc_table(1) if frame.cc_rows is not None else None
    route_tab = frame.calc_table(2) if frame.cc_rows is not None else None
    fc_tab = frame.forecast
    sr_tab = frame.struct_refs
    pub_run = frame.pub_run
    pub_foe = frame.pub_foe_passive
    pub_crex = frame.pub_card_row_extra
    pub_mno = frame.pub_map_node_odds
    pot_calc_tab = getattr(frame, "pot_calc", None)
    card_x_tab = getattr(frame, "card_x_calc", None)
    foe5_tab = getattr(frame, "foe_calc5", None)
    foe6_tab = getattr(frame, "foe_calc6", None)
    turn6_tab = getattr(frame, "turn_calc6", None)

    # Index calc/pub helper rows by their owner row for O(1) attachment
    turn_by_cre: dict[int, Any] = {}
    if turn_tab is not None and turn_tab.shape[0]:
        for row in turn_tab:
            turn_by_cre[int(row[TurnCol.OWNER_ROW])] = row

    turn6_by_cre: dict[int, Any] = {}
    if turn6_tab is not None and turn6_tab.shape[0]:
        for row in turn6_tab:
            turn6_by_cre[int(row[TurnCalc6Col.OWNER_ROW])] = row

    foe_by_cre: dict[int, Any] = {}
    if foe_tab is not None and foe_tab.shape[0]:
        for row in foe_tab:
            foe_by_cre[int(row[FoeCol.OWNER_ROW])] = row

    foe5_by_cre: dict[int, Any] = {}
    if foe5_tab is not None and foe5_tab.shape[0]:
        for row in foe5_tab:
            foe5_by_cre[int(row[FoeCalc5Col.OWNER_ROW])] = row

    foe6_by_cre: dict[int, Any] = {}
    if foe6_tab is not None and foe6_tab.shape[0]:
        for row in foe6_tab:
            foe6_by_cre[int(row[FoeCalc6Col.OWNER_ROW])] = row

    pub_foe_by_cre: dict[int, Any] = {}
    if pub_foe is not None and pub_foe.shape[0]:
        for row in pub_foe:
            pub_foe_by_cre[int(row[PubFoePassiveCol.OWNER_ROW])] = row

    route_by_node: dict[int, Any] = {}
    if route_tab is not None and route_tab.shape[0]:
        for row in route_tab:
            route_by_node[int(row[RouteCol.OWNER_ROW])] = row

    odds_by_node: dict[int, Any] = {}
    if pub_mno is not None and pub_mno.shape[0]:
        for row in pub_mno:
            odds_by_node[int(row[PubMapNodeOddsCol.OWNER_MAP_NODE_ROW])] = row

    crex_by_card: dict[int, Any] = {}
    if pub_crex is not None and pub_crex.shape[0]:
        for row in pub_crex:
            crex_by_card[int(row[PubCardRowExtraCol.OWNER_CARD_ROW])] = row

    card_x_by_card: dict[int, Any] = {}
    if card_x_tab is not None and card_x_tab.shape[0]:
        for row in card_x_tab:
            card_x_by_card[int(row[CardXCalcCol.OWNER_CARD_ROW])] = row

    pot_calc_by_pot: dict[int, Any] = {}
    if pot_calc_tab is not None and pot_calc_tab.shape[0]:
        for row in pot_calc_tab:
            pot_calc_by_pot[int(row[PotCalcCol.OWNER_POTION_ROW])] = row

    # ------------------------------------------------------------------
    # 1. Players (Table.SEATS, indices 0 .. n_seats - 1)
    # ------------------------------------------------------------------
    seats_tab = tables[Table.SEATS]
    seat_ent_by_seat: dict[int, int] = {}
    for r in range(seats_tab.shape[0]):
        srow = seats_tab[r]
        seat_id = int(srow[SeatCol.SEAT])
        char_id = int(srow[SeatCol.CHARACTER_ID])
        char_name = cat.vocab_entry("character", char_id)
        hp = int(srow[SeatCol.HP])
        max_hp = max(1, int(srow[SeatCol.MAX_HP]))
        melody_bits = int(srow[SeatCol.MELODY_BITS])

        p_attrs: dict[str, float | int | str | bool] = {
            "seat": seat_id,
            "is_acting_seat": (seat_id == acting_seat),
            "alive": bool(srow[SeatCol.ALIVE]),
            "hp": float(hp),
            "max_hp": float(max_hp),
            "hp_ratio": float(max(0, hp)) / float(max_hp),
            "block": float(srow[SeatCol.BLOCK]),
            "gold": float(srow[SeatCol.GOLD]),
            "potion_slots": int(srow[SeatCol.POTION_SLOTS]),
            "energy": float(srow[SeatCol.ENERGY]),
            "max_energy": float(srow[SeatCol.MAX_ENERGY]),
            "stars": float(srow[SeatCol.STARS]),
            "orb_capacity": int(srow[SeatCol.ORB_CAPACITY]),
            "hand_count": int(srow[SeatCol.HAND_COUNT]),
            "draw_count": int(srow[SeatCol.DRAW_COUNT]),
            "discard_count": int(srow[SeatCol.DISCARD_COUNT]),
            "exhaust_count": int(srow[SeatCol.EXHAUST_COUNT]),
            "deck_count": int(srow[SeatCol.DECK_COUNT]),
            "ready_to_end_turn": bool(srow[SeatCol.READY_TO_END_TURN]),
            "turn_number": int(srow[SeatCol.TURN_NUMBER]),
            "arrow_slots": int(srow[SeatCol.ARROW_SLOTS]),
            "arrows_available": int(srow[SeatCol.ARROWS_AVAILABLE]),
            "melody_wah": bool(melody_bits & 1),
            "melody_cho": bool(melody_bits & 2),
            "melody_ki": bool(melody_bits & 4),
            "cards_played_turn": int(srow[SeatCol.CARDS_PLAYED_TURN]),
            "attacks_played_turn": int(srow[SeatCol.ATTACKS_PLAYED_TURN]),
            "skills_played_turn": int(srow[SeatCol.SKILLS_PLAYED_TURN]),
            "powers_played_turn": int(srow[SeatCol.POWERS_PLAYED_TURN]),
            "cards_drawn_turn": int(srow[SeatCol.CARDS_DRAWN_TURN]),
            "energy_spent_turn": int(srow[SeatCol.ENERGY_SPENT_TURN]),
            "stars_gained_turn": int(srow[SeatCol.STARS_GAINED_TURN]),
            "hp_loss_events_combat": int(srow[SeatCol.HP_LOSS_EVENTS_COMBAT]),
        }
        if 0 <= seat_id < 4:
            p_attrs["seat_screen"] = int(g[int(G.SEAT_SCREEN0) + seat_id])
            p_attrs["seat_status"] = int(g[int(G.SEAT_STATUS0) + seat_id])

        cre_row = int(srow[SeatCol.CREATURE_ROW])
        if cre_row >= 0 and cre_row in turn_by_cre:
            trow = turn_by_cre[cre_row]
            tflags = int(trow[TurnCol.FLAGS])
            if int(trow[TurnCol.INCOMING]) >= 0:
                p_attrs["incoming_dmg"] = float(trow[TurnCol.INCOMING])
            p_attrs["end_block"] = float(trow[TurnCol.END_BLOCK])
            p_attrs["end_loss"] = float(trow[TurnCol.END_LOSS])
            p_attrs["hp_loss_now"] = float(trow[TurnCol.HP_LOSS_NOW])
            if int(trow[TurnCol.BLOCK_REACHABLE]) >= 0:
                p_attrs["block_reachable"] = float(trow[TurnCol.BLOCK_REACHABLE])
            if int(trow[TurnCol.HP_LOSS_MIN]) >= 0:
                p_attrs["hp_loss_min"] = float(trow[TurnCol.HP_LOSS_MIN])
            p_attrs["lethal_now"] = bool(tflags & int(TurnFlag.LETHAL_NOW))
            p_attrs["lethal_unavoidable"] = bool(tflags & int(TurnFlag.LETHAL_UNAVOIDABLE))

        if cre_row >= 0 and cre_row in turn6_by_cre:
            t6row = turn6_by_cre[cre_row]
            t6flags = int(t6row[TurnCalc6Col.FLAGS])
            if t6flags & int(TurnCalc6Flag.HAS_CHAINS_OF_BINDING):
                p_attrs["has_chains_of_binding"] = True
                p_attrs["bound_in_hand"] = float(t6row[TurnCalc6Col.BOUND_IN_HAND])
                p_attrs["bound_playable"] = float(t6row[TurnCalc6Col.BOUND_PLAYABLE])
                p_attrs["bound_remaining"] = float(t6row[TurnCalc6Col.BOUND_REMAINING])
                p_attrs["best_bound_block"] = float(t6row[TurnCalc6Col.BEST_BOUND_BLOCK])
                p_attrs["best_bound_dmg"] = float(t6row[TurnCalc6Col.BEST_BOUND_DMG])
                p_attrs["bound_slot_open"] = bool(t6flags & int(TurnCalc6Flag.BOUND_SLOT_OPEN))
                p_attrs["bound_locked_out"] = bool(t6flags & int(TurnCalc6Flag.BOUND_LOCKED_OUT))
            if int(t6row[TurnCalc6Col.ORB_FRONT_KIND]) > 0 or (
                t6flags
                & int(
                    TurnCalc6Flag.ORB_FULL_SLOTS
                    | TurnCalc6Flag.ORB_DARK_LETHAL_NOW
                    | TurnCalc6Flag.ORB_FROST_SAVES_LETHAL
                    | TurnCalc6Flag.ORB_EVOKE_KILLS_ANY_FOE
                )
            ):
                p_attrs["orb_front_kind"] = int(t6row[TurnCalc6Col.ORB_FRONT_KIND])
                p_attrs["orb_front_evoke_val"] = float(t6row[TurnCalc6Col.ORB_FRONT_EVOKE_VAL])
                p_attrs["orb_frost_block_reachable"] = float(t6row[TurnCalc6Col.ORB_NET_FROST_BLOCK_REACHABLE])
                p_attrs["orb_plasma_energy_reachable"] = float(t6row[TurnCalc6Col.ORB_NET_PLASMA_ENERGY_REACHABLE])
                p_attrs["orb_evoke_dmg_best_foe"] = float(t6row[TurnCalc6Col.ORB_EVOKE_DMG_BEST_FOE])
                if int(t6row[TurnCalc6Col.ORB_HP_LOSS_MIN]) >= 0:
                    p_attrs["orb_hp_loss_min"] = float(t6row[TurnCalc6Col.ORB_HP_LOSS_MIN])
                p_attrs["orb_full_slots"] = bool(t6flags & int(TurnCalc6Flag.ORB_FULL_SLOTS))
                p_attrs["orb_dark_lethal_now"] = bool(t6flags & int(TurnCalc6Flag.ORB_DARK_LETHAL_NOW))
                p_attrs["orb_frost_saves_lethal"] = bool(t6flags & int(TurnCalc6Flag.ORB_FROST_SAVES_LETHAL))
                p_attrs["orb_evoke_kills_any_foe"] = bool(t6flags & int(TurnCalc6Flag.ORB_EVOKE_KILLS_ANY_FOE))
            if (
                int(t6row[TurnCalc6Col.SUMMON_OSTY_HP_REACHABLE]) > 0
                or int(t6row[TurnCalc6Col.UNPOWERED_INCOMING_DMG]) > 0
                or (t6flags & int(TurnCalc6Flag.HAS_SUMMON_IN_HAND | TurnCalc6Flag.UNPOWERED_BYPASSES_OSTY))
            ):
                p_attrs["summon_osty_hp_reachable"] = float(t6row[TurnCalc6Col.SUMMON_OSTY_HP_REACHABLE])
                if int(t6row[TurnCalc6Col.SUMMON_HP_LOSS_MIN]) >= 0:
                    p_attrs["summon_hp_loss_min"] = float(t6row[TurnCalc6Col.SUMMON_HP_LOSS_MIN])
                if int(t6row[TurnCalc6Col.UNPOWERED_INCOMING_DMG]) > 0:
                    p_attrs["unpowered_incoming_dmg"] = float(t6row[TurnCalc6Col.UNPOWERED_INCOMING_DMG])
                p_attrs["summon_saves_lethal"] = bool(t6flags & int(TurnCalc6Flag.SUMMON_SAVES_LETHAL))
                p_attrs["summon_reduces_hp_loss"] = bool(t6flags & int(TurnCalc6Flag.SUMMON_REDUCES_HP_LOSS))
                p_attrs["unpowered_bypasses_osty"] = bool(t6flags & int(TurnCalc6Flag.UNPOWERED_BYPASSES_OSTY))
            if int(t6row[TurnCalc6Col.SURROUNDED_FACING]) > 0:
                p_attrs["surrounded_facing"] = int(t6row[TurnCalc6Col.SURROUNDED_FACING])
                p_attrs["face_flip_incoming_delta"] = float(t6row[TurnCalc6Col.FACE_FLIP_INCOMING_DELTA])
                if int(t6row[TurnCalc6Col.HP_LOSS_NOW_IF_FACE_FLIPPED]) >= 0:
                    p_attrs["hp_loss_if_flipped"] = float(t6row[TurnCalc6Col.HP_LOSS_NOW_IF_FACE_FLIPPED])
                if int(t6row[TurnCalc6Col.HP_LOSS_MIN_IF_FACE_FLIPPED]) >= 0:
                    p_attrs["hp_loss_min_if_flipped"] = float(t6row[TurnCalc6Col.HP_LOSS_MIN_IF_FACE_FLIPPED])
                p_attrs["face_flip_reduces_dmg"] = bool(t6flags & int(TurnCalc6Flag.FACE_FLIP_REDUCES_DAMAGE))
                p_attrs["can_flip_facing_with_hand"] = bool(t6flags & int(TurnCalc6Flag.CAN_FLIP_FACING_WITH_HAND))

        ent_idx = _add_entity(
            Entity(
                kind="player",
                identity=char_name,
                attributes=p_attrs,
                owner_group=seat_id,
            )
        )
        seat_ent_by_seat[seat_id] = ent_idx
        table_row_to_ent[(int(Table.SEATS), r)] = ent_idx
        if cre_row >= 0:
            table_row_to_ent[(int(Table.CREATURES), cre_row)] = ent_idx

    # Resolve ego player index (G.ACTING_SEAT can be -1 on shared Co-op screens)
    if acting_seat in seat_ent_by_seat:
        ego_idx = seat_ent_by_seat[acting_seat]
    else:
        acts_tab_tmp = tables[Table.ACTIONS]
        ego_idx = 0
        if acts_tab_tmp.shape[0] > 0:
            first_seat = int(acts_tab_tmp[0, ActionCol.SEAT])
            if first_seat in seat_ent_by_seat:
                ego_idx = seat_ent_by_seat[first_seat]

    # ------------------------------------------------------------------
    # 2. Public Run & Boss Context Entity (owner_group = -1)
    # ------------------------------------------------------------------
    boss_id = int(g[G.BOSS_ENCOUNTER])
    boss_name = cat.vocab_entry("encounter", boss_id) if boss_id > 1 else "RUN_STATE"
    boss2_id = int(g[G.SECOND_BOSS_ENCOUNTER])
    room_name = cat.vocab_entry("enum:RoomType", int(g[G.ROOM_TYPE]))
    act_name = cat.vocab_entry("act", int(g[G.ACT_ID]))
    rc_attrs: dict[str, float | int | str | bool] = {
        "decision": decision_name,
        "kind_sub": int(g[G.KIND_SUB]),
        "n_seats": n_seats,
        "ascension": int(g[G.ASCENSION]),
        "act_index": int(g[G.ACT_INDEX]),
        "act_name": act_name,
        "act_floor": int(g[G.ACT_FLOOR]),
        "total_floor": int(g[G.TOTAL_FLOOR]),
        "map_rows": int(g[G.MAP_ROWS]),
        "cur_row": cur_row,
        "cur_col": int(g[G.CUR_COL]),
        "room_type": room_name,
        "boss_encounter": boss_name,
        "in_combat": in_combat,
        "combat_round": int(g[G.COMBAT_ROUND]),
        "players_alive": int(g[G.PLAYERS_ALIVE]),
        "combats_won": int(g[G.COMBATS_WON]),
        "elites_won": int(g[G.ELITES_WON]),
        "bosses_won": int(g[G.BOSSES_WON]),
    }
    if boss2_id > 1:
        rc_attrs["second_boss_encounter"] = cat.vocab_entry("encounter", boss2_id)
    if len(g) > int(G.ACT_DOMINION) and int(g[G.ACT_DOMINION]) > 0:
        rc_attrs["act_dominion"] = int(g[G.ACT_DOMINION])
        rc_attrs["act_dominion_flags"] = int(g[G.ACT_DOMINION_FLAGS])
    if int(g[G.EVENT_ID]) > 1:
        rc_attrs["event_name"] = cat.vocab_entry("event", int(g[G.EVENT_ID]))
    if int(g[G.SEL_MAX]) > 0:
        rc_attrs["sel_min"] = int(g[G.SEL_MIN])
        rc_attrs["sel_max"] = int(g[G.SEL_MAX])
        rc_attrs["sel_count"] = int(g[G.SEL_COUNT])
    if int(g[G.SEL_ENCHANT_ID]) > 1:
        rc_attrs["sel_enchant"] = cat.vocab_entry("enchantment", int(g[G.SEL_ENCHANT_ID]))
    if pub_run is not None and pub_run.shape[0] > 0:
        pr0 = pub_run[0]
        rc_attrs["removals_used"] = int(pr0[PubRunCol.REMOVALS_USED])
        if int(pr0[PubRunCol.NEXT_REMOVAL_PRICE]) >= 0:
            rc_attrs["next_removal_price"] = float(pr0[PubRunCol.NEXT_REMOVAL_PRICE])
        rc_attrs["act_normal_visited"] = int(pr0[PubRunCol.ACT_NORMAL_VISITED])
        rc_attrs["act_elite_visited"] = int(pr0[PubRunCol.ACT_ELITE_VISITED])

    _add_entity(
        Entity(
            kind="run_context",
            identity=boss_name,
            attributes=rc_attrs,
            owner_group=-1,
        )
    )

    # ------------------------------------------------------------------
    # 3. Non-Player Creatures: Monsters & Pets (Table.CREATURES)
    # ------------------------------------------------------------------
    cre_tab = tables[Table.CREATURES]
    for r in range(cre_tab.shape[0]):
        if (int(Table.CREATURES), r) in table_row_to_ent:
            # Already merged onto Seat Player entity
            crow = cre_tab[r]
            p_ent = entities[table_row_to_ent[(int(Table.CREATURES), r)]]
            poison_nt = int(crow[CreatureCol.POISON_NEXT_TURN])
            if poison_nt > 0:
                p_ent.attributes["poison_next_turn"] = float(poison_nt)
            continue

        crow = cre_tab[r]
        ckind = int(crow[CreatureCol.KIND])
        seat_id = int(crow[CreatureCol.SEAT])
        model_id = int(crow[CreatureCol.MODEL_ID])
        model_name = cat.vocab_entry("monster", model_id)
        hp = int(crow[CreatureCol.HP])
        max_hp = max(1, int(crow[CreatureCol.MAX_HP]))
        poison_nt = int(crow[CreatureCol.POISON_NEXT_TURN])

        c_attrs: dict[str, float | int | str | bool] = {
            "pos": int(crow[CreatureCol.POS]),
            "hp": float(hp),
            "max_hp": float(max_hp),
            "hp_ratio": float(max(0, hp)) / float(max_hp),
            "block": float(crow[CreatureCol.BLOCK]),
            "alive": bool(crow[CreatureCol.ALIVE]),
            "hittable": bool(crow[CreatureCol.HITTABLE]),
        }
        if poison_nt > 0:
            c_attrs["poison_next_turn"] = float(poison_nt)
            c_attrs["poison_lethal"] = bool(hp > 0 and poison_nt >= hp)

        if r in foe_by_cre:
            frow = foe_by_cre[r]
            fflags = int(frow[FoeCol.FLAGS])
            if int(frow[FoeCol.TO_KILL]) >= 0:
                c_attrs["to_kill"] = float(frow[FoeCol.TO_KILL])
            if int(frow[FoeCol.DMG_REACHABLE]) >= 0:
                c_attrs["dmg_reachable"] = float(frow[FoeCol.DMG_REACHABLE])
            if int(frow[FoeCol.INCOMING_FROM]) >= 0:
                c_attrs["incoming_from"] = float(frow[FoeCol.INCOMING_FROM])
            c_attrs["can_kill_now"] = bool(fflags & int(FoeFlag.KILL))
            c_attrs["guarded"] = bool(fflags & int(FoeFlag.GUARDED))

        if r in pub_foe_by_cre:
            pfrow = pub_foe_by_cre[r]
            pfflags = int(pfrow[PubFoePassiveCol.FLAGS])
            if int(pfrow[PubFoePassiveCol.END_TURN_PASSIVE_DMG]) > 0:
                c_attrs["end_turn_passive_dmg"] = float(pfrow[PubFoePassiveCol.END_TURN_PASSIVE_DMG])
            if int(pfrow[PubFoePassiveCol.STUCK_ARROWS]) > 0:
                c_attrs["stuck_arrows"] = int(pfrow[PubFoePassiveCol.STUCK_ARROWS])
            c_attrs["dies_before_enemy_acts"] = bool(
                pfflags & int(PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW)
            )

        if r in foe5_by_cre:
            f5row = foe5_by_cre[r]
            f5flags = int(f5row[FoeCalc5Col.FLAGS])
            if f5flags & int(FoeCalc5Flag.HAS_SLIPPERY):
                c_attrs["slippery_amt"] = float(f5row[FoeCalc5Col.SLIPPERY_AMT])
                c_attrs["max_hits_reachable"] = float(f5row[FoeCalc5Col.MAX_HITS_REACHABLE])
                c_attrs["hp_dmg_reachable"] = float(f5row[FoeCalc5Col.HP_DMG_REACHABLE])
                c_attrs["can_strip_slippery"] = bool(f5flags & int(FoeCalc5Flag.CAN_STRIP_ALL_SLIPPERY))
            if f5flags & int(FoeCalc5Flag.HAS_EXPLOSIVE):
                c_attrs["explosive_dmg"] = float(f5row[FoeCalc5Col.EXPLOSIVE_DMG])
                c_attrs["explosive_kills_on_end"] = bool(f5flags & int(FoeCalc5Flag.EXPLOSIVE_KILLS_PLAYER_ON_TURN_END))
            if int(f5row[FoeCalc5Col.DEATH_BLOW_DMG]) > 0 or (f5flags & int(FoeCalc5Flag.IS_DEATH_BLOW_INTENT)):
                c_attrs["death_blow_dmg"] = float(f5row[FoeCalc5Col.DEATH_BLOW_DMG])
                c_attrs["direct_kill_lethal_now"] = bool(f5flags & int(FoeCalc5Flag.DIRECT_KILL_LETHAL_NOW))
            if int(f5row[FoeCalc5Col.COUNTDOWN_TURNS]) > 0:
                c_attrs["countdown_turns"] = float(f5row[FoeCalc5Col.COUNTDOWN_TURNS])
            if f5flags & int(FoeCalc5Flag.IS_SANDPIT_LETHAL_NEXT_TURN):
                c_attrs["sandpit_lethal_next_turn"] = True
            if f5flags & int(FoeCalc5Flag.CANCELS_MAGIC_BOMB_ON_KILL):
                c_attrs["cancels_magic_bomb_on_kill"] = True

        if r in foe6_by_cre:
            f6row = foe6_by_cre[r]
            f6flags = int(f6row[FoeCalc6Col.FLAGS])
            if int(f6row[FoeCalc6Col.PHASE_KNOCKOUT_DMG]) > 0 or (
                f6flags & int(FoeCalc6Flag.WOULD_REVIVE_OR_PHASE | FoeCalc6Flag.CAN_KNOCKOUT_PHASE)
            ):
                c_attrs["phase_knockout_dmg"] = float(f6row[FoeCalc6Col.PHASE_KNOCKOUT_DMG])
                if int(f6row[FoeCalc6Col.DMG_TO_KNOCKOUT_GAP]) >= 0:
                    c_attrs["dmg_to_knockout_gap"] = float(f6row[FoeCalc6Col.DMG_TO_KNOCKOUT_GAP])
                c_attrs["can_knockout_phase"] = bool(f6flags & int(FoeCalc6Flag.CAN_KNOCKOUT_PHASE))
                c_attrs["would_revive_or_phase"] = bool(f6flags & int(FoeCalc6Flag.WOULD_REVIVE_OR_PHASE))
                c_attrs["knockout_cancels_attack"] = bool(f6flags & int(FoeCalc6Flag.KNOCKOUT_CANCELS_ATTACK))
            if f6flags & int(FoeCalc6Flag.IS_INVULNERABLE):
                c_attrs["is_invulnerable"] = True
            if f6flags & int(FoeCalc6Flag.HARDENED_SHELL_CAPPED):
                c_attrs["hardened_shell_capped"] = True
            if f6flags & int(FoeCalc6Flag.HAS_PAINFUL_STABS):
                c_attrs["has_painful_stabs"] = True
            if f6flags & int(FoeCalc6Flag.HAS_NEMESIS):
                c_attrs["has_nemesis"] = True
                c_attrs["nemesis_next_turn_intangible"] = bool(f6flags & int(FoeCalc6Flag.NEMESIS_NEXT_TURN_INTANGIBLE))
            if f6flags & int(FoeCalc6Flag.HAS_STUN_THRESHOLD):
                c_attrs["stun_threshold_hp"] = float(f6row[FoeCalc6Col.STUN_THRESHOLD_HP])
                c_attrs["hp_dmg_to_stun"] = float(f6row[FoeCalc6Col.HP_DMG_TO_STUN])
                c_attrs["stun_dmg_deficit"] = float(f6row[FoeCalc6Col.STUN_DMG_DEFICIT])
                c_attrs["can_trigger_stun"] = bool(f6flags & int(FoeCalc6Flag.CAN_TRIGGER_STUN_THIS_TURN))
                c_attrs["stun_removes_strength"] = bool(f6flags & int(FoeCalc6Flag.STUN_REMOVES_STRENGTH))
            if int(f6row[FoeCalc6Col.PLAYABLE_DOOM_AFTER_ARTIFACT]) > 0 or (
                f6flags & int(FoeCalc6Flag.DOOM_LETHAL_WITH_HAND | FoeCalc6Flag.ARTIFACT_BLOCKS_DOOM)
            ):
                c_attrs["playable_doom_after_artifact"] = float(f6row[FoeCalc6Col.PLAYABLE_DOOM_AFTER_ARTIFACT])
                if int(f6row[FoeCalc6Col.DOOM_GAP_AFTER_HAND]) >= 0:
                    c_attrs["doom_gap_after_hand"] = float(f6row[FoeCalc6Col.DOOM_GAP_AFTER_HAND])
                c_attrs["doom_lethal_with_hand"] = bool(f6flags & int(FoeCalc6Flag.DOOM_LETHAL_WITH_HAND))
                c_attrs["doom_lethal_before_act"] = bool(f6flags & int(FoeCalc6Flag.DOOM_LETHAL_BEFORE_ACT_WITH_HAND))
                c_attrs["artifact_blocks_doom"] = bool(f6flags & int(FoeCalc6Flag.ARTIFACT_BLOCKS_DOOM))
            if int(f6row[FoeCalc6Col.ARTIFACT_AMT]) > 0:
                c_attrs["artifact_amt"] = float(f6row[FoeCalc6Col.ARTIFACT_AMT])
            if int(f6row[FoeCalc6Col.ORB_EVOKE_DMG_TO_FOE]) > 0:
                c_attrs["orb_evoke_dmg_to_foe"] = float(f6row[FoeCalc6Col.ORB_EVOKE_DMG_TO_FOE])
            if f6flags & int(FoeCalc6Flag.IS_BACKSTABBING):
                c_attrs["is_backstabbing"] = True
                c_attrs["backstab_incoming_now"] = float(f6row[FoeCalc6Col.BACKSTAB_INCOMING_NOW])
                c_attrs["backstab_incoming_flipped"] = float(f6row[FoeCalc6Col.BACKSTAB_INCOMING_FLIPPED])
            if f6flags & int(FoeCalc6Flag.PARTNER_DEATH_ENRAGES):
                c_attrs["partner_death_enrages"] = True
                c_attrs["partner_enrage_str"] = float(f6row[FoeCalc6Col.PARTNER_ENRAGE_STR])

        is_pet = ckind == int(CreatureKind.PET)
        links: list[tuple[str, int]] = []
        owner_grp = -1
        if is_pet and seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))

        c_ent_idx = _add_entity(
            Entity(
                kind="pet" if is_pet else "monster",
                identity=model_name,
                attributes=c_attrs,
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.CREATURES), r)] = c_ent_idx

    # ------------------------------------------------------------------
    # 4. Cards (Table.CARDS)
    # ------------------------------------------------------------------
    cards_tab = tables[Table.CARDS]
    card_link_pairs: list[tuple[int, int]] = []
    for r in range(cards_tab.shape[0]):
        krow = cards_tab[r]
        zone_code = int(krow[CardCol.ZONE])
        zone_name = _ZONE_NAMES.get(zone_code, "NONE")
        seat_id = int(krow[CardCol.SEAT])
        pos = int(krow[CardCol.POS])
        count = int(krow[CardCol.COUNT])
        card_id = int(krow[CardCol.CARD_ID])
        card_name = cat.vocab_entry("card", card_id)
        up_lv = int(krow[CardCol.UPGRADE_LEVEL])
        upgraded = up_lv > 0

        k_attrs: dict[str, float | int | str | bool] = cat.card_static_attrs(card_name, upgraded=upgraded)
        k_attrs["zone"] = zone_name
        k_attrs["count"] = int(max(1, count))
        k_attrs["upgrade_level"] = up_lv

        is_multiset = (zone_code in MULTISET_ZONES and pos < 0) or (zone_code == int(Zone.CHOICE) and pos < 0)
        k_attrs["is_multiset"] = is_multiset
        if not is_multiset and pos >= 0:
            k_attrs["pos"] = pos

        ecost = int(krow[CardCol.ENERGY_COST])
        cflags = int(krow[CardCol.COST_FLAGS])
        if cflags & int(CostFlag.COSTS_X):
            k_attrs["costs_x"] = True
        elif ecost >= 0:
            k_attrs["energy_cost"] = float(ecost)

        scost = int(krow[CardCol.STAR_COST])
        if (cflags & int(CostFlag.STAR_VISIBLE)) and scost >= 0:
            k_attrs["star_cost"] = float(scost)

        kw_bits = int(krow[CardCol.KEYWORD_BITS])
        if kw_bits:
            for bit_i in range(7):
                if kw_bits & (1 << bit_i):
                    k_attrs[f"kw_bit_{bit_i}"] = True

        ench_id = int(krow[CardCol.ENCHANT_ID])
        if ench_id > 1:
            k_attrs["enchantment"] = cat.vocab_entry("enchantment", ench_id)
            k_attrs["enchant_amount"] = float(krow[CardCol.ENCHANT_AMOUNT])

        aff_id = int(krow[CardCol.AFFLICTION_ID])
        if aff_id > 1:
            k_attrs["affliction"] = cat.vocab_entry("affliction", aff_id)
            k_attrs["affliction_amount"] = float(krow[CardCol.AFFLICTION_AMOUNT])

        replay_cnt = int(krow[CardCol.REPLAY_COUNT])
        if replay_cnt > 0:
            k_attrs["replay_count"] = replay_cnt

        if zone_code == int(Zone.HAND):
            hflags = int(krow[CardCol.HAND_FLAGS])
            k_attrs["can_play"] = bool(hflags & int(HandFlag.CAN_PLAY))
            k_attrs["glow_gold"] = bool(hflags & int(HandFlag.GLOW_GOLD))
            if hflags & int(HandFlag.GLOW_RED):
                k_attrs["glow_red"] = True
            if hflags & int(HandFlag.UNPLAYABLE_ICON):
                k_attrs["unplayable_icon"] = True
            if hflags & int(Calc6HandFlag.ORB_LETHAL_FIRST_STEP):
                k_attrs["orb_lethal_first_step"] = True
            if hflags & int(Calc6HandFlag.ORB_OVERFLOWS_DARK_NONLETHAL):
                k_attrs["orb_overflows_dark_nonlethal"] = True
            if hflags & int(Calc6HandFlag.ORB_PROTECTS_DARK):
                k_attrs["orb_protects_dark"] = True
            if hflags & int(Calc6HandFlag.ORB_LOOP_SLOT0_UPGRADE):
                k_attrs["orb_loop_slot0_upgrade"] = True

        if int(krow[CardCol.SEL_COUNT]) > 0:
            k_attrs["selected_count"] = int(krow[CardCol.SEL_COUNT])

        if r in crex_by_card:
            xrow = crex_by_card[r]
            xflags = int(xrow[PubCardRowExtraCol.FLAGS])
            if xflags & int(PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN):
                k_attrs["returns_next_turn"] = int(xrow[PubCardRowExtraCol.RETURNS_NEXT_TURN_COUNT])
            if xflags & int(PubCardRowExtraFlag.IS_MAD_SCIENCE):
                k_attrs["is_mad_science"] = True

        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))

        if r in card_x_by_card:
            cxrow = card_x_by_card[r]
            cxflags = int(cxrow[CardXCalcCol.FLAGS])
            k_attrs["x_effective_val"] = float(cxrow[CardXCalcCol.EFFECTIVE_X])
            k_attrs["x_effective_hits"] = float(cxrow[CardXCalcCol.EFFECTIVE_HITS])
            if int(cxrow[CardXCalcCol.TOTAL_DMG_BEST_FOE]) >= 0:
                k_attrs["x_total_dmg_best_foe"] = float(cxrow[CardXCalcCol.TOTAL_DMG_BEST_FOE])
            k_attrs["x_can_kill_best_foe"] = bool(cxflags & int(CardXCalcFlag.CAN_KILL_BEST_FOE))
            k_attrs["x_is_zero_effect"] = bool(cxflags & int(CardXCalcFlag.IS_ZERO_EFFECT_X))
            bf_r = int(cxrow[CardXCalcCol.BEST_FOE_ROW])
            if bf_r >= 0:
                bf_ent = table_row_to_ent.get((int(Table.CREATURES), bf_r))
                if bf_ent is not None:
                    links.append(("ref", bf_ent))

        k_ent_idx = _add_entity(
            Entity(
                kind="card",
                identity=card_name,
                attributes=k_attrs,
                effects=cat.card_effects(card_name, upgraded=upgraded),
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.CARDS), r)] = k_ent_idx
        link_r = int(krow[CardCol.LINK_ROW])
        if link_r >= 0:
            card_link_pairs.append((k_ent_idx, link_r))

    for src_ent_idx, dst_card_row in card_link_pairs:
        dst_ent = table_row_to_ent.get((int(Table.CARDS), dst_card_row))
        if dst_ent is not None:
            entities[src_ent_idx].links.append(("ref", dst_ent))

    # ------------------------------------------------------------------
    # 4b. V6.0 In-Combat Exact Hypergeometric Draw & Cross-Discard Reshuffle Calculator
    #     Populates Entity.v6_vec[0..11] on player entities ONLY (zero touch on ent.attributes)
    # ------------------------------------------------------------------
    if in_combat and seat_ent_by_seat:
        # Optional live damage/block shown values from non-targeted Table.VARS rows on cards
        live_card_dmg: dict[int, float] = {}
        live_card_blk: dict[int, float] = {}
        vtab_early = tables[Table.VARS]
        for vr in range(vtab_early.shape[0]):
            vrow_e = vtab_early[vr]
            if int(vrow_e[VarCol.OWNER_TABLE]) != int(Table.CARDS) or int(vrow_e[VarCol.TARGET_ROW]) >= 0:
                continue
            crow_i = int(vrow_e[VarCol.OWNER_ROW])
            vname_low = cat.vocab_entry("var_name", int(vrow_e[VarCol.VAR_ID])).lower()
            vshown = float(max(0, int(vrow_e[VarCol.SHOWN])))
            if "damage" in vname_low:
                live_card_dmg[crow_i] = max(live_card_dmg.get(crow_i, 0.0), vshown)
            elif "block" in vname_low:
                live_card_blk[crow_i] = max(live_card_blk.get(crow_i, 0.0), vshown)

        _SYNERGY_MECHS = frozenset({
            "orb_focus",
            "arrow_gen",
            "arrow_aim_payoff",
            "melody",
            "sadness_joy_tarot",
            "doom",
            "summon_pet",
            "soul_forge",
            "stars",
            "exhaust",
            "poison",
            "strength_multihit",
        })
        # Accumulate per-seat known_top (pos 0..4 in DRAW), unknown_draw (rest of DRAW), and discard_pool (DISCARD)
        seat_top: dict[int, dict[str, float]] = {}
        seat_udraw: dict[int, dict[str, float]] = {}
        seat_disc: dict[int, dict[str, float]] = {}
        for s in seat_ent_by_seat:
            for d_map in (seat_top, seat_udraw, seat_disc):
                d_map[s] = {
                    "n": 0.0,
                    "blk_val": 0.0,
                    "dmg_val": 0.0,
                    "m_blk": 0.0,
                    "m_mitig": 0.0,
                    "m_draw_erg": 0.0,
                    "m_syn": 0.0,
                    "m_curse": 0.0,
                }

        for r in range(cards_tab.shape[0]):
            krow = cards_tab[r]
            z_code = int(krow[CardCol.ZONE])
            if z_code not in (int(Zone.DRAW), int(Zone.DISCARD)):
                continue
            cs = int(krow[CardCol.SEAT])
            if cs not in seat_ent_by_seat:
                continue
            cnt = float(max(1, int(krow[CardCol.COUNT])))
            pos = int(krow[CardCol.POS])
            cname = cat.vocab_entry("card", int(krow[CardCol.CARD_ID])).upper()
            upgraded = int(krow[CardCol.UPGRADE_LEVEL]) > 0
            prof = cat.card_mechanic_profile(cname, upgraded=upgraded)
            s_attrs = cat.card_static_attrs(cname, upgraded=upgraded)

            hits_mult = float(max(1.0, float(s_attrs.get("var_hits", s_attrs.get("var_repeat", 1.0)))))
            c_dmg = live_card_dmg.get(
                r,
                float(s_attrs.get("var_damage", s_attrs.get("var_calculateddamage", 7.0 if prof.is_attack else 0.0)))
                * hits_mult,
            )
            c_blk = live_card_blk.get(
                r,
                float(s_attrs.get("var_block", s_attrs.get("var_calculatedblock", 6.0 if prof.is_block else 0.0))),
            )
            if prof.is_curse_or_status:
                c_dmg = 0.0
                c_blk = 0.0

            if z_code == int(Zone.DRAW):
                bucket = seat_top[cs] if (0 <= pos < 5) else seat_udraw[cs]
            else:
                bucket = seat_disc[cs]

            bucket["n"] += cnt
            bucket["blk_val"] += cnt * max(0.0, c_blk)
            bucket["dmg_val"] += cnt * max(0.0, c_dmg)
            if prof.is_block or c_blk > 0.0:
                bucket["m_blk"] += cnt
            if "boss_mitigation" in prof.mech_tags:
                bucket["m_mitig"] += cnt
            if prof.is_draw or prof.is_energy:
                bucket["m_draw_erg"] += cnt
            if prof.is_scaling or prof.is_power or bool(prof.mech_tags & _SYNERGY_MECHS):
                bucket["m_syn"] += cnt
            if prof.is_curse_or_status:
                bucket["m_curse"] += cnt

        next_draw_k = 5
        for s, p_ent_idx in seat_ent_by_seat.items():
            bt = seat_top[s]
            bu = seat_udraw[s]
            bd = seat_disc[s]
            n_top = int(round(bt["n"]))
            n_u = int(round(bu["n"]))
            n_draw = n_top + n_u
            n_disc = int(round(bd["n"]))

            # Exact guaranteed vs random sampling across DRAW and Cross-Discard Reshuffle
            if n_draw <= next_draw_k:
                # Every card remaining in DRAW is 100% guaranteed to be drawn next turn!
                guar_blk = bt["blk_val"] + bu["blk_val"]
                guar_dmg = bt["dmg_val"] + bu["dmg_val"]
                k_from_u = n_u
                k_from_d = max(0, min(n_disc, next_draw_k - n_draw))
                if n_disc > 0 and k_from_d == n_disc:
                    guar_blk += bd["blk_val"]
                    guar_dmg += bd["dmg_val"]
            else:
                # Only known top-of-draw (0 <= pos < 5) is guaranteed; remaining k_from_u drawn from bu
                k_top_eff = min(next_draw_k, n_top)
                top_scale = (float(k_top_eff) / float(n_top)) if n_top > 0 else 0.0
                guar_blk = bt["blk_val"] * top_scale
                guar_dmg = bt["dmg_val"] * top_scale
                k_from_u = max(0, next_draw_k - k_top_eff)
                k_from_d = 0

            u_frac = (float(k_from_u) / float(n_u)) if (n_u > 0 and k_from_u > 0) else 0.0
            d_frac = (float(k_from_d) / float(n_disc)) if (n_disc > 0 and k_from_d > 0) else 0.0
            top_eff_frac = (float(min(next_draw_k, n_top)) / float(n_top)) if n_top > 0 else 0.0

            exp_blk = bt["blk_val"] * top_eff_frac + bu["blk_val"] * u_frac + bd["blk_val"] * d_frac
            exp_dmg = bt["dmg_val"] * top_eff_frac + bu["dmg_val"] * u_frac + bd["dmg_val"] * d_frac
            exp_curse = bt["m_curse"] * top_eff_frac + bu["m_curse"] * u_frac + bd["m_curse"] * d_frac

            def _comb_prob(key: str) -> float:
                if bt[key] > 0.0 and next_draw_k > 0:
                    return 1.0
                p_u = _hypergeom_at_least_one(n_u, int(round(bu[key])), k_from_u)
                p_d = _hypergeom_at_least_one(n_disc, int(round(bd[key])), k_from_d)
                return float(max(0.0, min(1.0, 1.0 - (1.0 - p_u) * (1.0 - p_d))))

            will_reshuf = 1.0 if (n_draw < next_draw_k and n_disc > 0) else 0.0
            entities[p_ent_idx].v6_vec = (
                1.0,
                float(min(2.5, float(n_draw) / 15.0)),
                will_reshuf,
                float(min(3.0, guar_blk / 30.0)),
                float(min(3.0, guar_dmg / 40.0)),
                float(min(3.0, exp_blk / 30.0)),
                float(min(3.0, exp_dmg / 40.0)),
                _comb_prob("m_blk"),
                _comb_prob("m_mitig"),
                _comb_prob("m_draw_erg"),
                _comb_prob("m_syn"),
                float(min(1.0, exp_curse / 5.0)),
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            )

    # ------------------------------------------------------------------
    # 5. Relics, Potions, Orbs, Arrows
    # ------------------------------------------------------------------
    relics_tab = tables[Table.RELICS]
    for r in range(relics_tab.shape[0]):
        rrow = relics_tab[r]
        seat_id = int(rrow[RelicCol.SEAT])
        relic_name = cat.vocab_entry("relic", int(rrow[RelicCol.RELIC_ID]))
        rflags = int(rrow[RelicCol.FLAGS])
        r_attrs: dict[str, float | int | str | bool] = {
            "zone": "OWNED" if int(rrow[RelicCol.ZONE]) == int(ItemZone.OWNED) else "OFFER",
            "pos": int(rrow[RelicCol.POS]),
            "used_up": bool(rflags & int(RelicFlag.USED_UP)),
            "trigger_armed": bool(rflags & int(RelicFlag.TRIGGER_ARMED)),
        }
        counter = int(rrow[RelicCol.COUNTER])
        if counter >= 0:
            r_attrs["counter"] = float(counter)

        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))

        r_ent_idx = _add_entity(
            Entity(
                kind="relic",
                identity=relic_name,
                attributes=r_attrs,
                effects=cat.relic_effects(relic_name),
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.RELICS), r)] = r_ent_idx

    # ------------------------------------------------------------------
    # 5b. Non-Combat 0-Hop Deck Profile & Candidate Synergy Radar
    #     (Strictly gated by ``not in_combat`` so in-combat embeddings remain 100% identical)
    # ------------------------------------------------------------------
    seat_summary: dict[int, dict[str, float]] = {}
    if not in_combat and seat_ent_by_seat:
        default_macro_seat = acting_seat if acting_seat in seat_ent_by_seat else int(entities[ego_idx].attributes.get("seat", 0))
        floors_to_boss = float(max(0, int(g[G.MAP_ROWS]) - max(0, cur_row)))

        seat_owned_copies: dict[int, dict[str, int]] = {s: defaultdict(int) for s in seat_ent_by_seat}
        seat_deck_mechs: dict[int, dict[str, int]] = {s: defaultdict(int) for s in seat_ent_by_seat}
        seat_relic_mechs: dict[int, dict[str, int]] = {s: defaultdict(int) for s in seat_ent_by_seat}

        for s in seat_ent_by_seat:
            seat_summary[s] = {
                "tot": 0.0,
                "nonbasic": 0.0,
                "waste": 0.0,
                "curse": 0.0,
                "upgraded": 0.0,
                "atk": 0.0,
                "skl": 0.0,
                "pwr": 0.0,
                "blk": 0.0,
                "aoe": 0.0,
                "draw": 0.0,
                "erg": 0.0,
                "scl": 0.0,
                "exh_eng": 0.0,
                "team": 0.0,
                "cost_sum": 0.0,
                "cost_n": 0.0,
                "cost0": 0.0,
                "cost2p": 0.0,
            }

        for r in range(relics_tab.shape[0]):
            rrow = relics_tab[r]
            if int(rrow[RelicCol.ZONE]) != int(ItemZone.OWNED):
                continue
            rs = int(rrow[RelicCol.SEAT])
            if rs not in seat_relic_mechs:
                continue
            rname = cat.vocab_entry("relic", int(rrow[RelicCol.RELIC_ID])).upper()
            for mtag in cat.relic_mechanic_tags(rname):
                seat_relic_mechs[rs][mtag] += 1

        for r in range(cards_tab.shape[0]):
            krow = cards_tab[r]
            if int(krow[CardCol.ZONE]) != int(Zone.DECK):
                continue
            cs = int(krow[CardCol.SEAT])
            if cs not in seat_summary:
                continue
            cnt = int(max(1, int(krow[CardCol.COUNT])))
            cname = cat.vocab_entry("card", int(krow[CardCol.CARD_ID])).upper()
            upgraded = int(krow[CardCol.UPGRADE_LEVEL]) > 0
            prof = cat.card_mechanic_profile(cname, upgraded=upgraded)
            st = seat_summary[cs]

            st["tot"] += cnt
            seat_owned_copies[cs][cname] += cnt
            if prof.is_waste:
                st["waste"] += cnt
            else:
                st["nonbasic"] += cnt
            if prof.is_curse_or_status:
                st["curse"] += cnt
            if upgraded:
                st["upgraded"] += cnt
            if prof.is_attack:
                st["atk"] += cnt
            elif prof.is_skill:
                st["skl"] += cnt
            elif prof.is_power:
                st["pwr"] += cnt
            if prof.is_block:
                st["blk"] += cnt
            if prof.is_aoe:
                st["aoe"] += cnt
            if prof.is_draw:
                st["draw"] += cnt
            if prof.is_energy:
                st["erg"] += cnt
            if prof.is_scaling:
                st["scl"] += cnt
            if prof.is_exhaust_engine:
                st["exh_eng"] += cnt
            if prof.is_team_support:
                st["team"] += cnt

            ecost = int(krow[CardCol.ENERGY_COST])
            cflags = int(krow[CardCol.COST_FLAGS])
            eff_cost = prof.base_cost if ecost < 0 else ecost
            if not (cflags & int(CostFlag.COSTS_X)) and not prof.costs_x and eff_cost >= 0:
                st["cost_sum"] += float(eff_cost * cnt)
                st["cost_n"] += float(cnt)
                if eff_cost == 0:
                    st["cost0"] += float(cnt)
                elif eff_cost >= 2:
                    st["cost2p"] += float(cnt)

            for mtag in prof.mech_tags:
                seat_deck_mechs[cs][mtag] += cnt

        for s, p_ent_idx in seat_ent_by_seat.items():
            st = seat_summary[s]
            p_attrs_ref = entities[p_ent_idx].attributes
            tot = max(1.0, st["tot"] if st["tot"] > 0.0 else float(p_attrs_ref.get("deck_count", 10)))
            p_attrs_ref["radar_floors_to_boss"] = floors_to_boss
            if st["tot"] > 0.0:
                p_attrs_ref["radar_nonbasic_cnt"] = st["nonbasic"]
                p_attrs_ref["radar_waste_cnt"] = st["waste"]
                p_attrs_ref["radar_waste_ratio"] = st["waste"] / tot
                p_attrs_ref["radar_curse_cnt"] = st["curse"]
                p_attrs_ref["radar_upgraded_ratio"] = st["upgraded"] / tot
                p_attrs_ref["radar_attack_ratio"] = st["atk"] / tot
                p_attrs_ref["radar_skill_ratio"] = st["skl"] / tot
                p_attrs_ref["radar_power_ratio"] = st["pwr"] / tot
                p_attrs_ref["radar_block_ratio"] = st["blk"] / tot
                p_attrs_ref["radar_aoe_cnt"] = st["aoe"]
                p_attrs_ref["radar_draw_cnt"] = st["draw"]
                p_attrs_ref["radar_energy_cnt"] = st["erg"]
                p_attrs_ref["radar_scaling_cnt"] = st["scl"]
                p_attrs_ref["radar_exhaust_engine_cnt"] = st["exh_eng"]
                p_attrs_ref["radar_team_support_cnt"] = st["team"]
                if st["cost_n"] > 0.0:
                    p_attrs_ref["radar_avg_cost"] = st["cost_sum"] / st["cost_n"]
                    p_attrs_ref["radar_cost0_ratio"] = st["cost0"] / st["cost_n"]
                    p_attrs_ref["radar_cost2plus_ratio"] = st["cost2p"] / st["cost_n"]
                dm = seat_deck_mechs[s]
                p_attrs_ref["radar_arrow_shoot_cnt"] = float(dm.get("arrow_shoot", 0))
                p_attrs_ref["radar_arrow_gen_cnt"] = float(dm.get("arrow_gen", 0))
                p_attrs_ref["radar_arrow_payoff_cnt"] = float(dm.get("arrow_aim_payoff", 0))
                p_attrs_ref["radar_melody_wah_cnt"] = float(dm.get("melody_note_wah", 0))
                p_attrs_ref["radar_melody_cho_cnt"] = float(dm.get("melody_note_cho", 0))
                p_attrs_ref["radar_melody_ki_cnt"] = float(dm.get("melody_note_ki", 0))
                p_attrs_ref["radar_boss_mitig_cnt"] = float(dm.get("boss_mitigation", 0))

        # Annotate candidate OFFER/CHOICE/DECK cards with direct 0-Hop synergy, producer-consumer balance & redundancy features
        for r in range(cards_tab.shape[0]):
            k_ent_idx = table_row_to_ent.get((int(Table.CARDS), r))
            if k_ent_idx is None:
                continue
            krow = cards_tab[r]
            z_code = int(krow[CardCol.ZONE])
            if z_code not in (int(Zone.OFFER), int(Zone.CHOICE), int(Zone.DECK)):
                continue
            cs = int(krow[CardCol.SEAT])
            eval_s = cs if cs in seat_summary else default_macro_seat
            if eval_s not in seat_summary:
                continue
            cname = cat.vocab_entry("card", int(krow[CardCol.CARD_ID])).upper()
            upgraded = int(krow[CardCol.UPGRADE_LEVEL]) > 0
            prof = cat.card_mechanic_profile(cname, upgraded=upgraded)
            st = seat_summary[eval_s]
            dm = seat_deck_mechs[eval_s]
            rm = seat_relic_mechs[eval_s]

            raw_copies = seat_owned_copies[eval_s].get(cname, 0)
            other_copies = max(0, raw_copies - 1) if z_code == int(Zone.DECK) else raw_copies
            deck_syn_hits = sum(dm.get(t, 0) for t in prof.mech_tags)
            if z_code == int(Zone.DECK) and prof.mech_tags:
                deck_syn_hits = max(0, deck_syn_hits - len(prof.mech_tags))
            relic_syn_hits = sum(rm.get(t, 0) for t in prof.mech_tags)

            # Producer-vs-Consumer balance signals (prevents "all Shoot consumers, zero Arrow/Payoff engines" & incomplete 3-note melodies)
            deck_shoot = dm.get("arrow_shoot", 0)
            deck_arr_supply = dm.get("arrow_gen", 0) + rm.get("arrow_gen", 0)
            deck_arr_payoff = dm.get("arrow_aim_payoff", 0) + rm.get("arrow_aim_payoff", 0)
            mtags = prof.mech_tags

            fills_arrow_supply = bool(
                (("arrow_gen" in mtags) and deck_shoot >= max(1, deck_arr_supply * 2))
                or (("arrow_aim_payoff" in mtags) and deck_shoot >= 2 and deck_arr_payoff < 3)
            )
            excess_shoot_hunger = bool(
                ("arrow_shoot" in mtags)
                and ("arrow_gen" not in mtags)
                and ("arrow_aim_payoff" not in mtags)
                and deck_shoot >= 4
                and deck_arr_supply == 0
            )
            has_melody_core = (dm.get("melody", 0) + rm.get("melody", 0)) >= 1
            fills_missing_melody_color = bool(
                has_melody_core
                and (
                    (("melody_note_wah" in mtags) and dm.get("melody_note_wah", 0) == 0)
                    or (("melody_note_cho" in mtags) and dm.get("melody_note_cho", 0) == 0)
                    or (("melody_note_ki" in mtags) and dm.get("melody_note_ki", 0) == 0)
                )
            )
            fills_sadness_pair = bool(
                (("sadness_payoff" in mtags) and dm.get("sadness_gen", 0) >= 1 and dm.get("sadness_payoff", 0) < 2)
                or (("sadness_gen" in mtags) and dm.get("sadness_payoff", 0) >= 1 and dm.get("sadness_gen", 0) < 2)
            )
            fills_boss_mitig = bool(("boss_mitigation" in mtags) and dm.get("boss_mitigation", 0) < 2)

            soft_cap = 34.0 if st["exh_eng"] > 0.0 else 27.0
            c_attrs_ref = entities[k_ent_idx].attributes
            c_attrs_ref["cand_owned_copies"] = float(other_copies)
            c_attrs_ref["cand_is_dup_2plus"] = bool(other_copies >= 2)
            c_attrs_ref["cand_deck_synergy"] = float(deck_syn_hits) / max(1.0, st["nonbasic"])
            c_attrs_ref["cand_relic_synergy"] = float(relic_syn_hits)
            c_attrs_ref["cand_fills_aoe_gap"] = bool(prof.is_aoe and st["aoe"] < 1.0)
            c_attrs_ref["cand_fills_draw_gap"] = bool(prof.is_draw and st["draw"] < 2.0)
            c_attrs_ref["cand_fills_scaling_gap"] = bool(prof.is_scaling and st["scl"] < 2.0)
            c_attrs_ref["cand_fills_energy_gap"] = bool(prof.is_energy and st["erg"] < 1.0)
            c_attrs_ref["cand_exhaust_fuel_fit"] = bool(prof.is_skill and st["exh_eng"] > 0.0)
            c_attrs_ref["cand_bloat_pressure"] = float(max(0.0, st["tot"] - soft_cap))
            c_attrs_ref["cand_is_remove_priority"] = bool(prof.is_waste)
            if fills_arrow_supply:
                c_attrs_ref["cand_fills_arrow_supply"] = True
            if excess_shoot_hunger:
                c_attrs_ref["cand_excess_shoot_hunger"] = True
            if fills_missing_melody_color:
                c_attrs_ref["cand_fills_missing_melody_color"] = True
            if fills_sadness_pair:
                c_attrs_ref["cand_fills_sadness_pair"] = True
            if fills_boss_mitig:
                c_attrs_ref["cand_fills_boss_mitigation"] = True

        # Annotate OFFER relics (shop/reward/treasure/event) with deck resonance
        for r in range(relics_tab.shape[0]):
            rrow = relics_tab[r]
            if int(rrow[RelicCol.ZONE]) == int(ItemZone.OWNED):
                continue
            r_ent_idx = table_row_to_ent.get((int(Table.RELICS), r))
            if r_ent_idx is None:
                continue
            rs = int(rrow[RelicCol.SEAT])
            eval_s = rs if rs in seat_summary else default_macro_seat
            if eval_s not in seat_summary:
                continue
            rname = cat.vocab_entry("relic", int(rrow[RelicCol.RELIC_ID])).upper()
            rtags = cat.relic_mechanic_tags(rname)
            deck_hits = sum(seat_deck_mechs[eval_s].get(t, 0) for t in rtags)
            entities[r_ent_idx].attributes["cand_relic_deck_synergy"] = float(deck_hits)

    potions_tab = tables[Table.POTIONS]
    for r in range(potions_tab.shape[0]):
        prow = potions_tab[r]
        seat_id = int(prow[PotionCol.SEAT])
        potion_name = cat.vocab_entry("potion", int(prow[PotionCol.POTION_ID]))
        pflags = int(prow[PotionCol.FLAGS])
        pot_attrs: dict[str, float | int | str | bool] = cat.potion_static_attrs(potion_name)
        pot_attrs["zone"] = "OWNED" if int(prow[PotionCol.ZONE]) == int(ItemZone.OWNED) else "OFFER"
        pot_attrs["slot"] = int(prow[PotionCol.SLOT])
        pot_attrs["usable"] = bool(pflags & int(PotionFlag.USABLE))
        pot_attrs["discardable"] = bool(pflags & int(PotionFlag.DISCARDABLE))

        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))

        pc = pot_calc_by_pot.get(r)
        if pc is not None:
            pc_flags = int(pc[PotCalcCol.FLAGS])
            for col, kname in (
                (PotCalcCol.DMG_SINGLE, "pot_dmg_single"),
                (PotCalcCol.DMG_AOE, "pot_dmg_aoe"),
                (PotCalcCol.BLOCK_GAIN, "pot_block_gain"),
                (PotCalcCol.HEAL_GAIN, "pot_heal_gain"),
                (PotCalcCol.ENERGY_GAIN, "pot_energy_gain"),
                (PotCalcCol.DRAW_GAIN, "pot_draw_gain"),
                (PotCalcCol.VULN_AMT, "pot_vuln_amt"),
                (PotCalcCol.WEAK_AMT, "pot_weak_amt"),
                (PotCalcCol.STR_GAIN, "pot_str_gain"),
                (PotCalcCol.DEX_GAIN, "pot_dex_gain"),
                (PotCalcCol.POISON_AMT, "pot_poison_amt"),
                (PotCalcCol.FOE_KILLS_WITH_POT, "pot_foe_kills"),
            ):
                val = int(pc[col])
                if val > 0:
                    pot_attrs[kname] = float(val)
            pot_attrs["hp_loss_min_with_pot"] = float(pc[PotCalcCol.HP_LOSS_MIN_WITH_POT])
            for fbit, fname in (
                (PotCalcFlag.SAVES_LETHAL, "pot_saves_lethal"),
                (PotCalcFlag.DIRECT_KILL, "pot_direct_kill"),
                (PotCalcFlag.LETHAL_ENABLING, "pot_lethal_enabling"),
                (PotCalcFlag.KILLS_ATTACKER, "pot_kills_attacker"),
                (PotCalcFlag.REDUCES_HP_LOSS, "pot_reduces_hp_loss"),
                (PotCalcFlag.BLOCKED_BY_ARTIFACT, "pot_blocked_by_artifact"),
                (PotCalcFlag.GRANTS_INTANGIBLE, "pot_grants_intangible"),
                (PotCalcFlag.GRANTS_BUFFER, "pot_grants_buffer"),
                (PotCalcFlag.GRANTS_EXTRA_TURN, "pot_grants_extra_turn"),
                (PotCalcFlag.KILLS_ALL_FOES, "pot_kills_all_foes"),
            ):
                if pc_flags & int(fbit):
                    pot_attrs[fname] = True
            best_tgt_row = int(pc[PotCalcCol.BEST_TARGET_ROW])
            if best_tgt_row >= 0:
                best_tgt_ent = table_row_to_ent.get((int(Table.CREATURES), best_tgt_row))
                if best_tgt_ent is not None:
                    links.append(("ref", best_tgt_ent))

        pot_ent_idx = _add_entity(
            Entity(
                kind="potion",
                identity=potion_name,
                attributes=pot_attrs,
                effects=cat.potion_effects(potion_name),  # Empty by design (EERA Section 4.2)
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.POTIONS), r)] = pot_ent_idx

    orbs_tab = tables[Table.ORBS]
    for r in range(orbs_tab.shape[0]):
        orow = orbs_tab[r]
        seat_id = int(orow[OrbCol.SEAT])
        orb_name = cat.vocab_entry("orb", int(orow[OrbCol.ORB_ID]))
        o_attrs: dict[str, float | int | str | bool] = {
            "pos": int(orow[OrbCol.POS]),
            "passive": float(orow[OrbCol.PASSIVE]),
            "evoke": float(orow[OrbCol.EVOKE]),
        }
        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))
        orb_ent_idx = _add_entity(
            Entity(
                kind="orb",
                identity=orb_name,
                attributes=o_attrs,
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.ORBS), r)] = orb_ent_idx

    arrows_tab = tables[Table.ARROWS]
    for r in range(arrows_tab.shape[0]):
        arow = arrows_tab[r]
        seat_id = int(arow[ArrowCol.SEAT])
        status_name = cat.vocab_entry("enum:ArrowStatus", int(arow[ArrowCol.STATUS]))
        a_attrs: dict[str, float | int | str | bool] = {
            "slot": int(arow[ArrowCol.SLOT]),
            "status": status_name,
        }
        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))
        arr_ent_idx = _add_entity(
            Entity(
                kind="arrow",
                identity=status_name,
                attributes=a_attrs,
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.ARROWS), r)] = arr_ent_idx

    # ------------------------------------------------------------------
    # 6. Powers & Intents (+ Forecast Intents)
    # ------------------------------------------------------------------
    powers_tab = tables[Table.POWERS]
    for r in range(powers_tab.shape[0]):
        pwrow = powers_tab[r]
        owner_cre = int(pwrow[PowerCol.OWNER_ROW])
        owner_ent = table_row_to_ent.get((int(Table.CREATURES), owner_cre))
        pw_name = cat.vocab_entry("power", int(pwrow[PowerCol.POWER_ID]))
        pw_attrs: dict[str, float | int | str | bool] = {
            "amount": float(pwrow[PowerCol.AMOUNT]),
            "stack_type": cat.vocab_entry("enum:PowerStackType", int(pwrow[PowerCol.STACK_TYPE])),
            "power_type": cat.vocab_entry("enum:PowerType", int(pwrow[PowerCol.TYPE_NOW])),
            "order": int(pwrow[PowerCol.ORDER]),
        }
        links = []
        owner_grp = -1
        if owner_ent is not None:
            links.append(("attached_to", owner_ent))
            owner_grp = entities[owner_ent].owner_group
        applier_cre = int(pwrow[PowerCol.APPLIER_ROW])
        applier_ent = table_row_to_ent.get((int(Table.CREATURES), applier_cre))
        if applier_ent is not None:
            links.append(("ref", applier_ent))

        pw_ent_idx = _add_entity(
            Entity(
                kind="power",
                identity=pw_name,
                attributes=pw_attrs,
                effects=cat.power_effects(pw_name),
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.POWERS), r)] = pw_ent_idx

    intents_tab = tables[Table.INTENTS]
    for r in range(intents_tab.shape[0]):
        itrow = intents_tab[r]
        owner_cre = int(itrow[IntentCol.OWNER_ROW])
        owner_ent = table_row_to_ent.get((int(Table.CREATURES), owner_cre))
        it_name = cat.vocab_entry("enum:IntentType", int(itrow[IntentCol.INTENT_TYPE]))
        it_attrs: dict[str, float | int | str | bool] = {
            "idx": int(itrow[IntentCol.IDX]),
            "is_forecast": False,
        }
        hits = int(itrow[IntentCol.HITS])
        if hits >= 0:
            it_attrs["hits"] = float(hits)
        ccount = int(itrow[IntentCol.CARD_COUNT])
        if ccount > 0:
            it_attrs["card_count"] = float(ccount)
        for s_i, dcol in enumerate(
            (IntentCol.DMG_SEAT0, IntentCol.DMG_SEAT1, IntentCol.DMG_SEAT2, IntentCol.DMG_SEAT3)
        ):
            if s_i < n_seats:
                dmg = int(itrow[dcol])
                if dmg >= 0:
                    it_attrs[f"dmg_seat_{s_i}"] = float(dmg)
                    if hits > 0:
                        it_attrs[f"total_dmg_seat_{s_i}"] = float(dmg * hits)

        links = [("attached_to", owner_ent)] if owner_ent is not None else []
        it_ent_idx = _add_entity(
            Entity(
                kind="intent",
                identity=it_name,
                attributes=it_attrs,
                links=links,
                owner_group=-1,
            )
        )
        table_row_to_ent[(int(Table.INTENTS), r)] = it_ent_idx

    if fc_tab is not None and fc_tab.shape[0] > 0:
        for r in range(fc_tab.shape[0]):
            fcrow = fc_tab[r]
            ahead = int(fcrow[ForecastCol.AHEAD])
            if ahead <= 0:
                continue
            owner_cre = int(fcrow[ForecastCol.OWNER_ROW])
            owner_ent = table_row_to_ent.get((int(Table.CREATURES), owner_cre))
            if owner_ent is None:
                continue
            fc_name = cat.vocab_entry("enum:IntentType", int(fcrow[ForecastCol.INTENT_TYPE]))
            fc_attrs: dict[str, float | int | str | bool] = {
                "is_forecast": True,
                "ahead": ahead,
                "cand": int(fcrow[ForecastCol.CAND]),
                "prob": float(fcrow[ForecastCol.PROB]) / 10000.0,
            }
            hits = int(fcrow[ForecastCol.HITS])
            if hits >= 0:
                fc_attrs["hits"] = float(hits)
            for s_i, fdcol in enumerate(
                (ForecastCol.DMG_SEAT0, ForecastCol.DMG_SEAT1, ForecastCol.DMG_SEAT2, ForecastCol.DMG_SEAT3)
            ):
                if s_i < n_seats:
                    fdmg = int(fcrow[fdcol])
                    if fdmg >= 0:
                        fc_attrs[f"dmg_seat_{s_i}"] = float(fdmg)
                        if hits > 0:
                            fc_attrs[f"total_dmg_seat_{s_i}"] = float(fdmg * hits)
            _add_entity(
                Entity(
                    kind="intent",
                    identity=fc_name,
                    attributes=fc_attrs,
                    links=[("attached_to", owner_ent)],
                    owner_group=-1,
                )
            )

    # ------------------------------------------------------------------
    # 7. Cross-Phase Public Map Topology (MAP_NODES + MAP_EDGES + ROUTE)
    #    Strictly skipped during combat so map_in_combat=True (for teacher
    #    route_summary) never bloats EERANetwork combat tokens with 60 map nodes.
    # ------------------------------------------------------------------
    if not in_combat:
        nodes_tab = tables[Table.MAP_NODES]
        edges_tab = tables[Table.MAP_EDGES]

        # Precompute team survival & late-core readiness stats for V6.0 reachable map-route matching
        team_min_hp_r = 1.0
        team_max_gold = 0.0
        team_unupgraded_r = 0.5
        team_late_core_unready = 0.0
        act_idx_now = int(g[G.ACT_INDEX])
        if seat_ent_by_seat:
            hp_rs: list[float] = []
            golds: list[float] = []
            unup_rs: list[float] = []
            unready_scores: list[float] = []
            for s, p_idx in seat_ent_by_seat.items():
                pa = entities[p_idx].attributes
                if bool(pa.get("alive", True)):
                    hpr = float(pa.get("hp_ratio", 1.0))
                    hp_rs.append(hpr)
                else:
                    hpr = 0.0
                    hp_rs.append(0.0)
                golds.append(float(pa.get("gold", 0.0)))
                st_s = seat_summary.get(s)
                if st_s and st_s["tot"] > 0.0:
                    tot_s = max(1.0, st_s["tot"])
                    up_r = st_s["upgraded"] / tot_s
                    waste_r = st_s["waste"] / tot_s
                    unup_rs.append(max(0.0, 1.0 - up_r))
                    has_late_core = 1.0 if (st_s["scl"] >= 1.0 or st_s["pwr"] >= 1.0) else 0.0
                    fragility = max(
                        0.0,
                        min(
                            1.0,
                            0.55 * max(0.0, 0.70 - hpr) / 0.70
                            + 0.30 * max(0.0, waste_r - 0.35) / 0.45
                            + (0.25 if act_idx_now == 0 else 0.0),
                        ),
                    )
                    unready_scores.append(has_late_core * fragility)
            if hp_rs:
                team_min_hp_r = float(min(hp_rs))
            if golds:
                team_max_gold = float(max(golds))
            if unup_rs:
                team_unupgraded_r = float(sum(unup_rs) / len(unup_rs))
            if unready_scores:
                team_late_core_unready = float(max(unready_scores))

        for r in range(nodes_tab.shape[0]):
            nrow = nodes_tab[r]
            mrow = int(nrow[MapNodeCol.ROW])
            mcol = int(nrow[MapNodeCol.COL])
            ptype = cat.vocab_entry("enum:MapPointType", int(nrow[MapNodeCol.POINT_TYPE]))
            state_code = int(nrow[MapNodeCol.STATE])
            state_name = _MAP_STATE_NAMES.get(state_code, "NORMAL")
            nflags = int(nrow[MapNodeCol.FLAGS])
            is_reach = state_code == int(MapNodeState.REACHABLE)

            m_attrs: dict[str, float | int | str | bool] = {
                "row": mrow,
                "col": mcol,
                "drow": mrow - cur_row,
                "point_type": ptype,
                "state": state_name,
                "is_reachable": is_reach,
                "is_current": (state_code == int(MapNodeState.CURRENT)),
                "is_visited": (state_code == int(MapNodeState.VISITED)),
                "is_boss": bool(nflags & int(MapNodeFlag.BOSS | MapNodeFlag.SECOND_BOSS)),
                "is_quest": bool(nflags & int(MapNodeFlag.QUEST)),
            }
            res_room = int(nrow[MapNodeCol.RESOLVED_ROOM])
            if res_room > 1:
                m_attrs["resolved_room"] = cat.vocab_entry("enum:RoomType", res_room)

            if r in route_by_node:
                rt = route_by_node[r]
                for attr_key, rcol in (
                    ("rows_to_boss", RouteCol.ROWS_TO_BOSS),
                    ("rest_dist", RouteCol.REST_DIST),
                    ("shop_dist", RouteCol.SHOP_DIST),
                    ("elites_to_rest", RouteCol.ELITES_TO_REST),
                    ("fights_to_rest", RouteCol.FIGHTS_TO_REST),
                    ("elites_to_boss", RouteCol.ELITES_TO_BOSS),
                    ("fights_to_boss", RouteCol.FIGHTS_TO_BOSS),
                    ("n_rest_ahead", RouteCol.N_REST),
                    ("n_shop_ahead", RouteCol.N_SHOP),
                    ("n_elite_ahead", RouteCol.N_ELITE),
                    ("n_unknown_ahead", RouteCol.N_UNKNOWN),
                ):
                    val = int(rt[rcol])
                    if val >= 0:
                        m_attrs[attr_key] = float(val)

            if r in odds_by_node:
                od = odds_by_node[r]
                m_attrs["prob_monster"] = float(od[PubMapNodeOddsCol.PROB_MONSTER]) / 10000.0
                m_attrs["prob_elite"] = float(od[PubMapNodeOddsCol.PROB_ELITE]) / 10000.0
                m_attrs["prob_shop"] = float(od[PubMapNodeOddsCol.PROB_SHOP]) / 10000.0

            m_v6: tuple[float, ...] | None = None
            if is_reach:
                ptype_u = ptype.upper()
                is_elite_now = 1.0 if ptype_u == "ELITE" else float(m_attrs.get("prob_elite", 0.0))
                el_to_rest = float(m_attrs.get("elites_to_rest", 0.0))
                fi_to_rest = float(m_attrs.get("fights_to_rest", 0.0))
                shop_d = float(m_attrs.get("shop_dist", 99.0))
                rest_d = float(m_attrs.get("rest_dist", 99.0))
                is_shop_soon = 1.0 if ptype_u == "SHOP" else (0.65 if shop_d <= 2.0 else float(m_attrs.get("prob_shop", 0.0)))
                is_rest_soon = 1.0 if ptype_u in ("REST", "REST_SITE") else (0.55 if rest_d <= 1.0 else 0.0)

                elite_lethal_risk = float(
                    min(2.5, max(0.0, 1.0 - team_min_hp_r) * (1.5 * is_elite_now + 0.5 * el_to_rest + 0.15 * fi_to_rest))
                )
                shop_gold_fit = float(min(2.5, (team_max_gold / 250.0) * is_shop_soon))
                rest_upg_fit = float(min(2.5, is_rest_soon * (1.2 * max(0.0, 1.0 - team_min_hp_r) + 0.6 * team_unupgraded_r)))
                protect_late_core = float(
                    min(2.0, team_late_core_unready * max(0.0, 1.0 - 0.55 * min(1.0, is_elite_now + 0.35 * el_to_rest)))
                )
                m_v6 = (
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0,
                    team_min_hp_r,
                    elite_lethal_risk,
                    shop_gold_fit,
                    rest_upg_fit,
                    protect_late_core,
                )

            m_ent_idx = _add_entity(
                Entity(
                    kind="map_node",
                    identity=ptype,
                    attributes=m_attrs,
                    owner_group=-1,
                    v6_vec=m_v6,
                )
            )
            table_row_to_ent[(int(Table.MAP_NODES), r)] = m_ent_idx

        for r in range(edges_tab.shape[0]):
            erow = edges_tab[r]
            u = table_row_to_ent.get((int(Table.MAP_NODES), int(erow[MapEdgeCol.FROM_NODE_ROW])))
            v = table_row_to_ent.get((int(Table.MAP_NODES), int(erow[MapEdgeCol.TO_NODE_ROW])))
            if u is not None and v is not None:
                entities[u].links.append(("route", v))

    # ------------------------------------------------------------------
    # 8. Options, Shop Items, Refs & Crystal Sphere Cells
    # ------------------------------------------------------------------
    opts_tab = tables[Table.OPTIONS]
    opt_key_names: dict[int, str] = {}
    for r in range(opts_tab.shape[0]):
        orow = opts_tab[r]
        okind = int(orow[OptionCol.KIND])
        seat_id = int(orow[OptionCol.SEAT])
        key_id = int(orow[OptionCol.KEY_ID])
        key_cat = _OPTION_KEY_CAT.get(okind)
        key_name = cat.vocab_entry(key_cat, key_id) if key_cat else "OPTION"
        if key_name in ("<PAD>", "<UNK>"):
            key_name = OptionKind(okind).name if okind in OptionKind._value2member_map_ else "OPTION"
        opt_key_names[r] = key_name

        oflags = int(orow[OptionCol.FLAGS])
        is_shop = okind == int(OptionKind.SHOP_ENTRY)
        op_attrs: dict[str, float | int | str | bool] = {
            "option_kind": OptionKind(okind).name if okind in OptionKind._value2member_map_ else str(okind),
            "pos": int(orow[OptionCol.POS]),
            "group": int(orow[OptionCol.GROUP]),
            "locked": bool(oflags & int(OptionFlag.LOCKED)),
            "lethal": bool(oflags & int(OptionFlag.LETHAL)),
            "on_sale": bool(oflags & int(OptionFlag.ON_SALE)),
            "stocked": bool(oflags & int(OptionFlag.STOCKED)),
            "affordable": bool(oflags & int(OptionFlag.AFFORDABLE)),
            "is_proceed": bool(oflags & int(OptionFlag.IS_PROCEED)),
            "was_chosen": bool(oflags & int(OptionFlag.WAS_CHOSEN)),
            "vote_count": ((oflags >> 7) & 15).bit_count(),
        }
        price = int(orow[OptionCol.PRICE])
        if price >= 0:
            op_attrs["price"] = float(price)
        amt = int(orow[OptionCol.AMOUNT])
        if amt >= 0:
            op_attrs["amount"] = float(amt)

        links = []
        owner_grp = -1
        if seat_id in seat_ent_by_seat:
            owner_grp = seat_id
            links.append(("owner", seat_ent_by_seat[seat_id]))

        ref_t, ref_r = int(orow[OptionCol.REF_TABLE]), int(orow[OptionCol.REF_ROW])
        if ref_t >= 0 and ref_r >= 0:
            ref_ent = table_row_to_ent.get((ref_t, ref_r))
            if ref_ent is not None:
                links.append(("ref", ref_ent))

        op_ent_idx = _add_entity(
            Entity(
                kind="shop_item" if is_shop else "option",
                identity=key_name,
                attributes=op_attrs,
                links=links,
                owner_group=owner_grp,
            )
        )
        table_row_to_ent[(int(Table.OPTIONS), r)] = op_ent_idx

    # Attach Table.REFS & STRUCT_REF links/metadata to their owner options/relics/powers
    refs_tab = tables[Table.REFS]
    for r in range(refs_tab.shape[0]):
        rfrow = refs_tab[r]
        ow_t, ow_r = int(rfrow[RefCol.OWNER_TABLE]), int(rfrow[RefCol.OWNER_ROW])
        owner_ent = table_row_to_ent.get((ow_t, ow_r))
        if owner_ent is None:
            continue
        ent_t, ent_r = int(rfrow[RefCol.ENT_TABLE]), int(rfrow[RefCol.ENT_ROW])
        if ent_t >= 0 and ent_r >= 0:
            dst_ent = table_row_to_ent.get((ent_t, ent_r))
            if dst_ent is not None:
                entities[owner_ent].links.append(("ref", dst_ent))
        rcat = int(rfrow[RefCol.CATEGORY])
        vcat = _REF_CAT_VOCAB.get(rcat)
        if vcat:
            ref_name = cat.vocab_entry(vcat, int(rfrow[RefCol.VOCAB_ID]))
            if ref_name not in ("<PAD>", "<UNK>"):
                entities[owner_ent].attributes[f"ref_{vcat}_{r}"] = ref_name
                # If an event option grants/references a card or relic, attach its effect sequence if empty
                if not entities[owner_ent].effects:
                    if vcat == "card":
                        entities[owner_ent].effects = cat.card_effects(ref_name)
                    elif vcat == "relic":
                        entities[owner_ent].effects = cat.relic_effects(ref_name)

    if sr_tab is not None and sr_tab.shape[0] > 0:
        for r in range(sr_tab.shape[0]):
            srow = sr_tab[r]
            ow_t, ow_r = int(srow[StructRefCol.OWNER_TABLE]), int(srow[StructRefCol.OWNER_ROW])
            owner_ent = table_row_to_ent.get((ow_t, ow_r))
            if owner_ent is None:
                continue
            role = int(srow[StructRefCol.ROLE])
            vid = int(srow[StructRefCol.VOCAB_ID])
            if role in (int(StructRefRole.POWER_CARD), int(StructRefRole.RELIC_STORED_CARD)):
                entities[owner_ent].attributes["stored_card"] = cat.vocab_entry("card", vid)
            elif role == int(StructRefRole.EVENT_LOSE_RELIC):
                entities[owner_ent].attributes["lose_relic"] = cat.vocab_entry("relic", vid)
            elif role == int(StructRefRole.EVENT_GAIN_RELIC):
                rname = cat.vocab_entry("relic", vid)
                entities[owner_ent].attributes["gain_relic"] = rname
                if not entities[owner_ent].effects:
                    entities[owner_ent].effects = cat.relic_effects(rname)

    cells_tab = tables[Table.CELLS]
    for r in range(cells_tab.shape[0]):
        clrow = cells_tab[r]
        hidden = bool(clrow[CellCol.HIDDEN])
        item_name = "HIDDEN" if hidden else cat.vocab_entry("enum:CrystalSphereItemType", int(clrow[CellCol.ITEM_TYPE]))
        cl_attrs: dict[str, float | int | str | bool] = {
            "x": int(clrow[CellCol.X]),
            "y": int(clrow[CellCol.Y]),
            "hidden": hidden,
        }
        if not hidden:
            cl_attrs["item_good"] = int(clrow[CellCol.ITEM_GOOD])
        cl_ent_idx = _add_entity(
            Entity(
                kind="cell",
                identity=item_name,
                attributes=cl_attrs,
                owner_group=-1,
            )
        )
        table_row_to_ent[(int(Table.CELLS), r)] = cl_ent_idx

    # ------------------------------------------------------------------
    # 9. Parameters & Target Previews (Table.VARS — EERA Section 4.2 & 5.2)
    # ------------------------------------------------------------------
    vars_tab = tables[Table.VARS]
    targeted_previews: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for r in range(vars_tab.shape[0]):
        vrow = vars_tab[r]
        ow_t = int(vrow[VarCol.OWNER_TABLE])
        ow_r = int(vrow[VarCol.OWNER_ROW])
        tgt_r = int(vrow[VarCol.TARGET_ROW])
        owner_ent = table_row_to_ent.get((ow_t, ow_r))
        if owner_ent is None:
            continue

        var_name = cat.vocab_entry("var_name", int(vrow[VarCol.VAR_ID]))
        vflags = int(vrow[VarCol.FLAGS])
        v_attrs: dict[str, float | int | str | bool] = {
            "var_name": var_name,
            "shown": float(vrow[VarCol.SHOWN]),
            "base": float(vrow[VarCol.BASE]),
        }
        ench_val = int(vrow[VarCol.ENCHANTED])
        if ench_val != 0 or (vflags & int(VarFlag.ENCHANTMENT)):
            v_attrs["enchanted"] = float(ench_val)
        if vflags & int(VarFlag.JUST_UPGRADED):
            v_attrs["just_upgraded"] = True

        if tgt_r >= 0:
            tgt_ent = table_row_to_ent.get((int(Table.CREATURES), tgt_r))
            if tgt_ent is not None:
                p_idx = _add_entity(
                    Entity(
                        kind="parameter",
                        identity=var_name,
                        attributes=v_attrs,
                        links=[("of", owner_ent), ("for", tgt_ent)],
                        owner_group=-1,
                        is_target_preview=True,
                    )
                )
                targeted_previews[(ow_t, ow_r, tgt_r)].append(p_idx)
                continue

        # Non-targeted general parameter (e.g. Fire Potion Damage=20 or Self Block):
        # stays in owner's group with is_target_preview=False so Stage 1-2 absorbs it.
        _add_entity(
            Entity(
                kind="parameter",
                identity=var_name,
                attributes=v_attrs,
                links=[("of", owner_ent)],
                owner_group=entities[owner_ent].owner_group,
                is_target_preview=False,
            )
        )

    # ------------------------------------------------------------------
    # 10. Legal Actions in Engine Row Order (Table.ACTIONS, 0 .. n_actions - 1)
    # ------------------------------------------------------------------
    acts_tab = tables[Table.ACTIONS]
    actions: list[Action] = []
    for r in range(acts_tab.shape[0]):
        arow = acts_tab[r]
        verb_code = int(arow[ActionCol.VERB])
        verb_name = _VERB_NAMES.get(verb_code, "CHOOSE_OPTION")
        act_seat = int(arow[ActionCol.SEAT])
        actor_ent = seat_ent_by_seat.get(act_seat, ego_idx)

        src_t = int(arow[ActionCol.SRC_TABLE])
        src_r = int(arow[ActionCol.SRC_ROW])
        src_ent = table_row_to_ent.get((src_t, src_r)) if (src_t >= 0 and src_r >= 0) else None

        tgt_r = int(arow[ActionCol.TGT_ROW])
        tgt_ent = table_row_to_ent.get((int(Table.CREATURES), tgt_r)) if tgt_r >= 0 else None

        aux_val = int(arow[ActionCol.AUX])
        flags_val = int(arow[ActionCol.FLAGS])

        # Multiplayer Campfire MEND encodes teammate target seat in aux
        if (
            tgt_ent is None
            and src_t == int(Table.OPTIONS)
            and opt_key_names.get(src_r, "").upper() == "MEND"
            and aux_val in seat_ent_by_seat
        ):
            tgt_ent = seat_ent_by_seat[aux_val]

        previews = list(targeted_previews.get((src_t, src_r, tgt_r), ()))

        actions.append(
            Action(
                row=r,
                verb=verb_name,
                actor=actor_ent,
                source=src_ent,
                target=tgt_ent,
                previews=previews,
                flags=flags_val,
                aux=aux_val,
            )
        )

    obs = Observation(
        step=int(frame.step_id),
        decision=decision_name,
        ego=ego_idx,
        entities=entities,
        identities=identities,
        actions=actions,
        n_players=n_seats,
        in_combat=in_combat,
    )
    if validate:
        validate_bindings(obs)
    return obs
