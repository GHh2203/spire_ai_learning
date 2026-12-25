"""EERA Observation Builder & Unified 6-Role / 1-4P Simulation Environment.

Translates live ``sts2-full-sim`` ``RunManager`` states across all phases
(COMBAT, MAP, CARD_REWARD, SHOP, REST_SITE, EVENT, BOSS_RELIC, CARD_SELECT)
into validated ``eera_spire.schema.Observation`` objects following ``idea/EERA.md``:
  - Distinct instances for hand cards, monsters, relics, potions, powers, intents;
  - Count-merged public pile summaries for draw/discard/exhaust/deck (no draw-order leak);
  - First-class target-bound ``parameter`` entities (``of -> card``, ``for -> target``)
    held out of the shared trunk and restored in 5-part Action Queries;
  - Missing previews strictly distinguished from zero values;
  - Persistent Act Map topology + Act Boss entities across ALL macro screens
    (MAP, CARD_REWARD, SHOP, REST_SITE, EVENT, BOSS_RELIC) so card drafting and
    route risk avoidance couple end-to-end.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SIM_DIR = REPO_ROOT / "learning" / "github_projects" / "sts2-full-sim"
if str(SIM_DIR) not in sys.path:
    sys.path.insert(0, str(SIM_DIR))

from sts2_env.cards.fool import (
    SHOOT_CARDS,
    get_available_arrows,
    is_enemy_impaled,
)
from sts2_env.core.damage import calculate_block, calculate_damage
from sts2_env.core.enums import PowerId, RoomType, TargetType, ValueProp
from sts2_env.run.run_manager import SUPPORTED_CHARACTER_IDS, RunManager

from eera_spire.effect_catalog import EERACatalog, get_default_eera_catalog
from eera_spire.schema import Action, Effect, Entity, Observation, validate_bindings


ALL_SIX_CHARACTERS: tuple[str, ...] = (
    "Ironclad",
    "Silent",
    "Defect",
    "Regent",
    "Necrobinder",
    "Fool",
)


def _compute_map_dag_stats(act_map: Any) -> dict[tuple[int, int], dict[str, int]]:
    """Compute exact public lookahead topology stats from every MapPoint to Boss."""
    if act_map is None:
        return {}
    points = list(getattr(act_map, "all_points", ()) or ())
    if not points:
        return {}

    # Sort descending by row so children are processed before parents
    points_sorted = sorted(points, key=lambda p: getattr(p.coord, "row", 0), reverse=True)
    stats: dict[tuple[int, int], dict[str, int]] = {}

    for pt in points_sorted:
        c = (int(pt.coord.col), int(pt.coord.row))
        ptype = getattr(pt.point_type, "name", str(pt.point_type)).upper()
        is_elite = 1 if "ELITE" in ptype else 0
        is_rest = 1 if "REST" in ptype else 0
        is_shop = 1 if "SHOP" in ptype else 0
        is_combat = 1 if ("MONSTER" in ptype or "ELITE" in ptype) else 0

        children = [ch for ch in getattr(pt, "children", ()) if (int(ch.coord.col), int(ch.coord.row)) in stats]
        if not children:
            stats[c] = {
                "min_elites": is_elite,
                "max_elites": is_elite,
                "max_rests": is_rest,
                "max_shops": is_shop,
                "min_combats": is_combat,
            }
        else:
            ch_stats = [stats[(int(ch.coord.col), int(ch.coord.row))] for ch in children]
            stats[c] = {
                "min_elites": is_elite + min(s["min_elites"] for s in ch_stats),
                "max_elites": is_elite + max(s["max_elites"] for s in ch_stats),
                "max_rests": is_rest + max(s["max_rests"] for s in ch_stats),
                "max_shops": is_shop + max(s["max_shops"] for s in ch_stats),
                "min_combats": is_combat + min(s["min_combats"] for s in ch_stats),
            }
    return stats


def _preview_card_damage(
    card: Any,
    owner: Any,
    target: Any,
    combat: Any,
) -> tuple[int, int] | None:
    """Compute pre-action visible damage preview (base, shown) for card against target."""
    if card.base_damage is None:
        return None
    base_d = int(card.base_damage)
    raw = base_d
    ev = getattr(card, "effect_vars", {}) or {}
    hits = max(1, int(ev.get("hitcount", 1)))

    if card.card_id in SHOOT_CARDS:
        aim = owner.get_power_amount(PowerId.AIM)
        aim_mult = int(ev.get("aimmultiplier", 1))
        raw += aim * aim_mult
        if card.card_id.name == "MELODIC_SHOT":
            melodies = sum(
                1 for pid in (PowerId.WAH_MELODY, PowerId.CHO_MELODY, PowerId.KI_MELODY)
                if owner.get_power_amount(pid) > 0
            )
            hits = 1 + melodies
        dmg = calculate_damage(raw, owner, target, ValueProp.MOVE, combat)
        quietus = owner.get_power_amount(PowerId.QUIETUS)
        if quietus > 0:
            dmg *= quietus
        honing = owner.get_power_amount(PowerId.HONING)
        if honing > 0:
            dmg = int(dmg * (1.0 + honing / 100.0))
        dislike = target.get_power_amount(PowerId.DISLIKE_YOU)
        if dislike > 0:
            dmg = int(dmg * (1.0 + dislike / 100.0))
    else:
        if card.card_id.name == "WAH_HAMMER" and is_enemy_impaled(target, combat):
            raw *= 2
        elif card.card_id.name == "RHYTHM_STRIKE":
            melodies = sum(
                1 for pid in (PowerId.WAH_MELODY, PowerId.CHO_MELODY, PowerId.KI_MELODY)
                if owner.get_power_amount(pid) > 0
            )
            hits = 1 + melodies
        dmg = calculate_damage(raw, owner, target, ValueProp.MOVE, combat)

    serrated = owner.get_power_amount(PowerId.SERRATED_ARROWS)
    if serrated > 0 and is_enemy_impaled(target, combat):
        dmg = int(dmg * (1.0 + serrated / 100.0))

    return base_d * hits, max(0, int(dmg) * hits)


def _preview_card_block(card: Any, owner: Any, combat: Any) -> tuple[int, int] | None:
    """Compute pre-action visible block preview (base, shown) for block-granting cards."""
    if card.base_block is None:
        return None
    base_b = int(card.base_block)
    raw = base_b
    ev = getattr(card, "effect_vars", {}) or {}
    times = 1
    if card.card_id.name == "CHO_LIMBS":
        times = 2
    elif card.card_id.name == "CHO_FIRM" and get_available_arrows(owner, combat) > 0:
        times = 2
    elif card.card_id.name == "HARMONIC_SHIELD":
        melodies = sum(
            1 for pid in (PowerId.WAH_MELODY, PowerId.CHO_MELODY, PowerId.KI_MELODY)
            if owner.get_power_amount(pid) > 0
        )
        raw += int(ev.get("calculationextra", 4)) * melodies
    b = calculate_block(raw, owner, ValueProp.MOVE, combat, card_source=card)
    stretch = owner.get_power_amount(PowerId.STRETCH)
    total_shown = int(b) * times + (stretch if stretch > 0 else 0)
    return base_b * times, max(0, total_shown)


def _add_map_topology_entities(
    mgr: RunManager,
    entities: list[Entity],
    identities: dict[int, str],
    max_rows_ahead: int = 4,
) -> dict[tuple[int, int], int]:
    """Append Act Boss + reachable upcoming MapNode entities with 'route' links to Public group."""
    rs = mgr.run_state
    act_map = rs.map
    coord_to_ent: dict[tuple[int, int], int] = {}

    # 1. Act Boss identity entity (visible at top of map throughout the act)
    try:
        room_set = rs.get_act_room_set(rs.current_act_index)
        boss_fn = getattr(room_set, "boss_encounter", None) or getattr(room_set, "next_boss_encounter", None)
        boss_name = getattr(boss_fn, "__name__", "ACT_BOSS").upper().removeprefix("CREATE_").removesuffix("_ENCOUNTER")
    except Exception:
        boss_name = f"ACT{rs.current_act_index + 1}_BOSS"
    boss_idx = len(entities)
    entities.append(
        Entity(
            kind="option",
            identity=boss_name,
            attributes={
                "role": "act_boss",
                "act": int(rs.current_act_index),
                "floors_to_boss": max(0, 16 - int(rs.act_floor)),
            },
            owner_group=-1,
        )
    )
    identities[boss_idx] = boss_name

    if act_map is None:
        return coord_to_ent

    dag_stats = _compute_map_dag_stats(act_map)
    avail_coords = {(int(c.col), int(c.row)) for c in getattr(mgr, "_available_coords", ()) or ()}
    visited = getattr(rs, "visited_map_coords", ()) or ()
    cur_coord = (int(visited[-1].col), int(visited[-1].row)) if visited else None
    cur_row = cur_coord[1] if cur_coord is not None else 0

    # Collect reachable nodes within window via BFS from current / available coords
    frontier: list[Any] = []
    seen_coords: set[tuple[int, int]] = set()
    if cur_coord is not None:
        pt = act_map.get_point(visited[-1])
        if pt is not None:
            frontier.append(pt)
            seen_coords.add(cur_coord)
    for ac in getattr(mgr, "_available_coords", ()) or ():
        key = (int(ac.col), int(ac.row))
        if key not in seen_coords:
            pt = act_map.get_point(ac)
            if pt is not None:
                frontier.append(pt)
                seen_coords.add(key)

    selected_pts: list[Any] = []
    idx_q = 0
    while idx_q < len(frontier):
        pt = frontier[idx_q]
        idx_q += 1
        selected_pts.append(pt)
        if int(pt.coord.row) - cur_row >= max_rows_ahead:
            continue
        for ch in getattr(pt, "children", ()) or ():
            ck = (int(ch.coord.col), int(ch.coord.row))
            if ck not in seen_coords:
                seen_coords.add(ck)
                frontier.append(ch)

    for pt in selected_pts:
        ck = (int(pt.coord.col), int(pt.coord.row))
        ptype = getattr(pt.point_type, "name", str(pt.point_type)).upper()
        st = dag_stats.get(ck, {})
        e_idx = len(entities)
        coord_to_ent[ck] = e_idx
        entities.append(
            Entity(
                kind="map_node",
                identity=ptype,
                attributes={
                    "room_type": ptype,
                    "col": ck[0],
                    "row": ck[1],
                    "rel_row": ck[1] - cur_row,
                    "is_current": ck == cur_coord,
                    "is_next_choice": ck in avail_coords,
                    "min_elites_ahead": int(st.get("min_elites", 0)),
                    "max_elites_ahead": int(st.get("max_elites", 0)),
                    "max_rests_ahead": int(st.get("max_rests", 0)),
                    "max_shops_ahead": int(st.get("max_shops", 0)),
                    "min_combats_ahead": int(st.get("min_combats", 0)),
                },
                owner_group=-1,
            )
        )
        identities[e_idx] = ptype

    # Wire directed 'route' links among included map nodes
    for pt in selected_pts:
        src_k = (int(pt.coord.col), int(pt.coord.row))
        src_ent = coord_to_ent[src_k]
        for ch in getattr(pt, "children", ()) or ():
            dst_k = (int(ch.coord.col), int(ch.coord.row))
            if dst_k in coord_to_ent:
                entities[src_ent].links.append(("route", coord_to_ent[dst_k]))

    return coord_to_ent


def build_eera_from_manager(
    mgr: RunManager,
    step_id: int,
    acting_player_id: int,
    raw_actions: list[dict[str, Any]],
    catalog: EERACatalog | None = None,
) -> Observation:
    """Build a complete, validated EERA Observation from a live RunManager."""
    cat = catalog or get_default_eera_catalog()
    rs = mgr.run_state
    players = list(rs.players)
    n_players = len(players)
    combat = mgr.get_combat_state() if mgr.phase == RunManager.PHASE_COMBAT else None

    entities: list[Entity] = []
    identities: dict[int, str] = {}

    # ------------------------------------------------------------------
    # 1. Player Entities (#0 .. #N-1)
    # ------------------------------------------------------------------
    pid_to_seat_idx: dict[int, int] = {}
    creature_to_ent: dict[int, int] = {}
    ego_ent_idx = 0

    for seat_i, p in enumerate(players):
        pid_to_seat_idx[p.player_id] = seat_i
        is_ego = p.player_id == acting_player_id
        if is_ego:
            ego_ent_idx = seat_i

        pstate = None
        if combat is not None:
            pstate = next(
                (s for s in combat.combat_player_states if s.player_state.player_id == p.player_id),
                None,
            )
        cur_hp = int(pstate.creature.current_hp) if pstate is not None else int(p.current_hp)
        max_hp = int(pstate.creature.max_hp) if pstate is not None else int(p.max_hp)
        attrs: dict[str, float | int | str | bool] = {
            "character": p.character_id.upper(),
            "hp": cur_hp,
            "max_hp": max_hp,
            "hp_ratio": cur_hp / max(1, max_hp),
            "gold": int(p.gold),
            "deck_size": len(p.deck),
            "relic_count": len(p.relics),
            "act": int(rs.current_act_index),
            "floor": int(rs.total_floor),
            "act_floor": int(rs.act_floor),
            "ascension": int(rs.ascension_level),
            "n_players": n_players,
            "is_ego": is_ego,
            "alive": cur_hp > 0,
        }
        if pstate is not None and combat is not None:
            c_obj = pstate.creature
            creature_to_ent[id(c_obj)] = seat_i
            attrs["block"] = int(c_obj.block)
            attrs["energy"] = int(pstate.energy)
            attrs["max_energy"] = int(pstate.base_max_energy)
            attrs["stars"] = int(pstate.stars)
            attrs["hand_size"] = len(pstate.hand)
            attrs["draw_size"] = len(pstate.draw)
            attrs["discard_size"] = len(pstate.discard)
            attrs["exhaust_size"] = len(pstate.exhaust)
            if p.character_id.upper() == "FOOL":
                attrs["available_arrows"] = get_available_arrows(c_obj, combat)
            if getattr(pstate, "orb_queue", None) is not None:
                attrs["orb_slots"] = int(getattr(pstate.orb_queue, "max_slots", 0))
                attrs["orb_count"] = len(getattr(pstate.orb_queue, "orbs", ()))

        entities.append(
            Entity(
                kind="player",
                identity=p.character_id.upper(),
                attributes=attrs,
                owner_group=seat_i,
            )
        )
        identities[seat_i] = p.character_id.upper()

    # ------------------------------------------------------------------
    # 2. Per-Player Relics, Potions, Powers, Orbs, and Cards
    # ------------------------------------------------------------------
    hand_card_to_ent: dict[tuple[int, int], int] = {}
    potion_slot_to_ent: dict[tuple[int, int], int] = {}

    for seat_i, p in enumerate(players):
        pstate = None
        if combat is not None:
            pstate = next(
                (s for s in combat.combat_player_states if s.player_state.player_id == p.player_id),
                None,
            )

        # Relics
        for r_pos, r_name in enumerate(p.relics):
            r_id_str = str(r_name).upper()
            e_idx = len(entities)
            entities.append(
                Entity(
                    kind="relic",
                    identity=r_id_str,
                    attributes={"pos": r_pos},
                    effects=cat.relic_effects(r_id_str),
                    links=[("owner", seat_i)],
                    owner_group=seat_i,
                )
            )
            identities[e_idx] = r_id_str

        # Potions (NOTE: per EERA 4.2, default effect template is empty, generic vars live in attributes)
        potions_list = pstate.potions if pstate is not None else p.potions
        for slot_i, pot in enumerate(potions_list):
            if pot is None:
                continue
            p_name = str(pot.potion_id)
            p_attrs = cat.potion_static_attrs(p_name)
            p_attrs["slot"] = slot_i
            e_idx = len(entities)
            potion_slot_to_ent[(p.player_id, slot_i)] = e_idx
            entities.append(
                Entity(
                    kind="potion",
                    identity=p_name.upper(),
                    attributes=p_attrs,
                    effects=cat.potion_effects(p_name),
                    links=[("owner", seat_i)],
                    owner_group=seat_i,
                )
            )
            identities[e_idx] = p_name.upper()

        if pstate is not None and combat is not None:
            c_obj = pstate.creature
            # Player active powers
            for pw_id, pw_inst in c_obj.powers.items():
                pw_name = getattr(pw_id, "name", str(pw_id)).upper()
                e_idx = len(entities)
                entities.append(
                    Entity(
                        kind="power",
                        identity=pw_name,
                        attributes={"amount": float(pw_inst.amount)},
                        effects=cat.power_effects(pw_name),
                        links=[("attached_to", seat_i), ("owner", seat_i)],
                        owner_group=seat_i,
                    )
                )
                identities[e_idx] = pw_name

            # Player Orbs (Defect / Magician Tarot)
            orb_q = getattr(pstate, "orb_queue", None)
            for orb_i, orb in enumerate(getattr(orb_q, "orbs", ()) or ()):
                o_name = getattr(getattr(orb, "orb_type", orb), "name", str(orb)).upper()
                e_idx = len(entities)
                entities.append(
                    Entity(
                        kind="orb",
                        identity=o_name,
                        attributes={
                            "pos": orb_i,
                            "passive": float(getattr(orb, "passive_amount", 0)),
                            "evoke": float(getattr(orb, "evoke_amount", 0)),
                        },
                        links=[("owner", seat_i)],
                        owner_group=seat_i,
                    )
                )
                identities[e_idx] = o_name

            # Hand cards — EACH HAND CARD IS A DISTINCT INSTANCE (EERA Section 2 & 4.1)
            for h_idx, card in enumerate(pstate.hand):
                cname = card.card_id.name.upper()
                c_attrs = cat.card_static_attrs(cname, upgraded=card.upgraded)
                eff_cost = combat.modified_card_cost(c_obj, card) if not card.is_unplayable else -1
                c_attrs.update({
                    "zone": "HAND",
                    "pos": h_idx,
                    "energy_cost": eff_cost,
                    "upgraded": bool(card.upgraded),
                    "playable": bool(combat.can_play_card(card)),
                })
                if card.base_damage is not None:
                    c_attrs["base_damage"] = float(card.base_damage)
                if card.base_block is not None:
                    c_attrs["base_block"] = float(card.base_block)
                e_idx = len(entities)
                hand_card_to_ent[(p.player_id, h_idx)] = e_idx
                entities.append(
                    Entity(
                        kind="card",
                        identity=cname,
                        attributes=c_attrs,
                        effects=cat.card_effects(cname, upgraded=card.upgraded),
                        links=[("owner", seat_i)],
                        owner_group=seat_i,
                    )
                )
                identities[e_idx] = cname

            # Draw / Discard / Exhaust piles — MERGED BY (CARD_ID, UPGRADED) COUNT (Fair-Play Section 7.1)
            for zone_label, pile in (
                ("DRAW", pstate.draw),
                ("DISCARD", pstate.discard),
                ("EXHAUST", pstate.exhaust),
            ):
                counts = Counter((c.card_id.name.upper(), bool(c.upgraded)) for c in pile)
                for (cname, upg), cnt in sorted(counts.items()):
                    c_attrs = cat.card_static_attrs(cname, upgraded=upg)
                    c_attrs.update({
                        "zone": zone_label,
                        "count": cnt,
                        "upgraded": upg,
                    })
                    e_idx = len(entities)
                    entities.append(
                        Entity(
                            kind="card",
                            identity=cname,
                            attributes=c_attrs,
                            effects=cat.card_effects(cname, upgraded=upg),
                            links=[("owner", seat_i)],
                            owner_group=seat_i,
                        )
                    )
                    identities[e_idx] = cname
        else:
            # Non-combat screens: merge persistent deck by (card_id, upgraded) count
            counts = Counter((c.card_id.name.upper(), bool(c.upgraded)) for c in p.deck)
            for (cname, upg), cnt in sorted(counts.items()):
                c_attrs = cat.card_static_attrs(cname, upgraded=upg)
                c_attrs.update({
                    "zone": "DECK",
                    "count": cnt,
                    "upgraded": upg,
                })
                e_idx = len(entities)
                entities.append(
                    Entity(
                        kind="card",
                        identity=cname,
                        attributes=c_attrs,
                        effects=cat.card_effects(cname, upgraded=upg),
                        links=[("owner", seat_i)],
                        owner_group=seat_i,
                    )
                )
                identities[e_idx] = cname

    # ------------------------------------------------------------------
    # 3. Public Board Entities: Monsters (Combat) OR Map Topology + Screen Items
    # ------------------------------------------------------------------
    enemy_idx_to_ent: dict[int, int] = {}
    coord_to_map_ent: dict[tuple[int, int], int] = {}

    if combat is not None:
        total_incoming_dmg = 0
        for foe_i, enemy in enumerate(combat.enemies):
            if not enemy.is_alive:
                continue
            m_name = str(getattr(enemy, "monster_id", f"ENEMY_{foe_i}")).upper()
            m_idx = len(entities)
            enemy_idx_to_ent[foe_i] = m_idx
            creature_to_ent[id(enemy)] = m_idx
            m_attrs: dict[str, float | int | str | bool] = {
                "pos": foe_i,
                "hp": int(enemy.current_hp),
                "max_hp": int(enemy.max_hp),
                "hp_ratio": enemy.current_hp / max(1, enemy.max_hp),
                "block": int(enemy.block),
                "impaled": is_enemy_impaled(enemy, combat),
            }
            entities.append(
                Entity(
                    kind="monster",
                    identity=m_name,
                    attributes=m_attrs,
                    owner_group=-1,
                )
            )
            identities[m_idx] = m_name

            # Enemy Powers
            for pw_id, pw_inst in enemy.powers.items():
                pw_name = getattr(pw_id, "name", str(pw_id)).upper()
                p_idx = len(entities)
                entities.append(
                    Entity(
                        kind="power",
                        identity=pw_name,
                        attributes={"amount": float(pw_inst.amount)},
                        effects=cat.power_effects(pw_name),
                        links=[("attached_to", m_idx)],
                        owner_group=-1,
                    )
                )
                identities[p_idx] = pw_name

            # Enemy Intents
            ai = combat.enemy_ais.get(enemy.combat_id)
            if ai is not None and getattr(ai, "current_move", None) is not None:
                for int_k, intent in enumerate(ai.current_move.intents):
                    it_name = getattr(intent.intent_type, "name", str(intent.intent_type)).upper()
                    dmg_val = int(getattr(intent, "damage", 0) or 0)
                    hits_val = max(1, int(getattr(intent, "hits", 1) or 1))
                    if "ATTACK" in it_name and dmg_val > 0:
                        shown_in = calculate_damage(dmg_val, enemy, players[ego_ent_idx] if combat is None else combat.combat_player_states[ego_ent_idx].creature, ValueProp.MOVE, combat)
                        total_incoming_dmg += max(0, int(shown_in)) * hits_val
                    else:
                        shown_in = 0
                    i_idx = len(entities)
                    entities.append(
                        Entity(
                            kind="intent",
                            identity=it_name,
                            attributes={
                                "slot": int_k,
                                "damage": shown_in,
                                "hits": hits_val,
                                "total_damage": shown_in * hits_val,
                            },
                            links=[("attached_to", m_idx)],
                            owner_group=-1,
                        )
                    )
                    identities[i_idx] = it_name
        entities[ego_ent_idx].attributes["incoming_damage"] = total_incoming_dmg
        ego_blk = int(entities[ego_ent_idx].attributes.get("block", 0))
        entities[ego_ent_idx].attributes["net_incoming_damage"] = max(0, total_incoming_dmg - ego_blk)
    else:
        # Non-combat macro screen: ALWAYS expose upcoming Act Map topology & Act Boss!
        coord_to_map_ent = _add_map_topology_entities(mgr, entities, identities, max_rows_ahead=4)

    # ------------------------------------------------------------------
    # 4. Determine Decision Type & Build Candidate Entities + Legal Actions
    # ------------------------------------------------------------------
    has_choice_action = any(a.get("action") in ("choose", "confirm_choice") for a in raw_actions)
    if has_choice_action:
        decision = "CARD_SELECT"
    elif mgr.phase == RunManager.PHASE_COMBAT:
        decision = "COMBAT"
    elif mgr.phase == RunManager.PHASE_MAP_CHOICE:
        decision = "MAP"
    elif mgr.phase == RunManager.PHASE_CARD_REWARD:
        decision = "CARD_REWARD"
    elif mgr.phase == RunManager.PHASE_SHOP:
        decision = "SHOP"
    elif mgr.phase == RunManager.PHASE_REST_SITE:
        decision = "REST_SITE"
    elif mgr.phase == RunManager.PHASE_BOSS_RELIC:
        decision = "BOSS_RELIC"
    else:
        decision = "EVENT"

    eera_actions: list[Action] = []
    ego_pstate = (
        next((s for s in combat.combat_player_states if s.player_state.player_id == acting_player_id), None)
        if combat is not None
        else None
    )

    for row_i, r_act in enumerate(raw_actions):
        atype = r_act.get("action", "")

        if atype == "play_card" and combat is not None and ego_pstate is not None:
            h_idx = int(r_act["hand_index"])
            src_ent = hand_card_to_ent.get((acting_player_id, h_idx))
            card_obj = ego_pstate.hand[h_idx]
            tgt_ent: int | None = None
            previews: list[int] = []

            t_idx = r_act.get("target_index")
            ttype = card_obj.target_type_for(ego_pstate.creature)
            if t_idx is not None and ttype == TargetType.ANY_ENEMY:
                tgt_ent = enemy_idx_to_ent.get(int(t_idx))
                foe = combat.enemies[int(t_idx)]
                d_prev = _preview_card_damage(card_obj, ego_pstate.creature, foe, combat)
                if d_prev is not None and src_ent is not None and tgt_ent is not None:
                    p_idx = len(entities)
                    entities.append(
                        Entity(
                            kind="parameter",
                            identity="DAMAGE_PREVIEW",
                            attributes={"base": d_prev[0], "shown": d_prev[1]},
                            links=[("of", src_ent), ("for", tgt_ent)],
                            owner_group=-1,
                            is_target_preview=True,
                        )
                    )
                    identities[p_idx] = "DAMAGE_PREVIEW"
                    previews.append(p_idx)
            elif t_idx is not None and ttype == TargetType.ANY_ALLY:
                allies = combat.get_player_allies_of(ego_pstate.creature)
                if 0 <= int(t_idx) < len(allies):
                    tgt_ent = creature_to_ent.get(id(allies[int(t_idx)]))
            elif ttype == TargetType.ALL_ENEMIES and src_ent is not None:
                alive_foes = [e for e in combat.enemies if e.is_alive]
                if alive_foes:
                    d_prev = _preview_card_damage(card_obj, ego_pstate.creature, alive_foes[0], combat)
                    if d_prev is not None:
                        p_idx = len(entities)
                        entities.append(
                            Entity(
                                kind="parameter",
                                identity="DAMAGE_PREVIEW",
                                attributes={"base": d_prev[0], "shown": d_prev[1] * len(alive_foes), "targets": len(alive_foes)},
                                links=[("of", src_ent), ("for", ego_ent_idx)],
                                owner_group=-1,
                                is_target_preview=True,
                            )
                        )
                        identities[p_idx] = "DAMAGE_PREVIEW"
                        previews.append(p_idx)

            # Block preview bound to self when card grants block
            if combat is not None and src_ent is not None and card_obj.base_block is not None:
                b_prev = _preview_card_block(card_obj, ego_pstate.creature, combat)
                if b_prev is not None:
                    p_idx = len(entities)
                    entities.append(
                        Entity(
                            kind="parameter",
                            identity="BLOCK_PREVIEW",
                            attributes={"base": b_prev[0], "shown": b_prev[1]},
                            links=[("of", src_ent), ("for", ego_ent_idx)],
                            owner_group=-1,
                            is_target_preview=True,
                        )
                    )
                    identities[p_idx] = "BLOCK_PREVIEW"
                    previews.append(p_idx)

            eera_actions.append(
                Action(
                    row=row_i,
                    verb="PLAY_CARD",
                    actor=ego_ent_idx,
                    source=src_ent,
                    target=tgt_ent,
                    previews=previews,
                    aux=int(r_act.get("cost", 0)),
                    engine_action=r_act,
                )
            )

        elif atype == "use_potion":
            slot_i = int(r_act.get("slot_index", 0))
            src_ent = potion_slot_to_ent.get((acting_player_id, slot_i))
            t_idx = r_act.get("target_index")
            tgt_ent = enemy_idx_to_ent.get(int(t_idx)) if t_idx is not None else None
            # Per EERA Section 4.2: potions do NOT bind separate target preview entities
            eera_actions.append(
                Action(
                    row=row_i,
                    verb="USE_POTION",
                    actor=ego_ent_idx,
                    source=src_ent,
                    target=tgt_ent,
                    previews=[],
                    aux=slot_i,
                    engine_action=r_act,
                )
            )

        elif atype in ("end_turn", "end_seat_turn"):
            opt_idx = len(entities)
            entities.append(
                Entity(
                    kind="option",
                    identity="END_TURN",
                    attributes={"role": "end_turn"},
                    links=[("owner", ego_ent_idx)],
                    owner_group=ego_ent_idx,
                )
            )
            identities[opt_idx] = "END_TURN"
            eera_actions.append(
                Action(
                    row=row_i,
                    verb="END_TURN",
                    actor=ego_ent_idx,
                    source=opt_idx,
                    engine_action=r_act,
                )
            )

        elif atype == "move":
            coord_raw = r_act["coord"]
            ck = (int(coord_raw[0]), int(coord_raw[1])) if isinstance(coord_raw, (tuple, list)) else (int(coord_raw.col), int(coord_raw.row))
            node_ent = coord_to_map_ent.get(ck)
            if node_ent is None:
                ptype = str(r_act.get("point_type", "MONSTER")).upper()
                node_ent = len(entities)
                entities.append(
                    Entity(
                        kind="map_node",
                        identity=ptype,
                        attributes={"room_type": ptype, "col": ck[0], "row": ck[1], "is_next_choice": True},
                        owner_group=-1,
                    )
                )
                identities[node_ent] = ptype
            eera_actions.append(
                Action(
                    row=row_i,
                    verb="TRAVEL",
                    actor=ego_ent_idx,
                    target=node_ent,
                    engine_action=r_act,
                )
            )

        elif atype in ("pick_card", "pick_card_bundle"):
            cname = str(r_act.get("card_id") or (r_act.get("card_ids") or ["UNKNOWN"])[0]).upper()
            upg = bool(r_act.get("upgraded") if not isinstance(r_act.get("upgraded"), list) else any(r_act.get("upgraded")))
            c_attrs = cat.card_static_attrs(cname, upgraded=upg)
            c_attrs.update({"zone": "REWARD_OFFER", "upgraded": upg, "offer_index": int(r_act.get("index", 0))})
            c_ent = len(entities)
            entities.append(
                Entity(
                    kind="card",
                    identity=cname,
                    attributes=c_attrs,
                    effects=cat.card_effects(cname, upgraded=upg),
                    owner_group=-1,
                )
            )
            identities[c_ent] = cname
            eera_actions.append(
                Action(
                    row=row_i,
                    verb="PICK_CARD",
                    actor=ego_ent_idx,
                    source=c_ent,
                    engine_action=r_act,
                )
            )

        elif atype == "reroll_card_reward":
            opt_ent = len(entities)
            entities.append(
                Entity(kind="option", identity="CONFIRM", attributes={"role": "reroll"}, owner_group=-1)
            )
            identities[opt_ent] = "CONFIRM"
            eera_actions.append(
                Action(row=row_i, verb="REROLL_REWARD", actor=ego_ent_idx, source=opt_ent, engine_action=r_act)
            )

        elif atype in ("skip", "skip_card_reward", "skip_potion", "skip_relic", "sacrifice_card_reward", "pick_potion", "pick_relic_reward", "collect"):
            ident = "CONFIRM" if atype in ("pick_potion", "pick_relic_reward", "collect") else "SKIP_REWARD"
            opt_ent = len(entities)
            entities.append(
                Entity(kind="option", identity=ident, attributes={"raw_type": atype}, owner_group=-1)
            )
            identities[opt_ent] = ident
            eera_actions.append(
                Action(
                    row=row_i,
                    verb="CONFIRM_CHOICE" if ident == "CONFIRM" else "SKIP_REWARD",
                    actor=ego_ent_idx,
                    source=opt_ent,
                    engine_action=r_act,
                )
            )

        elif atype == "pick_relic":
            rname = str(r_act.get("relic_id", "CIRCLET")).upper()
            r_ent = len(entities)
            entities.append(
                Entity(
                    kind="relic",
                    identity=rname,
                    attributes={"zone": "BOSS_RELIC_OFFER", "offer_index": int(r_act.get("index", 0))},
                    effects=cat.relic_effects(rname),
                    owner_group=-1,
                )
            )
            identities[r_ent] = rname
            eera_actions.append(
                Action(row=row_i, verb="PICK_BOSS_RELIC", actor=ego_ent_idx, source=r_ent, engine_action=r_act)
            )

        elif atype in ("buy_card", "buy_relic", "buy_potion"):
            price = int(r_act.get("price", 0))
            if atype == "buy_card":
                cname = str(r_act.get("card_id", "STRIKE_IRONCLAD")).upper()
                upg = bool(r_act.get("upgraded", False))
                attrs = cat.card_static_attrs(cname, upgraded=upg)
                attrs.update({"zone": "SHOP", "price": price, "on_sale": bool(r_act.get("on_sale", False))})
                item_ent = len(entities)
                entities.append(
                    Entity(kind="card", identity=cname, attributes=attrs, effects=cat.card_effects(cname, upgraded=upg), owner_group=-1)
                )
                identities[item_ent] = cname
            elif atype == "buy_relic":
                rname = str(r_act.get("relic_id", "CIRCLET")).upper()
                item_ent = len(entities)
                entities.append(
                    Entity(kind="relic", identity=rname, attributes={"zone": "SHOP", "price": price}, effects=cat.relic_effects(rname), owner_group=-1)
                )
                identities[item_ent] = rname
            else:
                pname = str(r_act.get("potion_id", "BlockPotion")).upper()
                attrs = cat.potion_static_attrs(pname)
                attrs.update({"zone": "SHOP", "price": price})
                item_ent = len(entities)
                entities.append(
                    Entity(kind="potion", identity=pname, attributes=attrs, owner_group=-1)
                )
                identities[item_ent] = pname
            shop_ent = len(entities)
            entities.append(
                Entity(
                    kind="shop_item",
                    identity="SHOP_CARD" if atype == "buy_card" else ("SHOP_RELIC" if atype == "buy_relic" else "SHOP_POTION"),
                    attributes={"price": price},
                    links=[("ref", item_ent)],
                    owner_group=-1,
                )
            )
            identities[shop_ent] = entities[shop_ent].identity
            eera_actions.append(
                Action(row=row_i, verb="BUY_ITEM", actor=ego_ent_idx, source=shop_ent, target=item_ent, aux=price, engine_action=r_act)
            )

        elif atype == "remove_card":
            price = int(r_act.get("price", 75))
            shop_ent = len(entities)
            entities.append(
                Entity(kind="shop_item", identity="SHOP_REMOVE", attributes={"price": price}, owner_group=-1)
            )
            identities[shop_ent] = "SHOP_REMOVE"
            eera_actions.append(
                Action(row=row_i, verb="REMOVE_CARD", actor=ego_ent_idx, source=shop_ent, aux=price, engine_action=r_act)
            )

        elif atype == "leave_shop":
            opt_ent = len(entities)
            entities.append(Entity(kind="option", identity="LEAVE_SHOP", attributes={"role": "leave_shop"}, owner_group=-1))
            identities[opt_ent] = "LEAVE_SHOP"
            eera_actions.append(
                Action(row=row_i, verb="LEAVE_SHOP", actor=ego_ent_idx, source=opt_ent, engine_action=r_act)
            )

        elif atype == "rest_option":
            oid = str(r_act.get("option_id", "heal")).lower()
            tgt_pid = r_act.get("target_player_id")
            tgt_seat = pid_to_seat_idx.get(int(tgt_pid), ego_ent_idx) if tgt_pid is not None else ego_ent_idx
            if oid == "heal":
                verb = "REST_HEAL"
                ident = "HEAL"
            elif oid == "smith":
                verb = "REST_SMITH"
                ident = "SMITH"
            elif oid == "mend":
                verb = "REST_MEND"
                ident = "MEND"
            else:
                verb = "REST_OTHER"
                ident = oid.upper()
            opt_ent = len(entities)
            entities.append(
                Entity(
                    kind="option",
                    identity=ident,
                    attributes={"option_id": oid},
                    links=[("for", tgt_seat)],
                    owner_group=-1,
                )
            )
            identities[opt_ent] = ident
            eera_actions.append(
                Action(row=row_i, verb=verb, actor=ego_ent_idx, source=opt_ent, target=tgt_seat, engine_action=r_act)
            )

        elif atype == "choose":
            cname = str(r_act.get("card_id", "")).upper()
            if cname:
                attrs = cat.card_static_attrs(cname, upgraded=False)
                attrs.update({
                    "zone": str(r_act.get("source_pile", "CHOICE")).upper(),
                    "selected": bool(r_act.get("selected", False)),
                    "choice_index": int(r_act.get("index", 0)),
                })
                c_ent = len(entities)
                entities.append(
                    Entity(kind="card", identity=cname, attributes=attrs, effects=cat.card_effects(cname), owner_group=ego_ent_idx)
                )
                identities[c_ent] = cname
                eera_actions.append(
                    Action(row=row_i, verb="CHOOSE_CARD", actor=ego_ent_idx, source=c_ent, engine_action=r_act)
                )
            else:
                opt_ent = len(entities)
                lbl = str(r_act.get("option_key") or r_act.get("label") or f"EVENT_OPT_{r_act.get('index', 0)}").upper()
                entities.append(
                    Entity(kind="option", identity=lbl, attributes={"index": int(r_act.get("index", 0))}, owner_group=-1)
                )
                identities[opt_ent] = lbl
                eera_actions.append(
                    Action(row=row_i, verb="CHOOSE_EVENT", actor=ego_ent_idx, source=opt_ent, engine_action=r_act)
                )

        elif atype == "confirm_choice":
            opt_ent = len(entities)
            entities.append(Entity(kind="option", identity="CONFIRM", attributes={"role": "confirm_choice"}, owner_group=ego_ent_idx))
            identities[opt_ent] = "CONFIRM"
            eera_actions.append(
                Action(row=row_i, verb="CONFIRM_CHOICE", actor=ego_ent_idx, source=opt_ent, engine_action=r_act)
            )

        else:
            # Generic event or fallback option
            lbl = str(r_act.get("option_id") or atype or "CONFIRM").upper()
            opt_ent = len(entities)
            entities.append(Entity(kind="option", identity=lbl, attributes={"raw_type": atype}, owner_group=-1))
            identities[opt_ent] = lbl
            eera_actions.append(
                Action(row=row_i, verb="CHOOSE_EVENT", actor=ego_ent_idx, source=opt_ent, engine_action=r_act)
            )

    obs = Observation(
        step=step_id,
        decision=decision,
        ego=ego_ent_idx,
        entities=entities,
        identities=identities,
        actions=eera_actions,
        n_players=n_players,
    )
    validate_bindings(obs)
    return obs


class EERASimEnv:
    """Unified EERA Training & Evaluation Environment (1-4P, All 6 Characters, A10).

    Supports three curriculum modes with identical EERA Observation output:
      - ``"combat"``: single combat episode (normal / elite / boss),
      - ``"act1"``: full Act 1 climb (terminates with win=True upon defeating Act 1 Boss),
      - ``"full_run"``: complete 3-act STS2 climb (official A10 panel benchmark mode).
    """

    def __init__(
        self,
        characters: Sequence[str] = ("Ironclad",),
        ascension_level: int = 10,
        mode: str = "full_run",
        max_steps: int = 750,
        catalog: EERACatalog | None = None,
    ) -> None:
        self.characters = tuple(characters)
        self.ascension_level = ascension_level
        self.mode = mode
        self.max_steps = max_steps
        self.catalog = catalog or get_default_eera_catalog()
        self.mgr: RunManager | None = None
        self.step_id: int = 0
        self._ended_seats_in_round: set[int] = set()
        self._last_round_num: int = -1

    def reset(
        self,
        seed: int | str = 0,
        characters: Sequence[str] | None = None,
        mode: str | None = None,
        combat_room_type: str = "MONSTER",
    ) -> Observation:
        if characters is not None:
            self.characters = tuple(characters)
        if mode is not None:
            self.mode = mode
        for ch in self.characters:
            if ch not in SUPPORTED_CHARACTER_IDS:
                raise ValueError(f"Unsupported character {ch!r}; valid: {SUPPORTED_CHARACTER_IDS}")

        self.step_id = 0
        self._ended_seats_in_round = set()
        self._last_round_num = -1
        self.mgr = RunManager(
            seed=seed,
            character_id=self.characters[0],
            ally_character_ids=self.characters[1:],
            ascension_level=self.ascension_level,
        )

        if self.mode == "combat":
            rtype = (
                RoomType.BOSS if combat_room_type == "BOSS"
                else (RoomType.ELITE if combat_room_type == "ELITE" else RoomType.MONSTER)
            )
            self.mgr._enter_combat(rtype)

        return self._advance_to_decision()

    def team_hp_fraction(self) -> float:
        assert self.mgr is not None
        combat = self.mgr.get_combat_state() if self.mgr.phase == RunManager.PHASE_COMBAT else None
        if combat is not None:
            cur = sum(max(0, s.creature.current_hp) for s in combat.combat_player_states)
            mx = sum(max(1, s.creature.max_hp) for s in combat.combat_player_states)
        else:
            cur = sum(max(0, p.current_hp) for p in self.mgr.run_state.players)
            mx = sum(max(1, p.max_hp) for p in self.mgr.run_state.players)
        return float(cur) / float(max(1, mx))

    def potential(self) -> float:
        """Smooth state potential Phi(s) for zero-bias potential-based reward shaping."""
        assert self.mgr is not None
        rs = self.mgr.run_state
        hp_frac = self.team_hp_fraction()
        if self.mode == "combat":
            combat = self.mgr.get_combat_state()
            if combat is None:
                return 0.5 * hp_frac
            foe_cur = sum(max(0, e.current_hp) for e in combat.enemies if e.is_alive)
            foe_max = sum(max(1, e.max_hp) for e in combat.enemies)
            foe_progress = 1.0 - (float(foe_cur) / float(max(1, foe_max)))
            return 0.35 * hp_frac + 0.35 * foe_progress
        floor_prog = float(rs.total_floor) / 51.0
        act_prog = float(rs.current_act_index) / 3.0
        return 0.55 * floor_prog + 0.20 * act_prog + 0.20 * hp_frac

    def _prepare_seat_actions(self) -> tuple[int, list[dict[str, Any]]]:
        """Determine acting player_id and clean legal actions without artificial select_player."""
        assert self.mgr is not None
        combat = self.mgr.get_combat_state() if self.mgr.phase == RunManager.PHASE_COMBAT else None
        if combat is None:
            self._ended_seats_in_round.clear()
            self._last_round_num = -1
            raw = self.mgr.get_available_actions()
            reward = getattr(self.mgr, "_current_reward", None)
            acting_pid = int(getattr(reward, "player_id", self.mgr.run_state.player.player_id))
            if acting_pid not in {p.player_id for p in self.mgr.run_state.players}:
                acting_pid = self.mgr.run_state.player.player_id
            return acting_pid, raw

        if combat.round_number != self._last_round_num:
            self._ended_seats_in_round.clear()
            self._last_round_num = combat.round_number

        alive_states = [
            s for s in combat.combat_player_states
            if s.creature.is_alive and getattr(s.creature, "is_player", False)
        ]
        if not alive_states:
            return self.mgr.run_state.player.player_id, []

        # Pick first alive seat that has not yet ended its turn this round
        active_state = next(
            (s for s in alive_states if s.player_state.player_id not in self._ended_seats_in_round),
            alive_states[-1],
        )
        active_pid = active_state.player_state.player_id
        if self.mgr._selected_combat_player_id != active_pid and len(alive_states) > 1:
            self.mgr.take_action({"action": "select_player", "player_id": active_pid})

        raw = [a for a in self.mgr.get_available_actions() if a.get("action") != "select_player"]
        # Replace end_turn with end_seat_turn if other alive teammates still haven't acted this round
        remaining_others = [
            s for s in alive_states
            if s.player_state.player_id != active_pid and s.player_state.player_id not in self._ended_seats_in_round
        ]
        if remaining_others:
            patched = []
            for a in raw:
                if a.get("action") == "end_turn":
                    patched.append({"action": "end_seat_turn", "player_id": active_pid})
                else:
                    patched.append(a)
            raw = patched
        return active_pid, raw

    def _is_terminal(self) -> tuple[bool, bool]:
        """Return (done, won) according to current curriculum mode."""
        assert self.mgr is not None
        rs = self.mgr.run_state
        if rs.is_over:
            return True, bool(rs.player_won)
        if self.mode == "combat":
            if self.mgr.phase != RunManager.PHASE_COMBAT:
                won = any(p.current_hp > 0 for p in rs.players)
                return True, won
        elif self.mode == "act1":
            if rs.current_act_index >= 1 or self.mgr.phase == RunManager.PHASE_BOSS_RELIC:
                return True, True
        if self.step_id >= self.max_steps:
            return True, False
        return False, False

    def _advance_to_decision(self) -> Observation:
        assert self.mgr is not None
        while True:
            done, _ = self._is_terminal()
            if done:
                # Build dummy terminal observation snapshot if needed
                acting_pid = self.mgr.run_state.player.player_id
                return build_eera_from_manager(
                    self.mgr,
                    self.step_id,
                    acting_pid,
                    [{"action": "end_turn"}],
                    catalog=self.catalog,
                )
            acting_pid, raw = self._prepare_seat_actions()
            if not raw:
                self.mgr.run_state.is_over = True
                continue
            # Auto-collect single non-decision treasure screen
            if len(raw) == 1 and raw[0].get("action") == "collect":
                self.mgr.take_action(raw[0])
                continue
            return build_eera_from_manager(
                self.mgr,
                self.step_id,
                acting_pid,
                raw,
                catalog=self.catalog,
            )

    def step(
        self,
        action_row: int,
        obs: Observation,
        shaping_scale: float = 1.0,
        gamma: float = 0.997,
    ) -> tuple[Observation, float, bool, dict[str, Any]]:
        assert self.mgr is not None
        if action_row < 0 or action_row >= len(obs.actions):
            raise IndexError(f"Action row {action_row} out of range for {len(obs.actions)} legal actions")

        phi_before = self.potential()
        chosen = obs.actions[action_row]
        eng_act = chosen.engine_action or {"action": "end_turn"}

        if eng_act.get("action") == "end_seat_turn":
            self._ended_seats_in_round.add(int(eng_act["player_id"]))
        else:
            if eng_act.get("action") == "end_turn":
                self._ended_seats_in_round.clear()
            self.mgr.take_action(eng_act)

        self.step_id += 1
        done, won = self._is_terminal()
        next_obs = self._advance_to_decision()
        done, won = self._is_terminal()

        if done:
            terminal_r = 1.0 if won else -0.20
            shaped_r = shaping_scale * (0.0 - phi_before) * 0.15
            reward = terminal_r + shaped_r
        else:
            phi_after = self.potential()
            reward = shaping_scale * (gamma * phi_after - phi_before) * 0.25

        rs = self.mgr.run_state
        info = {
            "won": won,
            "floor": int(rs.total_floor),
            "act": int(rs.current_act_index) + 1,
            "team_hp_frac": self.team_hp_fraction(),
            "decision": obs.decision,
            "characters": self.characters,
            "n_players": len(self.characters),
        }
        return next_obs, float(reward), done, info
