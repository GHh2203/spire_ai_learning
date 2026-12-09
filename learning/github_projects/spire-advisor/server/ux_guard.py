"""Fair-play, zero-win-rate-loss inference UX guard (v6) for Slay the Spire 2 RL agents.

Fixes four purely cosmetic / strictly-ordering artifacts of stateless RL policies:
  1. Poison-lethal instant EndTurn: when every alive enemy will already die to
     start-of-enemy-turn Poison (with zero revive/on-death hazards, zero player
     end-of-turn self-damage hazards, zero meta-scaling/heal cards in hand/draw,
     and zero cross-combat counter/heal relics), end turn instead of playing
     filler Strikes/Defends.
  2. Reward relic-before-card ordering: on a Rewards screen, whenever any of the
     six card-addition relics (BOOK_OF_FIVE_RINGS, LUCKY_FYSH, MOLTEN_EGG,
     TOXIC_EGG, FROZEN_EGG, FRESNEL_LENS — including wax versions) is offered
     and unclaimed, mask claiming CardReward / SpecialCardReward until those
     relic(s) are claimed (always falling back to the original choice if masking
     would leave zero legal actions).
  3. No redundant CardReward re-opens + post-relic 1-step pre-inference: on a
     Rewards screen, remember which CardReward slot(s) were already opened and
     skipped (along with the already-seen CardReward frame) per reward set.
     After claiming any other relic(s) on the same Rewards screen, run a 1-step
     pre-inference on the already-seen CardReward merged with the updated
     post-relic public state (re-evaluating once after each additional relic):
     if the model still chooses SKIP, keep the CardReward masked so it is never
     re-opened pointlessly; if the newly acquired relic changes the valuation so
     the model now picks a card/alternative, unblock re-opening.
  4. No pointless DiscardPotion (strictly player-visible Frame fields only):
     - REWARD: only allowed when a PotionReward is offered (and belt is full if
       seat info is present, and player does not own Sozu).
     - MAP / REST: never allowed.
     - SHOP: only allowed when the potion belt is full AND the shop has at least
       one stocked & affordable potion for sale (and no Sozu); potions bought
       during the current shop visit are never allowed to be discarded during
       that shop visit.
     - EVENT: never allowed on post-victory events (THE_ARCHITECT) or finished
       event pages; otherwise only allowed when the potion belt is full (and no
       Sozu) AND at least one clickable event option grants a potion.
     - COMBAT: never allowed.

Uses strictly public player-visible Frame fields only (100% fair-play).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping

import numpy as np


# --- v0.114.0 safety sets (all uppercase vocabulary entry names) ---

UNSAFE_ENEMY_POWERS = frozenset({
    "ADAPTABLE", "ADAPTABLE_POWER",
    "REATTACH", "REATTACH_POWER",
    "ILLUSION", "ILLUSION_POWER",
    "INFESTED", "INFESTED_POWER",
    "STOCK", "STOCK_POWER",
    "DIE_FOR_YOU", "DIE_FOR_YOU_POWER",
    "STEAM_ERUPTION", "STEAM_ERUPTION_POWER",
    "EXPLOSIVE", "EXPLOSIVE_POWER",
    "MAGIC_BOMB", "MAGIC_BOMB_POWER",
    "BUFFER", "BUFFER_POWER",
    "INTANGIBLE", "INTANGIBLE_POWER",
    "SLIPPERY", "SLIPPERY_POWER",
    "HARDENED_SHELL", "HARDENED_SHELL_POWER",
    "HARD_TO_KILL", "HARD_TO_KILL_POWER",
    "SANDPIT", "SANDPIT_POWER",
    "HEIST", "HEIST_POWER",
    "SWIPE", "SWIPE_POWER",
    "REVIVE", "REVIVE_POWER",
    "UNAWAKENED", "UNAWAKENED_POWER",
})

UNSAFE_PLAYER_POWERS = frozenset({
    "POISON", "POISON_POWER",
    "CONSTRICT", "CONSTRICT_POWER",
    "DOOM", "DOOM_POWER",
    "DEMISE", "DEMISE_POWER",
    "DISINTEGRATION", "DISINTEGRATION_POWER",
    "TAINTED", "TAINTED_POWER",
    "SANDPIT", "SANDPIT_POWER",
    "INSATIABLE_DOMINION", "INSATIABLE_DOMINION_POWER",
    "MAGIC_BOMB", "MAGIC_BOMB_POWER",
    "COMBUST", "COMBUST_POWER",
    "BRUTALITY", "BRUTALITY_POWER",
    "PLAGUE", "PLAGUE_POWER",
    "BLASPHEMY", "BLASPHEMY_POWER",
    "STRANGLE", "STRANGLE_POWER",
    "QUIETUS", "QUIETUS_POWER",
    "UNDERWORLD", "UNDERWORLD_POWER",
    "GRAVITY", "GRAVITY_POWER",
})

END_TURN_DAMAGE_CARDS = frozenset({
    "BAD_LUCK", "BECKON", "BURN", "DEBT", "DECAY", "INFECTION", "REGRET", "TOXIC", "WITHER",
})

META_OR_HEAL_CARDS = frozenset({
    "ALCHEMIZE", "FEED", "GENETIC_ALGORITHM", "HAND_OF_GREED", "NOT_YET",
    "SPOILS_MAP", "SPUR", "THE_HUNT", "WISH", "BANDAGE_UP", "BITE", "REAPER",
    "SELF_REPAIR", "LESSON_LEARNED", "RITUAL_DAGGER", "THE_SCYTHE",
    "BRIGHTEST_FLAME", "PROTECTOR", "SACRIFICE",
})

COUNTER_OR_HEAL_RELICS = frozenset({
    "BOOK_OF_FIVE_RINGS", "NUNCHAKU", "PEN_NIB", "IRON_CLUB", "TUNING_FORK",
    "BYRDPIP", "PAELS_LEGION", "RAZOR_TOOTH", "JOSS_PAPER", "INK_BOTTLE",
    "SUNDIAL", "HAPPY_FLOWER", "INCENSE_BURNER", "BIRD_FACED_URN",
})

# Post-victory events (AbstractRoom.IsVictoryRoom in sts2.dll v0.114.0)
POST_VICTORY_EVENTS = frozenset({
    "THE_ARCHITECT",
})

# Exhaustive STS2 v0.114.0 event option keys whose immediate effect grants a potion
# (audited across all 74 EventModel subclasses in sts2.dll; excludes combat/minigame
# options that only yield a PotionReward later on a dedicated REWARD screen).
EVENT_POTION_OPTION_KEYS = frozenset({
    "DROWNING_BEACON.pages.INITIAL.options.BOTTLE",
    "ENDLESS_CONVEYOR.pages.ALL.options.SUSPICIOUS_CONDIMENT",
    "POTION_COURIER.pages.INITIAL.options.GRAB_POTIONS",
    "POTION_COURIER.pages.INITIAL.options.RANSACK",
    "THE_LEGENDS_WERE_TRUE.pages.INITIAL.options.SLOWLY_FIND_AN_EXIT",
    "WAR_HISTORIAN_REPY.pages.INITIAL.options.UNLOCK_CHEST",
    "WELLSPRING.pages.INITIAL.options.BOTTLE",
    "WHISPERING_HOLLOW.pages.INITIAL.options.GOLD",
    "WUPPY_IN_TROUBLE.pages.INITIAL.options.IGNORE",
})

# Relics whose AfterObtained() grants potion(s) (used for Ancient RELIC_OPTION offers)
POTION_GRANTING_RELICS = frozenset({
    "ALCHEMICAL_COFFER",
    "CAULDRON",
    "LOST_COFFER",
    "NEOWS_SACRIFICE",
    "PHIAL_HOLSTER",
})

# Relics that block procuring potions (Hook.ShouldProcurePotion == false)
NO_POTION_PROCURE_RELICS = frozenset({
    "SOZU",
})

# Relics that trigger on / modify cards added to deck AFTER the relic is obtained.
# Both normal and wax versions share the same vocabulary RELIC_ID (with RelicFlag.WAX set in FLAGS).
REWARD_RELIC_BEFORE_CARD_RELICS = frozenset({
    "BOOK_OF_FIVE_RINGS",
    "LUCKY_FYSH",
    "MOLTEN_EGG",
    "TOXIC_EGG",
    "FROZEN_EGG",
    "FRESNEL_LENS",
})

# Relics whose OnRelicObtained / TryModifyCardRewardOptions(Late) / TryModifyCardRewardAlternatives
# hooks mutate already-generated CardReward offers or alternatives in-place on the same Rewards screen.
# Whenever any of these is newly acquired after a CardReward was skipped and cached, the cached
# CardReward frame is stale (cards, upgrades, enchantments, or alternatives changed) and must be
# invalidated rather than replayed for pre-inference.
CARD_REWARD_MUTATING_RELICS = frozenset({
    "MOLTEN_EGG",
    "TOXIC_EGG",
    "FROZEN_EGG",
    "FRESNEL_LENS",
    "GLITTER",
    "SILKEN_TRESS",
    "WING_CHARM",
    "SILVER_CRUCIBLE",
    "LAVA_LAMP",
    "LASTING_CANDY",
    "PAELS_WING",
})

# Relics whose gold-gain hooks trigger on Gold rewards (must be claimed before claiming Gold,
# unless acting seat already owns ECTOPLASM):
#   BOWLER_HAT:   "Gain 25% more Gold."
#   DRAGON_FRUIT: "Whenever you gain Gold, gain 1 Max HP."
REWARD_RELIC_BEFORE_GOLD_RELICS = frozenset({
    "BOWLER_HAT",
    "DRAGON_FRUIT",
})
GOLD_BLOCKING_RELICS = frozenset({
    "ECTOPLASM",
})

# Event options that should never be selected when another legal option exists
# (TRIAL.pages.REJECT.options.DOUBLE_DOWN opens the abandon-run confirmation / loops).
UNSAFE_EVENT_OPTION_KEYS = frozenset({
    "TRIAL.pages.REJECT.options.DOUBLE_DOWN",
})

# Relics matching spire/cycle.py (Batch 0/1/2) that legitimately reward discarding potions:
#   BELT_BUCKLE:    "+Dexterity while you have no Potions" — exempt in COMBAT only (immediate mid-combat trigger).
#   DELICATE_FROND: "At the start of each combat, fill all empty potion slots" — exempt outside COMBAT only.
#   PETRIFIED_TOAD: "At the start of each combat, procure a Potion-Shaped Rock" — exempt outside COMBAT only when belt full.
#   TINY_MAILBOX:   removed from REST exemption (opens a post-Heal REWARD screen with potion offers).
POTION_DISCARD_EXEMPT_COMBAT_RELICS = frozenset({
    "BELT_BUCKLE",
})
POTION_DISCARD_EXEMPT_NON_COMBAT_RELICS = frozenset({
    "DELICATE_FROND",
})
POTION_DISCARD_EXEMPT_NON_COMBAT_FULL_RELICS = frozenset({
    "PETRIFIED_TOAD",
})
POTION_DISCARD_EXEMPT_ALL_RELICS: frozenset[str] = frozenset()
POTION_DISCARD_EXEMPT_REST_RELICS: frozenset[str] = frozenset()


PreInferFn = Callable[[Any, int], np.ndarray | None]


def _fnv1a32_bytes(data: bytes | bytearray | memoryview) -> int:
    h = 2166136261
    for b in bytes(data):
        h = ((h ^ b) * 16777619) & 0xFFFFFFFF
    return h


def _extract_reward_type_ids(vocab: Any) -> dict[str, int] | None:
    if vocab is None:
        return None
    cats = getattr(vocab, "categories", None)
    if cats is None:
        return None
    rt_cat = cats.get("enum:RewardType")
    if rt_cat is None:
        return None
    out: dict[str, int] = {}
    for name, idx_val in rt_cat.index.items():
        low = str(name).lower()
        if low == "card":
            out["card"] = int(idx_val)
        elif low == "specialcard":
            out["special_card"] = int(idx_val)
        elif low == "potion":
            out["potion"] = int(idx_val)
        elif low == "relic":
            out["relic"] = int(idx_val)
        elif low == "gold":
            out["gold"] = int(idx_val)
    return out or None


def _rebuild_pub_parent_menu(
    rew_frame: Any,
    cr_frame: Any,
    S: Any,
    nc: int,
    reward_type_ids: Mapping[str, int] | None,
) -> np.ndarray:
    """Rebuild Table 26 (PUB_PARENT_MENU) for a pre-inference CARD_REWARD frame.

    Matches C# ``ObsEncoder.PublicV2.EncodePubParentMenu`` + ``FrameWriter.ComparePubParentMenu``:
      - Non-REWARD outer parent entries (e.g. Shop shelf behind Orrery, Rest options behind
        DreamCatcher/TinyMailbox) are preserved from ``cr_frame.pub_parent_menu``, with Shop
        AFFORDABLE / ShopPotion ENABLED flags refreshed against ``rew_frame``.
      - All ``PARENT_KIND == Kind.REWARD`` entries are rebuilt live from ``rew_frame``'s current
        unclaimed ``OptionKind.REWARD_ITEM`` rows (when ``reward_type_ids`` is available), or
        filtered against ``rew_frame``'s live ``REWARD_ITEM`` slot positions as a fallback when
        no vocab/reward_type_ids was supplied.
      - Rows are sorted strictly ascending by ``(PARENT_KIND, ITEM_KIND, SLOT_POS, VOCAB_CAT,
        VOCAB_ID, PRICE, AMOUNT)``, deduplicated by key, and capped at ``PUB_PARENT_MENU_MAX_ROWS``.
    """
    def _tbl(frame: Any, tid: int) -> np.ndarray:
        t = frame.tables[tid]
        if t is None:
            return np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32)
        return np.asarray(t, dtype=np.int32)

    acting_seat = int(rew_frame.gvals[int(S.G.ACTING_SEAT)])
    if acting_seat < 0:
        acting_seat = 0

    rew_seats = _tbl(rew_frame, int(S.Table.SEATS))
    rew_opts = _tbl(rew_frame, int(S.Table.OPTIONS))
    rew_relics = _tbl(rew_frame, int(S.Table.RELICS))
    rew_potions = _tbl(rew_frame, int(S.Table.POTIONS))
    rew_refs = _tbl(rew_frame, int(S.Table.REFS))

    cur_gold: int | None = None
    seat_has_open_pot: bool | None = None
    if len(rew_seats) > 0:
        srow = None
        for si in range(len(rew_seats)):
            if int(rew_seats[si, int(S.SeatCol.SEAT)]) == acting_seat:
                srow = rew_seats[si]
                break
        if srow is None:
            srow = rew_seats[min(acting_seat, len(rew_seats) - 1)]
        cur_gold = int(srow[int(S.SeatCol.GOLD)])
        pot_slots = int(srow[int(S.SeatCol.POTION_SLOTS)])
        if pot_slots > 0:
            owned_zone = int(S.ItemZone.OWNED)
            owned_pots = sum(
                1
                for pi in range(len(rew_potions))
                if int(rew_potions[pi, int(S.PotionCol.ZONE)]) == owned_zone
                and int(rew_potions[pi, int(S.PotionCol.SEAT)]) == acting_seat
            )
            seat_has_open_pot = owned_pots < pot_slots

    rew_kind_int = int(S.Kind.REWARD)
    shop_kind_int = int(S.Kind.SHOP)
    rew_item_kind = int(S.OptionKind.REWARD_ITEM)
    locked_flag = int(S.OptionFlag.LOCKED)
    fl_pending = int(S.PubParentMenuFlag.PENDING)
    fl_enabled = int(S.PubParentMenuFlag.ENABLED)
    fl_affordable = int(S.PubParentMenuFlag.AFFORDABLE)

    ppm_rows: list[np.ndarray] = []

    # 1. Preserve non-REWARD outer parent menu rows (e.g. Shop behind Orrery) from cr_frame
    cr_ppm = getattr(cr_frame, "pub_parent_menu", None)
    if cr_ppm is not None and len(cr_ppm) > 0:
        for i in range(len(cr_ppm)):
            if int(cr_ppm[i, int(S.PubParentMenuCol.PARENT_KIND)]) == rew_kind_int:
                continue
            row = np.asarray(cr_ppm[i], dtype=np.int32).copy()
            if int(row[int(S.PubParentMenuCol.PARENT_KIND)]) == shop_kind_int:
                price = int(row[int(S.PubParentMenuCol.PRICE)])
                if cur_gold is not None and price >= 0:
                    fl = int(row[int(S.PubParentMenuCol.FLAGS)])
                    if cur_gold >= price:
                        fl |= fl_affordable
                    else:
                        fl &= ~fl_affordable
                    row[int(S.PubParentMenuCol.FLAGS)] = fl
                if (
                    int(row[int(S.PubParentMenuCol.ITEM_KIND)]) == int(S.PubParentMenuItemKind.SHOP_POTION)
                    and seat_has_open_pot is not None
                ):
                    fl = int(row[int(S.PubParentMenuCol.FLAGS)])
                    if seat_has_open_pot:
                        fl |= fl_enabled
                    else:
                        fl &= ~fl_enabled
                    row[int(S.PubParentMenuCol.FLAGS)] = fl
            ppm_rows.append(row)

    # 2. Rebuild live Kind.REWARD parent rows from rew_frame
    if reward_type_ids is not None:
        rid_card = int(reward_type_ids.get("card", -1))
        rid_spec = int(reward_type_ids.get("special_card", -1))
        rid_relic = int(reward_type_ids.get("relic", -1))
        rid_potion = int(reward_type_ids.get("potion", -1))
        rid_gold = int(reward_type_ids.get("gold", -1))
        t_rel = int(S.Table.RELICS)
        t_pot = int(S.Table.POTIONS)
        ref_cat_rel = int(S.RefCategory.RELIC)
        ref_cat_pot = int(S.RefCategory.POTION)
        for oi in range(len(rew_opts)):
            if int(rew_opts[oi, int(S.OptionCol.KIND)]) != rew_item_kind:
                continue
            if int(rew_opts[oi, int(S.OptionCol.SEAT)]) != acting_seat:
                continue
            slot_pos = max(0, min(63, int(rew_opts[oi, int(S.OptionCol.POS)])))
            rk = int(rew_opts[oi, int(S.OptionCol.KEY_ID)])
            if rid_relic >= 0 and rk == rid_relic:
                vid = 0
                rt = int(rew_opts[oi, int(S.OptionCol.REF_TABLE)])
                rr = int(rew_opts[oi, int(S.OptionCol.REF_ROW)])
                if rt == t_rel and 0 <= rr < len(rew_relics):
                    vid = int(rew_relics[rr, int(S.RelicCol.RELIC_ID)])
                elif len(rew_refs) > 0:
                    roff = int(rew_opts[oi, int(S.OptionCol.REF_OFF)])
                    rcnt = int(rew_opts[oi, int(S.OptionCol.REF_CNT)])
                    if roff >= 0 and rcnt > 0:
                        for ri in range(roff, min(roff + rcnt, len(rew_refs))):
                            if int(rew_refs[ri, int(S.RefCol.CATEGORY)]) == ref_cat_rel:
                                vid = int(rew_refs[ri, int(S.RefCol.VOCAB_ID)])
                                break
                if vid > 0:
                    ppm_rows.append(np.array([
                        rew_kind_int,
                        int(S.PubParentMenuItemKind.REWARD_RELIC),
                        int(S.PubParentMenuVocabCat.RELIC),
                        vid,
                        -1,
                        -1,
                        fl_pending | fl_enabled,
                        slot_pos,
                    ], dtype=np.int32))
            elif rid_potion >= 0 and rk == rid_potion:
                vid = 0
                rt = int(rew_opts[oi, int(S.OptionCol.REF_TABLE)])
                rr = int(rew_opts[oi, int(S.OptionCol.REF_ROW)])
                if rt == t_pot and 0 <= rr < len(rew_potions):
                    vid = int(rew_potions[rr, int(S.PotionCol.POTION_ID)])
                elif len(rew_refs) > 0:
                    roff = int(rew_opts[oi, int(S.OptionCol.REF_OFF)])
                    rcnt = int(rew_opts[oi, int(S.OptionCol.REF_CNT)])
                    if roff >= 0 and rcnt > 0:
                        for ri in range(roff, min(roff + rcnt, len(rew_refs))):
                            if int(rew_refs[ri, int(S.RefCol.CATEGORY)]) == ref_cat_pot:
                                vid = int(rew_refs[ri, int(S.RefCol.VOCAB_ID)])
                                break
                if vid > 0:
                    is_locked = (int(rew_opts[oi, int(S.OptionCol.FLAGS)]) & locked_flag) != 0
                    fl = fl_pending | (0 if is_locked else fl_enabled)
                    ppm_rows.append(np.array([
                        rew_kind_int,
                        int(S.PubParentMenuItemKind.REWARD_POTION),
                        int(S.PubParentMenuVocabCat.POTION),
                        vid,
                        -1,
                        -1,
                        fl,
                        slot_pos,
                    ], dtype=np.int32))
            elif rid_gold >= 0 and rk == rid_gold:
                amt = max(0, int(rew_opts[oi, int(S.OptionCol.AMOUNT)]))
                ppm_rows.append(np.array([
                    rew_kind_int,
                    int(S.PubParentMenuItemKind.REWARD_GOLD),
                    int(S.PubParentMenuVocabCat.NONE),
                    0,
                    -1,
                    amt,
                    fl_pending | fl_enabled,
                    slot_pos,
                ], dtype=np.int32))
            elif (rid_card >= 0 and rk == rid_card) or (rid_spec >= 0 and rk == rid_spec):
                ppm_rows.append(np.array([
                    rew_kind_int,
                    int(S.PubParentMenuItemKind.REWARD_CARD_PACK),
                    int(S.PubParentMenuVocabCat.NONE),
                    0,
                    -1,
                    -1,
                    fl_pending | fl_enabled,
                    slot_pos,
                ], dtype=np.int32))
    elif cr_ppm is not None and len(cr_ppm) > 0:
        # Fallback without vocab/reward_type_ids: keep only cr_ppm REWARD rows whose SLOT_POS
        # is still present as an unclaimed REWARD_ITEM on rew_frame, updating POTION ENABLED.
        live_opt_by_pos: dict[int, int] = {}
        for oi in range(len(rew_opts)):
            if (
                int(rew_opts[oi, int(S.OptionCol.KIND)]) == rew_item_kind
                and int(rew_opts[oi, int(S.OptionCol.SEAT)]) == acting_seat
            ):
                sp = max(0, min(63, int(rew_opts[oi, int(S.OptionCol.POS)])))
                live_opt_by_pos.setdefault(sp, oi)
        for i in range(len(cr_ppm)):
            if int(cr_ppm[i, int(S.PubParentMenuCol.PARENT_KIND)]) != rew_kind_int:
                continue
            sp = int(cr_ppm[i, int(S.PubParentMenuCol.SLOT_POS)])
            oi = live_opt_by_pos.get(sp)
            if oi is None:
                continue
            row = np.asarray(cr_ppm[i], dtype=np.int32).copy()
            ik = int(row[int(S.PubParentMenuCol.ITEM_KIND)])
            if ik == int(S.PubParentMenuItemKind.REWARD_POTION):
                is_locked = (int(rew_opts[oi, int(S.OptionCol.FLAGS)]) & locked_flag) != 0
                row[int(S.PubParentMenuCol.FLAGS)] = fl_pending | (0 if is_locked else fl_enabled)
            ppm_rows.append(row)

    if not ppm_rows:
        return np.zeros((0, nc), dtype="<i4")

    ppm_arr = np.stack(ppm_rows, axis=0).astype("<i4", copy=False)
    # Strictly ascending by (PARENT_KIND, ITEM_KIND, SLOT_POS, VOCAB_CAT, VOCAB_ID, PRICE, AMOUNT)
    ppm_order = np.lexsort((
        ppm_arr[:, int(S.PubParentMenuCol.AMOUNT)],
        ppm_arr[:, int(S.PubParentMenuCol.PRICE)],
        ppm_arr[:, int(S.PubParentMenuCol.VOCAB_ID)],
        ppm_arr[:, int(S.PubParentMenuCol.VOCAB_CAT)],
        ppm_arr[:, int(S.PubParentMenuCol.SLOT_POS)],
        ppm_arr[:, int(S.PubParentMenuCol.ITEM_KIND)],
        ppm_arr[:, int(S.PubParentMenuCol.PARENT_KIND)],
    ))
    ppm_arr = ppm_arr[ppm_order]
    if len(ppm_arr) > 1:
        key_cols = (
            int(S.PubParentMenuCol.PARENT_KIND),
            int(S.PubParentMenuCol.ITEM_KIND),
            int(S.PubParentMenuCol.SLOT_POS),
            int(S.PubParentMenuCol.VOCAB_CAT),
            int(S.PubParentMenuCol.VOCAB_ID),
            int(S.PubParentMenuCol.PRICE),
            int(S.PubParentMenuCol.AMOUNT),
        )
        keep = [0]
        for i in range(1, len(ppm_arr)):
            if any(int(ppm_arr[i, c]) != int(ppm_arr[keep[-1], c]) for c in key_cols):
                keep.append(i)
        ppm_arr = ppm_arr[keep]
    max_rows = int(getattr(S, "PUB_PARENT_MENU_MAX_ROWS", 64))
    if len(ppm_arr) > max_rows:
        ppm_arr = ppm_arr[:max_rows]
    return np.ascontiguousarray(ppm_arr, dtype="<i4")


def build_card_reward_preinfer_frame(
    rew_frame: Any,
    cr_frame: Any,
    S: Any,
    *,
    vocab: Any = None,
    reward_type_ids: Mapping[str, int] | None = None,
) -> Any | None:
    """Synthesize a schema-valid CARD_REWARD Frame combining:
      - Current post-relic player/run state from ``rew_frame`` (SEATS, owned DECK cards,
        owned RELICS, owned POTIONS, MAP, GLOBAL run stats, live PUB_PARENT_MENU, and other
        extension trailers), and
      - The already-observed CardReward offer from ``cr_frame`` (Zone.OFFER cards,
        OptionKind.CARD_REWARD_ALT options, CARD_REWARD_FLAGS, and CARD_REWARD ACTIONS).

    Uses strictly public information already shown on screen. Supports both real binary
    ``spire.proto.Frame`` objects (packed and re-parsed via ``parse_frame`` so native C
    tokenizers work seamlessly) and lightweight ``SimpleNamespace`` mock frames in unit tests.
    """
    eff_reward_type_ids = reward_type_ids if reward_type_ids is not None else _extract_reward_type_ids(vocab)
    has_payload = hasattr(rew_frame, "payload") and hasattr(cr_frame, "payload")

    def _tbl(frame: Any, tid: int) -> np.ndarray:
        t = frame.tables[tid]
        if t is None:
            return np.zeros((0, int(S.N_COLS[tid])), dtype=np.int32)
        return np.asarray(t, dtype=np.int32)

    # 1. GLOBAL vector: start from current post-relic rew_frame, set CARD_REWARD fields from cr_frame
    gvals = np.array(rew_frame.gvals, dtype=np.int32, copy=True)
    cr_g = cr_frame.gvals
    gvals[int(S.G.KIND)] = int(cr_g[int(S.G.KIND)])
    gvals[int(S.G.KIND_SUB)] = int(cr_g[int(S.G.KIND_SUB)])
    gvals[int(S.G.REWARD_FLAGS)] = 0
    gvals[int(S.G.CARD_REWARD_FLAGS)] = int(cr_g[int(S.G.CARD_REWARD_FLAGS)])

    # 2. Direct post-relic tables from rew_frame
    seats = _tbl(rew_frame, int(S.Table.SEATS)).copy()
    creatures = _tbl(rew_frame, int(S.Table.CREATURES)).copy()
    powers = _tbl(rew_frame, int(S.Table.POWERS)).copy()
    intents = _tbl(rew_frame, int(S.Table.INTENTS)).copy()
    orbs = _tbl(rew_frame, int(S.Table.ORBS)).copy()
    arrows = _tbl(rew_frame, int(S.Table.ARROWS)).copy()
    map_nodes = _tbl(rew_frame, int(S.Table.MAP_NODES)).copy()
    map_edges = _tbl(rew_frame, int(S.Table.MAP_EDGES)).copy()

    # 3. CARDS: post-relic non-OFFER cards from rew_frame + already-seen OFFER cards from cr_frame
    rew_cards = _tbl(rew_frame, int(S.Table.CARDS))
    cr_cards = _tbl(cr_frame, int(S.Table.CARDS))
    offer_zone = int(S.Zone.OFFER)

    rew_keep_idx = [i for i in range(len(rew_cards)) if int(rew_cards[i, int(S.CardCol.ZONE)]) != offer_zone]
    cr_offer_idx = [i for i in range(len(cr_cards)) if int(cr_cards[i, int(S.CardCol.ZONE)]) == offer_zone]

    rew_card_map: dict[int, int] = {}
    cr_card_map: dict[int, int] = {}
    card_rows: list[np.ndarray] = []
    for old_i in rew_keep_idx:
        rew_card_map[old_i] = len(card_rows)
        card_rows.append(rew_cards[old_i].copy())
    for old_i in cr_offer_idx:
        cr_card_map[old_i] = len(card_rows)
        card_rows.append(cr_cards[old_i].copy())
    cards = (
        np.stack(card_rows, axis=0).astype(np.int32, copy=False)
        if card_rows
        else np.zeros((0, int(S.N_COLS[int(S.Table.CARDS)])), dtype=np.int32)
    )
    # Remap any non-negative LINK_ROW pointers inside CARDS
    if len(cards) > 0:
        for old_i, new_i in rew_card_map.items():
            lr = int(cards[new_i, int(S.CardCol.LINK_ROW)])
            if lr >= 0:
                cards[new_i, int(S.CardCol.LINK_ROW)] = rew_card_map.get(lr, -1)
        for old_i, new_i in cr_card_map.items():
            lr = int(cards[new_i, int(S.CardCol.LINK_ROW)])
            if lr >= 0:
                cards[new_i, int(S.CardCol.LINK_ROW)] = cr_card_map.get(lr, -1)

    # 4. RELICS: post-relic OWNED relics from rew_frame (exclude uncollected OFFER rewards)
    rew_relics = _tbl(rew_frame, int(S.Table.RELICS))
    owned_zone = int(S.ItemZone.OWNED)
    rew_relic_keep = [i for i in range(len(rew_relics)) if int(rew_relics[i, int(S.RelicCol.ZONE)]) == owned_zone]
    rew_relic_map = {old_i: new_i for new_i, old_i in enumerate(rew_relic_keep)}
    relics = (
        rew_relics[rew_relic_keep].copy()
        if rew_relic_keep
        else np.zeros((0, int(S.N_COLS[int(S.Table.RELICS)])), dtype=np.int32)
    )

    # 5. POTIONS: post-relic OWNED potions from rew_frame (exclude uncollected OFFER rewards)
    rew_potions = _tbl(rew_frame, int(S.Table.POTIONS))
    rew_potion_keep = [i for i in range(len(rew_potions)) if int(rew_potions[i, int(S.PotionCol.ZONE)]) == owned_zone]
    rew_potion_map = {old_i: new_i for new_i, old_i in enumerate(rew_potion_keep)}
    potions = (
        rew_potions[rew_potion_keep].copy()
        if rew_potion_keep
        else np.zeros((0, int(S.N_COLS[int(S.Table.POTIONS)])), dtype=np.int32)
    )

    # 6. OPTIONS / REFS / CELLS from cr_frame (CardReward alternatives like SKIP / REROLL)
    t_cards = int(S.Table.CARDS)
    t_powers = int(S.Table.POWERS)
    t_relics = int(S.Table.RELICS)
    t_potions = int(S.Table.POTIONS)
    t_options = int(S.Table.OPTIONS)

    # Helpers to remap any dynamic REF/ENT pointers from cr_frame into merged tables
    relic_row_by_key: dict[tuple[int, int], int] = {}
    for nr in range(len(relics)):
        key = (int(relics[nr, int(S.RelicCol.SEAT)]), int(relics[nr, int(S.RelicCol.RELIC_ID)]))
        relic_row_by_key.setdefault(key, nr)
    cr_relics = _tbl(cr_frame, t_relics)

    potion_row_by_key: dict[tuple[int, int], int] = {}
    for np_i in range(len(potions)):
        key = (int(potions[np_i, int(S.PotionCol.SEAT)]), int(potions[np_i, int(S.PotionCol.SLOT)]))
        potion_row_by_key.setdefault(key, np_i)
    cr_potions = _tbl(cr_frame, t_potions)

    def _remap_cr_dyn_ref(tbl_id: int, row_id: int) -> tuple[int, int]:
        if tbl_id < 0 or row_id < 0:
            return tbl_id, row_id
        if tbl_id == t_cards:
            mapped = cr_card_map.get(row_id)
            return (t_cards, mapped) if mapped is not None else (-1, -1)
        if tbl_id == t_relics:
            if 0 <= row_id < len(cr_relics):
                key = (int(cr_relics[row_id, int(S.RelicCol.SEAT)]), int(cr_relics[row_id, int(S.RelicCol.RELIC_ID)]))
                mapped = relic_row_by_key.get(key)
                if mapped is not None:
                    return t_relics, mapped
            return -1, -1
        if tbl_id == t_potions:
            if 0 <= row_id < len(cr_potions):
                key = (int(cr_potions[row_id, int(S.PotionCol.SEAT)]), int(cr_potions[row_id, int(S.PotionCol.SLOT)]))
                mapped = potion_row_by_key.get(key)
                if mapped is not None:
                    return t_potions, mapped
            return -1, -1
        return tbl_id, row_id

    options = _tbl(cr_frame, t_options).copy()
    for oi in range(len(options)):
        rt, rr = _remap_cr_dyn_ref(
            int(options[oi, int(S.OptionCol.REF_TABLE)]),
            int(options[oi, int(S.OptionCol.REF_ROW)]),
        )
        options[oi, int(S.OptionCol.REF_TABLE)] = rt
        options[oi, int(S.OptionCol.REF_ROW)] = rr

    refs = _tbl(cr_frame, int(S.Table.REFS)).copy()
    for ri in range(len(refs)):
        et, er = _remap_cr_dyn_ref(
            int(refs[ri, int(S.RefCol.ENT_TABLE)]),
            int(refs[ri, int(S.RefCol.ENT_ROW)]),
        )
        refs[ri, int(S.RefCol.ENT_TABLE)] = et
        refs[ri, int(S.RefCol.ENT_ROW)] = er

    cells = _tbl(cr_frame, int(S.Table.CELLS)).copy()

    # 7. VARS: merge kept owner rows from rew_frame + OFFER cards & OPTIONS from cr_frame,
    #    sort canonically, and rebuild CSR (VAR_OFF, VAR_CNT) on all variable-owning tables.

    var_rows: list[np.ndarray] = []
    rew_vars = _tbl(rew_frame, int(S.Table.VARS))
    for i in range(len(rew_vars)):
        ot = int(rew_vars[i, int(S.VarCol.OWNER_TABLE)])
        orow = int(rew_vars[i, int(S.VarCol.OWNER_ROW)])
        if ot == t_cards and orow in rew_card_map:
            row = rew_vars[i].copy()
            row[int(S.VarCol.OWNER_ROW)] = rew_card_map[orow]
            var_rows.append(row)
        elif ot == t_relics and orow in rew_relic_map:
            row = rew_vars[i].copy()
            row[int(S.VarCol.OWNER_ROW)] = rew_relic_map[orow]
            var_rows.append(row)
        elif ot == t_potions and orow in rew_potion_map:
            row = rew_vars[i].copy()
            row[int(S.VarCol.OWNER_ROW)] = rew_potion_map[orow]
            var_rows.append(row)
        elif ot == t_powers:
            var_rows.append(rew_vars[i].copy())

    cr_vars = _tbl(cr_frame, int(S.Table.VARS))
    for i in range(len(cr_vars)):
        ot = int(cr_vars[i, int(S.VarCol.OWNER_TABLE)])
        orow = int(cr_vars[i, int(S.VarCol.OWNER_ROW)])
        if ot == t_cards and orow in cr_card_map:
            row = cr_vars[i].copy()
            row[int(S.VarCol.OWNER_ROW)] = cr_card_map[orow]
            var_rows.append(row)
        elif ot == t_options:
            var_rows.append(cr_vars[i].copy())

    if var_rows:
        vars_arr = np.stack(var_rows, axis=0).astype(np.int32, copy=False)
        order = np.lexsort((
            vars_arr[:, int(S.VarCol.VAR_ID)],
            vars_arr[:, int(S.VarCol.TARGET_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_ROW)],
            vars_arr[:, int(S.VarCol.OWNER_TABLE)],
        ))
        vars_arr = np.ascontiguousarray(vars_arr[order], dtype=np.int32)
    else:
        vars_arr = np.zeros((0, int(S.N_COLS[int(S.Table.VARS)])), dtype=np.int32)

    owner_specs = (
        (t_cards, cards, int(S.CardCol.VAR_OFF), int(S.CardCol.VAR_CNT)),
        (t_powers, powers, int(S.PowerCol.VAR_OFF), int(S.PowerCol.VAR_CNT)),
        (t_relics, relics, int(S.RelicCol.VAR_OFF), int(S.RelicCol.VAR_CNT)),
        (t_potions, potions, int(S.PotionCol.VAR_OFF), int(S.PotionCol.VAR_CNT)),
        (t_options, options, int(S.OptionCol.VAR_OFF), int(S.OptionCol.VAR_CNT)),
    )
    owner_lookup = {tid: (arr, off_c, cnt_c) for tid, arr, off_c, cnt_c in owner_specs}
    for _, arr, off_c, cnt_c in owner_specs:
        if len(arr) > 0:
            arr[:, off_c] = -1
            arr[:, cnt_c] = 0

    if len(vars_arr) > 0:
        n_v = len(vars_arr)
        i = 0
        while i < n_v:
            ot = int(vars_arr[i, int(S.VarCol.OWNER_TABLE)])
            orow = int(vars_arr[i, int(S.VarCol.OWNER_ROW)])
            j = i + 1
            while (
                j < n_v
                and int(vars_arr[j, int(S.VarCol.OWNER_TABLE)]) == ot
                and int(vars_arr[j, int(S.VarCol.OWNER_ROW)]) == orow
            ):
                j += 1
            spec = owner_lookup.get(ot)
            if spec is not None:
                arr, off_c, cnt_c = spec
                if 0 <= orow < len(arr):
                    arr[orow, off_c] = i
                    arr[orow, cnt_c] = j - i
            i = j

    # 8. ACTIONS from cr_frame (CARDS/OPTIONS/SKIP) with SRC_ROW remapped to merged CARDS,
    #    plus current post-relic DISCARD_POTION actions from rew_frame if cr_frame permitted potion actions.
    cr_acts = _tbl(cr_frame, int(S.Table.ACTIONS))
    act_rows: list[np.ndarray] = []
    cr_had_potion_act = False
    for i in range(len(cr_acts)):
        row = cr_acts[i].copy()
        stbl = int(row[int(S.ActionCol.SRC_TABLE)])
        srow = int(row[int(S.ActionCol.SRC_ROW)])
        if stbl == t_cards:
            if srow not in cr_card_map:
                continue
            row[int(S.ActionCol.SRC_ROW)] = cr_card_map[srow]
        elif stbl == t_potions:
            cr_had_potion_act = True
            continue
        act_rows.append(row)
    if cr_had_potion_act:
        rew_acts = _tbl(rew_frame, int(S.Table.ACTIONS))
        discard_verb = int(S.Verb.DISCARD_POTION)
        for i in range(len(rew_acts)):
            if (
                int(rew_acts[i, int(S.ActionCol.VERB)]) == discard_verb
                and int(rew_acts[i, int(S.ActionCol.SRC_TABLE)]) == t_potions
            ):
                srow = int(rew_acts[i, int(S.ActionCol.SRC_ROW)])
                if srow in rew_potion_map:
                    row = rew_acts[i].copy()
                    row[int(S.ActionCol.SRC_ROW)] = rew_potion_map[srow]
                    act_rows.append(row)
    if not act_rows:
        return None
    actions = np.stack(act_rows, axis=0).astype(np.int32, copy=False)
    sort_cols = [int(c) for c in S.ACTION_SORT_COLS]
    act_order = np.lexsort(tuple(actions[:, c] for c in reversed(sort_cols)))
    actions = np.ascontiguousarray(actions[act_order], dtype=np.int32)

    tables_list: list[np.ndarray] = [
        seats,
        cards,
        vars_arr,
        creatures,
        powers,
        intents,
        relics,
        potions,
        orbs,
        arrows,
        map_nodes,
        map_edges,
        options,
        refs,
        cells,
        actions,
    ]

    if not has_payload:
        ppm_ncols = int(getattr(S, "PUB_PARENT_MENU_N_COLS", 8))
        rebuilt_ppm = None
        if (
            getattr(rew_frame, "pub_parent_menu", None) is not None
            or getattr(cr_frame, "pub_parent_menu", None) is not None
            or eff_reward_type_ids is not None
        ):
            rebuilt_ppm = _rebuild_pub_parent_menu(rew_frame, cr_frame, S, ppm_ncols, eff_reward_type_ids)
        return SimpleNamespace(
            gvals=gvals,
            tables=tables_list,
            episode_id=int(getattr(rew_frame, "episode_id", -1)),
            step_id=int(getattr(rew_frame, "step_id", 0)) + 1,
            n_actions=len(actions),
            pub_parent_menu=rebuilt_ppm,
        )

    # 9. Pack a full schema-valid binary Frame (preserving rew_frame's extension trailers)
    from spire.proto import parse_frame

    n_v1 = int(S.N_TABLES)
    data_off = int(S.DATA_OFFSET)
    word = int(S.WORD)
    dir_stride = int(S.DIR_STRIDE)

    # Compute v1 table payload sizes, offsets, and FNV-1a hashes
    v1_bytes: list[bytes] = []
    dir_arr = np.zeros((n_v1, dir_stride), dtype=np.int32)
    cur_off = data_off
    for tid in range(n_v1):
        arr = np.ascontiguousarray(tables_list[tid], dtype="<i4")
        raw_b = arr.tobytes()
        h32 = _fnv1a32_bytes(raw_b)
        h_i32 = h32 - (1 << 32) if h32 >= (1 << 31) else h32
        dir_arr[tid, 0] = tid
        dir_arr[tid, 1] = arr.shape[0]
        dir_arr[tid, 2] = int(S.N_COLS[tid])
        dir_arr[tid, 3] = cur_off
        dir_arr[tid, 4] = h_i32
        v1_bytes.append(raw_b)
        cur_off += len(raw_b)

    new_x0 = cur_off

    # Copy extension trailers (FORECAST / TURN / FOE / ROUTE / STRUCT_REF / HDRAW) from rew_frame,
    # rebuilding STRUCT_REF (Table 20, 7 cols) when present and recomputing sequential offsets.
    orig_hdr = np.array(rew_frame.header, dtype=np.int32, copy=True)
    n_tab_total = int(orig_hdr[int(S.H.N_TABLES)])
    trailer_bytes = bytearray()
    if n_tab_total > n_v1:
        old_x0 = data_off + sum(
            int(r) * int(c) * word for r, c in zip(rew_frame.rows, S.N_COLS) if int(r) > 0
        )
        raw_payload = bytes(rew_frame.payload)
        pos = old_x0
        dir_sz = dir_stride * word
        sr_tid = int(getattr(S, "STRUCT_REF_TABLE", 20))
        sr_ncols = int(getattr(S, "STRUCT_REF_N_COLS", 7))
        pcm_tid = int(getattr(S, "PUB_CARD_META_TABLE", 22))
        pcm_ncols = int(getattr(S, "PUB_CARD_META_N_COLS", 13))
        pcre_tid = int(getattr(S, "PUB_CARD_ROW_EXTRA_TABLE", 24))
        pcre_ncols = int(getattr(S, "PUB_CARD_ROW_EXTRA_N_COLS", 6))
        ppm_tid = int(getattr(S, "PUB_PARENT_MENU_TABLE", 26))
        ppm_ncols = int(getattr(S, "PUB_PARENT_MENU_N_COLS", 8))
        while pos < len(raw_payload):
            tid, nr, nc, off, h_i32 = struct.unpack_from("<5i", raw_payload, pos)
            data_len = nr * nc * word
            new_off = new_x0 + len(trailer_bytes) + dir_sz
            if tid == sr_tid and nc == sr_ncols:
                sr_rows: list[np.ndarray] = []
                ot_c = int(S.StructRefCol.OWNER_TABLE)
                or_c = int(S.StructRefCol.OWNER_ROW)
                rew_sr = getattr(rew_frame, "struct_refs", None)
                if rew_sr is not None and len(rew_sr) > 0:
                    for i in range(len(rew_sr)):
                        ot = int(rew_sr[i, ot_c])
                        orow = int(rew_sr[i, or_c])
                        if ot == t_relics and orow in rew_relic_map:
                            row = rew_sr[i].copy()
                            row[or_c] = rew_relic_map[orow]
                            sr_rows.append(row)
                        elif ot == t_cards and orow in rew_card_map:
                            row = rew_sr[i].copy()
                            row[or_c] = rew_card_map[orow]
                            sr_rows.append(row)
                        elif ot == t_potions and orow in rew_potion_map:
                            row = rew_sr[i].copy()
                            row[or_c] = rew_potion_map[orow]
                            sr_rows.append(row)
                        elif ot == t_powers:
                            sr_rows.append(rew_sr[i].copy())
                cr_sr = getattr(cr_frame, "struct_refs", None)
                if cr_sr is not None and len(cr_sr) > 0:
                    for i in range(len(cr_sr)):
                        ot = int(cr_sr[i, ot_c])
                        orow = int(cr_sr[i, or_c])
                        if ot == t_options:
                            sr_rows.append(cr_sr[i].copy())
                        elif ot == t_cards and orow in cr_card_map:
                            row = cr_sr[i].copy()
                            row[or_c] = cr_card_map[orow]
                            sr_rows.append(row)
                if sr_rows:
                    sr_arr = np.stack(sr_rows, axis=0).astype(np.int32, copy=False)
                    sr_order = np.lexsort((
                        sr_arr[:, int(S.StructRefCol.ENCHANT_ID)],
                        sr_arr[:, int(S.StructRefCol.UPGRADE_LEVEL)],
                        sr_arr[:, int(S.StructRefCol.VOCAB_ID)],
                        sr_arr[:, int(S.StructRefCol.ROLE)],
                        sr_arr[:, int(S.StructRefCol.OWNER_ROW)],
                        sr_arr[:, int(S.StructRefCol.OWNER_TABLE)],
                    ))
                    sr_arr = np.ascontiguousarray(sr_arr[sr_order], dtype="<i4")
                else:
                    sr_arr = np.zeros((0, sr_ncols), dtype="<i4")
                sr_raw = sr_arr.tobytes()
                sr_h32 = _fnv1a32_bytes(sr_raw)
                sr_h_i32 = sr_h32 - (1 << 32) if sr_h32 >= (1 << 31) else sr_h32
                trailer_bytes.extend(struct.pack("<5i", tid, sr_arr.shape[0], sr_ncols, new_off, sr_h_i32))
                trailer_bytes.extend(sr_raw)
            elif tid == pcm_tid and nc == pcm_ncols:
                pcm_rows: list[np.ndarray] = []
                if nr > 0:
                    rew_pcm = np.frombuffer(raw_payload, dtype="<i4", count=nr * nc, offset=pos + dir_sz).reshape(nr, nc)
                    for i in range(nr):
                        ot = int(rew_pcm[i, 0])
                        orow = int(rew_pcm[i, 1])
                        if ot == t_relics and orow in rew_relic_map:
                            row = rew_pcm[i].copy()
                            row[1] = rew_relic_map[orow]
                            pcm_rows.append(row)
                        elif ot == t_powers:
                            pcm_rows.append(rew_pcm[i].copy())
                if pcm_rows:
                    pcm_arr = np.stack(pcm_rows, axis=0).astype("<i4", copy=False)
                    pcm_order = np.lexsort(tuple(pcm_arr[:, c] for c in range(nc - 2, -1, -1)))
                    pcm_arr = np.ascontiguousarray(pcm_arr[pcm_order], dtype="<i4")
                else:
                    pcm_arr = np.zeros((0, nc), dtype="<i4")
                pcm_raw = pcm_arr.tobytes()
                pcm_h32 = _fnv1a32_bytes(pcm_raw)
                pcm_h_i32 = pcm_h32 - (1 << 32) if pcm_h32 >= (1 << 31) else pcm_h32
                trailer_bytes.extend(struct.pack("<5i", tid, pcm_arr.shape[0], nc, new_off, pcm_h_i32))
                trailer_bytes.extend(pcm_raw)
            elif tid == pcre_tid and nc == pcre_ncols:
                pcre_rows: list[np.ndarray] = []
                if nr > 0:
                    rew_pcre = np.frombuffer(raw_payload, dtype="<i4", count=nr * nc, offset=pos + dir_sz).reshape(nr, nc)
                    for i in range(nr):
                        orow = int(rew_pcre[i, 0])
                        if orow in rew_card_map:
                            row = rew_pcre[i].copy()
                            row[0] = rew_card_map[orow]
                            pcre_rows.append(row)
                cr_pcre = getattr(cr_frame, "pub_card_row_extra", None)
                if cr_pcre is not None and len(cr_pcre) > 0:
                    for i in range(len(cr_pcre)):
                        orow = int(cr_pcre[i, 0])
                        if orow in cr_card_map:
                            row = cr_pcre[i].copy()
                            row[0] = cr_card_map[orow]
                            pcre_rows.append(row)
                if pcre_rows:
                    pcre_arr = np.stack(pcre_rows, axis=0).astype("<i4", copy=False)
                    pcre_order = np.lexsort((pcre_arr[:, 3], pcre_arr[:, 2], pcre_arr[:, 0]))
                    pcre_arr = np.ascontiguousarray(pcre_arr[pcre_order], dtype="<i4")
                else:
                    pcre_arr = np.zeros((0, nc), dtype="<i4")
                pcre_raw = pcre_arr.tobytes()
                pcre_h32 = _fnv1a32_bytes(pcre_raw)
                pcre_h_i32 = pcre_h32 - (1 << 32) if pcre_h32 >= (1 << 31) else pcre_h32
                trailer_bytes.extend(struct.pack("<5i", tid, pcre_arr.shape[0], nc, new_off, pcre_h_i32))
                trailer_bytes.extend(pcre_raw)
            elif tid == ppm_tid and nc == ppm_ncols:
                ppm_arr = _rebuild_pub_parent_menu(rew_frame, cr_frame, S, nc, eff_reward_type_ids)
                ppm_raw = ppm_arr.tobytes()
                ppm_h32 = _fnv1a32_bytes(ppm_raw)
                ppm_h_i32 = ppm_h32 - (1 << 32) if ppm_h32 >= (1 << 31) else ppm_h32
                trailer_bytes.extend(struct.pack("<5i", tid, ppm_arr.shape[0], nc, new_off, ppm_h_i32))
                trailer_bytes.extend(ppm_raw)
            else:
                trailer_bytes.extend(struct.pack("<5i", tid, nr, nc, new_off, h_i32))
                trailer_bytes.extend(raw_payload[pos + dir_sz : pos + dir_sz + data_len])
            pos += dir_sz + data_len

    total_bytes = new_x0 + len(trailer_bytes)
    orig_hdr[int(S.H.STEP_ID)] = int(rew_frame.step_id) + 1
    orig_hdr[int(S.H.FRAME_BYTES)] = total_bytes
    orig_hdr[int(S.H.FLAGS)] = int(orig_hdr[int(S.H.FLAGS)]) & ~int(S.FrameFlag.ELIDED)
    orig_hdr[int(S.H.N_ACTIONS)] = len(actions)
    orig_hdr[int(S.H.AUTO_STEPS)] = 0

    buf = bytearray(total_bytes)
    buf[0:64] = np.ascontiguousarray(orig_hdr, dtype="<i4").tobytes()
    buf[64:320] = np.ascontiguousarray(gvals, dtype="<i4").tobytes()
    buf[320:640] = np.ascontiguousarray(dir_arr, dtype="<i4").tobytes()
    p = data_off
    for raw_b in v1_bytes:
        n_b = len(raw_b)
        buf[p : p + n_b] = raw_b
        p += n_b
    if trailer_bytes:
        buf[p:] = trailer_bytes

    return parse_frame(bytes(buf), verify_hashes=False)


@dataclass
class UXGuardConfig:
    fix_poison_lethal: bool = True
    fix_reward_reopen: bool = True
    fix_reward_reopen_preinfer: bool = True
    fix_reward_relic_order: bool = True
    fix_pointless_potion_discard: bool = True
    fix_trial_double_down: bool = True


@dataclass
class UXGuardStats:
    poison_shortcuts: int = 0
    reward_reopens_blocked: int = 0
    reward_relic_order_fixes: int = 0
    reward_relic_order_by_relic: dict[str, int] = field(default_factory=dict)
    reward_preinfer_calls: int = 0
    reward_preinfer_skips: int = 0
    reward_preinfer_reopens: int = 0
    potion_discards_blocked: int = 0
    trial_double_down_blocked: int = 0
    # Granular breakdown of potion_discards_blocked (sum == potion_discards_blocked)
    potion_reward: int = 0
    potion_map: int = 0
    potion_rest: int = 0
    potion_shop_no_buy: int = 0
    potion_shop_bought_here: int = 0
    potion_event_post_victory: int = 0
    potion_event_no_potion: int = 0
    potion_combat: int = 0

    @property
    def total(self) -> int:
        return (
            self.poison_shortcuts
            + self.reward_reopens_blocked
            + self.reward_relic_order_fixes
            + self.potion_discards_blocked
            + self.trial_double_down_blocked
        )

    def record_relic_order_fix(self, relic_label: str) -> None:
        self.reward_relic_order_fixes += 1
        self.reward_relic_order_by_relic[relic_label] = (
            self.reward_relic_order_by_relic.get(relic_label, 0) + 1
        )

    def record_potion_block(self, reason: str) -> None:
        self.potion_discards_blocked += 1
        if reason == "reward":
            self.potion_reward += 1
        elif reason == "map":
            self.potion_map += 1
        elif reason == "rest":
            self.potion_rest += 1
        elif reason == "shop_no_buy":
            self.potion_shop_no_buy += 1
        elif reason == "shop_bought_here":
            self.potion_shop_bought_here += 1
        elif reason == "event_post_victory":
            self.potion_event_post_victory += 1
        elif reason == "event_no_potion":
            self.potion_event_no_potion += 1
        elif reason == "combat":
            self.potion_combat += 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "poison_shortcuts": self.poison_shortcuts,
            "reward_reopens_blocked": self.reward_reopens_blocked,
            "reward_relic_order_fixes": self.reward_relic_order_fixes,
            "reward_relic_order_by_relic": dict(self.reward_relic_order_by_relic),
            "reward_preinfer_calls": self.reward_preinfer_calls,
            "reward_preinfer_skips": self.reward_preinfer_skips,
            "reward_preinfer_reopens": self.reward_preinfer_reopens,
            "potion_discards_blocked": self.potion_discards_blocked,
            "trial_double_down_blocked": self.trial_double_down_blocked,
            "potion_breakdown": {
                "reward": self.potion_reward,
                "map": self.potion_map,
                "rest": self.potion_rest,
                "shop_no_buy": self.potion_shop_no_buy,
                "shop_bought_here": self.potion_shop_bought_here,
                "event_post_victory": self.potion_event_post_victory,
                "event_no_potion": self.potion_event_no_potion,
                "combat": self.potion_combat,
            },
            "total": self.total,
        }


@dataclass(frozen=True)
class UXGuardDecision:
    chosen: int
    orig_action: int
    # None | "poison_lethal" | "reward_relic_order" | "reward_reopen" | "pointless_potion_discard" | "trial_double_down"
    event: str | None = None
    extra_banned: frozenset[int] = frozenset()
    reason: str | None = None


@dataclass
class _RewardSetState:
    signature: frozenset[tuple[int, int, int]]
    skipped_cr_pos: set[int] = field(default_factory=set)
    skipped_cr_preinfer_allow: set[int] = field(default_factory=set)
    skipped_cr_frames: dict[int, Any] = field(default_factory=dict)
    skipped_cr_checked_token: dict[int, tuple[int, tuple[tuple[int, int], ...]]] = field(default_factory=dict)
    relic_pick_gen: int = 0

    def clone(self) -> "_RewardSetState":
        return _RewardSetState(
            signature=self.signature,
            skipped_cr_pos=set(self.skipped_cr_pos),
            skipped_cr_preinfer_allow=set(self.skipped_cr_preinfer_allow),
            skipped_cr_frames=dict(self.skipped_cr_frames),
            skipped_cr_checked_token=dict(self.skipped_cr_checked_token),
            relic_pick_gen=self.relic_pick_gen,
        )


@dataclass
class _EpisodeState:
    episode_id: int = -1
    floor: int = -1
    pending_cr_pos: int | None = None
    reward_sets: list[_RewardSetState] = field(default_factory=list)
    # Current shop visit tracking (cleared on episode/floor change or leaving to MAP):
    # maps potion slot index -> potion_id for potions bought during this shop visit.
    shop_bought_slots: dict[int, int] = field(default_factory=dict)
    shop_pending_buy_pre_slots: dict[int, int] | None = None
    shop_pending_buy_pid: int = -1

    def clone(self) -> "_EpisodeState":
        return _EpisodeState(
            episode_id=self.episode_id,
            floor=self.floor,
            pending_cr_pos=self.pending_cr_pos,
            reward_sets=[rs.clone() for rs in self.reward_sets],
            shop_bought_slots=dict(self.shop_bought_slots),
            shop_pending_buy_pre_slots=(
                dict(self.shop_pending_buy_pre_slots)
                if self.shop_pending_buy_pre_slots is not None
                else None
            ),
            shop_pending_buy_pid=self.shop_pending_buy_pid,
        )

    def clear_floor_state(self) -> None:
        self.pending_cr_pos = None
        self.reward_sets.clear()
        self.shop_bought_slots.clear()
        self.shop_pending_buy_pre_slots = None
        self.shop_pending_buy_pid = -1


class UXGuard:
    """Stateful per-env / per-session fair-play inference UX guard."""

    def __init__(self, vocab: Any, schema_mod: Any, cfg: UXGuardConfig | None = None) -> None:
        self.cfg = cfg or UXGuardConfig()
        self.S = schema_mod
        self.stats = UXGuardStats()
        self._ep: dict[Any, _EpisodeState] = {}

        def _ids(cat: str, names: Iterable[str]) -> set[int]:
            idx = vocab.categories.get(cat)
            if idx is None:
                return set()
            m = idx.index
            out = set()
            for n in names:
                if n in m:
                    out.add(m[n])
            return out

        self.unsafe_enemy_powers = _ids("power", UNSAFE_ENEMY_POWERS)
        self.unsafe_player_powers = _ids("power", UNSAFE_PLAYER_POWERS)
        self.end_turn_dmg_cards = _ids("card", END_TURN_DAMAGE_CARDS)
        self.meta_or_heal_cards = _ids("card", META_OR_HEAL_CARDS)
        self.counter_relics = _ids("relic", COUNTER_OR_HEAL_RELICS)
        self.post_victory_events = _ids("event", POST_VICTORY_EVENTS)
        self.event_potion_option_keys = _ids("event_option_key", EVENT_POTION_OPTION_KEYS)
        self.unsafe_event_option_keys = _ids("event_option_key", UNSAFE_EVENT_OPTION_KEYS)
        self.potion_granting_relics = _ids("relic", POTION_GRANTING_RELICS)
        self.no_potion_procure_relics = _ids("relic", NO_POTION_PROCURE_RELICS)
        self.potion_discard_exempt_all_relics = _ids("relic", POTION_DISCARD_EXEMPT_ALL_RELICS)
        self.potion_discard_exempt_rest_relics = _ids("relic", POTION_DISCARD_EXEMPT_REST_RELICS)
        self.potion_discard_exempt_combat_relics = _ids("relic", POTION_DISCARD_EXEMPT_COMBAT_RELICS)
        self.potion_discard_exempt_non_combat_relics = _ids("relic", POTION_DISCARD_EXEMPT_NON_COMBAT_RELICS)
        self.potion_discard_exempt_non_combat_full_relics = _ids("relic", POTION_DISCARD_EXEMPT_NON_COMBAT_FULL_RELICS)
        self.reward_relic_before_card_relics = _ids("relic", REWARD_RELIC_BEFORE_CARD_RELICS)
        self.card_reward_mutating_relics = _ids("relic", CARD_REWARD_MUTATING_RELICS)
        self.reward_relic_before_gold_relics = _ids("relic", REWARD_RELIC_BEFORE_GOLD_RELICS)
        self.gold_blocking_relics = _ids("relic", GOLD_BLOCKING_RELICS)
        pot_cat = vocab.categories.get("potion")
        self.entropic_brew_id = int(pot_cat.index.get("ENTROPIC_BREW", -1)) if pot_cat is not None else -1
        self._relic_id_to_name: dict[int, str] = {}
        rel_cat = vocab.categories.get("relic")
        if rel_cat is not None:
            for name, idx_val in rel_cat.index.items():
                self._relic_id_to_name[int(idx_val)] = str(name)

        # ShopSection POTION id
        ss_cat = vocab.categories.get("shop_section")
        self.shop_potion_section_id = -1
        if ss_cat is not None:
            for name, idx_val in ss_cat.index.items():
                if name.upper() == "POTION":
                    self.shop_potion_section_id = idx_val
                    break

        # RewardType enum ids (Card / SpecialCard / Potion / Relic / Gold)
        rt_cat = vocab.categories.get("enum:RewardType")
        self.reward_card_id = -1
        self.reward_special_card_id = -1
        self.reward_potion_id = -1
        self.reward_relic_id = -1
        self.reward_gold_id = -1
        if rt_cat is not None:
            for name, idx_val in rt_cat.index.items():
                low = name.lower()
                if low == "card":
                    self.reward_card_id = idx_val
                elif low == "specialcard":
                    self.reward_special_card_id = idx_val
                elif low == "potion":
                    self.reward_potion_id = idx_val
                elif low == "relic":
                    self.reward_relic_id = idx_val
                elif low == "gold":
                    self.reward_gold_id = idx_val
        self.reward_card_like_ids: set[int] = {
            x for x in (self.reward_card_id, self.reward_special_card_id) if x >= 0
        }
        self._reward_type_ids: dict[str, int] = {
            "card": self.reward_card_id,
            "special_card": self.reward_special_card_id,
            "relic": self.reward_relic_id,
            "potion": self.reward_potion_id,
            "gold": self.reward_gold_id,
        }

        # CardRewardAlt SKIP id
        alt_cat = vocab.categories.get("card_reward_alt")
        self.alt_skip_ids: set[int] = set()
        if alt_cat is not None:
            for name, idx_val in alt_cat.index.items():
                if name.upper() == "SKIP":
                    self.alt_skip_ids.add(idx_val)

        # PowerType Debuff enum id
        pt_cat = vocab.categories.get("enum:PowerType")
        self.power_debuff_id = -1
        if pt_cat is not None:
            for name, idx_val in pt_cat.index.items():
                if name.lower() == "debuff":
                    self.power_debuff_id = idx_val

    def reset_env(self, env_id: Any) -> None:
        self._ep.pop(env_id, None)

    def clear_all(self) -> None:
        self._ep.clear()

    def _state(self, env_id: Any, floor: int, episode_id: int = -1, *, peek: bool = False) -> _EpisodeState:
        st = self._ep.get(env_id)
        if peek:
            st = st.clone() if st is not None else _EpisodeState(episode_id=episode_id, floor=floor)
        elif st is None:
            st = _EpisodeState(episode_id=episode_id, floor=floor)
            self._ep[env_id] = st

        new_episode = episode_id >= 0 and st.episode_id >= 0 and episode_id != st.episode_id
        floor_regressed = st.floor >= 0 and floor < st.floor
        if new_episode or floor_regressed:
            st.episode_id = episode_id
            st.floor = floor
            st.clear_floor_state()
        else:
            if episode_id >= 0 and st.episode_id < 0:
                st.episode_id = episode_id
            if floor != st.floor:
                st.floor = floor
                st.clear_floor_state()
        return st

    def _acting_seat(self, frame: Any) -> int:
        seat = int(frame.gvals[int(self.S.G.ACTING_SEAT)])
        return seat if seat >= 0 else 0

    def _owned_relics_signature(self, frame: Any) -> tuple[tuple[int, int, int, int], ...]:
        """Public ordered signature of acting seat's OWNED relics: ((relic_id, counter, status, flags), ...)."""
        S = self.S
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is None or len(rels) == 0:
            return ()
        seat = self._acting_seat(frame)
        owned_zone = int(S.ItemZone.OWNED)
        out: list[tuple[int, int, int, int]] = []
        for rr in range(len(rels)):
            if int(rels[rr, int(S.RelicCol.ZONE)]) == owned_zone and int(rels[rr, int(S.RelicCol.SEAT)]) == seat:
                out.append((
                    int(rels[rr, int(S.RelicCol.RELIC_ID)]),
                    int(rels[rr, int(S.RelicCol.COUNTER)]),
                    int(rels[rr, int(S.RelicCol.STATUS)]),
                    int(rels[rr, int(S.RelicCol.FLAGS)]),
                ))
        return tuple(out)

    def _owned_mutating_relic_counts(self, frame: Any) -> dict[int, int]:
        """Multiset count of acting seat's OWNED relics that can mutate existing CardReward offers."""
        if not self.card_reward_mutating_relics:
            return {}
        S = self.S
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is None or len(rels) == 0:
            return {}
        seat = self._acting_seat(frame)
        owned_zone = int(S.ItemZone.OWNED)
        counts: dict[int, int] = {}
        for rr in range(len(rels)):
            if int(rels[rr, int(S.RelicCol.ZONE)]) == owned_zone and int(rels[rr, int(S.RelicCol.SEAT)]) == seat:
                rid = int(rels[rr, int(S.RelicCol.RELIC_ID)])
                if rid in self.card_reward_mutating_relics:
                    counts[rid] = counts.get(rid, 0) + 1
        return counts

    def _mutating_relic_acquired_since(self, prev_frame: Any, cur_frame: Any) -> bool:
        """True iff acting seat acquired >= 1 new card-reward-mutating relic since ``prev_frame``."""
        if not self.card_reward_mutating_relics or prev_frame is None:
            return False
        cur_counts = self._owned_mutating_relic_counts(cur_frame)
        if not cur_counts:
            return False
        prev_counts = self._owned_mutating_relic_counts(prev_frame)
        return any(cnt > prev_counts.get(rid, 0) for rid, cnt in cur_counts.items())

    def _owned_deck_signature(self, frame: Any) -> tuple[Any, ...]:
        """Public canonical signature of acting seat's DECK cards + key instance metadata.

        Changes whenever a card is picked, upgraded, enchanted, transformed, removed, or has
        different public dynamic vars / MAD_SCIENCE variants — allowing skipped CardRewards
        to be re-evaluated after deck changes while preserving the anti-loop guard when nothing changed.
        """
        S = self.S
        cards = frame.tables[int(S.Table.CARDS)]
        if cards is None or len(cards) == 0:
            return ()
        seat = self._acting_seat(frame)
        deck_zone = int(S.Zone.DECK)
        vars_tbl = frame.tables[int(S.Table.VARS)]
        pcre = getattr(frame, "pub_card_row_extra", None)
        extra_by_row: dict[int, list[tuple[int, int, int, int, int]]] = {}
        if pcre is not None and len(pcre) > 0:
            for ei in range(len(pcre)):
                er = int(pcre[ei, 0])
                extra_by_row.setdefault(er, []).append((
                    int(pcre[ei, 1]), int(pcre[ei, 2]), int(pcre[ei, 3]), int(pcre[ei, 4]), int(pcre[ei, 5])
                ))
        out: list[Any] = []
        for cr in range(len(cards)):
            if int(cards[cr, int(S.CardCol.ZONE)]) != deck_zone or int(cards[cr, int(S.CardCol.SEAT)]) != seat:
                continue
            voff = int(cards[cr, int(S.CardCol.VAR_OFF)])
            vcnt = int(cards[cr, int(S.CardCol.VAR_CNT)])
            v_sig: tuple[tuple[int, int], ...] = ()
            if vars_tbl is not None and voff >= 0 and vcnt > 0 and voff + vcnt <= len(vars_tbl):
                v_sig = tuple(
                    (int(vars_tbl[voff + k, int(S.VarCol.VAR_ID)]), int(vars_tbl[voff + k, int(S.VarCol.SHOWN)]))
                    for k in range(vcnt)
                )
            out.append((
                int(cards[cr, int(S.CardCol.CARD_ID)]),
                int(cards[cr, int(S.CardCol.UPGRADE_LEVEL)]),
                int(cards[cr, int(S.CardCol.ENERGY_COST)]),
                int(cards[cr, int(S.CardCol.ENCHANT_ID)]),
                int(cards[cr, int(S.CardCol.ENCHANT_AMOUNT)]),
                int(cards[cr, int(S.CardCol.AFFLICTION_ID)]),
                int(cards[cr, int(S.CardCol.REPLAY_COUNT)]),
                int(cards[cr, int(S.CardCol.COUNT)]),
                v_sig,
                tuple(extra_by_row.get(cr, ())),
            ))
        return tuple(out)

    def _reward_recheck_token(self, rset: _RewardSetState, frame: Any) -> tuple[Any, ...]:
        """State token for invalidating skipped CardReward caches when relics, deck, or key instances change."""
        return (rset.relic_pick_gen, self._owned_relics_signature(frame), self._owned_deck_signature(frame))

    def _reward_set_signature(self, frame: Any) -> frozenset[tuple[int, int, int]]:
        """Public offer signature of a Kind.REWARD screen: {(seat, pos, reward_type), ...}."""
        S = self.S
        opts = frame.tables[int(S.Table.OPTIONS)]
        if opts is None or len(opts) == 0:
            return frozenset()
        rew_kind = int(S.OptionKind.REWARD_ITEM)
        return frozenset(
            (int(opts[r, int(S.OptionCol.SEAT)]), int(opts[r, int(S.OptionCol.POS)]), int(opts[r, int(S.OptionCol.KEY_ID)]))
            for r in range(len(opts))
            if int(opts[r, int(S.OptionCol.KIND)]) == rew_kind
        )

    def _sync_reward_set(self, st: _EpisodeState, kind: int, frame: Any) -> _RewardSetState | None:
        """Match or push the active RewardsSet stack entry (handles nested Orrery/CallingBell sets)."""
        S = self.S
        if kind == int(S.Kind.REWARD):
            sig = self._reward_set_signature(frame)
            match: int | None = None
            for i in range(len(st.reward_sets) - 1, -1, -1):
                if sig <= st.reward_sets[i].signature:
                    match = i
                    break
            if match is None:
                rset = _RewardSetState(signature=sig)
                st.reward_sets.append(rset)
            else:
                del st.reward_sets[match + 1 :]
                rset = st.reward_sets[-1]
            return rset
        if kind not in (int(S.Kind.CARD_REWARD), int(S.Kind.CARD_SELECT), int(S.Kind.CONFIRM), int(S.Kind.BUNDLE)):
            st.reward_sets.clear()
            st.pending_cr_pos = None
        return st.reward_sets[-1] if st.reward_sets else None

    def _is_card_reward_skip_action(self, cr_frame: Any, action_idx: int) -> bool:
        """True iff ``action_idx`` on a CARD_REWARD frame chooses SKIP (declining all offered cards)."""
        S = self.S
        acts = cr_frame.tables[int(S.Table.ACTIONS)]
        if acts is None or not (0 <= action_idx < len(acts)):
            return False
        verb = int(acts[action_idx, int(S.ActionCol.VERB)])
        if verb == int(S.Verb.SKIP):
            return True
        if verb == int(S.Verb.CHOOSE_OPTION):
            opts = cr_frame.tables[int(S.Table.OPTIONS)]
            orow = int(acts[action_idx, int(S.ActionCol.SRC_ROW)])
            if opts is not None and 0 <= orow < len(opts):
                if (
                    int(opts[orow, int(S.OptionCol.KIND)]) == int(S.OptionKind.CARD_REWARD_ALT)
                    and int(opts[orow, int(S.OptionCol.KEY_ID)]) in self.alt_skip_ids
                ):
                    return True
        return False

    def _has_gold_blocking_relic(self, frame: Any) -> bool:
        """True if acting seat owns a relic that blocks gaining Gold (e.g. ECTOPLASM)."""
        if not self.gold_blocking_relics:
            return False
        S = self.S
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is None or len(rels) == 0:
            return False
        seat = self._acting_seat(frame)
        owned_zone = int(S.ItemZone.OWNED)
        for rr in range(len(rels)):
            if (
                int(rels[rr, int(S.RelicCol.ZONE)]) == owned_zone
                and int(rels[rr, int(S.RelicCol.SEAT)]) == seat
                and int(rels[rr, int(S.RelicCol.RELIC_ID)]) in self.gold_blocking_relics
            ):
                return True
        return False

    def _reward_relic_order_bans(
        self, frame: Any, acts: np.ndarray
    ) -> tuple[set[int], dict[int, str]]:
        """Rule A: when any unclaimed clickable target relic (including wax versions) is on the
        Rewards screen, ban CardReward actions for card-add relics and Gold actions for gold-gain
        relics (BOWLER_HAT / DRAGON_FRUIT, unless acting seat owns ECTOPLASM).
        Returns ``(banned_action_rows, {action_row: target_relic_label})``."""
        can_card = bool(self.reward_relic_before_card_relics and self.reward_relic_id >= 0 and self.reward_card_like_ids)
        can_gold = bool(self.reward_relic_before_gold_relics and self.reward_relic_id >= 0 and self.reward_gold_id >= 0)
        if not can_card and not can_gold:
            return set(), {}
        S = self.S
        opts = frame.tables[int(S.Table.OPTIONS)]
        if opts is None or len(opts) == 0:
            return set(), {}

        has_ectoplasm = self._has_gold_blocking_relic(frame) if can_gold else False
        choose_verb = int(S.Verb.CHOOSE_OPTION)
        rew_kind = int(S.OptionKind.REWARD_ITEM)
        locked_flag = int(S.OptionFlag.LOCKED)
        relics_table = int(S.Table.RELICS)
        rels = frame.tables[relics_table]
        refs = frame.tables[int(S.Table.REFS)]
        ref_cat_relic = int(S.RefCategory.RELIC)
        wax_flag = int(S.RelicFlag.WAX)

        target_card_relic_label: str | None = None
        target_gold_relic_label: str | None = None
        card_action_rows: set[int] = set()
        gold_action_rows: set[int] = set()

        def _check_relic_id(rid: int, is_wax: bool) -> None:
            nonlocal target_card_relic_label, target_gold_relic_label
            if can_card and target_card_relic_label is None and rid in self.reward_relic_before_card_relics:
                rname = self._relic_id_to_name.get(rid, str(rid))
                target_card_relic_label = f"{rname}_WAX" if is_wax else rname
            if can_gold and not has_ectoplasm and target_gold_relic_label is None and rid in self.reward_relic_before_gold_relics:
                rname = self._relic_id_to_name.get(rid, str(rid))
                target_gold_relic_label = f"{rname}_WAX" if is_wax else rname

        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != choose_verb:
                continue
            orow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if not (0 <= orow < len(opts)):
                continue
            if int(opts[orow, int(S.OptionCol.KIND)]) != rew_kind:
                continue
            if (int(opts[orow, int(S.OptionCol.FLAGS)]) & locked_flag) != 0:
                continue
            key_id = int(opts[orow, int(S.OptionCol.KEY_ID)])
            if can_card and key_id in self.reward_card_like_ids:
                card_action_rows.add(ai)
            elif can_gold and not has_ectoplasm and key_id == self.reward_gold_id:
                gold_action_rows.add(ai)
            elif key_id == self.reward_relic_id and (target_card_relic_label is None or target_gold_relic_label is None):
                matched = False
                # Resolve offered relic via direct REF_TABLE/REF_ROW (standard ObsEncoder path)
                if int(opts[orow, int(S.OptionCol.REF_TABLE)]) == relics_table and rels is not None:
                    rrow = int(opts[orow, int(S.OptionCol.REF_ROW)])
                    if 0 <= rrow < len(rels):
                        rid = int(rels[rrow, int(S.RelicCol.RELIC_ID)])
                        is_wax = (int(rels[rrow, int(S.RelicCol.FLAGS)]) & wax_flag) != 0
                        _check_relic_id(rid, is_wax)
                        matched = True
                # Fallback: check REFS slice if present
                if not matched and refs is not None and len(refs) > 0:
                    roff = int(opts[orow, int(S.OptionCol.REF_OFF)])
                    rcnt = int(opts[orow, int(S.OptionCol.REF_CNT)])
                    if roff >= 0 and rcnt > 0:
                        for ri in range(roff, min(roff + rcnt, len(refs))):
                            if int(refs[ri, int(S.RefCol.CATEGORY)]) == ref_cat_relic:
                                rid = int(refs[ri, int(S.RefCol.VOCAB_ID)])
                                _check_relic_id(rid, False)

        ban_labels: dict[int, str] = {}
        if target_card_relic_label is not None:
            for ai in card_action_rows:
                ban_labels[ai] = target_card_relic_label
        if target_gold_relic_label is not None:
            for ai in gold_action_rows:
                ban_labels[ai] = target_gold_relic_label
        if not ban_labels:
            return set(), {}
        return set(ban_labels.keys()), ban_labels

    def _owned_potions_and_slots(self, frame: Any) -> tuple[dict[int, int], int]:
        """Return ``({slot_idx: potion_id}, potion_slots)`` for acting seat from public Frame tables.

        ``potion_slots`` is ``-1`` when ``Table.SEATS`` is absent (e.g. minimal mock frames).
        """
        S = self.S
        seat = self._acting_seat(frame)
        slots = -1
        seats = frame.tables[int(S.Table.SEATS)]
        if seats is not None and len(seats) > 0:
            srow = seats[min(seat, len(seats) - 1)]
            slots = int(srow[int(S.SeatCol.POTION_SLOTS)])

        owned: dict[int, int] = {}
        pots = frame.tables[int(S.Table.POTIONS)]
        if pots is not None and len(pots) > 0:
            owned_zone = int(S.ItemZone.OWNED)
            for r in range(len(pots)):
                if int(pots[r, int(S.PotionCol.ZONE)]) == owned_zone and int(pots[r, int(S.PotionCol.SEAT)]) == seat:
                    slot_idx = int(pots[r, int(S.PotionCol.SLOT)])
                    pid = int(pots[r, int(S.PotionCol.POTION_ID)])
                    owned[slot_idx] = pid
        return owned, slots

    def _has_no_potion_procure_relic(self, frame: Any) -> bool:
        """True if acting seat owns a relic that forbids procuring potions (e.g. Sozu)."""
        if not self.no_potion_procure_relics:
            return False
        S = self.S
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is None or len(rels) == 0:
            return False
        seat = self._acting_seat(frame)
        owned_zone = int(S.ItemZone.OWNED)
        for rr in range(len(rels)):
            if (
                int(rels[rr, int(S.RelicCol.ZONE)]) == owned_zone
                and int(rels[rr, int(S.RelicCol.SEAT)]) == seat
                and int(rels[rr, int(S.RelicCol.RELIC_ID)]) in self.no_potion_procure_relics
            ):
                return True
        return False

    def _has_potion_discard_exempt_relic(self, frame: Any, kind: int, *, belt_full: bool = False) -> bool:
        """True if acting seat owns a relic that legitimately rewards discarding potions (matching spire/cycle.py)."""
        in_combat = kind == int(self.S.Kind.COMBAT)
        want_rest = kind == int(self.S.Kind.REST) and bool(self.potion_discard_exempt_rest_relics)
        want_combat = in_combat and bool(self.potion_discard_exempt_combat_relics)
        want_non_combat = (not in_combat) and bool(self.potion_discard_exempt_non_combat_relics)
        want_non_combat_full = (not in_combat) and belt_full and bool(self.potion_discard_exempt_non_combat_full_relics)
        if not (
            self.potion_discard_exempt_all_relics
            or want_rest
            or want_combat
            or want_non_combat
            or want_non_combat_full
        ):
            return False
        S = self.S
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is None or len(rels) == 0:
            return False
        seat = self._acting_seat(frame)
        owned_zone = int(S.ItemZone.OWNED)
        for rr in range(len(rels)):
            if int(rels[rr, int(S.RelicCol.ZONE)]) == owned_zone and int(rels[rr, int(S.RelicCol.SEAT)]) == seat:
                rid = int(rels[rr, int(S.RelicCol.RELIC_ID)])
                if rid in self.potion_discard_exempt_all_relics:
                    return True
                if want_rest and rid in self.potion_discard_exempt_rest_relics:
                    return True
                if want_combat and rid in self.potion_discard_exempt_combat_relics:
                    return True
                if want_non_combat and rid in self.potion_discard_exempt_non_combat_relics:
                    return True
                if want_non_combat_full and rid in self.potion_discard_exempt_non_combat_full_relics:
                    return True
        return False

    def _unsafe_event_option_bans(self, frame: Any, acts: np.ndarray) -> set[int]:
        """Return Verb.CHOOSE_OPTION rows matching UNSAFE_EVENT_OPTION_KEYS (e.g. Trial.DoubleDown)."""
        if not self.unsafe_event_option_keys:
            return set()
        S = self.S
        opts = frame.tables[int(S.Table.OPTIONS)]
        if opts is None or len(opts) == 0:
            return set()
        choose_verb = int(S.Verb.CHOOSE_OPTION)
        ev_opt_kind = int(S.OptionKind.EVENT_OPTION)
        out: set[int] = set()
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) != choose_verb:
                continue
            orow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
            if 0 <= orow < len(opts):
                if (
                    int(opts[orow, int(S.OptionCol.KIND)]) == ev_opt_kind
                    and int(opts[orow, int(S.OptionCol.KEY_ID)]) in self.unsafe_event_option_keys
                ):
                    out.add(ai)
        return out

    def _sync_shop_state(self, st: _EpisodeState, kind: int, owned_by_slot: dict[int, int]) -> None:
        """Reconcile shop-bought potion slots against current owned potions."""
        S = self.S
        if kind == int(S.Kind.MAP):
            st.shop_bought_slots.clear()
            st.shop_pending_buy_pre_slots = None
            st.shop_pending_buy_pid = -1
            return

        if st.shop_pending_buy_pre_slots is not None:
            pre = st.shop_pending_buy_pre_slots
            new_slots = {s: pid for s, pid in owned_by_slot.items() if s not in pre}
            if new_slots:
                matched = {s: pid for s, pid in new_slots.items() if pid == st.shop_pending_buy_pid}
                for s, pid in (matched if matched else new_slots).items():
                    st.shop_bought_slots[s] = pid
            st.shop_pending_buy_pre_slots = None
            st.shop_pending_buy_pid = -1

        if st.shop_bought_slots:
            stale = [s for s, pid in st.shop_bought_slots.items() if owned_by_slot.get(s) != pid]
            for s in stale:
                del st.shop_bought_slots[s]

    def _shop_has_affordable_potion(self, frame: Any) -> bool:
        """True iff the current SHOP frame has at least one stocked & affordable potion entry."""
        S = self.S
        opts = frame.tables[int(S.Table.OPTIONS)]
        if opts is None or len(opts) == 0:
            return False
        shop_entry_kind = int(S.OptionKind.SHOP_ENTRY)
        potions_table = int(S.Table.POTIONS)
        need_flags = int(S.OptionFlag.STOCKED) | int(S.OptionFlag.AFFORDABLE)
        for orow in range(len(opts)):
            if int(opts[orow, int(S.OptionCol.KIND)]) != shop_entry_kind:
                continue
            is_potion = (
                (self.shop_potion_section_id >= 0 and int(opts[orow, int(S.OptionCol.KEY_ID)]) == self.shop_potion_section_id)
                or int(opts[orow, int(S.OptionCol.REF_TABLE)]) == potions_table
            )
            if not is_potion:
                continue
            flags = int(opts[orow, int(S.OptionCol.FLAGS)])
            if (flags & need_flags) == need_flags:
                return True
        return False

    def _event_has_potion_option(self, frame: Any) -> bool:
        """True iff any clickable (unlocked, non-proceed) EVENT option on ``frame`` grants a potion."""
        S = self.S
        opts = frame.tables[int(S.Table.OPTIONS)]
        if opts is None or len(opts) == 0:
            return False

        # Identify which option rows are actually clickable via Verb.CHOOSE_OPTION when actions exist
        acts = frame.tables[int(S.Table.ACTIONS)]
        clickable_rows: set[int] | None = None
        if acts is not None and len(acts) > 0:
            choose_verb = int(S.Verb.CHOOSE_OPTION)
            rows = {
                int(acts[ai, int(S.ActionCol.SRC_ROW)])
                for ai in range(len(acts))
                if int(acts[ai, int(S.ActionCol.VERB)]) == choose_verb
            }
            if rows:
                clickable_rows = rows

        ev_opt_kind = int(S.OptionKind.EVENT_OPTION)
        skip_flags = int(S.OptionFlag.LOCKED) | int(S.OptionFlag.IS_PROCEED)
        relics_table = int(S.Table.RELICS)
        rels = frame.tables[int(S.Table.RELICS)]
        refs = frame.tables[int(S.Table.REFS)]
        ref_cat_relic = int(S.RefCategory.RELIC)

        for orow in range(len(opts)):
            if int(opts[orow, int(S.OptionCol.KIND)]) != ev_opt_kind:
                continue
            if clickable_rows is not None and orow not in clickable_rows:
                continue
            if (int(opts[orow, int(S.OptionCol.FLAGS)]) & skip_flags) != 0:
                continue
            # 1) Direct audited potion-granting event option key
            if int(opts[orow, int(S.OptionCol.KEY_ID)]) in self.event_potion_option_keys:
                return True
            # 2) Ancient / event relic option offering a potion-granting relic
            if self.potion_granting_relics:
                if (
                    int(opts[orow, int(S.OptionCol.REF_TABLE)]) == relics_table
                    and rels is not None
                ):
                    rrow = int(opts[orow, int(S.OptionCol.REF_ROW)])
                    if 0 <= rrow < len(rels) and int(rels[rrow, int(S.RelicCol.RELIC_ID)]) in self.potion_granting_relics:
                        return True
                if refs is not None and len(refs) > 0:
                    roff = int(opts[orow, int(S.OptionCol.REF_OFF)])
                    rcnt = int(opts[orow, int(S.OptionCol.REF_CNT)])
                    if roff >= 0 and rcnt > 0:
                        for ri in range(roff, min(roff + rcnt, len(refs))):
                            if (
                                int(refs[ri, int(S.RefCol.CATEGORY)]) == ref_cat_relic
                                and int(refs[ri, int(S.RefCol.VOCAB_ID)]) in self.potion_granting_relics
                            ):
                                return True
        return False

    def _potion_discard_bans(
        self,
        st: _EpisodeState,
        kind: int,
        frame: Any,
        acts: np.ndarray,
        owned_by_slot: dict[int, int],
        slots: int,
    ) -> dict[int, str]:
        """Return ``{action_row: reason}`` for every pointless ``Verb.DISCARD_POTION`` action on ``frame``."""
        S = self.S
        discard_verb = int(S.Verb.DISCARD_POTION)
        discard_rows = [ai for ai in range(len(acts)) if int(acts[ai, int(S.ActionCol.VERB)]) == discard_verb]
        if not discard_rows:
            return {}

        has_sozu = self._has_no_potion_procure_relic(frame)
        is_post_victory_event = (
            kind == int(S.Kind.EVENT)
            and int(frame.gvals[int(S.G.EVENT_ID)]) in self.post_victory_events
        )
        # When SEATS is present (slots > 0), belt_full is exact; when SEATS is absent (slots < 0),
        # REWARD preserves backwards-compatible behavior with minimal mock frames, while SHOP/EVENT
        # require an explicit full belt.
        belt_full_strict = slots > 0 and len(owned_by_slot) >= slots
        belt_not_full = slots > 0 and len(owned_by_slot) < slots

        has_exempt_relic = (not is_post_victory_event) and self._has_potion_discard_exempt_relic(
            frame, kind, belt_full=belt_full_strict
        )
        if has_exempt_relic and kind != int(S.Kind.SHOP):
            return {}

        # --- ENTROPIC_BREW discard-before-drink exemption (v0.114.0): ---
        # EntropicBrew fills EVERY empty potion slot when drunk, so discarding an unwanted potion
        # (e.g. Foul Potion) BEFORE drinking a usable EntropicBrew yields an extra random potion
        # even when the belt is not full. Never discard a lone EntropicBrew itself under this exemption.
        entropic_exempt_rows: set[int] = set()
        if not has_sozu and self.entropic_brew_id >= 0:
            pots = frame.tables[int(S.Table.POTIONS)]
            use_verb = int(S.Verb.USE_POTION)
            entropic_pot_rows: set[int] = set()
            if pots is not None and len(pots) > 0:
                for ai in range(len(acts)):
                    if int(acts[ai, int(S.ActionCol.VERB)]) == use_verb:
                        prow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
                        if 0 <= prow < len(pots) and int(pots[prow, int(S.PotionCol.POTION_ID)]) == self.entropic_brew_id:
                            entropic_pot_rows.add(prow)
            if entropic_pot_rows and pots is not None:
                if len(entropic_pot_rows) >= 2:
                    entropic_exempt_rows.update(discard_rows)
                else:
                    for ai in discard_rows:
                        prow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
                        if 0 <= prow < len(pots) and prow not in entropic_pot_rows:
                            entropic_exempt_rows.add(ai)

        def _filter_exempt(bans: dict[int, str]) -> dict[int, str]:
            if not entropic_exempt_rows:
                return bans
            return {ai: rsn for ai, rsn in bans.items() if ai not in entropic_exempt_rows}

        # --- COMBAT: never allow DISCARD_POTION (except non-Entropic before usable EntropicBrew) ---
        if kind == int(S.Kind.COMBAT):
            return _filter_exempt({ai: "combat" for ai in discard_rows})

        # --- MAP / REST: never allow DISCARD_POTION (except non-Entropic before usable EntropicBrew) ---
        if kind == int(S.Kind.MAP):
            return _filter_exempt({ai: "map" for ai in discard_rows})
        if kind == int(S.Kind.REST):
            return _filter_exempt({ai: "rest" for ai in discard_rows})

        # --- REWARD: only allowed when a PotionReward is offered (and belt full if known, no Sozu) ---
        if kind == int(S.Kind.REWARD):
            has_potion_reward = False
            if self.reward_potion_id >= 0:
                opts = frame.tables[int(S.Table.OPTIONS)]
                if opts is not None and len(opts) > 0:
                    rew_kind = int(S.OptionKind.REWARD_ITEM)
                    for orow in range(len(opts)):
                        if (
                            int(opts[orow, int(S.OptionCol.KIND)]) == rew_kind
                            and int(opts[orow, int(S.OptionCol.KEY_ID)]) == self.reward_potion_id
                        ):
                            has_potion_reward = True
                            break
            if not has_potion_reward or belt_not_full or has_sozu:
                return _filter_exempt({ai: "reward" for ai in discard_rows})
            return {}

        # --- SHOP: only allowed if belt full & shop has stocked+affordable potion (no Sozu);
        #     potions bought during THIS shop visit are never allowed to be discarded here. ---
        if kind == int(S.Kind.SHOP):
            can_buy_potion = belt_full_strict and (not has_sozu) and self._shop_has_affordable_potion(frame)
            pots = frame.tables[int(S.Table.POTIONS)]
            bans: dict[int, str] = {}
            for ai in discard_rows:
                slot_idx = -1
                if pots is not None:
                    prow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
                    if 0 <= prow < len(pots):
                        slot_idx = int(pots[prow, int(S.PotionCol.SLOT)])
                if slot_idx in st.shop_bought_slots:
                    bans[ai] = "shop_bought_here"
                elif not has_exempt_relic and not can_buy_potion and ai not in entropic_exempt_rows:
                    bans[ai] = "shop_no_buy"
            return bans

        # --- EVENT: never allowed on post-victory events (THE_ARCHITECT) or finished pages;
        #     otherwise only allowed if belt full (no Sozu) & an unlocked option grants a potion. ---
        if kind == int(S.Kind.EVENT):
            event_id = int(frame.gvals[int(S.G.EVENT_ID)])
            if event_id in self.post_victory_events:
                return {ai: "event_post_victory" for ai in discard_rows}
            ev_flags = int(frame.gvals[int(S.G.EVENT_FLAGS)])
            if (ev_flags & int(S.EventFlag.FINISHED)) != 0:
                return _filter_exempt({ai: "event_no_potion" for ai in discard_rows})
            if not belt_full_strict or has_sozu or not self._event_has_potion_option(frame):
                return _filter_exempt({ai: "event_no_potion" for ai in discard_rows})
            return {}

        return {}

    def _is_safe_poison_lethal(self, frame: Any) -> int | None:
        """Return Verb.END_TURN action index if safe guaranteed poison lethal, else None."""
        S = self.S
        acts = frame.tables[int(S.Table.ACTIONS)]
        if acts is None or len(acts) < 2:
            return None

        end_turn_idx = -1
        for ai in range(len(acts)):
            if int(acts[ai, int(S.ActionCol.VERB)]) == int(S.Verb.END_TURN):
                end_turn_idx = ai
                break
        if end_turn_idx < 0:
            return None

        cre = frame.tables[int(S.Table.CREATURES)]
        if cre is None or len(cre) == 0:
            return None

        enemies: set[int] = set()
        all_enemy_rows: set[int] = set()
        players: set[int] = set()
        for r in range(len(cre)):
            seat = int(cre[r, int(S.CreatureCol.SEAT)])
            alive = int(cre[r, int(S.CreatureCol.ALIVE)])
            hp = int(cre[r, int(S.CreatureCol.HP)])
            if seat < 0:
                all_enemy_rows.add(r)
                if alive != 0:
                    if hp <= 0:
                        return None  # hidden/unknown HP sentinel: cannot prove poison lethal
                    if int(cre[r, int(S.CreatureCol.POISON_NEXT_TURN)]) < hp:
                        return None
                    enemies.add(r)
            else:
                if alive != 0:
                    players.add(r)
        if not enemies:
            return None

        # Check powers on ALL enemy rows regardless of ALIVE (e.g. reviving/reattaching/adaptable dead foes)
        # and on alive players (actual end-of-turn self-dmg/kill).
        pws = frame.tables[int(S.Table.POWERS)]
        if pws is not None and len(pws) > 0:
            for pr in range(len(pws)):
                owner = int(pws[pr, int(S.PowerCol.OWNER_ROW)])
                pid = int(pws[pr, int(S.PowerCol.POWER_ID)])
                if owner in all_enemy_rows and pid in self.unsafe_enemy_powers:
                    return None
                if owner in players and pid in self.unsafe_player_powers:
                    return None

        # Check relics for cross-combat persistent counters or heal-on-card-play
        rels = frame.tables[int(S.Table.RELICS)]
        if rels is not None and len(rels) > 0 and self.counter_relics:
            for rr in range(len(rels)):
                if int(rels[rr, int(S.RelicCol.RELIC_ID)]) in self.counter_relics:
                    return None

        # Check hand cards for end-of-turn self-damage, and hand+draw pile for meta-scaling/heal cards
        # (so we never cut off drawing & playing Alchemize / Hand of Greed / etc. on a lethal turn).
        cards = frame.tables[int(S.Table.CARDS)]
        if cards is not None and len(cards) > 0:
            hand_zone = int(S.Zone.HAND)
            draw_zone = int(S.Zone.DRAW)
            for cr in range(len(cards)):
                z = int(cards[cr, int(S.CardCol.ZONE)])
                cid = int(cards[cr, int(S.CardCol.CARD_ID)])
                if z == hand_zone and cid in self.end_turn_dmg_cards:
                    return None
                if z in (hand_zone, draw_zone) and cid in self.meta_or_heal_cards:
                    return None

        return end_turn_idx

    def observe_action(self, env_id: Any, frame: Any, chosen: int) -> None:
        """Record an actually executed action (e.g. from mod prev_action feedback) into episode state."""
        S = self.S
        kind = int(frame.gvals[int(S.G.KIND)])
        fl = int(frame.gvals[int(S.G.TOTAL_FLOOR)])
        ep = int(getattr(frame, "episode_id", -1))
        st = self._state(env_id, fl, ep, peek=False)
        owned_by_slot, _ = self._owned_potions_and_slots(frame)
        self._sync_shop_state(st, kind, owned_by_slot)
        self._sync_reward_set(st, kind, frame)
        self._observe_chosen(st, kind, frame, chosen, owned_by_slot=owned_by_slot)

    def evaluate(
        self,
        env_id: Any,
        frame: Any,
        logits_1d: np.ndarray,
        orig_action: int | None = None,
        *,
        peek: bool = False,
        observe: bool = False,
        preinfer_fn: PreInferFn | None = None,
    ) -> UXGuardDecision:
        """Evaluate UX guard rules and return the decision + intervention metadata.

        When ``orig_action`` is provided (e.g. already cycle-ban masked by the caller),
        it is returned verbatim unless one of the active UX rules explicitly overrides it.
        When ``peek=True``, neither episode state nor counters are mutated.
        When ``preinfer_fn`` is provided, picking up a non-target relic on a Rewards screen
        triggers a 1-step pre-inference on any previously skipped CardReward (using strictly
        already-seen offer cards + updated post-relic owned state): if the model still chooses
        SKIP, the CardReward remains blocked instead of being re-opened pointlessly.
        """
        S = self.S
        kind = int(frame.gvals[int(S.G.KIND)])
        fl = int(frame.gvals[int(S.G.TOTAL_FLOOR)])
        ep = int(getattr(frame, "episode_id", -1))
        st = self._state(env_id, fl, ep, peek=peek)
        owned_by_slot, slots = self._owned_potions_and_slots(frame)
        self._sync_shop_state(st, kind, owned_by_slot)
        rset = self._sync_reward_set(st, kind, frame)

        acts = frame.tables[int(S.Table.ACTIONS)]
        if acts is None or len(acts) == 0:
            orig = int(orig_action) if orig_action is not None else 0
            return UXGuardDecision(chosen=orig, orig_action=orig, event=None)
        n_act = len(acts)
        scores = np.asarray(logits_1d[:n_act], dtype=np.float64).copy()
        orig = int(orig_action) if orig_action is not None else int(np.argmax(scores))
        chosen = orig
        event: str | None = None
        reason: str | None = None
        applied_ban: set[int] = set()

        # --- Rule 0 (P0 safety): Ban Trial.DoubleDown on Kind.EVENT whenever another legal option exists ---
        unsafe_event_ban: set[int] = set()
        if self.cfg.fix_trial_double_down and kind == int(S.Kind.EVENT):
            unsafe_event_ban = self._unsafe_event_option_bans(frame, acts)

        # --- Rule A: Reward relic-before-card & relic-before-gold ordering (6 card relics + 2 gold relics + wax) ---
        relic_order_ban: set[int] = set()
        relic_order_labels: dict[int, str] = {}
        if self.cfg.fix_reward_relic_order and kind == int(S.Kind.REWARD):
            relic_order_ban, relic_order_labels = self._reward_relic_order_bans(frame, acts)

        # --- Rule 2 + Rule B: Block re-opening already-skipped CardReward slots (with 1-step post-relic pre-inference) ---
        reopen_ban: set[int] = set()
        reopen_reasons: dict[int, str] = {}
        if (
            self.cfg.fix_reward_reopen
            and kind == int(S.Kind.REWARD)
            and rset is not None
            and rset.skipped_cr_pos
            and self.reward_card_like_ids
        ):
            opts = frame.tables[int(S.Table.OPTIONS)]
            if opts is not None and len(opts) > 0:
                cur_state_token = self._reward_recheck_token(rset, frame)
                for ai in range(n_act):
                    if int(acts[ai, int(S.ActionCol.VERB)]) != int(S.Verb.CHOOSE_OPTION):
                        continue
                    orow = int(acts[ai, int(S.ActionCol.SRC_ROW)])
                    if not (0 <= orow < len(opts)):
                        continue
                    if (
                        int(opts[orow, int(S.OptionCol.KIND)]) != int(S.OptionKind.REWARD_ITEM)
                        or int(opts[orow, int(S.OptionCol.KEY_ID)]) not in self.reward_card_like_ids
                    ):
                        continue
                    pos = int(opts[orow, int(S.OptionCol.POS)])
                    if pos not in rset.skipped_cr_pos:
                        continue

                    checked_tok = rset.skipped_cr_checked_token.get(pos)
                    state_changed = checked_tok is not None and checked_tok != cur_state_token

                    if state_changed and ai not in relic_order_ban:
                        cached_cr = rset.skipped_cr_frames.get(pos)
                        if cached_cr is not None and self._mutating_relic_acquired_since(cached_cr, frame):
                            # A newly acquired relic (e.g. Egg / FresnelLens / Glitter / PaelsWing)
                            # mutates existing CardReward cards or alternatives in-place on the same
                            # Rewards screen. Invalidate the stale cached frame and unblock re-opening
                            # so the real updated offer is observed instead of replaying stale cards.
                            rset.skipped_cr_pos.discard(pos)
                            rset.skipped_cr_preinfer_allow.discard(pos)
                            rset.skipped_cr_frames.pop(pos, None)
                            rset.skipped_cr_checked_token.pop(pos, None)
                            continue
                        if (
                            self.cfg.fix_reward_reopen_preinfer
                            and preinfer_fn is not None
                            and cached_cr is not None
                        ):
                            pre_frame = build_card_reward_preinfer_frame(
                                frame,
                                cached_cr,
                                S,
                                reward_type_ids=self._reward_type_ids,
                            )
                            pre_logits = preinfer_fn(pre_frame, ai) if pre_frame is not None else None
                            if pre_frame is not None and pre_logits is not None and len(pre_logits) > 0:
                                if not peek:
                                    self.stats.reward_preinfer_calls += 1
                                pre_best = int(np.argmax(pre_logits))
                                rset.skipped_cr_checked_token[pos] = cur_state_token
                                if self._is_card_reward_skip_action(pre_frame, pre_best):
                                    if not peek:
                                        self.stats.reward_preinfer_skips += 1
                                    rset.skipped_cr_preinfer_allow.discard(pos)
                                    reopen_ban.add(ai)
                                    reopen_reasons[ai] = "preinfer_skip"
                                else:
                                    if not peek:
                                        self.stats.reward_preinfer_reopens += 1
                                    rset.skipped_cr_preinfer_allow.add(pos)
                                continue
                        # Fallback when no preinfer_fn is available (or frame could not be built):
                        # unblock 1 re-check after acquiring a new relic or deck card change.
                        rset.skipped_cr_pos.discard(pos)
                        rset.skipped_cr_preinfer_allow.discard(pos)
                        rset.skipped_cr_checked_token[pos] = cur_state_token
                        continue

                    if pos not in rset.skipped_cr_preinfer_allow:
                        reopen_ban.add(ai)

        # --- Rule 3: Block pointless DISCARD_POTION (REWARD / MAP / REST / SHOP / EVENT / COMBAT) ---
        potion_ban_reasons: dict[int, str] = {}
        if self.cfg.fix_pointless_potion_discard:
            potion_ban_reasons = self._potion_discard_bans(st, kind, frame, acts, owned_by_slot, slots)
        potion_ban = set(potion_ban_reasons.keys())

        # Combine ban groups safely: never mask all legal actions (always keep >= 1 legal option).
        already_illegal = {ai for ai in range(n_act) if not np.isfinite(scores[ai])}
        effective_ban: set[int] = set()
        for group in (unsafe_event_ban, relic_order_ban, reopen_ban, potion_ban):
            if not group:
                continue
            cand = effective_ban | group
            if n_act - len(cand | already_illegal) > 0:
                effective_ban = cand

        if chosen in effective_ban:
            if chosen in unsafe_event_ban:
                event = "trial_double_down"
                reason = "double_down"
            elif chosen in relic_order_ban:
                event = "reward_relic_order"
                reason = relic_order_labels.get(chosen)
            elif chosen in reopen_ban:
                event = "reward_reopen"
                reason = reopen_reasons.get(chosen)
            elif chosen in potion_ban:
                event = "pointless_potion_discard"
                reason = potion_ban_reasons[chosen]
            applied_ban = set(effective_ban)
            for ai in effective_ban:
                scores[ai] = -np.inf
            chosen = int(np.argmax(scores))
        elif unsafe_event_ban and unsafe_event_ban <= effective_ban:
            # Keep Trial.DoubleDown masked out of displayed probabilities even when policy picked another option.
            applied_ban = set(unsafe_event_ban)
            for ai in applied_ban:
                scores[ai] = -np.inf

        # --- Rule 1: Instant EndTurn on guaranteed safe Poison lethal ---
        # Also evaluate after Rule 3 banned DISCARD_POTION in COMBAT so a poison-lethal turn isn't
        # stuck playing a filler card simply because raw argmax was DISCARD_POTION.
        if event in (None, "pointless_potion_discard") and self.cfg.fix_poison_lethal and kind == int(S.Kind.COMBAT):
            chosen_verb = int(acts[chosen, int(S.ActionCol.VERB)])
            if chosen_verb in (int(S.Verb.PLAY_CARD), int(S.Verb.DISCARD_POTION)):
                et = self._is_safe_poison_lethal(frame)
                if et is not None and et != chosen and np.isfinite(scores[et]):
                    event = "poison_lethal"
                    reason = None
                    chosen = et

        if not peek and event is not None:
            if event == "trial_double_down":
                self.stats.trial_double_down_blocked += 1
            elif event == "reward_relic_order":
                self.stats.record_relic_order_fix(reason or "UNKNOWN")
            elif event == "reward_reopen":
                self.stats.reward_reopens_blocked += 1
            elif event == "pointless_potion_discard":
                self.stats.record_potion_block(reason or "combat")
            elif event == "poison_lethal":
                self.stats.poison_shortcuts += 1

        if observe and not peek:
            self._observe_chosen(st, kind, frame, chosen, owned_by_slot=owned_by_slot)

        return UXGuardDecision(
            chosen=chosen,
            orig_action=orig,
            event=event,
            extra_banned=frozenset(applied_ban),
            reason=reason,
        )

    def filter_logits_and_choose(
        self,
        env_id: Any,
        frame: Any,
        logits_1d: np.ndarray,
        orig_action: int | None = None,
        *,
        preinfer_fn: PreInferFn | None = None,
    ) -> int:
        """Backwards-compatible entry point (same semantics as ux-polish/ux_guard.py)."""
        return self.evaluate(
            env_id, frame, logits_1d, orig_action=orig_action, peek=False, observe=True, preinfer_fn=preinfer_fn
        ).chosen

    def _observe_chosen(
        self,
        st: _EpisodeState,
        kind: int,
        frame: Any,
        chosen: int,
        *,
        owned_by_slot: dict[int, int] | None = None,
    ) -> None:
        S = self.S
        acts = frame.tables[int(S.Table.ACTIONS)]
        opts = frame.tables[int(S.Table.OPTIONS)]
        if acts is None or chosen < 0 or chosen >= len(acts):
            return
        verb = int(acts[chosen, int(S.ActionCol.VERB)])
        if kind == int(S.Kind.SHOP) and verb == int(S.Verb.CHOOSE_OPTION) and opts is not None:
            orow = int(acts[chosen, int(S.ActionCol.SRC_ROW)])
            if 0 <= orow < len(opts) and int(opts[orow, int(S.OptionCol.KIND)]) == int(S.OptionKind.SHOP_ENTRY):
                is_potion = (
                    (self.shop_potion_section_id >= 0 and int(opts[orow, int(S.OptionCol.KEY_ID)]) == self.shop_potion_section_id)
                    or int(opts[orow, int(S.OptionCol.REF_TABLE)]) == int(S.Table.POTIONS)
                )
                if is_potion:
                    if owned_by_slot is None:
                        owned_by_slot, _ = self._owned_potions_and_slots(frame)
                    st.shop_pending_buy_pre_slots = dict(owned_by_slot)
                    pid = -1
                    pots = frame.tables[int(S.Table.POTIONS)]
                    if pots is not None and int(opts[orow, int(S.OptionCol.REF_TABLE)]) == int(S.Table.POTIONS):
                        prow = int(opts[orow, int(S.OptionCol.REF_ROW)])
                        if 0 <= prow < len(pots):
                            pid = int(pots[prow, int(S.PotionCol.POTION_ID)])
                    st.shop_pending_buy_pid = pid
        elif kind == int(S.Kind.REWARD) and verb == int(S.Verb.CHOOSE_OPTION) and opts is not None:
            orow = int(acts[chosen, int(S.ActionCol.SRC_ROW)])
            if 0 <= orow < len(opts):
                if int(opts[orow, int(S.OptionCol.KIND)]) == int(S.OptionKind.REWARD_ITEM):
                    rk = int(opts[orow, int(S.OptionCol.KEY_ID)])
                    if rk in self.reward_card_like_ids:
                        st.pending_cr_pos = int(opts[orow, int(S.OptionCol.POS)])
                    else:
                        st.pending_cr_pos = None
                        if rk == self.reward_relic_id and st.reward_sets:
                            # Mark that a new relic is being picked on this Rewards set; on returning
                            # to REWARD, evaluate() will run 1-step pre-inference (or unblock if no
                            # preinfer_fn is wired) for any still-skipped CardReward.
                            st.reward_sets[-1].relic_pick_gen += 1
        elif kind == int(S.Kind.REWARD) and verb == int(S.Verb.PROCEED):
            st.pending_cr_pos = None
            if st.reward_sets:
                st.reward_sets.pop()
        elif kind == int(S.Kind.CARD_REWARD):
            if self._is_card_reward_skip_action(frame, chosen):
                if st.pending_cr_pos is not None:
                    pos = st.pending_cr_pos
                    if not st.reward_sets:
                        st.reward_sets.append(_RewardSetState(signature=frozenset()))
                    rset = st.reward_sets[-1]
                    rset.skipped_cr_pos.add(pos)
                    rset.skipped_cr_preinfer_allow.discard(pos)
                    rset.skipped_cr_frames[pos] = frame
                    rset.skipped_cr_checked_token[pos] = self._reward_recheck_token(rset, frame)
                    st.pending_cr_pos = None
            elif verb == int(S.Verb.PICK_OFFER_CARD):
                if st.pending_cr_pos is not None and st.reward_sets:
                    pos = st.pending_cr_pos
                    rset = st.reward_sets[-1]
                    rset.skipped_cr_pos.discard(pos)
                    rset.skipped_cr_preinfer_allow.discard(pos)
                    rset.skipped_cr_frames.pop(pos, None)
                    rset.skipped_cr_checked_token.pop(pos, None)
                st.pending_cr_pos = None
