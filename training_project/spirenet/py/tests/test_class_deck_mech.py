"""Comprehensive tests for pure-Python zero-init ``ClassDeckMechModule`` (``model.class_deck_mech = True``).

Covers:
1. Full v0.114.0 static card, power, and relic table verification against real ``vocab.json`` & ``catalog.json``:
   - Every single card/power/relic ID referenced across all 6 classes (Regent, Ironclad, Necrobinder, Silent,
     Defect, Fool) exists in v0.114.0 vocab and maps to the exact verified archetype & cancellation channels.
   - Exact legacy ``ClassMech`` cancellation bits (``RADIATE``, ``NEUROSURGE``, ``RIGHT_HAND_HAND``,
     ``ACCURACY``, ``PHANTOM_BLADES``, ``LEADING_STRIKE``, ``BLADE_SYMPHONY``, ``HYPERBEAM``, ``BARRAGE``).
   - Exact ``TacticalMech`` power corrections (10 TRUE countdown powers vs all 30 false ``PW_COUNTDOWN`` hits,
     ``NO_DRAW_POWER``, ``PAGESTORM_POWER``, ``JUGGERNAUT_POWER``, ``PHANTOM_BLADES_POWER``,
     ``CHO_BARBS_POWER``, temp Focus powers, 5 Regent Blade powers, 9 Fool missed powers).
   - Exact ``RelicMech`` corrections (``STONE_CALENDAR`` T6 vs T7, ``RUNIC_PYRAMID``, ``PAELS_TEARS``,
     ``SILVER_CRUCIBLE``/``PUMPKIN_CANDLE``/``TEA_OF_DISCOURTESY`` countdowns, ``BRIMSTONE``/``BOUND_PHYLACTERY``/
     ``FUNERARY_MASK``/``UNDYING_SIGIL``).
2. Live public-info feature extraction:
   - ``RELIC_TRADER`` pure-Python ``(LOSE, GAIN)`` role asymmetry (swapping owned/unowned flips LOSE vs GAIN
     static descriptors + learned embedding IDs + ``lose_is_used_up``; non-``RELIC_TRADER`` events stay 0.0;
     perturbing ``option_in`` breaks commutative sum-pooling invariance).
   - ``HISTORY_COURSE`` 2 per-card hand-cost scalars (with & without ``public_inputs_v2``, playable Attack only).
   - 0-hop ``Zone.DECK`` ``CardCol.COUNT``-weighted archetype density across ``CARD_REWARD``/``SHOP``/``REST``/
     ``EVENT``/``CARD_SELECT``/``COMBAT``, plus Regent ``SOVEREIGN_BLADE`` in Draw/Discard + ``CONQUEROR_POWER``
     on enemy, Necro ``souls_in_exhaust``/``ethereal_in_exhaust``/``player_doom_vs_hp``/``osty``, and Fool's 9
     missed powers.
3. Exact ``0.0`` Step-0 bit-for-bit parity (CPU & CUDA, fp32 & bf16) on both 4M plain and 19M full
   (``relic_mech + class_mech + tactical_mech + structured_obs + public_inputs_v2 + plan_slots=1 + fool_mech
   + crystal_mech``), zero RNG side effects, Step-1 & Step-2 non-zero finite gradients,
   ``torch.compile(fullgraph=True, backend="aot_eager")`` 0 graph breaks, and CUDA ``GraphRunner`` bf16 pass.
4. End-to-end ``migrate_class_deck_mech`` (CLI & API), AdamW state preservation across all existing groups,
   separate ``class_deck_mech`` decay + no-decay groups, ``class_deck_mech_lr_mult=10.0`` hot-swap & rollback
   ``10.0 -> 1.0``, and ``Learner.load(..., migrate_class_deck_mech=True)``.
"""
from __future__ import annotations

import os

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.class_deck_mech import (
    CD_CARD_IN_DIM,
    CD_DEF_ORB_DARK,
    CD_DEF_ORB_FROST,
    CD_DEF_ORB_GLASS,
    CD_DEF_ORB_LIGHTNING,
    CD_DEF_ORB_PAYOFF_EVOKE,
    CD_DEF_ORB_PLASMA_ENERGY,
    CD_DEF_ORB_SLOT,
    CD_DEF_POWER_ENGINE,
    CD_DEF_STATUS_ENGINE,
    CD_DEF_TRUE_FOCUS,
    CD_DEF_ZERO_CLAW,
    CD_FIX_FALSE_DISCARD,
    CD_FIX_FALSE_DOOM,
    CD_FIX_FALSE_FOCUS,
    CD_FIX_FALSE_ORB_CHANNEL,
    CD_FIX_FALSE_SHIV_GEN,
    CD_FIX_FALSE_SHIV_PAYOFF,
    CD_FIX_FALSE_STAR_GEN,
    CD_FOOL_AIM_BURST,
    CD_FOOL_KI_STRETCH_TAROT,
    CD_FOOL_MELODY_PAYOFF,
    CD_FOOL_SADNESS_JOY,
    CD_GLOBAL_DECK_DIM,
    CD_GLOBAL_IN_DIM,
    CD_IC_BLOCK_SCALE,
    CD_IC_EXHAUST_ENGINE,
    CD_IC_EXHAUST_PAYOFF,
    CD_IC_SELF_DMG_GEN,
    CD_IC_SELF_DMG_PAYOFF,
    CD_IC_STR_MULTIHIT_AOE,
    CD_IC_VULN_SYNERGY,
    CD_LIVE_HC_CHEAPER_CACHED,
    CD_LIVE_HC_CHEAPER_HAND_MAX,
    CD_NEC_DOOM_GEN,
    CD_NEC_DOOM_PAYOFF,
    CD_NEC_ETHEREAL,
    CD_NEC_ETHEREAL_PAYOFF,
    CD_NEC_HIGHCOST_UTIL,
    CD_NEC_OSTY_ATTACK,
    CD_NEC_OSTY_PAYOFF,
    CD_NEC_SOUL_GEN,
    CD_NEC_SOUL_PAYOFF,
    CD_OPTION_IN_DIM,
    CD_POWER_IN_DIM,
    CD_REG_COLORLESS_TOP_SKILL,
    CD_REG_CREATION_GEN,
    CD_REG_CREATION_PAYOFF,
    CD_REG_FORGE_GEN,
    CD_REG_MINION_TOKEN,
    CD_REG_SB_PAYOFF,
    CD_REG_STAR_PAYOFF,
    CD_REG_TRUE_STAR_GEN,
    CD_RELIC_IN_DIM,
    CD_SIL_COMBO_HIGHVAL,
    CD_SIL_DRAW_ENGINE,
    CD_SIL_POISON_GEN,
    CD_SIL_POISON_PAYOFF,
    CD_SIL_SHIV_PAYOFF,
    CD_SIL_SLY_DISCARD_GEN,
    CD_SIL_SLY_DISCARD_PAYOFF,
    CD_SIL_TRUE_SHIV_GEN,
    COUNTDOWN_RELIC_THRESHOLDS,
    D_TRADER_EMB,
    ETHEREAL_KEYWORD_BIT,
    FALSE_COUNTDOWN_POWERS,
    FOOL_MISSED_POWERS,
    GC_DECK_TOTAL,
    GC_FOOL_PW_ALL_IS_WELL,
    GC_FOOL_PW_ARCHERY,
    GC_FOOL_PW_ECSTASY,
    GC_FOOL_PW_ENNUI,
    GC_FOOL_PW_HIDDEN_ROOTS,
    GC_FOOL_PW_MOTIF,
    GC_FOOL_PW_MYTHIC_FORM,
    GC_FOOL_PW_TUNE,
    GC_FOOL_PW_VIOLENT_CHORD,
    GC_HAS_NO_DRAW,
    GC_IC_HP_LOSS_COMBAT,
    GC_NEC_ETHEREAL_EXHAUST,
    GC_NEC_OSTY_ALIVE,
    GC_NEC_OSTY_HP,
    GC_NEC_OSTY_MAX_HP,
    GC_NEC_PLAYER_DOOM_AMT,
    GC_NEC_PLAYER_DOOM_LETHAL,
    GC_NEC_PLAYER_DOOM_VS_HP,
    GC_NEC_SOULS_EXHAUST,
    GC_OWNS_HISTORY_COURSE,
    GC_OWNS_PAELS_TEARS,
    GC_OWNS_RUNIC_PYRAMID,
    GC_PW_CONQUEROR_ENEMY,
    GC_PW_FURNACE,
    GC_PW_PARRY,
    GC_PW_SEEKING_EDGE,
    GC_PW_SWORD_SAGE,
    GC_REG_STAR_CREATION_PW,
    GC_SB_ANYWHERE_CNT,
    GC_SB_IN_DRAW_DISCARD,
    GC_SB_IN_HAND,
    GC_SB_MAX_REPLAY,
    GC_SB_MAX_TOTAL_DMG,
    GC_STONE_CAL_ARMED_T7,
    N_TRADER_OPT_META,
    N_TRADER_RELIC_DESC,
    PC_FIX_FALSE_BLK_PERSIST,
    PC_FIX_FALSE_COUNTDOWN,
    PC_FIX_FALSE_EXHAUST,
    PC_FIX_FALSE_ORB,
    PC_FOOL_MISSED_POWER,
    PC_LIVE_TRUE_CD_IMMINENT,
    PC_NO_DRAW_DEBUFF,
    PC_REGENT_BLADE_POWER,
    PC_TEMP_FOCUS_NEG,
    PC_TEMP_FOCUS_POS,
    PC_TRUE_COUNTDOWN,
    PC_TRUE_THORNS,
    RC_CLASS_SYNERGY_UNTAGGED,
    RC_CONSERVE_ENERGY,
    RC_FIX_FALSE_CNT_TURN,
    RC_FIX_FALSE_REWARD_DMG,
    RC_FIX_FALSE_REWARD_DRAW,
    RC_LIVE_CD_EXHAUSTED,
    RC_LIVE_CD_IS_COUNTDOWN,
    RC_LIVE_CD_LAST_CHARGE,
    RC_LIVE_CD_REMAINING_NORM,
    RC_LIVE_STONE_CAL_ARMED,
    RC_LIVE_STONE_CAL_FALSE_T6,
    RC_RETAIN_HAND,
    REGENT_BLADE_POWERS,
    TRUE_COUNTDOWN_POWERS,
    ClassDeckMechModule,
    _DEF_ORB_DARK,
    _DEF_ORB_FROST,
    _DEF_ORB_GLASS,
    _DEF_ORB_LIGHTNING,
    _DEF_ORB_PAYOFF_EVOKE,
    _DEF_ORB_PLASMA_ENERGY,
    _DEF_ORB_SLOT_NEG,
    _DEF_ORB_SLOT_POS,
    _DEF_POWER_ENGINE,
    _DEF_STATUS_ENGINE,
    _DEF_TRUE_FOCUS,
    _DEF_TRUE_ORB_CHANNEL,
    _DEF_ZERO_CLAW,
    _FOOL_AIM_BURST,
    _FOOL_KI_STRETCH_TAROT,
    _FOOL_MELODY_PAYOFF,
    _FOOL_SADNESS_JOY,
    _IC_BLOCK_SCALE,
    _IC_EXHAUST_ENGINE,
    _IC_EXHAUST_PAYOFF,
    _IC_SELF_DMG_GEN,
    _IC_SELF_DMG_PAYOFF,
    _IC_STR_MULTIHIT_AOE,
    _IC_VULN_SYNERGY,
    _NEC_DOOM_GEN,
    _NEC_DOOM_PAYOFF,
    _NEC_ETHEREAL_EXTRA,
    _NEC_ETHEREAL_PAYOFF,
    _NEC_HIGHCOST_UTIL,
    _NEC_OSTY_ATTACK,
    _NEC_OSTY_PAYOFF,
    _NEC_SOUL_GEN,
    _NEC_SOUL_PAYOFF,
    _REG_CREATION_GEN,
    _REG_CREATION_PAYOFF,
    _REG_FORGE_GEN,
    _REG_MINION_TOKEN,
    _REG_SB_PAYOFF,
    _REG_STAR_PAYOFF,
    _REG_TOP_SKILL_UTIL,
    _REG_TRUE_STAR_GEN,
    _REL_CLASS_SYNERGY_UNTAGGED,
    _REL_FALSE_CNT_TURN,
    _SIL_COMBO_HIGHVAL,
    _SIL_DRAW_ENGINE,
    _SIL_POISON_GEN,
    _SIL_POISON_PAYOFF,
    _SIL_SHIV_PAYOFF,
    _SIL_SLY_DISCARD_GEN,
    _SIL_SLY_DISCARD_PAYOFF,
    _SIL_TRUE_SHIV_GEN,
    build_class_deck_card_table,
    build_class_deck_power_table,
    build_class_deck_relic_table,
    build_relic_trader_static_table,
)
from spire.critic import CriticConfig, CriticPPOConfig
from spire.evalpanel import load_policy_net
from spire.learner import Learner, PPOConfig
from spire.migrate_class_deck_mech import (
    class_deck_mech_added_keys,
    main as migrate_cli_main,
    migrate_checkpoint,
    verify_zero_step_class_deck_mech,
)
from spire.model import GraphRunner, OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.plans import PlanConfig
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    OptionCol,
    OptionKind,
    PowerCol,
    PubCardMetaCol,
    PubCardMetaRole,
    RefCategory,
    RefCol,
    RelicCol,
    RelicFlag,
    SeatCol,
    Table,
    VarCol,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tactical_mech import PW_COUNTDOWN, load_localization_tables, parse_power_mech
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.train import ModelSection, TrainConfig, config_dict
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

REAL_VOCAB_DIR = Path(
    os.environ.get("SPIREHOST_VOCAB_DIR", str(Path(__file__).resolve().parents[2] / "host" / "vocab"))
)
REAL_VOCAB = REAL_VOCAB_DIR / "vocab.json"
REAL_CATALOG = REAL_VOCAB_DIR / "catalog.json"


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=19), v)
    return v, c


@pytest.fixture(scope="module")
def real_vc() -> tuple[Vocab, Catalog]:
    if not (REAL_VOCAB.is_file() and REAL_CATALOG.is_file()):
        pytest.skip(f"real v0.114.0 vocab/catalog not present at {REAL_VOCAB_DIR}")
    v = Vocab.load(REAL_VOCAB)
    c = Catalog.load(REAL_CATALOG, v)
    return v, c


# --------------------------------------------------------------------------- 1. Static v0.114.0 Table Verification


def test_all_canonical_ids_exist_in_real_v01140_vocab(real_vc: tuple[Vocab, Catalog]) -> None:
    """Every single card, power, relic, and event ID hardcoded in class_deck_mech MUST exist in real v0.114.0 vocab."""
    vocab, _ = real_vc
    card_idx = vocab["card"].index
    power_idx = vocab["power"].index
    relic_idx = vocab["relic"].index
    event_idx = vocab["event"].index

    card_sets = (
        _REG_CREATION_GEN, _REG_CREATION_PAYOFF, _REG_FORGE_GEN, _REG_SB_PAYOFF,
        _REG_TRUE_STAR_GEN, _REG_STAR_PAYOFF, _REG_MINION_TOKEN, _REG_TOP_SKILL_UTIL,
        _IC_EXHAUST_ENGINE, _IC_EXHAUST_PAYOFF, _IC_SELF_DMG_GEN, _IC_SELF_DMG_PAYOFF,
        _IC_STR_MULTIHIT_AOE, _IC_VULN_SYNERGY, _IC_BLOCK_SCALE,
        _NEC_DOOM_GEN, _NEC_DOOM_PAYOFF, _NEC_SOUL_GEN, _NEC_SOUL_PAYOFF,
        _NEC_OSTY_ATTACK, _NEC_OSTY_PAYOFF, _NEC_ETHEREAL_EXTRA, _NEC_ETHEREAL_PAYOFF,
        _NEC_HIGHCOST_UTIL,
        _SIL_POISON_GEN, _SIL_POISON_PAYOFF, _SIL_TRUE_SHIV_GEN, _SIL_SHIV_PAYOFF,
        _SIL_SLY_DISCARD_GEN, _SIL_SLY_DISCARD_PAYOFF, _SIL_DRAW_ENGINE, _SIL_COMBO_HIGHVAL,
        _DEF_TRUE_FOCUS, _DEF_ORB_SLOT_POS, _DEF_ORB_SLOT_NEG, _DEF_ORB_FROST,
        _DEF_ORB_LIGHTNING, _DEF_ORB_DARK, _DEF_ORB_PLASMA_ENERGY, _DEF_ORB_GLASS,
        _DEF_ORB_PAYOFF_EVOKE, _DEF_STATUS_ENGINE, _DEF_ZERO_CLAW, _DEF_POWER_ENGINE,
        _DEF_TRUE_ORB_CHANNEL,
        _FOOL_MELODY_PAYOFF, _FOOL_AIM_BURST, _FOOL_SADNESS_JOY, _FOOL_KI_STRETCH_TAROT,
    )
    missing_cards = sorted({nm for s in card_sets for nm in s if nm not in card_idx})
    assert not missing_cards, f"Unknown card IDs not in v0.114.0 vocab: {missing_cards}"

    power_sets = (TRUE_COUNTDOWN_POWERS, FALSE_COUNTDOWN_POWERS, REGENT_BLADE_POWERS, FOOL_MISSED_POWERS)
    extra_powers = {
        "NO_DRAW_POWER", "PAGESTORM_POWER", "JUGGERNAUT_POWER", "PHANTOM_BLADES_POWER",
        "CHO_BARBS_POWER", "HOTFIX_POWER", "SYNCHRONIZE_POWER", "FOCUSED_STRIKE_POWER",
        "HYPERBEAM_FOCUS_DOWN_POWER", "DOOM_POWER", "BLACK_HOLE_POWER", "CHILD_OF_THE_STARS_POWER",
        "ARSENAL_POWER", "PILLAR_OF_CREATION_POWER", "THE_SEALED_THRONE_POWER", "GENESIS_POWER",
    }
    missing_powers = sorted({nm for s in (*power_sets, extra_powers) for nm in s if nm not in power_idx})
    assert not missing_powers, f"Unknown power IDs not in v0.114.0 vocab: {missing_powers}"

    relic_ids = (
        set(_REL_FALSE_CNT_TURN)
        | set(_REL_CLASS_SYNERGY_UNTAGGED)
        | set(COUNTDOWN_RELIC_THRESHOLDS)
        | {"HISTORY_COURSE", "STONE_CALENDAR", "RUNIC_PYRAMID", "PAELS_TEARS", "FUNERARY_MASK", "UNDYING_SIGIL"}
    )
    missing_relics = sorted(nm for nm in relic_ids if nm not in relic_idx)
    assert not missing_relics, f"Unknown relic IDs not in v0.114.0 vocab: {missing_relics}"
    assert "RELIC_TRADER" in event_idx


def test_static_card_table_all_6_classes_and_cancellations(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    tbl, is_atk, base_cost = build_class_deck_card_table(catalog)
    cidx = vocab["card"].index

    def row(nm: str) -> np.ndarray:
        return tbl[cidx[nm]]

    # Regent: Creation, Forge/SB, StarGen (RADIATE fixed, THE_SEALED_THRONE added), StarPayoff, Minion
    assert row("MANIFEST_AUTHORITY")[CD_REG_CREATION_GEN] == 1.0
    assert row("ARSENAL")[CD_REG_CREATION_PAYOFF] == 1.0
    assert row("PILLAR_OF_CREATION")[CD_REG_CREATION_PAYOFF] == 1.0
    for nm in ("SOVEREIGN_BLADE", "SEEKING_EDGE", "CONQUEROR", "THE_SMITH", "BEAT_INTO_SHAPE",
               "SUMMON_FORTH", "PARRY", "SWORD_SAGE", "FURNACE", "REFINE_BLADE", "WROUGHT_IN_WAR"):
        assert row(nm)[CD_REG_SB_PAYOFF] == 1.0, nm
    assert row("THE_SEALED_THRONE")[CD_REG_TRUE_STAR_GEN] == 1.0
    assert row("RADIATE")[CD_REG_TRUE_STAR_GEN] == 0.0
    assert row("RADIATE")[CD_REG_STAR_PAYOFF] == 1.0
    assert row("RADIATE")[CD_FIX_FALSE_STAR_GEN] == 1.0
    assert int((tbl[:, CD_FIX_FALSE_STAR_GEN] > 0.5).sum()) == 1
    for nm in ("BLACK_HOLE", "CHILD_OF_THE_STARS", "STARDUST", "GENESIS", "ALIGNMENT", "DECISIONS_DECISIONS"):
        assert row(nm)[CD_REG_STAR_PAYOFF] == 1.0, nm
    for nm in ("MINION_STRIKE", "MINION_DIVE_BOMB", "MINION_SACRIFICE", "BEGONE", "CHARGE", "GUARDS"):
        assert row(nm)[CD_REG_MINION_TOKEN] == 1.0, nm

    # Ironclad: Exhaust, SelfDamage, Strength/MultiHit/AoE, Vuln, BlockScale
    for nm in ("SECOND_WIND", "FIEND_FIRE", "BURNING_PACT", "TRUE_GRIT", "FORGOTTEN_RITUAL", "CORRUPTION"):
        assert row(nm)[CD_IC_EXHAUST_ENGINE] == 1.0, nm
    for nm in ("DARK_EMBRACE", "FEEL_NO_PAIN", "HOWL_FROM_BEYOND", "ASHEN_STRIKE", "PACTS_END"):
        assert row(nm)[CD_IC_EXHAUST_PAYOFF] == 1.0, nm
    for nm in ("CRIMSON_MANTLE", "BLOODLETTING", "OFFERING", "HEMOKINESIS", "BLOOD_WALL", "INFERNO"):
        assert row(nm)[CD_IC_SELF_DMG_GEN] == 1.0, nm
    for nm in ("RUPTURE", "BLOOD_WALL", "TEAR_ASUNDER", "INFERNO", "SPITE"):
        assert row(nm)[CD_IC_SELF_DMG_PAYOFF] == 1.0, nm
    for nm in ("WHIRLWIND", "ONE_TWO_PUNCH", "DEMON_FORM"):
        assert row(nm)[CD_IC_STR_MULTIHIT_AOE] == 1.0, nm
    assert row("BASH")[CD_IC_VULN_SYNERGY] == 1.0
    assert row("BARRICADE")[CD_IC_BLOCK_SCALE] == 1.0 and row("BODY_SLAM")[CD_IC_BLOCK_SCALE] == 1.0

    # Necrobinder: Doom (NEUROSURGE fixed!), Soul, Osty, Ethereal, RIGHT_HAND_HAND fix
    assert row("REAPER_FORM")[CD_NEC_DOOM_GEN] == 1.0
    assert row("NEUROSURGE")[CD_NEC_DOOM_GEN] == 0.0
    assert row("NEUROSURGE")[CD_FIX_FALSE_DOOM] == 1.0
    assert int((tbl[:, CD_FIX_FALSE_DOOM] > 0.5).sum()) == 1
    for nm in ("NO_ESCAPE", "TIMES_UP", "END_OF_DAYS", "DEATHS_DOOR", "SHROUD", "BLIGHT_STRIKE", "NEGATIVE_PULSE"):
        assert row(nm)[CD_NEC_DOOM_PAYOFF] == 1.0, nm
    for nm in ("GRAVE_WARDEN", "DIRGE", "SEVERANCE", "SOUL"):
        assert row(nm)[CD_NEC_SOUL_GEN] == 1.0, nm
    for nm in ("DEVOUR_LIFE", "SOUL_STORM", "HAUNT"):
        assert row(nm)[CD_NEC_SOUL_PAYOFF] == 1.0, nm
    for nm in ("SIC_EM", "RATTLE", "FLATTEN", "CALCIFY", "SQUEEZE", "SENTRY_MODE", "SACRIFICE", "CLEANSE", "BONE_SHARDS"):
        assert row(nm)[CD_NEC_OSTY_PAYOFF] == 1.0, nm
    assert row("SWEEPING_GAZE")[CD_NEC_OSTY_ATTACK] == 1.0
    assert row("EIDOLON")[CD_NEC_ETHEREAL_PAYOFF] == 1.0
    assert row("TRANSFIGURE")[CD_NEC_HIGHCOST_UTIL] == 1.0
    assert row("DEATH_MARCH")[CD_NEC_HIGHCOST_UTIL] == 1.0
    assert row("RIGHT_HAND_HAND")[CD_FIX_FALSE_DISCARD] == 1.0

    # Silent: Poison, Shiv (ACCURACY/PHANTOM_BLADES NOT ShivGen!), ALL 8 Sly cards, Draw, Combo
    assert row("DEADLY_POISON")[CD_SIL_POISON_GEN] == 1.0
    assert row("ACCELERANT")[CD_SIL_POISON_PAYOFF] == 1.0
    assert row("BLADE_DANCE")[CD_SIL_TRUE_SHIV_GEN] == 1.0
    for nm in ("ACCURACY", "PHANTOM_BLADES"):
        assert row(nm)[CD_SIL_TRUE_SHIV_GEN] == 0.0, nm
        assert row(nm)[CD_SIL_SHIV_PAYOFF] == 1.0, nm
        assert row(nm)[CD_FIX_FALSE_SHIV_GEN] == 1.0, nm
    for nm in ("LEADING_STRIKE", "BLADE_SYMPHONY"):
        assert row(nm)[CD_SIL_TRUE_SHIV_GEN] == 1.0, nm
        assert row(nm)[CD_FIX_FALSE_SHIV_PAYOFF] == 1.0, nm
    for nm in ("ACCURACY", "KNIFE_TRAP", "PHANTOM_BLADES", "FAN_OF_KNIVES", "UP_MY_SLEEVE", "FINISHER", "TRACKING"):
        assert row(nm)[CD_SIL_SHIV_PAYOFF] == 1.0, nm
    # Every CardKeyword.Sly card in catalog MUST have CD_SIL_SLY_DISCARD_PAYOFF == 1.0
    sly_cards = [
        vocab["card"].entries[idx]
        for idx, lv in catalog.entries["card"].items()
        if "Sly" in (lv[0].get("keywords") or ())
    ]
    assert len(sly_cards) >= 7
    for nm in sly_cards + ["MASTER_PLANNER", "HAND_TRICK"]:
        assert row(nm)[CD_SIL_SLY_DISCARD_PAYOFF] == 1.0, nm
    assert row("SPEEDSTER")[CD_SIL_DRAW_ENGINE] == 1.0
    for nm in ("BURST", "NIGHTMARE", "BULLET_TIME", "CORROSIVE_WAVE", "THE_HUNT"):
        assert row(nm)[CD_SIL_COMBO_HIGHVAL] == 1.0, nm

    # Defect: Focus (HYPERBEAM fixed!), OrbSlot (signed!), Orb types, Payoff/Evoke, StatusEngine, ZeroClaw
    assert row("DEFRAGMENT")[CD_DEF_TRUE_FOCUS] == 1.0 and row("BIASED_COGNITION")[CD_DEF_TRUE_FOCUS] == 1.0
    assert row("HYPERBEAM")[CD_DEF_TRUE_FOCUS] == 0.0 and row("HYPERBEAM")[CD_FIX_FALSE_FOCUS] == 1.0
    assert row("CAPACITOR")[CD_DEF_ORB_SLOT] == 1.0
    assert row("MODDED")[CD_DEF_ORB_SLOT] == 1.0
    assert row("BULK_UP")[CD_DEF_ORB_SLOT] == -1.0
    assert row("GLACIER")[CD_DEF_ORB_FROST] == 1.0 and row("BALL_LIGHTNING")[CD_DEF_ORB_LIGHTNING] == 1.0
    for nm in ("SHADOW_SHIELD", "NULL", "DARKNESS"):
        assert row(nm)[CD_DEF_ORB_DARK] == 1.0, nm
    for nm in ("METEOR_STRIKE", "TEMPEST", "FUSION"):
        assert row(nm)[CD_DEF_ORB_PLASMA_ENERGY] == 1.0, nm
    for nm in ("SPINNER", "GLASSWORK", "REFRACT"):
        assert row(nm)[CD_DEF_ORB_GLASS] == 1.0, nm
    for nm in ("CONSUMING_SHADOW", "MULTI_CAST", "SHATTER", "SYNCHRONIZE", "LOOP", "BARRAGE", "VOLTAIC"):
        assert row(nm)[CD_DEF_ORB_PAYOFF_EVOKE] == 1.0, nm
    assert row("BARRAGE")[CD_FIX_FALSE_ORB_CHANNEL] == 1.0
    for nm in ("TRASH_TO_TREASURE", "COMPACT", "BOOST_AWAY", "FIGHT_THROUGH", "GUNK_UP",
               "OVERCLOCK", "TURBO", "SMOKESTACK", "ITERATION", "ROCKET_PUNCH", "SCAVENGE"):
        assert row(nm)[CD_DEF_STATUS_ENGINE] == 1.0, nm
    for nm in ("CLAW", "FERAL", "ALL_FOR_ONE", "SUBROUTINE"):
        assert row(nm)[CD_DEF_ZERO_CLAW] == 1.0, nm
    assert row("ECHO_FORM")[CD_DEF_POWER_ENGINE] == 1.0

    # Fool complement
    assert int((tbl[:, CD_FOOL_MELODY_PAYOFF] > 0.5).sum()) == 17
    assert row("HEAVY_SHOT")[CD_FOOL_AIM_BURST] == 1.0
    assert row("ALL_IS_WELL")[CD_FOOL_SADNESS_JOY] == 1.0
    assert row("MYTHIC_FORM")[CD_FOOL_KI_STRETCH_TAROT] == 1.0

    # Attack flag & base cost sanity (for HISTORY_COURSE)
    assert bool(is_atk[cidx["STRIKE_IRONCLAD"]]) is True
    assert bool(is_atk[cidx["BLUDGEON"]]) is True and base_cost[cidx["BLUDGEON"]] == 3.0
    assert bool(is_atk[cidx["DEFEND_IRONCLAD"]]) is False


def test_static_power_and_relic_correction_tables(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    p_tbl = build_class_deck_power_table(vocab, catalog)
    pidx = vocab["power"].index
    loc_pows = load_localization_tables().get("powers", {})

    # 1. TRUE vs FALSE countdown separation: EVERY power flagged PW_COUNTDOWN by tactical_mech MUST be classified!
    for nm in TRUE_COUNTDOWN_POWERS:
        assert p_tbl[pidx[nm], PC_TRUE_COUNTDOWN] == 1.0, nm
        assert p_tbl[pidx[nm], PC_FIX_FALSE_COUNTDOWN] == 0.0, nm

    twelve_primary = (
        "FEEL_NO_PAIN_POWER", "RUPTURE_POWER", "CRIMSON_MANTLE_POWER", "DEMON_FORM_POWER",
        "RAGE_POWER", "PLATING_POWER", "SHROUD_POWER", "SPIRIT_OF_ASH_POWER",
        "DANSE_MACABRE_POWER", "AFTERIMAGE_POWER", "THE_HUNT_POWER", "COOLANT_POWER",
    )
    for nm in twelve_primary:
        assert p_tbl[pidx[nm], PC_TRUE_COUNTDOWN] == 0.0, nm
        assert p_tbl[pidx[nm], PC_FIX_FALSE_COUNTDOWN] == 1.0, nm

    # Zero unclassified legacy PW_COUNTDOWN powers across the ENTIRE 306-power vocab
    for idx, nm in enumerate(vocab["power"].entries):
        if nm.startswith("<"):
            continue
        lv = catalog.entries.get("power", {}).get(idx)
        rec = lv[0] if isinstance(lv, list) and lv else None
        legacy = parse_power_mech(nm, rec, str(loc_pows.get(f"{nm}.description", "")))
        if legacy[PW_COUNTDOWN] > 0.5:
            assert (p_tbl[idx, PC_TRUE_COUNTDOWN] > 0.5) ^ (p_tbl[idx, PC_FIX_FALSE_COUNTDOWN] > 0.5), nm

    # Specific power corrections
    assert p_tbl[pidx["NO_DRAW_POWER"], PC_NO_DRAW_DEBUFF] == 1.0
    assert p_tbl[pidx["PAGESTORM_POWER"], PC_FIX_FALSE_ORB] == 1.0
    assert p_tbl[pidx["JUGGERNAUT_POWER"], PC_FIX_FALSE_EXHAUST] == 1.0
    assert p_tbl[pidx["PHANTOM_BLADES_POWER"], PC_FIX_FALSE_BLK_PERSIST] == 1.0
    assert p_tbl[pidx["CHO_BARBS_POWER"], PC_TRUE_THORNS] == 1.0
    assert p_tbl[pidx["HOTFIX_POWER"], PC_TEMP_FOCUS_POS] == 1.0
    assert p_tbl[pidx["SYNCHRONIZE_POWER"], PC_TEMP_FOCUS_POS] == 1.0
    assert p_tbl[pidx["HYPERBEAM_FOCUS_DOWN_POWER"], PC_TEMP_FOCUS_NEG] == 1.0
    for nm in REGENT_BLADE_POWERS:
        assert p_tbl[pidx[nm], PC_REGENT_BLADE_POWER] == 1.0, nm
    for nm in FOOL_MISSED_POWERS:
        assert p_tbl[pidx[nm], PC_FOOL_MISSED_POWER] == 1.0, nm

    # 2. Relic static table & RelicTrader descriptors
    r_tbl, r_cd = build_class_deck_relic_table(vocab)
    rt_tbl = build_relic_trader_static_table(vocab, catalog)
    ridx = vocab["relic"].index
    assert r_tbl[ridx["RUNIC_PYRAMID"], RC_RETAIN_HAND] == 1.0
    assert r_tbl[ridx["PAELS_TEARS"], RC_CONSERVE_ENERGY] == 1.0
    for nm in ("BRIMSTONE", "BOUND_PHYLACTERY", "PHYLACTERY_UNBOUND"):
        assert r_tbl[ridx[nm], RC_FIX_FALSE_CNT_TURN] == 1.0, nm
    assert r_tbl[ridx["FUNERARY_MASK"], RC_FIX_FALSE_REWARD_DRAW] == 1.0
    assert r_tbl[ridx["UNDYING_SIGIL"], RC_FIX_FALSE_REWARD_DMG] == 1.0
    assert r_tbl[ridx["FENCING_MANUAL"], RC_CLASS_SYNERGY_UNTAGGED] == 1.0
    assert r_cd[ridx["SILVER_CRUCIBLE"]] == 3.0
    assert r_cd[ridx["PUMPKIN_CANDLE"]] == 5.0
    assert r_cd[ridx["TEA_OF_DISCOURTESY"]] == 1.0

    # RelicTrader static descriptor: ASTROLABE (Ancient + upon_pickup_only) vs LANTERN (Common + energy)
    assert rt_tbl[ridx["ASTROLABE"], 6] == 1.0   # Ancient
    assert rt_tbl[ridx["ASTROLABE"], 15] == 1.0  # upon_pickup_only
    assert rt_tbl[ridx["LANTERN"], 1] == 1.0     # Common
    assert rt_tbl[ridx["LANTERN"], 15] == 0.0    # NOT upon_pickup_only
    assert rt_tbl[ridx["LANTERN"], 16] == 1.0    # energy_relic


# --------------------------------------------------------------------------- 2. Frame Builders & Live Feature Tests


def _build_relic_trader_frame(
    vocab: Vocab,
    *,
    event_name: str = "RELIC_TRADER",
    owned_relics: list[tuple[str, int]],  # (name, flags)
    trade_pairs: list[tuple[str, str]],   # (ref0_name, ref1_name) per option
    with_fc_calc: bool = False,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 5
    b.glob[G.KIND] = int(Kind.EVENT)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 0
    b.glob[G.EVENT_ID] = vocab["event"].index[event_name]
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=-1, private_visible=1, alive=1, hp=60, max_hp=80, gold=120)

    for pos, (rname, rflags) in enumerate(owned_relics):
        b.add(
            Table.RELICS,
            seat=0,
            zone=int(ItemZone.OWNED),
            pos=pos,
            relic_id=vocab["relic"].index[rname],
            status=2,
            counter=-1,
            flags=rflags,
        )

    for pos, (r0, r1) in enumerate(trade_pairs):
        opt_row = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.EVENT_OPTION),
            seat=0,
            pos=pos,
            key_id=2,
            ref_table=-1,
            ref_row=-1,
        )
        refs = b.new_rows(Table.REFS, 2)
        refs[0, RefCol.CATEGORY] = int(RefCategory.RELIC)
        refs[0, RefCol.VOCAB_ID] = vocab["relic"].index[r0]
        refs[0, RefCol.ENT_TABLE] = -1
        refs[0, RefCol.ENT_ROW] = -1
        refs[1, RefCol.CATEGORY] = int(RefCategory.RELIC)
        refs[1, RefCol.VOCAB_ID] = vocab["relic"].index[r1]
        refs[1, RefCol.ENT_TABLE] = -1
        refs[1, RefCol.ENT_ROW] = -1
        b.attach(Table.REFS, opt_row, refs)
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=opt_row, tgt_row=-1)

    if with_fc_calc:
        b.forecast = np.zeros((0, 9), np.int64)
        b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    return b.build(hashes=True)


def _build_rich_combat_frame(
    vocab: Vocab,
    *,
    char_name: str = "IRONCLAD",
    player_hp: int = 60,
    hp_loss_combat: int = 0,
    hand_cards: list[tuple[str, int, bool, int]] = (),     # (name, energy_cost, can_play, replay)
    draw_cards: list[tuple[str, int, int, int]] = (),      # (name, count, dmg_var, replay)
    discard_cards: list[tuple[str, int, int, int]] = (),   # (name, count, dmg_var, replay)
    exhaust_cards: list[tuple[str, int, int]] = (),        # (name, count, kw_bits)
    relics: list[tuple[str, int, int, int]] = (),          # (name, status, counter, flags)
    player_powers: list[tuple[str, int]] = (),
    enemy_powers: list[tuple[str, int]] = (),
    osty_hp: tuple[int, int] | None = None,                # (hp, max_hp)
    hc_cached_card: tuple[str, int] | None = None,         # (card_name, energy_cost) for PUB_CARD_META
    with_fc_calc: bool = False,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 2, 10
    b.glob[G.KIND] = int(Kind.COMBAT)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 1
    b.glob[G.COMBAT_ROUND] = 3
    char_id = vocab["character"].index.get(char_name, 2)
    b.add(
        Table.SEATS,
        seat=0,
        character_id=char_id,
        creature_row=0,
        private_visible=1,
        alive=1,
        hp=player_hp,
        max_hp=80,
        energy=3,
        max_energy=3,
        hand_count=len(hand_cards),
        hp_loss_events_combat=hp_loss_combat,
    )
    p_row = b.add(
        Table.CREATURES,
        kind=int(CreatureKind.PLAYER),
        seat=0,
        pos=0,
        model_id=char_id,
        hp=player_hp,
        max_hp=80,
        alive=1,
        hittable=1,
    )
    if player_powers:
        pr = b.new_rows(Table.POWERS, len(player_powers))
        for i, (pn, amt) in enumerate(player_powers):
            pr[i, PowerCol.POWER_ID] = vocab["power"].index[pn]
            pr[i, PowerCol.AMOUNT] = amt
            pr[i, PowerCol.APPLIER_ROW] = p_row
        b.attach(Table.POWERS, p_row, pr)

    e_row = b.add(
        Table.CREATURES,
        kind=int(CreatureKind.ENEMY),
        seat=-1,
        pos=0,
        model_id=2,
        hp=50,
        max_hp=50,
        alive=1,
        hittable=1,
    )
    if enemy_powers:
        pr = b.new_rows(Table.POWERS, len(enemy_powers))
        for i, (pn, amt) in enumerate(enemy_powers):
            pr[i, PowerCol.POWER_ID] = vocab["power"].index[pn]
            pr[i, PowerCol.AMOUNT] = amt
            pr[i, PowerCol.APPLIER_ROW] = p_row
        b.attach(Table.POWERS, e_row, pr)

    if osty_hp is not None:
        ohp, omax = osty_hp
        osty_mid = vocab["monster"].index.get("OSTY", 2)
        b.add(
            Table.CREATURES,
            kind=int(CreatureKind.PET),
            seat=0,
            pos=0,
            model_id=osty_mid,
            hp=ohp,
            max_hp=omax,
            alive=1 if ohp > 0 else 0,
            hittable=1 if ohp > 0 else 0,
        )

    hc_rel_row = -1
    for pos, (rname, rstatus, rcnt, rflags) in enumerate(relics):
        rr = b.add(
            Table.RELICS,
            seat=0,
            zone=int(ItemZone.OWNED),
            pos=pos,
            relic_id=vocab["relic"].index[rname],
            status=rstatus,
            counter=rcnt,
            flags=rflags,
        )
        if rname == "HISTORY_COURSE":
            hc_rel_row = rr

    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    dmg_vid = vocab["var_name"].index.get("Damage", -1)

    for pos, (cname, ecost, can_play, rep) in enumerate(hand_cards):
        cr = b.add(
            Table.CARDS,
            zone=int(Zone.HAND),
            seat=0,
            pos=pos,
            count=1,
            card_id=vocab["card"].index[cname],
            energy_cost=ecost,
            replay_count=rep,
            hand_flags=int(HandFlag.CAN_PLAY) if can_play else 0,
        )
        if can_play:
            b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr, tgt_row=e_row)

    for zone, clist in ((Zone.DRAW, draw_cards), (Zone.DISCARD, discard_cards)):
        for cname, cnt, dmg_v, rep in clist:
            cr = b.add(
                Table.CARDS,
                zone=int(zone),
                seat=0,
                pos=-1,
                count=cnt,
                card_id=vocab["card"].index[cname],
                energy_cost=2,
                replay_count=rep,
            )
            if dmg_v > 0 and dmg_vid > 0:
                vr = b.new_rows(Table.VARS, 1)
                vr[0, VarCol.VAR_ID] = dmg_vid
                vr[0, VarCol.BASE] = dmg_v
                vr[0, VarCol.ENCHANTED] = dmg_v
                vr[0, VarCol.SHOWN] = dmg_v
                vr[0, VarCol.FLAGS] = 0
                vr[0, VarCol.TARGET_ROW] = -1
                b.attach_vars(Table.CARDS, cr, vr)

    for cname, cnt, kw_bits in exhaust_cards:
        b.add(
            Table.CARDS,
            zone=int(Zone.EXHAUST),
            seat=0,
            pos=-1,
            count=cnt,
            card_id=vocab["card"].index[cname],
            energy_cost=0,
            keyword_bits=kw_bits,
        )

    if hc_cached_card is not None and hc_rel_row >= 0:
        hc_nm, hc_ec = hc_cached_card
        pcm = np.zeros((1, len(PubCardMetaCol)), dtype=np.int64)
        pcm[0, PubCardMetaCol.OWNER_TABLE] = int(Table.RELICS)
        pcm[0, PubCardMetaCol.OWNER_ROW] = hc_rel_row
        pcm[0, PubCardMetaCol.ROLE] = int(PubCardMetaRole.HISTORY_COURSE_ATTACK)
        pcm[0, PubCardMetaCol.CARD_ID] = vocab["card"].index[hc_nm]
        pcm[0, PubCardMetaCol.ENERGY_COST] = hc_ec
        pcm[0, PubCardMetaCol.BASE_DAMAGE] = 12
        pcm[0, PubCardMetaCol.BASE_BLOCK] = -1
        pcm[0, PubCardMetaCol.COUNT] = 1
        b.pub_v2 = (
            np.zeros((0, 12), dtype=np.int64),
            pcm,
            np.zeros((0, 5), dtype=np.int64),
            np.zeros((0, 6), dtype=np.int64),
        )
    if with_fc_calc:
        b.forecast = np.zeros((0, 9), np.int64)
        b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    return b.build(hashes=True)


def _build_deck_screen_frame(
    vocab: Vocab,
    *,
    kind: Kind,
    char_name: str,
    deck_cards: list[tuple[str, int]],
    offer_cards: list[str] = (),
    with_fc_calc: bool = False,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 3, 2
    b.glob[G.KIND] = int(kind)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 0
    char_id = vocab["character"].index.get(char_name, 2)
    b.add(Table.SEATS, seat=0, character_id=char_id, creature_row=-1, private_visible=1, alive=1, hp=65, max_hp=80, gold=200)
    for cname, cnt in deck_cards:
        b.add(Table.CARDS, zone=int(Zone.DECK), seat=0, pos=-1, count=cnt, card_id=vocab["card"].index[cname], energy_cost=1)
    for pos, cname in enumerate(offer_cards):
        cr = b.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=vocab["card"].index[cname], energy_cost=1)
        b.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    if with_fc_calc:
        b.forecast = np.zeros((0, 9), np.int64)
        b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    return b.build(hashes=True)


def test_relic_trader_asymmetry_and_non_trader_zero(real_vc: tuple[Vocab, Catalog]) -> None:
    """Swapping owned vs unowned relic on RELIC_TRADER flips LOSE vs GAIN cleanly and breaks logit invariance."""
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = ClassDeckMechModule(tok.layout, catalog, d_model=64).eval()
    ridx = vocab["relic"].index
    id_astro = ridx["ASTROLABE"]
    id_lant = ridx["LANTERN"]

    # Frame A: owns ASTROLABE (USED_UP!), offered trade (ASTROLABE, LANTERN) -> LOSE=ASTROLABE, GAIN=LANTERN
    f_a = _build_relic_trader_frame(
        vocab,
        event_name="RELIC_TRADER",
        owned_relics=[("ASTROLABE", int(RelicFlag.USED_UP))],
        trade_pairs=[("ASTROLABE", "LANTERN")],
    )
    # Frame B: identical option/REFs, swapped ownership -> owns LANTERN (active) -> LOSE=LANTERN, GAIN=ASTROLABE
    f_b = _build_relic_trader_frame(
        vocab,
        event_name="RELIC_TRADER",
        owned_relics=[("LANTERN", 0)],
        trade_pairs=[("ASTROLABE", "LANTERN")],
    )
    # Frame C: non-RELIC_TRADER event with same REFs -> MUST produce strictly 0.0!
    other_ev = next(e for e in vocab["event"].entries if not e.startswith("<") and e != "RELIC_TRADER")
    f_c = _build_relic_trader_frame(
        vocab,
        event_name=other_ev,
        owned_relics=[("ASTROLABE", int(RelicFlag.USED_UP))],
        trade_pairs=[("ASTROLABE", "LANTERN")],
    )

    batch = tok.collate([tok.encode(parse_frame(f)) for f in (f_a, f_b, f_c)])
    B, T = batch["tok_mask"].shape
    _, _, _, opt_s, lose_rid, gain_rid, _ = mod.extract_features(
        batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T
    )

    def opt_row_for(bi: int) -> int:
        matches = [
            m for m in range(batch["types"].shape[0])
            if int(batch["types"][m]) == int(Ent.OPTION)
            and 0 <= int(batch["dest"][m]) < B * T
            and int(batch["dest"][m]) // T == bi
        ]
        assert len(matches) == 1
        return matches[0]

    ma, mb, mc = opt_row_for(0), opt_row_for(1), opt_row_for(2)

    # Frame A: LOSE = ASTROLABE (used_up=1, upon_pickup=1), GAIN = LANTERN (energy=1)
    assert int(lose_rid[ma]) == id_astro and int(gain_rid[ma]) == id_lant
    assert opt_s[ma, 0] == 1.0 and opt_s[ma, 1] == 1.0 and opt_s[ma, 2] == 1.0  # has_lose, has_gain, lose_used_up
    lose_a = opt_s[ma, N_TRADER_OPT_META : N_TRADER_OPT_META + N_TRADER_RELIC_DESC]
    gain_a = opt_s[ma, N_TRADER_OPT_META + N_TRADER_RELIC_DESC :]
    assert lose_a[15] == 1.0 and gain_a[16] == 1.0

    # Frame B: LOSE = LANTERN (used_up=0, energy=1), GAIN = ASTROLABE (upon_pickup=1) — EXACT FLIP!
    assert int(lose_rid[mb]) == id_lant and int(gain_rid[mb]) == id_astro
    assert opt_s[mb, 0] == 1.0 and opt_s[mb, 1] == 1.0 and opt_s[mb, 2] == 0.0
    lose_b = opt_s[mb, N_TRADER_OPT_META : N_TRADER_OPT_META + N_TRADER_RELIC_DESC]
    gain_b = opt_s[mb, N_TRADER_OPT_META + N_TRADER_RELIC_DESC :]
    assert torch.equal(lose_b, gain_a) and torch.equal(gain_b, lose_a)

    # Frame C: non-RELIC_TRADER event -> strictly 0!
    assert int(lose_rid[mc]) == 0 and int(gain_rid[mc]) == 0
    assert float(opt_s[mc].abs().max().item()) == 0.0

    # Active asymmetry through full SpireNet once option_in is non-zero
    mcfg = ModelConfig(d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32, class_deck_mech=True)
    net = SpireNet(tok.layout, mcfg, catalog).eval()
    with torch.no_grad():
        g = torch.Generator().manual_seed(99)
        net.class_deck_mech.option_in.weight.copy_(torch.empty(48, CD_OPTION_IN_DIM).normal_(0.0, 0.3, generator=g))
    with torch.inference_mode():
        # Compare option_delta directly (independent of owned-relic token differences)
        ent_d, _, _ = net.class_deck_mech(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T, torch.float32)
    assert float((ent_d[ma] - ent_d[mb]).abs().max().item()) > 0.1
    assert float(ent_d[mc].abs().max().item()) == 0.0


def test_history_course_hand_cost_features_with_and_without_pubv2(real_vc: tuple[Vocab, Catalog]) -> None:
    """HISTORY_COURSE flags playable Attack cheaper than hand max AND cheaper than cached PUB_CARD_META Attack."""
    vocab, catalog = real_vc
    cidx = vocab["card"].index

    # Case 1: public_inputs_v2 = True (19M full)
    tok_v2 = Tokenizer(vocab, TokenizerConfig(public_inputs_v2=True), native=False)
    mod_v2 = ClassDeckMechModule(tok_v2.layout, catalog, d_model=48).eval()

    f_hc = _build_rich_combat_frame(
        vocab,
        char_name="IRONCLAD",
        hand_cards=[
            ("STRIKE_IRONCLAD", 1, True, 0),   # playable Attack cost 1 (< max 3, < cached 2) -> (1, 1)
            ("BLUDGEON", 3, True, 0),          # playable Attack cost 3 (== max 3, > cached 2) -> (0, 0)
            ("DEFEND_IRONCLAD", 0, True, 0),   # playable Skill cost 0 -> (0, 0)
            ("ANGER", 0, False, 0),            # unplayable Attack cost 0 -> (0, 0)
        ],
        relics=[("HISTORY_COURSE", 2, -1, 0)],
        hc_cached_card=("UPPERCUT", 2),        # cached 2-cost Attack in PUB_CARD_META
    )
    f_no_hc = _build_rich_combat_frame(
        vocab,
        char_name="IRONCLAD",
        hand_cards=[("STRIKE_IRONCLAD", 1, True, 0), ("BLUDGEON", 3, True, 0)],
        relics=[],
    )
    b2 = tok_v2.collate([tok_v2.encode(parse_frame(f_hc)), tok_v2.encode(parse_frame(f_no_hc))])
    B, T = b2["tok_mask"].shape
    c_feat, _, _, _, _, _, g_feat = mod_v2.extract_features(b2["types"], b2["raw"], b2["rel"], b2["dest"], B, T)

    s_cid = tok_v2.layout.slot(Ent.CARD, CardCol.CARD_ID)

    def hc_vals(bi: int, cname: str) -> tuple[float, float]:
        cid = cidx[cname]
        rows = [
            m for m in range(b2["types"].shape[0])
            if int(b2["types"][m]) == int(Ent.CARD)
            and int(b2["dest"][m]) // T == bi
            and int(b2["raw"][m, s_cid]) == cid
        ]
        assert len(rows) == 1
        r = rows[0]
        return float(c_feat[r, CD_LIVE_HC_CHEAPER_HAND_MAX]), float(c_feat[r, CD_LIVE_HC_CHEAPER_CACHED])

    assert hc_vals(0, "STRIKE_IRONCLAD") == (1.0, 1.0)
    assert hc_vals(0, "BLUDGEON") == (0.0, 0.0)
    assert hc_vals(0, "DEFEND_IRONCLAD") == (0.0, 0.0)
    assert hc_vals(0, "ANGER") == (0.0, 0.0)
    assert float(g_feat[0, GC_OWNS_HISTORY_COURSE]) == 1.0
    # Without HISTORY_COURSE -> strictly (0.0, 0.0)
    assert hc_vals(1, "STRIKE_IRONCLAD") == (0.0, 0.0)
    assert hc_vals(1, "BLUDGEON") == (0.0, 0.0)
    assert float(g_feat[1, GC_OWNS_HISTORY_COURSE]) == 0.0

    # Case 2: public_inputs_v2 = False (4M plain): feature (1) still exact, feature (2) cleanly 0.0!
    f_hc_plain = _build_rich_combat_frame(
        vocab,
        char_name="IRONCLAD",
        hand_cards=[
            ("STRIKE_IRONCLAD", 1, True, 0),
            ("BLUDGEON", 3, True, 0),
            ("DEFEND_IRONCLAD", 0, True, 0),
        ],
        relics=[("HISTORY_COURSE", 2, -1, 0)],
        hc_cached_card=None,
    )
    tok_plain = Tokenizer(vocab, TokenizerConfig(public_inputs_v2=False), native=False)
    mod_plain = ClassDeckMechModule(tok_plain.layout, catalog, d_model=48).eval()
    bp = tok_plain.collate([tok_plain.encode(parse_frame(f_hc_plain))])
    Bp, Tp = bp["tok_mask"].shape
    c_fp, _, _, _, _, _, _ = mod_plain.extract_features(bp["types"], bp["raw"], bp["rel"], bp["dest"], Bp, Tp)
    sp_cid = tok_plain.layout.slot(Ent.CARD, CardCol.CARD_ID)
    strike_m = next(
        m for m in range(bp["types"].shape[0])
        if int(bp["types"][m]) == int(Ent.CARD) and int(bp["raw"][m, sp_cid]) == cidx["STRIKE_IRONCLAD"]
    )
    assert float(c_fp[strike_m, CD_LIVE_HC_CHEAPER_HAND_MAX]) == 1.0
    assert float(c_fp[strike_m, CD_LIVE_HC_CHEAPER_CACHED]) == 0.0


def test_stone_calendar_t6_vs_t7_and_countdown_relics(real_vc: tuple[Vocab, Catalog]) -> None:
    """STONE_CALENDAR fires armed ONLY when Status == Active (Turn 7), cancels Turn 6 false-armed; countdowns exact."""
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = ClassDeckMechModule(tok.layout, catalog, d_model=48).eval()
    st_norm = vocab["enum:RelicStatus"].index["Normal"]
    st_act = vocab["enum:RelicStatus"].index["Active"]
    ridx = vocab["relic"].index

    f_t6 = _build_rich_combat_frame(
        vocab,
        relics=[
            ("STONE_CALENDAR", st_norm, 6, 0),       # Turn 6: counter==6, Normal -> NOT armed, FALSE_T6=1!
            ("SILVER_CRUCIBLE", st_norm, 3, 0),      # 3/3 remaining
            ("PUMPKIN_CANDLE", st_norm, 1, 0),       # 1/5 remaining, LAST_CHARGE=1
            ("TEA_OF_DISCOURTESY", st_norm, 0, int(RelicFlag.USED_UP)),  # EXHAUSTED=1
            ("RUNIC_PYRAMID", st_norm, -1, 0),
            ("PAELS_TEARS", st_norm, -1, 0),
        ],
    )
    f_t7 = _build_rich_combat_frame(
        vocab,
        relics=[
            ("STONE_CALENDAR", st_act, 7, 0),        # Turn 7: Active -> ARMED=1, FALSE_T6=0!
            ("SILVER_CRUCIBLE", st_norm, 1, 0),      # 1/3 remaining, LAST_CHARGE=1
        ],
    )
    batch = tok.collate([tok.encode(parse_frame(f_t6)), tok.encode(parse_frame(f_t7))])
    B, T = batch["tok_mask"].shape
    _, _, r_feat, _, _, _, g_feat = mod.extract_features(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T)
    s_rid = tok.layout.slot(Ent.RELIC, RelicCol.RELIC_ID)

    def r_row(bi: int, rname: str) -> np.ndarray:
        rid = ridx[rname]
        m = next(
            i for i in range(batch["types"].shape[0])
            if int(batch["types"][i]) == int(Ent.RELIC)
            and int(batch["dest"][i]) // T == bi
            and int(batch["raw"][i, s_rid]) == rid
        )
        return r_feat[m].numpy()

    # T6
    sc6 = r_row(0, "STONE_CALENDAR")
    assert sc6[RC_LIVE_STONE_CAL_ARMED] == 0.0 and sc6[RC_LIVE_STONE_CAL_FALSE_T6] == 1.0
    assert float(g_feat[0, GC_STONE_CAL_ARMED_T7]) == 0.0
    assert float(g_feat[0, GC_OWNS_RUNIC_PYRAMID]) == 1.0
    assert float(g_feat[0, GC_OWNS_PAELS_TEARS]) == 1.0
    assert r_row(0, "RUNIC_PYRAMID")[RC_RETAIN_HAND] == 1.0
    assert r_row(0, "PAELS_TEARS")[RC_CONSERVE_ENERGY] == 1.0
    sc_cruc6 = r_row(0, "SILVER_CRUCIBLE")
    assert sc_cruc6[RC_LIVE_CD_IS_COUNTDOWN] == 1.0
    assert sc_cruc6[RC_LIVE_CD_REMAINING_NORM] == pytest.approx(1.0, abs=1e-6)
    assert sc_cruc6[RC_LIVE_CD_LAST_CHARGE] == 0.0 and sc_cruc6[RC_LIVE_CD_EXHAUSTED] == 0.0
    pc = r_row(0, "PUMPKIN_CANDLE")
    assert pc[RC_LIVE_CD_REMAINING_NORM] == pytest.approx(0.2, abs=1e-6)
    assert pc[RC_LIVE_CD_LAST_CHARGE] == 1.0 and pc[RC_LIVE_CD_EXHAUSTED] == 0.0
    tea = r_row(0, "TEA_OF_DISCOURTESY")
    assert tea[RC_LIVE_CD_EXHAUSTED] == 1.0

    # T7
    sc7 = r_row(1, "STONE_CALENDAR")
    assert sc7[RC_LIVE_STONE_CAL_ARMED] == 1.0 and sc7[RC_LIVE_STONE_CAL_FALSE_T6] == 0.0
    assert float(g_feat[1, GC_STONE_CAL_ARMED_T7]) == 1.0
    sc_cruc7 = r_row(1, "SILVER_CRUCIBLE")
    assert sc_cruc7[RC_LIVE_CD_REMAINING_NORM] == pytest.approx(1.0 / 3.0, abs=1e-5)
    assert sc_cruc7[RC_LIVE_CD_LAST_CHARGE] == 1.0


def test_deck_density_all_screens_and_combat_globals(real_vc: tuple[Vocab, Catalog]) -> None:
    """Verify 0-hop COUNT-weighted Zone.DECK density across screens + Regent/Necro/Fool combat globals."""
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = ClassDeckMechModule(tok.layout, catalog, d_model=48).eval()

    # 1. Non-combat screens: CARD_REWARD, SHOP, REST, EVENT, CARD_SELECT — deck density active, combat globals == 0!
    non_combat_frames = [
        _build_deck_screen_frame(
            vocab,
            kind=k,
            char_name="DEFECT",
            deck_cards=[
                ("DEFRAGMENT", 2),         # CD_DEF_TRUE_FOCUS = 2
                ("CAPACITOR", 3),          # CD_DEF_ORB_SLOT = +3
                ("BULK_UP", 1),            # CD_DEF_ORB_SLOT = -1 -> net +2
                ("GLACIER", 2),            # CD_DEF_ORB_FROST = 2
                ("CLAW", 4),               # CD_DEF_ZERO_CLAW = 4
            ],
            offer_cards=["HYPERBEAM", "METEOR_STRIKE"],  # Zone.OFFER MUST NOT leak into deck density!
        )
        for k in (Kind.CARD_REWARD, Kind.SHOP, Kind.REST, Kind.EVENT, Kind.CARD_SELECT)
    ]

    # 2. Regent combat: SOVEREIGN_BLADE in DISCARD (not hand!) + 5 Blade powers (CONQUEROR on ENEMY!)
    f_reg = _build_rich_combat_frame(
        vocab,
        char_name="REGENT",
        hand_cards=[("STRIKE_REGENT", 1, True, 0)],
        discard_cards=[("SOVEREIGN_BLADE", 1, 42, 2)],  # dmg=42, replay=2 -> tot=42*3=126!
        player_powers=[
            ("PARRY_POWER", 8),
            ("SEEKING_EDGE_POWER", 1),
            ("SWORD_SAGE_POWER", 2),
            ("FURNACE_POWER", 4),
            ("ARSENAL_POWER", 2),
            ("NO_DRAW_POWER", 1),
        ],
        enemy_powers=[("CONQUEROR_POWER", 1)],
    )

    # 3. Necro combat: SOUL x3 & Ethereal DEFILE x2 in EXHAUST, player DOOM lethal (65 >= 60), Osty alive (14/20)
    f_nec = _build_rich_combat_frame(
        vocab,
        char_name="NECROBINDER",
        player_hp=60,
        hp_loss_combat=4,
        hand_cards=[("SOUL_STORM", 1, True, 0), ("EIDOLON", 2, True, 0)],
        exhaust_cards=[("SOUL", 3, 0), ("DEFILE", 2, ETHEREAL_KEYWORD_BIT)],
        player_powers=[("DOOM_POWER", 65)],
        osty_hp=(14, 20),
    )

    # 4. Fool combat: all 9 missed powers + SANDPIT_POWER(1) imminent countdown!
    f_fool = _build_rich_combat_frame(
        vocab,
        char_name="FOOL",
        hand_cards=[("CODA", 2, True, 0)],
        player_powers=[
            ("MOTIF_POWER", 1),
            ("MYTHIC_FORM_POWER", 1),
            ("HIDDEN_ROOTS_POWER", 4),
            ("ARCHERY_POWER", 3),
            ("TUNE_POWER", 1),
            ("VIOLENT_CHORD_POWER", 6),
            ("ALL_IS_WELL_POWER", 5),
            ("ENNUI_POWER", 2),
            ("ECSTASY_POWER", 1),
        ],
        enemy_powers=[("SANDPIT_POWER", 1)],
    )

    frames = [*non_combat_frames, f_reg, f_nec, f_fool]
    batch = tok.collate([tok.encode(parse_frame(f)) for f in frames])
    B, T = batch["tok_mask"].shape
    _, p_feat, _, _, _, _, g_feat = mod.extract_features(batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T)

    # Non-combat screens [0..4]
    for bi in range(5):
        g = g_feat[bi].numpy()
        assert g[CD_DEF_TRUE_FOCUS] == pytest.approx(math.log1p(2.0), abs=1e-5)
        assert g[CD_DEF_ORB_SLOT] == pytest.approx(math.log1p(2.0), abs=1e-5)  # +3 - 1 = +2
        assert g[CD_DEF_ORB_FROST] == pytest.approx(math.log1p(2.0), abs=1e-5)
        assert g[CD_DEF_ZERO_CLAW] == pytest.approx(math.log1p(4.0), abs=1e-5)
        assert g[CD_DEF_ORB_PLASMA_ENERGY] == 0.0  # Zone.OFFER METEOR_STRIKE excluded!
        assert g[GC_DECK_TOTAL] == pytest.approx(math.log1p(12.0), abs=1e-5)
        assert float(np.abs(g[CD_GLOBAL_DECK_DIM:]).max()) == 0.0

    # Regent combat [5]
    gr = g_feat[5].numpy()
    assert gr[GC_SB_IN_HAND] == 0.0
    assert gr[GC_SB_IN_DRAW_DISCARD] == 1.0
    assert gr[GC_SB_ANYWHERE_CNT] == pytest.approx(math.log1p(1.0), abs=1e-5)
    assert gr[GC_SB_MAX_TOTAL_DMG] == pytest.approx(math.log1p(126.0), abs=1e-5)
    assert gr[GC_SB_MAX_REPLAY] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert gr[GC_PW_PARRY] == pytest.approx(math.log1p(8.0), abs=1e-5)
    assert gr[GC_PW_SEEKING_EDGE] == 1.0
    assert gr[GC_PW_SWORD_SAGE] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert gr[GC_PW_CONQUEROR_ENEMY] == 1.0
    assert gr[GC_PW_FURNACE] == pytest.approx(math.log1p(4.0), abs=1e-5)
    assert gr[GC_HAS_NO_DRAW] == 1.0
    assert gr[GC_REG_STAR_CREATION_PW] == pytest.approx(math.log1p(2.0), abs=1e-5)

    # Necro combat [6]
    gn = g_feat[6].numpy()
    assert gn[GC_NEC_SOULS_EXHAUST] == pytest.approx(math.log1p(3.0), abs=1e-5)
    assert gn[GC_NEC_ETHEREAL_EXHAUST] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert gn[GC_NEC_PLAYER_DOOM_AMT] == pytest.approx(math.log1p(65.0), abs=1e-5)
    assert gn[GC_NEC_PLAYER_DOOM_VS_HP] == pytest.approx(65.0 / 60.0, abs=1e-5)
    assert gn[GC_NEC_PLAYER_DOOM_LETHAL] == 1.0
    assert gn[GC_NEC_OSTY_ALIVE] == 1.0
    assert gn[GC_NEC_OSTY_HP] == pytest.approx(math.log1p(14.0), abs=1e-5)
    assert gn[GC_NEC_OSTY_MAX_HP] == pytest.approx(math.log1p(20.0), abs=1e-5)
    assert gn[GC_IC_HP_LOSS_COMBAT] == pytest.approx(math.log1p(4.0), abs=1e-5)

    # Fool combat [7]: all 9 missed powers + SANDPIT imminent countdown
    gf = g_feat[7].numpy()
    assert gf[GC_FOOL_PW_MOTIF] == pytest.approx(math.log1p(1.0), abs=1e-5)
    assert gf[GC_FOOL_PW_MYTHIC_FORM] == pytest.approx(math.log1p(1.0), abs=1e-5)
    assert gf[GC_FOOL_PW_HIDDEN_ROOTS] == pytest.approx(math.log1p(4.0), abs=1e-5)
    assert gf[GC_FOOL_PW_ARCHERY] == pytest.approx(math.log1p(3.0), abs=1e-5)
    assert gf[GC_FOOL_PW_TUNE] == pytest.approx(math.log1p(1.0), abs=1e-5)
    assert gf[GC_FOOL_PW_VIOLENT_CHORD] == pytest.approx(math.log1p(6.0), abs=1e-5)
    assert gf[GC_FOOL_PW_ALL_IS_WELL] == pytest.approx(math.log1p(5.0), abs=1e-5)
    assert gf[GC_FOOL_PW_ENNUI] == pytest.approx(math.log1p(2.0), abs=1e-5)
    assert gf[GC_FOOL_PW_ECSTASY] == pytest.approx(math.log1p(1.0), abs=1e-5)
    sandpit_id = vocab["power"].index["SANDPIT_POWER"]
    s_pid = tok.layout.slot(Ent.POWER, PowerCol.POWER_ID)
    sp_rows = [
        m for m in range(batch["types"].shape[0])
        if int(batch["types"][m]) == int(Ent.POWER) and int(batch["raw"][m, s_pid]) == sandpit_id
    ]
    assert len(sp_rows) == 1
    assert float(p_feat[sp_rows[0], PC_TRUE_COUNTDOWN]) == 1.0
    assert float(p_feat[sp_rows[0], PC_LIVE_TRUE_CD_IMMINENT]) == 1.0


# --------------------------------------------------------------------------- 3. Step-0 Exact Parity, Grads, Compile & GraphRunner


@pytest.mark.parametrize("arch", ["4m_plain", "19m_full"])
def test_step0_exact_zero_parity_cpu_and_cuda_fp32_bf16(
    real_vc: tuple[Vocab, Catalog], arch: str
) -> None:
    """Bit-exact 0.0 Step-0 parity on CPU & CUDA (fp32 & bf16) + zero RNG side effects."""
    vocab, catalog = real_vc
    if arch == "4m_plain":
        tcfg = TokenizerConfig()
        mcfg_off = ModelConfig(d_model=224, n_layers=2, n_heads=7, d_ff=896, d_id=64, d_cond=64, d_static=128)
        with_fc_calc = False
    else:
        tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
        mcfg_off = ModelConfig(
            d_model=384, n_layers=2, n_heads=6, d_ff=1536, d_id=64, d_cond=64, d_static=128,
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, plan_slots=1,
            fool_mech=True, crystal_mech=True,
        )
        with_fc_calc = True
    mcfg_on = replace(mcfg_off, class_deck_mech=True)
    tok = Tokenizer(vocab, tcfg, native=False)

    # Zero RNG side-effects when instantiating with class_deck_mech=True vs False
    torch.manual_seed(1234)
    net_off = SpireNet(tok.layout, mcfg_off, catalog).eval()
    rng_off = torch.get_rng_state().clone()

    torch.manual_seed(1234)
    net_on = SpireNet(tok.layout, mcfg_on, catalog).eval()
    rng_on = torch.get_rng_state().clone()
    assert torch.equal(rng_off, rng_on), "ClassDeckMechModule altered global RNG state!"

    # Every pre-existing parameter MUST be bit-identical
    sd_off = net_off.state_dict()
    sd_on = net_on.state_dict()
    for k, v in sd_off.items():
        assert torch.equal(v, sd_on[k]), f"Existing param {k} drifted at init!"

    # Exact added parameter count check
    n_rel = tok.layout.regions["relic"][1]
    expected_added = (
        CD_CARD_IN_DIM + CD_POWER_IN_DIM + CD_RELIC_IN_DIM + CD_OPTION_IN_DIM + 2 * CD_GLOBAL_IN_DIM
    ) * mcfg_on.d_model + 2 * n_rel * D_TRADER_EMB
    assert net_on.n_params - net_off.n_params == expected_added

    frames = [
        _build_relic_trader_frame(
            vocab,
            owned_relics=[("ASTROLABE", int(RelicFlag.USED_UP))],
            trade_pairs=[("ASTROLABE", "LANTERN")],
            with_fc_calc=with_fc_calc,
        ),
        _build_rich_combat_frame(
            vocab,
            char_name="REGENT",
            hand_cards=[("STRIKE_REGENT", 1, True, 0), ("BLUDGEON", 3, True, 0)],
            discard_cards=[("SOVEREIGN_BLADE", 1, 30, 1)],
            relics=[("HISTORY_COURSE", 2, -1, 0), ("STONE_CALENDAR", 3, 7, 0)],
            player_powers=[("PARRY_POWER", 6), ("FEEL_NO_PAIN_POWER", 3)],
            enemy_powers=[("CONQUEROR_POWER", 1)],
            hc_cached_card=("UPPERCUT", 2) if tcfg.public_inputs_v2 else None,
            with_fc_calc=with_fc_calc,
        ),
        _build_deck_screen_frame(
            vocab,
            kind=Kind.CARD_REWARD,
            char_name="SILENT",
            deck_cards=[("ACROBATICS", 2), ("TACTICIAN", 1), ("BLADE_DANCE", 2)],
            offer_cards=["ACCURACY", "REFLEX"],
            with_fc_calc=with_fc_calc,
        ),
    ]

    # CPU fp32
    rep_cpu = verify_zero_step_class_deck_mech(net_off, net_on, tok, frames, bf16=False)
    assert rep_cpu["passed"] and rep_cpu["bit_exact"], rep_cpu
    assert all(v == 0.0 for v in rep_cpu["max_abs_diff"].values())

    # CUDA fp32 & bf16
    if torch.cuda.is_available():
        net_off_cu = net_off.to("cuda")
        net_on_cu = net_on.to("cuda")
        rep_fp32 = verify_zero_step_class_deck_mech(net_off_cu, net_on_cu, tok, frames, bf16=False)
        assert rep_fp32["passed"] and rep_fp32["bit_exact"], rep_fp32
        rep_bf16 = verify_zero_step_class_deck_mech(net_off_cu, net_on_cu, tok, frames, bf16=True)
        assert rep_bf16["passed"] and rep_bf16["bit_exact"], rep_bf16


def test_gradients_compile_fullgraph_and_cuda_graph_runner(real_vc: tuple[Vocab, Catalog]) -> None:
    """Step-1 & Step-2 finite non-zero grads on all 8 params, torch.compile(fullgraph=True), CUDA GraphRunner bf16."""
    vocab, catalog = real_vc
    tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg = ModelConfig(
        d_model=64, n_layers=1, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32,
        relic_mech=True, class_mech=True, tactical_mech=True,
        structured_obs=True, public_inputs_v2=True, plan_slots=1,
        fool_mech=True, crystal_mech=True, class_deck_mech=True,
    )
    torch.manual_seed(42)
    net = SpireNet(tok.layout, mcfg, catalog)
    assert net.class_deck_mech is not None

    f_rt = _build_relic_trader_frame(
        vocab,
        owned_relics=[("ASTROLABE", int(RelicFlag.USED_UP))],
        trade_pairs=[("ASTROLABE", "LANTERN")],
        with_fc_calc=True,
    )
    f_comb = _build_rich_combat_frame(
        vocab,
        char_name="REGENT",
        hand_cards=[("STRIKE_REGENT", 1, True, 0), ("BLUDGEON", 3, True, 0)],
        discard_cards=[("SOVEREIGN_BLADE", 1, 30, 1)],
        relics=[("HISTORY_COURSE", 2, -1, 0), ("STONE_CALENDAR", 3, 7, 0)],
        player_powers=[("PARRY_POWER", 6), ("FEEL_NO_PAIN_POWER", 3)],
        enemy_powers=[("CONQUEROR_POWER", 1)],
        hc_cached_card=("UPPERCUT", 2),
        with_fc_calc=True,
    )
    f_rew = _build_deck_screen_frame(
        vocab,
        kind=Kind.CARD_REWARD,
        char_name="NECROBINDER",
        deck_cards=[("GRAVE_WARDEN", 2), ("SOUL_STORM", 1)],
        offer_cards=["REAPER_FORM"],
        with_fc_calc=True,
    )
    samples = [tok.encode(parse_frame(f)) for f in (f_rt, f_comb, f_rew)]
    batch = tok.collate(samples)

    # 1. Step-1 grads: all 6 zero-init linear matrices MUST get finite non-zero grads immediately at Step 1!
    net.train()
    net.zero_grad()
    out = net(batch)
    loss = out["logits"][torch.isfinite(out["logits"])].sum() + out["value"].sum() + out["pwin_logit"].sum()
    loss.backward()
    named = dict(net.class_deck_mech.named_parameters())
    for pname in net.class_deck_mech.zero_init_param_names:
        g = named[pname].grad
        assert g is not None and torch.isfinite(g).all(), pname
        assert float(g.abs().max().item()) > 1e-6, f"Zero Step-1 grad on {pname}"

    # 2. Step-2 grads: after 1 tiny step on option_in, lose_relic_emb & gain_relic_emb MUST get finite non-zero grads!
    with torch.no_grad():
        net.class_deck_mech.option_in.weight.add_(net.class_deck_mech.option_in.weight.grad * -1e-2)
    net.zero_grad()
    out2 = net(batch)
    (out2["logits"][torch.isfinite(out2["logits"])].sum() + out2["value"].sum()).backward()
    for emb_nm in ("lose_relic_emb.weight", "gain_relic_emb.weight"):
        eg = named[emb_nm].grad
        assert eg is not None and torch.isfinite(eg).all(), emb_nm
        assert float(eg.abs().max().item()) > 1e-7, f"Zero Step-2 grad on {emb_nm}"

    # 3. torch.compile(fullgraph=True, backend="aot_eager") 0 graph breaks (forward + backward)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(net, fullgraph=True, backend="aot_eager")
        net.eval()
        with torch.inference_mode():
            out_e = net(batch)
            out_c = compiled(batch)
        for k in OUTPUT_KEYS:
            a, b = out_e[k], out_c[k]
            m = torch.isfinite(a)
            assert torch.allclose(a[m], b[m], atol=1e-5), k
        net.train()
        net.zero_grad()
        out_cb = compiled(batch)
        (out_cb["logits"][torch.isfinite(out_cb["logits"])].sum() + out_cb["value"].sum()).backward()
        for p in net.class_deck_mech.parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all()
    finally:
        torch._dynamo.reset()

    # 4. CUDA GraphRunner bf16 capture & replay
    if torch.cuda.is_available():
        net_cu = net.to("cuda").eval()
        runner = GraphRunner(net_cu, tok, dtype=torch.bfloat16)
        g_out = runner(samples)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            e_out = net_cu({k: v.to("cuda") for k, v in batch.items()})
        for k in OUTPUT_KEYS:
            a, b = g_out[k], e_out[k]
            if k == "logits" and a.shape[1] > b.shape[1]:
                assert not torch.isfinite(a[:, b.shape[1] :]).any()
                a = a[:, : b.shape[1]]
            m = torch.isfinite(a)
            assert torch.equal(m, torch.isfinite(b))
            assert torch.allclose(a[m], b[m], atol=1e-3), f"GraphRunner bf16 mismatch on {k}"


# --------------------------------------------------------------------------- 4. Hot-Migration, Optimizer Groups & Rollback


def _make_dummy_segment(tok: Tokenizer, frames: list[bytes], net: SpireNet, *, version: int = 0) -> Segment:
    parsed = [parse_frame(p) for p in frames]
    samples = [tok.encode(fr) for fr in parsed]
    n = len(samples)
    batch = tok.collate(samples)
    with torch.inference_mode():
        out = net(batch)
        logp = torch.log_softmax(out["logits"], dim=-1)
        acts = np.zeros(n, dtype=np.int64)
        logp_b = np.array([float(logp[i, 0].item()) for i in range(n)], dtype=np.float32)
        vals = out["value"].numpy().astype(np.float32)
    return Segment(
        meta=EpisodeMeta(env_id=0, episode_uid=1, characters=(2,), ascension=10),
        start=0,
        samples=samples,
        actions=acts,
        logp=logp_b,
        values=vals,
        kinds=np.array([int(fr.gvals[G.KIND]) for fr in parsed], dtype=np.int8),
        n_legal=np.array([int(s.counts[3]) for s in samples], dtype=np.int16),
        policy_version=np.full(n, version, dtype=np.int64),
        end=SegmentEnd.TERMINAL,
        rewards=np.full(n, 0.1, dtype=np.float32),
        combat_id=np.array([0 if int(fr.gvals[G.KIND]) == int(Kind.COMBAT) else -1 for fr in parsed], dtype=np.int32),
        win=np.ones(n, dtype=np.float32),
        win_mask=np.ones(n, dtype=bool),
        floors_left=np.arange(n, 0, -1, dtype=np.float32),
        hp_post=np.full(n, 0.8, dtype=np.float32),
        hp_mask=np.array([int(fr.gvals[G.KIND]) == int(Kind.COMBAT) for fr in parsed], dtype=bool),
    )


def test_hot_migration_full_stack_lr_mult_and_rollback(
    real_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """End-to-end migration on 7-group (plan + pubv2 + fool_mech + crystal_mech) -> 9 disjoint groups + rollback."""
    vocab, catalog = real_vc
    tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg_pre = ModelConfig(
        d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        relic_mech=True, class_mech=True, tactical_mech=True,
        structured_obs=True, public_inputs_v2=True, plan_slots=1,
        fool_mech=True, crystal_mech=True,
    )
    ppo_pre = PPOConfig(
        epochs=1, minibatch=4, micro_batch=4, lr=1e-4, weight_decay=0.01, bf16=False,
        plans=PlanConfig(file="dummy.json", p_free=0.5, plan_lr_mult=5.0),
        public_inputs_v2_lr_mult=4.0,
        fool_mech_lr_mult=3.0,
        crystal_mech_lr_mult=2.0,
    )
    torch.manual_seed(7)
    net_pre = SpireNet(tok.layout, mcfg_pre, catalog)
    learner_pre = Learner(net_pre, tok, ppo_pre, device="cpu", fast=False, plan_k=1)

    f1 = _build_relic_trader_frame(
        vocab,
        owned_relics=[("ASTROLABE", int(RelicFlag.USED_UP))],
        trade_pairs=[("ASTROLABE", "LANTERN")],
        with_fc_calc=True,
    )
    f2 = _build_rich_combat_frame(
        vocab,
        char_name="REGENT",
        hand_cards=[("STRIKE_REGENT", 1, True, 0), ("BLUDGEON", 3, True, 0)],
        discard_cards=[("SOVEREIGN_BLADE", 1, 25, 1)],
        relics=[("HISTORY_COURSE", 2, -1, 0), ("STONE_CALENDAR", 3, 7, 0)],
        player_powers=[("PARRY_POWER", 6)],
        enemy_powers=[("CONQUEROR_POWER", 1)],
        hc_cached_card=("UPPERCUT", 2),
        with_fc_calc=True,
    )
    seg = _make_dummy_segment(tok, [f1, f2, f1, f2], net_pre)
    learner_pre.update([seg])
    assert len(learner_pre.opt.param_groups) == 7  # base(2), plan, pv2(2), fool_mech, crystal_mech

    src_ck = tmp_path / "pre.pt"
    dst_ck = tmp_path / "post.pt"
    frame_file = tmp_path / "verify_rt.frame"
    frame_file.write_bytes(f1)
    extra = {
        "model_config": model_config_dict(mcfg_pre),
        "tokenizer": json.loads(json.dumps(tcfg.__dict__)),
        "vocab": str(REAL_VOCAB),
        "vocab_hash": int(vocab.hash),
        "catalog": str(REAL_CATALOG),
        "catalog_hash": int(catalog.hash),
    }
    learner_pre.save(src_ck, extra=extra)

    rc = migrate_cli_main([
        "--src", str(src_ck),
        "--dst", str(dst_ck),
        "--vocab", str(REAL_VOCAB),
        "--catalog", str(REAL_CATALOG),
        "--lr-mult", "10.0",
        "--verify-frames", str(frame_file),
    ])
    assert rc == 0 and dst_ck.is_file()

    old_ck = torch.load(src_ck, map_location="cpu", weights_only=True)
    new_ck = torch.load(dst_ck, map_location="cpu", weights_only=True)
    assert new_ck["extra"]["model_config"]["class_deck_mech"] is True
    assert new_ck["extra"]["tokenizer"] == old_ck["extra"]["tokenizer"]
    assert new_ck["config"]["class_deck_mech_lr_mult"] == 10.0
    assert new_ck["config"]["crystal_mech_lr_mult"] == 2.0
    assert new_ck["config"]["fool_mech_lr_mult"] == 3.0
    assert new_ck["config"]["public_inputs_v2_lr_mult"] == 4.0

    # 9 disjoint groups: base(2), plan, pv2(2), fool_mech, crystal_mech, class_deck_mech(decay=6 linears), class_deck_mech(no_decay=2 embs)
    pg_new = new_ck["optimizer"]["param_groups"]
    assert len(pg_new) == 9
    tags = [
        "plan" if g.get("plan")
        else "public_inputs_v2" if g.get("public_inputs_v2")
        else "fool_mech" if g.get("fool_mech")
        else "crystal_mech" if g.get("crystal_mech")
        else "class_deck_mech" if g.get("class_deck_mech")
        else "base"
        for g in pg_new
    ]
    assert tags == [
        "base", "base", "plan", "public_inputs_v2", "public_inputs_v2",
        "fool_mech", "crystal_mech", "class_deck_mech", "class_deck_mech",
    ]
    id_sets = [set(g["params"]) for g in pg_new]
    assert sum(len(s) for s in id_sets) == len(set().union(*id_sets))
    assert len(pg_new[7]["params"]) == 6 and pg_new[7]["weight_decay"] == 0.01  # 6 zero-init linears
    assert len(pg_new[8]["params"]) == 2 and pg_new[8]["weight_decay"] == 0.0   # 2 relic embeddings
    for gi in (7, 8):
        assert pg_new[gi]["lr_mult"] == 10.0
        assert pg_new[gi]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)

    # 100% bit-exact legacy weights & AdamW state across all 7 prior groups; step=0 / zero moments for class_deck_mech
    for wkey in ("model", "ema"):
        for k, v in old_ck[wkey].items():
            assert torch.equal(v, new_ck[wkey][k]), f"{wkey}.{k} drifted!"
    old_opt_st = old_ck["optimizer"]["state"]
    new_opt_st = new_ck["optimizer"]["state"]
    for gi in range(7):
        for old_id, new_id in zip(old_ck["optimizer"]["param_groups"][gi]["params"], pg_new[gi]["params"]):
            if old_id in old_opt_st:
                for bk, bv in old_opt_st[old_id].items():
                    assert torch.equal(bv, new_opt_st[new_id][bk]), f"group[{gi}] {bk} drifted!"
    for gi in (7, 8):
        for cdm_id in pg_new[gi]["params"]:
            st = new_opt_st[cdm_id]
            assert float(st["step"].item()) == 0.0
            assert torch.count_nonzero(st["exp_avg"]) == 0
            assert torch.count_nonzero(st["exp_avg_sq"]) == 0

    # load_policy_net round-trip + exact 0.0 parity
    orig_pol, _, _, _ = load_policy_net(src_ck, device="cpu", weights="ema")
    mig_pol, mig_tok, _, _ = load_policy_net(dst_ck, device="cpu", weights="ema")
    rep = verify_zero_step_class_deck_mech(orig_pol, mig_pol, mig_tok, [f1, f2], bf16=False)
    assert rep["passed"]

    # Resume Learner at class_deck_mech_lr_mult=10.0, run 1 PPO update, verify metric & weight updates
    mcfg_post = replace(mcfg_pre, class_deck_mech=True)
    ppo_post10 = replace(ppo_pre, class_deck_mech_lr_mult=10.0)
    net_post = SpireNet(tok.layout, mcfg_post, catalog)
    learner_post = Learner(net_post, tok, ppo_post10, device="cpu", fast=False, plan_k=1)
    learner_post.load(dst_ck)
    assert learner_post.opt.param_groups[7]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert learner_post.opt.param_groups[8]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    seg2 = _make_dummy_segment(tok, [f1, f2, f1, f2], net_post)
    seg2.policy_version[:] = learner_post.version
    metrics = learner_post.update([seg2])
    assert metrics["class_deck_mech_lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert net_post.class_deck_mech is not None
    for nm in net_post.class_deck_mech.zero_init_param_names:
        p = dict(net_post.class_deck_mech.named_parameters())[nm]
        assert torch.count_nonzero(p) > 0, nm
        assert float(learner_post.opt.state[p]["step"].item()) == 1.0

    # Rollback class_deck_mech_lr_mult: 10.0 -> 1.0 WITHOUT allow_config_change, preserving 100% AdamW state!
    trained_ck = tmp_path / "trained_10x.pt"
    learner_post.save(trained_ck, extra=new_ck["extra"])
    saved_cdm_moments = {
        k: {bk: bv.detach().clone() for bk, bv in learner_post.opt.state[p].items()}
        for k, p in net_post.named_parameters()
        if k.startswith("class_deck_mech.")
    }
    ppo_rb = replace(ppo_pre, class_deck_mech_lr_mult=1.0)
    net_rb = SpireNet(tok.layout, mcfg_post, catalog)
    learner_rb = Learner(net_rb, tok, ppo_rb, device="cpu", fast=False, plan_k=1)
    learner_rb.load(trained_ck)
    assert len(learner_rb.opt.param_groups) == 9
    for gi in (7, 8):
        assert learner_rb.opt.param_groups[gi]["lr_mult"] == 1.0
        assert learner_rb.opt.param_groups[gi]["lr"] == pytest.approx(1e-4, rel=1e-7)
    for k, p in net_rb.named_parameters():
        if k.startswith("class_deck_mech."):
            for bk, bv in saved_cdm_moments[k].items():
                assert torch.equal(learner_rb.opt.state[p][bk], bv)

    # Plan repartition (plan_lr_mult 5.0 -> 1.0) preserves class_deck_mech AdamW state bit-for-bit!
    ppo_plan1 = replace(ppo_rb, plans=replace(ppo_rb.plans, plan_lr_mult=1.0))
    net_rep = SpireNet(tok.layout, mcfg_post, catalog)
    learner_rep = Learner(net_rep, tok, ppo_plan1, device="cpu", fast=False, plan_k=1)
    learner_rep.load(trained_ck, allow_config_change=True)
    assert len(learner_rep.opt.param_groups) == 8
    for k, p in net_rep.named_parameters():
        if k.startswith("class_deck_mech."):
            for bk, bv in saved_cdm_moments[k].items():
                assert torch.equal(learner_rep.opt.state[p][bk], bv)


@pytest.mark.parametrize("mode", ["base2", "pubv2_4", "critic_pubv2_6", "in_place_learner_load"])
def test_hot_migration_all_optimizer_topologies(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path, mode: str
) -> None:
    vocab, _ = synth_vc
    use_pv2 = mode in ("pubv2_4", "critic_pubv2_6")
    use_critic = mode == "critic_pubv2_6"
    tcfg = TokenizerConfig(public_inputs_v2=use_pv2)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg_pre = ModelConfig(
        d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        public_inputs_v2=use_pv2,
        critic=CriticConfig(draw_k=8) if use_critic else None,
    )
    ppo_pre = PPOConfig(
        epochs=1, minibatch=4, micro_batch=4, lr=2e-4, weight_decay=0.01, bf16=False,
        public_inputs_v2_lr_mult=3.0 if use_pv2 else 1.0,
        critic=CriticPPOConfig(lr=3e-4) if use_critic else None,
    )
    torch.manual_seed(17)
    net_pre = SpireNet(tok.layout, mcfg_pre, None)
    learner_pre = Learner(net_pre, tok, ppo_pre, device="cpu", fast=False)
    for p in net_pre.parameters():
        if p.requires_grad:
            p.grad = torch.ones_like(p) * 0.01
    learner_pre.opt.step()
    learner_pre.opt.zero_grad()

    src_ck = tmp_path / f"{mode}_src.pt"
    dst_ck = tmp_path / f"{mode}_dst.pt"
    extra = {
        "model_config": model_config_dict(mcfg_pre),
        "tokenizer": json.loads(json.dumps(tcfg.__dict__)),
        "vocab": "synthetic",
        "vocab_hash": int(vocab.hash),
        "catalog": "none",
        "catalog_hash": 0,
    }
    learner_pre.save(src_ck, extra=extra)

    if mode == "in_place_learner_load":
        mcfg_post = replace(mcfg_pre, class_deck_mech=True)
        ppo_post = replace(ppo_pre, class_deck_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(src_ck, migrate_class_deck_mech=True)
        assert len(learner_post.opt.param_groups) == 4  # base(2) + class_deck_mech(2)
        for gi in (2, 3):
            assert learner_post.opt.param_groups[gi]["class_deck_mech"] is True
            assert learner_post.opt.param_groups[gi]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)
        assert net_post.class_deck_mech is not None
        for nm in net_post.class_deck_mech.zero_init_param_names:
            p = dict(net_post.class_deck_mech.named_parameters())[nm]
            assert torch.count_nonzero(p) == 0
            assert float(learner_post.opt.state[p]["step"].item()) == 0.0
    else:
        summary = migrate_checkpoint(src_ck, dst_ck, lr_mult=10.0)
        exp_groups = {"base2": 4, "pubv2_4": 6, "critic_pubv2_6": 8}[mode]
        assert len(summary["optimizer_groups"]) == exp_groups
        assert summary["optimizer_groups"][-2]["tag"] == "class_deck_mech"
        assert summary["optimizer_groups"][-1]["tag"] == "class_deck_mech"
        assert summary["optimizer_groups"][-2]["n_params"] == 6
        assert summary["optimizer_groups"][-1]["n_params"] == 2
        assert summary["added_params"] == 8
        mcfg_post = replace(mcfg_pre, class_deck_mech=True)
        ppo_post = replace(ppo_pre, class_deck_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(dst_ck)
        assert len(learner_post.opt.param_groups) == exp_groups
        assert learner_post.opt.param_groups[-1]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)

    # Config dict omission check when disabled vs enabled
    tc_off = TrainConfig(run_name="cdm-off", model=ModelSection(preset="4m"))
    d_off = config_dict(tc_off)
    assert "class_deck_mech" not in d_off["model"]
    assert "migrate_class_deck_mech" not in d_off
    assert "class_deck_mech_lr_mult" not in d_off["ppo"]

    tc_on = TrainConfig(
        run_name="cdm-on",
        model=ModelSection(preset="4m", class_deck_mech=True),
        ppo=PPOConfig(class_deck_mech_lr_mult=10.0),
    )
    d_on = config_dict(tc_on)
    assert d_on["model"]["class_deck_mech"] is True
    assert d_on["ppo"]["class_deck_mech_lr_mult"] == 10.0
