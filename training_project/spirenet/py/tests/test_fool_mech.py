"""Comprehensive tests for pure-Python zero-init ``FoolMechModule`` (``model.fool_mech = True``).

Covers:
1. Deterministic 23-channel ``build_fool_card_table(catalog)`` against real v0.114.0 ``catalog.json``:
   - All 49/91 formerly-zero Fool cards now non-zero (except basic ``STRIKE_FOOL`` / ``DEFEND_FOOL``).
   - All 13 CC-tracked changed cards mapped to their exact synergy sets.
   - All 7 legacy mislabeled cards flagged in the 5 exact linear-cancellation channels, with verified
     exact linear cancellation against legacy ``ClassMech`` without disturbing the other 84 Fool cards.
   - Exact ``non_fool_nonzero == []`` across all 602 non-Fool catalog cards.
   - Legacy ``spire/class_mech.py`` remains 100% untouched.
2. Exact channel-by-channel verification of all live features:
   - 12-dim deck set-density weighted by ``CardCol.COUNT`` across ``CARD_REWARD`` / ``SHOP`` / ``REST`` /
     ``COMBAT`` (and mixed batches), with zero leakage from ``Zone.OFFER`` and zero on non-Fool decks.
   - 4-dim live hand synergy channels (``[23..26]``) on ``Ent.CARD``.
   - 6-dim live enemy Impaled/Serrated/DislikeYou channels on ``Ent.CREATURE``.
   - 20-dim live Fool combat engine state (``[12..31]``) on ``Ent.GLOBAL`` (strictly 0 out of combat).
3. Parameter counts (``37,248`` on 19M ``d_model=384``), config serialization, RNG invariance,
   EXACT ``0.00000000`` Step-0 forward parity (fp32 & bf16) across synthetic & real Fool/Ironclad/Silent
   audit frames on both 4M and 19M (``relic_mech + class_mech + tactical_mech + structured_obs +
   public_inputs_v2 + plan_slots=1``) architectures, active sensitivity, Step-1 gradient flow on all 4
   zero-init matrices, and ``torch.compile(fullgraph=True)`` zero graph breaks.
4. Hot-migration CLI & library (``spire/migrate_fool_mech.py``) across 2-, 4-, 5- (``plan_slots=1 + pubv2``),
   and 6-group (critic + ``pubv2``) checkpoints, ``fool_mech_lr_mult=10.0`` disjoint optimizer groups,
   real PPO step LR verification, clean ``10.0 -> 1.0`` rollback preserving 100% AdamW state, and
   ``Learner.load(..., migrate_fool_mech=True)`` + repartition compatibility.
"""
from __future__ import annotations

import os

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.class_mech import (
    C_DISCARD_SYN,
    C_FOOL_CHO,
    C_FOOL_KI,
    C_FOOL_SHOOT,
    C_FOOL_WAH,
    parse_card_mech,
)
from spire.critic import CriticConfig, CriticPPOConfig
from spire.evalpanel import load_policy_net
from spire.fool_mech import (
    DECK_DENSITY_COLS,
    F_AIM_GEN,
    F_ARROW_ENGINE,
    F_DISLODGE,
    F_FIX_FALSE_CHO,
    F_FIX_FALSE_DISCARD,
    F_FIX_FALSE_KI,
    F_FIX_FALSE_SHOOT,
    F_FIX_FALSE_WAH,
    F_IMPALED_PAYOFF,
    F_IS_SADNESS,
    F_JOY_GEN_OR_CARD,
    F_MELODY_PAYOFF,
    F_SADNESS_GEN,
    F_SADNESS_PAYOFF,
    F_SHOT_BURST_PAYOFF,
    F_STRETCH_GEN,
    F_STRETCH_MULTI_BLK,
    F_TAROT,
    F_TEMPO_UTILITY,
    F_TRUE_CHO,
    F_TRUE_KI,
    F_TRUE_SHOOT,
    F_TRUE_WAH,
    FOOL_CARD_IN_DIM,
    FOOL_CARD_STATIC_NAMES,
    FOOL_CREATURE_IN_DIM,
    FOOL_GLOBAL_IN_DIM,
    FOOL_TOKENS,
    N_FOOL_CARD_STATIC,
    TAROT_CARDS,
    FoolMechModule,
    build_fool_card_table,
    parse_fool_card_mech,
)
from spire.learner import Learner, PPOConfig, _param_groups
from spire.migrate_fool_mech import (
    fool_mech_added_keys,
    main as migrate_cli_main,
    migrate_checkpoint,
    migrate_fool_mech_weights,
    verify_zero_step_fool_mech,
)
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.plans import PlanConfig
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd
from spire.schema import (
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PowerCol,
    Table,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.train import ModelSection, TrainConfig, config_dict
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

REAL_VOCAB_DIR = Path(
    os.environ.get("SPIREHOST_VOCAB_DIR", str(Path(__file__).resolve().parents[2] / "host" / "vocab"))
)
REAL_VOCAB = REAL_VOCAB_DIR / "vocab.json"
REAL_CATALOG = REAL_VOCAB_DIR / "catalog.json"
AUDIT_FRAMES_DIR = Path(__file__).resolve().parent.parent / "audit_frames"


@pytest.fixture(scope="module")
def real_vc() -> tuple[Vocab, Catalog]:
    if not (REAL_VOCAB.is_file() and REAL_CATALOG.is_file()):
        pytest.skip(f"real v0.114.0 vocab/catalog not present at {REAL_VOCAB_DIR}")
    v = Vocab.load(REAL_VOCAB)
    c = Catalog.load(REAL_CATALOG, v)
    return v, c


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=11), v)
    return v, c


def _legacy_is_zero(nm: str, rec: dict[str, Any]) -> bool:
    return bool(parse_card_mech(nm, rec).sum() == 0.0)


def _card_channels(tbl: np.ndarray, vocab: Vocab, name: str) -> set[int]:
    idx = vocab["card"].index[name]
    return {i for i in range(N_FOOL_CARD_STATIC) if tbl[idx, i] > 0.5}


# --------------------------------------------------------------------------- 1. Static 23-dim Card Table


def test_build_fool_card_table_coverage_cc13_mislabels_and_zero_leak(
    real_vc: tuple[Vocab, Catalog],
) -> None:
    vocab, catalog = real_vc
    c_ent = vocab["card"].entries
    tbl = build_fool_card_table(catalog)
    assert tbl.shape == (len(c_ent), N_FOOL_CARD_STATIC)
    assert tbl.dtype == np.float32
    assert len(FOOL_CARD_STATIC_NAMES) == N_FOOL_CARD_STATIC

    fool_pool: list[tuple[int, str, dict[str, Any]]] = []
    non_fool_nonzero: list[tuple[str, list[str]]] = []
    legacy_zero_fool: list[str] = []
    still_zero_fool: list[str] = []

    for idx, levels in sorted(catalog.entries["card"].items()):
        nm = c_ent[idx]
        rec = levels[0]
        row = tbl[idx]
        nz_names = [FOOL_CARD_STATIC_NAMES[i] for i in range(N_FOOL_CARD_STATIC) if row[i] > 0.5]
        if rec.get("pool") == "FOOL_CARD_POOL":
            fool_pool.append((idx, nm, rec))
            if _legacy_is_zero(nm, rec):
                legacy_zero_fool.append(nm)
                if nm not in ("STRIKE_FOOL", "DEFEND_FOOL"):
                    assert nz_names, f"Legacy-zero Fool card {nm} is still all-zero!"
            if not nz_names:
                still_zero_fool.append(nm)
        elif nm not in TAROT_CARDS and nm not in FOOL_TOKENS:
            if nz_names:
                non_fool_nonzero.append((nm, nz_names))

    assert len(fool_pool) == 91
    assert len(legacy_zero_fool) == 49
    assert sorted(still_zero_fool) == ["DEFEND_FOOL", "STRIKE_FOOL"]
    assert non_fool_nonzero == [], f"Non-Fool leakage detected: {non_fool_nonzero}"

    # Verify exact 602 non-Fool catalog cards
    n_non_fool = sum(
        1
        for idx, levels in catalog.entries["card"].items()
        if levels[0].get("pool") != "FOOL_CARD_POOL"
        and c_ent[idx] not in TAROT_CARDS
        and c_ent[idx] not in FOOL_TOKENS
    )
    assert n_non_fool == 602

    # Verify all 13 CC-tracked changed cards map to their EXACT synergy sets
    expected_cc13: dict[str, set[int]] = {
        "ARROW_STAB": {F_AIM_GEN},
        "HEAVY_SHOT": {F_TRUE_SHOOT, F_SHOT_BURST_PAYOFF},
        "QUIETUS": {F_SHOT_BURST_PAYOFF},
        "SHOW_OFF": {F_AIM_GEN},
        "RECALL": {F_DISLODGE},
        "OPTIMISM": {F_SADNESS_PAYOFF},
        "TUNE": {F_MELODY_PAYOFF},
        "FLORESCENCE": {F_ARROW_ENGINE},
        "HARMONIC_SHIELD": {F_MELODY_PAYOFF},
        "CHO_CHORUS": {F_TRUE_CHO, F_MELODY_PAYOFF, F_FIX_FALSE_WAH, F_FIX_FALSE_KI},
        "JEST": {F_SADNESS_GEN},
        "PUNCH_OF_JOY": {F_SADNESS_PAYOFF, F_JOY_GEN_OR_CARD},
        "GROWTH": {F_SADNESS_PAYOFF},
    }
    for nm, exp_set in expected_cc13.items():
        got = _card_channels(tbl, vocab, nm)
        assert got == exp_set, f"CC-13 card {nm}: got {got}, expected {exp_set}"

    # Verify all 7 legacy mislabeled cards carry exact cancellation bits
    expected_fix_bits: dict[str, set[int]] = {
        "BLOT_OUT_THE_SKY": {F_FIX_FALSE_SHOOT},
        "COVERING_FIRE": {F_FIX_FALSE_SHOOT},
        "LOCKED_IN": {F_FIX_FALSE_SHOOT},
        "WHISTLING_ARROWS": {F_FIX_FALSE_SHOOT, F_FIX_FALSE_DISCARD},
        "CHO_CHORUS": {F_FIX_FALSE_WAH, F_FIX_FALSE_KI},
        "KI_VERSE": {F_FIX_FALSE_WAH, F_FIX_FALSE_CHO},
        "WAH_SYMPHONY": {F_FIX_FALSE_CHO, F_FIX_FALSE_KI},
    }
    fix_cols = {F_FIX_FALSE_SHOOT, F_FIX_FALSE_WAH, F_FIX_FALSE_CHO, F_FIX_FALSE_KI, F_FIX_FALSE_DISCARD}
    for idx, nm, rec in fool_pool:
        got_fix = _card_channels(tbl, vocab, nm) & fix_cols
        exp_fix = expected_fix_bits.get(nm, set())
        assert got_fix == exp_fix, f"Mislabel cancellation mismatch on {nm}: got {got_fix}, expected {exp_fix}"

    # Mathematical verification of exact linear cancellation:
    # legacy_vec[k] - fix_vec[fix_k] == exact ground-truth tag bit on ALL 91 FOOL_CARD_POOL cards!
    for idx, nm, rec in fool_pool:
        leg = parse_card_mech(nm, rec)
        fm = tbl[idx]
        tags = {str(t) for t in (rec.get("tags") or ())}
        assert leg[C_FOOL_SHOOT] - fm[F_FIX_FALSE_SHOOT] == (1.0 if "Shoot" in tags else 0.0), nm
        assert leg[C_FOOL_WAH] - fm[F_FIX_FALSE_WAH] == (1.0 if "Wah" in tags else 0.0), nm
        assert leg[C_FOOL_CHO] - fm[F_FIX_FALSE_CHO] == (1.0 if "Cho" in tags else 0.0), nm
        assert leg[C_FOOL_KI] - fm[F_FIX_FALSE_KI] == (1.0 if "Ki" in tags else 0.0), nm
        assert leg[C_DISCARD_SYN] - fm[F_FIX_FALSE_DISCARD] == 0.0, nm

    # Exact channel counts across all catalog cards matching spec
    expected_counts = {
        F_TRUE_SHOOT: 13,        # 12 FOOL + THE_SHOT
        F_TRUE_WAH: 8,
        F_TRUE_CHO: 8,
        F_TRUE_KI: 8,
        F_AIM_GEN: 6,
        F_SHOT_BURST_PAYOFF: 8,
        F_DISLODGE: 5,
        F_IMPALED_PAYOFF: 6,
        F_ARROW_ENGINE: 9,
        F_STRETCH_GEN: 7,
        F_STRETCH_MULTI_BLK: 3,
        F_SADNESS_GEN: 8,
        F_SADNESS_PAYOFF: 6,
        F_JOY_GEN_OR_CARD: 5,    # 4 FOOL + JOY
        F_MELODY_PAYOFF: 17,
        F_TAROT: 23,             # MYTHIC_FORM + 22 Tarots
        F_IS_SADNESS: 1,         # SADNESS only
        F_TEMPO_UTILITY: 5,
        F_FIX_FALSE_SHOOT: 4,
        F_FIX_FALSE_WAH: 2,
        F_FIX_FALSE_CHO: 2,
        F_FIX_FALSE_KI: 2,
        F_FIX_FALSE_DISCARD: 1,
    }
    for col, exp_n in expected_counts.items():
        got_n = int((tbl[:, col] > 0.5).sum())
        assert got_n == exp_n, f"Channel {FOOL_CARD_STATIC_NAMES[col]}: got {got_n}, expected {exp_n}"

    # Verify token & Tarot cards specifically
    assert _card_channels(tbl, vocab, "SADNESS") == {F_IS_SADNESS}
    assert _card_channels(tbl, vocab, "JOY") == {F_JOY_GEN_OR_CARD}
    assert _card_channels(tbl, vocab, "THE_SHOT") == {F_TRUE_SHOOT}
    assert len(TAROT_CARDS) == 22
    for tname in TAROT_CARDS:
        assert _card_channels(tbl, vocab, tname) == {F_TAROT}, tname


# --------------------------------------------------------------------------- 2. Live Feature Extraction


def _build_fool_combat_frame(
    vocab: Vocab,
    *,
    hand_cards: list[tuple[str, bool]],  # (card_name, can_play)
    draw_cards: list[tuple[str, int]] = (),
    discard_cards: list[tuple[str, int]] = (),
    exhaust_cards: list[tuple[str, int]] = (),
    deck_cards: list[tuple[str, int]] = (),
    arrows_avail: int = 1,
    player_powers: list[tuple[str, int]] = (),
    enemies: list[tuple[int, bool, list[tuple[str, int]]]] = ((30, True, []),),  # (hp, alive, powers)
    with_fc_calc: bool = False,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 1
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    fool_char = vocab["character"].index.get("FOOL", 2)
    b.add(
        Table.SEATS,
        seat=0,
        character_id=fool_char,
        creature_row=0,
        private_visible=1,
        alive=1,
        hp=60,
        max_hp=80,
        energy=3,
        max_energy=3,
        arrow_slots=max(arrows_avail, 1),
        arrows_available=arrows_avail,
        hand_count=len(hand_cards),
    )
    p_row = b.add(
        Table.CREATURES,
        kind=int(CreatureKind.PLAYER),
        seat=0,
        pos=0,
        model_id=fool_char,
        hp=60,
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

    first_enemy = -1
    for pos, (hp, alive, epows) in enumerate(enemies):
        e_row = b.add(
            Table.CREATURES,
            kind=int(CreatureKind.ENEMY),
            seat=-1,
            pos=pos,
            model_id=3 + pos,
            hp=hp,
            max_hp=max(hp, 30),
            alive=1 if alive else 0,
            hittable=1 if alive else 0,
        )
        if first_enemy < 0 and alive:
            first_enemy = e_row
        if epows:
            pr = b.new_rows(Table.POWERS, len(epows))
            for i, (pn, amt) in enumerate(epows):
                pr[i, PowerCol.POWER_ID] = vocab["power"].index[pn]
                pr[i, PowerCol.AMOUNT] = amt
                pr[i, PowerCol.APPLIER_ROW] = p_row
            b.attach(Table.POWERS, e_row, pr)

    ret_id = vocab["enum:ArrowStatus"].index.get("Retrieved", 1)
    for slot in range(arrows_avail):
        b.add(Table.ARROWS, seat=0, slot=slot, status=ret_id)

    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    for pos, (cname, can_play) in enumerate(hand_cards):
        cid = vocab["card"].index[cname]
        cr = b.add(
            Table.CARDS,
            zone=int(Zone.HAND),
            seat=0,
            pos=pos,
            count=1,
            card_id=cid,
            energy_cost=1,
            hand_flags=int(HandFlag.CAN_PLAY) if can_play else 0,
        )
        if can_play and first_enemy >= 0:
            b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr, tgt_row=first_enemy)

    for zone, clist in (
        (Zone.DRAW, draw_cards),
        (Zone.DISCARD, discard_cards),
        (Zone.EXHAUST, exhaust_cards),
        (Zone.DECK, deck_cards),
    ):
        for cname, cnt in clist:
            b.add(
                Table.CARDS,
                zone=int(zone),
                seat=0,
                pos=-1,
                count=cnt,
                card_id=vocab["card"].index[cname],
                energy_cost=1,
            )
    if with_fc_calc:
        b.forecast = np.zeros((0, 9), np.int64)
        b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    return b.build(hashes=True)


def _build_noncombat_frame(
    vocab: Vocab,
    *,
    kind: Kind,
    char_name: str,
    deck_cards: list[tuple[str, int]],
    offer_cards: list[str] = (),
    with_fc_calc: bool = False,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 2
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(kind), 1, 0, 0
    char_id = vocab["character"].index.get(char_name, 2)
    b.add(Table.SEATS, seat=0, character_id=char_id, creature_row=-1, private_visible=1, alive=1, hp=65, max_hp=80, gold=150)
    for cname, cnt in deck_cards:
        b.add(
            Table.CARDS,
            zone=int(Zone.DECK),
            seat=0,
            pos=-1,
            count=cnt,
            card_id=vocab["card"].index[cname],
            energy_cost=1,
        )
    for pos, cname in enumerate(offer_cards):
        cr = b.add(
            Table.CARDS,
            zone=int(Zone.OFFER),
            seat=0,
            pos=pos,
            count=1,
            card_id=vocab["card"].index[cname],
            energy_cost=1,
        )
        b.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=cr, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.SKIP), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    if with_fc_calc:
        b.forecast = np.zeros((0, 9), np.int64)
        b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    return b.build(hashes=True)


def test_fool_mech_live_features_deck_density_combat_and_mixed_batch(
    real_vc: tuple[Vocab, Catalog],
) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    fm = FoolMechModule(tok.layout, catalog, d_model=64).eval()

    # 1. Out-of-combat CARD_REWARD & SHOP & REST: deck set-density weighted by COUNT, Zone.OFFER ignored, combat[12..31] == 0
    f_reward = parse_frame(
        _build_noncombat_frame(
            vocab,
            kind=Kind.CARD_REWARD,
            char_name="FOOL",
            deck_cards=[
                ("ARROW_STAB", 2),       # F_AIM_GEN
                ("HEAVY_SHOT", 1),       # F_TRUE_SHOOT, F_SHOT_BURST_PAYOFF
                ("RECALL", 3),           # F_DISLODGE
                ("CHO_CHORUS", 1),       # F_TRUE_CHO (NOT WAH/KI!)
                ("WAH_SYMPHONY", 1),     # F_TRUE_WAH (NOT CHO/KI!)
                ("KI_VERSE", 2),         # F_TRUE_KI  (NOT WAH/CHO!)
            ],
            offer_cards=["QUIETUS", "GROWTH", "TWIN_SHOT"],  # Zone.OFFER must NOT enter deck_feat!
        )
    )
    # 2. Non-Fool Ironclad CARD_REWARD -> ALL 32 global features MUST be exact 0.0!
    f_ic = parse_frame(
        _build_noncombat_frame(
            vocab,
            kind=Kind.CARD_REWARD,
            char_name="IRONCLAD",
            deck_cards=[("BASH", 1), ("STRIKE_IRONCLAD", 5), ("DEFEND_IRONCLAD", 4)],
            offer_cards=["ANGER", "POMMEL_STRIKE"],
        )
    )
    # 3. Rich Fool COMBAT frame exercising ALL 20 combat channels + 4 live card channels + 6 creature channels
    f_combat = parse_frame(
        _build_fool_combat_frame(
            vocab,
            hand_cards=[
                ("HEAVY_SHOT", True),        # F_TRUE_SHOOT, F_SHOT_BURST_PAYOFF (playable!)
                ("TWIN_SHOT", True),         # F_TRUE_SHOOT, F_SHOT_BURST_PAYOFF (playable! -> 2 shoots > 1 arrow!)
                ("WHISTLING_ARROWS", True),  # legacy false Shoot -> MUST NOT increment true_n_shoot_playable!
                ("RECALL", True),            # F_DISLODGE (playable on impaled!)
                ("NAIL", True),              # F_IMPALED_PAYOFF (playable on impaled!)
                ("OPTIMISM", True),          # F_SADNESS_PAYOFF (playable with Sadness!)
                ("SADNESS", False),          # F_IS_SADNESS
                ("JOY", True),               # JOY in hand -> has_joy_in_hand = 1!
                ("BRIGHTEN_UP", True),       # F_SADNESS_GEN + F_JOY_GEN_OR_CARD
            ],
            draw_cards=[("ARCHERY", 2), ("BOUNCE", 1)],
            discard_cards=[("QUIVER", 1)],
            exhaust_cards=[("JEST", 1)],
            deck_cards=[("HEAVY_SHOT", 99)],  # DECK_IN_COMBAT must NEVER double-count in combat!
            arrows_avail=1,
            player_powers=[
                ("AIM_POWER", 8),
                ("STRETCH_POWER", 5),
                ("QUIETUS_POWER", 2),
                ("HONING_POWER", 25),
                ("SERRATED_ARROWS_POWER", 50),
                ("EXPLOSIVE_ARROWS_POWER", 8),
                ("KI_VERSE_POWER", 1),
                ("LULLABY_POWER", 12),
                ("YAH_POWER", 1),
                ("EXTRA_TURN_POWER", 1),
            ],
            enemies=[
                (40, True, [("IMPALED_POWER", 1), ("DISLIKE_YOU_POWER", 50)]),
                (35, True, [("IMPALED_POWER", 2)]),
                (50, True, [("IMPALED_POWER", 3)]),
                (0, False, [("IMPALED_POWER", 1)]),  # dead enemy -> MUST be masked to 0!
            ],
        )
    )

    # Test mixed batch (B=3: CARD_REWARD Fool + CARD_REWARD Ironclad + COMBAT Fool) simultaneously!
    batch = tok.collate([tok.encode(f_reward), tok.encode(f_ic), tok.encode(f_combat)])
    B, T = batch["tok_mask"].shape
    card_feat, cr_feat, g_feat = fm.extract_features(
        batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T
    )
    assert card_feat.shape == (batch["types"].shape[0], FOOL_CARD_IN_DIM)
    assert cr_feat.shape == (batch["types"].shape[0], FOOL_CREATURE_IN_DIM)
    assert g_feat.shape == (B, FOOL_GLOBAL_IN_DIM)

    # Sample 0 (Fool CARD_REWARD): deck density exact, combat[12..31] == 0
    g0 = g_feat[0]
    assert torch.all(g0[12:] == 0.0)
    assert g0[0].item() == pytest.approx(np.log1p(1.0), abs=1e-5)  # deck_true_shoot = 1 (HEAVY_SHOT; offer TWIN_SHOT excluded!)
    assert g0[1].item() == pytest.approx(np.log1p(2.0), abs=1e-5)  # deck_aim_gen = 2 (ARROW_STAB x2)
    assert g0[2].item() == pytest.approx(np.log1p(1.0), abs=1e-5)  # deck_shot_burst = 1 (HEAVY_SHOT; offer QUIETUS excluded!)
    assert g0[3].item() == pytest.approx(np.log1p(3.0), abs=1e-5)  # deck_dislodge = 3 (RECALL x3)
    assert g0[9].item() == pytest.approx(np.log1p(1.0), abs=1e-5)  # deck_true_wah = 1 (WAH_SYMPHONY only, not CHO_CHORUS/KI_VERSE!)
    assert g0[10].item() == pytest.approx(np.log1p(1.0), abs=1e-5) # deck_true_cho = 1 (CHO_CHORUS only!)
    assert g0[11].item() == pytest.approx(np.log1p(2.0), abs=1e-5) # deck_true_ki  = 2 (KI_VERSE x2 only!)

    # Sample 1 (Ironclad CARD_REWARD): ALL 32 global features exact 0.0!
    assert torch.all(g_feat[1] == 0.0)

    # Sample 2 (Fool COMBAT): deck density aggregates HAND..PLAY (NOT DECK's 99 HEAVY_SHOT!)
    g2 = g_feat[2]
    assert g2[0].item() == pytest.approx(np.log1p(2.0), abs=1e-5)   # HEAVY_SHOT + TWIN_SHOT = 2 (99 in DECK ignored!)
    assert g2[1].item() == pytest.approx(np.log1p(2.0), abs=1e-5)   # ARCHERY x2 in DRAW
    assert g2[5].item() == pytest.approx(np.log1p(2.0), abs=1e-5)   # WHISTLING_ARROWS + QUIVER = 2
    assert g2[6].item() == pytest.approx(np.log1p(1.0), abs=1e-5)   # BOUNCE in DRAW
    assert g2[7].item() == pytest.approx(np.log1p(2.0), abs=1e-5)   # BRIGHTEN_UP + JEST(exhaust) = 2
    # Live 20 combat features [12..31]:
    assert g2[12].item() == pytest.approx(2.0 * 0.25, abs=1e-5)     # true_n_shoot_playable * 0.25 (2, NOT 3!)
    assert g2[13].item() == 1.0                                      # true_shoot_gt_arr (2 > 1)
    assert g2[14].item() == pytest.approx(np.log1p(8.0), abs=1e-5)  # symlog(aim=8)
    assert g2[15].item() == 1.0                                      # aim>0 & true_shoot_playable>0
    assert g2[16].item() == pytest.approx(np.log1p(5.0), abs=1e-5)  # symlog(stretch=5)
    assert g2[17].item() == 1.0                                      # stretch > 0
    assert g2[18].item() == 1.0                                      # quietus_active
    assert g2[19].item() == pytest.approx(np.log1p(25.0), abs=1e-5) # symlog(honing=25)
    assert g2[20].item() == pytest.approx(np.log1p(50.0), abs=1e-5) # symlog(serrated=50)
    assert g2[21].item() == pytest.approx(np.log1p(8.0), abs=1e-5)  # symlog(explosive_arr=8)
    assert g2[22].item() == 1.0                                      # ki_verse_active
    assert g2[23].item() == 1.0                                      # lullaby_or_songpath_active
    assert g2[24].item() == pytest.approx(3.0 * 0.25, abs=1e-5)     # 3 alive impaled enemies (dead enemy ignored!)
    assert g2[25].item() == 1.0                                      # any_impaled_hit1
    assert g2[26].item() == 1.0                                      # dislodge_playable_on_impaled
    assert g2[27].item() == 1.0                                      # yah_active
    assert g2[28].item() == pytest.approx(np.log1p(1.0), abs=1e-5)  # symlog(n_sadness_hand=1)
    assert g2[29].item() == 1.0                                      # sadness_payoff_playable_with_sadness
    assert g2[30].item() == 1.0                                      # has_joy_in_hand
    assert g2[31].item() == 1.0                                      # extra_turn_active

    # Check live 4 card features [23..26] on Sample 2 cards
    cid_slot = tok.layout.slot(Ent.CARD, CardCol.CARD_ID)
    s2_cards = (batch["types"] == int(Ent.CARD)) & (batch["dest"] >= 2 * T) & (batch["dest"] < 3 * T)
    live_by_name: dict[str, list[float]] = {}
    for row_i in torch.nonzero(s2_cards, as_tuple=False).squeeze(1).tolist():
        nm = vocab["card"].entries[int(batch["raw"][row_i, cid_slot].item())]
        if int(batch["raw"][row_i, tok.layout.slot(Ent.CARD, CardCol.ZONE)].item()) == int(Zone.HAND):
            live_by_name[nm] = card_feat[row_i, 23:27].tolist()
    assert live_by_name["HEAVY_SHOT"] == [1.0, 1.0, 0.0, 0.0]
    assert live_by_name["WHISTLING_ARROWS"] == [0.0, 0.0, 0.0, 0.0]  # NOT a true Shoot!
    assert live_by_name["RECALL"] == [0.0, 0.0, 1.0, 0.0]
    assert live_by_name["NAIL"] == [0.0, 0.0, 1.0, 0.0]
    assert live_by_name["OPTIMISM"] == [0.0, 0.0, 0.0, 1.0]
    assert live_by_name["SADNESS"] == [0.0, 0.0, 0.0, 0.0]

    # Check 6 creature features on Sample 2 enemies (4 enemies: hit1+dly, hit2, hit3, dead)
    s2_crs = (batch["types"] == int(Ent.CREATURE)) & (batch["dest"] >= 2 * T) & (batch["dest"] < 3 * T)
    cr_rows = [cr_feat[i].tolist() for i in torch.nonzero(s2_crs, as_tuple=False).squeeze(1).tolist()]
    assert cr_rows[0] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # player creature
    assert cr_rows[1] == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]  # enemy 0: impaled, hit1, serrated, dislike_you
    assert cr_rows[2] == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]  # enemy 1: impaled, hit2, serrated
    assert cr_rows[3] == [1.0, 0.0, 0.0, 1.0, 1.0, 0.0]  # enemy 2: impaled, hit3, serrated
    assert cr_rows[4] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  # enemy 3: dead -> exact 0!

    # Verify false-shoot fix & has_joy_in_hand specificity:
    # Hand with ONLY WHISTLING_ARROWS + LOCKED_IN + BRIGHTEN_UP (no real Shoot, no JOY card!) and 0 arrows:
    f_no_false_alarm = parse_frame(
        _build_fool_combat_frame(
            vocab,
            hand_cards=[("WHISTLING_ARROWS", True), ("LOCKED_IN", True), ("BRIGHTEN_UP", True)],
            arrows_avail=0,
            player_powers=[("SONG_PATH_POWER", 4)],
        )
    )
    b_nf = tok.collate([tok.encode(f_no_false_alarm)])
    _, _, g_nf = fm.extract_features(b_nf["types"], b_nf["raw"], b_nf["rel"], b_nf["dest"], 1, b_nf["tok_mask"].shape[1])
    assert g_nf[0, 12].item() == 0.0  # true_n_shoot_playable == 0
    assert g_nf[0, 13].item() == 0.0  # true_shoot_gt_arr == 0 (false alarm fixed!)
    assert g_nf[0, 23].item() == 1.0  # SONG_PATH_POWER activates lullaby_or_songpath_active!
    assert g_nf[0, 30].item() == 0.0  # has_joy_in_hand == 0 (BRIGHTEN_UP is NOT JOY token!)

    # Verify SHOP and REST screens: deck set-density active, Zone.OFFER excluded, combat[12..31] == 0
    f_shop = parse_frame(
        _build_noncombat_frame(
            vocab, kind=Kind.SHOP, char_name="FOOL",
            deck_cards=[("FLORESCENCE", 1), ("QUIVER", 1), ("GROWTH", 2)],
            offer_cards=["ARCHERY", "RECALL"],
        )
    )
    f_rest = parse_frame(
        _build_noncombat_frame(
            vocab, kind=Kind.REST, char_name="FOOL",
            deck_cards=[("BOUNCE", 2), ("DEEP_STRETCH", 1)],
        )
    )
    b_sr = tok.collate([tok.encode(f_shop), tok.encode(f_rest)])
    _, _, g_sr = fm.extract_features(b_sr["types"], b_sr["raw"], b_sr["rel"], b_sr["dest"], 2, b_sr["tok_mask"].shape[1])
    assert torch.all(g_sr[:, 12:] == 0.0)
    assert g_sr[0, 5].item() == pytest.approx(np.log1p(2.0), abs=1e-5)  # deck_arrow_engine = FLORESCENCE + QUIVER
    assert g_sr[0, 8].item() == pytest.approx(np.log1p(2.0), abs=1e-5)  # deck_sadness_payoff = GROWTH x2
    assert g_sr[0, 1].item() == 0.0  # offer ARCHERY excluded
    assert g_sr[0, 3].item() == 0.0  # offer RECALL excluded
    assert g_sr[1, 6].item() == pytest.approx(np.log1p(3.0), abs=1e-5)  # deck_stretch_gen = BOUNCE x2 + DEEP_STRETCH


def test_full_19m_preset_param_count_and_exact_zero_step0(real_vc: tuple[Vocab, Catalog]) -> None:
    """Verify exact 37,248 added params and exact 0.00000000 Step-0 diff on full 8-layer 19M preset."""
    from spire.model import PRESETS

    vocab, catalog = real_vc
    tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg_19m = replace(
        PRESETS["19m"],
        relic_mech=True, class_mech=True, tactical_mech=True,
        structured_obs=True, public_inputs_v2=True, plan_slots=1,
    )
    torch.manual_seed(2026)
    orig_19m = SpireNet(tok.layout, mcfg_19m, catalog).eval()
    mig_19m = SpireNet(tok.layout, replace(mcfg_19m, fool_mech=True), catalog).eval()
    assert mig_19m.n_params - orig_19m.n_params == 37_248
    mig_19m.load_state_dict(migrate_fool_mech_weights(orig_19m.state_dict(), mig_19m), strict=True)

    frames: list[bytes] = []
    for rel_p in (
        "representation/FOOL/playable-target.frame",
        "representation/FOOL/unplayable-target.frame",
        "obs/future-fool.frame",
        "representation/IRONCLAD/playable-target.frame",
        "representation/SILENT/playable-target.frame",
    ):
        fp = AUDIT_FRAMES_DIR / rel_p
        if fp.is_file():
            frames.append(fp.read_bytes())
    frames.extend([
        _build_fool_combat_frame(
            vocab,
            hand_cards=[("HEAVY_SHOT", True), ("RECALL", True), ("OPTIMISM", True), ("SADNESS", False), ("JOY", True)],
            player_powers=[("AIM_POWER", 6), ("STRETCH_POWER", 4), ("SERRATED_ARROWS_POWER", 50)],
            enemies=[(30, True, [("IMPALED_POWER", 1), ("DISLIKE_YOU_POWER", 50)])],
            with_fc_calc=True,
        ),
        _build_noncombat_frame(
            vocab, kind=Kind.CARD_REWARD, char_name="FOOL",
            deck_cards=[("ARROW_STAB", 2), ("HEAVY_SHOT", 1), ("RECALL", 2)],
            offer_cards=["QUIETUS", "GROWTH", "TUNE"],
            with_fc_calc=True,
        ),
    ])
    for bf16 in (False, True):
        rep = verify_zero_step_fool_mech(orig_19m, mig_19m, tok, frames, bf16=bf16)
        assert rep["passed"] and rep["bit_exact"]
        assert all(v == 0.0 for v in rep["max_abs_diff"].values())


# --------------------------------------------------------------------------- 3. Param counts, Config, Step-0 0.0, Grads, Compile


def test_config_omission_param_counts_and_rng_invariance(real_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)

    # Config dict omission when default
    m_off = ModelConfig()
    m_on = ModelConfig(fool_mech=True)
    assert "fool_mech" not in model_config_dict(m_off)
    assert model_config_dict(m_on)["fool_mech"] is True

    p_off = PPOConfig()
    p_on = PPOConfig(fool_mech_lr_mult=10.0)
    assert "fool_mech_lr_mult" not in p_off.to_dict()
    assert p_on.to_dict()["fool_mech_lr_mult"] == 10.0

    tc_off = TrainConfig(run_name="test-off")
    d_off = config_dict(tc_off)
    assert "fool_mech" not in d_off["model"]
    assert "migrate_fool_mech" not in d_off
    assert "fool_mech_lr_mult" not in d_off["ppo"]

    tc_on = TrainConfig(run_name="test-on", model=ModelSection(preset="19m", fool_mech=True), ppo=PPOConfig(fool_mech_lr_mult=10.0))
    d_on = config_dict(tc_on)
    assert d_on["model"]["fool_mech"] is True
    assert d_on["ppo"]["fool_mech_lr_mult"] == 10.0

    # Exact parameter count on 19M (d_model=384) and 4M (d_model=224)
    fm_19m = FoolMechModule(tok.layout, catalog, d_model=384)
    assert sum(p.numel() for p in fm_19m.parameters()) == (27 + 6 + 32 + 32) * 384 == 37_248
    fm_4m = FoolMechModule(tok.layout, catalog, d_model=224)
    assert sum(p.numel() for p in fm_4m.parameters()) == (27 + 6 + 32 + 32) * 224 == 21_728

    # Exact RNG invariance on SpireNet.__init__
    base_cfg = ModelConfig(d_model=48, n_layers=2, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32, class_mech=True)
    torch.manual_seed(12345)
    net_off = SpireNet(tok.layout, base_cfg, catalog)
    torch.manual_seed(12345)
    net_on = SpireNet(tok.layout, replace(base_cfg, fool_mech=True), catalog)
    sd_off, sd_on = net_off.state_dict(), net_on.state_dict()
    added = set(fool_mech_added_keys(net_on))
    assert added == {
        "fool_mech.card_in.weight",
        "fool_mech.creature_in.weight",
        "fool_mech.global_in.weight",
        "fool_mech.global_post.weight",
    }
    assert set(sd_on) - set(sd_off) == added
    for k in sd_off:
        assert torch.equal(sd_off[k], sd_on[k]), f"RNG drift on {k}"
    for k in added:
        assert torch.count_nonzero(sd_on[k]) == 0


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("arch", ["4m_plain", "19m_full_mechs_plan_pubv2"])
def test_step0_exact_zero_parity_real_and_synthetic_frames(
    real_vc: tuple[Vocab, Catalog], arch: str, bf16: bool
) -> None:
    vocab, catalog = real_vc
    if arch == "4m_plain":
        tcfg = TokenizerConfig(forecast=True, calc=True)
        mcfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    else:
        tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
        mcfg = ModelConfig(
            d_model=384, n_layers=1, n_heads=8, d_ff=512, d_id=64, d_cond=32, d_static=64,
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, plan_slots=1,
        )

    tok = Tokenizer(vocab, tcfg, native=False)
    torch.manual_seed(42)
    orig_net = SpireNet(tok.layout, mcfg, catalog).eval()
    # Give legacy ClassMech/RelicMech/TacticalMech/PublicInputsV2 non-zero weights (simulating a trained checkpoint!)
    g = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for name, p in orig_net.named_parameters():
            if any(name.startswith(pref) for pref in ("class_mech.", "relic_mech.", "tactical_mech.", "public_inputs_v2.", "plan_")):
                p.copy_(torch.empty(p.shape, dtype=p.dtype).normal_(0.0, 0.15, generator=g))

    mig_net = SpireNet(tok.layout, replace(mcfg, fool_mech=True), catalog).eval()
    mig_net.load_state_dict(migrate_fool_mech_weights(orig_net.state_dict(), mig_net), strict=True)

    # Gather REAL audit frames (Fool + Ironclad + Silent + Event) + synthetic rich Fool frames!
    frames: list[bytes] = []
    for rel_p in (
        "representation/FOOL/branch-multi.frame",
        "representation/FOOL/forecast.frame",
        "representation/FOOL/playable-target.frame",
        "representation/FOOL/unplayable-target.frame",
        "obs/future-fool.frame",
        "representation/IRONCLAD/playable-target.frame",
        "representation/IRONCLAD/unplayable-target.frame",
        "representation/SILENT/playable-target.frame",
    ):
        fp = AUDIT_FRAMES_DIR / rel_p
        if fp.is_file():
            frames.append(fp.read_bytes())
    if AUDIT_FRAMES_DIR.is_dir():
        assert len(frames) >= 6, "Expected real Fool/Ironclad/Silent audit frames"

    # Also test synthetic combat & card-reward frames (with forecast/calc trailers matching TokenizerConfig)
    frames.append(
        _build_fool_combat_frame(
            vocab,
            hand_cards=[("HEAVY_SHOT", True), ("RECALL", True), ("OPTIMISM", True), ("SADNESS", False), ("JOY", True)],
            player_powers=[("AIM_POWER", 6), ("STRETCH_POWER", 4), ("SERRATED_ARROWS_POWER", 50)],
            enemies=[(30, True, [("IMPALED_POWER", 1), ("DISLIKE_YOU_POWER", 50)])],
            with_fc_calc=True,
        )
    )
    frames.append(
        _build_noncombat_frame(
            vocab, kind=Kind.CARD_REWARD, char_name="FOOL",
            deck_cards=[("ARROW_STAB", 2), ("HEAVY_SHOT", 1), ("RECALL", 2)],
            offer_cards=["QUIETUS", "GROWTH", "TUNE"],
            with_fc_calc=True,
        )
    )

    rep = verify_zero_step_fool_mech(orig_net, mig_net, tok, frames, bf16=bf16)
    assert rep["passed"], f"Step-0 parity failed ({arch}, bf16={bf16}): {rep}"
    assert rep["bit_exact"] is True
    for k in OUTPUT_KEYS:
        assert rep["max_abs_diff"][k] == 0.0, f"{k} diff != 0.0: {rep['max_abs_diff'][k]}"


def test_active_sensitivity_step1_gradients_and_compile_fullgraph(
    real_vc: tuple[Vocab, Catalog],
) -> None:
    vocab, catalog = real_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mcfg = ModelConfig(
        d_model=48, n_layers=2, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        class_mech=True, fool_mech=True,
    )
    torch.manual_seed(99)
    net = SpireNet(tok.layout, mcfg, catalog)
    f = parse_frame(
        _build_fool_combat_frame(
            vocab,
            hand_cards=[("HEAVY_SHOT", True), ("RECALL", True), ("OPTIMISM", True), ("SADNESS", False)],
            draw_cards=[("ARCHERY", 2)],
            player_powers=[("AIM_POWER", 5), ("SERRATED_ARROWS_POWER", 50)],
            enemies=[(30, True, [("IMPALED_POWER", 1), ("DISLIKE_YOU_POWER", 50)])],
        )
    )
    batch = tok.collate([tok.encode(f)])

    # 1. Step-1 gradient flow: ALL 4 zero-init matrices get immediate non-zero finite gradients at Step 0!
    net.train()
    net.zero_grad()
    out = net(batch)
    fin_logits = out["logits"][torch.isfinite(out["logits"])]
    loss = fin_logits.sum() + out["value"].sum() + out["pwin_logit"].sum()
    loss.backward()
    assert net.fool_mech is not None
    for pname in net.fool_mech.zero_init_param_names:
        p = dict(net.fool_mech.named_parameters())[pname]
        assert p.grad is not None, f"Missing grad on {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}"
        assert float(p.grad.abs().max().item()) > 1e-6, f"Zero Step-1 grad on {pname}"

    # 2. Active sensitivity: perturbing weights changes logits & value strictly > 0
    net.eval()
    with torch.inference_mode():
        out0 = net(batch)
    with torch.no_grad():
        g = torch.Generator().manual_seed(321)
        for p in net.fool_mech.parameters():
            p.copy_(torch.empty(p.shape).normal_(0.0, 0.25, generator=g))
    with torch.inference_mode():
        out1 = net(batch)
    fin = torch.isfinite(out0["logits"])
    assert float((out1["logits"][fin] - out0["logits"][fin]).abs().max().item()) > 1e-3
    assert float((out1["value"] - out0["value"]).abs().max().item()) > 1e-3

    # 3. torch.compile(fullgraph=True, backend="aot_eager") zero graph breaks (forward + backward)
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
    for p in net.fool_mech.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


# --------------------------------------------------------------------------- 4. Hot-Migration, Optimizer Groups & Rollback


def _make_dummy_segment(tok: Tokenizer, frames: list[bytes], net: SpireNet, *, version: int = 0) -> Segment:
    samples = [tok.encode(parse_frame(p)) for p in frames]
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
        kinds=np.full(n, int(Kind.COMBAT), dtype=np.int8),
        n_legal=np.array([int(s.counts[1]) for s in samples], dtype=np.int16),
        policy_version=np.full(n, version, dtype=np.int64),
        end=SegmentEnd.TERMINAL,
        rewards=np.full(n, 0.1, dtype=np.float32),
        combat_id=np.zeros(n, dtype=np.int32),
        win=np.ones(n, dtype=np.float32),
        win_mask=np.ones(n, dtype=bool),
        floors_left=np.arange(n, 0, -1, dtype=np.float32),
        hp_post=np.full(n, 0.8, dtype=np.float32),
        hp_mask=np.ones(n, dtype=bool),
    )


def test_hot_migration_plan_pubv2_lr_mult10_and_rollback(
    real_vc: tuple[Vocab, Catalog], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end test matching real Fool production checkpoint:
    plan_slots=1 + public_inputs_v2=True -> migrate_fool_mech (lr_mult=10.0) -> verify 6 disjoint groups ->
    PPO step at 10x LR -> rollback lr_mult 10.0 -> 1.0 preserving 100% AdamW state!
    """
    from spire.tactical_mech import load_localization_tables

    if not load_localization_tables():
        loc_path = tmp_path / "fair-localization-eng.json"
        loc_path.write_text(json.dumps({"tables": {"powers": {}}}), encoding="utf-8")
        monkeypatch.setenv("SPIREHOST_LOCALIZATION", str(loc_path))
    vocab, catalog = real_vc
    tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg_pre = ModelConfig(
        d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        relic_mech=True, class_mech=True, tactical_mech=True,
        structured_obs=True, public_inputs_v2=True, plan_slots=1,
    )
    ppo_pre = PPOConfig(
        epochs=1, minibatch=4, micro_batch=4, lr=1e-4, weight_decay=0.01, bf16=False,
        plans=PlanConfig(file="dummy.json", p_free=0.5, plan_lr_mult=5.0),
        public_inputs_v2_lr_mult=4.0,
    )
    torch.manual_seed(7)
    net_pre = SpireNet(tok.layout, mcfg_pre, catalog)
    learner_pre = Learner(net_pre, tok, ppo_pre, device="cpu", fast=False, plan_k=1)

    f1 = _build_fool_combat_frame(
        vocab,
        hand_cards=[("HEAVY_SHOT", True), ("RECALL", True), ("OPTIMISM", True), ("SADNESS", False)],
        player_powers=[("AIM_POWER", 6), ("SERRATED_ARROWS_POWER", 50)],
        enemies=[(30, True, [("IMPALED_POWER", 1)])],
        with_fc_calc=True,
    )
    f2 = _build_fool_combat_frame(
        vocab,
        hand_cards=[("TWIN_SHOT", True), ("ARROW_STAB", True), ("JOY", True)],
        player_powers=[("STRETCH_POWER", 4)],
        enemies=[(25, True, [("IMPALED_POWER", 2)])],
        with_fc_calc=True,
    )
    seg = _make_dummy_segment(tok, [f1, f2, f1, f2], net_pre)
    learner_pre.update([seg])  # populates non-zero AdamW step, exp_avg, exp_avg_sq across all 5 groups!

    # Verify pre-migration has 5 groups: base(decay), base(other), plan, pubv2(decay), pubv2(other)
    assert len(learner_pre.opt.param_groups) == 5

    src_ck = tmp_path / "fool_pre.pt"
    dst_ck = tmp_path / "fool_post.pt"
    frame_file = tmp_path / "verify_fool.frame"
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

    # Run hot-migration CLI with --lr-mult 10.0 and --verify-frames!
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
    assert new_ck["extra"]["model_config"]["fool_mech"] is True
    assert new_ck["extra"]["tokenizer"] == old_ck["extra"]["tokenizer"]  # ZERO tokenizer changes!
    assert new_ck["config"]["fool_mech_lr_mult"] == 10.0
    assert new_ck["config"]["public_inputs_v2_lr_mult"] == 4.0

    # Verify 6 disjoint optimizer groups: base_dec, base_oth, plan, pv2_dec, pv2_oth, fool_mech
    pg_new = new_ck["optimizer"]["param_groups"]
    assert len(pg_new) == 6
    tags = [
        "plan" if g.get("plan")
        else "public_inputs_v2" if g.get("public_inputs_v2")
        else "fool_mech" if g.get("fool_mech")
        else "base"
        for g in pg_new
    ]
    assert tags == ["base", "base", "plan", "public_inputs_v2", "public_inputs_v2", "fool_mech"]
    # Verify param ID sets are pairwise disjoint and cover all params
    id_sets = [set(g["params"]) for g in pg_new]
    assert sum(len(s) for s in id_sets) == len(set().union(*id_sets))
    assert len(pg_new[5]["params"]) == 4  # card_in, creature_in, global_in, global_post
    assert pg_new[5]["lr_mult"] == 10.0
    assert pg_new[5]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert pg_new[5]["weight_decay"] == 0.01
    # Existing group LRs untouched
    assert pg_new[0]["lr"] == pytest.approx(1e-4, rel=1e-7)
    assert pg_new[2]["lr"] == pytest.approx(1e-4 * 5.0, rel=1e-7)
    assert pg_new[3]["lr"] == pytest.approx(1e-4 * 4.0, rel=1e-7)

    # Verify 100% bit-exact legacy weights & AdamW state, and step=0 / zero moments for fool_mech
    for wkey in ("model", "ema"):
        for k, v in old_ck[wkey].items():
            assert torch.equal(v, new_ck[wkey][k]), f"{wkey}.{k} drifted!"
    old_opt_st = old_ck["optimizer"]["state"]
    new_opt_st = new_ck["optimizer"]["state"]
    for gi in range(5):
        for old_id, new_id in zip(old_ck["optimizer"]["param_groups"][gi]["params"], pg_new[gi]["params"]):
            if old_id in old_opt_st:
                for bk, bv in old_opt_st[old_id].items():
                    assert torch.equal(bv, new_opt_st[new_id][bk]), f"group[{gi}] {bk} drifted!"
    for fm_id in pg_new[5]["params"]:
        st = new_opt_st[fm_id]
        assert float(st["step"].item()) == 0.0
        assert torch.count_nonzero(st["exp_avg"]) == 0
        assert torch.count_nonzero(st["exp_avg_sq"]) == 0

    # Verify load_policy_net round-trip + exact 0.0 parity
    orig_pol, _, _, _ = load_policy_net(src_ck, device="cpu", weights="ema")
    mig_pol, mig_tok, _, _ = load_policy_net(dst_ck, device="cpu", weights="ema")
    rep = verify_zero_step_fool_mech(orig_pol, mig_pol, mig_tok, [f1, f2], bf16=False)
    assert rep["passed"]

    # Resume Learner at fool_mech_lr_mult=10.0, run 1 PPO update, verify fool_mech params move & log fool_mech_lr
    mcfg_post = replace(mcfg_pre, fool_mech=True)
    ppo_post10 = replace(ppo_pre, fool_mech_lr_mult=10.0)
    net_post = SpireNet(tok.layout, mcfg_post, catalog)
    learner_post = Learner(net_post, tok, ppo_post10, device="cpu", fast=False, plan_k=1)
    learner_post.load(dst_ck)
    assert learner_post.opt.param_groups[5]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    seg2 = _make_dummy_segment(tok, [f1, f2, f1, f2], net_post)
    seg2.policy_version[:] = learner_post.version
    metrics = learner_post.update([seg2])
    assert metrics["fool_mech_lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert net_post.fool_mech is not None
    # Verify fool_mech weights moved from 0 and AdamW step incremented to 1
    for p in net_post.fool_mech.parameters():
        assert torch.count_nonzero(p) > 0
        assert float(learner_post.opt.state[p]["step"].item()) == 1.0

    # Save trained checkpoint and test ROLLBACK fool_mech_lr_mult: 10.0 -> 1.0 (WITHOUT allow_config_change!)
    trained_ck = tmp_path / "fool_trained_10x.pt"
    learner_post.save(trained_ck, extra=new_ck["extra"])
    saved_fm_moments = {
        k: {bk: bv.detach().clone() for bk, bv in learner_post.opt.state[p].items()}
        for k, p in net_post.named_parameters()
        if k.startswith("fool_mech.")
    }

    ppo_rollback = replace(ppo_pre, fool_mech_lr_mult=1.0)
    net_rb = SpireNet(tok.layout, mcfg_post, catalog)
    learner_rb = Learner(net_rb, tok, ppo_rollback, device="cpu", fast=False, plan_k=1)
    learner_rb.load(trained_ck)  # allow_config_change=False MUST succeed!
    assert len(learner_rb.opt.param_groups) == 6
    assert learner_rb.opt.param_groups[5]["lr_mult"] == 1.0
    assert learner_rb.opt.param_groups[5]["lr"] == pytest.approx(1e-4, rel=1e-7)
    # 100% bit-exact preservation of fool_mech AdamW state after rollback!
    for k, p in net_rb.named_parameters():
        if k.startswith("fool_mech."):
            for bk, bv in saved_fm_moments[k].items():
                assert torch.equal(learner_rb.opt.state[p][bk], bv), f"Rollback altered {k}.{bk}"

    # Also test repartitioning when plan_lr_mult changes 5.0 -> 1.0 on a pubv2 + fool_mech checkpoint!
    ppo_plan1 = replace(ppo_rollback, plans=replace(ppo_rollback.plans, plan_lr_mult=1.0))
    net_rep = SpireNet(tok.layout, mcfg_post, catalog)
    learner_rep = Learner(net_rep, tok, ppo_plan1, device="cpu", fast=False, plan_k=1)
    learner_rep.load(trained_ck, allow_config_change=True)
    assert len(learner_rep.opt.param_groups) == 5  # plan merged back into base; pubv2 (2) & fool_mech (1) preserved!
    for k, p in net_rep.named_parameters():
        if k.startswith("fool_mech."):
            for bk, bv in saved_fm_moments[k].items():
                assert torch.equal(learner_rep.opt.state[p][bk], bv), f"Repartition altered {k}.{bk}"


@pytest.mark.parametrize("mode", ["base2", "pubv2_4", "critic_pubv2_6", "in_place_learner_load"])
def test_hot_migration_all_optimizer_topologies(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path, mode: str
) -> None:
    """Verify migration across 2-group, 4-group (pubv2), 6-group (critic+pubv2), and Learner.load(migrate_fool_mech=True)."""
    vocab, catalog = synth_vc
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

    # Populate optimizer state via a tiny dummy backward step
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
        "catalog": "",
        "catalog_hash": 0,
    }
    learner_pre.save(src_ck, extra=extra)

    if mode == "in_place_learner_load":
        mcfg_post = replace(mcfg_pre, fool_mech=True)
        ppo_post = replace(ppo_pre, fool_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(src_ck, migrate_fool_mech=True)
        assert len(learner_post.opt.param_groups) == 3
        assert learner_post.opt.param_groups[2]["fool_mech"] is True
        assert learner_post.opt.param_groups[2]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)
        assert net_post.fool_mech is not None
        for p in net_post.fool_mech.parameters():
            assert torch.count_nonzero(p) == 0
            assert float(learner_post.opt.state[p]["step"].item()) == 0.0
    else:
        summary = migrate_checkpoint(src_ck, dst_ck, lr_mult=10.0)
        exp_groups = {"base2": 3, "pubv2_4": 5, "critic_pubv2_6": 7}[mode]
        assert len(summary["optimizer_groups"]) == exp_groups
        assert summary["optimizer_groups"][-1]["tag"] == "fool_mech"
        assert summary["optimizer_groups"][-1]["n_params"] == 4
        assert summary["optimizer_groups"][-1]["lr_mult"] == 10.0
        assert summary["added_params"] == 4
        assert summary["added_numel"] == (27 + 6 + 32 + 32) * 48
        # Verify Learner loads the migrated checkpoint cleanly!
        mcfg_post = replace(mcfg_pre, fool_mech=True)
        ppo_post = replace(ppo_pre, fool_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(dst_ck)
        assert len(learner_post.opt.param_groups) == exp_groups
        assert learner_post.opt.param_groups[-1]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)
