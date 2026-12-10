"""Unit & mocked end-to-end tests for ExIt Teacher p13.4 empty-search elimination,
adaptive danger thresholds, Boss-B raw-pwin fix, Stage-3 confirmation, and Fair Macro ExIt."""
from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

import spire.exit_teacher as et
from spire.exit_buffer import ExitBuffer, ExitRecord, save_exit_shard
from spire.exit_teacher import (
    MACRO_ELIGIBLE_KINDS,
    ExitTeacherConfig,
    OnlinePwinCalibrator,
    Player,
    TeacherCtx,
    _is_final_boss_win_obs,
    _macro_step_cap,
    _predict_pwin,
    _score_macro_horizon_frame,
    action_entropy,
    combat_turn_threat,
    compute_adaptive_cfg,
    format_worker_summary,
    is_macro_horizon_reached,
    paired_stats,
    parse_macro_kinds,
    passes_emission_filter,
    run_scout_episode,
    select_candidates,
    should_expand_s3,
    should_trigger_decision,
    should_trigger_fight,
    should_trigger_macro,
)
from spire.gamelog import GameLogger
from spire.gym import SeedStream
from spire.learner import Learner, PPOConfig
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import (
    CreatureCol,
    CreatureKind,
    EventFlag,
    G,
    Kind,
    Result,
    Table,
    TurnCol,
    TurnFlag,
    Verb,
)
from spire.synth import FrameGen, random_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog

P13V2_PY = Path(__file__).resolve().parents[1]
TINY = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)


def _mk_stub_frame(
    *,
    act: int = 0,
    bw: int = 0,
    in_combat: int = 0,
    floor: int = 10,
    is_obs: bool = True,
    hp: int = 60,
    max_hp: int = 75,
    hp_loss_now: int = 0,
    turn_flags: int = 0,
    has_turn_table: bool = True,
) -> Any:
    n_gvals = max(int(x) for x in G) + 1
    gv = np.zeros(n_gvals, dtype=np.int64)
    gv[G.ACT_INDEX] = act
    gv[G.BOSSES_WON] = bw
    gv[G.IN_COMBAT] = in_combat
    gv[G.TOTAL_FLOOR] = floor

    n_cr_cols = max(int(x) for x in CreatureCol) + 1
    creatures = np.zeros((1, n_cr_cols), dtype=np.int64)
    creatures[0, CreatureCol.KIND] = int(CreatureKind.PLAYER)
    creatures[0, CreatureCol.HP] = hp
    creatures[0, CreatureCol.MAX_HP] = max_hp

    n_turn_cols = max(int(x) for x in TurnCol) + 1
    if has_turn_table:
        turn = np.zeros((1, n_turn_cols), dtype=np.int64)
        turn[0, TurnCol.HP] = hp
        turn[0, TurnCol.HP_LOSS_NOW] = hp_loss_now
        turn[0, TurnCol.FLAGS] = turn_flags
    else:
        turn = None

    tables = {Table.CREATURES: creatures}
    return SimpleNamespace(is_obs=is_obs, gvals=gv, table=lambda t: tables[t], turn=turn)


def test_empty_search_elimination_preserves_blindspots() -> None:
    """Confident/hopeless pre-filters cut empty forks while preserving ALL p<0.001 blind-spot paths."""
    cfg = ExitTeacherConfig(
        skip_pwin=0.90,
        min_door_pwin=0.06,
        min_pwin=0.06,
        max_top1_prob=0.92,
        min_entropy=0.25,
        max_combat_decs_ep=40,
        skip_non_boss3_end_turn=True,
    )

    # 1. min_door_pwin skips hopeless non-Boss-3 fights, keeps Boss-3 down to 0.5 * min_door_pwin
    assert should_trigger_fight(1, "Elite", 0.04, cfg) == (False, "skip_low_door_pwin")
    assert should_trigger_fight(1, "Boss", 0.05, cfg) == (False, "skip_low_door_pwin")
    assert should_trigger_fight(1, "Elite", 0.20, cfg)[0] is True
    assert should_trigger_fight(2, "Boss", 0.02, cfg) == (False, "skip_low_door_pwin")
    assert should_trigger_fight(2, "Boss", 0.04, cfg) == (True, "boss3")

    base_kw = dict(
        cur_pwin=0.55,
        greedy_gp=0.97,
        is_turn_start=True,
        is_card_select=False,
        has_potion=True,
        has_end_turn=True,
        greedy_is_end=False,
        turn_decs_searched=0,
        fight_decs_searched=0,
        checked_card_select_turn=False,
        checked_potion_turn=False,
        checked_end_turn_turn=False,
        cfg=cfg,
        ep_combat_decs=0,
        entropy=0.14,
        is_threatened=False,
    )

    # 2. Hopeless turn skipped (< 0.06 without potion, < 0.03 with potion)
    assert should_trigger_decision(is_boss3=False, **{**base_kw, "cur_pwin": 0.04, "has_potion": False}) == (
        False,
        "skip_low_pwin",
    )
    assert should_trigger_decision(
        is_boss3=False, **{**base_kw, "cur_pwin": 0.04, "has_potion": True, "is_threatened": True}
    )[0] is True
    assert should_trigger_decision(
        is_boss3=False, **{**base_kw, "cur_pwin": 0.02, "has_potion": True, "is_threatened": True}
    ) == (False, "skip_low_pwin")

    # 3. Routine confident non-Boss-3 turn is fast-skipped BEFORE FORK
    assert should_trigger_decision(is_boss3=False, **base_kw) == (False, "skip_conf")

    # 4. Comfortable confident Boss-3 turn (>= boss3_risk_pwin=0.85, < skip_pwin=0.90) is fast-skipped
    assert should_trigger_decision(is_boss3=True, **{**base_kw, "cur_pwin": 0.88}) == (False, "skip_conf")

    # 5. BLIND-SPOT PROTECTION: Contested Boss-3 (< boss3_risk_pwin) keeps turn_start, end_turn_check, potion_check!
    assert should_trigger_decision(is_boss3=True, **{**base_kw, "cur_pwin": 0.65}) == (True, "turn_start")
    assert should_trigger_decision(
        is_boss3=True,
        **{**base_kw, "cur_pwin": 0.65, "is_turn_start": False, "has_potion": False},
    ) == (True, "end_turn_check")
    assert should_trigger_decision(
        is_boss3=True,
        **{**base_kw, "cur_pwin": 0.65, "is_turn_start": False, "has_potion": True},
    ) == (True, "potion_check")

    # 6. BLIND-SPOT PROTECTION: CARD_SELECT ALWAYS triggers even at greedy_gp=0.99 & even when is_turn_start=True!
    assert should_trigger_decision(
        is_boss3=False, **{**base_kw, "is_turn_start": True, "is_card_select": True, "greedy_gp": 0.99}
    ) == (True, "card_select")
    assert should_trigger_decision(
        is_boss3=True, **{**base_kw, "cur_pwin": 0.88, "is_turn_start": True, "is_card_select": True, "greedy_gp": 0.99}
    ) == (True, "card_select")

    # 7. BLIND-SPOT PROTECTION: Threatened non-Boss-3 turn (lethal / heavy hit / low HP) STILL triggers!
    assert should_trigger_decision(is_boss3=False, **{**base_kw, "is_threatened": True}) == (True, "turn_start")
    assert should_trigger_decision(
        is_boss3=False, **{**base_kw, "is_turn_start": False, "is_threatened": True, "has_potion": True}
    ) == (True, "potion_check")

    # 8. skip_non_boss3_end_turn suppresses mid-turn END_TURN checks on non-Boss-3 even when uncertain
    assert should_trigger_decision(
        is_boss3=False,
        **{
            **base_kw,
            "is_turn_start": False,
            "has_potion": False,
            "greedy_gp": 0.88,  # >= other_uncertain (0.85), < max_top1_prob (0.92)
            "entropy": 0.40,
        },
    ) == (False, "")

    # 9. Hard per-episode combat cap
    assert should_trigger_decision(is_boss3=True, **{**base_kw, "ep_combat_decs": 40}) == (False, "ep_cap")


def test_combat_turn_threat_and_entropy() -> None:
    """Verify public-info threat detector & Shannon entropy helper."""
    # Healthy turn, 0 unblocked incoming -> not threatened
    t_ok, hf_ok = combat_turn_threat(_mk_stub_frame(hp=65, max_hp=75, hp_loss_now=0))
    assert (t_ok, round(hf_ok, 3)) == (False, round(65 / 75, 3))

    # Lethal flag -> threatened
    t_leth, _ = combat_turn_threat(_mk_stub_frame(hp=65, max_hp=75, hp_loss_now=0, turn_flags=int(TurnFlag.LETHAL_NOW)))
    assert t_leth is True

    # Heavy unblocked damage (>= 25% of HP) -> threatened
    t_hvy, _ = combat_turn_threat(_mk_stub_frame(hp=60, max_hp=75, hp_loss_now=16))
    assert t_hvy is True

    # Small chip damage (< 25% of HP) -> not threatened
    t_chip, _ = combat_turn_threat(_mk_stub_frame(hp=60, max_hp=75, hp_loss_now=6))
    assert t_chip is False

    # Low HP (< 45%) even without Table.TURN -> threatened
    t_low, hf_low = combat_turn_threat(_mk_stub_frame(hp=25, max_hp=75, has_turn_table=False))
    assert t_low is True and hf_low < 0.45

    # Entropy bounds
    assert action_entropy([{"group_prob": 1.0}]) == pytest.approx(0.0)
    assert action_entropy([{"group_prob": 0.5}, {"group_prob": 0.5}]) == pytest.approx(math.log(2.0))
    assert action_entropy([{"group_prob": 0.95}, {"group_prob": 0.05}]) < 0.25


def test_adaptive_danger_tracks_win_rate() -> None:
    """Adaptive danger prevents 54%-WR FOOL explosion and scales smoothly up to 87%-WR SILENT."""
    base_off = ExitTeacherConfig(danger_pwin=0.95, skip_pwin=0.90)
    assert compute_adaptive_cfg(base_off, 0.54) is base_off

    base_on = ExitTeacherConfig(adaptive_danger=True, danger_pwin=0.95, skip_pwin=0.90, min_door_pwin=0.06)
    assert compute_adaptive_cfg(base_on, None) is base_on

    # 54% FOOL: tight contested band [0.06, 0.64], skip at 0.78 (no 200-dec/game runaway!)
    fool = compute_adaptive_cfg(base_on, 0.54)
    assert fool.skip_pwin == pytest.approx(0.78)
    assert fool.danger_pwin == pytest.approx(0.64)
    assert fool.act1_danger_pwin == pytest.approx(0.50)
    assert fool.boss3_risk_pwin == pytest.approx(0.73)
    assert fool.macro_card_pwin == pytest.approx(0.64)
    assert fool.macro_shop_pwin == pytest.approx(0.64)

    # 84% DEFECT / 87% SILENT: scales up smoothly, capped by base.skip_pwin
    defect = compute_adaptive_cfg(base_on, 0.84)
    silent = compute_adaptive_cfg(base_on, 0.87)
    assert defect.skip_pwin == pytest.approx(0.90)
    assert defect.danger_pwin == pytest.approx(0.86)
    assert silent.skip_pwin == pytest.approx(0.90)
    assert silent.danger_pwin == pytest.approx(0.86)
    assert silent.danger_pwin > fool.danger_pwin + 0.15


def test_boss_b_calibrator_fix_and_final_boss_win_obs() -> None:
    """Boss-B / post-Boss-A frames MUST use sharp raw pwin (never Act-3 hallway calibrator),
    and A10 _is_final_boss_win_obs MUST require bosses_won >= 4 (never false-win at floor 49 bw=3)."""
    cal = OnlinePwinCalibrator(window=100, min_samples=10, l2=1.0)
    for i in range(40):
        cal.observe(2, -0.2 + 0.01 * i, True if i >= 4 else False)
    assert cal.predict(2, 0.0) > 0.75

    vh = {"pwin": 0.50, "pwin_logit": 0.0, "value": 0.48}
    # Act-3 pre-Boss-B (bw=2) uses calibrated pwin
    assert _predict_pwin(2, 2, 10, vh, cal) > 0.75
    # Act-3 Boss-B / post-Boss-A (bw=3, A10) uses RAW pwin (no over-compression!)
    assert _predict_pwin(2, 3, 10, vh, cal) == pytest.approx(0.50)
    # Macro v2 (not just v3!) also uses raw pwin on Boss-B frames
    cfg_v2 = ExitTeacherConfig(enable_macro=True)
    fr_post_ba = _mk_stub_frame(act=2, bw=3, in_combat=0, floor=48)
    assert _score_macro_horizon_frame(fr_post_ba, vh, start_act=2, ascension=10, cfg=cfg_v2, calibrator=cal) == pytest.approx(0.50)

    # _is_final_boss_win_obs on A10 vs A9
    assert _is_final_boss_win_obs(_mk_stub_frame(act=2, bw=3, in_combat=0, floor=49), ascension=10) is False
    assert _is_final_boss_win_obs(_mk_stub_frame(act=2, bw=4, in_combat=0, floor=49), ascension=10) is True
    assert _is_final_boss_win_obs(_mk_stub_frame(act=2, bw=3, in_combat=0, floor=49), ascension=9) is True


def test_stage3_confirmation_and_candidate_slot_reservation() -> None:
    """Stage-3 borderline confirmation recovers A3-BB +2/-0 binary rescues (t=1.483 -> 2.14);
    reserve_end_turn=False frees Slot 3 on non-Boss-3 fights for a 2nd alternative card."""
    # Exact binary 0/1 A3-BB scenario: greedy wins 10/12, alt wins 12/12 (+2/-0 = +16.7pp)
    base_12 = [0.0, 1.0, 1.0, 1.0] + [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    alt_12 = [1.0] * 12
    d12, _, t12 = paired_stats(alt_12, base_12)
    d_s2, _, _ = paired_stats(alt_12[4:], base_12[4:])
    assert d12 == pytest.approx(2.0 / 12.0) and 1.45 < t12 < 1.55

    cfg_no_s3 = ExitTeacherConfig(m3=0)
    cfg_s3 = ExitTeacherConfig(m3=12, s3_t_lo=1.15)
    assert passes_emission_filter(is_boss3=True, gain_all=d12, t_all=t12, gain_s2=d_s2, dv_after=d12, cfg=cfg_s3) is False
    assert should_expand_s3(is_boss3=True, gain_all=d12, t_all=t12, gain_s2=d_s2, dv_after=d12, cfg=cfg_no_s3) is False
    assert should_expand_s3(is_boss3=True, gain_all=d12, t_all=t12, gain_s2=d_s2, dv_after=d12, cfg=cfg_s3) is True

    # Stage 3 confirms with +2/-0 more -> +4/-0 on M=24 -> t=2.14 >= 1.8 -> PASSES!
    base_24 = base_12 + [0.0, 0.0] + [1.0] * 10
    alt_24 = [1.0] * 24
    d24, _, t24 = paired_stats(alt_24, base_24)
    d_fresh, _, _ = paired_stats(alt_24[4:], base_24[4:])
    assert t24 > 2.0
    assert passes_emission_filter(is_boss3=True, gain_all=d24, t_all=t24, gain_s2=d_fresh, dv_after=d24, cfg=cfg_s3) is True

    # Does NOT expand on noise (t < s3_t_lo) or negative dv
    assert should_expand_s3(is_boss3=True, gain_all=0.05, t_all=0.90, gain_s2=0.04, dv_after=0.05, cfg=cfg_s3) is False
    assert should_expand_s3(is_boss3=True, gain_all=0.10, t_all=1.50, gain_s2=0.08, dv_after=-0.01, cfg=cfg_s3) is False
    # Macro Stage-3 expansion
    cfg_ms3 = ExitTeacherConfig(enable_macro=True, macro_m3=8)
    assert should_expand_s3(
        is_boss3=False, gain_all=0.06, t_all=1.55, gain_s2=0.04, dv_after=0.02, cfg=cfg_ms3, is_macro=True
    ) is True
    assert should_expand_s3(
        is_boss3=False, gain_all=0.06, t_all=1.55, gain_s2=0.04, dv_after=-0.01, cfg=cfg_ms3, is_macro=True
    ) is False

    # Candidate slot reservation: default reserves END_TURN; reserve_end_turn=False promotes 2nd alt card
    reps = [
        {"row": 0, "verb": Verb.PLAY_CARD, "verb_name": "PLAY_CARD", "prob": 0.60, "group_prob": 0.60, "logit": 2.0, "is_greedy": True},
        {"row": 1, "verb": Verb.PLAY_CARD, "verb_name": "PLAY_CARD", "prob": 0.25, "group_prob": 0.25, "logit": 1.1, "is_greedy": False},
        {"row": 2, "verb": Verb.PLAY_CARD, "verb_name": "PLAY_CARD", "prob": 0.14, "group_prob": 0.14, "logit": 0.5, "is_greedy": False},
        {"row": 3, "verb": Verb.END_TURN, "verb_name": "END_TURN", "prob": 1e-6, "group_prob": 1e-6, "logit": -11.0, "is_greedy": False},
        {"row": 4, "verb": Verb.USE_POTION, "verb_name": "USE_POTION", "prob": 1e-7, "group_prob": 1e-7, "logit": -13.0, "is_greedy": False},
    ]
    assert [c["row"] for c in select_candidates(reps, max_k=4)] == [0, 1, 3, 4]
    assert [c["row"] for c in select_candidates(reps, max_k=4, reserve_end_turn=False)] == [0, 1, 2, 4]


def test_macro_kinds_fair_play_and_horizon_modes() -> None:
    """Verify --macro-kinds fair-play bans, macro_min_pwin, and all 4 macro_horizon_modes."""
    kinds, has_map = parse_macro_kinds("card_reward, SHOP , rest, bundle")
    assert kinds == frozenset({int(Kind.CARD_REWARD), int(Kind.SHOP), int(Kind.REST), int(Kind.BUNDLE)})
    assert has_map is False

    kinds_map, has_map2 = parse_macro_kinds("CARD_REWARD,MAP")
    assert int(Kind.MAP) in kinds_map and has_map2 is True

    # STRICT FAIR-PLAY BANS (CRYSTAL, REWARD, TREASURE, EVENT)
    for bad in ("CRYSTAL", "REWARD", "TREASURE", "EVENT", "CARD_REWARD,CRYSTAL", "CARD_REWARD,EVENT", "COMBAT", "", "BOGUS"):
        with pytest.raises(ValueError):
            parse_macro_kinds(bad)

    # Double fair-play defense even if manually constructed
    cfg_bad = ExitTeacherConfig(
        enable_macro=True,
        macro_kinds=frozenset({int(Kind.CRYSTAL), int(Kind.REWARD), int(Kind.TREASURE), int(Kind.EVENT)}),
    )
    for k in (Kind.CRYSTAL, Kind.REWARD, Kind.TREASURE, Kind.EVENT):
        assert should_trigger_macro(
            kind=k, kind_sub=0, room_name="Event", event_flags=int(EventFlag.ANCIENT), gold=300,
            n_unique=4, greedy_gp=0.30, cur_pwin=0.50, macro_decs_episode=0, shop_decs_visit=0, cfg=cfg_bad,
        ) == (False, "")

    # Kind filtering + macro_min_pwin
    cfg_sub = ExitTeacherConfig(enable_macro=True, macro_kinds=kinds, macro_min_pwin=0.08)
    assert should_trigger_macro(
        kind=Kind.CARD_REWARD, kind_sub=0, room_name="Boss", event_flags=0, gold=100,
        n_unique=4, greedy_gp=0.50, cur_pwin=0.05, macro_decs_episode=0, shop_decs_visit=0, cfg=cfg_sub,
    ) == (False, "")
    assert should_trigger_macro(
        kind=Kind.CARD_REWARD, kind_sub=0, room_name="Boss", event_flags=0, gold=100,
        n_unique=4, greedy_gp=0.50, cur_pwin=0.50, macro_decs_episode=0, shop_decs_visit=0, cfg=cfg_sub,
    ) == (True, "card_reward_boss")
    assert should_trigger_macro(
        kind=Kind.TREASURE, kind_sub=0, room_name="Treasure", event_flags=0, gold=100,
        n_unique=2, greedy_gp=0.40, cur_pwin=0.50, macro_decs_episode=0, shop_decs_visit=0, cfg=cfg_sub,
    ) == (False, "")

    # Horizon modes & step caps
    cfg_fl = ExitTeacherConfig(enable_macro=True, macro_horizon_mode="floors")
    cfg_a3t = ExitTeacherConfig(enable_macro=True, macro_horizon_mode="act3_terminal")
    cfg_a3b = ExitTeacherConfig(enable_macro=True, macro_horizon_mode="act3_boss_b")
    cfg_ab = ExitTeacherConfig(enable_macro=True, macro_horizon_mode="act_boss")
    assert _macro_step_cap(cfg_fl) == 1440
    assert _macro_step_cap(cfg_a3t) == 2500 and _macro_step_cap(cfg_a3b) == 2500 and _macro_step_cap(cfg_ab) == 2500

    # Act-3 floor 40 non-combat after +4 floors: floors stops, act3_terminal & act3_boss_b keep rolling!
    fr_a3_f44 = _mk_stub_frame(act=2, bw=2, in_combat=0, floor=44)
    fr_a3_bb = _mk_stub_frame(act=2, bw=3, in_combat=1, floor=49)
    fr_a1_f9 = _mk_stub_frame(act=0, bw=0, in_combat=0, floor=9)
    fr_a2_f17 = _mk_stub_frame(act=1, bw=1, in_combat=0, floor=17)
    assert is_macro_horizon_reached(fr_a3_f44, start_act=2, start_floor=40, steps=20, cfg=cfg_fl, ascension=10) is True
    assert is_macro_horizon_reached(fr_a3_f44, start_act=2, start_floor=40, steps=20, cfg=cfg_a3t, ascension=10) is False
    assert is_macro_horizon_reached(fr_a3_bb, start_act=2, start_floor=40, steps=80, cfg=cfg_a3t, ascension=10) is False
    assert is_macro_horizon_reached(fr_a3_f44, start_act=2, start_floor=40, steps=20, cfg=cfg_a3b, ascension=10) is False
    assert is_macro_horizon_reached(fr_a3_bb, start_act=2, start_floor=40, steps=80, cfg=cfg_a3b, ascension=10) is True
    # Acts 1-2 under act3_terminal/act3_boss_b use fast +4-floor horizon; act_boss rolls to next Act!
    assert is_macro_horizon_reached(fr_a1_f9, start_act=0, start_floor=5, steps=20, cfg=cfg_a3t, ascension=10) is True
    assert is_macro_horizon_reached(fr_a1_f9, start_act=0, start_floor=5, steps=20, cfg=cfg_ab, ascension=10) is False
    assert is_macro_horizon_reached(fr_a2_f17, start_act=0, start_floor=5, steps=80, cfg=cfg_ab, ascension=10) is True


def test_end_to_end_run_scout_episode_combat_s3_and_macro_shard_roundtrip(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mocked end-to-end run_scout_episode:
      1. Fast-skips a confident routine Act-2 Elite turn (0 forks, skip_conf >= 1).
      2. Runs Combat Stage 1 -> Stage 2 (+2/-0) -> Stage 3 (+2/-0) on A3-BB and emits a combat ExitRecord.
      3. Runs Fair Macro ExIt on CARD_REWARD, SHOP, REST, and MAP, emitting Macro ExitRecords.
      4. Serializes mixed Combat + Macro shard -> ExitBuffer -> Learner._exit_step with zero errors.
    """
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=5), vocab)
    net = SpireNet(tok.layout, TINY, catalog)
    room_names = tuple(vocab["enum:RoomType"].entries)
    elite_rid = room_names.index("Elite")
    boss_rid = room_names.index("Boss")

    gen = FrameGen(vocab)
    rng = np.random.default_rng(1234)

    def _gen_kind(kind: Kind, *, act: int, floor: int, in_combat: int, rid: int, bw: int, rnd: int = 1, min_act: int = 3) -> Any:
        from spire.schema import GLOBAL_OFFSET, N_COLS, WORD, SeatCol

        for _ in range(200):
            buf = bytearray(random_frame(gen, rng, kind, n_seats=1))
            fr0 = parse_frame(buf)
            if fr0.n_actions >= min_act:
                w = np.frombuffer(buf, dtype="<i4")
                g_off = GLOBAL_OFFSET // WORD
                w[g_off + int(G.ACT_INDEX)] = act
                w[g_off + int(G.TOTAL_FLOOR)] = floor
                w[g_off + int(G.IN_COMBAT)] = in_combat
                w[g_off + int(G.ROOM_TYPE)] = rid
                w[g_off + int(G.BOSSES_WON)] = bw
                w[g_off + int(G.COMBATS_WON)] = floor
                w[g_off + int(G.COMBAT_ROUND)] = rnd
                if kind == Kind.SHOP and fr0.rows[Table.SEATS] > 0:
                    s_off = fr0.offsets[Table.SEATS]
                    w[s_off + int(SeatCol.GOLD)] = 200
                if in_combat and fr0.rows[Table.CREATURES] > 0:
                    c_off = fr0.offsets[Table.CREATURES]
                    c_cols = N_COLS[Table.CREATURES]
                    for r_i in range(fr0.rows[Table.CREATURES]):
                        base = c_off + r_i * c_cols
                        if int(w[base + int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER):
                            w[base + int(CreatureCol.HP)] = 65
                            w[base + int(CreatureCol.MAX_HP)] = 75
                return parse_frame(bytes(buf))
        raise AssertionError(f"failed to generate {kind.name}")

    # Episode timeline:
    # 0: Act-2 Elite confident routine turn (should be fast-skipped by max_top1_prob=0.92!)
    # 1: Act-2 CARD_REWARD (macro emits!)
    # 2: Act-2 SHOP (macro emits!)
    # 3: Act-2 REST (macro emits!)
    # 4: Act-2 MAP (macro emits when MAP in macro_kinds!)
    # 5: Act-3 Boss-B turn (triggers S1 -> S2 -> S3 borderline confirmation and emits!)
    # 6: TERMINAL WIN
    from spire.synth import RunCtx

    f_elite = _gen_kind(Kind.COMBAT, act=1, floor=20, in_combat=1, rid=elite_rid, bw=1, rnd=1, min_act=4)
    f_cr = _gen_kind(Kind.CARD_REWARD, act=1, floor=21, in_combat=0, rid=elite_rid, bw=1, min_act=3)
    f_shop = _gen_kind(Kind.SHOP, act=1, floor=22, in_combat=0, rid=elite_rid, bw=1, min_act=3)
    f_rest = _gen_kind(Kind.REST, act=1, floor=23, in_combat=0, rid=elite_rid, bw=1, min_act=2)
    f_map = _gen_kind(Kind.MAP, act=1, floor=24, in_combat=0, rid=elite_rid, bw=1, min_act=2)
    f_boss3 = _gen_kind(Kind.COMBAT, act=2, floor=49, in_combat=1, rid=boss_rid, bw=3, rnd=1, min_act=4)
    t_ctx = RunCtx(
        characters=(gen.characters[0],),
        ascension=10,
        act_index=2,
        total_floor=49,
        bosses_won=4,
        step_id=6,
        hp=[65],
        max_hp=[75],
        gold=[100],
    )
    f_term = parse_frame(gen.terminal(rng, t_ctx, Result.WIN))

    timeline = [f_elite, f_cr, f_shop, f_rest, f_map, f_boss3, f_term]

    class _MockHost:
        def __init__(self) -> None:
            self.idx = 0
            self.chosen: list[int] = []

        def reset_with(self, _cmd: Any) -> Any:
            self.idx = 0
            return timeline[0]

        def step(self, action_row: int) -> Any:
            self.chosen.append(action_row)
            self.idx += 1
            return timeline[self.idx]

    gl = GameLogger(vocab, tmp_path / ".gl", {})
    ctx = TeacherCtx(
        tok=tok,
        net=net,
        policy=None,  # type: ignore[arg-type]
        gl=gl,
        spec=None,
        flags=0,
        removal=None,
        vocab_hash=int(vocab.hash),
        catalog_hash=int(catalog.hash),
        version=50,
        room_names=room_names,
        device=torch.device("cpu"),
    )

    def _fake_eval_heads_one(_ctx: Any, fr: Any, _pl: Any) -> dict[str, float]:
        return {"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55}

    def _fake_decide_with_heads(_ctx: Any, items: list[tuple[Any, Any]]) -> tuple[list[int], list[np.ndarray], list[Any], list[dict[str, float]]]:
        frames = [f for f, _ in items]
        enc = tok.encode_batch(frames, sort=True)
        order = list(range(len(frames))) if enc.order is None else enc.order.tolist()
        raw_samples = enc.samples()
        samples = [None] * len(frames)
        for j, i in enumerate(order):
            fr, pl = items[i]
            if pl.history is not None:
                enc.history[j] = pl.history.observe(fr)
            pl.cycle.observe(fr, raw_samples[j])
            samples[i] = raw_samples[j]
        acts, scores, heads = [], [], []
        for i, fr in enumerate(frames):
            na = fr.n_actions
            sc = np.full(na, -2.0, dtype=np.float64)
            if fr is f_elite:
                # Overwhelmingly confident (p_top1 > 0.98) -> must be fast-skipped!
                sc[0] = 6.0
                sc[1:] = 0.0
            else:
                # Uncertain policy (greedy row 0 ~0.50, alt row 1 ~0.35)
                sc[0] = 1.0
                sc[1] = 0.6
                for k in range(2, na):
                    sc[k] = -1.0
            acts.append(0)
            scores.append(sc)
            heads.append({"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55})
        return acts, scores, samples, heads

    combat_calls: list[tuple[int, list[int], int]] = []

    def _fake_eval_combat(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> dict[int, list[dict[str, float]]]:
        combat_calls.append((int(fr.gvals[G.TOTAL_FLOOR]), list(cand_rows), len(seeds)))
        n = len(seeds)
        g_row = cand_rows[0]
        win_row = cand_rows[1]
        out: dict[int, list[dict[str, float]]] = {}
        for r in cand_rows:
            if r == g_row:
                # S1 (4): 1 loss; S2 (8): 1 loss -> total +2/-0 on 12 (t=1.483 -> triggers S3!); S3 (12): 2 losses -> +4/-0 on 24 (t=2.14!)
                losses = 1 if n <= 8 else 2
                vals = [0.0] * losses + [1.0] * (n - losses)
            elif r == win_row:
                vals = [1.0] * n
            else:
                vals = [0.0] * n
            out[r] = [{"cand_row": r, "w": w, "score": vals[w], "v_after": vals[w]} for w in range(n)]
        return out

    macro_calls: list[tuple[int, list[int], int]] = []

    def _fake_eval_macro(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> dict[int, list[dict[str, float]]]:
        macro_calls.append((int(fr.kind), list(cand_rows), len(seeds)))
        n = len(seeds)
        g_row = cand_rows[0]
        win_row = cand_rows[1]
        out: dict[int, list[dict[str, float]]] = {}
        for r in cand_rows:
            if r == g_row:
                out[r] = [{"cand_row": r, "w": w, "score": 0.50 + 0.01 * (w % 2), "v_after": 0.45} for w in range(n)]
            elif r == win_row:
                out[r] = [{"cand_row": r, "w": w, "score": 0.65 + 0.01 * (w % 2), "v_after": 0.60} for w in range(n)]
            else:
                out[r] = [{"cand_row": r, "w": w, "score": 0.48, "v_after": 0.42} for w in range(n)]
        return out

    # Ensure unique canonical signatures per action row on synthetic frames so len(reps) == n_actions
    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "eval_heads_one", _fake_eval_heads_one)
    monkeypatch.setattr(et, "decide_with_heads", _fake_decide_with_heads)
    monkeypatch.setattr(et, "eval_candidates_on_seeds", _fake_eval_combat)
    monkeypatch.setattr(et, "eval_macro_candidates_on_seeds", _fake_eval_macro)
    monkeypatch.setattr(et, "combat_turn_threat", lambda _f: (False, 0.87))

    mkinds, map_on = parse_macro_kinds("CARD_REWARD,SHOP,REST,MAP")
    cfg = ExitTeacherConfig(
        m1=4,
        m2=8,
        m3=12,
        max_top1_prob=0.92,
        skip_non_boss3_end_turn=True,
        enable_macro=True,
        macro_kinds=mkinds,
        macro_enable_map=map_on,
        macro_m1=4,
        macro_m2=4,
        macro_horizon_mode="act3_terminal",
    )
    recs, stats = run_scout_episode(
        ctx,
        _MockHost(),  # type: ignore[arg-type]
        "SILENT",
        10,
        "MOCKSEED0001",
        SeedStream(777),
        cfg,
        listener=None,
        sock_path="",
        tag_box=[0],
        pids=[],
        calibrator=None,
    )

    # 1. Confident Act-2 Elite turn was skipped with ZERO forks!
    assert stats["skip_conf"] >= 1
    assert all(fl == 49 for fl, _, _ in combat_calls), f"unexpected combat forks on skipped Elite: {combat_calls}"
    # 2. A3-BB ran S1 (4) -> S2 (8) -> S3 (12) and emitted 1 combat ExitRecord!
    assert [n for _, _, n in combat_calls] == [4, 8, 12]
    assert stats["searched_decs"] == 1 and stats["s2_decs"] == 1 and stats["s3_decs"] == 1
    # 3. All 4 macro screens (CARD_REWARD, SHOP, REST, MAP) emitted Macro ExitRecords!
    assert stats["macro_searched"] == 4 and stats["macro_emitted"] == 4
    stages = [r.stage for r in recs]
    assert stages == [
        "MACRO-A2-CARD_REWARD",
        "MACRO-A2-SHOP",
        "MACRO-A2-REST",
        "MACRO-A2-MAP",
        "A3-BB",
    ]
    assert stats["emitted"] == 5

    # 4. Atomic shard round-trip -> ExitBuffer -> Learner._exit_step
    edir = tmp_path / "shards"
    save_exit_shard(edir, "w_test", 1, recs, vocab_hash=vocab.hash, catalog_hash=catalog.hash)
    buf = ExitBuffer(edir, capacity=64, max_age_updates=500, expected_vocab_hash=vocab.hash)
    ing, ev, cor = buf.poll_and_evict(current_update=60)
    assert (ing, ev, cor, len(buf)) == (5, 0, 0, 5)

    ppo = PPOConfig(
        epochs=1,
        minibatch=64,
        micro_batch=32,
        lr=1e-3,
        seed=13,
        bf16=False,
        exit_coef=0.2,
        exit_dir=str(edir),
        exit_batch_size=5,
        exit_min_samples=4,
        exit_soft_beta=12.0,
        exit_precond=True,
        exit_apply_legal_mask=True,
    )
    lr = Learner(net, tok, ppo, device="cpu", fast=False)
    lr.updates = 60
    em = lr._exit_step(lr=1e-3)
    assert em["exit_buffer_n"] == 5
    assert em["exit_loss"] is not None and math.isfinite(em["exit_loss"])
    assert em["exit_step_kl"] is not None and em["exit_step_kl"] > 0.0


def test_cli_flags_and_fair_play_rejection() -> None:
    """CLI exposes all p13.4 flags and strictly rejects forbidden macro kinds (CRYSTAL / REWARD)."""
    env = dict(os.environ, PYTHONPATH=str(P13V2_PY))
    r = subprocess.run(
        [sys.executable, "-B", "-m", "spire.exit_teacher", "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    for flag in (
        "--boss3-only",
        "--min-act",
        "--skip-pwin",
        "--min-door-pwin",
        "--min-pwin",
        "--max-top1-prob",
        "--min-entropy",
        "--max-combat-decs-ep",
        "--skip-non-boss3-end-turn",
        "--no-reserve-end-turn-non-boss3",
        "--m3",
        "--adaptive-danger",
        "--init-wr",
        "--macro-kinds",
        "--macro-enable-map",
        "--macro-horizon-mode",
        "--macro-min-pwin",
        "--macro-m3",
    ):
        assert flag in r.stdout, f"missing CLI flag {flag}"

    for bad_kind in ("CRYSTAL", "REWARD", "EVENT", "TREASURE"):
        bad_r = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "spire.exit_teacher",
                "--run-dir",
                ".",
                "--host-config",
                "x.toml",
                "--removal-ratings",
                "r.json",
                "--no-shards",
                "--macro-kinds",
                bad_kind,
            ],
            capture_output=True,
            text=True,
            env=env,
        )
        assert bad_r.returncode != 0
        assert "FORBIDDEN" in bad_r.stderr


def test_macro_s3_diagnostics_and_calibrator_isolation(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Macro Stage-3 confirmation (macro_s3==1), s1_zero_var / s2_rej_t telemetry,
    and that A3-BB door logits NEVER pollute Act-3 hallway OnlinePwinCalibrator."""
    from spire.schema import GLOBAL_OFFSET, WORD
    from spire.synth import RunCtx

    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=9), vocab)
    net = SpireNet(tok.layout, TINY, catalog)
    room_names = tuple(vocab["enum:RoomType"].entries)
    boss_rid = room_names.index("Boss")
    gen = FrameGen(vocab)
    rng = np.random.default_rng(999)

    def _mk(kind: Kind, *, act: int, floor: int, in_combat: int, bw: int, rnd: int = 1) -> Any:
        for _ in range(200):
            buf = bytearray(random_frame(gen, rng, kind, n_seats=1))
            fr0 = parse_frame(buf)
            if fr0.n_actions >= 3:
                w = np.frombuffer(buf, dtype="<i4")
                g_off = GLOBAL_OFFSET // WORD
                w[g_off + int(G.ACT_INDEX)] = act
                w[g_off + int(G.TOTAL_FLOOR)] = floor
                w[g_off + int(G.IN_COMBAT)] = in_combat
                w[g_off + int(G.ROOM_TYPE)] = boss_rid
                w[g_off + int(G.BOSSES_WON)] = bw
                w[g_off + int(G.COMBATS_WON)] = floor
                w[g_off + int(G.COMBAT_ROUND)] = rnd
                return parse_frame(bytes(buf))
        raise AssertionError("frame gen failed")

    # Timeline:
    # 0: A3-BB round 1 -> all S1 scores tied 1.0 (s1_zero_var == 1, s2_decs == 0)
    # 1: A3-BB round 2 -> S1+S2 borderline +2/-0 (t=1.483) with m3=0 -> rejected by t (s2_rej_t == 1)
    # 2: Act-2 CARD_REWARD -> Macro S1+S2 borderline (t ~ 1.55) -> expands macro_m3=8 -> confirms & emits (macro_s3 == 1)!
    # 3: TERMINAL WIN
    f_bb1 = _mk(Kind.COMBAT, act=2, floor=49, in_combat=1, bw=3, rnd=1)
    f_bb2 = _mk(Kind.COMBAT, act=2, floor=49, in_combat=1, bw=3, rnd=2)
    f_cr = _mk(Kind.CARD_REWARD, act=1, floor=25, in_combat=0, bw=1)
    t_ctx = RunCtx(characters=(gen.characters[0],), ascension=10, act_index=2, total_floor=49, bosses_won=4, step_id=3, hp=[60], max_hp=[75], gold=[100])
    f_term = parse_frame(gen.terminal(rng, t_ctx, Result.WIN))
    timeline = [f_bb1, f_bb2, f_cr, f_term]

    class _MockHost:
        def __init__(self) -> None:
            self.idx = 0

        def reset_with(self, _cmd: Any) -> Any:
            self.idx = 0
            return timeline[0]

        def step(self, _a: int) -> Any:
            self.idx += 1
            return timeline[self.idx]

    gl = GameLogger(vocab, tmp_path / ".gl2", {})
    ctx = TeacherCtx(
        tok=tok, net=net, policy=None, gl=gl, spec=None, flags=0, removal=None,  # type: ignore[arg-type]
        vocab_hash=int(vocab.hash), catalog_hash=int(catalog.hash), version=77,
        room_names=room_names, device=torch.device("cpu"),
    )

    def _dec(_ctx: Any, items: list[tuple[Any, Any]]) -> Any:
        frames = [f for f, _ in items]
        enc = tok.encode_batch(frames, sort=True)
        order = list(range(len(frames))) if enc.order is None else enc.order.tolist()
        raw_s = enc.samples()
        samps = [None] * len(frames)
        for j, i in enumerate(order):
            fr, pl = items[i]
            pl.cycle.observe(fr, raw_s[j])
            samps[i] = raw_s[j]
        acts = [0] * len(frames)
        scs = [np.array([1.0, 0.7] + [-1.0] * (f.n_actions - 2), dtype=np.float64) for f in frames]
        heads = [{"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55} for _ in frames]
        return acts, scs, samps, heads

    def _eval_cmb(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> Any:
        n = len(seeds)
        if fr is f_bb1:
            return {r: [{"cand_row": r, "w": w, "score": 1.0, "v_after": 1.0} for w in range(n)] for r in cand_rows}
        # f_bb2: +1/4 in S1, +1/8 in S2 -> +2/-0 on 12 -> t=1.483 < 1.8 -> s2_rej_t == 1
        out = {}
        for r in cand_rows:
            if r == cand_rows[0]:
                vals = [0.0] + [1.0] * (n - 1)
            elif r == cand_rows[1]:
                vals = [1.0] * n
            else:
                vals = [0.0] * n
            out[r] = [{"cand_row": r, "w": w, "score": vals[w], "v_after": vals[w]} for w in range(n)]
        return out

    macro_stage_sizes: list[int] = []

    def _eval_mac(_ctx: Any, _host: Any, _fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> Any:
        n = len(seeds)
        macro_stage_sizes.append(n)
        out = {}
        for r in cand_rows:
            if r == cand_rows[0]:
                # Borderline S1+S2 (6+6): alt wins +0.20 on 2 worlds, ties on 10 -> d=0.033? Make d=0.06, t~1.55!
                # Use binary 0/1-like scores: 1 loss in S1(4), 1 loss in S2(6) -> +2/10 = 0.20, t=1.50 -> triggers S3(8) with 2 more losses -> +4/18, t=2.20!
                losses = 1 if n <= 6 else 2
                vals = [0.0] * losses + [1.0] * (n - losses)
            elif r == cand_rows[1]:
                vals = [1.0] * n
            else:
                vals = [0.0] * n
            out[r] = [{"cand_row": r, "w": w, "score": vals[w], "v_after": vals[w]} for w in range(n)]
        return out

    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "eval_heads_one", lambda _c, _f, _p: {"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55})
    monkeypatch.setattr(et, "decide_with_heads", _dec)
    monkeypatch.setattr(et, "eval_candidates_on_seeds", _eval_cmb)
    monkeypatch.setattr(et, "eval_macro_candidates_on_seeds", _eval_mac)

    cal = OnlinePwinCalibrator(window=50, min_samples=10)
    cfg = ExitTeacherConfig(m1=4, m2=8, m3=0, enable_macro=True, macro_m1=4, macro_m2=6, macro_m3=8)
    recs, stats = run_scout_episode(
        ctx, _MockHost(), "DEFECT", 10, "MOCKSEED0002", SeedStream(123), cfg,  # type: ignore[arg-type]
        listener=None, sock_path="", tag_box=[0], pids=[], calibrator=cal,
    )
    assert stats["s1_zero_var"] == 1
    assert stats["s2_decs"] == 1 and stats["s2_rej_t"] == 1
    assert stats["macro_searched"] == 1 and stats["macro_s2"] == 1 and stats["macro_s3"] == 1
    assert macro_stage_sizes == [4, 6, 8]
    assert stats["macro_emitted"] == 1 and len(recs) == 1 and recs[0].stage == "MACRO-A2-CARD_REWARD"
    # A3-BB door MUST NOT have been observed into Act-3 hallway calibrator bucket!
    assert 2 not in cal._data


def test_boss3_only_joint_double_boss_and_worker_hour_summary(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Directive ④: --boss3-only + --joint-double-boss skips Acts 1-2 & Act-3 non-boss fights with 0 forks,
    rolls A3-BA with joint_double_boss=True and A3-BB with joint_double_boss=False, and reports emitted_per_worker_h."""
    from spire.schema import GLOBAL_OFFSET, WORD
    from spire.synth import RunCtx

    # 1. Pure filter checks for boss3_only & min_act
    cfg_b3 = ExitTeacherConfig(boss3_only=True, danger_pwin=0.95, act1_danger_pwin=0.95, emergency_hallway=True)
    assert should_trigger_fight(0, "Boss", 0.20, cfg_b3) == (False, "")
    assert should_trigger_fight(1, "Boss", 0.20, cfg_b3) == (False, "")
    assert should_trigger_fight(1, "Elite", 0.20, cfg_b3) == (False, "")
    assert should_trigger_fight(2, "Elite", 0.20, cfg_b3) == (False, "")
    assert should_trigger_fight(2, "Monster", 0.10, cfg_b3) == (False, "")
    assert should_trigger_fight(2, "Boss", 0.50, cfg_b3) == (True, "boss3")

    cfg_act3 = ExitTeacherConfig(min_act=2, danger_pwin=0.90)
    assert should_trigger_fight(0, "Elite", 0.20, cfg_act3) == (False, "")
    assert should_trigger_fight(1, "Boss", 0.20, cfg_act3) == (False, "")
    assert should_trigger_fight(2, "Elite", 0.50, cfg_act3)[0] is True
    assert should_trigger_fight(2, "Boss", 0.50, cfg_act3) == (True, "boss3")

    # 2. Worker-hour summary math
    summ = format_worker_summary(
        worker_id="w0", games=30, b3a=27, cum_emitted=45, cum_macro_emitted=0, cum_searched=420, elapsed_s=1800.0, version=99
    )
    assert summ["event"] == "summary"
    assert summ["elapsed_h"] == pytest.approx(0.5)
    assert summ["emitted_per_worker_h"] == pytest.approx(90.0)
    assert summ["games_per_worker_h"] == pytest.approx(60.0)

    # 3. End-to-end run_scout_episode with boss3_only=True, joint_double_boss=True:
    #    - Act-1 Boss & Act-2 Elite: ZERO eval_heads_one and ZERO combat forks!
    #    - Act-3 Boss A (bw=2): called with joint_double_boss=True!
    #    - Act-3 Boss B (bw=3): called with joint_double_boss=False!
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=11), vocab)
    net = SpireNet(tok.layout, TINY, catalog)
    room_names = tuple(vocab["enum:RoomType"].entries)
    elite_rid = room_names.index("Elite")
    boss_rid = room_names.index("Boss")
    gen = FrameGen(vocab)
    rng = np.random.default_rng(2026)

    def _mk(*, act: int, floor: int, rid: int, bw: int) -> Any:
        for _ in range(200):
            buf = bytearray(random_frame(gen, rng, Kind.COMBAT, n_seats=1))
            fr0 = parse_frame(buf)
            if fr0.n_actions >= 3:
                w = np.frombuffer(buf, dtype="<i4")
                g_off = GLOBAL_OFFSET // WORD
                w[g_off + int(G.ACT_INDEX)] = act
                w[g_off + int(G.TOTAL_FLOOR)] = floor
                w[g_off + int(G.IN_COMBAT)] = 1
                w[g_off + int(G.ROOM_TYPE)] = rid
                w[g_off + int(G.BOSSES_WON)] = bw
                w[g_off + int(G.COMBATS_WON)] = floor
                w[g_off + int(G.COMBAT_ROUND)] = 1
                return parse_frame(bytes(buf))
        raise AssertionError("frame gen failed")

    f_a1b = _mk(act=0, floor=16, rid=boss_rid, bw=0)
    f_a2e = _mk(act=1, floor=25, rid=elite_rid, bw=1)
    f_ba = _mk(act=2, floor=48, rid=boss_rid, bw=2)
    f_bb = _mk(act=2, floor=49, rid=boss_rid, bw=3)
    t_ctx = RunCtx(characters=(gen.characters[0],), ascension=10, act_index=2, total_floor=49, bosses_won=4, step_id=4, hp=[60], max_hp=[75], gold=[100])
    f_term = parse_frame(gen.terminal(rng, t_ctx, Result.WIN))
    timeline = [f_a1b, f_a2e, f_ba, f_bb, f_term]

    class _MockHost:
        def __init__(self) -> None:
            self.idx = 0

        def reset_with(self, _cmd: Any) -> Any:
            self.idx = 0
            return timeline[0]

        def step(self, _a: int) -> Any:
            self.idx += 1
            return timeline[self.idx]

    gl = GameLogger(vocab, tmp_path / ".gl3", {})
    ctx = TeacherCtx(
        tok=tok, net=net, policy=None, gl=gl, spec=None, flags=0, removal=None,  # type: ignore[arg-type]
        vocab_hash=int(vocab.hash), catalog_hash=int(catalog.hash), version=88,
        room_names=room_names, device=torch.device("cpu"),
    )

    door_eval_floors: list[int] = []

    def _eval_door(_c: Any, fr: Any, _p: Any) -> dict[str, float]:
        door_eval_floors.append(int(fr.gvals[G.TOTAL_FLOOR]))
        return {"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55}

    def _dec(_ctx: Any, items: list[tuple[Any, Any]]) -> Any:
        frames = [f for f, _ in items]
        enc = tok.encode_batch(frames, sort=True)
        order = list(range(len(frames))) if enc.order is None else enc.order.tolist()
        raw_s = enc.samples()
        samps = [None] * len(frames)
        for j, i in enumerate(order):
            fr, pl = items[i]
            pl.cycle.observe(fr, raw_s[j])
            samps[i] = raw_s[j]
        acts = [0] * len(frames)
        scs = [np.array([1.0, 0.7] + [-1.0] * (f.n_actions - 2), dtype=np.float64) for f in frames]
        heads = [{"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55} for _ in frames]
        return acts, scs, samps, heads

    jdb_calls: list[tuple[int, bool]] = []

    def _eval_cmb(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, joint_double_boss: bool = False, **_kw: Any) -> Any:
        jdb_calls.append((int(fr.gvals[G.TOTAL_FLOOR]), bool(joint_double_boss)))
        n = len(seeds)
        return {
            r: [{"cand_row": r, "w": w, "score": (1.0 if r == cand_rows[1] else 0.0), "v_after": (1.0 if r == cand_rows[1] else 0.0)} for w in range(n)]
            for r in cand_rows
        }

    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "eval_heads_one", _eval_door)
    monkeypatch.setattr(et, "decide_with_heads", _dec)
    monkeypatch.setattr(et, "eval_candidates_on_seeds", _eval_cmb)

    cfg = ExitTeacherConfig(boss3_only=True, joint_double_boss=True, m1=4, m2=8)
    recs, stats = run_scout_episode(
        ctx, _MockHost(), "DEFECT", 10, "MOCKSEED0003", SeedStream(555), cfg,  # type: ignore[arg-type]
        listener=None, sock_path="", tag_box=[0], pids=[], calibrator=None,
    )
    assert door_eval_floors == [48, 49], f"expected zero door evals before Act-3 Boss A, got {door_eval_floors}"
    assert jdb_calls == [(48, True), (48, True), (49, False), (49, False)]
    assert [r.stage for r in recs] == ["A3-BA", "A3-BB"]
    assert stats["searched_decs"] == 2 and stats["emitted"] == 2 and stats["b3a"] is True


def test_card_reward_fork_refused_keeps_macro_supported(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Host-side FORK_REFUSED on CARD_REWARD (e.g. Prayer Wheel unopened sibling) skips that decision
    without disabling macro_supported for subsequent macro screens in the same episode."""
    from spire.schema import GLOBAL_OFFSET, WORD
    from spire.synth import RunCtx

    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=11), vocab)
    net = SpireNet(tok.layout, TINY, catalog)
    room_names = tuple(vocab["enum:RoomType"].entries)
    monster_rid = room_names.index("Monster")
    gen = FrameGen(vocab)
    rng = np.random.default_rng(2026)

    def _mk(kind: Kind, floor: int) -> Any:
        for _ in range(200):
            buf = bytearray(random_frame(gen, rng, kind, n_seats=1))
            fr0 = parse_frame(buf)
            if fr0.n_actions >= 3:
                w = np.frombuffer(buf, dtype="<i4")
                g_off = GLOBAL_OFFSET // WORD
                w[g_off + int(G.ACT_INDEX)] = 1
                w[g_off + int(G.TOTAL_FLOOR)] = floor
                w[g_off + int(G.IN_COMBAT)] = 0
                w[g_off + int(G.ROOM_TYPE)] = monster_rid
                w[g_off + int(G.BOSSES_WON)] = 1
                w[g_off + int(G.COMBATS_WON)] = floor
                return parse_frame(bytes(buf))
        raise AssertionError("frame gen failed")

    f_cr1 = _mk(Kind.CARD_REWARD, 20)
    f_cr2 = _mk(Kind.CARD_REWARD, 20)
    f_rest = _mk(Kind.REST, 21)
    t_ctx = RunCtx(characters=(gen.characters[0],), ascension=10, act_index=1, total_floor=21, bosses_won=1, step_id=3, hp=[60], max_hp=[75], gold=[100])
    f_term = parse_frame(gen.terminal(rng, t_ctx, Result.WIN))
    timeline = [f_cr1, f_cr2, f_rest, f_term]

    class _MockHost:
        def __init__(self) -> None:
            self.idx = 0

        def reset_with(self, _cmd: Any) -> Any:
            self.idx = 0
            return timeline[0]

        def step(self, _a: int) -> Any:
            self.idx += 1
            return timeline[self.idx]

    gl = GameLogger(vocab, tmp_path / ".gl4", {})
    ctx = TeacherCtx(
        tok=tok, net=net, policy=None, gl=gl, spec=None, flags=0, removal=None,  # type: ignore[arg-type]
        vocab_hash=int(vocab.hash), catalog_hash=int(catalog.hash), version=99,
        room_names=room_names, device=torch.device("cpu"),
    )

    def _dec(_ctx: Any, items: list[tuple[Any, Any]]) -> Any:
        frames = [f for f, _ in items]
        enc = tok.encode_batch(frames, sort=True)
        order = list(range(len(frames))) if enc.order is None else enc.order.tolist()
        raw_s = enc.samples()
        samps = [None] * len(frames)
        for j, i in enumerate(order):
            fr, pl = items[i]
            pl.cycle.observe(fr, raw_s[j])
            samps[i] = raw_s[j]
        acts = [0] * len(frames)
        scs = [np.array([1.0, 0.7] + [-1.0] * (f.n_actions - 2), dtype=np.float64) for f in frames]
        heads = [{"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55} for _ in frames]
        return acts, scs, samps, heads

    seen_macro: list[int] = []

    def _eval_macro(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> Any:
        seen_macro.append(int(fr.kind))
        if fr is f_cr1:
            return None  # simulate host FORK_REFUSED (card_reward_unopened_sibling)
        n = len(seeds)
        return {
            r: [{"cand_row": r, "w": w, "score": (0.70 if r == cand_rows[1] else 0.50), "v_after": (0.65 if r == cand_rows[1] else 0.45)} for w in range(n)]
            for r in cand_rows
        }

    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "decide_with_heads", _dec)
    monkeypatch.setattr(et, "eval_macro_candidates_on_seeds", _eval_macro)

    cfg = ExitTeacherConfig(enable_macro=True, macro_m1=4, macro_m2=4)
    recs, stats = run_scout_episode(
        ctx, _MockHost(), "SILENT", 10, "MOCKSEED0004", SeedStream(888), cfg,  # type: ignore[arg-type]
        listener=None, sock_path="", tag_box=[0], pids=[], calibrator=None,
    )
    # 1st CARD_REWARD was refused, 2nd CARD_REWARD and REST still searched & emitted!
    assert stats["macro_supported"] is True
    assert stats["macro_searched"] == 2 and stats["macro_emitted"] == 2
    assert [r.stage for r in recs] == ["MACRO-A2-CARD_REWARD", "MACRO-A2-REST"]
    assert seen_macro[0] == int(Kind.CARD_REWARD) and int(Kind.REST) in seen_macro



