"""Focused unit & mocked end-to-end tests for boss-door paired feasibility benchmarking
(--only-boss-act, --stop-after-target-boss, --checkpoint/--checkpoint-fixed, exact door
won-back/lost and HP-lost delta telemetry in spire.exit_teacher)."""
from __future__ import annotations

import json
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
from spire.exit_teacher import (
    ExitTeacherConfig,
    TeacherCtx,
    format_ab_boss_summary,
    format_ab_pair_event,
    run_greedy_control_episode,
    run_scout_episode,
    should_trigger_decision,
    should_trigger_fight,
)
from spire.gamelog import GameLogger
from spire.gym import SeedStream
from spire.model import ModelConfig, SpireNet
from spire.proto import parse_frame
from spire.schema import (
    GLOBAL_OFFSET,
    N_COLS,
    WORD,
    CreatureCol,
    CreatureKind,
    G,
    Kind,
    Result,
    SeatCol,
    Table,
)
from spire.synth import FrameGen, RunCtx, random_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog

P13V2_PY = Path(__file__).resolve().parents[1]
TINY = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)


def _mk_combat_or_noncombat_frame(
    gen: FrameGen,
    rng: np.random.Generator,
    kind: Kind,
    *,
    act: int,
    floor: int,
    in_combat: int,
    rid: int,
    combats_won: int,
    bw: int,
    hp: int,
    max_hp: int = 75,
    boss_eid: int = 2,
    second_boss_eid: int = 3,
    rnd: int = 1,
    min_act: int = 3,
) -> Any:
    for _ in range(300):
        buf = bytearray(random_frame(gen, rng, kind, n_seats=1))
        fr0 = parse_frame(buf)
        if fr0.n_actions >= min_act:
            w = np.frombuffer(buf, dtype="<i4")
            g_off = GLOBAL_OFFSET // WORD
            w[g_off + int(G.ACT_INDEX)] = act
            w[g_off + int(G.TOTAL_FLOOR)] = floor
            w[g_off + int(G.IN_COMBAT)] = in_combat
            w[g_off + int(G.ROOM_TYPE)] = rid
            w[g_off + int(G.COMBATS_WON)] = combats_won
            w[g_off + int(G.BOSSES_WON)] = bw
            w[g_off + int(G.COMBAT_ROUND)] = rnd
            w[g_off + int(G.BOSS_ENCOUNTER)] = boss_eid
            w[g_off + int(G.SECOND_BOSS_ENCOUNTER)] = second_boss_eid
            if fr0.rows[Table.SEATS] > 0:
                s_off = fr0.offsets[Table.SEATS]
                w[s_off + int(SeatCol.HP)] = hp
                w[s_off + int(SeatCol.MAX_HP)] = max_hp
            if in_combat and fr0.rows[Table.CREATURES] > 0:
                c_off = fr0.offsets[Table.CREATURES]
                c_cols = N_COLS[Table.CREATURES]
                for r_i in range(fr0.rows[Table.CREATURES]):
                    base = c_off + r_i * c_cols
                    if int(w[base + int(CreatureCol.KIND)]) == int(CreatureKind.PLAYER):
                        w[base + int(CreatureCol.HP)] = hp
                        w[base + int(CreatureCol.MAX_HP)] = max_hp
            return parse_frame(bytes(buf))
    raise AssertionError(f"failed to generate frame for {kind.name}")


def _mk_terminal_frame(
    gen: FrameGen,
    rng: np.random.Generator,
    *,
    result: Result,
    act: int,
    floor: int,
    hp: int,
    max_hp: int = 75,
    combats_won: int = 10,
    bw: int = 1,
) -> Any:
    t_ctx = RunCtx(
        characters=(gen.characters[0],),
        ascension=10,
        act_index=act,
        total_floor=floor,
        combats_won=combats_won,
        bosses_won=bw,
        step_id=floor,
        hp=[hp],
        max_hp=[max_hp],
        gold=[100],
    )
    return parse_frame(gen.terminal(rng, t_ctx, result))


def _make_ctx(vocab: Vocab, tmp_path: Path) -> tuple[TeacherCtx, Tokenizer, dict[str, int]]:
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=17), vocab)
    net = SpireNet(tok.layout, TINY, catalog)
    room_names = tuple(vocab["enum:RoomType"].entries)
    rids = {name: i for i, name in enumerate(room_names)}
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
        version=44,
        room_names=room_names,
        device=torch.device("cpu"),
    )
    return ctx, tok, rids


class _TimelineHost:
    def __init__(self, timeline: list[Any]) -> None:
        self.timeline = timeline
        self.idx = 0
        self.steps: list[int] = []

    def reset_with(self, _cmd: Any) -> Any:
        self.idx = 0
        return self.timeline[0]

    def step(self, action_row: int) -> Any:
        self.steps.append(action_row)
        self.idx += 1
        return self.timeline[self.idx]


def _make_fake_decide(tok: Tokenizer) -> Any:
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
        heads = [{"value": 0.60, "pwin_logit": 0.4, "pwin": 0.60} for _ in frames]
        return acts, scs, samps, heads

    return _dec


# =========================================================================== 1. Trigger filters


def test_should_trigger_fight_and_decision_only_boss_act() -> None:
    """--only-boss-act 1/2/3 restricts fight triggering strictly to that Act's Boss,
    honors act1_danger_pwin / danger_pwin (including >= 1.0 always-search), and never skips high pwin when >= 1.0."""
    # Act 1 Boss only (threshold = 0.55)
    cfg1_thr = ExitTeacherConfig(only_boss_act=1, act1_danger_pwin=0.55, danger_pwin=0.95, emergency_hallway=True)
    assert should_trigger_fight(0, "Boss", 0.40, cfg1_thr) == (True, "boss_act1")
    assert should_trigger_fight(0, "Boss", 0.60, cfg1_thr) == (False, "boss_act1")
    assert should_trigger_fight(0, "Elite", 0.10, cfg1_thr) == (False, "")
    assert should_trigger_fight(0, "Monster", 0.10, cfg1_thr) == (False, "")
    assert should_trigger_fight(1, "Boss", 0.10, cfg1_thr) == (False, "")
    assert should_trigger_fight(2, "Boss", 0.10, cfg1_thr) == (False, "")

    # Act 1 Boss only with threshold >= 1.0 (both 1.0 and 1.01 search EVERY door, even door_pwin == 1.0!)
    for val in (1.0, 1.01):
        cfg1_all = ExitTeacherConfig(only_boss_act=1, act1_danger_pwin=val, danger_pwin=val, skip_pwin=val)
        assert should_trigger_fight(0, "Boss", 0.99, cfg1_all) == (True, "boss_act1")
        assert should_trigger_fight(0, "Boss", 1.00, cfg1_all) == (True, "boss_act1")
        assert should_trigger_fight(1, "Boss", 0.10, cfg1_all) == (False, "")
        assert should_trigger_decision(
            is_boss3=False,
            cur_pwin=0.99,
            greedy_gp=0.70,
            is_turn_start=True,
            is_card_select=False,
            has_potion=False,
            has_end_turn=True,
            greedy_is_end=False,
            turn_decs_searched=0,
            fight_decs_searched=0,
            checked_card_select_turn=False,
            checked_potion_turn=False,
            checked_end_turn_turn=False,
            cfg=cfg1_all,
        ) == (True, "turn_start")
        assert should_trigger_decision(
            is_boss3=False,
            cur_pwin=1.00,
            greedy_gp=0.70,
            is_turn_start=False,
            is_card_select=False,
            has_potion=False,
            has_end_turn=True,
            greedy_is_end=False,
            turn_decs_searched=0,
            fight_decs_searched=0,
            checked_card_select_turn=False,
            checked_potion_turn=False,
            checked_end_turn_turn=False,
            cfg=cfg1_all,
        ) == (True, "uncertain")

    # Act 2 Boss only
    cfg2 = ExitTeacherConfig(only_boss_act=2, danger_pwin=1.0, skip_pwin=1.01, emergency_hallway=True)
    assert should_trigger_fight(0, "Boss", 0.10, cfg2) == (False, "")
    assert should_trigger_fight(1, "Elite", 0.10, cfg2) == (False, "")
    assert should_trigger_fight(1, "Boss", 1.00, cfg2) == (True, "boss_act2")
    assert should_trigger_fight(2, "Boss", 0.10, cfg2) == (False, "")

    cfg2_thr = ExitTeacherConfig(only_boss_act=2, danger_pwin=0.72)
    assert should_trigger_fight(1, "Boss", 0.70, cfg2_thr) == (True, "boss_act2")
    assert should_trigger_fight(1, "Boss", 0.80, cfg2_thr) == (False, "boss_act2")

    # Act 3 Boss A/B only
    cfg3 = ExitTeacherConfig(only_boss_act=3, danger_pwin=1.0, act1_danger_pwin=1.0, emergency_hallway=True)
    assert should_trigger_fight(0, "Boss", 0.10, cfg3) == (False, "")
    assert should_trigger_fight(1, "Boss", 0.10, cfg3) == (False, "")
    assert should_trigger_fight(2, "Elite", 0.10, cfg3) == (False, "")
    assert should_trigger_fight(2, "Boss", 0.99, cfg3) == (True, "boss3")


# =========================================================================== 2. Telemetry formatting


def test_format_ab_pair_event_and_boss_summary() -> None:
    """Verify exact door-level won-back/lost, HP-lost, door_hp_saved, Act-3 A/B fields, and legacy compat."""
    # Legacy mode (only_boss_act == 0): exact existing schema, no door keys
    ev_legacy = format_ab_pair_event(
        worker_id="w0",
        pair_idx=1,
        run_seed="SEED00000000",
        version=44,
        off_stats={"won": False, "floor": 49, "b3a": True, "wall_s": 1.2},
        on_stats={"won": True, "floor": 49, "b3a": True, "emitted": 3, "wall_s": 4.5},
        cum_off=0,
        cum_on=1,
        cum_gained=1,
        cum_lost=0,
    )
    assert "only_boss_act" not in ev_legacy
    assert "door_won_off" not in ev_legacy
    assert ev_legacy["diff"] == 1 and ev_legacy["cum_z"] == pytest.approx(1.0)

    # Act-2 boss door: Pair 1 = OFF lost, ON won (+1 gained); Pair 2 = BOTH won, ON saved 12 HP; Pair 3 = OFF won, ON lost
    p1 = format_ab_pair_event(
        worker_id="w0",
        pair_idx=1,
        run_seed="SEED00000001",
        version=44,
        off_stats={
            "won": False, "floor": 33, "b3a": False, "wall_s": 1.0,
            "only_boss_act": 2, "door_boss_name": "KNOWLEDGE_DEMON", "boss_b_name": "",
            "door_start_hp": 50, "door_max_hp": 75, "door_won": False, "door_hp_lost": 50,
        },
        on_stats={
            "won": False, "floor": 33, "b3a": False, "wall_s": 3.0, "emitted": 2, "searched_decs": 9, "overrides": 2,
            "only_boss_act": 2, "door_boss_name": "KNOWLEDGE_DEMON", "boss_b_name": "",
            "door_start_hp": 50, "door_max_hp": 75, "door_won": True, "door_hp_lost": 18,
        },
        cum_off=0,
        cum_on=1,
        cum_gained=1,
        cum_lost=0,
        only_boss_act=2,
    )
    assert p1["only_boss_act"] == 2
    assert p1["boss_name"] == "KNOWLEDGE_DEMON"
    assert p1["start_hp"] == 50 and p1["max_hp"] == 75
    assert p1["door_won_off"] is False and p1["door_won_on"] is True and p1["door_diff"] == 1
    assert p1["door_hp_lost_off"] == 50 and p1["door_hp_lost_on"] == 18
    assert p1["door_hp_saved"] is None  # Only populated when BOTH won!
    assert p1["searched_decs"] == 9 and p1["overrides"] == 2
    assert p1["cum_off"] == 0 and p1["cum_on"] == 1 and p1["cum_gained"] == 1 and p1["cum_lost"] == 0
    assert "boss_a_won_off" not in p1

    p2 = format_ab_pair_event(
        worker_id="w0",
        pair_idx=2,
        run_seed="SEED00000002",
        version=44,
        off_stats={
            "won": False, "floor": 33, "b3a": False, "wall_s": 1.1,
            "only_boss_act": 2, "door_boss_name": "INSATIABLE", "boss_b_name": "",
            "door_start_hp": 60, "door_max_hp": 75, "door_won": True, "door_hp_lost": 22,
        },
        on_stats={
            "won": False, "floor": 33, "b3a": False, "wall_s": 2.9, "emitted": 1, "searched_decs": 7, "overrides": 1,
            "only_boss_act": 2, "door_boss_name": "INSATIABLE", "boss_b_name": "",
            "door_start_hp": 60, "door_max_hp": 75, "door_won": True, "door_hp_lost": 10,
        },
        cum_off=1,
        cum_on=2,
        cum_gained=1,
        cum_lost=0,
        only_boss_act=2,
    )
    assert p2["door_won_off"] is True and p2["door_won_on"] is True and p2["door_diff"] == 0
    assert p2["door_hp_saved"] == 12  # 22 - 10

    summ2 = format_ab_boss_summary(worker_id="w0", only_boss_act=2, seeds_tried=3, pairs=[p1, p2], version=44)
    assert summ2["doors"] == 2 and summ2["seeds_tried"] == 3
    assert summ2["door_won_off"] == 1 and summ2["door_won_on"] == 2
    assert summ2["gained"] == 1 and summ2["lost"] == 0 and summ2["z"] == pytest.approx(1.0)
    # Overall HP-lost delta ON - OFF: mean_on = (18+10)/2 = 14, mean_off = (50+22)/2 = 36 -> delta = -22.0
    assert summ2["hp_lost_delta_on_minus_off"] == pytest.approx(-22.0)
    # Mutually won (only p2): 10 - 22 = -12.0
    assert summ2["both_won_n"] == 1
    assert summ2["both_won_hp_lost_delta_on_minus_off"] == pytest.approx(-12.0)

    # Act-3 double-boss event + summary
    p3 = format_ab_pair_event(
        worker_id="w0",
        pair_idx=1,
        run_seed="SEED00000003",
        version=44,
        off_stats={
            "won": False, "floor": 49, "b3a": True, "wall_s": 2.0,
            "only_boss_act": 3, "door_boss_name": "QUEEN", "boss_b_name": "AEONGLASS",
            "door_start_hp": 55, "door_max_hp": 75, "door_won": False, "door_hp_lost": 55,
            "boss_a_won": True, "boss_a_hp_lost": 25, "boss_b_hp_lost": 30,
        },
        on_stats={
            "won": True, "floor": 49, "b3a": True, "wall_s": 6.0, "emitted": 4, "searched_decs": 18, "overrides": 4,
            "only_boss_act": 3, "door_boss_name": "QUEEN", "boss_b_name": "AEONGLASS",
            "door_start_hp": 55, "door_max_hp": 75, "door_won": True, "door_hp_lost": 20,
            "boss_a_won": True, "boss_a_hp_lost": 12, "boss_b_hp_lost": 8,
        },
        cum_off=0,
        cum_on=1,
        cum_gained=1,
        cum_lost=0,
        only_boss_act=3,
    )
    assert p3["boss_name"] == "QUEEN" and p3["boss_b_name"] == "AEONGLASS"
    assert p3["boss_a_won_off"] is True and p3["boss_a_won_on"] is True
    assert p3["boss_a_hp_lost_off"] == 25 and p3["boss_a_hp_lost_on"] == 12
    assert p3["boss_b_hp_lost_off"] == 30 and p3["boss_b_hp_lost_on"] == 8
    assert p3["door_hp_saved"] is None  # OFF lost Boss B

    summ3 = format_ab_boss_summary(worker_id="w0", only_boss_act=3, seeds_tried=2, pairs=[p3], version=44)
    assert summ3["boss_a_won_off"] == 1 and summ3["boss_a_won_on"] == 1
    assert summ3["boss_a_both_won_n"] == 1
    assert summ3["boss_a_both_won_hp_lost_delta_on_minus_off"] == pytest.approx(-13.0)
    assert summ3["door_won_off"] == 0 and summ3["door_won_on"] == 1 and summ3["gained"] == 1


# =========================================================================== 3. Act-1 / Act-2 stop_after_target_boss


def test_stop_after_target_boss_act1_and_act2_control_and_scout(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify stop_after_target_boss immediately halts after Act-1/2 boss win, tracks exact HP loss,
    reports unreached doors cleanly, and freezes door HP when stop_after_target_boss=False."""
    ctx, tok, rids = _make_ctx(vocab, tmp_path)
    gen = FrameGen(vocab)
    rng = np.random.default_rng(20261126)

    boss_rid = rids["Boss"]
    elite_rid = rids["Elite"]
    boss1_eid = 2
    boss1_name = vocab.name("encounter", boss1_eid)

    # Timeline for Act-1 Boss win:
    # 0: Act-1 Elite (combats_won=4, hp=65) -> must NOT trigger search under only_boss_act=1
    # 1: Act-1 Boss turn 1 (combats_won=5, hp=60) -> enters door! start_hp=60
    # 2: Act-1 Boss turn 2 (combats_won=5, hp=54) -> still in boss
    # 3: Post-Boss Reward OBS (in_combat=0, combats_won=6, hp=48) -> boss WON! hp_lost=12 -> STOP EARLY HERE!
    # 4: Act-2 hallway (hp=20) -> MUST NOT BE STEPPED when stop_after_target_boss=True!
    # 5: TERMINAL LOSS in Act 2
    f_a1_elite = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=0, floor=10, in_combat=1, rid=elite_rid, combats_won=4, bw=0, hp=65, boss_eid=boss1_eid)
    f_a1_b1 = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=0, floor=16, in_combat=1, rid=boss_rid, combats_won=5, bw=0, hp=60, boss_eid=boss1_eid, rnd=1)
    f_a1_b2 = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=0, floor=16, in_combat=1, rid=boss_rid, combats_won=5, bw=0, hp=54, boss_eid=boss1_eid, rnd=2)
    f_a1_post = _mk_combat_or_noncombat_frame(gen, rng, Kind.CARD_REWARD, act=0, floor=16, in_combat=0, rid=boss_rid, combats_won=6, bw=1, hp=48, boss_eid=boss1_eid)
    f_a2_hall = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=1, floor=18, in_combat=1, rid=elite_rid, combats_won=7, bw=1, hp=20, boss_eid=boss1_eid)
    f_term_loss = _mk_terminal_frame(gen, rng, result=Result.LOSS, act=1, floor=18, hp=0, combats_won=7, bw=1)
    tl_win = [f_a1_elite, f_a1_b1, f_a1_b2, f_a1_post, f_a2_hall, f_term_loss]

    eval_floors: list[int] = []

    def _eval_cmb(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, **_kw: Any) -> Any:
        eval_floors.append(int(fr.gvals[G.TOTAL_FLOOR]))
        n = len(seeds)
        return {
            r: [{"cand_row": r, "w": w, "score": (0.90 if r == cand_rows[1] else 0.50), "v_after": (0.90 if r == cand_rows[1] else 0.50)} for w in range(n)]
            for r in cand_rows
        }

    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "eval_heads_one", lambda _c, _f, _p: {"value": 0.60, "pwin_logit": 0.4, "pwin": 0.60})
    monkeypatch.setattr(et, "decide_with_heads", _make_fake_decide(tok))
    monkeypatch.setattr(et, "eval_candidates_on_seeds", _eval_cmb)

    # A) Control with stop_after_target_boss=True stops at index 3 (3 steps taken, NEVER touches index 4/5!)
    h_off = _TimelineHost(tl_win)
    off_stats, _ = run_greedy_control_episode(
        ctx, h_off, "SILENT", 10, "MOCKSEEDA101", only_boss_act=1, stop_after_target_boss=True,  # type: ignore[arg-type]
    )
    assert len(h_off.steps) == 3
    assert off_stats["door_reached"] is True
    assert off_stats["door_won"] is True
    assert off_stats["door_boss_name"] == boss1_name
    assert off_stats["door_start_hp"] == 60 and off_stats["door_max_hp"] == 75
    assert off_stats["door_hp_end"] == 48 and off_stats["door_hp_lost"] == 12
    assert off_stats["stopped_early"] is True and off_stats["wl_valid"] is False

    # B) Scout with only_boss_act=1, stop_after_target_boss=True: searches ONLY floor 16, stops after 3 steps!
    h_on = _TimelineHost(tl_win)
    cfg1 = ExitTeacherConfig(only_boss_act=1, stop_after_target_boss=True, act1_danger_pwin=1.01, danger_pwin=1.01, skip_pwin=1.01, m1=4, m2=4)
    recs, on_stats = run_scout_episode(
        ctx, h_on, "SILENT", 10, "MOCKSEEDA101", SeedStream(42), cfg1,  # type: ignore[arg-type]
        listener=None, sock_path="", tag_box=[0], pids=[],
    )
    assert len(h_on.steps) == 3
    assert eval_floors and all(fl == 16 for fl in eval_floors)
    assert on_stats["door_reached"] is True and on_stats["door_won"] is True
    assert on_stats["door_hp_lost"] == 12 and on_stats["stopped_early"] is True
    assert on_stats["searched_decs"] == 2 and on_stats["overrides"] == 2 and len(recs) == 2

    # C) Control with stop_after_target_boss=False runs to TERMINAL LOSS in Act 2, but preserves Act-1 Boss win & hp_lost=12!
    h_full = _TimelineHost(tl_win)
    full_stats, _ = run_greedy_control_episode(
        ctx, h_full, "SILENT", 10, "MOCKSEEDA102", only_boss_act=1, stop_after_target_boss=False,  # type: ignore[arg-type]
    )
    assert len(h_full.steps) == 5
    assert full_stats["won"] is False and full_stats["wl_valid"] is True
    assert full_stats["door_reached"] is True and full_stats["door_won"] is True
    assert full_stats["door_hp_lost"] == 12 and full_stats["stopped_early"] is False

    # D) Boss loss (TERMINAL LOSS during Act-1 Boss)
    tl_loss = [f_a1_elite, f_a1_b1, _mk_terminal_frame(gen, rng, result=Result.LOSS, act=0, floor=16, hp=0, combats_won=5, bw=0)]
    loss_stats, _ = run_greedy_control_episode(
        ctx, _TimelineHost(tl_loss), "SILENT", 10, "MOCKSEEDA103", only_boss_act=1, stop_after_target_boss=True,  # type: ignore[arg-type]
    )
    assert loss_stats["door_reached"] is True and loss_stats["door_won"] is False
    assert loss_stats["door_hp_end"] == 0 and loss_stats["door_hp_lost"] == 60 and loss_stats["stopped_early"] is False

    # E) Died BEFORE reaching Act-2 Boss -> door_reached=False
    tl_unreached = [f_a1_elite, _mk_terminal_frame(gen, rng, result=Result.LOSS, act=0, floor=10, hp=0, combats_won=4, bw=0)]
    unr_stats, _ = run_greedy_control_episode(
        ctx, _TimelineHost(tl_unreached), "SILENT", 10, "MOCKSEEDA201", only_boss_act=2, stop_after_target_boss=True,  # type: ignore[arg-type]
    )
    assert unr_stats["door_reached"] is False and unr_stats["door_won"] is False
    assert unr_stats["door_start_hp"] is None and unr_stats["door_hp_lost"] is None


# =========================================================================== 4. Act-3 A -> B double-boss tracking


def test_act3_double_boss_a_to_b_tracking_and_jdb(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For only_boss_act=3 on A10, even with stop_after_target_boss=True, episodes run through Boss A AND Boss B
    to terminal, tracking Boss A & Boss B wins and HP losses separately and enabling joint_double_boss on A3-BA only."""
    ctx, tok, rids = _make_ctx(vocab, tmp_path)
    gen = FrameGen(vocab)
    rng = np.random.default_rng(7777)

    boss_rid = rids["Boss"]
    elite_rid = rids["Elite"]
    ba_eid, bb_eid = 2, 3
    ba_name = vocab.name("encounter", ba_eid)
    bb_name = vocab.name("encounter", bb_eid)

    f_a2_b = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=1, floor=33, in_combat=1, rid=boss_rid, combats_won=14, bw=1, hp=70, boss_eid=ba_eid, second_boss_eid=0)
    f_a3_e = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=2, floor=40, in_combat=1, rid=elite_rid, combats_won=18, bw=2, hp=66, boss_eid=ba_eid, second_boss_eid=bb_eid)
    f_ba = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=2, floor=48, in_combat=1, rid=boss_rid, combats_won=20, bw=2, hp=60, boss_eid=ba_eid, second_boss_eid=bb_eid)
    f_trans = _mk_combat_or_noncombat_frame(gen, rng, Kind.CONFIRM, act=2, floor=48, in_combat=0, rid=boss_rid, combats_won=21, bw=3, hp=45, boss_eid=ba_eid, second_boss_eid=bb_eid, min_act=1)
    f_bb = _mk_combat_or_noncombat_frame(gen, rng, Kind.COMBAT, act=2, floor=49, in_combat=1, rid=boss_rid, combats_won=21, bw=3, hp=45, boss_eid=ba_eid, second_boss_eid=bb_eid)
    f_win = _mk_terminal_frame(gen, rng, result=Result.WIN, act=2, floor=49, hp=31, combats_won=22, bw=4)
    f_lose_b = _mk_terminal_frame(gen, rng, result=Result.LOSS, act=2, floor=49, hp=0, combats_won=21, bw=3)
    f_lose_a = _mk_terminal_frame(gen, rng, result=Result.LOSS, act=2, floor=48, hp=0, combats_won=20, bw=2)

    jdb_calls: list[tuple[int, bool]] = []

    def _eval_cmb(_ctx: Any, _host: Any, fr: Any, _pl: Any, cand_rows: list[int], seeds: list[int], *_a: Any, joint_double_boss: bool = False, **_kw: Any) -> Any:
        jdb_calls.append((int(fr.gvals[G.TOTAL_FLOOR]), bool(joint_double_boss)))
        n = len(seeds)
        return {
            r: [{"cand_row": r, "w": w, "score": (1.0 if r == cand_rows[1] else 0.0), "v_after": (1.0 if r == cand_rows[1] else 0.0)} for w in range(n)]
            for r in cand_rows
        }

    monkeypatch.setattr(et, "action_canonical_sig", lambda _f, _dec, row: f"row:{row}")
    monkeypatch.setattr(et, "eval_heads_one", lambda _c, _f, _p: {"value": 0.55, "pwin_logit": 0.2, "pwin": 0.55})
    monkeypatch.setattr(et, "decide_with_heads", _make_fake_decide(tok))
    monkeypatch.setattr(et, "eval_candidates_on_seeds", _eval_cmb)

    # Case 1: Win Boss A (60 -> 45, lost 15) and Win Boss B (45 -> 31, lost 14; total lost 29)
    cfg3 = ExitTeacherConfig(only_boss_act=3, stop_after_target_boss=True, joint_double_boss=True, m1=4, m2=4)
    recs, st_win = run_scout_episode(
        ctx, _TimelineHost([f_a2_b, f_a3_e, f_ba, f_trans, f_bb, f_win]), "SILENT", 10, "MOCKSEEDA301",  # type: ignore[arg-type]
        SeedStream(99), cfg3, listener=None, sock_path="", tag_box=[0], pids=[],
    )
    assert jdb_calls == [(48, True), (48, True), (49, False), (49, False)]
    assert len(recs) == 2 and st_win["overrides"] == 2
    assert st_win["stopped_early"] is False
    assert st_win["door_reached"] is True and st_win["door_won"] is True
    assert st_win["door_boss_name"] == ba_name and st_win["boss_b_name"] == bb_name
    assert st_win["boss_a_won"] is True and st_win["boss_a_hp_end"] == 45 and st_win["boss_a_hp_lost"] == 15
    assert st_win["boss_b_hp_end"] == 31 and st_win["boss_b_hp_lost"] == 14
    assert st_win["door_hp_end"] == 31 and st_win["door_hp_lost"] == 29

    # Case 2: Win Boss A (60 -> 45, lost 15), Lose Boss B (45 -> 0, boss_b_hp_lost=45; door_hp_lost=60)
    st_lb, _ = run_greedy_control_episode(
        ctx, _TimelineHost([f_ba, f_trans, f_bb, f_lose_b]), "SILENT", 10, "MOCKSEEDA302",  # type: ignore[arg-type]
        only_boss_act=3, stop_after_target_boss=True,
    )
    assert st_lb["door_reached"] is True and st_lb["door_won"] is False
    assert st_lb["boss_a_won"] is True and st_lb["boss_a_hp_lost"] == 15
    assert st_lb["boss_b_hp_end"] == 0 and st_lb["boss_b_hp_lost"] == 45
    assert st_lb["door_hp_end"] == 0 and st_lb["door_hp_lost"] == 60

    # Case 3: Lose Boss A (60 -> 0; boss_b_hp_lost is None, door_hp_lost=60)
    st_la, _ = run_greedy_control_episode(
        ctx, _TimelineHost([f_ba, f_lose_a]), "SILENT", 10, "MOCKSEEDA303",  # type: ignore[arg-type]
        only_boss_act=3, stop_after_target_boss=True,
    )
    assert st_la["door_reached"] is True and st_la["door_won"] is False
    assert st_la["boss_a_won"] is False and st_la["boss_a_hp_lost"] == 60
    assert st_la["boss_b_hp_lost"] is None
    assert st_la["door_hp_lost"] == 60


# =========================================================================== 5. End-to-end main() paired door loop + frozen checkpoint


def test_main_ab_paired_only_boss_act_skips_unreached_and_frozen_ckpt(
    vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """In main() with --checkpoint --ab-paired-lift --only-boss-act 2 --stop-after-target-boss --max-games 2:
      - Works WITHOUT --run-dir and NEVER instantiates LiveWeightPoller.
      - Skips Pass 2 (run_scout_episode) when off_stats['door_reached'] is False, without incrementing pair count.
      - Collects EXACTLY 2 reached doors and emits accurate ab_pair + ab_boss_summary events."""
    ckpt = tmp_path / "frozen_s44d.pt"
    ckpt.write_bytes(b"placeholder")
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384), cycle_ban=True))
    catalog = Catalog(make_synthetic_catalog(vocab, seed=3), vocab)
    net = SpireNet(tok.layout, TINY, catalog)

    class _DummyPolicy:
        include_pwin = True

        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def close(self) -> None:
            pass

    class _DummyHost:
        pid = os.getpid()

        def close(self) -> None:
            pass

    poller_created = False

    def _forbid_poller(*_a: Any, **_kw: Any) -> Any:
        nonlocal poller_created
        poller_created = True
        raise AssertionError("LiveWeightPoller must NOT be created when --checkpoint is set")

    off_outcomes = [
        # Seed 1: died in Act 1 before reaching Act-2 Boss -> MUST skip Pass 2!
        {
            "seed": "", "char": "FOOL", "ascension": 10, "won": False, "wl_valid": True, "floor": 11,
            "b3a": False, "decisions": 50, "version": 44, "wall_s": 0.4,
            "only_boss_act": 2, "door_reached": False, "door_boss_name": "", "boss_b_name": "",
            "door_start_hp": None, "door_max_hp": None, "door_won": False, "door_hp_end": None,
            "door_hp_lost": None, "stopped_early": False,
        },
        # Seed 2: reached Act-2 Boss, OFF lost -> ON wins (+1 gained!)
        {
            "seed": "", "char": "FOOL", "ascension": 10, "won": False, "wl_valid": True, "floor": 33,
            "b3a": False, "decisions": 120, "version": 44, "wall_s": 0.8,
            "only_boss_act": 2, "door_reached": True, "door_boss_name": "KNOWLEDGE_DEMON", "boss_b_name": "",
            "door_start_hp": 45, "door_max_hp": 75, "door_won": False, "door_hp_end": 0,
            "door_hp_lost": 45, "stopped_early": False,
        },
        # Seed 3: reached Act-2 Boss, BOTH win, ON saves 10 HP!
        {
            "seed": "", "char": "FOOL", "ascension": 10, "won": False, "wl_valid": False, "floor": 33,
            "b3a": False, "decisions": 115, "version": 44, "wall_s": 0.7,
            "only_boss_act": 2, "door_reached": True, "door_boss_name": "INSATIABLE", "boss_b_name": "",
            "door_start_hp": 55, "door_max_hp": 75, "door_won": True, "door_hp_end": 30,
            "door_hp_lost": 25, "stopped_early": True,
        },
    ]
    on_outcomes = [
        # Pass 2 for Seed 2: ON wins with 20 HP lost!
        {
            "seed": "", "char": "FOOL", "ascension": 10, "won": False, "floor": 33, "b3a": False,
            "decisions": 122, "searched_decs": 10, "overrides": 2, "s2_decs": 3, "emitted": 2,
            "child_aborts": 0, "version": 44, "wall_s": 2.5,
            "only_boss_act": 2, "door_reached": True, "door_boss_name": "KNOWLEDGE_DEMON", "boss_b_name": "",
            "door_start_hp": 45, "door_max_hp": 75, "door_won": True, "door_hp_end": 25,
            "door_hp_lost": 20, "stopped_early": True,
        },
        # Pass 2 for Seed 3: ON wins with 15 HP lost (saved 10 HP vs OFF's 25)!
        {
            "seed": "", "char": "FOOL", "ascension": 10, "won": False, "floor": 33, "b3a": False,
            "decisions": 114, "searched_decs": 8, "overrides": 1, "s2_decs": 2, "emitted": 1,
            "child_aborts": 0, "version": 44, "wall_s": 2.1,
            "only_boss_act": 2, "door_reached": True, "door_boss_name": "INSATIABLE", "boss_b_name": "",
            "door_start_hp": 55, "door_max_hp": 75, "door_won": True, "door_hp_end": 40,
            "door_hp_lost": 15, "stopped_early": True,
        },
    ]

    off_seeds: list[str] = []
    on_seeds: list[str] = []

    def _fake_off(_ctx: Any, _host: Any, _char: str, _asc: int, rseed: str, **_kw: Any) -> Any:
        assert _kw["only_boss_act"] == 2 and _kw["stop_after_target_boss"] is True
        idx = len(off_seeds)
        off_seeds.append(rseed)
        st = dict(off_outcomes[idx], seed=rseed)
        return st, []

    def _fake_on(_ctx: Any, _host: Any, _char: str, _asc: int, rseed: str, _fs: Any, cfg: ExitTeacherConfig, *_a: Any, **_kw: Any) -> Any:
        assert cfg.only_boss_act == 2 and cfg.stop_after_target_boss is True
        idx = len(on_seeds)
        on_seeds.append(rseed)
        st = dict(on_outcomes[idx], seed=rseed)
        return [], st

    monkeypatch.setattr(et, "real_host_spec", lambda _p: SimpleNamespace(command=["h", "--search"], vocab="v", catalog="c"))
    monkeypatch.setattr(et, "load_policy_net", lambda *_a, **_kw: (net, tok, 44, {"catalog_hash": int(catalog.hash)}))
    monkeypatch.setattr(et, "load_rule", lambda *_a, **_kw: None)
    monkeypatch.setattr(et, "TorchPolicy", _DummyPolicy)
    monkeypatch.setattr(et, "LiveWeightPoller", _forbid_poller)
    monkeypatch.setattr(et, "NativeBatchHost", lambda *_a, **_kw: _DummyHost())
    monkeypatch.setattr(et, "run_greedy_control_episode", _fake_off)
    monkeypatch.setattr(et, "run_scout_episode", _fake_on)

    rc = et.main(
        [
            "--checkpoint",
            str(ckpt),
            "--host-config",
            "dummy.toml",
            "--removal-ratings",
            "dummy.json",
            "--native-batch-so",
            "dummy.so",
            "--no-shards",
            "--ab-paired-lift",
            "--only-boss-act",
            "2",
            "--stop-after-target-boss",
            "--danger-pwin",
            "1.01",
            "--skip-pwin",
            "1.01",
            "--max-games",
            "2",
            "--char",
            "FOOL",
            "--device",
            "cpu",
            "--sock-dir",
            str(tmp_path / "sock"),
        ]
    )
    assert rc == 0
    assert not poller_created
    # 3 seeds tried in Pass 1; Pass 2 ran ONLY on seeds 2 & 3 (exact same seeds!)
    assert len(off_seeds) == 3
    assert on_seeds == off_seeds[1:]

    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip().startswith("{")]
    skips = [e for e in events if e["event"] == "ab_skip"]
    pairs = [e for e in events if e["event"] == "ab_pair"]
    bsumm = [e for e in events if e["event"] == "ab_boss_summary"]

    assert len(skips) == 1 and skips[0]["seed"] == off_seeds[0]
    assert len(pairs) == 2
    assert pairs[0]["pair"] == 1 and pairs[0]["door_diff"] == 1 and pairs[0]["cum_gained"] == 1 and pairs[0]["door_hp_saved"] is None
    assert pairs[1]["pair"] == 2 and pairs[1]["door_diff"] == 0 and pairs[1]["cum_off"] == 1 and pairs[1]["cum_on"] == 2 and pairs[1]["door_hp_saved"] == 10
    assert len(bsumm) == 1
    assert bsumm[0]["doors"] == 2 and bsumm[0]["seeds_tried"] == 3
    assert bsumm[0]["gained"] == 1 and bsumm[0]["lost"] == 0 and bsumm[0]["z"] == pytest.approx(1.0)
    assert bsumm[0]["both_won_n"] == 1 and bsumm[0]["both_won_hp_lost_delta_on_minus_off"] == pytest.approx(-10.0)


# =========================================================================== 6. CLI flags & validation


def test_cli_boss_door_flags_and_validation(tmp_path: Path) -> None:
    """Verify CLI exposes --only-boss-act, --stop-after-target-boss, --checkpoint / --checkpoint-fixed,
    and rejects invalid values cleanly."""
    env = dict(os.environ, PYTHONPATH=str(P13V2_PY))
    r = subprocess.run(
        [sys.executable, "-B", "-m", "spire.exit_teacher", "--help"],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    for flag in ("--only-boss-act", "--stop-after-target-boss", "--checkpoint", "--checkpoint-fixed"):
        assert flag in r.stdout, f"missing CLI flag {flag}"

    # Invalid --only-boss-act choice
    r_bad_act = subprocess.run(
        [
            sys.executable, "-B", "-m", "spire.exit_teacher",
            "--run-dir", str(tmp_path), "--host-config", "x.toml", "--removal-ratings", "r.json",
            "--no-shards", "--only-boss-act", "4",
        ],
        capture_output=True, text=True, env=env,
    )
    assert r_bad_act.returncode != 0

    # Missing both --run-dir and --checkpoint
    r_no_src = subprocess.run(
        [
            sys.executable, "-B", "-m", "spire.exit_teacher",
            "--host-config", "x.toml", "--removal-ratings", "r.json", "--no-shards",
        ],
        capture_output=True, text=True, env=env,
    )
    assert r_no_src.returncode != 0
    assert "--run-dir or --checkpoint" in r_no_src.stderr

    # Nonexistent --checkpoint
    r_missing_ckpt = subprocess.run(
        [
            sys.executable, "-B", "-m", "spire.exit_teacher",
            "--checkpoint", str(tmp_path / "does_not_exist.pt"),
            "--host-config", "x.toml", "--removal-ratings", "r.json", "--no-shards",
        ],
        capture_output=True, text=True, env=env,
    )
    assert r_missing_ckpt.returncode != 0
    assert "not found" in r_missing_ckpt.stderr
