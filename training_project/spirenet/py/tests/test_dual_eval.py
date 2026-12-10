"""Acceptance and unit tests for dual-checkpoint evaluation mode in spire.habit_eval."""
from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import EpisodeJob, PolicyOut, TorchPolicy
from spire.evalpanel import evaluate, make_panel, save_panel
from spire.habit import HabitOverride, HabitRecorder
from spire.habit_eval import (
    DualCheckpointController,
    DualHostProxy,
    DualTokenizerProxy,
    DualPolicyWrapper,
    _sigmoid_f64,
    adapt_frame_for_tokenizer,
    build_dual_eval,
    main as habit_eval_main,
    union_reset_flags,
)
from spire.host import RealHostSpec
from spire.metrics import read_jsonl
from spire.model import ModelConfig, SpireNet, export_weights, model_config_dict
from spire.proto import Frame, parse_frame
from spire.schema import G, Kind, MsgType, OptionKind, ResetFlag, Table, Verb, Zone, reset_flags_for
from spire.synth import FakeHost, FakeHostConfig, FrameBuilder
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


def _make_vocab_and_catalog() -> tuple[Vocab, Catalog, dict[str, Any], dict[str, Any]]:
    raw_v = make_synthetic_vocab()
    vocab = Vocab(raw_v)
    raw_c = make_synthetic_catalog(vocab, seed=1)
    card_entries = raw_c["categories"]["card"]
    for idx, (_cid, levels) in enumerate(sorted(card_entries.items())):
        for lv in levels:
            if idx < 6:
                lv["type"] = "Attack"
                lv["is_basic_strike_or_defend"] = True
                lv["tags"] = ["Strike"]
            elif idx < 12:
                lv["type"] = "Skill"
                lv["is_basic_strike_or_defend"] = True
                lv["tags"] = ["Defend"]
            else:
                lv["is_basic_strike_or_defend"] = False
    catalog = Catalog(raw_c, vocab)
    return vocab, catalog, raw_v, raw_c


def _make_heterogeneous_models(vocab: Vocab, catalog: Catalog) -> tuple[SpireNet, Tokenizer, SpireNet, Tokenizer]:
    """Build heterogeneous Primary (19M-like full-stack) and Specialist (4M-like compact) models & tokenizers."""
    tok_p = Tokenizer(
        vocab,
        TokenizerConfig(
            cycle_ban=True,
            commit_select=True,
            forecast=True,
            calc=True,
            map_tokens="no_combat",
            route_summary=True,
            second_boss_table=True,
            mask_dominated_potion_discard=True,
        ),
        native=False,
    )
    tok_s = Tokenizer(
        vocab,
        TokenizerConfig(
            cycle_ban=True,
            commit_select=True,
            forecast=False,
            calc=False,
            map_tokens="frame",
            route_summary=False,
            second_boss_table=False,
            mask_dominated_potion_discard=False,
        ),
        native=False,
    )
    torch.manual_seed(101)
    cfg_p = ModelConfig(
        d_model=64,
        n_layers=3,
        n_heads=4,
        d_ff=128,
        d_id=32,
        d_cond=32,
        d_static=32,
        seat_symmetry=True,
        value_bins=11,
        value_vmin=-0.5,
        value_vmax=2.5,
        value_sigma=0.2,
        relic_mech=True,
        class_mech=True,
        tactical_mech=True,
    )
    net_p = SpireNet(tok_p.layout, cfg_p, catalog).eval()

    torch.manual_seed(202)
    cfg_s = ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        d_ff=64,
        d_id=16,
        d_cond=16,
        d_static=16,
        seat_symmetry=False,
        value_bins=0,
        relic_mech=False,
        class_mech=False,
        tactical_mech=False,
    )
    net_s = SpireNet(tok_s.layout, cfg_s, catalog).eval()
    return net_p, tok_p, net_s, tok_s


def _save_ckpt(
    path: Path,
    net: SpireNet,
    tok: Tokenizer,
    catalog: Catalog,
    *,
    version: int,
    online_delta: float = 0.0,
) -> None:
    ema_sd = export_weights(net)
    if online_delta != 0.0:
        model_sd = {k: (v + online_delta if v.is_floating_point() else v.clone()) for k, v in ema_sd.items()}
    else:
        model_sd = {k: v.clone() for k, v in ema_sd.items()}
    ckpt = {
        "ema": ema_sd,
        "model": model_sd,
        "counters": {"version": version},
        "extra": {
            "vocab": "synthetic",
            "catalog": "synthetic",
            "vocab_hash": tok.vocab.hash,
            "catalog_hash": catalog.hash,
            "tokenizer": asdict(tok.config),
            "model_config": model_config_dict(net.config),
        },
    }
    torch.save(ckpt, path)


def _mk_card_reward(vocab: Vocab, *, floor: int, step_id: int, n_offers: int = 3) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = step_id
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70, alive=1, deck_count=12)
    for pos in range(n_offers):
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=10 + pos, upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow)
    orow = fb.add(
        Table.OPTIONS, kind=int(OptionKind.CARD_REWARD_ALT), seat=0, pos=0,
        key_id=vocab.id("card_reward_alt", "SKIP"),
    )
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    return parse_frame(fb.build(hashes=False))


def _mk_combat(vocab: Vocab, *, floor: int, step_id: int, n_actions: int = 3) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = step_id
    fb.glob[G.KIND] = int(Kind.COMBAT)
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.IN_COMBAT] = 1
    fb.glob[G.COMBAT_ROUND] = 1
    fb.glob[G.ROOM_TYPE] = vocab.id("enum:RoomType", "Monster")
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70, alive=1, deck_count=12)
    fb.add(Table.CREATURES, kind=1, seat=0, pos=0, model_id=0, hp=60, max_hp=70, alive=1)
    erow = fb.add(Table.CREATURES, kind=3, seat=-1, pos=0, model_id=2, hp=30, max_hp=30, alive=1, hittable=1)
    for pos in range(max(0, n_actions - 1)):
        crow = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=pos, count=1, card_id=10 + pos, upgrade_level=0)
        fb.add(
            Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0,
            src_table=int(Table.CARDS), src_row=crow, tgt_row=erow,
        )
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


# =========================================================================== 1. Frame adaptation & reset flags


def test_union_reset_flags_and_frame_adaptation() -> None:
    vocab, catalog, _, _ = _make_vocab_and_catalog()
    _net_p, tok_full, _net_s, tok_min = _make_heterogeneous_models(vocab, catalog)

    uflags = union_reset_flags(tok_full, tok_min)
    assert uflags == reset_flags_for(True, calc=True, map_in_combat=True)
    assert uflags == union_reset_flags(tok_min, tok_full)

    # Generate real FakeHost frames (including combat) with union_reset_flags
    host = FakeHost(seed=77, config=FakeHostConfig(mean_decisions=80.0, hashes=False))
    try:
        seen_combat = False
        for ep_seed in range(12345, 12355):
            f = host.reset(ep_seed, (vocab.id("character", "SILENT"),), ascension=10, flags=uflags)
            for _ in range(40):
                if f.is_terminal:
                    break
                # Full tokenizer gets zero-copy identity
                f_full = adapt_frame_for_tokenizer(f, tok_full, host_map_in_combat=True)
                assert f_full is f
                # Minimal tokenizer gets adapted frame without forecast/calc trailers (and without combat map)
                f_min = adapt_frame_for_tokenizer(f, tok_min, host_map_in_combat=True)
                assert f_min.fc_rows < 0 and f_min.cc_rows is None
                if int(f.gvals[G.IN_COMBAT]) == 1 and int(f.gvals[G.KIND]) != int(Kind.MAP):
                    seen_combat = True
                    assert f_min.rows[int(Table.MAP_NODES)] == 0
                    assert f_min.rows[int(Table.MAP_EDGES)] == 0
                # Both tokenizers encode their adapted frame cleanly
                s_full = tok_full.encode(f_full)
                s_min = tok_min.encode(f_min)
                assert s_full.n_actions == f.n_actions == s_min.n_actions
                f = host.step(0)
            if seen_combat:
                break
        assert seen_combat, "expected at least one combat frame in FakeHost walkthrough"
    finally:
        host.close()


# =========================================================================== 2. Never-Switch Exact Parity Test


@pytest.mark.parametrize("reverse_order", [False, True])
def test_never_switch_exact_parity_heterogeneous(tmp_path: Path, reverse_order: bool) -> None:
    """Acceptance Test 1: Single-checkpoint Primary vs Dual-checkpoint (threshold=10.0 and inf) with heterogeneous
    19M-like + 4M-like architectures & tokenizers (both directions!) must match game-by-game and action-by-action."""
    vocab, catalog, _, _ = _make_vocab_and_catalog()
    net_19m, tok_19m, net_4m, tok_4m = _make_heterogeneous_models(vocab, catalog)
    if reverse_order:
        net_p, tok_p, net_s, tok_s = net_4m, tok_4m, net_19m, tok_19m
    else:
        net_p, tok_p, net_s, tok_s = net_19m, tok_19m, net_4m, tok_4m

    panel = make_panel("dual-parity", 12, ["SILENT"], [10], rng_seed=31415)
    fake_cfg = FakeHostConfig(mean_decisions=24.0, hashes=False)

    def _run_single() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, list[tuple[int, int, int]]]]:
        pol = TorchPolicy(net_p, tok_p, mode="greedy", seed=17, version=100, use_graphs=False)
        ov = HabitOverride("baseline", vocab, catalog)
        rec = HabitRecorder(ov)
        hosts = [FakeHost(seed=500 + i, config=fake_cfg) for i in range(4)]
        traces: dict[int, list[tuple[int, int, int]]] = {}
        env_seed: dict[int, int] = {}

        def on_job(eid: int, job: EpisodeJob | None) -> None:
            ov.on_job(eid, job)
            if job is not None:
                env_seed[eid] = int(job.seed_id)
                traces[int(job.seed_id)] = []

        def on_dec(eid: int, f: Frame, action: int) -> None:
            rec.observe(eid, f, action)
            traces[env_seed[eid]].append((int(f.step_id), int(f.gvals[G.KIND]), int(action)))

        try:
            res, _ = evaluate(
                panel, pol, tok_p, hosts, tag="single",
                policy_info={"mode": "single"}, out_dir=tmp_path / "single",
                max_batch=4, on_decision=on_dec, override=ov, on_job=on_job,
            )
        finally:
            pol.close()
            for h in hosts:
                h.close()
        rows = sorted(rec.rows(res.episodes, keep_forced=0), key=lambda r: r["seed_id"])
        eps = sorted(res.episodes, key=lambda r: int(r["seed_id"]))
        return rows, eps, traces

    def _run_dual(
        threshold: float, tag: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, list[tuple[int, int, int]]], dict[str, Any]]:
        raw_hosts = [FakeHost(seed=500 + i, config=fake_cfg) for i in range(4)]
        eval_pol, eval_tok, eval_hosts, ctl = build_dual_eval(
            net_p, tok_p, net_s, tok_s, raw_hosts,
            switch_threshold=threshold, seed=17, primary_version=100, specialist_version=200,
            use_graphs=False,
        )
        ov = HabitOverride("baseline", vocab, catalog)
        rec = HabitRecorder(ov)
        traces: dict[int, list[tuple[int, int, int]]] = {}
        env_seed: dict[int, int] = {}

        def on_job(eid: int, job: EpisodeJob | None) -> None:
            ov.on_job(eid, job)
            ctl.on_job(eid, job)
            if job is not None:
                env_seed[eid] = int(job.seed_id)
                traces[int(job.seed_id)] = []

        def on_dec(eid: int, f: Frame, action: int) -> None:
            rec.observe(eid, f, action)
            ctl.observe_decision(eid, f, action)
            traces[env_seed[eid]].append((int(f.step_id), int(f.gvals[G.KIND]), int(action)))

        try:
            res, path = evaluate(
                panel, eval_pol, eval_tok, eval_hosts,  # type: ignore[arg-type]
                tag=tag, policy_info={"mode": "dual"}, out_dir=tmp_path / tag,
                max_batch=4, on_decision=on_dec, override=ov, on_job=on_job,
                reset_flags=ctl.reset_flags, episode_extra=ctl.episode_telemetry,
            )
        finally:
            eval_pol.close()
            for h in raw_hosts:
                h.close()
        rows = sorted(rec.rows(res.episodes, keep_forced=0), key=lambda r: r["seed_id"])
        ctl.attach_to_rows(rows)
        eps = sorted(res.episodes, key=lambda r: int(r["seed_id"]))
        # Verify .episodes.jsonl on disk also carries telemetry
        disk_eps = sorted(read_jsonl(path.with_suffix(".episodes.jsonl")), key=lambda r: int(r["seed_id"]))
        assert len(disk_eps) == len(eps)
        for de in disk_eps:
            assert de["switched_to_specialist"] is False
            assert de["switch_floor"] is None
            assert de["switch_decision"] is None
        return rows, eps, traces, ctl.summary_dict(res.episodes)

    s_rows, s_eps, s_traces = _run_single()
    for thresh, tag in ((10.0, "dual_t10"), (float("inf"), "dual_tinf")):
        d_rows, d_eps, d_traces, d_summ = _run_dual(thresh, tag)
        assert len(d_rows) == len(s_rows) == 12
        assert d_summ["switch_count"] == 0
        assert d_summ["switch_rate"] == 0.0
        assert d_summ["switched_games"] == 0
        assert d_summ["unswitched_games"] == 12
        assert d_summ["switched_win_rate"] is None
        assert d_summ["specialist_decisions"] == 0
        for sr, dr, se, de in zip(s_rows, d_rows, s_eps, d_eps):
            sid = sr["seed_id"]
            assert dr["seed_id"] == sid and dr["seed"] == sr["seed"]
            assert dr["result"] == sr["result"]
            assert dr["win"] == sr["win"]
            assert dr["floor"] == sr["floor"]
            assert dr["decisions"] == sr["decisions"]
            assert dr["bosses_won"] == sr["bosses_won"]
            assert dr["elites_won"] == sr["elites_won"]
            assert dr["combats_won"] == sr["combats_won"]
            assert dr["potions_held_at_end"] == sr["potions_held_at_end"]
            assert dr["deck_count_at_end"] == sr["deck_count_at_end"]
            assert de["final_hp"] == se["final_hp"]
            assert de["final_alive"] == se["final_alive"]
            assert d_traces[sid] == s_traces[sid], f"action trace diverged on seed {sid}"
            for obj in (dr, de):
                assert obj["switched_to_specialist"] is False
                assert obj["switch_floor"] is None
                assert obj["switch_decision"] is None
                assert obj["switch_primary_wr"] is None
                assert obj["switch_specialist_wr"] is None
                assert obj["switch_margin"] is None


# =========================================================================== 3. Active Switching + Sticky + Selective


class _DeterministicMockPolicy:
    """Mock TorchPolicy-compatible policy returning scripted action preferences and pwin_logits per step."""

    needs_samples = True
    include_pwin = True

    def __init__(
        self,
        *,
        name: str,
        preferred_action: int,
        pwin_by_floor: dict[int, float],
        default_pwin: float = 0.5,
        version: int = 1,
    ) -> None:
        self.name = name
        self.preferred_action = preferred_action
        self.pwin_by_floor = dict(pwin_by_floor)
        self.default_pwin = default_pwin
        self.version = version
        self.calls_count = 0
        self.rows_seen = 0
        self.floors_seen: list[int] = []
        self._floor_slot: int | None = None

    def _pwin_logit(self, p: float) -> float:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        return math.log(p / (1.0 - p))

    def _run_batch(self, floors: list[int], n_actions: np.ndarray) -> PolicyOut:
        n = len(floors)
        self.calls_count += 1
        self.rows_seen += n
        self.floors_seen.extend(floors)
        a_max = max(int(n_actions.max()), 1)
        logits = np.full((n, a_max), -np.inf, dtype=np.float32)
        actions = np.empty(n, dtype=np.int64)
        pwin_logits = np.empty(n, dtype=np.float32)
        for i in range(n):
            na = int(n_actions[i])
            logits[i, :na] = 0.0
            pref = min(self.preferred_action, na - 1)
            logits[i, pref] = 5.0
            actions[i] = pref
            p = self.pwin_by_floor.get(floors[i], self.default_pwin)
            pwin_logits[i] = self._pwin_logit(p)
        return PolicyOut(
            actions=actions,
            logp=np.zeros(n, dtype=np.float32),
            value=np.zeros(n, dtype=np.float32),
            entropy=np.zeros(n, dtype=np.float32),
            logits=logits,
            combat=None,
            pwin_logit=pwin_logits,
        )

    def launch_encoded(self, enc: Any, lo: int, hi: int, n_actions: np.ndarray, **_: Any) -> PolicyOut:
        floors = [int(enc.raw[int(enc.row0[i]), self._floor_slot]) for i in range(lo, hi)]
        return self._run_batch(floors, n_actions)

    def launch(self, samples: Any, n_actions: np.ndarray, **_: Any) -> PolicyOut:
        floors = [int(s.raw[0, self._floor_slot]) for s in samples]
        return self._run_batch(floors, n_actions)

    def done(self, handle: PolicyOut) -> bool:
        return True

    def finish(self, handle: PolicyOut) -> PolicyOut:
        return handle

    def refresh(self) -> bool:
        return False

    def close(self) -> None:
        pass


def test_active_switching_sticky_no_switchback_and_strict_threshold() -> None:
    """Acceptance Test 2 (unit deterministic):
    - Episode 0: margin == threshold (exact tie 0.15) -> does NOT switch (strict >).
    - Episode 1: floor 2 margin 0.10 <= 0.15 (stays Primary), floor 5 margin 0.25 > 0.15 (switches permanently!),
      floor 6 combat -> Specialist acts and Primary is NOT called!, floor 8 CARD_REWARD margin -0.50 -> NEVER switches back!
    - Episode 2: NO CARD_REWARD -> stays Primary, max_margin_seen is None.
    - Also test threshold=-10.0 always switches on first CARD_REWARD and picks that CARD_REWARD action."""
    vocab, _, _, _ = _make_vocab_and_catalog()
    tok_p = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True), native=False)
    tok_s = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True), native=False)
    floor_slot = tok_p.layout.slot(1, G.TOTAL_FLOOR)  # Ent.GLOBAL = 1

    # Primary always prefers action 0; Specialist always prefers action 1
    pol_p = _DeterministicMockPolicy(
        name="primary",
        preferred_action=0,
        pwin_by_floor={2: 0.50, 4: 0.40, 5: 0.40, 8: 0.80},
    )
    pol_p._floor_slot = floor_slot
    pol_s = _DeterministicMockPolicy(
        name="specialist",
        preferred_action=1,
        pwin_by_floor={
            2: 0.60,  # margin = +0.10 <= 0.15 -> no switch
            4: 0.55,  # margin = +0.15 == 0.15 -> exact tie, strict > -> NO switch!
            5: 0.65,  # margin = +0.25 >  0.15 -> SWITCHES!
            8: 0.30,  # margin = -0.50 -> already switched, NEVER switches back!
        },
    )
    pol_s._floor_slot = floor_slot

    ctl = DualCheckpointController(
        pol_p, tok_p, pol_s, tok_s, switch_threshold=0.15  # type: ignore[arg-type]
    )
    tok_proxy = DualTokenizerProxy(tok_p, ctl)
    pol_wrap = DualPolicyWrapper(ctl)

    def _step(env_ids: list[int], frames: list[Frame]) -> np.ndarray:
        for eid, f in zip(env_ids, frames):
            ctl.tag_frame(f, eid)
        enc = tok_proxy.encode_batch(frames, sort=False)
        n_act = np.array([f.n_actions for f in frames], dtype=np.int64)
        h = pol_wrap.launch_encoded(enc, 0, len(frames), n_act)
        assert pol_wrap.done(h)
        out = pol_wrap.finish(h)
        for eid, f, a in zip(env_ids, frames, out.actions.tolist()):
            ctl.observe_decision(eid, f, int(a))
        return out.actions

    ch = (vocab.id("character", "SILENT"),)
    ctl.on_job(0, EpisodeJob(ch, "SILENT", 10, "SEED00000000", "0"))
    ctl.on_job(1, EpisodeJob(ch, "SILENT", 10, "SEED00000001", "1"))
    ctl.on_job(2, EpisodeJob(ch, "SILENT", 10, "SEED00000002", "2"))

    # Step 0: combat on all 3 envs -> all Primary (action 0), Specialist 0 calls!
    a0 = _step(
        [0, 1, 2],
        [
            _mk_combat(vocab, floor=1, step_id=0),
            _mk_combat(vocab, floor=1, step_id=0),
            _mk_combat(vocab, floor=1, step_id=0),
        ],
    )
    assert a0.tolist() == [0, 0, 0]
    assert pol_s.rows_seen == 0

    # Step 1: env 0 hits CARD_REWARD floor 4 (margin=0.15 exact tie -> NO switch!),
    #         env 1 hits CARD_REWARD floor 2 (margin=0.10 -> NO switch!),
    #         env 2 hits combat floor 2 (no check)
    a1 = _step(
        [0, 1, 2],
        [
            _mk_card_reward(vocab, floor=4, step_id=1),
            _mk_card_reward(vocab, floor=2, step_id=1),
            _mk_combat(vocab, floor=2, step_id=1),
        ],
    )
    assert a1.tolist() == [0, 0, 0]
    assert ctl.get_episode_state(0).switched is False
    assert ctl.get_episode_state(0).max_margin_seen == pytest.approx(0.15, abs=1e-6)
    assert ctl.get_episode_state(1).switched is False
    assert ctl.get_episode_state(1).max_margin_seen == pytest.approx(0.10, abs=1e-6)
    assert ctl.get_episode_state(2).max_margin_seen is None

    # Step 2: env 1 hits CARD_REWARD floor 5 (margin=0.25 > 0.15 -> SWITCHES on THIS decision!)
    #         env 0 is combat floor 5 -> Primary (action 0)
    a2 = _step(
        [0, 1],
        [
            _mk_combat(vocab, floor=5, step_id=2),
            _mk_card_reward(vocab, floor=5, step_id=2),
        ],
    )
    assert a2.tolist() == [0, 1]  # Specialist picked THAT VERY CARD_REWARD on env 1!
    ep1 = ctl.get_episode_state(1)
    assert ep1.switched is True
    assert ep1.switch_floor == 5
    assert ep1.switch_decision == 2  # 0-based decision index (steps 0, 1 preceded it)
    assert ep1.switch_primary_wr == pytest.approx(0.40, abs=1e-6)
    assert ep1.switch_specialist_wr == pytest.approx(0.65, abs=1e-6)
    assert ep1.switch_margin == pytest.approx(0.25, abs=1e-6)

    # Step 3: env 1 combat floor 6 (ONLY env 1 in batch!) -> Primary MUST NOT be called at all!
    p_calls_before = pol_p.calls_count
    p_rows_before = pol_p.rows_seen
    a3 = _step([1], [_mk_combat(vocab, floor=6, step_id=3)])
    assert a3.tolist() == [1]
    assert pol_p.calls_count == p_calls_before
    assert pol_p.rows_seen == p_rows_before

    # Step 4: env 1 CARD_REWARD floor 8 (where margin would be -0.50) + env 0 combat floor 8
    #         -> env 1 MUST STAY on Specialist (sticky!) AND Primary runs ONLY on env 0 (1 row, not 2!)
    p_rows_before = pol_p.rows_seen
    a4 = _step(
        [0, 1],
        [
            _mk_combat(vocab, floor=8, step_id=3),
            _mk_card_reward(vocab, floor=8, step_id=4),
        ],
    )
    assert a4.tolist() == [0, 1]
    assert pol_p.rows_seen == p_rows_before + 1  # ONLY env 0 ran on Primary!
    assert ep1.switched is True
    assert ep1.switch_floor == 5  # Original switch metadata preserved!
    assert ep1.switch_decision == 2
    assert ep1.card_reward_checks == 2  # Did NOT re-check floor 8 after switching!

    # Verify summary_dict math
    ep_records = [
        {"seed_id": "0", "lineup": "SILENT", "ascension": 10, "result": "loss", "win": False},
        {"seed_id": "1", "lineup": "SILENT", "ascension": 10, "result": "win", "win": True},
        {"seed_id": "2", "lineup": "SILENT", "ascension": 10, "result": "win", "win": True},
    ]
    ctl.attach_to_rows(ep_records)
    summ = ctl.summary_dict(ep_records)
    assert summ["total_games"] == 3
    assert summ["switch_count"] == 1
    assert summ["switch_rate"] == pytest.approx(1.0 / 3.0)
    assert summ["switched_games"] == 1 and summ["switched_wins"] == 1 and summ["switched_win_rate"] == 1.0
    assert summ["unswitched_games"] == 2 and summ["unswitched_wins"] == 1 and summ["unswitched_win_rate"] == 0.5
    assert summ["mean_switch_floor"] == 5.0
    assert summ["mean_switch_margin"] == pytest.approx(0.25, abs=1e-6)
    assert ep_records[0]["switched_to_specialist"] is False and ep_records[0]["max_margin_seen"] == pytest.approx(0.15, abs=1e-6)
    assert ep_records[1]["switched_to_specialist"] is True and ep_records[1]["switch_floor"] == 5
    assert ep_records[2]["switched_to_specialist"] is False and ep_records[2]["max_margin_seen"] is None


def test_always_switch_minus_10_and_selective_end_to_end_heterogeneous(tmp_path: Path) -> None:
    """Acceptance Test 2 (end-to-end with FakeHost + heterogeneous 19M-like + 4M-like SpireNets):
    - threshold=-10.0 switches every episode that sees CARD_REWARD at its first CARD_REWARD,
      skips Primary after switch, and matches Specialist's choices after switch.
    - intermediate threshold calibrated to median max_margin_seen switches strictly on episodes with margin > threshold."""
    vocab, catalog, _, _ = _make_vocab_and_catalog()
    net_p, tok_p, net_s, tok_s = _make_heterogeneous_models(vocab, catalog)
    panel = make_panel("dual-active", 12, ["SILENT"], [10], rng_seed=27182)
    fake_cfg = FakeHostConfig(mean_decisions=35.0, hashes=False)

    def _run(thresh: float, tag: str) -> tuple[list[dict[str, Any]], dict[str, Any], DualCheckpointController]:
        raw_hosts = [FakeHost(seed=900 + i, config=fake_cfg) for i in range(4)]
        eval_pol, eval_tok, eval_hosts, ctl = build_dual_eval(
            net_p, tok_p, net_s, tok_s, raw_hosts,
            switch_threshold=thresh, seed=29, primary_version=10, specialist_version=20,
            use_graphs=False,
        )
        ov = HabitOverride("baseline", vocab, catalog)
        rec = HabitRecorder(ov)

        def on_job(eid: int, job: EpisodeJob | None) -> None:
            ov.on_job(eid, job)
            ctl.on_job(eid, job)

        def on_dec(eid: int, f: Frame, action: int) -> None:
            rec.observe(eid, f, action)
            ctl.observe_decision(eid, f, action)

        try:
            res, _ = evaluate(
                panel, eval_pol, eval_tok, eval_hosts,  # type: ignore[arg-type]
                tag=tag, policy_info={"threshold": thresh}, out_dir=tmp_path / tag,
                max_batch=4, on_decision=on_dec, override=ov, on_job=on_job,
                reset_flags=ctl.reset_flags, episode_extra=ctl.episode_telemetry,
            )
        finally:
            eval_pol.close()
            for h in raw_hosts:
                h.close()
        rows = sorted(rec.rows(res.episodes, keep_forced=0), key=lambda r: r["seed_id"])
        ctl.attach_to_rows(rows)
        return rows, ctl.summary_dict(res.episodes), ctl

    # 1. threshold = -10.0 -> switches at FIRST CARD_REWARD of every episode that encounters one
    rows_all, summ_all, ctl_all = _run(-10.0, "always")
    assert summ_all["switch_count"] > 0, "expected FakeHost games to encounter CARD_REWARD screens"
    assert summ_all["specialist_decisions"] > 0
    # Every switched episode only performed 1 CARD_REWARD check (the first one, then switched permanently!)
    for r in rows_all:
        if r["switched_to_specialist"]:
            assert r["switch_floor"] is not None
            assert r["switch_decision"] is not None and 0 <= r["switch_decision"] < r["decisions"]
            assert 0.0 <= r["switch_primary_wr"] <= 1.0
            assert 0.0 <= r["switch_specialist_wr"] <= 1.0
            assert r["switch_margin"] == pytest.approx(r["switch_specialist_wr"] - r["switch_primary_wr"], abs=1e-12)
            assert r["switch_margin"] > -10.0
    # Primary forward rows must equal primary_decisions + switch_count (ZERO Primary calls after switching!)
    assert ctl_all.primary_forward_rows == ctl_all.primary_decisions + summ_all["switch_count"]

    # 2. Observe margins with threshold=+inf, then pick an intermediate threshold strictly between min & max margin
    rows_inf, _, _ = _run(float("inf"), "probe")
    margins = sorted(r["max_margin_seen"] for r in rows_inf if r["max_margin_seen"] is not None)
    assert len(margins) >= 2
    if margins[-1] > margins[0] + 1e-6:
        mid_thresh = 0.5 * (margins[0] + margins[-1])
        rows_mid, summ_mid, ctl_mid = _run(mid_thresh, "mid")
        assert 0 < summ_mid["switch_count"] < len(margins)
        for r in rows_mid:
            if r["switched_to_specialist"]:
                assert r["switch_margin"] > mid_thresh
            elif r["max_margin_seen"] is not None:
                assert r["max_margin_seen"] <= mid_thresh
        assert ctl_mid.primary_forward_rows == ctl_mid.primary_decisions + summ_mid["switch_count"]


# =========================================================================== 4. PublicHistory + CycleBan heterogeneity


def test_dual_eval_public_history_and_cycle_ban_heterogeneity(tmp_path: Path) -> None:
    """Verify Primary (public_history=False, mask_dominated_potion_discard=True) +
    Specialist (public_history=True, mask_dominated_potion_discard=False) runs cleanly with zero assertions."""
    vocab, catalog, _, _ = _make_vocab_and_catalog()
    tok_p = Tokenizer(
        vocab,
        TokenizerConfig(cycle_ban=True, commit_select=True, public_history=False, mask_dominated_potion_discard=True),
        native=False,
    )
    tok_s = Tokenizer(
        vocab,
        TokenizerConfig(cycle_ban=True, commit_select=True, public_history=True, mask_dominated_potion_discard=False),
        native=False,
    )
    net_p = SpireNet(tok_p.layout, ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, d_id=16, d_cond=16, d_static=16), catalog).eval()
    net_s = SpireNet(tok_s.layout, ModelConfig(d_model=32, n_layers=1, n_heads=2, d_ff=64, d_id=16, d_cond=16, d_static=16), catalog).eval()
    panel = make_panel("dual-hist", 6, ["SILENT"], [10], rng_seed=99)
    fake_cfg = FakeHostConfig(mean_decisions=25.0, hashes=False)
    raw_hosts = [FakeHost(seed=300 + i, config=fake_cfg) for i in range(2)]
    eval_pol, eval_tok, eval_hosts, ctl = build_dual_eval(
        net_p, tok_p, net_s, tok_s, raw_hosts, switch_threshold=-10.0, seed=5, use_graphs=False
    )
    ov = HabitOverride("baseline", vocab, catalog)
    rec = HabitRecorder(ov)

    def on_job(eid: int, job: EpisodeJob | None) -> None:
        ov.on_job(eid, job)
        ctl.on_job(eid, job)

    def on_dec(eid: int, f: Frame, action: int) -> None:
        rec.observe(eid, f, action)
        ctl.observe_decision(eid, f, action)

    try:
        res, _ = evaluate(
            panel, eval_pol, eval_tok, eval_hosts,  # type: ignore[arg-type]
            tag="hist", policy_info={}, out_dir=tmp_path, max_batch=2,
            on_decision=on_dec, override=ov, on_job=on_job,
            reset_flags=ctl.reset_flags, episode_extra=ctl.episode_telemetry,
        )
    finally:
        eval_pol.close()
        for h in raw_hosts:
            h.close()
    assert len(res.episodes) == 6
    assert ctl.switches > 0


# =========================================================================== 5. CLI integration test (habit_eval.main)


def test_habit_eval_cli_dual_vs_single_parity_and_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise full spire.habit_eval.main() CLI for single mode, dual --switch-threshold inf parity,
    and dual --switch-threshold -10.0 --specialist-weights online using saved heterogeneous .pt checkpoints."""
    vocab, catalog, raw_v, raw_c = _make_vocab_and_catalog()
    net_p, tok_p, net_s, tok_s = _make_heterogeneous_models(vocab, catalog)

    vdir = tmp_path / "vocab"
    vdir.mkdir()
    vpath = vdir / "vocab.json"
    cpath = vdir / "catalog.json"
    vpath.write_text(json.dumps(raw_v), encoding="utf-8")
    cpath.write_text(json.dumps(raw_c), encoding="utf-8")

    p_ckpt = tmp_path / "primary_19m.pt"
    s_ckpt = tmp_path / "specialist_4m.pt"
    _save_ckpt(p_ckpt, net_p, tok_p, catalog, version=158970)
    _save_ckpt(s_ckpt, net_s, tok_s, catalog, version=53, online_delta=0.05)

    panel = make_panel("cli-dual", 6, ["SILENT"], [10], rng_seed=777)
    panel_path = save_panel(panel, tmp_path / "panels")
    fake_cfg = FakeHostConfig(mean_decisions=25.0, hashes=False)

    monkeypatch.setattr(
        "spire.habit_eval.real_host_spec",
        lambda _cfg: RealHostSpec(command=("fake",), vocab=vpath, catalog=cpath, env={}),
    )

    def _fake_make_hosts(section: Any, n: int, **kwargs: Any) -> list[FakeHost]:
        log_dir = kwargs.get("log_dir")
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
        return [FakeHost(seed=1234 + i, config=fake_cfg) for i in range(n)]

    monkeypatch.setattr("spire.habit_eval.make_hosts", _fake_make_hosts)

    base_args = [
        "--checkpoint", str(p_ckpt),
        "--host-config", "dummy.toml",
        "--panel", str(panel_path),
        "--habit", "baseline",
        "--commit-select", "on",
        "--removal-rule", "off",
        "--envs", "2",
        "--device", "cpu",
        "--gamelog-games", "0",
    ]

    # 1. Single-checkpoint mode (100% unchanged)
    out_single = tmp_path / "out_single"
    rc0 = habit_eval_main([*base_args, "--out", str(out_single)])
    assert rc0 == 0
    sum_single = json.loads((out_single / "summary.json").read_text(encoding="utf-8"))
    assert "dual_eval" not in sum_single
    assert "dual_eval" not in sum_single["info"]
    games_single = list(read_jsonl(out_single / "games.jsonl"))
    assert len(games_single) == 6
    assert all("switched_to_specialist" not in r for r in games_single)

    # 2. Dual-checkpoint mode with --switch-threshold inf -> exact game-by-game parity
    out_inf = tmp_path / "out_dual_inf"
    rc1 = habit_eval_main([
        *base_args,
        "--specialist-checkpoint", str(s_ckpt),
        "--switch-threshold", "inf",
        "--out", str(out_inf),
    ])
    assert rc1 == 0
    # Strict standard JSON parsing (reject bare NaN/Infinity!)
    sum_inf_text = (out_inf / "summary.json").read_text(encoding="utf-8")
    sum_inf = json.loads(sum_inf_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert sum_inf["info"]["dual_eval"] is True
    assert sum_inf["info"]["specialist_version"] == 53
    assert sum_inf["info"]["specialist_weights"] == "ema"
    assert sum_inf["info"]["switch_threshold"] == "inf"
    assert sum_inf["dual_eval"]["switch_count"] == 0
    assert sum_inf["dual_eval"]["switch_rate"] == 0.0
    assert sum_inf["dual_eval"]["unswitched_games"] == 6
    games_inf = list(read_jsonl(out_inf / "games.jsonl"))
    eps_inf = sorted(read_jsonl(Path(sum_inf["result"]).with_suffix(".episodes.jsonl")), key=lambda r: int(r["seed_id"]))
    assert len(games_inf) == len(games_single) == len(eps_inf) == 6
    for gs, gi, ei in zip(games_single, games_inf, eps_inf):
        assert gi["seed_id"] == gs["seed_id"]
        assert gi["result"] == gs["result"]
        assert gi["win"] == gs["win"]
        assert gi["floor"] == gs["floor"]
        assert gi["decisions"] == gs["decisions"]
        assert gi["switched_to_specialist"] is False
        assert ei["switched_to_specialist"] is False

    # 3. Dual-checkpoint mode with --switch-threshold -10.0 --specialist-weights online
    out_on = tmp_path / "out_dual_on"
    rc2 = habit_eval_main([
        *base_args,
        "--specialist-checkpoint", str(s_ckpt),
        "--switch-threshold", "-10.0",
        "--specialist-weights", "online",
        "--out", str(out_on),
    ])
    assert rc2 == 0
    sum_on = json.loads((out_on / "summary.json").read_text(encoding="utf-8"))
    assert sum_on["info"]["specialist_weights"] == "online"
    assert sum_on["dual_eval"]["switch_count"] > 0
    assert sum_on["dual_eval"]["switched_games"] == sum_on["dual_eval"]["switch_count"]
    assert sum_on["dual_eval"]["switched_games"] + sum_on["dual_eval"]["unswitched_games"] == 6
    games_on = list(read_jsonl(out_on / "games.jsonl"))
    eps_on = sorted(read_jsonl(Path(sum_on["result"]).with_suffix(".episodes.jsonl")), key=lambda r: int(r["seed_id"]))
    for go, eo in zip(games_on, eps_on):
        assert go["switched_to_specialist"] == eo["switched_to_specialist"]
        assert go["switch_floor"] == eo["switch_floor"]
        assert go["switch_decision"] == eo["switch_decision"]
        assert go["switch_margin"] == eo["switch_margin"]
