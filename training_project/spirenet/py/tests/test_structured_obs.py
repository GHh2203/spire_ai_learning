"""Structured Obs end-to-end tests: Table 20 wire parsing, C/NumPy/Ref parity, AoE per-target binding,
FORECAST hierarchical candidate-move grouping, Table 20 STRUCT_REF roles, zero-init migration (4M & 19M),
AdamW state preservation, CUDA GraphRunner, and bidirectional real-frame regressions."""
from __future__ import annotations

import dataclasses
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire import tokenize as T
from spire.evalpanel import load_policy_net
from spire.learner import Learner, PPOConfig, _param_groups
from spire.model import OUTPUT_KEYS, GraphRunner, ModelConfig, SpireNet, model_config_dict
from spire.proto import fnv1a32, frame_problems, parse_frame, struct_ref_problems
from spire.schema import (
    DECISION_KINDS,
    DIR_STRIDE,
    STRUCT_REF_MAX_ROWS,
    STRUCT_REF_N_COLS,
    STRUCT_REF_TABLE,
    WORD,
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    ForecastCol,
    FrameFlag,
    G,
    H,
    Kind,
    OptionCol,
    OptionKind,
    PowerCol,
    RelicCol,
    ResetFlag,
    SchemaError,
    StructRefCol,
    StructRefRole,
    Table,
    VarCol,
    Verb,
    Zone,
    n_tables_for,
    reset_flags_for,
)
from spire.structured_obs_migration import (
    migrate_checkpoint,
    migrate_structured_obs_optimizer,
    migrate_structured_obs_weights,
    structured_obs_added_keys,
)
from spire.synth import FrameBuilder, FrameGen, keep_trailers
from spire.tokenize import Ent, Tokenizer, TokenizerConfig, _frame_bytes
from spire.tokenize_ref import encode_reference
from spire.train import ModelSection, TrainConfig, config_dict
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=48, n_layers=2, n_heads=4, d_ff=96, d_id=16, d_cond=16, d_static=32)


def _append_struct_refs(payload: bytes, rows: np.ndarray) -> bytes:
    """Append a Table 20 (STRUCT_REF, 7 cols) trailer to an existing frame without Table 20 or HDRAW."""
    f = parse_frame(payload)
    assert f.sr_rows < 0 and f.hd_rows < 0
    arr = np.asarray(rows, dtype="<i4").reshape(-1, STRUCT_REF_N_COLS)
    w = np.frombuffer(payload, dtype="<i4").copy()
    pos = w.size
    h = fnv1a32(arr.tobytes())
    h_i32 = h - (1 << 32) if h >= (1 << 31) else h
    entry = np.array([STRUCT_REF_TABLE, arr.shape[0], STRUCT_REF_N_COLS, (pos + DIR_STRIDE) * WORD, h_i32], dtype="<i4")
    out = np.concatenate([w, entry, arr.ravel()])
    out[H.FRAME_BYTES] = out.nbytes
    out[H.N_TABLES] = int(w[H.N_TABLES]) + 1
    return out.tobytes()


def _activate_zero_init(net: SpireNet, seed: int = 123, std: float = 0.25) -> None:
    """Fill zero-initialized StructuredObs output projections with deterministic non-zero weights for sensitivity tests."""
    assert net.structured_obs is not None
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for rel_name in net.structured_obs.zero_init_param_names:
            p = dict(net.structured_obs.named_parameters())[rel_name]
            p.copy_(torch.empty(p.shape, dtype=p.dtype).normal_(0.0, std, generator=g).to(p.device))


def _assert_bit_exact(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> None:
    for k in OUTPUT_KEYS:
        assert torch.equal(a[k], b[k]), f"{k} mismatch: max_diff={(a[k] - b[k]).abs().max()}"


def _max_logit_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], n_act: int) -> float:
    return float((a["logits"][0, :n_act] - b["logits"][0, :n_act]).abs().max().item())


def _run_with_repr(net: SpireNet, batch: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    with torch.inference_mode():
        out, h, _ = net._forward(batch)
    return out, h


def _max_repr_diff(h1: torch.Tensor, h2: torch.Tensor) -> float:
    return float((h1 - h2).abs().max().item())


# --------------------------------------------------------------------------- 1. Wire parsing & flags


def test_schema_constants_and_reset_flags() -> None:
    assert int(ResetFlag.KNOWN_DRAW_POSITIONS) == 1 << 11 == 2048
    assert int(ResetFlag.STRUCTURED_REFS) == 1 << 12 == 4096
    assert STRUCT_REF_TABLE == 20
    assert STRUCT_REF_N_COLS == len(StructRefCol) == 7
    assert STRUCT_REF_MAX_ROWS == 128
    assert [int(r) for r in StructRefRole] == [1, 2, 3, 4, 5, 6, 7]

    base = int(ResetFlag.AUTO_SINGLE | ResetFlag.UPGRADE_PREVIEWS | ResetFlag.TARGET_PREVIEWS)
    assert reset_flags_for(False, base) == base
    assert reset_flags_for(True, base, calc=True, map_in_combat=True, structured_obs=False) == base | 256 | 512 | 2
    assert reset_flags_for(True, base, calc=True, map_in_combat=True, structured_obs=True) == base | 256 | 512 | 2 | 4096
    assert reset_flags_for(False, base | 4096, structured_obs=False) == base


@pytest.mark.parametrize("fc", [False, True])
@pytest.mark.parametrize("calc", [False, True])
@pytest.mark.parametrize("sr", [False, True])
@pytest.mark.parametrize("hd", [False, True])
def test_trailer_chain_all_combinations(gen: FrameGen, fc: bool, calc: bool, sr: bool, hd: bool) -> None:
    """Every combination of FORECAST / CALC / STRUCT_REF (tid=20, ncols=7) / HDRAW (tid=20, ncols=3) parses cleanly."""
    rng = np.random.default_rng(100 + fc * 8 + calc * 4 + sr * 2 + hd)
    flags = reset_flags_for(fc, calc=calc, structured_obs=sr) | (int(ResetFlag.HIDDEN) if hd else 0)
    for _ in range(5):
        ctx = gen.random_ctx(rng, 2, size="typical")
        ctx.reset_flags = flags
        p = gen.frame(rng, Kind.COMBAT, ctx)
        f = parse_frame(p, verify_hashes=True)
        assert int(f.words[H.N_TABLES]) == n_tables_for(fc, calc, hd, sr)
        assert (f.forecast is not None) == fc
        assert (f.cc_rows is not None) == calc
        assert (f.struct_refs is not None) == sr
        assert (f.hdraw is not None) == hd
        assert frame_problems(f) == []
        # keep_trailers round-trip
        q = keep_trailers(p, forecast=fc, calc=calc, hidden=hd, structured_obs=sr)
        assert q == p
        if sr:
            assert f.struct_refs.shape[1] == STRUCT_REF_N_COLS
            assert struct_ref_problems(f) == []
            # Elided frame rebuild preserves Table 20 + HDRAW identically
            f.flags |= int(FrameFlag.ELIDED)
            assert bytes(_frame_bytes(f)) == p


def test_struct_ref_parse_rejects_corrupt(gen: FrameGen) -> None:
    rng = np.random.default_rng(7)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = reset_flags_for(True, calc=True, structured_obs=True)
    # Build guaranteed non-empty STRUCT_REF frame
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS] = int(Kind.EVENT), 1
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=-1, alive=1)
    b.add(Table.OPTIONS, kind=int(OptionKind.EVENT_OPTION), seat=0, pos=0, key_id=2)
    b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=0, tgt_row=-1)
    b.struct_refs = np.array([[int(Table.OPTIONS), 0, int(StructRefRole.OPTION_CARD_TYPE), 3, 0, 0, 1]], np.int64)
    p = b.build(hashes=True)
    f = parse_frame(p, verify_hashes=True)
    assert f.struct_refs is not None and f.struct_refs.shape == (1, 7)

    # Corrupt hash
    bad = bytearray(p)
    bad[-4] ^= 1
    with pytest.raises(SchemaError):
        parse_frame(bad, verify_hashes=True)

    # Corrupt ncols (neither 7 nor 3)
    w = np.frombuffer(p, "<i4").copy()
    dir_pos = f.sr_off - DIR_STRIDE
    w[dir_pos + 2] = 5
    with pytest.raises(SchemaError):
        parse_frame(w.tobytes())

    # Exceed STRUCT_REF_MAX_ROWS
    w2 = np.frombuffer(p, "<i4").copy()
    w2[dir_pos + 1] = STRUCT_REF_MAX_ROWS + 1
    with pytest.raises(SchemaError):
        parse_frame(w2.tobytes())


# --------------------------------------------------------------------------- 2. C / NumPy / Reference parity


@pytest.mark.parametrize(
    "cfg_kw",
    [
        {"structured_obs": True},
        {"forecast": True, "structured_obs": True},
        {"forecast": True, "calc": True, "structured_obs": True},
        {"forecast": True, "calc": True, "map_tokens": "no_combat", "route_summary": True, "structured_obs": True},
        {"forecast": True, "calc": True, "coop_features": True, "mend_target": True, "structured_obs": True},
    ],
)
def test_native_numpy_reference_parity_structured_obs(vocab: Vocab, gen: FrameGen, cfg_kw: dict[str, Any]) -> None:
    """Native C (_native), NumPy batch, and reference (tokenize_ref) produce bit-identical Samples & Batches,
    including mixed batches with and without Table 20 and with/without sort=True."""
    cfg = TokenizerConfig(**cfg_kw)
    tok_np = Tokenizer(vocab, cfg, native=False)
    tok_c = Tokenizer(vocab, cfg, native=True)
    assert T._native is not None and tok_c.native and tok_c._native_collate

    rng = np.random.default_rng(42)
    frames = []
    for i, k in enumerate(DECISION_KINDS):
        for has_sr in (False, True):
            ctx = gen.random_ctx(rng, int(rng.integers(1, 4)), size="typical")
            ctx.reset_flags = reset_flags_for(
                cfg.forecast,
                calc=cfg.calc,
                map_in_combat=cfg.route_summary,
                structured_obs=has_sr,
            )
            frames.append(parse_frame(gen.frame(rng, k, ctx)))

    for sort in (False, True):
        e_np = tok_np.encode_batch(frames, sort=sort)
        e_c = tok_c.encode_batch(frames, sort=sort)
        for attr in ("types", "raw", "rel", "edges", "cond", "counts", "row0", "edge0", "act0", "card_base"):
            assert np.array_equal(getattr(e_np, attr), getattr(e_c, attr)), (cfg_kw, sort, attr)
        order = np.arange(len(frames)) if e_np.order is None else e_np.order
        for j, i in enumerate(order):
            ref = encode_reference(tok_np, frames[int(i)])
            got = e_c.sample(j)
            for attr in ("types", "raw", "rel", "edges", "cond"):
                assert np.array_equal(getattr(ref, attr), getattr(got, attr)), (cfg_kw, sort, j, attr)
            assert ref.counts == got.counts

        # Collation parity (C collate_fill vs NumPy collate_encoded vs Sample collate)
        b_c = tok_c.collate_encoded(e_c)
        b_np = tok_np.collate_encoded(e_np)
        b_s = tok_np.collate(e_np.samples())
        for key in b_c:
            assert torch.equal(b_c[key], b_np[key]) and torch.equal(b_c[key], b_s[key]), (cfg_kw, sort, key)


def test_structured_obs_off_is_unchanged(vocab: Vocab, gen: FrameGen) -> None:
    """When structured_obs=False, layout width/n_types/n_wide and reset_flags match legacy exactly, and Table 20 is rejected."""
    tok_off = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, map_tokens="no_combat", route_summary=True))
    tok_on = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, map_tokens="no_combat", route_summary=True, structured_obs=True))
    assert tok_off.width == tok_on.width
    assert tok_off.layout.n_types == tok_on.layout.n_types == 25
    assert tok_off.layout.n_wide == tok_on.layout.n_wide

    rng = np.random.default_rng(5)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = reset_flags_for(True, calc=True, map_in_combat=True, structured_obs=True)
    f = parse_frame(gen.frame(rng, Kind.COMBAT, ctx))
    with pytest.raises(AssertionError):
        tok_off.encode(f)
    with pytest.raises(AssertionError):
        encode_reference(tok_off, f)


# --------------------------------------------------------------------------- 3. Synthetic Feature A / B / C tests


def _build_synthetic_aoe_frame(vocab: Vocab, target_enemy: int) -> bytes:
    """Flak-Cannon-style combat frame: 2 distinct living enemies, AoE PLAY_CARD action (tgt=-1), per-target VAR on target_enemy."""
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=60, max_hp=80, energy=3, max_energy=3)
    b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=60, max_hp=80, alive=1, hittable=1)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=2, hp=56, max_hp=68, block=0, alive=1, hittable=1)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=1, model_id=2, hp=27, max_hp=65, block=4, alive=1, hittable=1)
    c_row = b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=2, hand_flags=1)
    v_rows = b.new_rows(Table.VARS, 2)
    v_rows[0, [VarCol.TARGET_ROW, VarCol.VAR_ID, VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED]] = [-1, 2, 9, 8, 8]
    v_rows[1, [VarCol.TARGET_ROW, VarCol.VAR_ID, VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED]] = [target_enemy, 2, 13, 8, 8]
    b.attach_vars(Table.CARDS, c_row, v_rows)
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c_row, tgt_row=-1)
    return b.build(hashes=True)


def test_feature_a_synthetic_aoe_bidirectional(vocab: Vocab, catalog: Catalog) -> None:
    tok_old = Tokenizer(vocab, TokenizerConfig(), native=True)
    tok_new = Tokenizer(vocab, TokenizerConfig(structured_obs=True), native=True)
    torch.manual_seed(0)
    old_net = SpireNet(tok_old.layout, TINY, catalog).eval()
    new_net = SpireNet(tok_new.layout, replace(TINY, structured_obs=True), catalog).eval()
    new_net.load_state_dict(migrate_structured_obs_weights(old_net.state_dict(), new_net), strict=True)

    f1 = parse_frame(_build_synthetic_aoe_frame(vocab, target_enemy=1))
    f2 = parse_frame(_build_synthetic_aoe_frame(vocab, target_enemy=2))

    # Zero-init: bit-for-bit identical to unmigrated model
    with torch.inference_mode():
        o_old1 = old_net(tok_old.collate([tok_old.encode(f1)]))
        o_new1 = new_net(tok_new.collate([tok_new.encode(f1)]))
        o_new2 = new_net(tok_new.collate([tok_new.encode(f2)]))
    _assert_bit_exact(o_old1, o_new1)
    _assert_bit_exact(o_new1, o_new2)

    # Verify rel[var, 1] encodes target creature token for the unmatched per-target VAR
    s1 = tok_new.encode(f1)
    s2 = tok_new.encode(f2)
    var_mask = s1.types == int(Ent.VAR)
    assert (s1.rel[var_mask, 1] != s2.rel[var_mask, 1]).any()
    assert np.array_equal(s1.rel, encode_reference(tok_new, f1).rel)

    # Non-zero weights: swapping target enemy strictly changes token representations, logits & value
    _activate_zero_init(new_net)
    a1, h1 = _run_with_repr(new_net, tok_new.collate([s1]))
    a2, h2 = _run_with_repr(new_net, tok_new.collate([s2]))
    assert _max_repr_diff(h1, h2) > 1e-2
    assert _max_logit_diff(a1, a2, f1.n_actions) > 1e-4
    assert float((a1["value"] - a2["value"]).abs().max().item()) > 0.0


def _build_synthetic_forecast_frame(fc_rows: np.ndarray) -> bytes:
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=50, max_hp=80, energy=3, max_energy=3)
    b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=50, max_hp=80, alive=1, hittable=1)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=3, hp=45, max_hp=45, alive=1, hittable=1)
    c0 = b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=1, hand_flags=1)
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=1)
    b.forecast = fc_rows.astype(np.int64)
    return b.build(hashes=True)


def test_feature_b_synthetic_forecast_grouping_and_invariances(vocab: Vocab, catalog: Catalog) -> None:
    tok_old = Tokenizer(vocab, TokenizerConfig(forecast=True), native=True)
    tok_new = Tokenizer(vocab, TokenizerConfig(forecast=True, structured_obs=True), native=True)
    torch.manual_seed(1)
    old_net = SpireNet(tok_old.layout, TINY, catalog).eval()
    new_net = SpireNet(tok_new.layout, replace(TINY, structured_obs=True), catalog).eval()
    new_net.load_state_dict(migrate_structured_obs_weights(old_net.state_dict(), new_net), strict=True)

    it_atk = vocab.id("enum:IntentType", "Attack")
    it_deb = vocab.id("enum:IntentType", "Debuff")
    # Candidate 0: 50% 12-dmg; Candidate 1: 50% 7-dmg + Debuff (same move_ord=-1 to prove pure candidate grouping!)
    base_fc = np.array([
        [1, 0, it_atk, 1, 0, 12, -1, -1, -1, 1, 1, 0, 2, 2, 5000, 2, 1],
        [1, 0, it_atk, 1, 0, 7, -1, -1, -1, 1, 1, 1, 2, 2, 5000, 3, 1],
        [1, 1, it_deb, 0, 0, -1, -1, -1, -1, 1, 1, 1, 2, 2, 5000, 3, 1],
    ], np.int64)
    # Regroup: move Debuff onto candidate 0 (with matching move_ord)
    regroup_fc = base_fc.copy()
    regroup_fc[2, ForecastCol.CAND] = 0
    regroup_fc[2, ForecastCol.MOVE_ORD] = 2
    # Pure candidate grouping test (identical move_ord=-1 across all rows; ONLY CAND membership changes!)
    pure_base_fc = base_fc.copy()
    pure_base_fc[:, ForecastCol.MOVE_ORD] = -1
    pure_regroup_fc = pure_base_fc.copy()
    pure_regroup_fc[2, ForecastCol.CAND] = 0
    # Pure candidate relabeling: swap cand 0 <-> cand 1
    relabel_fc = base_fc.copy()
    relabel_fc[:, ForecastCol.CAND] = 1 - relabel_fc[:, ForecastCol.CAND]
    # Shuffle intent rows within candidate 1 (swap rows 1 and 2)
    shuffle_fc = base_fc[[0, 2, 1]].copy()
    # Change MOVE_ORD only
    mord_fc = base_fc.copy()
    mord_fc[0, ForecastCol.MOVE_ORD] = 5

    f_base = parse_frame(_build_synthetic_forecast_frame(base_fc))
    f_regroup = parse_frame(_build_synthetic_forecast_frame(regroup_fc))
    f_pure_base = parse_frame(_build_synthetic_forecast_frame(pure_base_fc))
    f_pure_regroup = parse_frame(_build_synthetic_forecast_frame(pure_regroup_fc))
    f_relabel = parse_frame(_build_synthetic_forecast_frame(relabel_fc))
    f_shuffle = parse_frame(_build_synthetic_forecast_frame(shuffle_fc))
    f_mord = parse_frame(_build_synthetic_forecast_frame(mord_fc))

    # 1. Zero-init exact parity
    with torch.inference_mode():
        o_old = old_net(tok_old.collate([tok_old.encode(f_base)]))
        o_new = new_net(tok_new.collate([tok_new.encode(f_base)]))
    _assert_bit_exact(o_old, o_new)

    # 2. Non-zero weights: grouping & MOVE_ORD strictly sensitive; relabeling & intra-cand shuffle EXACT invariant!
    _activate_zero_init(new_net)
    y_base, h_base = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_base)]))
    y_regroup, h_regroup = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_regroup)]))
    y_pbase, h_pbase = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_pure_base)]))
    y_pregroup, h_pregroup = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_pure_regroup)]))
    y_relabel, h_relabel = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_relabel)]))
    y_shuffle, h_shuffle = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_shuffle)]))
    y_mord, h_mord = _run_with_repr(new_net, tok_new.collate([tok_new.encode(f_mord)]))

    assert _max_repr_diff(h_base, h_regroup) > 1e-2
    assert _max_logit_diff(y_base, y_regroup, f_base.n_actions) > 1e-5
    assert _max_repr_diff(h_pbase, h_pregroup) > 1e-2  # pure grouping without MOVE_ORD!
    assert _max_logit_diff(y_pbase, y_pregroup, f_base.n_actions) > 1e-5
    assert _max_repr_diff(h_base, h_mord) > 1e-2
    assert _max_logit_diff(y_base, y_mord, f_base.n_actions) > 1e-5
    assert _max_repr_diff(h_base, h_relabel) < 1e-6
    assert _max_logit_diff(y_base, y_relabel, f_base.n_actions) < 1e-6
    assert float((y_base["value"] - y_relabel["value"]).abs().max().item()) < 1e-6
    assert _max_repr_diff(h_base, h_shuffle) < 1e-6
    assert _max_logit_diff(y_base, y_shuffle, f_base.n_actions) < 1e-6
    assert float((y_base["value"] - y_shuffle["value"]).abs().max().item()) < 1e-6


def test_feature_c_all_five_struct_ref_roles(vocab: Vocab, catalog: Catalog) -> None:
    """Bidirectional tests for all 5 StructRefRole values:
    1. OptionRewardCardType (TheFutureOfPotions: swap Power vs Skill across Option 0 / Option 1)
    2. OptionCharacter (Orobas SEA_GLASS option: 5 characters)
    3. RelicCharacter (owned SEA_GLASS relic: character A vs B)
    4. PowerCard (SwipePower / NightmarePower on Table.POWERS: change card, upgrade, enchant)
    5. RelicStoredCard (PaelsTooth: 4 stored-card multisets + exact order invariance).
    """
    tok_old = Tokenizer(vocab, TokenizerConfig(), native=True)
    tok_new = Tokenizer(vocab, TokenizerConfig(structured_obs=True), native=True)
    torch.manual_seed(2)
    old_net = SpireNet(tok_old.layout, TINY, catalog).eval()
    new_net = SpireNet(tok_new.layout, replace(TINY, structured_obs=True), catalog).eval()
    new_net.load_state_dict(migrate_structured_obs_weights(old_net.state_dict(), new_net), strict=True)

    def event_frame(sr_rows: np.ndarray | None) -> bytes:
        b = FrameBuilder()
        b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.ACTING_SEAT] = int(Kind.EVENT), 1, 0
        b.add(Table.SEATS, seat=0, character_id=2, creature_row=-1, alive=1, hp=50, max_hp=80)
        b.add(Table.RELICS, seat=0, zone=1, pos=0, relic_id=2, counter=3)
        b.add(Table.OPTIONS, kind=int(OptionKind.EVENT_OPTION), seat=0, pos=0, key_id=2)
        b.add(Table.OPTIONS, kind=int(OptionKind.EVENT_OPTION), seat=0, pos=1, key_id=2)
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=0, tgt_row=-1)
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=1, tgt_row=-1)
        if sr_rows is not None:
            b.struct_refs = sr_rows
        return b.build(hashes=True)

    def combat_power_frame(sr_rows: np.ndarray | None) -> bytes:
        b = FrameBuilder()
        b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
        b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=50, max_hp=80, energy=3, max_energy=3)
        b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=50, max_hp=80, alive=1, hittable=1)
        b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=3, hp=40, max_hp=40, alive=1, hittable=1)
        pw = b.new_rows(Table.POWERS, 1)
        pw[0, [PowerCol.POWER_ID, PowerCol.AMOUNT, PowerCol.APPLIER_ROW]] = [2, 1, 1]
        b.attach(Table.POWERS, 1, pw)
        b.add(Table.RELICS, seat=0, zone=1, pos=0, relic_id=3, counter=5)
        c0 = b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=1, hand_flags=1)
        b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
        b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=1)
        if sr_rows is not None:
            b.struct_refs = sr_rows
        return b.build(hashes=True)

    ct_pow = vocab.id("enum:CardType", "Power")
    ct_skl = vocab.id("enum:CardType", "Skill")
    # Role 1: OptionRewardCardType (TheFutureOfPotions)
    sr_pot_a = np.array([
        [int(Table.OPTIONS), 0, int(StructRefRole.OPTION_CARD_TYPE), ct_pow, 0, 0, 1],
        [int(Table.OPTIONS), 1, int(StructRefRole.OPTION_CARD_TYPE), ct_skl, 0, 0, 1],
    ], np.int64)
    sr_pot_b = np.array([
        [int(Table.OPTIONS), 0, int(StructRefRole.OPTION_CARD_TYPE), ct_skl, 0, 0, 1],
        [int(Table.OPTIONS), 1, int(StructRefRole.OPTION_CARD_TYPE), ct_pow, 0, 0, 1],
    ], np.int64)

    # Zero-init exact parity (empty Table 20 AND populated Table 20 vs unmigrated model)
    f_ev_none = parse_frame(event_frame(None))
    f_ev_empty = parse_frame(event_frame(np.zeros((0, 7), np.int64)))
    f_ev_a = parse_frame(event_frame(sr_pot_a))
    f_ev_b = parse_frame(event_frame(sr_pot_b))
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.inference_mode():
            o_old = old_net(tok_old.collate([tok_old.encode(f_ev_none)]))
            o_empty = new_net(tok_new.collate([tok_new.encode(f_ev_empty)]))
            o_a = new_net(tok_new.collate([tok_new.encode(f_ev_a)]))
            o_b = new_net(tok_new.collate([tok_new.encode(f_ev_b)]))
        _assert_bit_exact(o_old, o_empty)
        _assert_bit_exact(o_old, o_a)
        _assert_bit_exact(o_old, o_b)
    finally:
        torch.set_num_threads(prev_threads)

    # Activate zero-init projections and test EVERY role!
    _activate_zero_init(new_net)

    def run_ev(sr: np.ndarray) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        f = parse_frame(event_frame(sr))
        return _run_with_repr(new_net, tok_new.collate([tok_new.encode(f)]))

    # Role 1: swap Option 0 vs Option 1 (Power vs Skill) -> representations & logits MUST change
    (ya, ha), (yb, hb) = run_ev(sr_pot_a), run_ev(sr_pot_b)
    assert _max_repr_diff(ha, hb) > 1e-2
    assert _max_logit_diff(ya, yb, 2) > 1e-4

    # Role 2: OptionCharacter (SeaGlass 5 distinct characters)
    chars = list(range(2, min(7, len(vocab["character"].entries))))
    assert len(chars) >= 4
    outs_opt_ch = [
        run_ev(np.array([[int(Table.OPTIONS), 0, int(StructRefRole.OPTION_CHARACTER), ch, 0, 0, 1]], np.int64))
        for ch in chars
    ]
    for i in range(len(outs_opt_ch)):
        for j in range(i + 1, len(outs_opt_ch)):
            assert _max_repr_diff(outs_opt_ch[i][1], outs_opt_ch[j][1]) > 1e-2
            assert _max_logit_diff(outs_opt_ch[i][0], outs_opt_ch[j][0], 2) > 1e-4

    # Role 3: RelicCharacter (owned SEA_GLASS character A vs B)
    (yr1, hr1) = run_ev(np.array([[int(Table.RELICS), 0, int(StructRefRole.RELIC_CHARACTER), chars[0], 0, 0, 1]], np.int64))
    (yr2, hr2) = run_ev(np.array([[int(Table.RELICS), 0, int(StructRefRole.RELIC_CHARACTER), chars[1], 0, 0, 1]], np.int64))
    assert _max_repr_diff(hr1, hr2) > 1e-2
    assert _max_logit_diff(yr1, yr2, 2) > 1e-5

    # Role 4: PowerCard (SwipePower / NightmarePower on Table.POWERS)
    def run_pw(sr: np.ndarray) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        f = parse_frame(combat_power_frame(sr))
        return _run_with_repr(new_net, tok_new.collate([tok_new.encode(f)]))

    (yp1, hp1) = run_pw(np.array([[int(Table.POWERS), 0, int(StructRefRole.POWER_CARD), 2, 0, 0, 1]], np.int64))
    (yp2, hp2) = run_pw(np.array([[int(Table.POWERS), 0, int(StructRefRole.POWER_CARD), 3, 0, 0, 1]], np.int64))
    (yp3, hp3) = run_pw(np.array([[int(Table.POWERS), 0, int(StructRefRole.POWER_CARD), 2, 1, 2, 1]], np.int64))
    assert _max_repr_diff(hp1, hp2) > 1e-2 and _max_logit_diff(yp1, yp2, 2) > 1e-5  # different stolen/nightmared card
    assert _max_repr_diff(hp1, hp3) > 1e-2 and _max_logit_diff(yp1, yp3, 2) > 1e-5  # different upgrade + enchantment

    # Role 5: RelicStoredCard (PaelsTooth 4 distinct stored-card combos + unordered permutation invariance)
    combos = [
        np.array([[int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 2, 0, 0, 5]], np.int64),
        np.array([
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 2, 0, 0, 3],
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 3, 0, 0, 2],
        ], np.int64),
        np.array([
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 2, 1, 0, 2],
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 4, 0, 0, 3],
        ], np.int64),
        np.array([
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 3, 0, 0, 1],
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 4, 0, 0, 2],
            [int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 5, 0, 0, 2],
        ], np.int64),
    ]
    outs_tooth = [run_pw(c) for c in combos]
    for i in range(len(outs_tooth)):
        for j in range(i + 1, len(outs_tooth)):
            assert _max_repr_diff(outs_tooth[i][1], outs_tooth[j][1]) > 1e-2
            assert _max_logit_diff(outs_tooth[i][0], outs_tooth[j][0], 2) > 1e-5
    # Exact permutation invariance over stored-card row order (unordered multiset!)
    perm_combo = combos[3][[2, 0, 1]]
    y_perm, h_perm = run_pw(perm_combo)
    assert _max_repr_diff(outs_tooth[3][1], h_perm) < 1e-6
    assert _max_logit_diff(outs_tooth[3][0], y_perm, 2) < 1e-6
    assert float((outs_tooth[3][0]["value"] - y_perm["value"]).abs().max().item()) < 1e-6


# --------------------------------------------------------------------------- 4. Migration, AdamW, Config, CUDA/Compile


@pytest.mark.parametrize("amsgrad", [False, True])
@pytest.mark.parametrize("forecast", [False, True])
def test_learner_migration_preserves_adam_and_trains_step1(vocab: Vocab, catalog: Catalog, tmp_path: Path,
                                                           amsgrad: bool, forecast: bool) -> None:
    old_tok = Tokenizer(vocab, TokenizerConfig(forecast=forecast))
    new_tok = Tokenizer(vocab, TokenizerConfig(forecast=forecast, structured_obs=True))
    old_cfg = TINY
    new_cfg = replace(TINY, structured_obs=True)

    old = Learner(SpireNet(old_tok.layout, old_cfg, catalog), old_tok, PPOConfig(), device="cpu", fast=False)
    for g in old.opt.param_groups:
        g["amsgrad"] = amsgrad
    for p in old.model.parameters():
        p.grad = torch.ones_like(p)
    old.opt.step()
    before = {n: {k: v.clone() for k, v in old.opt.state[p].items()} for n, p in old.model.named_parameters()}
    src = tmp_path / "before.pt"
    old.save(src)

    new = Learner(SpireNet(new_tok.layout, new_cfg, catalog), new_tok, PPOConfig(), device="cpu", fast=False)
    with pytest.raises(RuntimeError):
        new.load(src)
    new.load(src, migrate_structured_obs=True)
    added = set(structured_obs_added_keys(new.model))
    for name, p in new.model.named_parameters():
        st = new.opt.state[p]
        if name in added:
            assert all(torch.count_nonzero(v) == 0 for v in st.values()), name
        else:
            for k, v in st.items():
                assert torch.equal(v, before[name][k]), (name, k)

    # Step-1 gradient reaches EVERY zero-init output projection (no dead scalar gate!)
    new.model.train()
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=50, max_hp=80, energy=3, max_energy=3)
    b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=50, max_hp=80, alive=1, hittable=1)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=3, hp=40, max_hp=40, alive=1, hittable=1)
    b.add(Table.RELICS, seat=0, zone=1, pos=0, relic_id=2, counter=2)
    c0 = b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=1, hand_flags=1)
    v_rows = b.new_rows(Table.VARS, 1)
    v_rows[0, [VarCol.TARGET_ROW, VarCol.VAR_ID, VarCol.SHOWN, VarCol.BASE, VarCol.ENCHANTED]] = [1, 2, 11, 8, 8]
    b.attach_vars(Table.CARDS, c0, v_rows)
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=-1)
    if forecast:
        b.forecast = np.array([[1, 0, vocab.id("enum:IntentType", "Attack"), 1, 0, 10, -1, -1, -1, 1, 1, 0, 1, 0, 10000, 1, 1]], np.int64)
    b.struct_refs = np.array([[int(Table.RELICS), 0, int(StructRefRole.RELIC_STORED_CARD), 2, 1, 0, 2]], np.int64)
    f = parse_frame(b.build(hashes=True))
    out = new.model(new_tok.collate([new_tok.encode(f)]))
    loss = out["logits"][torch.isfinite(out["logits"])].sum() + out["value"].sum()
    loss.backward()
    assert new.model.structured_obs is not None
    named = dict(new.model.structured_obs.named_parameters())
    for zk in new.model.structured_obs.zero_init_param_names:
        g = named[zk].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().max() > 0, f"zero-init grad dead on {zk}"


def test_config_dict_omits_disabled_structured_obs() -> None:
    cfg_off = TrainConfig(run_name="off")
    d_off = config_dict(cfg_off)
    assert "structured_obs" not in d_off["model"]
    assert "structured_obs" not in d_off["tokenizer"]
    assert "migrate_structured_obs" not in d_off
    assert "structured_obs" not in model_config_dict(ModelConfig())

    cfg_on = TrainConfig(
        run_name="on",
        tokenizer=TokenizerConfig(structured_obs=True),
        model=ModelSection(structured_obs=True),
        migrate_structured_obs=True,
    )
    d_on = config_dict(cfg_on)
    assert d_on["model"]["structured_obs"] is True
    assert d_on["tokenizer"]["structured_obs"] is True
    assert d_on["migrate_structured_obs"] is True
    assert model_config_dict(cfg_on.model.config())["structured_obs"] is True


def test_cuda_graph_and_compile_friendly(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    """Verify CUDA bfloat16 autocast, GraphRunner CUDA-graph capture/replay, and torch.compile (aot_eager)."""
    tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, structured_obs=True), native=True)
    cfg = replace(TINY, structured_obs=True)
    rng = np.random.default_rng(77)
    samples = []
    for _ in range(4):
        ctx = gen.random_ctx(rng, 1)
        ctx.reset_flags = reset_flags_for(True, calc=True, structured_obs=True)
        samples.append(tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, ctx))))

    net = SpireNet(tok.layout, cfg, catalog).eval()
    _activate_zero_init(net)
    batch = tok.collate(samples)

    # torch.compile (aot_eager verifies full-graph traceability with zero graph breaks!)
    compiled = torch.compile(net, backend="aot_eager", fullgraph=True)
    with torch.inference_mode():
        ref = net(batch)
        got = compiled(batch)
    for k in OUTPUT_KEYS:
        torch.testing.assert_close(got[k], ref[k], atol=1e-5, rtol=1e-5)

    if torch.cuda.is_available():
        net_cu = net.to("cuda").eval()
        runner = GraphRunner(net_cu, tok, dtype=torch.bfloat16)
        out_g = runner(samples)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out_e = net_cu({k: v.to("cuda") for k, v in tok.collate(samples, shape=runner.shape_for(samples)).items()})
        for k in OUTPUT_KEYS:
            f = torch.isfinite(out_e[k][:len(samples)])
            assert torch.equal(f, torch.isfinite(out_g[k]))
            torch.testing.assert_close(out_g[k][f], out_e[k][:len(samples)][f], atol=1e-3, rtol=1e-3)
