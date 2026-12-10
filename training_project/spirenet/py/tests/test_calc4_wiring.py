"""Tests for Batch 3 Calc4 pure-Python wiring, zero-step parity, migration, and live Host roundtrip.

Covers:
1. Schema constants: ``ResetFlag.CALC4_TRUTH = 1 << 24``, ``RESET_FLAGS_CALC4_ALL = 1 << 24``,
   ``reset_flags_for(..., calc4=False/True)`` (16775963 unchanged when calc4=False; 33553179 when
   calc3=True, calc4=True), ``StructRefRole.EVENT_LOSE_RELIC = 6``, ``StructRefRole.EVENT_GAIN_RELIC = 7``,
   ``train.checkpoint_extra`` persistence & ``check_forecast_flags`` acceptance.
2. Wire validation (``proto.parse_frame`` / ``frame_problems`` / ``struct_ref_problems``) and 3-way
   tokenizer parity (C ``spire._native`` == NumPy batch == ``tokenize_ref``) on roles 1..7.
3. Exact 0.0 ``torch.equal`` Step-0 parity on ``16775963`` (Calc3) frames across fp32 & bf16 for
   full ``1130all``-style checkpoints (already 8-row ``sr_role_emb``, zero migration required) AND
   backward-compatible zero-init padding helpers (``pad_sr_role_emb_state_dict`` /
   ``pad_sr_role_emb_optimizer``) for legacy <8-row ``sr_role_emb`` checkpoints.
4. Active relic-embedding + static-prior sensitivity, role 6 vs 7 separation, Step-1 gradient flow,
   and ``torch.compile(backend="aot_eager", fullgraph=True)`` on ``EVENT_LOSE_RELIC`` &
   ``EVENT_GAIN_RELIC`` frames.
5. Real Windows ``SpireHost.exe`` live-protocol roundtrip on ``rf=16775963`` and ``rf=33553179``.
"""
from __future__ import annotations

import importlib.util
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet
from spire.proto import ResetCmd, frame_problems, parse_frame, struct_ref_problems
from spire.schema import (
    RESET_FLAGS_CALC3_ALL,
    RESET_FLAGS_CALC4_ALL,
    RESET_FLAGS_DEFAULT,
    ActionCol,
    G,
    ItemZone,
    Kind,
    OptionKind,
    PowerCol,
    ResetFlag,
    StructRefCol,
    StructRefRole,
    Table,
    TurnFlag,
    Verb,
    reset_flags_for,
)
from spire.structured_obs import (
    N_SR_ROLES,
    SR_ROLE_EMB_KEY,
    StructuredObsModule,
    pad_sr_role_emb_optimizer,
    pad_sr_role_emb_state_dict,
)
from spire.synth import FrameBuilder, FrameGen
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.tokenize_ref import encode_reference
from spire.train import ActorSection, ModelSection, TrainConfig, check_forecast_flags, checkpoint_extra
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

_REPO_ROOT = Path(__file__).resolve().parents[2]
CALC4_HOST_EXE = Path(
    os.environ.get("SPIREHOST_EXE", str(_REPO_ROOT / "host" / "out" / "bin" / "SpireHost" / "release" / "SpireHost.exe"))
)
CALC4_VOCAB_DIR = Path(os.environ.get("SPIREHOST_VOCAB_DIR", str(_REPO_ROOT / "host" / "vocab")))
CALC4_GAME_DIR = Path(os.environ.get("SPIREHOST_GAME_DIR", str(_REPO_ROOT / "host" / "game")))

TINY_1130ALL = ModelConfig(
    d_model=48,
    n_layers=2,
    n_heads=3,
    d_ff=96,
    d_id=16,
    d_cond=16,
    d_static=32,
    relic_mech=True,
    class_mech=True,
    tactical_mech=True,
    structured_obs=True,
    public_inputs_v2=True,
    fool_mech=True,
    crystal_mech=True,
    class_deck_mech=True,
)


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=7), v)
    return v, c


def _tok_cfg() -> TokenizerConfig:
    return TokenizerConfig(
        forecast=True,
        calc=True,
        route_summary=True,
        map_tokens="no_combat",
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
    )


def _make_event_relic_frame(
    vocab: Vocab,
    *,
    struct_refs: list[tuple[int, int, int, int, int, int, int]],
    n_opts: int = 3,
    step_id: int = 1,
) -> bytes:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, step_id
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.ACTING_SEAT] = int(Kind.EVENT), 1, 0
    b.glob[G.IN_COMBAT] = 0
    b.glob[G.EVENT_ID] = min(2, vocab.embedding_rows("event") - 1)
    b.add(
        Table.SEATS,
        seat=0,
        character_id=min(2, vocab.embedding_rows("character") - 1),
        creature_row=-1,
        private_visible=1,
        alive=1,
        hp=60,
        max_hp=80,
        gold=150,
        potion_slots=3,
    )
    b.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=min(2, vocab.embedding_rows("relic") - 1))
    for i in range(n_opts):
        o = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.EVENT_OPTION),
            seat=0,
            pos=i,
            key_id=min(2 + i, vocab.embedding_rows("event_option_key") - 1),
        )
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o, tgt_row=-1)
    b.forecast = np.zeros((0, 17), np.int64)
    b.calc = (np.zeros((0, 11), np.int64), np.zeros((0, 5), np.int64), np.zeros((0, 12), np.int64))
    rows = sorted(struct_refs, key=lambda x: x[:6])
    b.struct_refs = np.array(rows, np.int64) if rows else np.zeros((0, 7), np.int64)
    pub_run = np.zeros((1, 12), np.int64)
    pub_run[0, 11] = 10000
    b.pub_v2 = (
        pub_run,
        np.zeros((0, 13), np.int64),
        np.zeros((0, 5), np.int64),
        np.zeros((0, 6), np.int64),
        np.zeros((0, 7), np.int64),
        np.zeros((0, 8), np.int64),
    )
    return b.build(hashes=True)


def _train_like_nonzero_so(net: SpireNet, seed: int = 1234) -> None:
    """Populate zero-init output weights with realistic trained non-zero values."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if name.startswith("structured_obs.") and name.endswith("_out.weight"):
                p.copy_(torch.empty(p.shape, dtype=p.dtype).normal_(0.0, 0.1, generator=g))


def test_calc4_schema_constants_and_reset_flags(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, _ = synth_vc
    assert int(ResetFlag.CALC4_TRUTH) == (1 << 24) == 16_777_216
    assert int(RESET_FLAGS_CALC4_ALL) == (1 << 24) == 16_777_216
    assert int(RESET_FLAGS_CALC3_ALL) == (0x3FF << 14) == 16_760_832
    assert int(StructRefRole.EVENT_LOSE_RELIC) == 6
    assert int(StructRefRole.EVENT_GAIN_RELIC) == 7
    assert N_SR_ROLES == 8

    # Default calc4=False keeps 16775963 100% unchanged for Calc3 hosts
    f_calc3 = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
    )
    assert f_calc3 == 16_775_963

    # calc4=True adds bit 24 -> 33553179
    f_calc4 = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
        calc4=True,
    )
    assert f_calc4 == 33_553_179 == (16_775_963 | (1 << 24))

    # Passing base=16775963 with calc4=True also produces 33553179; base=33553179 is preserved
    assert (
        reset_flags_for(
            True,
            16_775_963,
            calc=True,
            map_in_combat=True,
            known_draw_positions=True,
            structured_obs=True,
            public_inputs_v2=True,
            calc4=True,
        )
        == 33_553_179
    )
    assert (
        reset_flags_for(
            True,
            33_553_179,
            calc=True,
            map_in_combat=True,
            known_draw_positions=True,
            structured_obs=True,
            public_inputs_v2=True,
        )
        == 33_553_179
    )
    with pytest.raises(AssertionError):
        reset_flags_for(True, 33_553_179 | int(ResetFlag.HIDDEN), calc=True, map_in_combat=True)

    # train.py checkpoint_extra & check_forecast_flags support 33553179 cleanly
    cfg = TrainConfig(
        run_name="test-calc4",
        tokenizer=_tok_cfg(),
        model=ModelSection(structured_obs=True, public_inputs_v2=True),
        actor=ActorSection(reset_flags=33_553_179),
    )
    check_forecast_flags(cfg)
    extra = checkpoint_extra(cfg, vocab, None)
    assert extra["actor_reset_flags"] == 33_553_179

    cfg_hidden = replace(cfg, actor=ActorSection(reset_flags=33_553_179 | int(ResetFlag.HIDDEN)))
    assert checkpoint_extra(cfg_hidden, vocab, None)["actor_reset_flags"] == 33_553_179


def test_struct_ref_roles_6_and_7_wire_and_3way_tokenizer_parity(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, _ = synth_vc
    n_rel = vocab.embedding_rows("relic")
    r_lose_0, r_lose_1, r_lose_2 = 2, min(3, n_rel - 1), min(4, n_rel - 1)
    r_gain_0, r_gain_1, r_gain_2 = min(5, n_rel - 1), min(6, n_rel - 1), min(7, n_rel - 1)

    # RelicTrader-like frame: 3 options each with both EVENT_LOSE_RELIC (6) and EVENT_GAIN_RELIC (7)
    raw_rt = _make_event_relic_frame(
        vocab,
        struct_refs=[
            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_LOSE_RELIC), r_lose_0, 0, 0, 1),
            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), r_gain_0, 0, 0, 1),
            (int(Table.OPTIONS), 1, int(StructRefRole.EVENT_LOSE_RELIC), r_lose_1, 0, 0, 1),
            (int(Table.OPTIONS), 1, int(StructRefRole.EVENT_GAIN_RELIC), r_gain_1, 0, 0, 1),
            (int(Table.OPTIONS), 2, int(StructRefRole.EVENT_LOSE_RELIC), r_lose_2, 0, 0, 1),
            (int(Table.OPTIONS), 2, int(StructRefRole.EVENT_GAIN_RELIC), r_gain_2, 0, 0, 1),
        ],
    )
    # TeaMaster/Wuppy/Thermae-like frame: EVENT_GAIN_RELIC (7) + legacy role 2 on options
    raw_tea = _make_event_relic_frame(
        vocab,
        struct_refs=[
            (int(Table.OPTIONS), 0, int(StructRefRole.OPTION_CHARACTER), 2, 0, 0, 1),
            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), r_gain_0, 0, 0, 1),
            (int(Table.OPTIONS), 1, int(StructRefRole.EVENT_GAIN_RELIC), r_gain_1, 0, 0, 1),
        ],
        step_id=2,
    )

    for raw in (raw_rt, raw_tea):
        f = parse_frame(raw, verify_hashes=True)
        assert frame_problems(f) == []
        assert struct_ref_problems(f) == []

    # Invalid role 8 must be rejected by struct_ref_problems
    raw_bad = _make_event_relic_frame(
        vocab,
        struct_refs=[(int(Table.OPTIONS), 0, 8, r_gain_0, 0, 0, 1)],
        step_id=3,
    )
    f_bad = parse_frame(raw_bad, verify_hashes=True)
    assert any("invalid ROLE" in p for p in struct_ref_problems(f_bad))

    # 3-way tokenizer parity: native C (spire._native) == NumPy batch == pure Python reference
    tcfg = _tok_cfg()
    tok_py = Tokenizer(vocab, tcfg, native=False)
    tok_c = Tokenizer(vocab, tcfg, native=True)
    assert tok_c.native, "expected native C tokenizer extension to be active"

    for raw in (raw_rt, raw_tea):
        f = parse_frame(raw, verify_hashes=True)
        s_py = tok_py.encode(f)
        s_c = tok_c.encode(f)
        s_ref = encode_reference(tok_py, f)
        for name, a, b in (("C vs Py", s_c, s_py), ("Ref vs Py", s_ref, s_py)):
            assert np.array_equal(a.types, b.types), f"{name}: types mismatch"
            assert np.array_equal(a.raw, b.raw), f"{name}: raw mismatch"
            assert np.array_equal(a.rel, b.rel), f"{name}: rel mismatch"
        # Confirm STRUCT_REF kids carry exact roles 6/7 in encoded sample
        sr_mask = s_c.types == int(Ent.STRUCT_REF)
        roles_encoded = set(s_c.raw[sr_mask, tok_c.layout.slot(Ent.STRUCT_REF, StructRefCol.ROLE)].tolist())
        assert int(StructRefRole.EVENT_GAIN_RELIC) in roles_encoded


@pytest.mark.parametrize("bf16", [False, True])
def test_exact_step0_torch_equal_parity_on_calc3_frames(synth_vc: tuple[Vocab, Catalog], bf16: bool) -> None:
    vocab, catalog = synth_vc
    tcfg = _tok_cfg()
    tok = Tokenizer(vocab, tcfg, native=False)
    gen = FrameGen(vocab)
    rng = np.random.default_rng(100)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
    )
    frames = [
        gen.frame(rng, k, ctx, hashes=True)
        for k in (Kind.COMBAT, Kind.EVENT, Kind.REWARD, Kind.SHOP, Kind.MAP, Kind.REST)
    ]
    # Verify all Calc3 frames only have roles in 1..5
    for raw in frames:
        sr = parse_frame(raw).struct_refs
        if sr is not None and len(sr):
            assert int(sr[:, StructRefCol.ROLE].max()) <= 5

    batch = tok.collate([tok.encode(parse_frame(r)) for r in frames])

    torch.manual_seed(2026)
    net = SpireNet(tok.layout, TINY_1130ALL, catalog).eval()
    _train_like_nonzero_so(net)
    assert net.structured_obs is not None
    assert tuple(net.structured_obs.sr_role_emb.weight.shape) == (8, 16)

    # Exact pre-Calc4 reference implementation of apply_struct_refs_v0 (without is_rl branch)
    so = net.structured_obs
    orig_fn = so.apply_struct_refs_v0

    def _pre_calc4_apply(P_v0, kid_types, kid_raw, kid_owner, R_owner0, ids_table, T, BT, v0, N):
        Nk = kid_types.shape[0]
        if Nk == 0:
            return P_v0
        dev = kid_types.device
        dtype = ids_table.dtype
        is_sr = (kid_types == int(Ent.STRUCT_REF)) & (kid_owner < v0)
        role = torch.where(is_sr, kid_raw[:, so._sr_role].long(), 0)
        vid = torch.where(is_sr, kid_raw[:, so._sr_vid].long(), 0)
        up = torch.where(is_sr, kid_raw[:, so._sr_up].long(), 0)
        ench = torch.where(is_sr, kid_raw[:, so._sr_ench].long(), 0)
        cnt = torch.where(is_sr, kid_raw[:, so._sr_cnt].long(), 0)
        is_ct = is_sr & (role == int(StructRefRole.OPTION_CARD_TYPE))
        is_ch = is_sr & ((role == int(StructRefRole.OPTION_CHARACTER)) | (role == int(StructRefRole.RELIC_CHARACTER)))
        is_cd = is_sr & ((role == int(StructRefRole.POWER_CARD)) | (role == int(StructRefRole.RELIC_STORED_CARD)))
        from spire.structured_obs import N_SR_CARD_TYPES, _SO_SINK, _symlog, _take_tbl_or_zero_row
        e_ct = so.sr_card_type_emb(torch.where(is_ct, vid.clamp(0, N_SR_CARD_TYPES - 1), 0)).to(dtype)
        ch_ok = is_ch & (vid > 0) & (vid < so._char_rows)
        cd_ok = is_cd & (vid > 0) & (vid < so._card_rows)
        idx_tbl = torch.where(ch_ok, so._char_off + vid, so._card_off + vid)
        e_tbl = _take_tbl_or_zero_row(ids_table, idx_tbl, ch_ok | cd_ok, is_sr & ~is_ct)
        e_ref = torch.where(is_ct.unsqueeze(-1), e_ct, e_tbl)
        up_cl = up.clamp(0, so._card_levels - 1)
        st_ok = is_cd & (vid > 0) & (vid < so._card_st_rows)
        e_static = _take_tbl_or_zero_row(ids_table, so._card_st_off + vid * so._card_levels + up_cl, st_ok, is_sr)
        en_ok = is_cd & (ench > 0) & (ench < so._ench_rows)
        e_ench = _take_tbl_or_zero_row(ids_table, so._ench_off + ench, en_ok, is_sr)
        e_role = so.sr_role_emb(role.clamp(0, N_SR_ROLES - 1)).to(dtype)
        is_sr_f = is_sr.to(dtype)
        sr_nums = torch.stack(
            [
                _symlog(cnt.to(dtype)),
                (is_sr & (cnt == 1)).to(dtype),
                (is_sr & (cnt >= 2)).to(dtype),
                up.to(dtype) * 0.5,
                (is_sr & (up > 0)).to(dtype),
                en_ok.to(dtype),
            ],
            dim=-1,
        ) * is_sr_f.unsqueeze(-1)
        sr_in = torch.cat([e_ref, e_static, e_ench, e_role, sr_nums], dim=-1)
        h_sr = torch.nn.functional.gelu(so.sr_in(so.sr_ln(sr_in)), approximate="tanh")
        mask = is_sr_f.unsqueeze(-1)
        owner_delta = so.sr_owner_out(h_sr) * mask
        glob_delta = so.sr_global_out(h_sr) * mask
        sink = _SO_SINK if dev.type == "cuda" else 1
        sink_rows = v0 + (torch.arange(Nk, device=dev) & (sink - 1))
        sr_tok = torch.where(kid_owner < BT, kid_owner, R_owner0[kid_owner.clamp(0, N)])
        sr_g_ok = is_sr & (sr_tok < BT)
        dst_own = torch.where(is_sr, kid_owner, sink_rows)
        dst_glb = torch.where(sr_g_ok, (sr_tok // T) * T, sink_rows)
        delta_v0 = P_v0.new_zeros(v0 + sink, P_v0.shape[1])
        delta_v0 = delta_v0.index_add(0, dst_own, owner_delta.to(P_v0.dtype))
        delta_v0 = delta_v0.index_add(0, dst_glb, glob_delta.to(P_v0.dtype))
        return P_v0 + delta_v0[:v0]

    with torch.no_grad(), torch.amp.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        out_calc4 = net(batch)
        so.apply_struct_refs_v0 = _pre_calc4_apply  # type: ignore[method-assign]
        try:
            out_legacy = net(batch)
        finally:
            so.apply_struct_refs_v0 = orig_fn  # type: ignore[method-assign]

    for k in OUTPUT_KEYS:
        if k in out_calc4 and out_calc4[k] is not None:
            assert torch.equal(out_calc4[k], out_legacy[k]), f"Step-0 diff on {k} (bf16={bf16})"


def test_legacy_6row_sr_role_emb_zero_init_migration(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    tcfg = _tok_cfg()
    tok = Tokenizer(vocab, tcfg, native=False)
    torch.manual_seed(99)
    net = SpireNet(tok.layout, TINY_1130ALL, catalog).eval()
    _train_like_nonzero_so(net)
    orig_sd = net.state_dict()

    # 1. Existing 8-row 1130all checkpoint -> bit-for-bit no-op
    noop_sd = pad_sr_role_emb_state_dict(orig_sd)
    assert set(noop_sd) == set(orig_sd)
    for k in orig_sd:
        assert torch.equal(noop_sd[k], orig_sd[k]), f"unexpected change on 8-row key {k}"

    # 2. Simulated legacy 6-row sr_role_emb checkpoint + optimizer -> zero-padded to 8 rows
    legacy_sd = {k: v.clone() for k, v in orig_sd.items()}
    legacy_sd[SR_ROLE_EMB_KEY] = orig_sd[SR_ROLE_EMB_KEY][:6].clone()

    mig_sd = pad_sr_role_emb_state_dict(legacy_sd)
    assert tuple(mig_sd[SR_ROLE_EMB_KEY].shape) == (8, 16)
    assert torch.equal(mig_sd[SR_ROLE_EMB_KEY][:6], legacy_sd[SR_ROLE_EMB_KEY])
    assert torch.count_nonzero(mig_sd[SR_ROLE_EMB_KEY][6:]) == 0

    net_mig = SpireNet(tok.layout, TINY_1130ALL, catalog).eval()
    net_mig.load_state_dict(mig_sd, strict=True)

    # Exact Step-0 torch.equal on Calc3 frames (roles 1..5)
    gen = FrameGen(vocab)
    rng = np.random.default_rng(7)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
    )
    f_c3 = parse_frame(gen.frame(rng, Kind.EVENT, ctx, hashes=True))
    batch_c3 = tok.collate([tok.encode(f_c3)])
    net_ref = SpireNet(tok.layout, TINY_1130ALL, catalog).eval()
    net_ref.load_state_dict({**orig_sd, SR_ROLE_EMB_KEY: mig_sd[SR_ROLE_EMB_KEY]}, strict=True)
    with torch.no_grad():
        o1, o2 = net_mig(batch_c3), net_ref(batch_c3)
    for k in OUTPUT_KEYS:
        if k in o1 and o1[k] is not None:
            assert torch.equal(o1[k], o2[k]), f"migrated diff on {k}"

    # Optimizer padding: 6-row Adam moments -> 8-row zero-padded moments
    opt = torch.optim.AdamW(net_mig.parameters(), lr=1e-3)
    f_c4 = parse_frame(
        _make_event_relic_frame(
            vocab,
            struct_refs=[
                (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_LOSE_RELIC), 2, 0, 0, 1),
                (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), 3, 0, 0, 1),
            ],
        )
    )
    batch_c4 = tok.collate([tok.encode(f_c4)])
    net_mig.train()
    o_mig = net_mig(batch_c4)
    loss = o_mig["logits"][batch_c4["act_mask"]].sum() + o_mig["value"].sum()
    loss.backward()
    opt.step()
    opt_sd = opt.state_dict()
    # Shrink sr_role_emb moments to 6 rows to simulate legacy optimizer state
    names = {id(p): n for n, p in net_mig.named_parameters()}
    sr_pid = next(
        pid
        for grp, lgrp in zip(opt_sd["param_groups"], opt.param_groups)
        for pid, p in zip(grp["params"], lgrp["params"])
        if names[id(p)] == SR_ROLE_EMB_KEY
    )
    legacy_opt_sd = {
        "param_groups": [dict(g) for g in opt_sd["param_groups"]],
        "state": {
            pid: {
                k: (v[:6].clone() if pid == sr_pid and k != "step" else v.clone())
                for k, v in st.items()
            }
            for pid, st in opt_sd["state"].items()
        },
    }
    padded_opt_sd = pad_sr_role_emb_optimizer(legacy_opt_sd, net_mig, opt)
    assert tuple(padded_opt_sd["state"][sr_pid]["exp_avg"].shape) == (8, 16)
    assert torch.count_nonzero(padded_opt_sd["state"][sr_pid]["exp_avg"][6:]) == 0
    opt.load_state_dict(padded_opt_sd)


def test_calc4_event_relic_roles_active_sensitivity_grad_flow_and_compile(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    tcfg = _tok_cfg()
    tok = Tokenizer(vocab, tcfg, native=False)
    torch.manual_seed(314)
    net = SpireNet(tok.layout, TINY_1130ALL, catalog).eval()
    _train_like_nonzero_so(net)
    assert net.structured_obs is not None

    n_rel = vocab.embedding_rows("relic")
    r_a, r_b, r_c = 2, min(3, n_rel - 1), min(4, n_rel - 1)
    assert len({r_a, r_b, r_c}) == 3

    b_base = tok.collate(
        [
            tok.encode(
                parse_frame(
                    _make_event_relic_frame(
                        vocab,
                        struct_refs=[
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_LOSE_RELIC), r_a, 0, 0, 1),
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), r_b, 0, 0, 1),
                        ],
                    )
                )
            )
        ]
    )
    b_diff_gain = tok.collate(
        [
            tok.encode(
                parse_frame(
                    _make_event_relic_frame(
                        vocab,
                        struct_refs=[
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_LOSE_RELIC), r_a, 0, 0, 1),
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), r_c, 0, 0, 1),
                        ],
                    )
                )
            )
        ]
    )
    b_swapped_role = tok.collate(
        [
            tok.encode(
                parse_frame(
                    _make_event_relic_frame(
                        vocab,
                        struct_refs=[
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_LOSE_RELIC), r_b, 0, 0, 1),
                            (int(Table.OPTIONS), 0, int(StructRefRole.EVENT_GAIN_RELIC), r_a, 0, 0, 1),
                        ],
                    )
                )
            )
        ]
    )

    with torch.no_grad():
        o_base = net(b_base)
        o_diff = net(b_diff_gain)
        o_swap = net(b_swapped_role)

    amask = b_base["act_mask"]
    for o in (o_base, o_diff, o_swap):
        assert torch.isfinite(o["logits"][amask]).all()
        assert torch.isfinite(o["value"]).all()

    # Relic-ID sensitivity: changing offered relic id must change policy/value
    assert (o_base["logits"][amask] - o_diff["logits"][amask]).abs().max().item() > 1e-6
    # Role distinction: swapping lose <-> gain relics must change policy/value
    assert (o_base["logits"][amask] - o_swap["logits"][amask]).abs().max().item() > 1e-6

    # Step-1 gradient flow into sr_role_emb[6], sr_role_emb[7], relic embedding rows, and MLP weights
    net.train()
    net.zero_grad(set_to_none=True)
    out_tr = net(b_base)
    loss = out_tr["logits"][amask].pow(2).mean() + out_tr["value"].pow(2).mean()
    loss.backward()

    so = net.structured_obs
    assert so.sr_role_emb.weight.grad is not None
    assert so.sr_role_emb.weight.grad[6].abs().sum().item() > 0.0
    assert so.sr_role_emb.weight.grad[7].abs().sum().item() > 0.0
    assert so.sr_in.weight.grad is not None and so.sr_in.weight.grad.abs().sum().item() > 0.0
    assert so.sr_owner_out.weight.grad is not None and so.sr_owner_out.weight.grad.abs().sum().item() > 0.0
    assert so.sr_global_out.weight.grad is not None and so.sr_global_out.weight.grad.abs().sum().item() > 0.0
    assert net.ids.weight.grad is not None
    rel_off = so._relic_off
    assert net.ids.weight.grad[rel_off + r_a].abs().sum().item() > 0.0
    assert net.ids.weight.grad[rel_off + r_b].abs().sum().item() > 0.0

    # torch.compile(fullgraph=True) with zero graph breaks
    net.eval()
    compiled = torch.compile(net, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        o_c = compiled(b_base)
    assert torch.allclose(o_c["logits"][amask], o_base["logits"][amask], atol=1e-5)
    assert torch.allclose(o_c["value"], o_base["value"], atol=1e-5)


def test_live_windows_spirehost_calc4_roundtrip(tmp_path: Path) -> None:
    """Live protocol roundtrip against built SpireHost.exe (skipped if binary/game/catalog absent).

    Exercises real deterministic seeds hitting TeaMaster (seed=6), WuppyInTrouble (seed=12),
    RelicTrader (seed=28), and TheInsatiable / SandpitPower (seed=11) under BOTH rf=16775963
    and rf=33553179, verifying:
    - 0 frame_problems on all frames
    - 3-way tokenizer parity (native C == NumPy == reference)
    - active EventLoseRelic (6) & EventGainRelic (7) STRUCT_REF rows and SandpitPower TurnFlag
      lethal detection on rf=33553179 frames, with finite forward outputs & Step-1 gradients.
    """
    vocab_p = CALC4_VOCAB_DIR / "vocab.json"
    cat_p = CALC4_VOCAB_DIR / "catalog.json"
    if not (CALC4_HOST_EXE.is_file() and CALC4_GAME_DIR.is_dir() and vocab_p.is_file() and cat_p.is_file()):
        pytest.skip(f"SpireHost.exe, game dir, or catalog not present ({CALC4_HOST_EXE}, {CALC4_VOCAB_DIR})")

    from spire.host import HostConfig, HostProcess
    from spire.schema import MapNodeCol, OptionCol, TurnCol

    vocab = Vocab.load(vocab_p)
    catalog = Catalog.load(cat_p, vocab)
    tcfg = _tok_cfg()
    tok_c = Tokenizer(vocab, tcfg, native=True)
    tok_py = Tokenizer(vocab, tcfg, native=False)
    assert tok_c.native

    torch.manual_seed(20261130)
    net_c4 = SpireNet(tok_c.layout, TINY_1130ALL, catalog).eval()
    _train_like_nonzero_so(net_c4)

    char_id = vocab["character"].index["IRONCLAD"]
    unk_pt = vocab["enum:MapPointType"].index["Unknown"]
    rew_relic = vocab["enum:RewardType"].index["Relic"]
    rew_gold = vocab["enum:RewardType"].index["Gold"]
    ev_idx = vocab["event"].index
    sandpit_id = vocab["power"].index["SANDPIT_POWER"]

    rf_c3 = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
        calc4=False,
    )
    rf_c4 = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
        calc4=True,
    )
    assert rf_c3 == 16_775_963 and rf_c4 == 33_553_179

    def _pick(f: Any, *, stall_on_sandpit: bool = False) -> int:
        acts = f.table(Table.ACTIONS)
        kind = int(f.glob[G.KIND])
        if kind == int(Kind.MAP):
            nodes = f.table(Table.MAP_NODES)
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.TRAVEL):
                    r = int(acts[i, ActionCol.SRC_ROW])
                    if 0 <= r < len(nodes) and int(nodes[r, MapNodeCol.POINT_TYPE]) == unk_pt:
                        return i
            return 0
        if kind == int(Kind.COMBAT):
            if stall_on_sandpit:
                pows = f.table(Table.POWERS)
                if len(pows) and (pows[:, PowerCol.POWER_ID] == sandpit_id).any():
                    for i in range(len(acts)):
                        if int(acts[i, ActionCol.VERB]) == int(Verb.END_TURN):
                            return i
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.PLAY_CARD) and int(acts[i, ActionCol.TGT_ROW]) >= 0:
                    return i
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.PLAY_CARD):
                    return i
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.END_TURN):
                    return i
            return 0
        if kind == int(Kind.REWARD):
            opts = f.table(Table.OPTIONS)
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION):
                    r = int(acts[i, ActionCol.SRC_ROW])
                    if 0 <= r < len(opts) and int(opts[r, OptionCol.KEY_ID]) in (rew_relic, rew_gold):
                        return i
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.PROCEED):
                    return i
            return 0
        if kind == int(Kind.SHOP):
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.PROCEED):
                    return i
        if kind == int(Kind.CARD_REWARD):
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD):
                    return i
            for i in range(len(acts)):
                if int(acts[i, ActionCol.VERB]) == int(Verb.SKIP):
                    return i
        if kind == int(Kind.TREASURE):
            for v in (int(Verb.OPEN_CHEST), int(Verb.CHOOSE_OPTION), int(Verb.PROCEED)):
                for i in range(len(acts)):
                    if int(acts[i, ActionCol.VERB]) == v:
                        return i
        if kind == int(Kind.CARD_SELECT):
            for v in (int(Verb.CONFIRM_SELECTION), int(Verb.SKIP), int(Verb.SELECT_CARD)):
                for i in range(len(acts)):
                    if int(acts[i, ActionCol.VERB]) == v:
                        return i
        return 0

    def _run_until(hp: HostProcess, seed: int, rf: int, stop_pred: Any, max_steps: int, *, stall_on_sandpit: bool = False) -> Any:
        f = hp.reset_with(ResetCmd(characters=(char_id,), ascension=0, seed=seed, flags=rf, max_decisions=max_steps + 50))
        for _ in range(max_steps):
            if stop_pred(f) or f.is_terminal:
                return f
            f = hp.step(_pick(f, stall_on_sandpit=stall_on_sandpit))
        return f

    targets = [
        ("TEA_MASTER", 6, lambda f: int(f.glob[G.KIND]) == int(Kind.EVENT) and int(f.glob[G.EVENT_ID]) == ev_idx["TEA_MASTER"], 40, False),
        ("WUPPY_IN_TROUBLE", 12, lambda f: int(f.glob[G.KIND]) == int(Kind.EVENT) and int(f.glob[G.EVENT_ID]) == ev_idx["WUPPY_IN_TROUBLE"], 100, False),
        ("RELIC_TRADER", 28, lambda f: int(f.glob[G.KIND]) == int(Kind.EVENT) and int(f.glob[G.EVENT_ID]) == ev_idx["RELIC_TRADER"], 500, False),
        (
            "SANDPIT_AMT1",
            11,
            lambda f: int(f.glob[G.KIND]) == int(Kind.COMBAT)
            and len(f.table(Table.POWERS)) > 0
            and bool(((f.table(Table.POWERS)[:, PowerCol.POWER_ID] == sandpit_id) & (f.table(Table.POWERS)[:, PowerCol.AMOUNT] == 1)).any()),
            1000,
            True,
        ),
    ]

    cmd = (
        str(CALC4_HOST_EXE), "--serve",
        "--game-dir", str(CALC4_GAME_DIR),
        "--vocab-dir", str(CALC4_VOCAB_DIR),
        "--allow-debug-options", "--hp", "9999",
    )
    hp = HostProcess(HostConfig(
        command=cmd,
        expected_hashes=(vocab.hash, catalog.hash),
        verify_hashes=True,
        log_path=str(tmp_path / "calc4_host.stderr.log"),
    ))
    captured_c3: dict[str, Any] = {}
    captured_c4: dict[str, Any] = {}
    try:
        for name, seed, pred, max_steps, stall in targets:
            captured_c3[name] = _run_until(hp, seed, rf_c3, pred, max_steps, stall_on_sandpit=stall)
            captured_c4[name] = _run_until(hp, seed, rf_c4, pred, max_steps, stall_on_sandpit=stall)
    finally:
        hp.close()

    # Verify every target was hit identically (same step_id) under rf=16775963 & rf=33553179
    for name, _, pred, _, _ in targets:
        f3, f4 = captured_c3[name], captured_c4[name]
        assert pred(f3), f"rf=16775963 failed to reach {name}"
        assert pred(f4), f"rf=33553179 failed to reach {name}"
        assert f3.step_id == f4.step_id, f"{name}: step_id diverged ({f3.step_id} vs {f4.step_id})"
        assert frame_problems(f3) == []
        assert frame_problems(f4) == []
        # 3-way tokenizer parity on both rf=16775963 and rf=33553179
        for tag, fr in (("c3", f3), ("c4", f4)):
            sc, spy, sref = tok_c.encode(fr), tok_py.encode(fr), encode_reference(tok_py, fr)
            assert np.array_equal(sc.types, spy.types) and np.array_equal(sc.raw, spy.raw) and np.array_equal(sc.rel, spy.rel), (name, tag)
            assert np.array_equal(sref.types, spy.types) and np.array_equal(sref.raw, spy.raw) and np.array_equal(sref.rel, spy.rel), (name, tag)

    # Check exact Calc4 STRUCT_REF counts on event frames (0 on rf=16775963; expected >0 on rf=33553179)
    for ev_name, want_lose, want_gain in (
        ("TEA_MASTER", 0, 3),
        ("WUPPY_IN_TROUBLE", 0, 2),
        ("RELIC_TRADER", 3, 3),
    ):
        sr3 = captured_c3[ev_name].struct_refs
        sr4 = captured_c4[ev_name].struct_refs
        assert sr3 is not None and sr4 is not None
        if len(sr3):
            assert int(sr3[:, StructRefCol.ROLE].max()) <= 5, f"{ev_name}: Calc4 roles leaked under rf=16775963"
        n_lose = int((sr4[:, StructRefCol.ROLE] == int(StructRefRole.EVENT_LOSE_RELIC)).sum())
        n_gain = int((sr4[:, StructRefCol.ROLE] == int(StructRefRole.EVENT_GAIN_RELIC)).sum())
        assert (n_lose, n_gain) == (want_lose, want_gain), f"{ev_name}: got ({n_lose}, {n_gain})"

    # Check SandpitPower Amount=1: rf=16775963 has LETHAL_NOW=0, rf=33553179 sets LETHAL_NOW=1!
    t3 = int(captured_c3["SANDPIT_AMT1"].turn[0, TurnCol.FLAGS])
    t4 = int(captured_c4["SANDPIT_AMT1"].turn[0, TurnCol.FLAGS])
    assert (t3 & int(TurnFlag.LETHAL_NOW)) == 0, f"expected Calc3 Sandpit LETHAL_NOW=0, got flags={t3}"
    assert (t4 & int(TurnFlag.LETHAL_NOW)) != 0, f"expected Calc4 Sandpit LETHAL_NOW=1, got flags={t4}"

    # Verify finite outputs on ALL live rf=16775963 frames
    batch_c3 = tok_c.collate([tok_c.encode(captured_c3[n]) for n, *_ in targets])
    with torch.no_grad():
        out_c4_on_c3 = net_c4(batch_c3)
    assert torch.isfinite(out_c4_on_c3["logits"][batch_c3["act_mask"]]).all()
    assert torch.isfinite(out_c4_on_c3["value"]).all()

    # Full forward + Step-1 backward on ALL live rf=33553179 frames (TeaMaster, Wuppy, RelicTrader, Sandpit)
    batch_c4 = tok_c.collate([tok_c.encode(captured_c4[n]) for n, *_ in targets])
    amask_c4 = batch_c4["act_mask"]
    net_c4.train()
    net_c4.zero_grad(set_to_none=True)
    out_c4 = net_c4(batch_c4)
    assert torch.isfinite(out_c4["logits"][amask_c4]).all() and torch.isfinite(out_c4["value"]).all()
    (out_c4["logits"][amask_c4].pow(2).mean() + out_c4["value"].pow(2).mean()).backward()
    assert net_c4.structured_obs is not None
    assert net_c4.structured_obs.sr_role_emb.weight.grad is not None
    assert net_c4.structured_obs.sr_role_emb.weight.grad[6].abs().sum().item() > 0.0
    assert net_c4.structured_obs.sr_role_emb.weight.grad[7].abs().sum().item() > 0.0
