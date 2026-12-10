"""Comprehensive tests for Public Inputs v2 (``CONTRACT_INPUT_1129.md``, Amended 16:12 JST).

Covers:
1. Schema constants, ``ResetFlag.PUBLIC_INPUTS_V2`` (bit 13 = 8192; 8987 & 15131), ``RelicFlag.TRIGGER_ARMED``
   (bit 3 = 8), ``HandFlag`` untouched (bits 0..3 only!), ``n_tables_for`` (+4), ``MAX_FRAME_BYTES_PUBLIC_V2`` (+10496).
2. Wire parsing & ``frame_problems`` / ``public_inputs_v2_problems`` across every combination of
   ``(forecast, calc, structured_obs, public_inputs_v2, hidden)`` + corruption rejection.
3. 3-way tokenizer parity: native C (``spire._native`` v8) == NumPy batch == reference (``tokenize_ref``),
   including mixed batches with/without Table 20 and Tables 21-24, with/without ``sort=True``.
4. Strict Flag-OFF invariance: ``public_inputs_v2=False`` leaves layout width/n_types/n_wide/reset_flags unchanged
   and strictly rejects Tables 21-24.
5. Exact 0.0 Step-0 parity + active sensitivity + Step-1 gradient flow across EVERY channel:
   - Item #3: 7 untracked owned relics ``RelicFlag.TRIGGER_ARMED`` (without mutating ``RELICS.STATUS``)
   - Items #4/#5/#6: Table 21 ``PUB_RUN`` (removal count/price + gold affordability, act weak pool & encounter history,
     exact ``?``-room probs)
   - Items #2/#7: Table 22 ``PUB_CARD_META`` roles 1..4 (``HistoryCourse``, ``SwipePower`` w/ ``EnchantAmount``,
     ``NightmarePower``, ``PaelsTooth`` unordered multiset permutation invariance!)
   - Item #9 + Poison/Doom phase + Fool StuckArrows: Table 23 ``PUB_FOE_PASSIVE`` (5 cols, 7 flag bits; Fool 2/1 vs
     1/2 stuck arrows swap; Poison-before-acting vs Doom-after-acting!)
   - Item #8 + ``MAD_SCIENCE`` TinkerTime: Table 24 ``PUB_CARD_ROW_EXTRA`` (6 cols; Bolas 2-copy zero-split zero-step
     parity + active sensitivity; ``MAD_SCIENCE`` Attack+Sapping vs Attack+Violence dual-cultist separation + mixed
     multiset pile permutation invariance + zero-split zero-step parity!)
   - Verified on BOTH 4M-style (``structured_obs=False``, no Mechs) AND 19M-style (``structured_obs=True`` +
     ``relic_mech=True, class_mech=True, tactical_mech=True``)!
6. Lossless checkpoint migration (``migrate_public_inputs_v2`` CLI/lib + ``Learner.load(..., migrate_public_inputs_v2=True)``):
   preserves every old weight, EMA, AdamW moment/step, counters, and RNG; exact ``load_policy_net`` round-trip;
   all 6 zero-init output projections receive non-zero finite Step-1 gradients!
7. ``torch.compile(backend="aot_eager", fullgraph=True)`` zero-graph-break verification + CUDA GraphRunner when GPU free.
8. Standalone ``verify_zero_step_v2`` CLI & ``verify_pairs`` verification (both truth-fixes-OFF 100% 0.0 AND
   truth-fix accounting for Disintegration / Poison-vs-Doom / Adroit!).
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import spire.tokenize as T
from spire.evalpanel import load_policy_net
from spire.learner import Learner, PPOConfig
from spire.migrate_public_inputs_v2 import (
    migrate_checkpoint,
    migrate_public_inputs_v2_weights,
    public_inputs_v2_added_keys,
)
from spire.model import OUTPUT_KEYS, GraphRunner, ModelConfig, SpireNet, model_config_dict
from spire.proto import frame_message, frame_problems, parse_frame, public_inputs_v2_problems
from spire.schema import (
    DIR_STRIDE,
    PUB_CARD_META_N_COLS,
    PUB_CARD_ROW_EXTRA_MAX_ROWS,
    PUB_CARD_ROW_EXTRA_N_COLS,
    PUB_CARD_ROW_EXTRA_TABLE,
    PUB_FOE_PASSIVE_N_COLS,
    PUB_RUN_N_COLS,
    PUB_V2_MAX_BYTES,
    PUB_V2_N_COLS,
    PUB_V2_TABLES,
    RESET_FLAGS_DEFAULT,
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    FoeCol,
    G,
    HandFlag,
    ItemZone,
    Kind,
    PowerCol,
    PubCardMetaFlag,
    PubCardMetaRole,
    PubCardRowExtraFlag,
    PubFoePassiveFlag,
    PubMapNodeOddsFlag,
    PubParentMenuFlag,
    PubParentMenuItemKind,
    PubParentMenuVocabCat,
    RelicCol,
    RelicFlag,
    ResetFlag,
    SchemaError,
    StructRefRole,
    Table,
    TurnCol,
    TurnFlag,
    Verb,
    Zone,
    n_tables_for,
    reset_flags_for,
)
from spire.synth import FrameBuilder, FrameGen, keep_trailers, strip_map_in_combat
from spire.tokenize import BatchShape, Ent, Tokenizer, TokenizerConfig
from spire.tokenize_ref import encode_reference
from spire.train import ModelSection, TrainConfig, config_dict
from spire.verify_zero_step_v2 import main as verify_cli_main
from spire.verify_zero_step_v2 import verify_pairs
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

TINY = ModelConfig(d_model=48, n_layers=2, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32)


@pytest.fixture(scope="module")
def vocab() -> Vocab:
    return Vocab(make_synthetic_vocab())


@pytest.fixture(scope="module")
def catalog(vocab: Vocab) -> Catalog:
    return Catalog(make_synthetic_catalog(vocab, seed=1), vocab)


@pytest.fixture(scope="module")
def gen(vocab: Vocab) -> FrameGen:
    return FrameGen(vocab)


def _activate_zero_init(net: SpireNet, seed: int = 321, std: float = 0.25) -> None:
    """Fill zero-init PublicInputsV2 output projections with deterministic non-zero weights for sensitivity checks."""
    assert net.public_inputs_v2 is not None
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for rel_name in net.public_inputs_v2.zero_init_param_names:
            p = dict(net.public_inputs_v2.named_parameters())[rel_name]
            p.copy_(torch.empty(p.shape, dtype=p.dtype).normal_(0.0, std, generator=g).to(p.device))


def _shared_shape(s1: Any, t1: Tokenizer, s2: Any, t2: Tokenizer) -> BatchShape:
    a, b = t1.shape_of([s1]), t2.shape_of([s2])
    return BatchShape(1, max(a.tokens, b.tokens), max(a.actions, b.actions), max(a.kids, b.kids),
                      max(a.vars, b.vars), max(a.edges, b.edges), max(a.rows, b.rows))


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


def _empty_pv2() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([[0, 75, 0, 0, 3, 0, 0, 1000, 0, 200, 300, 8500]], np.int64),
        np.zeros((0, PUB_CARD_META_N_COLS), np.int64),
        np.zeros((0, PUB_FOE_PASSIVE_N_COLS), np.int64),
        np.zeros((0, PUB_CARD_ROW_EXTRA_N_COLS), np.int64),
    )


# --------------------------------------------------------------------------- 1. Schema constants, flags, wire parsing


def test_schema_constants_and_reset_flags() -> None:
    assert int(ResetFlag.PUBLIC_INPUTS_V2) == 1 << 13 == 8192
    assert int(RelicFlag.TRIGGER_ARMED) == 1 << 3 == 8
    assert max(int(f) for f in HandFlag) == (1 << 3)  # HandFlag untouched (bits 0..3 only!)
    assert PUB_V2_TABLES == (21, 22, 23, 24, 25, 26)
    assert PUB_V2_N_COLS == (12, 13, 5, 6, 7, 8)
    assert PUB_V2_MAX_BYTES == 15272
    assert n_tables_for(True, True, hidden=False, structured_obs=False, public_inputs_v2=True) == 26
    assert n_tables_for(True, True, hidden=False, structured_obs=True, public_inputs_v2=True) == 27
    assert n_tables_for(True, True, hidden=True, structured_obs=True, public_inputs_v2=True) == 28
    legacy_v2 = reset_flags_for(True, RESET_FLAGS_DEFAULT, calc=True, map_in_combat=True, public_inputs_v2=True)
    struct_v2 = reset_flags_for(
        True, RESET_FLAGS_DEFAULT, calc=True, map_in_combat=True,
        known_draw_positions=True, structured_obs=True, public_inputs_v2=True,
    )
    assert legacy_v2 == 8987
    assert struct_v2 == 15131
    assert reset_flags_for(True, struct_v2, calc=True, map_in_combat=True,
                           known_draw_positions=True, structured_obs=True, public_inputs_v2=False) == 6939


@pytest.mark.parametrize("fc", [False, True])
@pytest.mark.parametrize("calc", [False, True])
@pytest.mark.parametrize("sr", [False, True])
@pytest.mark.parametrize("pv2", [False, True])
@pytest.mark.parametrize("hd", [False, True])
def test_trailer_chain_all_combinations(gen: FrameGen, fc: bool, calc: bool, sr: bool, pv2: bool, hd: bool) -> None:
    """Every combination of FORECAST / CALC / STRUCT_REF / PUB_V2 (21-24) / HDRAW parses & round-trips cleanly."""
    rng = np.random.default_rng(100 + fc + 2 * calc + 4 * sr + 8 * pv2 + 16 * hd)
    ctx = gen.random_ctx(rng, 1)
    flags = reset_flags_for(fc, calc=calc, structured_obs=sr, public_inputs_v2=pv2) | (int(ResetFlag.HIDDEN) if hd else 0)
    ctx.reset_flags = flags
    for kind in (Kind.COMBAT, Kind.EVENT, Kind.MAP):
        p = gen.frame(rng, kind, ctx, hashes=True)
        f = parse_frame(p, verify_hashes=True)
        assert (f.forecast is not None) == fc
        assert (f.cc_rows is not None) == calc
        assert (f.struct_refs is not None) == sr
        assert (f.pub_rows is not None) == pv2
        assert (f.hdraw is not None) == hd
        assert frame_problems(f) == []
        q = keep_trailers(p, forecast=fc, calc=calc, structured_obs=sr, public_inputs_v2=pv2, hidden=hd)
        assert q == p
        if pv2:
            assert f.pub_run is not None and f.pub_run.shape == (1, 12)
            assert f.pub_card_meta is not None and f.pub_card_meta.shape[1] == 13
            assert f.pub_foe_passive is not None and f.pub_foe_passive.shape[1] == 5
            assert f.pub_card_row_extra is not None and f.pub_card_row_extra.shape[1] == 6
            assert public_inputs_v2_problems(f) == []
            # strip_map_in_combat preserves PUB_V2 trailers too!
            stripped = strip_map_in_combat(p)
            fs = parse_frame(stripped, verify_hashes=True)
            assert fs.pub_rows == f.pub_rows


def test_pub_v2_parse_and_invariant_rejection() -> None:
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=50, max_hp=80)
    b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=50, max_hp=80, alive=1, hittable=1)
    b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=3, hp=30, max_hp=30, alive=1, hittable=1)
    b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=1, hand_flags=1)
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    pr, pcm, pf, pce = _empty_pv2()
    # Bad unknown prob sum
    pr_bad = pr.copy()
    pr_bad[0, 11] = 100
    b.pub_v2 = (pr_bad, pcm, pf, pce)
    assert any("10000" in m for m in public_inputs_v2_problems(parse_frame(b.build(hashes=True))))

    # Unsorted PUB_CARD_ROW_EXTRA
    pce_bad = np.array([
        [0, 0, 2, 1, 1, int(PubCardRowExtraFlag.IS_MAD_SCIENCE)],
        [0, 0, 1, 1, 1, int(PubCardRowExtraFlag.IS_MAD_SCIENCE)],
    ], np.int64)
    b.pub_v2 = (pr, pcm, pf, pce_bad)
    assert any("strictly ascending" in m for m in public_inputs_v2_problems(parse_frame(b.build(hashes=True))))

    # Corrupt wire header: row count exceeding PUB_CARD_ROW_EXTRA_MAX_ROWS
    b.pub_v2 = (pr, pcm, pf, np.array([[0, 0, 1, 1, 1, int(PubCardRowExtraFlag.IS_MAD_SCIENCE)]], np.int64))
    raw_bytes = b.build(hashes=True)
    f = parse_frame(raw_bytes, verify_hashes=True)
    assert f.pub_off is not None
    w = np.frombuffer(raw_bytes, "<i4").copy()
    dir_pos = f.pub_off[3] - DIR_STRIDE
    w[dir_pos + 1] = PUB_CARD_ROW_EXTRA_MAX_ROWS + 1
    with pytest.raises(SchemaError):
        parse_frame(w.tobytes())


# --------------------------------------------------------------------------- 2. Native C == NumPy == Reference parity


@pytest.mark.parametrize(
    "cfg_kw",
    [
        {"public_inputs_v2": True},
        {"forecast": True, "calc": True, "public_inputs_v2": True},
        {"forecast": True, "calc": True, "map_tokens": "no_combat", "route_summary": True, "public_inputs_v2": True},
        {"forecast": True, "calc": True, "map_tokens": "no_combat", "route_summary": True,
         "structured_obs": True, "public_inputs_v2": True},
        {"forecast": True, "calc": True, "coop_features": True, "mend_target": True,
         "structured_obs": True, "public_inputs_v2": True},
    ],
)
def test_native_numpy_reference_parity_public_inputs_v2(vocab: Vocab, gen: FrameGen, cfg_kw: dict[str, Any]) -> None:
    """Native C (v8), NumPy batch, and tokenize_ref produce bit-identical Samples & Batches across mixed frames."""
    cfg = TokenizerConfig(**cfg_kw)
    tok_np = Tokenizer(vocab, cfg, native=False)
    tok_c = Tokenizer(vocab, cfg, native=True)
    assert T._native is not None and tok_c.native and tok_c._native_collate

    rng = np.random.default_rng(2026)
    frames = []
    for i in range(16):
        ctx = gen.random_ctx(rng, 2 if cfg.coop_features else 1)
        has_sr = cfg.structured_obs and (i % 3 != 0)
        has_pv2 = (i % 2 == 0)
        ctx.reset_flags = reset_flags_for(
            cfg.forecast, calc=cfg.calc, map_in_combat=cfg.route_summary,
            structured_obs=has_sr, public_inputs_v2=has_pv2,
        )
        kind = (Kind.COMBAT, Kind.EVENT, Kind.MAP, Kind.REWARD, Kind.SHOP)[i % 5]
        frames.append(parse_frame(gen.frame(rng, kind, ctx, hashes=True)))

    for sort in (False, True):
        eb_np = tok_np.encode_batch(frames, sort=sort)
        eb_c = tok_c.encode_batch(frames, sort=sort)
        assert np.array_equal(eb_np.types, eb_c.types)
        assert np.array_equal(eb_np.raw, eb_c.raw)
        assert np.array_equal(eb_np.rel, eb_c.rel)
        assert np.array_equal(eb_np.edges, eb_c.edges)
        assert np.array_equal(eb_np.cond, eb_c.cond)
        assert np.array_equal(eb_np.counts, eb_c.counts)
        if not sort:
            for i, f in enumerate(frames):
                ref = encode_reference(tok_np, f)
                got = eb_c.sample(i)
                assert np.array_equal(ref.types, got.types)
                assert np.array_equal(ref.raw, got.raw)
                assert np.array_equal(ref.rel, got.rel)
                assert np.array_equal(ref.edges, got.edges)
                assert ref.counts == got.counts


def test_public_inputs_v2_off_is_unchanged(vocab: Vocab, gen: FrameGen) -> None:
    """When public_inputs_v2=False, layout width/n_types/n_wide match legacy and Tables 21-24 are strictly rejected."""
    tok_off = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, map_tokens="no_combat", route_summary=True, structured_obs=True))
    tok_on = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, map_tokens="no_combat", route_summary=True,
                                              structured_obs=True, public_inputs_v2=True))
    assert tok_off.width == tok_on.width
    assert tok_off.layout.n_types == tok_on.layout.n_types
    assert tok_off.layout.n_wide == tok_on.layout.n_wide
    assert tok_off.layout.n_rows == tok_on.layout.n_rows

    rng = np.random.default_rng(7)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = reset_flags_for(True, calc=True, map_in_combat=True, structured_obs=True, public_inputs_v2=True)
    f = parse_frame(gen.frame(rng, Kind.COMBAT, ctx, hashes=True))
    with pytest.raises(AssertionError):
        tok_off.encode(f)
    # Also verify non-structured + v2 rejects Table 20!
    tok_leg_v2 = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, map_tokens="no_combat", route_summary=True,
                                                  structured_obs=False, public_inputs_v2=True))
    with pytest.raises(AssertionError):
        tok_leg_v2.encode(f)


# --------------------------------------------------------------------------- 3. All channels: Zero-Step Parity + Sensitivity


def _build_rich_combat_frame(
    *,
    relic_armed: bool = False,
    bolas_ret_cnt: int = 0,
    ms_variants: list[tuple[int, int, int]] | None = None,  # (card_type, rider, count) on card row 0 (hand) or row 1 (discard)
    ms_on_hand: bool = True,
    stuck_arrows: tuple[int, int] = (0, 0),
    passive_dmg: tuple[int, int, int] = (0, 0, 0),  # (end_dmg, next_dmg, flags) on enemy 0
    pub_run_row: list[int] | None = None,
    pcm_rows: list[list[int]] | None = None,
    with_pv2: bool = True,
    with_calc: bool = False,
    with_sr: bool = False,
) -> bytes:
    """Controlled dual-enemy combat scene supporting Bolas 2-copy, MAD_SCIENCE dual-cultist, Fool StuckArrows,
    RelicFlag.TRIGGER_ARMED, PUB_RUN, PUB_CARD_META (roles 1..4), and PUB_FOE_PASSIVE."""
    b = FrameBuilder()
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.IN_COMBAT], b.glob[G.ACTING_SEAT] = int(Kind.COMBAT), 1, 1, 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1,
          hp=12, max_hp=70, gold=140, energy=1, max_energy=3, hand_count=1, discard_count=2)
    b.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=2, hp=12, max_hp=70, alive=1, hittable=1)
    # Two enemies (e.g. Dual Cultists: 40 HP / 11 dmg left, 20 HP / 3 dmg right; or two identical Fool arrow targets)
    e0 = b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=3, hp=40, max_hp=40, block=0, alive=1, hittable=1)
    e1 = b.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=1, model_id=3, hp=20, max_hp=20, block=0, alive=1, hittable=1)
    # Power on enemy 0 (e.g. SwipePower / NightmarePower target)
    p0_rows = b.new_rows(Table.POWERS, 1)
    p0_rows[0, [PowerCol.POWER_ID, PowerCol.AMOUNT, PowerCol.VISIBLE_MASK]] = [2, 1, 1]
    b.attach(Table.POWERS, e0, p0_rows)
    # Owned relic (row 0) — RELICS.STATUS never mutated!
    r_flags = int(RelicFlag.TRIGGER_ARMED) if relic_armed else 0
    b.add(Table.RELICS, seat=0, zone=int(ItemZone.OWNED), pos=0, relic_id=2, status=1, counter=-1, flags=r_flags)
    # Card row 0: HAND card (e.g. MAD_SCIENCE) with two legal targeted actions (enemy 0, enemy 1)
    c0 = b.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=2, energy_cost=1, hand_flags=1)
    # Card row 1: DISCARD multiset row with COUNT = 2 (e.g. 2x Bolas or mixed MAD_SCIENCE pile — NEVER SPLIT!)
    c1 = b.add(Table.CARDS, zone=int(Zone.DISCARD), seat=0, pos=-1, count=2, card_id=3, energy_cost=0, hand_flags=0)
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=e0)
    b.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=e1)

    if with_calc:
        turn = np.array([[0, 12, 0, 14, 0, 0, 0, 14, 14, 0, int(TurnFlag.LETHAL_NOW)]], np.int64)
        foe = np.array([[e0, 40, 12, 11, 0], [e1, 20, 12, 3, 0]], np.int64)
        route = np.zeros((0, 12), np.int64)
        b.calc = (turn, foe, route)
    if with_sr:
        b.struct_refs = np.zeros((0, 7), np.int64)
    if with_pv2:
        pr = np.array([pub_run_row if pub_run_row is not None else [1, 100, 2, 1, 3, 2, 3, 1500, 500, 500, 500, 7000]], np.int64)
        pcm = np.array(pcm_rows, np.int64) if pcm_rows else np.zeros((0, PUB_CARD_META_N_COLS), np.int64)
        pf = np.array([
            [e0, passive_dmg[0], passive_dmg[1], stuck_arrows[0], passive_dmg[2]],
            [e1, 0, 0, stuck_arrows[1], 0],
        ], np.int64)
        pce_list: list[list[int]] = []
        if ms_variants:
            target_row = c0 if ms_on_hand else c1
            for ct, rd, vc in sorted(ms_variants):
                pce_list.append([target_row, 0, ct, rd, vc, int(PubCardRowExtraFlag.IS_MAD_SCIENCE)])
        if bolas_ret_cnt > 0:
            pce_list.append([c1, bolas_ret_cnt, 0, 0, 0, int(PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)])
        pce_list.sort(key=lambda x: (x[0], x[2], x[3]))
        pce = np.array(pce_list, np.int64) if pce_list else np.zeros((0, PUB_CARD_ROW_EXTRA_N_COLS), np.int64)
        b.pub_v2 = (pr, pcm, pf, pce)
    return b.build(hashes=True)


@pytest.mark.parametrize("arch", ["4m_legacy", "19m_structured_mech"])
def test_zero_step_exact_parity_all_channels_4m_and_19m(vocab: Vocab, catalog: Catalog, arch: str) -> None:
    """Exact 0.0 bit-identical Step-0 parity on BOTH 4M non-StructuredObs and 19M StructuredObs+All-3-Mechs,
    even when ALL 9 additive channels (including Bolas 2-copy, mixed MAD_SCIENCE, StuckArrows, TriggerArmed,
    PUB_RUN, PUB_CARD_META roles 1..4, PUB_FOE_PASSIVE 7-bit flags) are simultaneously populated!"""
    is_19m = arch == "19m_structured_mech"
    t_old = Tokenizer(vocab, TokenizerConfig(calc=is_19m, structured_obs=is_19m), native=True)
    t_new = Tokenizer(vocab, TokenizerConfig(calc=is_19m, structured_obs=is_19m, public_inputs_v2=True), native=True)
    m_old_cfg = replace(
        TINY,
        structured_obs=is_19m,
        relic_mech=is_19m,
        class_mech=is_19m,
        tactical_mech=is_19m,
    )
    m_new_cfg = replace(m_old_cfg, public_inputs_v2=True)
    torch.manual_seed(42)
    old_net = SpireNet(t_old.layout, m_old_cfg, catalog).eval()
    new_net = SpireNet(t_new.layout, m_new_cfg, catalog).eval()
    new_net.load_state_dict(migrate_public_inputs_v2_weights(old_net.state_dict(), new_net), strict=True)

    f_off = parse_frame(_build_rich_combat_frame(with_pv2=False, with_calc=is_19m, with_sr=is_19m), verify_hashes=True)
    f_on = parse_frame(
        _build_rich_combat_frame(
            relic_armed=True,
            bolas_ret_cnt=1,  # 1 of 2 Bolas returning in unsplit Discard row (count=2)!
            ms_variants=[(1, 1, 1), (1, 2, 1)],  # mixed MAD_SCIENCE variants on same unsplit row!
            ms_on_hand=False,
            stuck_arrows=(2, 1),
            passive_dmg=(52, 3, int(PubFoePassiveFlag.END_TURN_CAN_KILL | PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW)),
            pub_run_row=[2, 125, 3, 2, 3, 2, 3, 2000, 1000, 500, 500, 6000],
            pcm_rows=[
                [int(Table.POWERS), 0, int(PubCardMetaRole.POWER_STOLEN_CARD), 2, 1, 2, 3, 1, 12, -1, 0,
                 int(PubCardMetaFlag.ENCHANT_SHOW_AMOUNT), 1],
                [int(Table.RELICS), 0, int(PubCardMetaRole.HISTORY_COURSE_ATTACK), 3, 0, 0, -1, 2, 18, -1, 0,
                 int(PubCardMetaFlag.IS_AUTO_PLAY), 1],
                [int(Table.RELICS), 0, int(PubCardMetaRole.RELIC_STORED_CARD), 4, 1, 0, -1, -1, -1, -1, 0, 0, 2],
            ],
            with_pv2=True,
            with_calc=is_19m,
            with_sr=is_19m,
        ),
        verify_hashes=True,
    )
    assert frame_problems(f_on) == []
    # Verify ZERO CARDS split!
    assert np.array_equal(f_off.table(Table.CARDS), f_on.table(Table.CARDS))
    assert np.array_equal(f_off.actions, f_on.actions)

    s_off, s_on = t_old.encode(f_off), t_new.encode(f_on)
    sh = _shared_shape(s_off, t_old, s_on, t_new)
    with torch.inference_mode():
        y_off = old_net(t_old.collate([s_off], shape=sh))
        y_on = new_net(t_new.collate([s_on], shape=sh))
    _assert_bit_exact(y_off, y_on)


def test_all_channels_active_sensitivity_and_invariance(vocab: Vocab, catalog: Catalog) -> None:
    """After activating zero-init output weights, EVERY channel (RelicFlag.TRIGGER_ARMED, PUB_RUN, PUB_CARD_META
    roles 1..4 + PaelsTooth permutation invariance, PUB_FOE_PASSIVE StuckArrows 2/1 vs 1/2 + Poison vs Doom phase,
    PUB_CARD_ROW_EXTRA Bolas 2-copy + MAD_SCIENCE Sapping vs Violence + mixed-pile permutation invariance)
    produces clean, distinct representations and action logits!"""
    tok = Tokenizer(vocab, TokenizerConfig(public_inputs_v2=True), native=True)
    torch.manual_seed(99)
    net = SpireNet(tok.layout, replace(TINY, public_inputs_v2=True), catalog).eval()
    _activate_zero_init(net)

    def run(**kw: Any) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        f = parse_frame(_build_rich_combat_frame(with_pv2=True, **kw), verify_hashes=True)
        return _run_with_repr(net, tok.collate([tok.encode(f)]))

    # 1. RelicFlag.TRIGGER_ARMED (OFF vs ON)
    y0, h0 = run(relic_armed=False)
    y1, h1 = run(relic_armed=True)
    assert _max_repr_diff(h0, h1) > 1e-2 and _max_logit_diff(y0, y1, 3) > 1e-6

    # 2. Bolas 2-copy in Discard: 0 returning vs 1 returning vs 2 returning (CARDS row UNSPLIT!)
    yb0, hb0 = run(bolas_ret_cnt=0)
    yb1, hb1 = run(bolas_ret_cnt=1)
    yb2, hb2 = run(bolas_ret_cnt=2)
    assert _max_repr_diff(hb0, hb1) > 1e-2 and _max_logit_diff(yb0, yb1, 3) > 1e-6
    assert _max_repr_diff(hb1, hb2) > 1e-3 and _max_logit_diff(yb1, yb2, 3) > 1e-6

    # 3. MAD_SCIENCE dual-cultist: Attack+Sapping (1,1) vs Attack+Violence (1,2) in Hand -> distinct logits!
    ym_sap, hm_sap = run(ms_variants=[(1, 1, 1)], ms_on_hand=True)
    ym_vio, hm_vio = run(ms_variants=[(1, 2, 1)], ms_on_hand=True)
    ym_skl, hm_skl = run(ms_variants=[(2, 4, 1)], ms_on_hand=True)
    assert _max_repr_diff(hm_sap, hm_vio) > 1e-2 and _max_logit_diff(ym_sap, ym_vio, 3) > 1e-6
    assert _max_repr_diff(hm_sap, hm_skl) > 1e-2 and _max_logit_diff(ym_sap, ym_skl, 3) > 1e-6
    # Mixed multiset pile permutation invariance (swap row order in Table 24!)
    f_mix_a = parse_frame(_build_rich_combat_frame(ms_variants=[(1, 1, 1), (1, 2, 1)], ms_on_hand=False))
    # Build manually reversed row order to check permutation invariance in PublicInputsV2Module
    s_mix_a = tok.encode(f_mix_a)
    s_mix_b = tok.encode(f_mix_a)
    pcrex_idx = np.flatnonzero(s_mix_b.types == int(Ent.PUB_CARD_ROW_EXTRA))
    assert len(pcrex_idx) == 2
    s_mix_b.raw[pcrex_idx] = s_mix_b.raw[pcrex_idx[::-1]]
    ym_a, hm_a = _run_with_repr(net, tok.collate([s_mix_a]))
    ym_b, hm_b = _run_with_repr(net, tok.collate([s_mix_b]))
    assert _max_repr_diff(hm_a, hm_b) < 1e-6 and _max_logit_diff(ym_a, ym_b, 3) < 1e-6

    # 4. Fool StuckArrows swap: (2, 1) vs (1, 2) on two enemies -> distinct enemy reprs & target logits!
    ys_21, hs_21 = run(stuck_arrows=(2, 1))
    ys_12, hs_12 = run(stuck_arrows=(1, 2))
    assert _max_repr_diff(hs_21, hs_12) > 1e-2 and _max_logit_diff(ys_21, ys_12, 3) > 1e-6

    # 5. Poison-before-acting vs Doom-after-acting phase flags on enemy 0!
    yp_poi, hp_poi = run(passive_dmg=(0, 0, int(PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW)))
    yp_doo, hp_doo = run(passive_dmg=(0, 0, int(PubFoePassiveFlag.DIES_AFTER_ENEMY_ACTS_NOW)))
    assert _max_repr_diff(hp_poi, hp_doo) > 1e-2 and _max_logit_diff(yp_poi, yp_doo, 3) > 1e-6

    # 6. PUB_RUN: removal price + weak pool + ?-room probabilities
    yr_a, hr_a = run(pub_run_row=[0, 75, 0, 0, 3, 0, 0, 1000, 0, 200, 300, 8500])
    yr_b, hr_b = run(pub_run_row=[3, 150, 4, 2, 2, 2, 3, 5000, 2000, 0, 1000, 2000])
    assert _max_repr_diff(hr_a, hr_b) > 1e-2 and _max_logit_diff(yr_a, yr_b, 3) > 1e-6

    # 7. PUB_CARD_META: HistoryCourse attack A vs B, SwipePower stolen card w/ EnchantAmount, PaelsTooth perm invariance
    yc_1, hc_1 = run(pcm_rows=[[int(Table.RELICS), 0, int(PubCardMetaRole.HISTORY_COURSE_ATTACK), 2, 0, 0, -1, 1, 8, -1, 0, 0, 1]])
    yc_2, hc_2 = run(pcm_rows=[[int(Table.RELICS), 0, int(PubCardMetaRole.HISTORY_COURSE_ATTACK), 4, 1, 0, -1, 2, 24, -1, 0, 0, 1]])
    assert _max_repr_diff(hc_1, hc_2) > 1e-2 and _max_logit_diff(yc_1, yc_2, 3) > 1e-6

    yw_1, hw_1 = run(pcm_rows=[[int(Table.POWERS), 0, int(PubCardMetaRole.POWER_STOLEN_CARD), 2, 0, 2, 1, 1, 6, -1, 0,
                                int(PubCardMetaFlag.ENCHANT_SHOW_AMOUNT), 1]])
    yw_2, hw_2 = run(pcm_rows=[[int(Table.POWERS), 0, int(PubCardMetaRole.POWER_STOLEN_CARD), 2, 0, 2, 8, 1, 6, -1, 0,
                                int(PubCardMetaFlag.ENCHANT_SHOW_AMOUNT), 1]])
    assert _max_repr_diff(hw_1, hw_2) > 1e-3 and _max_logit_diff(yw_1, yw_2, 3) > 1e-6  # EnchantAmount 1 vs 8!

    # PaelsTooth multiset permutation invariance
    f_pt = parse_frame(_build_rich_combat_frame(pcm_rows=[
        [int(Table.RELICS), 0, int(PubCardMetaRole.RELIC_STORED_CARD), 2, 0, 0, -1, -1, -1, -1, 0, 0, 1],
        [int(Table.RELICS), 0, int(PubCardMetaRole.RELIC_STORED_CARD), 4, 1, 0, -1, -1, -1, -1, 0, 0, 2],
    ]))
    sp_a, sp_b = tok.encode(f_pt), tok.encode(f_pt)
    pcm_idx = np.flatnonzero(sp_b.types == int(Ent.PUB_CARD_META))
    assert len(pcm_idx) == 2
    sp_b.raw[pcm_idx] = sp_b.raw[pcm_idx[::-1]]
    ypt_a, hpt_a = _run_with_repr(net, tok.collate([sp_a]))
    ypt_b, hpt_b = _run_with_repr(net, tok.collate([sp_b]))
    assert _max_repr_diff(hpt_a, hpt_b) < 1e-6 and _max_logit_diff(ypt_a, ypt_b, 3) < 1e-6


# --------------------------------------------------------------------------- 4. Migration, AdamW, Step-1 Gradients, CLI


@pytest.mark.parametrize("structured_obs", [False, True])
@pytest.mark.parametrize("amsgrad", [False, True])
def test_migration_preserves_adam_and_step1_gradients(
    vocab: Vocab, catalog: Catalog, tmp_path: Path, structured_obs: bool, amsgrad: bool
) -> None:
    """Lossless migration via BOTH Learner.load and migrate_checkpoint CLI: preserves all old weights/EMA/AdamW,
    round-trips through load_policy_net, and delivers non-zero finite Step-1 gradients to ALL 6 zero-init heads."""
    old_tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, structured_obs=structured_obs))
    new_tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, structured_obs=structured_obs, public_inputs_v2=True))
    old_cfg = replace(TINY, structured_obs=structured_obs)
    new_cfg = replace(TINY, structured_obs=structured_obs, public_inputs_v2=True)

    old = Learner(SpireNet(old_tok.layout, old_cfg, catalog), old_tok, PPOConfig(), device="cpu", fast=False)
    for g in old.opt.param_groups:
        g["amsgrad"] = amsgrad
    for p in old.model.parameters():
        p.grad = torch.ones_like(p)
    old.opt.step()
    before = {n: {k: v.clone() for k, v in old.opt.state[p].items()} for n, p in old.model.named_parameters()}
    src = tmp_path / "before.pt"
    old.save(src, extra={
        "vocab": "synthetic",
        "vocab_hash": int(vocab.hash),
        "catalog": "synthetic",
        "catalog_hash": int(catalog.hash),
        "model_config": model_config_dict(old_cfg),
        "tokenizer": {"forecast": True, "calc": True, "structured_obs": structured_obs},
    })

    # 1. Standalone offline migration tool + load_policy_net round-trip
    dst = tmp_path / "migrated.pt"
    info = migrate_checkpoint(src, dst)
    assert info["public_inputs_v2"] is True and info["added_params"] > 0 and info["has_optimizer"] is True
    loaded_net, loaded_tok, _, loaded_extra = load_policy_net(dst, device="cpu", weights="ema")
    assert loaded_net.config.public_inputs_v2 is True and loaded_tok.config.public_inputs_v2 is True
    assert loaded_extra["model_config"]["public_inputs_v2"] is True

    # 2. Learner.load(..., migrate_public_inputs_v2=True) preserves every old AdamW moment bit-for-bit
    new = Learner(SpireNet(new_tok.layout, new_cfg, catalog), new_tok, PPOConfig(), device="cpu", fast=False)
    with pytest.raises(RuntimeError):
        new.load(src)
    new.load(src, migrate_public_inputs_v2=True)
    added = set(public_inputs_v2_added_keys(new.model))
    for name, p in new.model.named_parameters():
        st = new.opt.state[p]
        if name in added:
            assert all(torch.count_nonzero(v) == 0 for v in st.values()), name
        else:
            for k, v in st.items():
                assert torch.equal(v, before[name][k]), (name, k)

    # 3. Step-1 gradient reaches EVERY zero-init output projection (all 6!)
    new.model.train()
    f = parse_frame(
        _build_rich_combat_frame(
            relic_armed=True,
            bolas_ret_cnt=1,
            ms_variants=[(1, 1, 1)],
            ms_on_hand=True,
            stuck_arrows=(2, 1),
            passive_dmg=(20, 3, int(PubFoePassiveFlag.END_TURN_CAN_KILL)),
            pcm_rows=[[int(Table.POWERS), 0, int(PubCardMetaRole.POWER_STOLEN_CARD), 2, 1, 2, 3, 1, 12, -1, 0,
                       int(PubCardMetaFlag.ENCHANT_SHOW_AMOUNT), 1]],
            with_pv2=True,
            with_calc=True,
            with_sr=structured_obs,
        ),
        verify_hashes=True,
    )
    # Also add a FORECAST trailer + MAP_NODE + Table 25/26 rows so ALL 8 zero-init heads activate!
    b_fc = FrameBuilder()
    b_fc.glob[:] = f.glob
    for t in range(len(f.tables)):
        tbl = f.table(t)
        if tbl.shape[0]:
            b_fc._blocks[t].append(tbl.astype(np.int64))
            b_fc._n[t] = tbl.shape[0]
    b_fc.add(Table.MAP_NODES, row=3, col=2, point_type=2, state=1, resolved_room=0, flags=0)
    b_fc.forecast = np.zeros((0, 17), np.int64)
    b_fc.calc = (f.turn.astype(np.int64), f.foe.astype(np.int64), f.route.astype(np.int64))
    if structured_obs:
        b_fc.struct_refs = f.struct_refs.astype(np.int64)
    pmno_row = np.array([[0, 1000, 0, 200, 300, 8500, int(PubMapNodeOddsFlag.WINGED_REACHABLE)]], np.int64)
    ppm_row = np.array([[
        int(Kind.REWARD), int(PubParentMenuItemKind.REWARD_RELIC), int(PubParentMenuVocabCat.RELIC), 2,
        -1, -1, int(PubParentMenuFlag.ENABLED | PubParentMenuFlag.PENDING), 0,
    ]], np.int64)
    b_fc.pub_v2 = (
        f.pub_run.astype(np.int64), f.pub_card_meta.astype(np.int64),
        f.pub_foe_passive.astype(np.int64), f.pub_card_row_extra.astype(np.int64),
        pmno_row, ppm_row,
    )
    f_full = parse_frame(b_fc.build(hashes=True), verify_hashes=True)

    out = new.model(new_tok.collate([new_tok.encode(f_full)]))
    loss = out["logits"][torch.isfinite(out["logits"])].sum() + out["value"].sum()
    loss.backward()
    assert new.model.public_inputs_v2 is not None
    named = dict(new.model.public_inputs_v2.named_parameters())
    for zk in new.model.public_inputs_v2.zero_init_param_names:
        g = named[zk].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().max() > 0, f"zero-init grad dead on {zk}"

    # 4. Step-2 gradient reaches ALL inner hidden & embedding params once zero-init heads are non-zero!
    new.opt.step()
    new.opt.zero_grad()
    out2 = new.model(new_tok.collate([new_tok.encode(f_full)]))
    loss2 = out2["logits"][torch.isfinite(out2["logits"])].sum() + out2["value"].sum()
    loss2.backward()
    for p_name, p in new.model.public_inputs_v2.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, f"dead param {p_name}"


def test_config_dict_omits_disabled_public_inputs_v2() -> None:
    cfg_off = TrainConfig(run_name="off")
    d_off = config_dict(cfg_off)
    assert "public_inputs_v2" not in d_off["model"]
    assert "public_inputs_v2" not in d_off["tokenizer"]
    assert "migrate_public_inputs_v2" not in d_off
    assert "public_inputs_v2" not in model_config_dict(ModelConfig())

    cfg_on = TrainConfig(
        run_name="on",
        tokenizer=TokenizerConfig(public_inputs_v2=True),
        model=ModelSection(public_inputs_v2=True),
        migrate_public_inputs_v2=True,
    )
    d_on = config_dict(cfg_on)
    assert d_on["model"]["public_inputs_v2"] is True
    assert d_on["tokenizer"]["public_inputs_v2"] is True
    assert d_on["migrate_public_inputs_v2"] is True
    assert model_config_dict(cfg_on.model.config())["public_inputs_v2"] is True


def test_torch_compile_fullgraph_and_cuda_graph(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    """Verify fullgraph torch.compile (zero graph breaks!) and CUDA GraphRunner capture/replay when GPU available."""
    tok = Tokenizer(vocab, TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True), native=True)
    cfg = replace(TINY, structured_obs=True, public_inputs_v2=True)
    rng = np.random.default_rng(77)
    samples = []
    for _ in range(4):
        ctx = gen.random_ctx(rng, 1)
        ctx.reset_flags = reset_flags_for(True, calc=True, structured_obs=True, public_inputs_v2=True)
        samples.append(tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, ctx, hashes=True))))

    net = SpireNet(tok.layout, cfg, catalog).eval()
    _activate_zero_init(net)
    batch = tok.collate(samples)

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
            f = torch.isfinite(out_e[k][: len(samples)])
            assert torch.equal(f, torch.isfinite(out_g[k]))
            torch.testing.assert_close(out_g[k][f], out_e[k][: len(samples)][f], atol=1e-3, rtol=1e-3)


def test_verify_zero_step_v2_cli_and_truth_fix_accounting(vocab: Vocab, catalog: Catalog, tmp_path: Path) -> None:
    """End-to-end test of verify_zero_step_v2.py CLI: separates non-correction frames (exact 0.0!) from
    Calc truth-fix frames (Disintegration / Poison-vs-Doom / Adroit) cleanly."""
    old_tok = Tokenizer(vocab, TokenizerConfig(calc=True, structured_obs=True))
    old_cfg = replace(TINY, structured_obs=True)
    old = Learner(SpireNet(old_tok.layout, old_cfg, catalog), old_tok, PPOConfig(), device="cpu", fast=False)
    src = tmp_path / "orig.pt"
    dst = tmp_path / "mig.pt"
    old.save(src, extra={
        "vocab": "synthetic",
        "vocab_hash": int(vocab.hash),
        "catalog": "synthetic",
        "catalog_hash": int(catalog.hash),
        "model_config": model_config_dict(old_cfg),
        "tokenizer": {"calc": True, "structured_obs": True},
    })
    migrate_checkpoint(src, dst)

    # Pair 0: non-correction frame with all 9 additive channels active -> exact 0.0!
    p0_off = _build_rich_combat_frame(with_pv2=False, with_calc=True, with_sr=True)
    p0_on = _build_rich_combat_frame(
        relic_armed=True, bolas_ret_cnt=1, ms_variants=[(1, 1, 1)], ms_on_hand=True, stuck_arrows=(2, 1),
        passive_dmg=(20, 3, int(PubFoePassiveFlag.END_TURN_CAN_KILL)),
        pcm_rows=[[int(Table.RELICS), 0, int(PubCardMetaRole.HISTORY_COURSE_ATTACK), 2, 0, 0, -1, 1, 8, -1, 0, 0, 1]],
        with_pv2=True, with_calc=True, with_sr=True,
    )
    # Pair 1: Poison-vs-Doom Calc truth-fix frame (TURN.INCOMING changed by truth fix!)
    p1_off = _build_rich_combat_frame(with_pv2=False, with_calc=True, with_sr=True)
    p1_on_raw = _build_rich_combat_frame(
        passive_dmg=(0, 0, int(PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW)),
        with_pv2=True, with_calc=True, with_sr=True,
    )
    f1 = parse_frame(p1_on_raw)
    assert f1.turn is not None
    w1 = np.frombuffer(p1_on_raw, "<i4").copy()
    assert f1.cc_off is not None
    w1[f1.cc_off[0] + int(TurnCol.INCOMING)] = 3  # enemy 0 excluded by Poison-before-acting fix!
    p1_on = w1.tobytes()

    f_off_path = tmp_path / "off.bin"
    f_on_path = tmp_path / "on.bin"
    f_off_path.write_bytes(frame_message(p0_off) + frame_message(p1_off))
    f_on_path.write_bytes(frame_message(p0_on) + frame_message(p1_on))

    # CLI with truth fixes allowed -> exit 0!
    rc = verify_cli_main(["--orig-ckpt", str(src), "--migrated-ckpt", str(dst),
                          "--frames-off", str(f_off_path), "--frames-on", str(f_on_path)])
    assert rc == 0

    # CLI with --truth-fixes-off on pair 0 only -> exit 0!
    f0_off = tmp_path / "off0.bin"
    f0_on = tmp_path / "on0.bin"
    f0_off.write_bytes(frame_message(p0_off))
    f0_on.write_bytes(frame_message(p0_on))
    rc0 = verify_cli_main(["--orig-ckpt", str(src), "--migrated-ckpt", str(dst),
                           "--frames-off", str(f0_off), "--frames-on", str(f0_on), "--truth-fixes-off"])
    assert rc0 == 0

    # Direct verify_pairs report check
    orig_net, o_tok, _, _ = load_policy_net(src, device="cpu", weights="ema")
    mig_net, m_tok, _, _ = load_policy_net(dst, device="cpu", weights="ema")
    rep = verify_pairs(orig_net, o_tok, mig_net, m_tok, [p0_off, p1_off], [p0_on, p1_on])
    assert rep["passed"] is True
    assert rep["non_correction_frames"] == 1
    assert rep["truth_fix_frames"] == 1
    assert "poison_doom_phase" in rep["truth_fix_breakdown"]
    assert all(v == 0.0 for v in rep["non_correction_same_shape"]["max_abs_diff"].values())
    assert rep["structural_checks"] == {"cards_row_splits": 0, "actions_diffs": 0, "relic_status_diffs": 0}


def test_verify_pairs_legacy_input_width_coop_exact_zero(vocab: Vocab, catalog: Catalog, tmp_path: Path) -> None:
    """Verify exact 0.0 parity on checkpoints with coop_screen / _legacy_input_width set (all 5 live cluster ckpts!)."""
    old_tok = Tokenizer(vocab, TokenizerConfig(calc=True, structured_obs=True, coop_features=True))
    old_cfg = replace(TINY, structured_obs=True)
    old = Learner(SpireNet(old_tok.layout, old_cfg, catalog), old_tok, PPOConfig(), device="cpu", fast=False)
    assert old.model._legacy_input_width > 0 and old.model.coop_screen is not None
    src = tmp_path / "coop_orig.pt"
    dst = tmp_path / "coop_mig.pt"
    old.save(src, extra={
        "vocab": "synthetic",
        "vocab_hash": int(vocab.hash),
        "catalog": "synthetic",
        "catalog_hash": int(catalog.hash),
        "model_config": model_config_dict(old_cfg),
        "tokenizer": {"calc": True, "structured_obs": True, "coop_features": True},
    })
    migrate_checkpoint(src, dst)
    orig_net, o_tok, _, _ = load_policy_net(src, device="cpu", weights="ema")
    mig_net, m_tok, _, _ = load_policy_net(dst, device="cpu", weights="ema")
    p_off = _build_rich_combat_frame(with_pv2=False, with_calc=True, with_sr=True)
    p_on = _build_rich_combat_frame(
        relic_armed=True, bolas_ret_cnt=1, ms_variants=[(1, 1, 1)], ms_on_hand=True, stuck_arrows=(2, 1),
        passive_dmg=(20, 3, int(PubFoePassiveFlag.END_TURN_CAN_KILL)),
        pcm_rows=[[int(Table.RELICS), 0, int(PubCardMetaRole.HISTORY_COURSE_ATTACK), 2, 0, 0, -1, 1, 8, -1, 0, 0, 1]],
        with_pv2=True, with_calc=True, with_sr=True,
    )
    rep = verify_pairs(orig_net, o_tok, mig_net, m_tok, [p_off], [p_on], truth_fixes_off=True)
    assert rep["passed"] is True
    assert all(v == 0.0 for v in rep["non_correction_same_shape"]["max_abs_diff"].values())


def test_four_table_pub_v2_backward_compat(vocab: Vocab) -> None:
    """Native C (v9), NumPy, and tokenize_ref seamlessly accept 4-table (21-24) frames alongside 6-table (21-26) frames."""
    p4 = _build_rich_combat_frame(relic_armed=True, bolas_ret_cnt=1, with_pv2=True, with_calc=True, with_sr=True)
    f4 = parse_frame(p4, verify_hashes=True)
    assert f4.pub_rows is not None and len(f4.pub_rows) == 4
    assert f4.pub_map_node_odds is not None and f4.pub_map_node_odds.shape == (0, 7)
    assert f4.pub_parent_menu is not None and f4.pub_parent_menu.shape == (0, 8)
    assert frame_problems(f4) == [] and public_inputs_v2_problems(f4) == []

    # Build a 6-table sibling frame
    b6 = FrameBuilder()
    b6.glob[:] = f4.glob
    for t in range(len(f4.tables)):
        tbl = f4.table(t)
        if tbl.shape[0]:
            b6._blocks[t].append(tbl.astype(np.int64))
            b6._n[t] = tbl.shape[0]
    b6.add(Table.MAP_NODES, row=3, col=2, point_type=2, state=1, resolved_room=0, flags=0)
    b6.calc = (f4.turn.astype(np.int64), f4.foe.astype(np.int64), f4.route.astype(np.int64))
    b6.struct_refs = f4.struct_refs.astype(np.int64)
    b6.pub_v2 = (
        f4.pub_run.astype(np.int64), f4.pub_card_meta.astype(np.int64),
        f4.pub_foe_passive.astype(np.int64), f4.pub_card_row_extra.astype(np.int64),
        np.array([[0, 1000, 0, 200, 300, 8500, int(PubMapNodeOddsFlag.WINGED_REACHABLE)]], np.int64),
        np.array([[int(Kind.REWARD), int(PubParentMenuItemKind.REWARD_RELIC), int(PubParentMenuVocabCat.RELIC), 2,
                   -1, -1, int(PubParentMenuFlag.ENABLED | PubParentMenuFlag.PENDING), 0]], np.int64),
    )
    f6 = parse_frame(b6.build(hashes=True), verify_hashes=True)
    assert f6.pub_rows is not None and len(f6.pub_rows) == 6
    assert frame_problems(f6) == [] and public_inputs_v2_problems(f6) == []

    cfg = TokenizerConfig(calc=True, structured_obs=True, public_inputs_v2=True)
    tok_np = Tokenizer(vocab, cfg, native=False)
    tok_c = Tokenizer(vocab, cfg, native=True)
    assert T._native is not None and T._native.VERSION == 9
    for sort in (False, True):
        eb_np = tok_np.encode_batch([f4, f6], sort=sort)
        eb_c = tok_c.encode_batch([f4, f6], sort=sort)
        assert np.array_equal(eb_np.types, eb_c.types)
        assert np.array_equal(eb_np.raw, eb_c.raw)
        assert np.array_equal(eb_np.rel, eb_c.rel)
        assert np.array_equal(eb_np.edges, eb_c.edges)
        assert np.array_equal(eb_np.counts, eb_c.counts)
    for i, f in enumerate((f4, f6)):
        ref = encode_reference(tok_np, f)
        got = tok_c.encode(f)
        assert np.array_equal(ref.types, got.types)
        assert np.array_equal(ref.raw, got.raw)
        assert np.array_equal(ref.rel, got.rel)
        assert ref.counts == got.counts
