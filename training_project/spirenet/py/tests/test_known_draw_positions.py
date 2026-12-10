"""Tests for GitHub Issue #2: known draw-pile positions schema, validation, tokenizers, and compatibility."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, check_frame, frame_problems, parse_frame
from spire.schema import (
    CardCol,
    G,
    H,
    Kind,
    ResetFlag,
    SeatCol,
    Table,
    Verb,
    Zone,
    reset_flags_for,
)
from spire.synth import FrameBuilder
from spire.tokenize import Ent, Tokenizer, TokenizerConfig, TokenLayout
from spire.tokenize_ref import encode_reference
from spire.train import ActorSection, TrainConfig, check_forecast_flags, config_dict
from spire.vocab import Vocab


def _load_test_vocab(vocab: Vocab) -> Vocab:
    repo_root = Path(__file__).resolve().parents[2]
    for candidate in (
        repo_root / "host" / "vocab" / "vocab.json",
    ):
        if candidate.is_file():
            return Vocab.load(candidate)
    return vocab


def _minimal_combat_frame(
    draw_rows: list[tuple[int, int, int, int]],
    *,
    draw_count: int | None = None,
    hdraw: list[tuple[int, int, int]] | None = None,
) -> Frame:
    """Build a valid minimal 1-seat combat frame with custom Zone.DRAW rows: (pos, count, card_id, upgrade)."""
    b = FrameBuilder()
    b.glob[G.KIND] = int(Kind.COMBAT)
    b.glob[G.N_SEATS] = 1
    b.glob[G.VIEW_MODE] = 0
    b.glob[G.VIEW_SEAT] = -1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 1
    b.glob[G.COMBAT_ROUND] = 1
    b.episode_id, b.step_id, b.vocab_hash, b.catalog_hash = 1, 0, 1, 1

    total_draw = sum(cnt for _, cnt, _, _ in draw_rows) if draw_count is None else draw_count
    b.add(
        Table.SEATS,
        seat=0,
        character_id=2,
        creature_row=0,
        private_visible=1,
        alive=1,
        hp=70,
        max_hp=80,
        energy=3,
        max_energy=3,
        draw_count=total_draw,
    )
    b.add(Table.CREATURES, kind=1, seat=0, pos=0, model_id=2, hp=70, max_hp=80, alive=1, hittable=1)

    for pos, cnt, cid, upg in draw_rows:
        b.add(
            Table.CARDS,
            zone=int(Zone.DRAW),
            seat=0,
            pos=pos,
            count=cnt,
            card_id=cid,
            upgrade_level=upg,
            energy_cost=1,
            star_cost=-1,
            enchant_amount=-1,
            link_row=-1,
            aux=-1,
        )

    b.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0)
    payload = b.build()
    if hdraw is None:
        return parse_frame(payload)

    # Append a valid HDRAW-only trailer (table 20, N_TABLES = 17, byte offset in dir[3], FNV1a hash in dir[4])
    base_words = np.frombuffer(payload, dtype="<i4").copy()
    base_words[H.N_TABLES] = 17
    data_end_bytes = len(base_words) * 4
    hd_arr = np.asarray(hdraw, dtype="<i4").reshape(-1, 3)
    dir_words = np.array([20, hd_arr.shape[0], 3, data_end_bytes + 20, 0], dtype="<i4")
    full = np.concatenate([base_words, dir_words, hd_arr.reshape(-1)])
    full[H.FRAME_BYTES] = len(full) * 4
    return parse_frame(full.tobytes())


def test_reset_flag_and_defaults() -> None:
    assert int(ResetFlag.KNOWN_DRAW_POSITIONS) == 2048
    # Legacy default (e.g. v1.1 / v0.114.0 models: forecast=True, calc=True, map_in_combat=True) remains 795
    assert reset_flags_for(True, calc=True, map_in_combat=True) == 795
    assert reset_flags_for(True, calc=True, map_in_combat=True, known_draw_positions=False) == 795
    # Opt-in sets bit 11 (795 + 2048 = 2843)
    assert reset_flags_for(True, calc=True, map_in_combat=True, known_draw_positions=True) == 2843
    # Clearing works when base already has bit 11
    assert reset_flags_for(True, base=2843, calc=True, map_in_combat=True, known_draw_positions=False) == 795
    assert TokenizerConfig().known_draw_positions is False


def test_proto_accepts_valid_known_and_unknown_draw_rows() -> None:
    # Known top pos=0 (cid=10), pos=1 (cid=12), known bottom pos=5 (cid=10), unknown multiset pos=-1 (cid=10 x2, cid=11 x1)
    f = _minimal_combat_frame(
        [
            (0, 1, 10, 0),
            (1, 1, 12, 1),
            (5, 1, 10, 0),
            (-1, 2, 10, 0),
            (-1, 1, 11, 0),
        ],
        draw_count=6,
    )
    check_frame(f)


def test_proto_rejects_malformed_known_draw_rows() -> None:
    # 1. count != 1 on known pos >= 0
    f_cnt = _minimal_combat_frame([(0, 2, 10, 0)], draw_count=2)
    assert any("count=2" in p for p in frame_problems(f_cnt))

    # 2. pos >= DRAW_COUNT
    f_oob = _minimal_combat_frame([(5, 1, 10, 0), (-1, 2, 11, 0)], draw_count=3)
    assert any("DRAW_COUNT" in p for p in frame_problems(f_oob))

    # 3. non-ascending pos
    f_order = _minimal_combat_frame([(2, 1, 10, 0), (1, 1, 11, 0)], draw_count=3)
    assert any("not strictly ascending" in p for p in frame_problems(f_order))

    # 4. known pos >= 0 after pos == -1 multiset
    f_after = _minimal_combat_frame([(-1, 2, 10, 0), (0, 1, 11, 0)], draw_count=3)
    assert any("after pos=-1" in p for p in frame_problems(f_after))


def test_proto_hdraw_compatible_with_mixed_known_draw_rows() -> None:
    # Draw rows: row 0 = pos 0 (count 1), row 1 = pos 3 (count 1), row 2 = pos -1 (count 2)
    f = _minimal_combat_frame(
        [
            (0, 1, 10, 0),
            (3, 1, 12, 0),
            (-1, 2, 11, 0),
        ],
        draw_count=4,
        hdraw=[
            (0, 0, 0),
            (0, 1, 2),
            (0, 2, 2),
            (0, 3, 1),
        ],
    )
    check_frame(f)


def test_tokenizer_python_ref_native_and_network_pos_propagation(vocab: Vocab) -> None:
    vocab = _load_test_vocab(vocab)
    cfg_off = TokenizerConfig(known_draw_positions=False)
    cfg_on = TokenizerConfig(known_draw_positions=True)

    # Zero tensor-shape / TokenLayout difference between OFF and ON!
    tok_off = Tokenizer(vocab, cfg_off)
    tok = Tokenizer(vocab, cfg_on)
    layout_off = tok_off.layout
    layout_on = tok.layout
    assert layout_off.width == layout_on.width
    assert layout_off.n_id_slots == layout_on.n_id_slots
    assert layout_off.n_wide == layout_on.n_wide
    assert np.array_equal(layout_off.slot_cols[Ent.CARD], layout_on.slot_cols[Ent.CARD])

    f_known = _minimal_combat_frame(
        [
            (0, 1, 10, 0),
            (1, 1, 12, 0),
            (31, 1, 13, 0),
            (-1, 29, 11, 0),
        ],
        draw_count=32,
    )
    f_unknown = _minimal_combat_frame(
        [
            (-1, 1, 10, 0),
            (-1, 29, 11, 0),
            (-1, 1, 12, 0),
            (-1, 1, 13, 0),
        ],
        draw_count=32,
    )

    s_py = tok.encode(f_known)
    s_ref = encode_reference(tok, f_known)
    assert np.array_equal(s_py.types, s_ref.types)
    assert np.array_equal(s_py.raw, s_ref.raw)
    assert np.array_equal(s_py.rel, s_ref.rel)

    # Verify native C extension parity as well when compiled!
    if getattr(tok, "_native", None) is not None:
        s_nat = tok.encode_batch([f_known])[0]
        assert np.array_equal(s_nat.types, s_ref.types)
        assert np.array_equal(s_nat.raw, s_ref.raw)
        assert np.array_equal(s_nat.rel, s_ref.rel)

    # Verify CardCol.POS is literally preserved in Sample.raw on Ent.CARD rows for Zone.DRAW!
    card_mask = s_py.types == int(Ent.CARD)
    card_raw = s_py.raw[card_mask]
    pos_slot = int(np.flatnonzero(layout_on.slot_cols[Ent.CARD] == int(CardCol.POS))[0])
    observed_pos = card_raw[:, pos_slot].tolist()
    assert observed_pos == [0, 1, 31, -1]

    # Verify FeatureDecoder + SpireNet map pos=-1 -> p:pos[0], pos=0 -> p:pos[1], pos=1 -> p:pos[2], pos=31 -> p:pos[32]
    torch.manual_seed(0)
    mcfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    net_off = SpireNet(layout_off, mcfg).eval()
    net_on = SpireNet(layout_on, mcfg).eval()
    # Strict weight load across known_draw_positions False -> True requires ZERO shape migration!
    net_on.load_state_dict(net_off.state_dict(), strict=True)

    b_known = tok.collate([s_py])
    b_unknown_on = tok.collate([tok.encode(f_unknown)])
    b_unknown_off = tok_off.collate([tok_off.encode(f_unknown)])
    with torch.no_grad():
        out_known = net_on(b_known)
        out_unknown_on = net_on(b_unknown_on)
        out_unknown_off = net_off(b_unknown_off)
    # When all Zone.DRAW rows have pos=-1 (zero new inputs / recorded legacy frames), outputs MUST be bit-exact!
    for key in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred"):
        if key in out_unknown_on and key in out_unknown_off:
            assert torch.equal(out_unknown_on[key], out_unknown_off[key]), f"non-bit-exact on {key}"
    # Different draw-pile POS values MUST change the network's output!
    assert not torch.allclose(out_known["value"], out_unknown_on["value"], atol=1e-6)


def test_train_config_validates_known_draw_positions_flag() -> None:
    cfg_ok_off = TrainConfig(
        run_name="test-off",
        tokenizer=TokenizerConfig(known_draw_positions=False),
        actor=ActorSection(reset_flags=reset_flags_for(False, known_draw_positions=False)),
    )
    check_forecast_flags(cfg_ok_off)
    assert "known_draw_positions" not in config_dict(cfg_ok_off)["tokenizer"]

    cfg_ok_on = TrainConfig(
        run_name="test-on",
        tokenizer=TokenizerConfig(known_draw_positions=True),
        actor=ActorSection(reset_flags=reset_flags_for(False, known_draw_positions=True)),
    )
    check_forecast_flags(cfg_ok_on)
    assert config_dict(cfg_ok_on)["tokenizer"]["known_draw_positions"] is True

    cfg_bad = TrainConfig(
        run_name="test-bad",
        tokenizer=TokenizerConfig(known_draw_positions=True),
        actor=ActorSection(reset_flags=reset_flags_for(False, known_draw_positions=False)),
    )
    with pytest.raises(AssertionError, match="KNOWN_DRAW_POSITIONS"):
        check_forecast_flags(cfg_bad)
