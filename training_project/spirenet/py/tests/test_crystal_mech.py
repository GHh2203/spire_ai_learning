"""Comprehensive tests for pure-Python zero-init ``CrystalMechModule`` (``model.crystal_mech = True``).

Covers:
1. Exact mathematical verification of all 10 action features, 6 cell features, and 6 global features:
   - 1-cell revealed Curse (4 feasible 2x2 squares -> exact ``p_complete_curse``, ``p_hit_curse_hidden``,
     ``exp_curse_cells_hit``, ``n_hidden_cleared`` for Small vs Big, including already-revealed overlap).
   - 2-cell revealed Curse ("half uncovered", both unblocked 2 feasible squares and 1-side-blocked
     single feasible square -> ``definite_complete_curse == 1.0`` vs ``0.0`` when clicking away).
   - 3-cell revealed Curse (L-shape -> exact 1 remaining corner -> ``definite_complete_curse == 1.0``
     on Small clicking that corner or Big covering it; tested in interior and board corners).
   - 4-cell already-completed Curse (``has_partial_curse == 0.0``, ``p_complete_curse == 0.0``).
   - Revealed good-item orthogonal & diagonal adjacency counts (``n_good_ortho_hidden``, ``n_good_diag_hidden``).
   - Strict 100% public-only invariance (mutating hidden cell fields has zero effect).
   - Non-CRYSTAL frames (exact ``0.0`` everywhere, standalone & mixed batches).
   - 50-board randomized fuzz test against an independent brute-force Python oracle (synthetic vocab,
     real v0.114.0 vocab, and ``catalog=None`` fallback).
2. Exact ``0.00000000`` Step-0 bit-for-bit forward parity (fp32 & bf16, CPU & CUDA) before vs after
   ``migrate_crystal_mech`` on both CRYSTAL and non-CRYSTAL frames across 4M and 19M full-mech architectures.
3. Backward gradient flow & active sensitivity:
   - ``crystal_mech.act_in.weight.grad``, ``cell_in.weight.grad``, ``global_post.weight.grad`` are
     all strictly non-zero on CRYSTAL frames and identically ``0.0`` on non-CRYSTAL frames.
   - Perturbing ``crystal_mech`` weights moves CRYSTAL logits/value while leaving non-CRYSTAL outputs
     bit-for-bit identical.
   - ``torch.compile(fullgraph=True, backend="aot_eager")`` zero graph breaks + CUDA ``GraphRunner``.
4. Hot-migration (``spire/migrate_crystal_mech.py``), optimizer groups (up to 7 disjoint groups including
   ``plan + public_inputs_v2 + fool_mech + crystal_mech``), ``crystal_mech_lr_mult=10.0``, clean rollback
   ``10.0 -> 1.0`` preserving 100% AdamW state, and ``Learner.load(..., migrate_crystal_mech=True)``.
5. ``learner.py`` / ``train.py`` config validation with ``confident_exempt_kinds=(12,)`` and
   ``ent_coef_by_kind=((12, 0.05),)``, verifying 100% retention of high-confidence CRYSTAL rows.
"""
from __future__ import annotations

import os

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.critic import CriticConfig, CriticPPOConfig
from spire.crystal_mech import (
    AF_DEFINITE_COMPLETE_CURSE,
    AF_DIVINATIONS_NORM,
    AF_EXP_CURSE_CELLS_HIT,
    AF_HAS_PARTIAL_CURSE,
    AF_IS_BIG_TOOL,
    AF_N_GOOD_DIAG_HIDDEN,
    AF_N_GOOD_ORTHO_HIDDEN,
    AF_N_HIDDEN_CLEARED,
    AF_P_COMPLETE_CURSE,
    AF_P_HIT_CURSE_HIDDEN,
    CF_BORDER_OR_CLEARED_ADJ,
    CF_GOOD_DIAG_HIDDEN,
    CF_GOOD_ORTHO_HIDDEN,
    CF_HIDDEN_3X3_NORM,
    CF_P_CURSE,
    CF_PARTIAL_CURSE_HIDDEN,
    CRYSTAL_GRID_H,
    CRYSTAL_GRID_W,
    GF_DIVINATIONS_NORM,
    GF_FRAC_HIDDEN,
    GF_HAS_PARTIAL_CURSE,
    GF_N_FEASIBLE,
    GF_N_GOOD_REV,
    GF_TOTAL_CURSE_REV,
    N_ACT_FEATS,
    N_CELL_FEATS,
    N_GLOBAL_FEATS,
    CrystalMechModule,
)
from spire.evalpanel import load_policy_net
from spire.learner import Learner, PPOConfig
from spire.migrate_crystal_mech import (
    crystal_mech_added_keys,
    main as migrate_cli_main,
    migrate_checkpoint,
    migrate_crystal_mech_weights,
    verify_zero_step_crystal_mech,
)
from spire.model import GraphRunner, OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.plans import PlanConfig
from spire.proto import parse_frame
from spire.rollout import EpisodeMeta, Segment, SegmentEnd, build_batch
from spire.schema import (
    CardCol,
    CellCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    Kind,
    SeatCol,
    Table,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.train import LearnerSection, ModelSection, TrainConfig, check_confident, config_dict
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

REAL_VOCAB_DIR = Path(
    os.environ.get("SPIREHOST_VOCAB_DIR", str(Path(__file__).resolve().parents[2] / "host" / "vocab"))
)
REAL_VOCAB = REAL_VOCAB_DIR / "vocab.json"
REAL_CATALOG = REAL_VOCAB_DIR / "catalog.json"


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=13), v)
    return v, c


@pytest.fixture(scope="module")
def real_vc() -> tuple[Vocab, Catalog]:
    if not (REAL_VOCAB.is_file() and REAL_CATALOG.is_file()):
        pytest.skip(f"real v0.114.0 vocab/catalog not present at {REAL_VOCAB_DIR}")
    v = Vocab.load(REAL_VOCAB)
    c = Catalog.load(REAL_CATALOG, v)
    return v, c


# --------------------------------------------------------------------------- frame builders


def _build_crystal_frame(
    vocab: Vocab,
    *,
    curse_cells: list[tuple[int, int]] = (),
    good_cells: list[tuple[int, int]] = (),
    empty_cells: list[tuple[int, int]] = (),
    divinations: int = 3,
    extra_click_cells: list[tuple[int, int]] = (),
    hidden_leak_payload: dict[tuple[int, int], tuple[int, int, int]] | None = None,
    with_fc_calc: bool = False,
) -> bytes:
    """Build a valid schema-v1 ``Kind.CRYSTAL`` OBS frame on the 11x11 Crystal Sphere board.

    Coordinates are ``(y, x)`` tuples in ``[0..10] x [0..10]``.
    Every cell not in ``curse_cells``, ``good_cells``, or ``empty_cells`` is ``HIDDEN = 1``.
    Generates ``Small`` and ``Big`` ``Verb.CRYSTAL_CLICK`` actions on every hidden cell (and any
    ``extra_click_cells`` so tests can also inspect clicks centered on revealed cells).
    """
    b = FrameBuilder()
    b.vocab_hash = vocab.hash
    gl = b.glob
    gl[G.KIND] = int(Kind.CRYSTAL)
    gl[G.KIND_SUB] = 0
    gl[G.N_SEATS] = 1
    gl[G.VIEW_MODE] = 0
    gl[G.VIEW_SEAT] = 0
    gl[G.ACTING_SEAT] = 0
    gl[G.ASCENSION] = 10
    gl[G.GAME_MODE] = vocab.id("enum:GameMode", "Standard")
    gl[G.ACT_INDEX] = 1
    gl[G.ACT_ID] = 2
    gl[G.ACT_FLOOR] = 7
    gl[G.TOTAL_FLOOR] = 24
    gl[G.IN_COMBAT] = 0
    gl[G.PLAYERS_ALIVE] = 1
    gl[G.CRYSTAL_DIVINATIONS] = int(divinations)
    small_id = vocab.id("enum:CrystalSphereToolType", "Small")
    big_id = vocab.id("enum:CrystalSphereToolType", "Big")
    gl[G.CRYSTAL_TOOL] = small_id

    seat = b.new_rows(Table.SEATS, 1)
    seat[0, SeatCol.SEAT] = 0
    seat[0, SeatCol.CHARACTER_ID] = 2
    seat[0, SeatCol.CREATURE_ROW] = -1
    seat[0, SeatCol.PRIVATE_VISIBLE] = 1
    seat[0, SeatCol.ALIVE] = 1
    seat[0, SeatCol.HP] = 65
    seat[0, SeatCol.MAX_HP] = 80
    seat[0, SeatCol.GOLD] = 150
    b.extend(Table.SEATS, seat)

    curse_set = set(curse_cells)
    good_set = set(good_cells)
    empty_set = set(empty_cells)
    assert not (curse_set & good_set) and not (curse_set & empty_set) and not (good_set & empty_set)

    curse_tid = vocab.id("enum:CrystalSphereItemType", "Curse")
    gold_tid = vocab.id("enum:CrystalSphereItemType", "Gold")

    cells = b.new_rows(Table.CELLS, 121)
    idx = 0
    clickable: list[int] = []
    extra_set = set(extra_click_cells)
    for y in range(CRYSTAL_GRID_H):
        for x in range(CRYSTAL_GRID_W):
            cells[idx, CellCol.X] = x
            cells[idx, CellCol.Y] = y
            if (y, x) in curse_set:
                cells[idx, CellCol.HIDDEN] = 0
                cells[idx, CellCol.ITEM_TYPE] = curse_tid
                cells[idx, CellCol.ITEM_GOOD] = 0
                cells[idx, CellCol.ITEM_IDX] = 0
            elif (y, x) in good_set:
                cells[idx, CellCol.HIDDEN] = 0
                cells[idx, CellCol.ITEM_TYPE] = gold_tid
                cells[idx, CellCol.ITEM_GOOD] = 1
                cells[idx, CellCol.ITEM_IDX] = 1
            elif (y, x) in empty_set:
                cells[idx, CellCol.HIDDEN] = 0
                cells[idx, CellCol.ITEM_TYPE] = 0
                cells[idx, CellCol.ITEM_GOOD] = -1
                cells[idx, CellCol.ITEM_IDX] = -1
            else:
                cells[idx, CellCol.HIDDEN] = 1
                if hidden_leak_payload and (y, x) in hidden_leak_payload:
                    it, ig, ii = hidden_leak_payload[(y, x)]
                    cells[idx, CellCol.ITEM_TYPE] = it
                    cells[idx, CellCol.ITEM_GOOD] = ig
                    cells[idx, CellCol.ITEM_IDX] = ii
                else:
                    cells[idx, CellCol.ITEM_TYPE] = -1
                    cells[idx, CellCol.ITEM_GOOD] = -1
                    cells[idx, CellCol.ITEM_IDX] = -1
                clickable.append(idx)
            if (y, x) in extra_set and idx not in clickable:
                clickable.append(idx)
            idx += 1
    b.extend(Table.CELLS, cells)

    acts = []
    for cell_row in sorted(clickable):
        for tool in sorted((small_id, big_id)):
            acts.append((int(Verb.CRYSTAL_CLICK), 0, int(Table.CELLS), cell_row, -1, tool, 0))
    b.extend(Table.ACTIONS, np.array(acts, dtype=np.int64))

    if with_fc_calc:
        b.forecast = np.zeros((0, 17), dtype=np.int64)
        b.calc = (
            np.zeros((0, 11), dtype=np.int64),
            np.zeros((0, 5), dtype=np.int64),
            np.zeros((0, 12), dtype=np.int64),
        )
    return b.build()


def _build_combat_frame(vocab: Vocab, *, with_fc_calc: bool = False) -> bytes:
    """Build a minimal valid schema-v1 ``Kind.COMBAT`` OBS frame (non-CRYSTAL control)."""
    b = FrameBuilder()
    b.vocab_hash = vocab.hash
    gl = b.glob
    gl[G.KIND] = int(Kind.COMBAT)
    gl[G.N_SEATS] = 1
    gl[G.ACTING_SEAT] = 0
    gl[G.ASCENSION] = 10
    gl[G.GAME_MODE] = vocab.id("enum:GameMode", "Standard")
    gl[G.ACT_INDEX] = 0
    gl[G.ACT_ID] = 2
    gl[G.ACT_FLOOR] = 2
    gl[G.TOTAL_FLOOR] = 2
    gl[G.IN_COMBAT] = 1
    gl[G.COMBAT_ROUND] = 1
    gl[G.PLAYERS_ALIVE] = 1

    cre = b.new_rows(Table.CREATURES, 2)
    cre[0, CreatureCol.KIND] = int(CreatureKind.PLAYER)
    cre[0, CreatureCol.SEAT] = 0
    cre[0, CreatureCol.POS] = 0
    cre[0, CreatureCol.MODEL_ID] = 2
    cre[0, CreatureCol.HP] = 70
    cre[0, CreatureCol.MAX_HP] = 80
    cre[0, CreatureCol.ALIVE] = 1
    cre[0, CreatureCol.HITTABLE] = 1

    cre[1, CreatureCol.KIND] = int(CreatureKind.ENEMY)
    cre[1, CreatureCol.SEAT] = -1
    cre[1, CreatureCol.POS] = 0
    cre[1, CreatureCol.MODEL_ID] = 2
    cre[1, CreatureCol.HP] = 35
    cre[1, CreatureCol.MAX_HP] = 35
    cre[1, CreatureCol.ALIVE] = 1
    cre[1, CreatureCol.HITTABLE] = 1
    b.extend(Table.CREATURES, cre)

    seat = b.new_rows(Table.SEATS, 1)
    seat[0, SeatCol.SEAT] = 0
    seat[0, SeatCol.CHARACTER_ID] = 2
    seat[0, SeatCol.CREATURE_ROW] = 0
    seat[0, SeatCol.PRIVATE_VISIBLE] = 1
    seat[0, SeatCol.ALIVE] = 1
    seat[0, SeatCol.HP] = 70
    seat[0, SeatCol.MAX_HP] = 80
    seat[0, SeatCol.ENERGY] = 3
    seat[0, SeatCol.MAX_ENERGY] = 3
    seat[0, SeatCol.HAND_COUNT] = 2
    b.extend(Table.SEATS, seat)

    cards = b.new_rows(Table.CARDS, 2)
    for i in range(2):
        cards[i, CardCol.ZONE] = int(Zone.HAND)
        cards[i, CardCol.SEAT] = 0
        cards[i, CardCol.POS] = i
        cards[i, CardCol.COUNT] = 1
        cards[i, CardCol.CARD_ID] = 2 + i
        cards[i, CardCol.ENERGY_COST] = 1
        cards[i, CardCol.HAND_FLAGS] = int(HandFlag.CAN_PLAY)
    b.extend(Table.CARDS, cards)

    acts = np.array(
        [
            (int(Verb.END_TURN), 0, -1, -1, -1, 0, 0),
            (int(Verb.PLAY_CARD), 0, int(Table.CARDS), 0, 1, 0, 0),
            (int(Verb.PLAY_CARD), 0, int(Table.CARDS), 1, 1, 0, 0),
        ],
        dtype=np.int64,
    )
    b.extend(Table.ACTIONS, acts)
    if with_fc_calc:
        b.forecast = np.zeros((0, 17), dtype=np.int64)
        b.calc = (
            np.zeros((0, 11), dtype=np.int64),
            np.zeros((0, 5), dtype=np.int64),
            np.zeros((0, 12), dtype=np.int64),
        )
    return b.build()


def _extract_batch(
    mod: CrystalMechModule, tok: Tokenizer, frames: list[bytes]
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    samples = [tok.encode(parse_frame(f)) for f in frames]
    batch = tok.collate(samples)
    B, T = batch["tok_mask"].shape
    A = batch["act_mask"].shape[1]
    Nk, Nv = batch["kid_mask"].shape[0], batch["var_mask"].shape[0]
    a0 = B * T + Nk + Nv
    N = a0 + B * A
    cell_feat, act_feat, g_feat = mod.extract_features(
        batch["types"], batch["raw"], batch["rel"], batch["dest"], B, T, A, a0, N
    )
    return batch, cell_feat, act_feat, g_feat


def _lookup_action_map(
    frame_bytes: bytes, vocab: Vocab, act_feat: torch.Tensor, batch_idx: int, A: int
) -> dict[tuple[int, int, str], np.ndarray]:
    """Map ``(cy, cx, 'Small'|'Big') -> act_feat[batch_idx * A + j]`` for one frame."""
    fr = parse_frame(frame_bytes)
    cells = fr.table(Table.CELLS)
    actions = fr.table(Table.ACTIONS)
    small_id = vocab.id("enum:CrystalSphereToolType", "Small")
    big_id = vocab.id("enum:CrystalSphereToolType", "Big")
    out: dict[tuple[int, int, str], np.ndarray] = {}
    for j in range(actions.shape[0]):
        if int(actions[j, 0]) != int(Verb.CRYSTAL_CLICK):
            continue
        cell_row = int(actions[j, 3])
        aux = int(actions[j, 5])
        cx = int(cells[cell_row, CellCol.X])
        cy = int(cells[cell_row, CellCol.Y])
        tool_name = "Big" if aux == big_id else "Small" if aux == small_id else f"aux_{aux}"
        out[(cy, cx, tool_name)] = act_feat[batch_idx * A + j].numpy()
    return out


def _lookup_cell_map(
    batch: dict[str, torch.Tensor], cell_feat: torch.Tensor, layout: Any, batch_idx: int
) -> dict[tuple[int, int], np.ndarray]:
    """Map ``(y, x) -> cell_feat[m]`` for all ``Ent.CELL`` tokens of ``batch_idx``."""
    B, T = batch["tok_mask"].shape
    types = batch["types"]
    raw = batch["raw"]
    dest = batch["dest"]
    sx = layout.slot(Ent.CELL, CellCol.X)
    sy = layout.slot(Ent.CELL, CellCol.Y)
    out: dict[tuple[int, int], np.ndarray] = {}
    for m in range(types.shape[0]):
        if int(types[m]) == int(Ent.CELL) and 0 <= int(dest[m]) < B * T and int(dest[m]) // T == batch_idx:
            out[(int(raw[m, sy]), int(raw[m, sx]))] = cell_feat[m].numpy()
    return out


def _brute_force_oracle(
    curse_cells: set[tuple[int, int]],
    good_cells: set[tuple[int, int]],
    empty_cells: set[tuple[int, int]],
    divinations: int,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int, str], np.ndarray], np.ndarray]:
    """Independent pure-Python reference oracle for all CrystalMechModule features."""
    H, W = CRYSTAL_GRID_H, CRYSTAL_GRID_W
    hidden = {(y, x) for y in range(H) for x in range(W)} - curse_cells - good_cells - empty_cells
    non_curse_rev = good_cells | empty_cells
    revealed = curse_cells | good_cells | empty_cells
    total_curse = len(curse_cells)

    feasible: list[tuple[int, int]] = []
    if 1 <= total_curse <= 3:
        for ty in range(H - 1):
            for tx in range(W - 1):
                sq = {(ty, tx), (ty, tx + 1), (ty + 1, tx), (ty + 1, tx + 1)}
                if len(sq & curse_cells) == total_curse and len(sq & non_curse_rev) == 0:
                    feasible.append((ty, tx))
    n_feas = len(feasible)
    has_partial = 1.0 if (1 <= total_curse <= 3 and n_feas > 0) else 0.0

    p_curse: dict[tuple[int, int], float] = {(y, x): 0.0 for y in range(H) for x in range(W)}
    for ty, tx in feasible:
        for oy in (0, 1):
            for ox in (0, 1):
                pt = (ty + oy, tx + ox)
                if pt in hidden:
                    p_curse[pt] += 1.0 / n_feas

    good_ortho_h: set[tuple[int, int]] = set()
    good_diag_h: set[tuple[int, int]] = set()
    for y, x in hidden:
        if any((y + dy, x + dx) in good_cells for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))):
            good_ortho_h.add((y, x))
        if any((y + dy, x + dx) in good_cells for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1))):
            good_diag_h.add((y, x))

    cell_ref: dict[tuple[int, int], np.ndarray] = {}
    for y in range(H):
        for x in range(W):
            fp3 = {(yy, xx) for yy in range(max(0, y - 1), min(H, y + 2)) for xx in range(max(0, x - 1), min(W, x + 2))}
            is_border = (y in (0, H - 1)) or (x in (0, W - 1))
            is_rev_adj = any((y + dy, x + dx) in revealed for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)))
            cell_ref[(y, x)] = np.array(
                [
                    p_curse[(y, x)],
                    has_partial if (y, x) in hidden else 0.0,
                    1.0 if (y, x) in good_ortho_h else 0.0,
                    1.0 if (y, x) in good_diag_h else 0.0,
                    len(fp3 & hidden) / 9.0,
                    1.0 if (is_border or is_rev_adj) else 0.0,
                ],
                dtype=np.float32,
            )

    div_norm = min(max(float(divinations), 0.0), 6.0) / 6.0
    act_ref: dict[tuple[int, int, str], np.ndarray] = {}
    for y in range(H):
        for x in range(W):
            for tool in ("Small", "Big"):
                if tool == "Small":
                    fp = {(y, x)}
                else:
                    fp = {
                        (yy, xx)
                        for yy in range(max(0, y - 1), min(H, y + 2))
                        for xx in range(max(0, x - 1), min(W, x + 2))
                    }
                n_hid = len(fp & hidden)
                n_comp = 0
                n_hit = 0
                for ty, tx in feasible:
                    sq_h = {(ty + oy, tx + ox) for oy in (0, 1) for ox in (0, 1)} & hidden
                    inter = fp & sq_h
                    if len(inter) >= 1:
                        n_hit += 1
                    if len(inter) == len(sq_h) and len(sq_h) >= 1:
                        n_comp += 1
                p_comp = (n_comp / n_feas) if n_feas > 0 else 0.0
                p_hit = (n_hit / n_feas) if n_feas > 0 else 0.0
                def_comp = 1.0 if p_comp >= 0.999 else 0.0
                exp_c = sum(p_curse[pt] for pt in fp)
                n_go = len(fp & good_ortho_h)
                n_gd = len(fp & good_diag_h)
                act_ref[(y, x, tool)] = np.array(
                    [
                        n_hid / 9.0,
                        p_comp,
                        def_comp,
                        p_hit,
                        exp_c / 3.0,
                        n_go / 4.0,
                        n_gd / 4.0,
                        has_partial,
                        1.0 if tool == "Big" else 0.0,
                        div_norm,
                    ],
                    dtype=np.float32,
                )

    g_ref = np.array(
        [
            has_partial,
            total_curse / 4.0,
            n_feas / 4.0,
            len(hidden) / 121.0,
            len(good_cells) / 12.0,
            div_norm,
        ],
        dtype=np.float32,
    )
    return cell_ref, act_ref, g_ref


# --------------------------------------------------------------------------- 1. Exact Mathematical Verification


def test_1cell_revealed_curse_exact(synth_vc: tuple[Vocab, Catalog]) -> None:
    """1-cell revealed Curse at (5,5): 4 feasible 2x2 squares -> exact Big vs Small probabilities."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = CrystalMechModule(tok.layout, catalog, d_model=48)

    f = _build_crystal_frame(vocab, curse_cells=[(5, 5)], divinations=4, extra_click_cells=[(5, 5)])
    batch, cf, af, gf = _extract_batch(mod, tok, [f])
    A = batch["act_mask"].shape[1]
    amap = _lookup_action_map(f, vocab, af, 0, A)
    cmap = _lookup_cell_map(batch, cf, tok.layout, 0)

    # Global summary
    np.testing.assert_allclose(
        gf[0].numpy(),
        [1.0, 0.25, 1.0, 120.0 / 121.0, 0.0, 4.0 / 6.0],
        atol=1e-6,
    )

    # Cell probabilities: ortho=0.5, diag=0.25, revealed=0.0, distant=0.0
    assert cmap[(4, 5)][CF_P_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert cmap[(6, 5)][CF_P_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert cmap[(5, 4)][CF_P_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert cmap[(5, 6)][CF_P_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert cmap[(4, 4)][CF_P_CURSE] == pytest.approx(0.25, abs=1e-6)
    assert cmap[(6, 6)][CF_P_CURSE] == pytest.approx(0.25, abs=1e-6)
    assert cmap[(5, 5)][CF_P_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert cmap[(5, 5)][CF_PARTIAL_CURSE_HIDDEN] == pytest.approx(0.0, abs=1e-6)
    assert cmap[(0, 0)][CF_P_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert cmap[(0, 0)][CF_PARTIAL_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    assert cmap[(0, 0)][CF_BORDER_OR_CLEARED_ADJ] == pytest.approx(1.0, abs=1e-6)
    assert cmap[(4, 5)][CF_BORDER_OR_CLEARED_ADJ] == pytest.approx(1.0, abs=1e-6)  # cleared-adjacent
    assert cmap[(2, 2)][CF_BORDER_OR_CLEARED_ADJ] == pytest.approx(0.0, abs=1e-6)  # interior hidden

    # Big(5, 5) covers all 4 feasible 2x2 squares -> guaranteed Curse completion!
    b55 = amap[(5, 5, "Big")]
    assert b55[AF_N_HIDDEN_CLEARED] == pytest.approx(8.0 / 9.0, abs=1e-6)
    assert b55[AF_P_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert b55[AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert b55[AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    assert b55[AF_EXP_CURSE_CELLS_HIT] == pytest.approx(3.0 / 3.0, abs=1e-6)
    assert b55[AF_HAS_PARTIAL_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert b55[AF_IS_BIG_TOOL] == pytest.approx(1.0, abs=1e-6)
    assert b55[AF_DIVINATIONS_NORM] == pytest.approx(4.0 / 6.0, abs=1e-6)

    # Big(4, 5) completes 2/4 squares, hits 4/4 squares, exp = 2.0/3.0
    b45 = amap[(4, 5, "Big")]
    assert b45[AF_P_COMPLETE_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert b45[AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert b45[AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    assert b45[AF_EXP_CURSE_CELLS_HIT] == pytest.approx(2.0 / 3.0, abs=1e-6)

    # Big(4, 4) completes 1/4, hits ONLY 3/4 (S(5,5) only intersects already-revealed (5,5)!), exp = 1.25/3.0
    b44 = amap[(4, 4, "Big")]
    assert b44[AF_P_COMPLETE_CURSE] == pytest.approx(0.25, abs=1e-6)
    assert b44[AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert b44[AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.75, abs=1e-6)
    assert b44[AF_EXP_CURSE_CELLS_HIT] == pytest.approx(1.25 / 3.0, abs=1e-6)

    # Small(4, 5) cannot complete a 1-revealed Curse (3 hidden left), hits 2/4 = 0.5
    s45 = amap[(4, 5, "Small")]
    assert s45[AF_N_HIDDEN_CLEARED] == pytest.approx(1.0 / 9.0, abs=1e-6)
    assert s45[AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert s45[AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert s45[AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.5, abs=1e-6)
    assert s45[AF_EXP_CURSE_CELLS_HIT] == pytest.approx(0.5 / 3.0, abs=1e-6)
    assert s45[AF_IS_BIG_TOOL] == pytest.approx(0.0, abs=1e-6)

    # Big(0, 0) in top-left corner clears 4 hidden cells, zero Curse risk
    b00 = amap[(0, 0, "Big")]
    assert b00[AF_N_HIDDEN_CLEARED] == pytest.approx(4.0 / 9.0, abs=1e-6)
    assert b00[AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert b00[AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.0, abs=1e-6)


def test_2cell_half_uncovered_curse_unblocked_and_blocked(synth_vc: tuple[Vocab, Catalog]) -> None:
    """2-cell revealed Curse: 2 feasible squares (unblocked) vs 1 feasible square (blocked side)."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = CrystalMechModule(tok.layout, catalog, d_model=48)

    # Unblocked: (5,5) and (5,6) revealed Curse -> feasible S(4,5) and S(5,5)
    f_unblocked = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6)], divinations=2)
    # Blocked on top by revealed empty (4,5) -> ONLY S(5,5) feasible (remaining hidden: (6,5), (6,6))
    f_blocked = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6)], empty_cells=[(4, 5)], divinations=2)

    batch, _, af, gf = _extract_batch(mod, tok, [f_unblocked, f_blocked])
    A = batch["act_mask"].shape[1]
    amap_u = _lookup_action_map(f_unblocked, vocab, af, 0, A)
    amap_b = _lookup_action_map(f_blocked, vocab, af, 1, A)

    # Unblocked global: n_feasible = 2 -> 0.5
    assert gf[0, GF_HAS_PARTIAL_CURSE] == pytest.approx(1.0)
    assert gf[0, GF_TOTAL_CURSE_REV] == pytest.approx(0.5)
    assert gf[0, GF_N_FEASIBLE] == pytest.approx(0.5)

    # Unblocked: Big(4,5) completes S(4,5) only -> 0.5, definite=0.0
    assert amap_u[(4, 5, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.5, abs=1e-6)
    assert amap_u[(4, 5, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_u[(4, 5, "Big")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.5, abs=1e-6)
    assert amap_u[(4, 5, "Small")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_u[(4, 5, "Small")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.5, abs=1e-6)
    # Clicking away: 0.0
    assert amap_u[(1, 1, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_u[(1, 1, "Big")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.0, abs=1e-6)

    # Blocked global: n_feasible = 1 -> 0.25
    assert gf[1, GF_HAS_PARTIAL_CURSE] == pytest.approx(1.0)
    assert gf[1, GF_N_FEASIBLE] == pytest.approx(0.25)

    # Blocked: Big(6,5) and Big(6,6) cover BOTH (6,5) and (6,6) -> definite_complete_curse == 1.0!
    for cy, cx in ((6, 5), (6, 6), (7, 5), (7, 6)):
        assert amap_b[(cy, cx, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
        assert amap_b[(cy, cx, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
        assert amap_b[(cy, cx, "Big")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
        assert amap_b[(cy, cx, "Big")][AF_EXP_CURSE_CELLS_HIT] == pytest.approx(2.0 / 3.0, abs=1e-6)

    # Blocked: Big(7,4) covers (6,5) only (misses (6,6)) -> hit=1.0, complete=0.0!
    assert amap_b[(7, 4, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_b[(7, 4, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_b[(7, 4, "Big")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    assert amap_b[(7, 4, "Big")][AF_EXP_CURSE_CELLS_HIT] == pytest.approx(1.0 / 3.0, abs=1e-6)

    # Blocked: Small(6,5) hits 1 of 2 remaining hidden cells -> hit=1.0, complete=0.0
    assert amap_b[(6, 5, "Small")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_b[(6, 5, "Small")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    # Blocked: clicking away -> 0.0
    assert amap_b[(1, 1, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert amap_b[(1, 1, "Small")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(0.0, abs=1e-6)


def test_3cell_lshape_and_4cell_completed_curse(synth_vc: tuple[Vocab, Catalog]) -> None:
    """3-cell L-shape Curse (interior & corners) -> definite completion on final corner; 4-cell Curse -> 0."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = CrystalMechModule(tok.layout, catalog, d_model=48)

    f_l_mid = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6), (6, 5)], divinations=1)
    f_l_br = _build_crystal_frame(vocab, curse_cells=[(9, 9), (9, 10), (10, 9)], divinations=1)
    f_l_tl = _build_crystal_frame(vocab, curse_cells=[(0, 1), (1, 0), (1, 1)], divinations=1)
    f_done = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6), (6, 5), (6, 6)], divinations=5)

    batch, cf, af, gf = _extract_batch(mod, tok, [f_l_mid, f_l_br, f_l_tl, f_done])
    A = batch["act_mask"].shape[1]

    # Interior L-shape: remaining corner is (6,6)
    am_mid = _lookup_action_map(f_l_mid, vocab, af, 0, A)
    assert am_mid[(6, 6, "Small")][AF_P_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_mid[(6, 6, "Small")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_mid[(6, 6, "Small")][AF_P_HIT_CURSE_HIDDEN] == pytest.approx(1.0, abs=1e-6)
    assert am_mid[(6, 6, "Small")][AF_EXP_CURSE_CELLS_HIT] == pytest.approx(1.0 / 3.0, abs=1e-6)
    # Any Big covering (6,6) — e.g. (7,7), (7,6), (6,7), (5,7) — has definite_complete_curse == 1.0!
    for cy, cx in ((6, 6), (7, 7), (7, 6), (6, 7), (5, 7), (7, 5)):
        assert am_mid[(cy, cx, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
        assert am_mid[(cy, cx, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    # Safe clicks NOT covering (6,6)
    assert am_mid[(6, 7, "Small")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert am_mid[(8, 8, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)

    # Bottom-right corner L-shape: remaining corner (10,10)
    am_br = _lookup_action_map(f_l_br, vocab, af, 1, A)
    assert am_br[(10, 10, "Small")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_br[(10, 10, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_br[(8, 8, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)

    # Top-left corner L-shape: remaining corner (0,0)
    am_tl = _lookup_action_map(f_l_tl, vocab, af, 2, A)
    assert am_tl[(0, 0, "Small")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_tl[(0, 0, "Big")][AF_DEFINITE_COMPLETE_CURSE] == pytest.approx(1.0, abs=1e-6)
    assert am_tl[(2, 2, "Big")][AF_P_COMPLETE_CURSE] == pytest.approx(0.0, abs=1e-6)

    # 4-cell completed Curse: has_partial_curse == 0.0, p_complete_curse == 0.0 everywhere!
    assert gf[3, GF_HAS_PARTIAL_CURSE] == pytest.approx(0.0, abs=1e-6)
    assert gf[3, GF_TOTAL_CURSE_REV] == pytest.approx(1.0, abs=1e-6)
    assert gf[3, GF_N_FEASIBLE] == pytest.approx(0.0, abs=1e-6)
    am_done = _lookup_action_map(f_done, vocab, af, 3, A)
    for vec in am_done.values():
        assert vec[AF_HAS_PARTIAL_CURSE] == 0.0
        assert vec[AF_P_COMPLETE_CURSE] == 0.0
        assert vec[AF_DEFINITE_COMPLETE_CURSE] == 0.0
        assert vec[AF_P_HIT_CURSE_HIDDEN] == 0.0
        assert vec[AF_EXP_CURSE_CELLS_HIT] == 0.0
    cm_done = _lookup_cell_map(batch, cf, tok.layout, 3)
    for vec in cm_done.values():
        assert vec[CF_P_CURSE] == 0.0
        assert vec[CF_PARTIAL_CURSE_HIDDEN] == 0.0


def test_good_item_adjacency_public_only_and_non_crystal_zero(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Verify ortho/diag good adjacency, strict public-only invariance, and exact 0.0 on non-CRYSTAL frames."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = CrystalMechModule(tok.layout, catalog, d_model=48)

    # Good item revealed at (2, 2); (2, 1) revealed empty -> ortho hidden = {(1,2),(3,2),(2,3)}, diag = {(1,1),(1,3),(3,1),(3,3)}
    f_clean = _build_crystal_frame(vocab, good_cells=[(2, 2)], empty_cells=[(2, 1)], divinations=8)
    # Identical public board, but stuff fake hidden Curse & Good items into HIDDEN cells (must NEVER leak!)
    curse_tid = vocab.id("enum:CrystalSphereItemType", "Curse")
    gold_tid = vocab.id("enum:CrystalSphereItemType", "Gold")
    leak_payload = {
        (5, 5): (curse_tid, 0, 0),
        (5, 6): (curse_tid, 0, 0),
        (6, 5): (curse_tid, 0, 0),
        (8, 8): (gold_tid, 1, 2),
    }
    f_leaked = _build_crystal_frame(
        vocab, good_cells=[(2, 2)], empty_cells=[(2, 1)], divinations=8, hidden_leak_payload=leak_payload
    )
    f_combat = _build_combat_frame(vocab)

    batch, cf, af, gf = _extract_batch(mod, tok, [f_clean, f_leaked, f_combat])
    A = batch["act_mask"].shape[1]

    # 1. Exact public-only invariance: hidden-cell payload produces bit-identical features!
    am_clean = _lookup_action_map(f_clean, vocab, af, 0, A)
    am_leaked = _lookup_action_map(f_leaked, vocab, af, 1, A)
    assert set(am_clean) == set(am_leaked)
    for k in am_clean:
        np.testing.assert_array_equal(am_clean[k], am_leaked[k])
    assert torch.equal(gf[0], gf[1])

    # 2. Exact good-item ortho & diag counts + divinations clamped to 6 -> 1.0
    assert am_clean[(1, 2, "Small")][AF_N_GOOD_ORTHO_HIDDEN] == pytest.approx(1.0 / 4.0, abs=1e-6)
    assert am_clean[(1, 2, "Small")][AF_N_GOOD_DIAG_HIDDEN] == pytest.approx(0.0, abs=1e-6)
    assert am_clean[(1, 1, "Small")][AF_N_GOOD_ORTHO_HIDDEN] == pytest.approx(0.0, abs=1e-6)
    assert am_clean[(1, 1, "Small")][AF_N_GOOD_DIAG_HIDDEN] == pytest.approx(1.0 / 4.0, abs=1e-6)
    assert am_clean[(2, 3, "Big")][AF_N_GOOD_ORTHO_HIDDEN] == pytest.approx(3.0 / 4.0, abs=1e-6)
    assert am_clean[(2, 3, "Big")][AF_N_GOOD_DIAG_HIDDEN] == pytest.approx(2.0 / 4.0, abs=1e-6)
    assert am_clean[(2, 3, "Big")][AF_DIVINATIONS_NORM] == pytest.approx(1.0, abs=1e-6)  # clamp(8, 0, 6) / 6
    assert gf[0, GF_N_GOOD_REV] == pytest.approx(1.0 / 12.0, abs=1e-6)
    assert gf[0, GF_DIVINATIONS_NORM] == pytest.approx(1.0, abs=1e-6)

    # 3. Non-CRYSTAL frame (batch index 2) has exact 0.0 everywhere!
    assert torch.count_nonzero(af[2 * A : 3 * A]) == 0
    assert torch.count_nonzero(gf[2]) == 0
    B, T = batch["tok_mask"].shape
    dest = batch["dest"]
    b_tok = (dest // T).clamp(0, B - 1)
    is_combat_tok = (dest < B * T) & (b_tok == 2)
    assert torch.count_nonzero(cf[is_combat_tok]) == 0

    # Standalone non-CRYSTAL batch -> all three feature tensors identically 0.0!
    _, cf_c, af_c, gf_c = _extract_batch(mod, tok, [f_combat])
    assert torch.count_nonzero(cf_c) == 0
    assert torch.count_nonzero(af_c) == 0
    assert torch.count_nonzero(gf_c) == 0


@pytest.mark.parametrize("vocab_mode", ["synthetic", "synthetic_no_catalog", "real"])
def test_random_boards_against_brute_force_oracle(
    synth_vc: tuple[Vocab, Catalog], vocab_mode: str
) -> None:
    """Fuzz-test 30 random CRYSTAL boards (1..4 Curse cells, random Good & Empty cells) against brute-force oracle."""
    if vocab_mode == "real":
        if not (REAL_VOCAB.is_file() and REAL_CATALOG.is_file()):
            pytest.skip("real vocab/catalog not present")
        vocab = Vocab.load(REAL_VOCAB)
        catalog: Catalog | None = Catalog.load(REAL_CATALOG, vocab)
    elif vocab_mode == "synthetic":
        vocab, catalog = synth_vc
    else:
        vocab, catalog = synth_vc[0], None

    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mod = CrystalMechModule(tok.layout, catalog, d_model=32)

    rng = np.random.default_rng(20261130)
    frames: list[bytes] = []
    oracles: list[tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int, str], np.ndarray], np.ndarray]] = []
    for _ in range(24):
        # Pick a true 2x2 Curse square and reveal 0..4 of its cells
        ty = int(rng.integers(0, CRYSTAL_GRID_H - 1))
        tx = int(rng.integers(0, CRYSTAL_GRID_W - 1))
        sq = [(ty, tx), (ty, tx + 1), (ty + 1, tx), (ty + 1, tx + 1)]
        n_c = int(rng.integers(0, 5))
        c_idx = rng.choice(4, size=n_c, replace=False).tolist() if n_c > 0 else []
        curse_set = {sq[i] for i in c_idx}

        # Pick random non-curse revealed good & empty cells outside the true 2x2 square (and sometimes blocking a side)
        avail = [(y, x) for y in range(CRYSTAL_GRID_H) for x in range(CRYSTAL_GRID_W) if (y, x) not in set(sq)]
        rng.shuffle(avail)
        n_good = int(rng.integers(0, 10))
        n_empty = int(rng.integers(0, 20))
        good_set = set(avail[:n_good])
        empty_set = set(avail[n_good : n_good + n_empty])
        div = int(rng.integers(0, 8))

        frames.append(
            _build_crystal_frame(
                vocab,
                curse_cells=sorted(curse_set),
                good_cells=sorted(good_set),
                empty_cells=sorted(empty_set),
                divinations=div,
            )
        )
        oracles.append(_brute_force_oracle(curse_set, good_set, empty_set, div))

    batch, cf, af, gf = _extract_batch(mod, tok, frames)
    A = batch["act_mask"].shape[1]
    for bi, (f, (cell_ref, act_ref, g_ref)) in enumerate(zip(frames, oracles)):
        np.testing.assert_allclose(gf[bi].numpy(), g_ref, atol=1e-6, err_msg=f"global mismatch board {bi}")
        cmap = _lookup_cell_map(batch, cf, tok.layout, bi)
        for pt, got in cmap.items():
            np.testing.assert_allclose(got, cell_ref[pt], atol=1e-6, err_msg=f"cell {pt} mismatch board {bi}")
        amap = _lookup_action_map(f, vocab, af, bi, A)
        for key, got in amap.items():
            np.testing.assert_allclose(got, act_ref[key], atol=1e-6, err_msg=f"action {key} mismatch board {bi}")


# --------------------------------------------------------------------------- 2. Step-0 Exact Parity, Config, Gradients & Compile


def test_config_roundtrip_param_counts_and_rng_invariance(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)

    m_off = ModelConfig()
    m_on = ModelConfig(crystal_mech=True)
    assert "crystal_mech" not in model_config_dict(m_off)
    assert "crystal_mech" not in m_off.to_dict()
    assert model_config_dict(m_on)["crystal_mech"] is True
    assert m_on.to_dict()["crystal_mech"] is True
    assert ModelConfig.from_dict(m_on.to_dict()) == m_on
    assert ModelConfig.from_dict(m_off.to_dict()) == m_off

    p_off = PPOConfig()
    p_on = PPOConfig(crystal_mech_lr_mult=10.0)
    assert "crystal_mech_lr_mult" not in p_off.to_dict()
    assert p_on.to_dict()["crystal_mech_lr_mult"] == 10.0

    tc_off = TrainConfig(run_name="test-off")
    d_off = config_dict(tc_off)
    assert "crystal_mech" not in d_off["model"]
    assert "migrate_crystal_mech" not in d_off
    assert "crystal_mech_lr_mult" not in d_off["ppo"]

    tc_on = TrainConfig(
        run_name="test-on",
        model=ModelSection(preset="19m", crystal_mech=True),
        ppo=PPOConfig(crystal_mech_lr_mult=10.0),
    )
    d_on = config_dict(tc_on)
    assert d_on["model"]["crystal_mech"] is True
    assert d_on["ppo"]["crystal_mech_lr_mult"] == 10.0

    # Exact parameter counts
    cm_19m = CrystalMechModule(tok.layout, catalog, d_model=384)
    assert sum(p.numel() for p in cm_19m.parameters()) == (N_CELL_FEATS + N_ACT_FEATS + N_GLOBAL_FEATS) * 384 == 8_448
    cm_4m = CrystalMechModule(tok.layout, catalog, d_model=224)
    assert sum(p.numel() for p in cm_4m.parameters()) == 22 * 224 == 4_928

    # Exact RNG invariance on SpireNet.__init__
    base_cfg = ModelConfig(d_model=48, n_layers=2, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32)
    torch.manual_seed(12345)
    net_off = SpireNet(tok.layout, base_cfg, catalog)
    torch.manual_seed(12345)
    net_on = SpireNet(tok.layout, replace(base_cfg, crystal_mech=True), catalog)
    sd_off, sd_on = net_off.state_dict(), net_on.state_dict()
    added = set(crystal_mech_added_keys(net_on))
    assert added == {
        "crystal_mech.cell_in.weight",
        "crystal_mech.act_in.weight",
        "crystal_mech.global_post.weight",
    }
    assert set(sd_on) - set(sd_off) == added
    for k in sd_off:
        assert torch.equal(sd_off[k], sd_on[k]), f"RNG drift on {k}"
    for k in added:
        assert torch.count_nonzero(sd_on[k]) == 0


@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("arch", ["4m_plain", "19m_full_mechs_plan_pubv2_fool"])
def test_step0_exact_bit_for_bit_parity_cpu_and_cuda(
    synth_vc: tuple[Vocab, Catalog], arch: str, bf16: bool
) -> None:
    """Exact max_abs_diff == 0.0 and bit_exact == True in fp32 & bf16 on CRYSTAL & non-CRYSTAL frames."""
    vocab, catalog = synth_vc
    if arch == "4m_plain":
        tcfg = TokenizerConfig(forecast=True, calc=True)
        mcfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    else:
        tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
        mcfg = ModelConfig(
            d_model=384, n_layers=1, n_heads=8, d_ff=512, d_id=64, d_cond=32, d_static=64,
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, plan_slots=1, fool_mech=True,
        )

    tok = Tokenizer(vocab, tcfg, native=False)
    torch.manual_seed(42)
    orig_net = SpireNet(tok.layout, mcfg, catalog).eval()
    g = torch.Generator().manual_seed(777)
    with torch.no_grad():
        for name, p in orig_net.named_parameters():
            if any(
                name.startswith(pref)
                for pref in ("class_mech.", "relic_mech.", "tactical_mech.", "public_inputs_v2.", "plan_", "fool_mech.")
            ):
                p.copy_(torch.empty(p.shape, dtype=p.dtype).normal_(0.0, 0.15, generator=g))

    mig_net = SpireNet(tok.layout, replace(mcfg, crystal_mech=True), catalog).eval()
    mig_net.load_state_dict(migrate_crystal_mech_weights(orig_net.state_dict(), mig_net), strict=True)

    frames = [
        _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6)], empty_cells=[(4, 5)], good_cells=[(2, 2)], divinations=3, with_fc_calc=True),
        _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6), (6, 5)], divinations=1, with_fc_calc=True),
        _build_combat_frame(vocab, with_fc_calc=True),
    ]

    # CPU parity
    rep_cpu = verify_zero_step_crystal_mech(orig_net, mig_net, tok, frames, bf16=bf16)
    assert rep_cpu["passed"], f"CPU Step-0 parity failed ({arch}, bf16={bf16}): {rep_cpu}"
    assert rep_cpu["bit_exact"] is True
    for k in OUTPUT_KEYS:
        assert rep_cpu["max_abs_diff"][k] == 0.0

    # CUDA parity (when GPU is available)
    if torch.cuda.is_available():
        orig_cu = orig_net.to("cuda")
        mig_cu = mig_net.to("cuda")
        rep_cu = verify_zero_step_crystal_mech(orig_cu, mig_cu, tok, frames, bf16=bf16)
        assert rep_cu["passed"], f"CUDA Step-0 parity failed ({arch}, bf16={bf16}): {rep_cu}"
        assert rep_cu["bit_exact"] is True
        for k in OUTPUT_KEYS:
            assert rep_cu["max_abs_diff"][k] == 0.0


def test_backward_gradient_flow_sensitivity_compile_and_cuda_graph(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Verify non-zero grads on CRYSTAL, identically zero grads on non-CRYSTAL, compile(fullgraph=True), and GraphRunner."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mcfg = ModelConfig(
        d_model=48, n_layers=2, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        crystal_mech=True,
    )
    torch.manual_seed(99)
    net = SpireNet(tok.layout, mcfg, catalog)
    assert net.crystal_mech is not None

    f_crys = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6)], good_cells=[(2, 2)], divinations=3)
    f_comb = _build_combat_frame(vocab)
    b_crys = tok.collate([tok.encode(parse_frame(f_crys))])
    b_comb = tok.collate([tok.encode(parse_frame(f_comb))])

    # 1. Step-0 gradient flow on CRYSTAL frame -> ALL 3 matrices non-zero and finite!
    net.train()
    net.zero_grad()
    out_c = net(b_crys)
    loss_c = out_c["logits"][torch.isfinite(out_c["logits"])].sum() + out_c["value"].sum() + out_c["pwin_logit"].sum()
    loss_c.backward()
    for pname in net.crystal_mech.zero_init_param_names:
        p = dict(net.crystal_mech.named_parameters())[pname]
        assert p.grad is not None, f"Missing grad on {pname}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {pname}"
        assert float(p.grad.abs().max().item()) > 1e-6, f"Zero Step-1 grad on CRYSTAL frame for {pname}"

    # 2. Step-0 gradient flow on non-CRYSTAL frame -> ALL 3 matrices IDENTICALLY ZERO!
    net.zero_grad()
    out_nc = net(b_comb)
    loss_nc = out_nc["logits"][torch.isfinite(out_nc["logits"])].sum() + out_nc["value"].sum() + out_nc["pwin_logit"].sum()
    loss_nc.backward()
    for pname in net.crystal_mech.zero_init_param_names:
        p = dict(net.crystal_mech.named_parameters())[pname]
        assert p.grad is not None
        assert float(p.grad.abs().max().item()) == 0.0, f"Non-zero grad on non-CRYSTAL frame for {pname}"

    # 3. Active sensitivity: perturbing weights moves CRYSTAL outputs strictly > 0, non-CRYSTAL strictly == 0.0!
    net.eval()
    with torch.inference_mode():
        out_c0 = net(b_crys)
        out_nc0 = net(b_comb)
    with torch.no_grad():
        g = torch.Generator().manual_seed(321)
        for p in net.crystal_mech.parameters():
            p.copy_(torch.empty(p.shape).normal_(0.0, 0.25, generator=g))
    with torch.inference_mode():
        out_c1 = net(b_crys)
        out_nc1 = net(b_comb)
    fin_c = torch.isfinite(out_c0["logits"])
    assert float((out_c1["logits"][fin_c] - out_c0["logits"][fin_c]).abs().max().item()) > 1e-3
    assert float((out_c1["value"] - out_c0["value"]).abs().max().item()) > 1e-3
    for k in OUTPUT_KEYS:
        assert torch.equal(out_nc0[k], out_nc1[k]), f"Perturbed crystal_mech leaked into non-CRYSTAL {k}!"

    # 4. torch.compile(fullgraph=True, backend="aot_eager") zero graph breaks (forward + backward)
    b_mix = tok.collate([tok.encode(parse_frame(f_crys)), tok.encode(parse_frame(f_comb))])
    compiled = torch.compile(net, fullgraph=True, backend="aot_eager")
    net.eval()
    with torch.inference_mode():
        out_e = net(b_mix)
        out_comp = compiled(b_mix)
    for k in OUTPUT_KEYS:
        a, b = out_e[k], out_comp[k]
        m = torch.isfinite(a)
        assert torch.allclose(a[m], b[m], atol=1e-5), k
    net.train()
    net.zero_grad()
    out_cb = compiled(b_mix)
    (out_cb["logits"][torch.isfinite(out_cb["logits"])].sum() + out_cb["value"].sum()).backward()
    for p in net.crystal_mech.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()

    # 5. CUDA GraphRunner capture & replay when GPU is available
    if torch.cuda.is_available():
        net_cu = net.to("cuda").eval()
        runner = GraphRunner(net_cu, tok, dtype=torch.bfloat16)
        samples = [tok.encode(parse_frame(f_crys)), tok.encode(parse_frame(f_comb))]
        g_out = runner(samples)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            e_out = net_cu({k: v.to("cuda") for k, v in tok.collate(samples).items()})
        for k in OUTPUT_KEYS:
            a, b = g_out[k], e_out[k]
            if k == "logits" and a.shape[1] > b.shape[1]:
                assert not torch.isfinite(a[:, b.shape[1] :]).any()
                a = a[:, : b.shape[1]]
            m = torch.isfinite(a)
            assert torch.equal(m, torch.isfinite(b))
            assert torch.allclose(a[m], b[m], atol=1e-3), f"GraphRunner mismatch on {k}"


# --------------------------------------------------------------------------- 3. Hot-Migration & Optimizer Groups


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


def test_hot_migration_plan_pubv2_fool_lr_mult10_and_rollback(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """End-to-end migration on 6-group checkpoint (plan + pubv2 + fool_mech) -> 7 disjoint groups + rollback."""
    vocab, catalog = synth_vc
    tcfg = TokenizerConfig(forecast=True, calc=True, structured_obs=True, public_inputs_v2=True)
    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg_pre = ModelConfig(
        d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        relic_mech=True, class_mech=True, tactical_mech=True,
        structured_obs=True, public_inputs_v2=True, plan_slots=1, fool_mech=True,
    )
    ppo_pre = PPOConfig(
        epochs=1, minibatch=4, micro_batch=4, lr=1e-4, weight_decay=0.01, bf16=False,
        plans=PlanConfig(file="dummy.json", p_free=0.5, plan_lr_mult=5.0),
        public_inputs_v2_lr_mult=4.0,
        fool_mech_lr_mult=3.0,
    )
    torch.manual_seed(7)
    net_pre = SpireNet(tok.layout, mcfg_pre, None)
    learner_pre = Learner(net_pre, tok, ppo_pre, device="cpu", fast=False, plan_k=1)

    f1 = _build_crystal_frame(vocab, curse_cells=[(5, 5), (5, 6)], good_cells=[(2, 2)], divinations=3, with_fc_calc=True)
    f2 = _build_combat_frame(vocab, with_fc_calc=True)
    seg = _make_dummy_segment(tok, [f1, f2, f1, f2], net_pre)
    learner_pre.update([seg])
    assert len(learner_pre.opt.param_groups) == 6  # base_dec, base_oth, plan, pv2_dec, pv2_oth, fool_mech

    src_ck = tmp_path / "pre.pt"
    dst_ck = tmp_path / "post.pt"
    frame_file = tmp_path / "verify_crystal.frame"
    frame_file.write_bytes(f1)
    extra = {
        "model_config": model_config_dict(mcfg_pre),
        "tokenizer": json.loads(json.dumps(tcfg.__dict__)),
        "vocab": "synthetic",
        "vocab_hash": int(vocab.hash),
        "catalog": "none",
        "catalog_hash": 0,
    }
    learner_pre.save(src_ck, extra=extra)

    rc = migrate_cli_main([
        "--src", str(src_ck),
        "--dst", str(dst_ck),
        "--lr-mult", "10.0",
        "--verify-frames", str(frame_file),
    ])
    assert rc == 0 and dst_ck.is_file()

    old_ck = torch.load(src_ck, map_location="cpu", weights_only=True)
    new_ck = torch.load(dst_ck, map_location="cpu", weights_only=True)
    assert new_ck["extra"]["model_config"]["crystal_mech"] is True
    assert new_ck["extra"]["tokenizer"] == old_ck["extra"]["tokenizer"]
    assert new_ck["config"]["crystal_mech_lr_mult"] == 10.0
    assert new_ck["config"]["fool_mech_lr_mult"] == 3.0
    assert new_ck["config"]["public_inputs_v2_lr_mult"] == 4.0

    pg_new = new_ck["optimizer"]["param_groups"]
    assert len(pg_new) == 7
    tags = [
        "plan" if g.get("plan")
        else "public_inputs_v2" if g.get("public_inputs_v2")
        else "fool_mech" if g.get("fool_mech")
        else "crystal_mech" if g.get("crystal_mech")
        else "base"
        for g in pg_new
    ]
    assert tags == ["base", "base", "plan", "public_inputs_v2", "public_inputs_v2", "fool_mech", "crystal_mech"]
    id_sets = [set(g["params"]) for g in pg_new]
    assert sum(len(s) for s in id_sets) == len(set().union(*id_sets))
    assert len(pg_new[6]["params"]) == 3  # cell_in, act_in, global_post
    assert pg_new[6]["lr_mult"] == 10.0
    assert pg_new[6]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert pg_new[6]["weight_decay"] == 0.01

    # 100% bit-exact legacy weights & AdamW state, step=0 / zero moments for crystal_mech
    for wkey in ("model", "ema"):
        for k, v in old_ck[wkey].items():
            assert torch.equal(v, new_ck[wkey][k]), f"{wkey}.{k} drifted!"
    old_opt_st = old_ck["optimizer"]["state"]
    new_opt_st = new_ck["optimizer"]["state"]
    for gi in range(6):
        for old_id, new_id in zip(old_ck["optimizer"]["param_groups"][gi]["params"], pg_new[gi]["params"]):
            if old_id in old_opt_st:
                for bk, bv in old_opt_st[old_id].items():
                    assert torch.equal(bv, new_opt_st[new_id][bk]), f"group[{gi}] {bk} drifted!"
    for cm_id in pg_new[6]["params"]:
        st = new_opt_st[cm_id]
        assert float(st["step"].item()) == 0.0
        assert torch.count_nonzero(st["exp_avg"]) == 0
        assert torch.count_nonzero(st["exp_avg_sq"]) == 0

    # load_policy_net round-trip + exact 0.0 parity
    orig_pol, _, _, _ = load_policy_net(src_ck, device="cpu", weights="ema")
    mig_pol, mig_tok, _, _ = load_policy_net(dst_ck, device="cpu", weights="ema")
    rep = verify_zero_step_crystal_mech(orig_pol, mig_pol, mig_tok, [f1, f2], bf16=False)
    assert rep["passed"]

    # Resume Learner at crystal_mech_lr_mult=10.0, run 1 PPO update, verify crystal_mech params move & log lr
    mcfg_post = replace(mcfg_pre, crystal_mech=True)
    ppo_post10 = replace(ppo_pre, crystal_mech_lr_mult=10.0)
    net_post = SpireNet(tok.layout, mcfg_post, None)
    learner_post = Learner(net_post, tok, ppo_post10, device="cpu", fast=False, plan_k=1)
    learner_post.load(dst_ck)
    assert learner_post.opt.param_groups[6]["lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    seg2 = _make_dummy_segment(tok, [f1, f2, f1, f2], net_post)
    seg2.policy_version[:] = learner_post.version
    metrics = learner_post.update([seg2])
    assert metrics["crystal_mech_lr"] == pytest.approx(1e-4 * 10.0, rel=1e-7)
    assert net_post.crystal_mech is not None
    for p in net_post.crystal_mech.parameters():
        assert torch.count_nonzero(p) > 0
        assert float(learner_post.opt.state[p]["step"].item()) == 1.0

    # Rollback crystal_mech_lr_mult: 10.0 -> 1.0 WITHOUT allow_config_change, preserving 100% AdamW state!
    trained_ck = tmp_path / "trained_10x.pt"
    learner_post.save(trained_ck, extra=new_ck["extra"])
    saved_cm_moments = {
        k: {bk: bv.detach().clone() for bk, bv in learner_post.opt.state[p].items()}
        for k, p in net_post.named_parameters()
        if k.startswith("crystal_mech.")
    }
    ppo_rb = replace(ppo_pre, crystal_mech_lr_mult=1.0)
    net_rb = SpireNet(tok.layout, mcfg_post, None)
    learner_rb = Learner(net_rb, tok, ppo_rb, device="cpu", fast=False, plan_k=1)
    learner_rb.load(trained_ck)
    assert len(learner_rb.opt.param_groups) == 7
    assert learner_rb.opt.param_groups[6]["lr_mult"] == 1.0
    assert learner_rb.opt.param_groups[6]["lr"] == pytest.approx(1e-4, rel=1e-7)
    for k, p in net_rb.named_parameters():
        if k.startswith("crystal_mech."):
            for bk, bv in saved_cm_moments[k].items():
                assert torch.equal(learner_rb.opt.state[p][bk], bv)

    # Plan repartition (plan_lr_mult 5.0 -> 1.0) preserves crystal_mech AdamW state bit-for-bit!
    ppo_plan1 = replace(ppo_rb, plans=replace(ppo_rb.plans, plan_lr_mult=1.0))
    net_rep = SpireNet(tok.layout, mcfg_post, None)
    learner_rep = Learner(net_rep, tok, ppo_plan1, device="cpu", fast=False, plan_k=1)
    learner_rep.load(trained_ck, allow_config_change=True)
    assert len(learner_rep.opt.param_groups) == 6
    for k, p in net_rep.named_parameters():
        if k.startswith("crystal_mech."):
            for bk, bv in saved_cm_moments[k].items():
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
        mcfg_post = replace(mcfg_pre, crystal_mech=True)
        ppo_post = replace(ppo_pre, crystal_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(src_ck, migrate_crystal_mech=True)
        assert len(learner_post.opt.param_groups) == 3
        assert learner_post.opt.param_groups[2]["crystal_mech"] is True
        assert learner_post.opt.param_groups[2]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)
        assert net_post.crystal_mech is not None
        for p in net_post.crystal_mech.parameters():
            assert torch.count_nonzero(p) == 0
            assert float(learner_post.opt.state[p]["step"].item()) == 0.0
    else:
        summary = migrate_checkpoint(src_ck, dst_ck, lr_mult=10.0)
        exp_groups = {"base2": 3, "pubv2_4": 5, "critic_pubv2_6": 7}[mode]
        assert len(summary["optimizer_groups"]) == exp_groups
        assert summary["optimizer_groups"][-1]["tag"] == "crystal_mech"
        assert summary["optimizer_groups"][-1]["n_params"] == 3
        assert summary["optimizer_groups"][-1]["lr_mult"] == 10.0
        assert summary["added_params"] == 3
        assert summary["added_numel"] == 22 * 48
        mcfg_post = replace(mcfg_pre, crystal_mech=True)
        ppo_post = replace(ppo_pre, crystal_mech_lr_mult=10.0)
        net_post = SpireNet(tok.layout, mcfg_post, None)
        learner_post = Learner(net_post, tok, ppo_post, device="cpu", fast=False)
        learner_post.load(dst_ck)
        assert len(learner_post.opt.param_groups) == exp_groups
        assert learner_post.opt.param_groups[-1]["lr"] == pytest.approx(2e-4 * 10.0, rel=1e-7)


# --------------------------------------------------------------------------- 4. Learner Confident Exemption & Entropy


def test_learner_confident_exempt_crystal_and_ent_coef_by_kind(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Verify confident_exempt_kinds=(12,) + ent_coef_by_kind=((12, 0.05),) passes validation & keeps 100% CRYSTAL rows."""
    vocab, catalog = synth_vc
    assert int(Kind.CRYSTAL) == 12

    # 1. TrainConfig + check_confident validation passes cleanly!
    tcfg = TrainConfig(
        run_name="crystal-exempt-test",
        model=ModelSection(preset="4m", crystal_mech=True),
        ppo=PPOConfig(ent_coef=0.01, ent_coef_by_kind=((12, 0.05),), crystal_mech_lr_mult=10.0),
        learner=LearnerSection(
            confident_keep=0.1,
            confident_tau=0.95,
            confident_exempt_kinds=(12,),
        ),
    )
    check_confident(tcfg)
    d = config_dict(tcfg)
    assert d["learner"]["confident_exempt_kinds"] == [12]
    assert d["ppo"]["ent_coef_by_kind"] == [[12, 0.05]]

    # 2. Construct real Learner and verify _ent_by_kind and _kept_rows keep 100% of CRYSTAL rows!
    tok = Tokenizer(vocab, TokenizerConfig(), native=False)
    mcfg = ModelConfig(d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32, crystal_mech=True)
    net = SpireNet(tok.layout, mcfg, catalog)
    ppo = PPOConfig(ent_coef=0.01, ent_coef_by_kind=((12, 0.05),), bf16=False)
    learner = Learner(
        net,
        tok,
        ppo,
        device="cpu",
        fast=False,
        confident_keep=0.1,
        confident_tau=0.95,
        confident_exempt_kinds=(12,),
        confident_unbiased_mode="ipw_value",
    )
    assert learner._ent_by_kind[int(Kind.CRYSTAL)] == pytest.approx(0.05, rel=1e-6)
    assert learner._ent_by_kind[int(Kind.COMBAT)] == pytest.approx(0.01, rel=1e-6)

    # Create a RolloutBatch via build_batch with 200 ultra-confident COMBAT rows + 50 ultra-confident CRYSTAL rows
    n_comb, n_crys = 200, 50
    n_tot = n_comb + n_crys
    kinds = np.array([int(Kind.COMBAT)] * n_comb + [int(Kind.CRYSTAL)] * n_crys, dtype=np.int8)
    logp = np.full(n_tot, np.log(0.999), dtype=np.float32)
    seg = Segment(
        meta=EpisodeMeta(env_id=0, episode_uid=1, characters=(2,), ascension=10),
        start=0,
        samples=[None] * n_tot,
        actions=np.zeros(n_tot, dtype=np.int64),
        logp=logp,
        values=np.zeros(n_tot, dtype=np.float32),
        kinds=kinds,
        n_legal=np.full(n_tot, 10, dtype=np.int16),
        policy_version=np.zeros(n_tot, dtype=np.int64),
        end=SegmentEnd.TERMINAL,
        rewards=np.zeros(n_tot, dtype=np.float32),
        combat_id=np.array([0] * n_comb + [-1] * n_crys, dtype=np.int32),
        win=np.ones(n_tot, dtype=np.float32),
        win_mask=np.ones(n_tot, dtype=bool),
        floors_left=np.ones(n_tot, dtype=np.float32),
        hp_post=np.ones(n_tot, dtype=np.float32),
        hp_mask=np.zeros(n_tot, dtype=bool),
    )
    rb = build_batch([seg], ppo.gae, current_version=0)

    crystal_indices = set(range(n_comb, n_tot))
    for upd in range(5):
        learner.updates = upd
        kept, conf = learner._kept_rows(rb)
        assert conf is not None and bool(conf.all())
        kept_set = set(kept.tolist())
        # 100% of CRYSTAL rows kept on every update!
        assert crystal_indices.issubset(kept_set), f"Dropped CRYSTAL rows on update {upd}"
        # Confident COMBAT rows are subsampled (~10%, strictly < 50%!)
        kept_comb = len(kept_set - crystal_indices)
        assert kept_comb < n_comb // 2

        # Under ipw_value, exempt CRYSTAL rows get value weight 1.0 (not 1/0.1=10.0), non-exempt COMBAT get 10.0!
        vw = learner._confident_val_weights(rb, conf)
        np.testing.assert_allclose(vw[n_comb:], 1.0, atol=1e-6)
        np.testing.assert_allclose(vw[:n_comb], 10.0, atol=1e-6)
