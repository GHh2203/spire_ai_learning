"""Standalone zero-step equivalence & truth-fix accounting CLI for Public Inputs v2 (``CONTRACT_INPUT_1129.md``).

Compares:
  - ``--orig-ckpt`` (pre-migration checkpoint, ``public_inputs_v2=False``) on ``--frames-off`` (flag bit 13 OFF)
  - ``--migrated-ckpt`` (zero-init migrated checkpoint, ``public_inputs_v2=True``) on ``--frames-on`` (flag bit 13 ON)

Reports:
  - Total paired frames, Calc truth-fix-affected frames (broken down into Disintegration / Poison-vs-Doom / Adroit /
    other calc diffs), and non-correction frames.
  - Structural invariants: zero ``CARDS`` row/count/key splits, zero ``ACTIONS`` diffs, zero ``RELICS.STATUS`` diffs.
  - Exact ``max_abs_diff`` on ``logits`` (finite legal actions), ``value``, ``pwin_logit``, ``floors_pred``, ``hp_pred``:
    - Under shared padded ``BatchShape`` (eliminating BLAS row-count tiling differences -> mathematically exact ``0.0``!)
    - Under natural per-frame collation shape (reporting both ``max_abs_diff`` and exact bit-match count).
  - Channel activation coverage across all Public Inputs v2 channels (Tables 21-24 + ``RelicFlag.TRIGGER_ARMED``).
  - Optional CUDA-graph (``GraphRunner``) capture + replay equivalence check on ``--migrated-ckpt``.

Supported frame inputs (``--frames-off`` / ``--frames-on``):
  - Length-prefixed wire stream (``[u32 LE len][payload]...``, e.g. ``.bin`` / ``.frames``)
  - Pickle (``.pkl``) or Torch (``.pt``) list/tuple/dict of raw frame ``bytes``
  - Directory of individual raw frame ``.bin`` files (sorted lexicographically)

Usage::

    python -B -m spire.verify_zero_step_v2 \\
        --orig-ckpt orig.pt --migrated-ckpt mig.pt \\
        --frames-off off.bin --frames-on on.bin \\
        --vocab vocab.json --catalog catalog.json [--truth-fixes-off] [--cuda-graph]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np
import torch

from .evalpanel import load_policy_net
from .model import OUTPUT_KEYS, GraphRunner, SpireNet
from .proto import Frame, parse_frame, read_message
from .schema import (
    CardCol,
    Kind,
    PowerCol,
    PubCardMetaCol,
    PubCardRowExtraCol,
    PubCardRowExtraFlag,
    PubFoePassiveCol,
    PubFoePassiveFlag,
    PubMapNodeOddsCol,
    PubMapNodeOddsFlag,
    PubParentMenuCol,
    RelicCol,
    RelicFlag,
    Table,
)
from .tokenize import BatchShape, Ent, Sample, Tokenizer

TRUTH_FIX_DISABLE_ENVS: dict[str, str] = {
    "SPIREHOST_DISABLE_DISINTEGRATION_FIX": "1",
    "SPIREHOST_DISABLE_POISON_PHASE_FIX": "1",
    "SPIREHOST_DISABLE_ADROIT_BLOCK_FIX": "1",
    "SPIREHOST_DISABLE_BOWLER_HAT_ORDER_FIX": "1",
    "SPIREHOST_DISABLE_DUP_POTION_FIX": "1",
    "SPIREHOST_DISABLE_THORNS_TRUNC_FIX": "1",
    "SPIREHOST_DISABLE_WUPPY_FIX": "1",
    "SPIREHOST_DISABLE_DEFECT_ORBS_FIX": "1",
    "SPIRE_DISABLE_DARK_ORB_FIX": "1",
}


def load_frame_payloads(path: Path) -> list[bytes]:
    """Load raw frame payloads from a length-prefixed binary stream, ``.pkl``/``.pt`` container, or directory."""
    if path.is_dir():
        return [p.read_bytes() for p in sorted(path.glob("*.bin"))]
    suf = path.suffix.lower()
    if suf == ".pkl":
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if isinstance(obj, dict):
            obj = obj.get("frames", obj.get("payloads", list(obj.values())))
        return [bytes(x) for x in obj]
    if suf == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            obj = obj.get("frames", obj.get("payloads", []))
        return [bytes(x) for x in obj]
    out: list[bytes] = []
    with path.open("rb") as fh:
        while True:
            msg = read_message(fh)
            if msg is None:
                break
            out.append(bytes(msg))
    return out


def _shared_shape(s_off: Sample, tok_off: Tokenizer, s_on: Sample, tok_on: Tokenizer) -> BatchShape:
    sh_off = tok_off.shape_of([s_off])
    sh_on = tok_on.shape_of([s_on])
    return BatchShape(
        batch=1,
        tokens=max(sh_off.tokens, sh_on.tokens),
        actions=max(sh_off.actions, sh_on.actions),
        kids=max(sh_off.kids, sh_on.kids),
        vars=max(sh_off.vars, sh_on.vars),
        edges=max(sh_off.edges, sh_on.edges),
        rows=max(sh_off.rows, sh_on.rows),
    )


def _classify_truth_fix(f_off: Frame, f_on: Frame, disint_id: int, adroit_id: int) -> str | None:
    """Return the Calc truth-fix category if ``TURN`` or ``FOE`` differs between ``f_off`` and ``f_on``, else None."""
    turn_diff = (f_off.turn is not None and f_on.turn is not None and not np.array_equal(f_off.turn, f_on.turn))
    foe_diff = (f_off.foe is not None and f_on.foe is not None and not np.array_equal(f_off.foe, f_on.foe))
    if not turn_diff and not foe_diff:
        return None
    reasons: list[str] = []
    if disint_id > 0:
        pw = f_on.table(Table.POWERS)
        if pw.shape[0] and ((pw[:, PowerCol.POWER_ID] == disint_id) & (pw[:, PowerCol.AMOUNT] > 0)).any():
            reasons.append("disintegration")
    pfoe = f_on.pub_foe_passive
    if pfoe is not None and pfoe.shape[0]:
        fl = pfoe[:, PubFoePassiveCol.FLAGS]
        if ((fl & int(PubFoePassiveFlag.DIES_BEFORE_ENEMY_ACTS_NOW | PubFoePassiveFlag.DIES_AFTER_ENEMY_ACTS_NOW)) != 0).any():
            reasons.append("poison_doom_phase")
    if adroit_id > 0:
        cards = f_on.table(Table.CARDS)
        if cards.shape[0] and (cards[:, CardCol.ENCHANT_ID] == adroit_id).any():
            reasons.append("adroit_block")
    return "+".join(reasons) if reasons else "other_calc_fix"


def _max_finite_diff(a: torch.Tensor, b: torch.Tensor) -> tuple[float, bool]:
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if not torch.equal(fa, fb):
        return float("inf"), False
    if not fa.any():
        return 0.0, True
    d = float((a[fa] - b[fa]).abs().max().item())
    return d, bool(torch.equal(a[fa], b[fa]))


def _row_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    out = (x.unsqueeze(1) * weight.unsqueeze(0)).sum(-1)
    return out + bias if bias is not None else out


class _RowIndependentLinear(torch.nn.Module):
    """Exact row-independent FP32 linear layer eliminating BLAS sgemm row-index blocking noise (~1 ULP)."""

    def __init__(self, lin: torch.nn.Linear) -> None:
        super().__init__()
        self._lin = lin

    @property
    def weight(self) -> torch.Tensor:
        return self._lin.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self._lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _row_linear(x, self._lin.weight, self._lin.bias)


def _make_exact_project_entities(net: SpireNet) -> Any:
    def _proj(features: torch.Tensor, types: torch.Tensor, multi: torch.Tensor) -> torch.Tensor:
        w_full = net.in_proj.weight
        b_full = net.in_proj.bias
        if net.coop_screen is None:
            legacy = _row_linear(features, w_full, b_full)
            weight = w_full
        else:
            lw = net._legacy_input_width
            base = features[:, :lw].contiguous()
            weight = w_full[:, :lw].contiguous()
            legacy = _row_linear(base, weight, b_full)
            extra = _row_linear(features[:, lw:], w_full[:, lw:])
            features = base
        if net.multiseat_intent_missing is None:
            result = legacy
        else:
            weight = weight.index_copy(1, net._intent_missing_columns, net.multiseat_intent_missing)
            projected = _row_linear(features, weight, b_full)
            intent_like = types == int(Ent.INTENT)
            if net.forecast_in is not None:
                intent_like = intent_like | (types == int(Ent.FORECAST))
            result = torch.where((intent_like & multi).unsqueeze(-1), projected, legacy)
        return result if net.coop_screen is None else result + extra

    return _proj


def verify_pairs(
    orig_net: SpireNet,
    orig_tok: Tokenizer,
    mig_net: SpireNet,
    mig_tok: Tokenizer,
    payloads_off: Sequence[bytes],
    payloads_on: Sequence[bytes],
    *,
    device: str = "cpu",
    truth_fixes_off: bool = False,
    cuda_graph: bool = False,
) -> dict[str, Any]:
    """Run paired frame-by-frame zero-step verification and return a structured report."""
    assert len(payloads_off) == len(payloads_on), (
        f"frame count mismatch: off={len(payloads_off)} vs on={len(payloads_on)}"
    )
    assert not orig_tok.config.public_inputs_v2 and not orig_net.config.public_inputs_v2, \
        "orig checkpoint must have public_inputs_v2 = False"
    assert mig_tok.config.public_inputs_v2 and mig_net.config.public_inputs_v2, \
        "migrated checkpoint must have public_inputs_v2 = True"

    dev = torch.device(device)
    orig_net = orig_net.to(dev).eval()
    mig_net = mig_net.to(dev).eval()

    vocab = mig_tok.vocab
    disint_id = vocab["power"].index.get("DISINTEGRATION_POWER", -1) if "power" in vocab.categories else -1
    adroit_id = vocab["enchantment"].index.get("ADROIT", -1) if "enchantment" in vocab.categories else -1

    same_shape_max: dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
    same_shape_blas_max: dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
    natural_max: dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
    truth_fix_max: dict[str, float] = {k: 0.0 for k in OUTPUT_KEYS}
    truth_fix_counts: dict[str, int] = {}

    non_fix_frames = 0
    non_fix_exact_same_shape = 0
    non_fix_exact_blas = 0
    non_fix_exact_natural = 0
    cards_splits = 0
    actions_diffs = 0
    relic_status_diffs = 0

    coverage = {
        "pub_run_frames": 0,
        "pub_card_meta_role_1_history_course": 0,
        "pub_card_meta_role_2_stolen": 0,
        "pub_card_meta_role_3_nightmare": 0,
        "pub_card_meta_role_4_paels_tooth": 0,
        "pub_foe_passive_dmg_frames": 0,
        "pub_foe_stuck_arrows_frames": 0,
        "pub_foe_phase_flag_frames": 0,
        "pub_card_row_extra_returns_frames": 0,
        "pub_card_row_extra_mad_science_frames": 0,
        "pub_map_node_odds_frames": 0,
        "pub_map_node_blacklist_shop_frames": 0,
        "pub_parent_menu_frames": 0,
        "pub_parent_menu_reward_frames": 0,
        "pub_parent_menu_shop_frames": 0,
        "pub_parent_menu_rest_frames": 0,
        "relic_trigger_armed_frames": 0,
    }
    mig_samples: list[Sample] = []

    orig_in_proj_raw = orig_net.in_proj
    mig_in_proj_raw = mig_net.in_proj
    orig_in_proj_ex = _RowIndependentLinear(orig_in_proj_raw)
    mig_in_proj_ex = _RowIndependentLinear(mig_in_proj_raw)
    orig_proj_raw = orig_net._project_entities
    mig_proj_raw = mig_net._project_entities
    orig_proj_ex = _make_exact_project_entities(orig_net)
    mig_proj_ex = _make_exact_project_entities(mig_net)

    tm = mig_net.tactical_mech
    saved_dark_orb_fix = getattr(tm, "_dark_orb_fix", False) if tm is not None else False
    if truth_fixes_off and tm is not None:
        tm._dark_orb_fix = False

    try:
      with torch.inference_mode():
        for p_off, p_on in zip(payloads_off, payloads_on):
            f_off = parse_frame(p_off)
            f_on = parse_frame(p_on)
            assert f_on.pub_rows is not None, "frames-on entry lacks PublicInputsV2 trailers (Tables 21-24)"

            # Structural zero-split invariants
            if not np.array_equal(f_off.table(Table.CARDS), f_on.table(Table.CARDS)):
                cards_splits += 1
            if not np.array_equal(f_off.actions, f_on.actions):
                actions_diffs += 1
            r_off, r_on = f_off.table(Table.RELICS), f_on.table(Table.RELICS)
            if r_off.shape != r_on.shape or (
                r_off.shape[0] and not np.array_equal(r_off[:, RelicCol.STATUS], r_on[:, RelicCol.STATUS])
            ):
                relic_status_diffs += 1
            if r_on.shape[0] and ((r_on[:, RelicCol.FLAGS] & int(RelicFlag.TRIGGER_ARMED)) != 0).any():
                coverage["relic_trigger_armed_frames"] += 1

            # Channel coverage stats
            if f_on.pub_run is not None and f_on.pub_run.shape[0] > 0:
                coverage["pub_run_frames"] += 1
            if f_on.pub_card_meta is not None and f_on.pub_card_meta.shape[0] > 0:
                roles = set(f_on.pub_card_meta[:, PubCardMetaCol.ROLE].tolist())
                if 1 in roles:
                    coverage["pub_card_meta_role_1_history_course"] += 1
                if 2 in roles:
                    coverage["pub_card_meta_role_2_stolen"] += 1
                if 3 in roles:
                    coverage["pub_card_meta_role_3_nightmare"] += 1
                if 4 in roles:
                    coverage["pub_card_meta_role_4_paels_tooth"] += 1
            if f_on.pub_foe_passive is not None and f_on.pub_foe_passive.shape[0] > 0:
                pf = f_on.pub_foe_passive
                if ((pf[:, PubFoePassiveCol.END_TURN_PASSIVE_DMG] > 0) | (pf[:, PubFoePassiveCol.NEXT_TURN_START_DMG] > 0)).any():
                    coverage["pub_foe_passive_dmg_frames"] += 1
                if (pf[:, PubFoePassiveCol.STUCK_ARROWS] > 0).any():
                    coverage["pub_foe_stuck_arrows_frames"] += 1
                if ((pf[:, PubFoePassiveCol.FLAGS] & 0x78) != 0).any():
                    coverage["pub_foe_phase_flag_frames"] += 1
            if f_on.pub_card_row_extra is not None and f_on.pub_card_row_extra.shape[0] > 0:
                pce = f_on.pub_card_row_extra
                fl = pce[:, PubCardRowExtraCol.FLAGS]
                if ((fl & int(PubCardRowExtraFlag.HAS_RETURNS_NEXT_TURN)) != 0).any():
                    coverage["pub_card_row_extra_returns_frames"] += 1
                if ((fl & int(PubCardRowExtraFlag.IS_MAD_SCIENCE)) != 0).any():
                    coverage["pub_card_row_extra_mad_science_frames"] += 1
            if f_on.pub_map_node_odds is not None and f_on.pub_map_node_odds.shape[0] > 0:
                coverage["pub_map_node_odds_frames"] += 1
                if ((f_on.pub_map_node_odds[:, PubMapNodeOddsCol.FLAGS] & int(PubMapNodeOddsFlag.BLACKLIST_SHOP)) != 0).any():
                    coverage["pub_map_node_blacklist_shop_frames"] += 1
            if f_on.pub_parent_menu is not None and f_on.pub_parent_menu.shape[0] > 0:
                coverage["pub_parent_menu_frames"] += 1
                pk = f_on.pub_parent_menu[:, PubParentMenuCol.PARENT_KIND]
                if (pk == int(Kind.REWARD)).any():
                    coverage["pub_parent_menu_reward_frames"] += 1
                if (pk == int(Kind.SHOP)).any():
                    coverage["pub_parent_menu_shop_frames"] += 1
                if (pk == int(Kind.REST)).any():
                    coverage["pub_parent_menu_rest_frames"] += 1

            s_off = orig_tok.encode(f_off)
            s_on = mig_tok.encode(f_on)
            if cuda_graph and len(mig_samples) < 8:
                mig_samples.append(s_on)

            sh = _shared_shape(s_off, orig_tok, s_on, mig_tok)
            b_off_sh = {k: v.to(dev) for k, v in orig_tok.collate([s_off], shape=sh).items()}
            b_on_sh = {k: v.to(dev) for k, v in mig_tok.collate([s_on], shape=sh).items()}

            # 1. Standard BLAS forward (shared BatchShape + natural BatchShape)
            y_off_blas = orig_net(b_off_sh)
            y_on_blas = mig_net(b_on_sh)

            b_off_nat = {k: v.to(dev) for k, v in orig_tok.collate([s_off]).items()}
            b_on_nat = {k: v.to(dev) for k, v in mig_tok.collate([s_on]).items()}
            y_off_nat = orig_net(b_off_nat)
            y_on_nat = mig_net(b_on_nat)

            # 2. Row-independent in_proj forward (eliminates BLAS sgemm row-alignment 1-ULP noise -> exact 0.0!)
            orig_net.in_proj = orig_in_proj_ex  # type: ignore[assignment]
            mig_net.in_proj = mig_in_proj_ex  # type: ignore[assignment]
            orig_net._project_entities = orig_proj_ex  # type: ignore[method-assign]
            mig_net._project_entities = mig_proj_ex  # type: ignore[method-assign]
            try:
                y_off_sh = orig_net(b_off_sh)
                y_on_sh = mig_net(b_on_sh)
            finally:
                orig_net.in_proj = orig_in_proj_raw
                mig_net.in_proj = mig_in_proj_raw
                orig_net._project_entities = orig_proj_raw  # type: ignore[method-assign]
                mig_net._project_entities = mig_proj_raw  # type: ignore[method-assign]

            fix_cat = _classify_truth_fix(f_off, f_on, disint_id, adroit_id)
            if fix_cat is None and not truth_fixes_off and tm is not None and tm._dark_orb_fix:
                if any(_max_finite_diff(y_off_sh[k], y_on_sh[k])[0] > 0.0 for k in OUTPUT_KEYS):
                    tm._dark_orb_fix = False
                    orig_net.in_proj = orig_in_proj_ex  # type: ignore[assignment]
                    mig_net.in_proj = mig_in_proj_ex  # type: ignore[assignment]
                    orig_net._project_entities = orig_proj_ex  # type: ignore[method-assign]
                    mig_net._project_entities = mig_proj_ex  # type: ignore[method-assign]
                    try:
                        y_on_nodark = mig_net(b_on_sh)
                    finally:
                        tm._dark_orb_fix = True
                        orig_net.in_proj = orig_in_proj_raw
                        mig_net.in_proj = mig_in_proj_raw
                        orig_net._project_entities = orig_proj_raw  # type: ignore[method-assign]
                        mig_net._project_entities = mig_proj_raw  # type: ignore[method-assign]
                    if all(_max_finite_diff(y_off_sh[k], y_on_nodark[k])[0] == 0.0 for k in OUTPUT_KEYS):
                        fix_cat = "dark_orb_tactical_mech"
            if fix_cat is not None:
                truth_fix_counts[fix_cat] = truth_fix_counts.get(fix_cat, 0) + 1
                for k in OUTPUT_KEYS:
                    d, _ = _max_finite_diff(y_off_sh[k], y_on_sh[k])
                    truth_fix_max[k] = max(truth_fix_max[k], d)
            else:
                non_fix_frames += 1
                all_ex_sh = True
                all_ex_blas = True
                all_ex_nat = True
                for k in OUTPUT_KEYS:
                    d_sh, ex_sh = _max_finite_diff(y_off_sh[k], y_on_sh[k])
                    d_bl, ex_bl = _max_finite_diff(y_off_blas[k], y_on_blas[k])
                    d_nat, ex_nat = _max_finite_diff(y_off_nat[k], y_on_nat[k])
                    same_shape_max[k] = max(same_shape_max[k], d_sh)
                    same_shape_blas_max[k] = max(same_shape_blas_max[k], d_bl)
                    natural_max[k] = max(natural_max[k], d_nat)
                    all_ex_sh &= ex_sh
                    all_ex_blas &= ex_bl
                    all_ex_nat &= ex_nat
                non_fix_exact_same_shape += int(all_ex_sh)
                non_fix_exact_blas += int(all_ex_blas)
                non_fix_exact_natural += int(all_ex_nat)
    finally:
        if tm is not None:
            tm._dark_orb_fix = saved_dark_orb_fix

    graph_report: dict[str, Any] | None = None
    if cuda_graph and mig_samples:
        assert dev.type == "cuda" and torch.cuda.is_available(), "--cuda-graph requires --device cuda"
        runner = GraphRunner(mig_net, mig_tok, dtype=torch.bfloat16)
        out_g = runner(mig_samples)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            out_e = mig_net({k: v.to(dev) for k, v in mig_tok.collate(mig_samples, shape=runner.shape_for(mig_samples)).items()})
        g_diffs: dict[str, float] = {}
        for k in OUTPUT_KEYS:
            d, _ = _max_finite_diff(out_g[k], out_e[k][: len(mig_samples)])
            g_diffs[k] = d
        graph_report = {"n_samples": len(mig_samples), "max_abs_diff_vs_eager_bf16": g_diffs}

    truth_fix_total = sum(truth_fix_counts.values())
    passed = (
        cards_splits == 0
        and actions_diffs == 0
        and relic_status_diffs == 0
        and all(v == 0.0 for v in same_shape_max.values())
        and all(v <= 5e-6 for v in same_shape_blas_max.values())
        and all(v <= 5e-6 for v in natural_max.values())
        and (not truth_fixes_off or truth_fix_total == 0)
    )
    return {
        "total_frames": len(payloads_off),
        "non_correction_frames": non_fix_frames,
        "truth_fix_frames": truth_fix_total,
        "truth_fix_breakdown": dict(sorted(truth_fix_counts.items())),
        "structural_checks": {
            "cards_row_splits": cards_splits,
            "actions_diffs": actions_diffs,
            "relic_status_diffs": relic_status_diffs,
        },
        "non_correction_same_shape": {
            "exact_match_frames": non_fix_exact_same_shape,
            "max_abs_diff": same_shape_max,
        },
        "non_correction_same_shape_blas": {
            "exact_match_frames": non_fix_exact_blas,
            "max_abs_diff": same_shape_blas_max,
        },
        "non_correction_natural_shape": {
            "exact_match_frames": non_fix_exact_natural,
            "max_abs_diff": natural_max,
        },
        "truth_fix_same_shape_max_abs_diff": truth_fix_max,
        "channel_coverage": coverage,
        "cuda_graph": graph_report,
        "passed": passed,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify exact zero-step equivalence for Public Inputs v2 migration.")
    ap.add_argument("--orig-ckpt", type=Path, required=True)
    ap.add_argument("--migrated-ckpt", type=Path, required=True)
    ap.add_argument("--frames-off", type=Path, required=True)
    ap.add_argument("--frames-on", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--catalog", type=Path, default=None)
    ap.add_argument("--weights", choices=("ema", "online"), default="ema")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--truth-fixes-off", action="store_true",
                    help="Fail if ANY frame shows a Calc truth-fix diff (use when host truth fixes are disabled).")
    ap.add_argument("--cuda-graph", action="store_true",
                    help="Also verify GraphRunner CUDA-graph capture & replay on --migrated-ckpt.")
    ap.add_argument("--allow-nonzero", action="store_true",
                    help="Exit 0 even if max_abs_diff > 0 (diagnostic mode).")
    args = ap.parse_args(argv)
    if args.truth_fixes_off:
        os.environ.update(TRUTH_FIX_DISABLE_ENVS)

    w_sel: Literal["ema", "online"] = args.weights
    orig_net, orig_tok, _, _ = load_policy_net(
        args.orig_ckpt, device=args.device, weights=w_sel, vocab_path=args.vocab, catalog_path=args.catalog
    )
    mig_net, mig_tok, _, _ = load_policy_net(
        args.migrated_ckpt, device=args.device, weights=w_sel, vocab_path=args.vocab, catalog_path=args.catalog
    )
    payloads_off = load_frame_payloads(args.frames_off)
    payloads_on = load_frame_payloads(args.frames_on)
    report = verify_pairs(
        orig_net, orig_tok, mig_net, mig_tok, payloads_off, payloads_on,
        device=args.device, truth_fixes_off=args.truth_fixes_off, cuda_graph=args.cuda_graph,
    )
    print(json.dumps(report, indent=2))
    return 0 if (report["passed"] or args.allow_nonzero) else 1


if __name__ == "__main__":
    raise SystemExit(main())
