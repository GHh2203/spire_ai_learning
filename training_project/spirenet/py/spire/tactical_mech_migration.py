"""Strict one-time lossless migration adding direct zero-init ``TacticalMech`` (``model.tactical_mech = True``).

All existing model weights, EMA weights, Adam steps/moments and RNG states stay exact bit-for-bit;
the 7 new ``tactical_mech.*`` parameters start with deterministic init and exact zero output
projections (0.0 forward delta, 1.0x Step-1 gradients) and zero Adam moments (step 0).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .model import ModelConfig, SpireNet, model_config_dict

ADDED = (
    "tactical_mech.pw_amt_emb.weight",
    "tactical_mech.power_in.weight",
    "tactical_mech.forecast_fix_in.weight",
    "tactical_mech.map_dp_in.weight",
    "tactical_mech.option_in.weight",
    "tactical_mech.global_in.weight",
    "tactical_mech.global_post.weight",
)


def migrate_tactical_mech_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-tactical_mech weight bit-for-bit and append direct zero-init ``tactical_mech.*``."""
    assert net.config.tactical_mech and net.tactical_mech is not None, "target net must have model.tactical_mech = True"
    expected = net.state_dict()
    assert set(state) == set(expected) - set(ADDED), (
        f"source keys mismatch: missing={sorted((set(expected) - set(ADDED)) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - set(ADDED)))[:5]}"
    )
    out: dict[str, Tensor] = {}
    for k, v in state.items():
        assert v.shape == expected[k].shape and v.dtype == expected[k].dtype, (k, v.shape, expected[k].shape)
        out[k] = v.detach().clone()
    for k in ADDED:
        out[k] = expected[k].detach().cpu().clone()
    for zk in ADDED[1:]:
        assert torch.count_nonzero(out[zk]) == 0, zk
    return {k: out[k] for k in expected}


def migrate_tactical_mech_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old Adam step & moment across decay/no-decay groups; zero moments & step 0 for ADDED."""
    assert net.tactical_mech is not None, "TacticalMech optimizer migration requires model.tactical_mech = True"
    assert not optimizer.state, "TacticalMech migration must precede optimizer updates"
    names = {id(p): name for name, p in net.named_parameters()}
    current = optimizer.state_dict()
    assert len(saved["param_groups"]) == len(current["param_groups"]), "migration cannot change optimizer groups"
    remap: dict[int, tuple[int, str, torch.nn.Parameter, bool]] = {}
    added: list[tuple[int, torch.nn.Parameter, bool]] = []
    groups = []
    for old, new, live in zip(saved["param_groups"], current["param_groups"], optimizer.param_groups):
        existing = []
        amsgrad = bool(old["amsgrad"])
        for after_id, param in zip(new["params"], live["params"]):
            nm = names[id(param)]
            if nm in ADDED:
                added.append((after_id, param, amsgrad))
            else:
                existing.append((after_id, nm, param, amsgrad))
        assert len(old["params"]) == len(existing), (
            f"existing param count changed: old={len(old['params'])} existing={len(existing)}"
        )
        for before_id, target in zip(old["params"], existing):
            assert before_id not in remap
            remap[before_id] = target
        groups.append({**old, "params": new["params"]})
    assert len(added) == len(ADDED), f"expected {len(ADDED)} added params, found {len(added)}"
    state: dict[int, dict[str, Tensor]] = {}
    step_ref: Tensor | None = None
    for before_id, entry in saved["state"].items():
        after_id, nm, param, _ = remap[before_id]
        for k, v in entry.items():
            assert k == "step" or v.shape == param.shape, f"{nm}.{k}: Adam state shape mismatch"
        state[after_id] = {k: v.detach().clone() for k, v in entry.items()}
        step_ref = entry["step"]
    if step_ref is not None:
        for new_id, new_param, new_amsgrad in added:
            keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq") if new_amsgrad else ("exp_avg", "exp_avg_sq")
            state[new_id] = {
                "step": torch.zeros_like(step_ref),
                **{k: torch.zeros(new_param.shape, dtype=new_param.dtype) for k in keys},
            }
    return {"state": state, "param_groups": groups}


def migrate_checkpoint(
    src: Path, dst: Path, *, vocab_path: Path | None = None, catalog_path: Path | None = None
) -> dict[str, Any]:
    """Migrate a full ``spire.train`` checkpoint on CPU to ``model.tactical_mech = True``."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert not dst.exists(), f"{dst} already exists; migration never overwrites a checkpoint"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before = build(ModelConfig, extra["model_config"])
    assert not before.tactical_mech, "source checkpoint already has tactical_mech = True"
    after = replace(before, tactical_mech=True)
    vocab = Vocab.load(vocab_path) if vocab_path is not None else make_synthetic_vocab()
    catalog = load_catalog(catalog_path, vocab)
    tok = Tokenizer(vocab, build(TokenizerConfig, extra["tokenizer"]))
    net = SpireNet(tok.layout, after, catalog)
    migrated = {k: migrate_tactical_mech_weights(ck[k], net) for k in ("model", "ema")}
    opt = torch.optim.AdamW(_param_groups(net, float(ck["config"]["weight_decay"])))
    optimizer = migrate_tactical_mech_optimizer(ck["optimizer"], net, opt)
    extra["model_config"] = model_config_dict(after)
    out = {**ck, **migrated, "optimizer": optimizer, "extra": extra}
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    return {
        "src": str(src),
        "dst": str(dst),
        "version": int(ck["counters"]["version"]),
        "samples_seen": int(ck["counters"]["samples_seen"]),
        "tactical_mech": True,
        "added_params": len(ADDED),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate a checkpoint to model.tactical_mech = True (0.0 forward diff).")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    args = ap.parse_args(argv)
    print(json.dumps(migrate_checkpoint(args.src, args.dst, vocab_path=args.vocab, catalog_path=args.catalog), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
