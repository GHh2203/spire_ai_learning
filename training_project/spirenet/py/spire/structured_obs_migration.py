"""Strict one-time lossless migration adding zero-init Structured Obs (``tokenizer.structured_obs = True``,
``model.structured_obs = True``).

All existing online weights, EMA weights, AdamW steps/moments, counters, and RNG states stay bit-for-bit
exact; the new ``structured_obs.*`` parameters start with deterministic init and exact zero output
projections (0.0 forward diff on any frame at Step 0, 1.0x Step-1 gradients) and fresh zero Adam moments
(step 0). Works identically for both 4M (no Mech) and 19M (with RelicMech / ClassMech / TacticalMech)
checkpoints, as well as checkpoints with or without forecast, calc, route_summary, critic, HL-Gauss, or plans.

Usage::

    python -B -m spire.structured_obs_migration --src <in.pt> --dst <out.pt> --vocab <vocab.json> --catalog <catalog.json>
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

from .model import ModelConfig, SpireNet, model_config_dict

PREFIX = "structured_obs."


def structured_obs_added_keys(net: SpireNet) -> tuple[str, ...]:
    """Ordered ``structured_obs.*`` parameter keys of ``net``."""
    assert net.config.structured_obs and net.structured_obs is not None, \
        "target net must have model.structured_obs = True"
    return tuple(k for k in net.state_dict() if k.startswith(PREFIX))


def migrate_structured_obs_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-structured_obs weight bit-for-bit and append deterministic zero-init ``structured_obs.*``."""
    assert net.config.structured_obs and net.structured_obs is not None, \
        "structured_obs migration requires model.structured_obs = True"
    expected = net.state_dict()
    added = set(structured_obs_added_keys(net))
    assert added, "structured_obs module has no parameters"
    assert set(state) == set(expected) - added, (
        f"source keys mismatch: missing={sorted((set(expected) - added) - set(state))[:5]}, "
        f"extra={sorted(set(state) - (set(expected) - added))[:5]}"
    )
    out: dict[str, Tensor] = {}
    for k, v in state.items():
        assert v.shape == expected[k].shape and v.dtype == expected[k].dtype, (k, v.shape, expected[k].shape)
        out[k] = v.detach().clone()
    for k in expected:
        if k in added:
            out[k] = expected[k].detach().cpu().clone()
    for rel_name in net.structured_obs.zero_init_param_names:
        zk = PREFIX + rel_name
        assert zk in out and torch.count_nonzero(out[zk]) == 0, zk
    return {k: out[k] for k in expected}


def migrate_structured_obs_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old AdamW step & moment across all parameter groups; zero moments & step 0 for ``structured_obs.*``."""
    assert net.config.structured_obs and net.structured_obs is not None, \
        "structured_obs optimizer migration requires model.structured_obs = True"
    assert not optimizer.state, "structured_obs migration must precede optimizer updates"
    added_names = set(structured_obs_added_keys(net))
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
            if nm in added_names:
                added.append((after_id, param, amsgrad))
            else:
                existing.append((after_id, nm, param, amsgrad))
        assert len(old["params"]) == len(existing), (
            f"existing param count changed: old={len(old['params'])} existing={len(existing)}"
        )
        for before_id, target in zip(old["params"], existing):
            assert before_id not in remap, "duplicate optimizer parameter ID"
            remap[before_id] = target
        groups.append({**old, "params": new["params"]})
    assert len(added) == len(added_names), f"expected {len(added_names)} added params, found {len(added)}"
    assert set(saved["state"]) <= set(remap), "optimizer state references an unknown parameter"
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
    src: Path, dst: Path, *, vocab_path: Path | None = None, catalog_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Migrate a full ``spire.train`` checkpoint on CPU to ``structured_obs = True`` (exact 0.0 forward diff)."""
    from .evalpanel import load_catalog
    from .learner import _param_groups
    from .tokenize import Tokenizer, TokenizerConfig
    from .train import build
    from .vocab import Vocab, make_synthetic_vocab

    assert overwrite or not dst.exists(), f"{dst} already exists; migration never overwrites without --overwrite"
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert ck["format"] == 1
    extra = dict(ck["extra"])
    before_m = build(ModelConfig, extra["model_config"])
    before_t = build(TokenizerConfig, extra["tokenizer"])
    assert not before_m.structured_obs, "source checkpoint already has model.structured_obs = True"
    after_m = replace(before_m, structured_obs=True)
    after_t = replace(before_t, structured_obs=True)
    vocab = Vocab.load(vocab_path) if vocab_path is not None else Vocab(make_synthetic_vocab())
    catalog = load_catalog(str(catalog_path) if catalog_path is not None else extra["catalog"], vocab)
    tok = Tokenizer(vocab, after_t, native=False)
    net = SpireNet(tok.layout, after_m, catalog)
    migrated = {k: migrate_structured_obs_weights(ck[k], net) for k in ("model", "ema") if k in ck and ck[k] is not None}
    out = {**ck, **migrated}
    if ck.get("optimizer") is not None:
        if after_m.critic is not None:
            from .critic import optimizer_groups
            crit_lr = float(ck["config"].get("critic", {}).get("lr", 3e-4))
            pg = optimizer_groups(net, float(ck["config"]["weight_decay"]), crit_lr)
        else:
            plan_lr_mult = float(ck["config"].get("plans", {}).get("plan_lr_mult", 1.0)) if after_m.plan_slots > 0 else 1.0
            pg = _param_groups(net, float(ck["config"]["weight_decay"]), plan_lr_mult)
        opt = torch.optim.AdamW(pg)
        out["optimizer"] = migrate_structured_obs_optimizer(ck["optimizer"], net, opt)
    extra["model_config"] = model_config_dict(after_m)
    extra["tokenizer"] = json.loads(json.dumps(asdict(after_t)))
    out["extra"] = extra
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out, tmp)
    os.replace(tmp, dst)
    added = structured_obs_added_keys(net)
    return {
        "src": str(src),
        "dst": str(dst),
        "version": int(ck["counters"]["version"]),
        "samples_seen": int(ck["counters"]["samples_seen"]),
        "structured_obs": True,
        "added_params": len(added),
        "added_numel": sum(int(net.state_dict()[k].numel()) for k in added),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate a checkpoint to structured_obs = True (0.0 forward diff).")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    print(json.dumps(migrate_checkpoint(args.src, args.dst, vocab_path=args.vocab, catalog_path=args.catalog,
                                        overwrite=args.overwrite), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
