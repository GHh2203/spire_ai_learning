"""Strict one-time lossless migration adding zero-gated ``ClassMech`` (``model.class_mech = True``).

All existing model weights, EMA weights, Adam steps/moments and RNG states stay exact bit-for-bit;
the 12 new ``class_mech.*`` parameters start with deterministic init and zero gates (0.0 forward delta)
and zero Adam moments (step 0).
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
    "class_mech.var_val_emb.weight",
    "class_mech.var_in.weight",
    "class_mech.creature_in.weight",
    "class_mech.card_in.weight",
    "class_mech.potion_in.weight",
    "class_mech.arrow_emb.weight",
    "class_mech.melody_emb.weight",
    "class_mech.global_in.weight",
    "class_mech.global_post.weight",
)


def migrate_class_mech_weights(state: Mapping[str, Tensor], net: SpireNet) -> dict[str, Tensor]:
    """Copy every pre-class_mech weight bit-for-bit and append direct zero-init ``class_mech.*``."""
    assert net.config.class_mech and net.class_mech is not None, "target net must have model.class_mech = True"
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
    for zk in (
        "class_mech.var_in.weight",
        "class_mech.creature_in.weight",
        "class_mech.card_in.weight",
        "class_mech.potion_in.weight",
        "class_mech.global_in.weight",
        "class_mech.global_post.weight",
    ):
        assert torch.count_nonzero(out[zk]) == 0, zk
    return {k: out[k] for k in expected}


def migrate_class_mech_optimizer(
    saved: dict[str, Any], net: SpireNet, optimizer: torch.optim.Optimizer
) -> dict[str, Any]:
    """Preserve every old Adam step & moment across decay/no-decay groups; zero moments & step 0 for ADDED."""
    assert net.class_mech is not None, "ClassMech optimizer migration requires model.class_mech = True"
    assert not optimizer.state, "ClassMech migration must precede optimizer updates"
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
    """Migrate a full ``spire.train`` checkpoint on CPU to ``model.class_mech = True``."""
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
    assert not before.class_mech, "source checkpoint already has class_mech = True"
    after = replace(before, class_mech=True)
    vocab_src = str(vocab_path) if vocab_path is not None else extra["vocab"]
    catalog_src = str(catalog_path) if catalog_path is not None else extra["catalog"]
    vocab = Vocab(make_synthetic_vocab()) if vocab_src == "synthetic" else Vocab.load(vocab_src)
    assert vocab.hash == extra["vocab_hash"], "source vocabulary hash mismatch"
    catalog = load_catalog(catalog_src, vocab)
    assert (0 if catalog is None else catalog.hash) == extra["catalog_hash"], "source catalog hash mismatch"
    tok = Tokenizer(vocab, build(TokenizerConfig, extra["tokenizer"]))
    net = SpireNet(tok.layout, after, catalog).eval()
    migrated = {k: migrate_class_mech_weights(ck[k], net) for k in ("model", "ema")}
    opt = torch.optim.AdamW(_param_groups(net, float(ck["config"]["weight_decay"])))
    optimizer = migrate_class_mech_optimizer(ck["optimizer"], net, opt)
    opt.load_state_dict(optimizer)
    extra["model_config"] = model_config_dict(after)
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({**ck, **migrated, "optimizer": optimizer, "extra": extra}, dst)
    return {
        "source": str(src),
        "output": str(dst),
        "class_mech": True,
        "added_params": sum(net.state_dict()[k].numel() for k in ADDED),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Migrate a checkpoint to model.class_mech = True (zero-gated lossless)")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--catalog", type=Path, default=None)
    a = ap.parse_args(argv)
    info = migrate_checkpoint(a.checkpoint, a.output, vocab_path=a.vocab, catalog_path=a.catalog)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
