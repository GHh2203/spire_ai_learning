"""Lossless checkpoint migration across append-only vocab / catalog updates with identical ``TokenLayout``.

When a game patch appends new vocabulary entries while preserving every existing ID and without crossing any
64-row embedding alignment boundary (``embedding_rows = ceil((len + 128) / 64) * 64``), ``TokenLayout`` and
every ``StaticPrior`` MLP input width stay bit-for-bit identical. Model weights, EMA weights, and AdamW
moments (when present) require zero resizing; only the checkpoint ``extra`` metadata (``vocab``, ``catalog``,
``vocab_hash``, ``catalog_hash``, ``vocab_version``, ``game_version``, ``vocab_migration_from``) is updated
after verifying all layout, ID, and ``strict=True`` state-dict invariants.

Supports both full training checkpoints (``model`` + ``ema`` + ``optimizer``) and slim inference-only EMA
checkpoints (``ema`` only, as produced by ``py/scripts/slim_checkpoint.py``).
"""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Mapping

import numpy as np
import torch
from torch import Tensor

from .model import ModelConfig, SpireNet, model_config_dict
from .removal import load_rule
from .tokenize import STATIC_CATEGORIES, TokenLayout, Tokenizer, TokenizerConfig
from .vocab import DEFAULT_FEATURES, Catalog, Vocab


def _hex32(h: int) -> str:
    return f"0x{int(h) & 0xFFFFFFFF:08X}"


def _basename(p: str) -> str:
    return PureWindowsPath(p).name if "\\" in p else PurePosixPath(p).name


def _is_bare_name(p: Any) -> bool:
    return isinstance(p, str) and bool(p) and "/" not in p and "\\" not in p


def assert_append_only_vocab(old_vocab: Vocab, new_vocab: Vocab) -> dict[str, dict[str, list[str]]]:
    """Assert ``new_vocab`` is strictly append-only relative to ``old_vocab`` within 64-row boundaries.

    Returns ``{"added": {cat: [...]}, "newly_retired": {cat: [...]}}`` for categories that changed.
    Raises ``ValueError`` with an explicit diagnostic on any violation.
    """
    old_cats = set(old_vocab.categories)
    new_cats = set(new_vocab.categories)
    if old_cats != new_cats:
        missing = sorted(old_cats - new_cats)
        extra = sorted(new_cats - old_cats)
        raise ValueError(f"vocab category sets differ: missing={missing}, extra={extra}")

    added: dict[str, list[str]] = {}
    newly_retired: dict[str, list[str]] = {}
    for cat in sorted(old_cats):
        oc = old_vocab[cat]
        nc = new_vocab[cat]
        if len(nc.entries) < len(oc.entries):
            raise ValueError(
                f"vocab category {cat!r} shrank: {len(oc.entries)} -> {len(nc.entries)} (append-only violated)"
            )
        for idx, old_name in enumerate(oc.entries):
            new_name = nc.entries[idx]
            if new_name != old_name:
                raise ValueError(
                    f"vocab category {cat!r} ID {idx} changed: {old_name!r} -> {new_name!r} (append-only violated)"
                )
        if oc.embedding_rows != nc.embedding_rows:
            raise ValueError(
                f"vocab category {cat!r} crossed a 64-row padding boundary: "
                f"entries {len(oc.entries)} -> {len(nc.entries)}, "
                f"embedding_rows {oc.embedding_rows} -> {nc.embedding_rows}"
            )
        if len(nc.entries) > len(oc.entries):
            added[cat] = list(nc.entries[len(oc.entries) :])
        ret_diff = sorted(nc.retired - oc.retired)
        if ret_diff:
            newly_retired[cat] = ret_diff

    return {"added": added, "newly_retired": newly_retired}


def assert_same_token_layout(old_layout: TokenLayout, new_layout: TokenLayout) -> None:
    """Assert exact ``TokenLayout`` equivalence across all embedding regions, offsets, and widths."""
    if old_layout.regions != new_layout.regions:
        diffs = {
            k: (old_layout.regions.get(k), new_layout.regions.get(k))
            for k in sorted(set(old_layout.regions) | set(new_layout.regions))
            if old_layout.regions.get(k) != new_layout.regions.get(k)
        }
        raise ValueError(f"TokenLayout.regions mismatch (64-row boundary crossed?): {diffs}")

    if old_layout.static != new_layout.static:
        diffs = {
            k: (old_layout.static.get(k), new_layout.static.get(k))
            for k in sorted(set(old_layout.static) | set(new_layout.static))
            if old_layout.static.get(k) != new_layout.static.get(k)
        }
        raise ValueError(f"TokenLayout.static mismatch: {diffs}")

    for attr in (
        "n_learned",
        "n_rows",
        "n_wide",
        "character_rows",
        "n_types",
        "width",
        "forecast_cols",
        "calc_cols",
        "ahead_cols",
        "num_columns",
    ):
        vo, vn = getattr(old_layout, attr), getattr(new_layout, attr)
        if vo != vn:
            raise ValueError(f"TokenLayout.{attr} mismatch: old={vo!r} != new={vn!r}")

    for attr in ("opt_key_off", "opt_key_rows", "ref_off", "ref_rows", "creature_off", "creature_rows"):
        vo, vn = getattr(old_layout, attr), getattr(new_layout, attr)
        if not np.array_equal(vo, vn):
            raise ValueError(f"TokenLayout.{attr} mismatch: old={vo.tolist()} != new={vn.tolist()}")


def assert_same_static_prior_dims(old_vocab: Vocab, new_vocab: Vocab) -> None:
    """Assert every ``StaticPrior`` MLP input width (``DEFAULT_FEATURES`` one-hot / multi-hot sizes) is unchanged."""
    for cat in STATIC_CATEGORIES:
        for spec in DEFAULT_FEATURES.get(cat, ()):
            if spec.kind in ("id", "multi") and spec.cat is not None:
                osize = old_vocab.size(spec.cat)
                nsize = new_vocab.size(spec.cat)
                if osize != nsize:
                    raise ValueError(
                        f"StaticPrior input width changed for {cat}.{spec.name} (category {spec.cat!r}): "
                        f"{osize} -> {nsize}"
                    )


def _verify_state_dict(state: Mapping[str, Tensor], net: SpireNet, label: str) -> None:
    expected = net.state_dict()
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))[:8]
        extra = sorted(set(state) - set(expected))[:8]
        raise ValueError(f"{label} state_dict keys mismatch: missing={missing}, extra={extra}")
    for k, exp in expected.items():
        got = state[k]
        if got.shape != exp.shape or got.dtype != exp.dtype:
            raise ValueError(
                f"{label}[{k!r}] mismatch: got shape={tuple(got.shape)} dtype={got.dtype}, "
                f"expected shape={tuple(exp.shape)} dtype={exp.dtype}"
            )
    net.load_state_dict(state, strict=True)


def _verify_optimizer_state(opt_state: Mapping[str, Any], net: SpireNet, ck_config: Mapping[str, Any]) -> None:
    from . import critic as critic_mod
    from .learner import _param_groups

    wd = float(ck_config["weight_decay"])
    if net.config.critic is not None:
        crit_cfg = ck_config.get("critic")
        if not isinstance(crit_cfg, Mapping):
            raise ValueError("checkpoint has model.critic but config.critic is missing")
        groups = critic_mod.optimizer_groups(net, wd, float(crit_cfg["lr"]))
    else:
        groups = _param_groups(net, wd)
    opt = torch.optim.AdamW(groups)
    opt.load_state_dict(dict(opt_state))
    for p, entry in opt.state.items():
        for k, v in entry.items():
            if k != "step" and isinstance(v, Tensor) and v.shape != p.shape:
                raise ValueError(f"optimizer state.{k} shape mismatch: {tuple(v.shape)} != {tuple(p.shape)}")


def migrate_checkpoint_vocab(
    src: Path,
    dst: Path,
    *,
    old_vocab_path: Path,
    new_vocab_path: Path,
    new_catalog_path: Path | None = None,
    old_catalog_path: Path | None = None,
    removal_ratings_path: Path | None = None,
    basename_paths: bool | None = None,
) -> dict[str, Any]:
    """Migrate a full or slim ``spire.train`` checkpoint to a same-layout append-only vocab / catalog on CPU."""
    from .train import build

    src = Path(src)
    dst = Path(dst)
    if dst.exists():
        raise FileExistsError(f"{dst} already exists; migration never overwrites a checkpoint")

    ck = torch.load(src, map_location="cpu", weights_only=True)
    if ck.get("format") != 1:
        raise ValueError(f"{src}: unsupported checkpoint format {ck.get('format')!r}")
    if "extra" not in ck or not isinstance(ck["extra"], Mapping):
        raise ValueError(f"{src}: missing checkpoint 'extra' metadata")

    extra = dict(ck["extra"])
    old_vocab = Vocab.load(old_vocab_path)
    if old_vocab.hash != extra["vocab_hash"]:
        raise ValueError(
            f"--old-vocab hash {_hex32(old_vocab.hash)} != checkpoint vocab_hash {_hex32(extra['vocab_hash'])}"
        )
    if old_catalog_path is not None:
        old_catalog = Catalog.load(old_catalog_path, old_vocab)
        if old_catalog.hash != extra["catalog_hash"]:
            raise ValueError(
                f"--old-catalog hash {_hex32(old_catalog.hash)} != checkpoint catalog_hash {_hex32(extra['catalog_hash'])}"
            )

    new_vocab = Vocab.load(new_vocab_path)
    if new_catalog_path is not None:
        new_catalog: Catalog | None = Catalog.load(new_catalog_path, new_vocab)
    elif extra.get("catalog") == "none" and int(extra.get("catalog_hash", 0)) == 0:
        new_catalog = None
    else:
        raise ValueError("--new-catalog is required unless the source checkpoint has catalog='none'")

    # 1. Strict append-only and 64-row padding boundary invariant
    diff = assert_append_only_vocab(old_vocab, new_vocab)

    # 2. Exact TokenLayout equivalence under the checkpoint's TokenizerConfig
    tok_cfg_raw = dict(extra["tokenizer"])
    tok_cfg = build(TokenizerConfig, tok_cfg_raw)
    old_layout = Tokenizer(old_vocab, tok_cfg, native=False).layout
    new_layout = Tokenizer(new_vocab, tok_cfg, native=False).layout
    assert_same_token_layout(old_layout, new_layout)

    # 3. Exact StaticPrior MLP input width equivalence when catalog is present
    if new_catalog is not None:
        assert_same_static_prior_dims(old_vocab, new_vocab)

    slim = "model" not in ck
    use_basename = (_is_bare_name(extra.get("vocab")) or slim) if basename_paths is None else basename_paths

    # 4. Optional removal-ratings validation and path update
    if removal_ratings_path is not None:
        if not tok_cfg.removal_rule:
            raise ValueError("--removal-ratings passed, but checkpoint tokenizer.removal_rule is False")
        load_rule(new_vocab, removal_ratings_path)
        tok_cfg_raw["removal_ratings"] = _basename(str(removal_ratings_path)) if use_basename else str(removal_ratings_path)

    # 5. Verify strict weight and optimizer compatibility on new_layout / new_catalog (zero tensor edits)
    model_cfg = build(ModelConfig, extra["model_config"])
    net = SpireNet(new_layout, model_cfg, new_catalog).eval()
    if "ema" not in ck:
        raise ValueError(f"{src}: checkpoint has no 'ema' state_dict")
    _verify_state_dict(ck["ema"], net, "ema")
    if "model" in ck:
        _verify_state_dict(ck["model"], net, "model")
    if "optimizer" in ck:
        _verify_optimizer_state(ck["optimizer"], net, ck["config"])

    # 6. Update metadata dynamically from new_vocab and new_catalog
    new_cat_hash = 0 if new_catalog is None else int(new_catalog.hash)
    migration_from: dict[str, Any] = {
        "from_vocab": extra.get("vocab"),
        "from_catalog": extra.get("catalog"),
        "from_vocab_hash": int(extra["vocab_hash"]),
        "from_catalog_hash": int(extra["catalog_hash"]),
        "from_vocab_version": int(old_vocab.vocab_version),
        "from_game_version": old_vocab.game_version,
        "to_vocab_hash": int(new_vocab.hash),
        "to_catalog_hash": new_cat_hash,
        "to_vocab_version": int(new_vocab.vocab_version),
        "to_game_version": new_vocab.game_version,
        "added": diff["added"],
        "newly_retired": diff["newly_retired"],
    }
    extra["vocab_migration_from"] = migration_from
    extra["vocab"] = _basename(str(new_vocab_path)) if use_basename else str(new_vocab_path)
    extra["catalog"] = (
        "none"
        if new_catalog is None
        else (_basename(str(new_catalog_path)) if use_basename else str(new_catalog_path))
    )
    extra["vocab_hash"] = int(new_vocab.hash)
    extra["catalog_hash"] = new_cat_hash
    extra["vocab_version"] = int(new_vocab.vocab_version)
    extra["game_version"] = new_vocab.game_version
    extra["tokenizer"] = tok_cfg_raw
    extra["model_config"] = model_config_dict(model_cfg)

    out_ck = {**ck, "extra": extra}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(out_ck, tmp)
    os.replace(tmp, dst)

    return {
        "in": str(src),
        "out": str(dst),
        "slim": slim,
        "from_game_version": old_vocab.game_version,
        "to_game_version": new_vocab.game_version,
        "from_vocab_version": int(old_vocab.vocab_version),
        "to_vocab_version": int(new_vocab.vocab_version),
        "from_vocab_hash": _hex32(old_vocab.hash),
        "to_vocab_hash": _hex32(new_vocab.hash),
        "from_catalog_hash": _hex32(migration_from["from_catalog_hash"]),
        "to_catalog_hash": _hex32(new_cat_hash),
        "added": diff["added"],
        "newly_retired": diff["newly_retired"],
        "weights_untouched": True,
        "version": int(ck["counters"]["version"]),
        "updates": int(ck["counters"]["updates"]),
        "samples_seen": int(ck["counters"]["samples_seen"]),
    }
