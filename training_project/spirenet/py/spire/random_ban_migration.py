"""Exact zero-perturbation checkpoint hot-migration for Random-Ban set input (``model.random_ban_input``).

Adds zero-initialized ``ban_cond_proj.weight`` and ``ban_cond_proj.bias`` parameters while preserving
every existing online weight, EMA weight, AdamW momentum/variance buffer, counter, and RNG state
bit-for-bit.

Usage::

    python -m spire.random_ban_migration --in <src.pt> --out <dst.pt> [--overwrite]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from .model import PRESETS, ModelConfig, SpireNet, model_config_dict
from .plan_migration import _is_no_decay_param, _optimizer_param_names

RANDOM_BAN_PARAM_KEYS: tuple[str, str] = (
    "ban_cond_proj.weight",
    "ban_cond_proj.bias",
)


def _resolve_dims(ckpt: Mapping[str, Any]) -> tuple[int, int]:
    """Infer ``(d_id, d_cond)`` from checkpoint weights and/or config metadata, validating consistency."""
    d_id: int | None = None
    d_cond: int | None = None

    sd = ckpt.get("model") if isinstance(ckpt.get("model"), Mapping) else ckpt.get("state_dict")
    if isinstance(sd, Mapping):
        if "ids.weight" in sd:
            d_id = int(sd["ids.weight"].shape[1])
        if "cond_asc.weight" in sd:
            d_cond = int(sd["cond_asc.weight"].shape[1])

    cfg_d_id: int | None = None
    cfg_d_cond: int | None = None
    extra = ckpt.get("extra")
    if isinstance(extra, Mapping) and isinstance(extra.get("model_config"), Mapping):
        mc = ModelConfig(**extra["model_config"])
        cfg_d_id, cfg_d_cond = mc.d_id, mc.d_cond
    else:
        cfg = ckpt.get("config")
        if isinstance(cfg, Mapping):
            if "d_id" in cfg and "d_cond" in cfg:
                mc = ModelConfig(**cfg)
                cfg_d_id, cfg_d_cond = mc.d_id, mc.d_cond
            elif isinstance(cfg.get("model"), Mapping):
                msec = cfg["model"]
                ov = msec.get("override")
                if isinstance(ov, Mapping):
                    mc = ModelConfig(**ov)
                    cfg_d_id, cfg_d_cond = mc.d_id, mc.d_cond
                elif isinstance(msec.get("preset"), str):
                    mc = PRESETS[msec["preset"]]
                    cfg_d_id, cfg_d_cond = mc.d_id, mc.d_cond

    if d_id is not None and cfg_d_id is not None and d_id != cfg_d_id:
        raise ValueError(f"checkpoint weight d_id={d_id} != config d_id={cfg_d_id}")
    if d_cond is not None and cfg_d_cond is not None and d_cond != cfg_d_cond:
        raise ValueError(f"checkpoint weight d_cond={d_cond} != config d_cond={cfg_d_cond}")

    final_d_id = d_id if d_id is not None else cfg_d_id
    final_d_cond = d_cond if d_cond is not None else cfg_d_cond
    if final_d_id is None or final_d_cond is None:
        raise ValueError("cannot determine (d_id, d_cond) from checkpoint weights or config")
    return final_d_id, final_d_cond


def migrate_random_ban_weights(
    state_dict: Mapping[str, Tensor],
    d_id: int | SpireNet,
    *,
    d_cond: int | None = None,
) -> dict[str, Tensor]:
    """Add exact zero-init ``ban_cond_proj`` weights to ``state_dict`` (idempotent if already present).

    Accepts either ``(state_dict, d_id, *, d_cond)`` or ``(state_dict, net)`` where ``net`` is a
    :class:`~spire.model.SpireNet` with ``config.random_ban_input=True``. Never mutates ``state_dict``.
    """
    if isinstance(d_id, SpireNet):
        net = d_id
        assert net.config.random_ban_input and net.ban_cond_proj is not None, \
            "random-ban weight migration requires model.random_ban_input=True"
        di = net.config.d_id
        dc = net.config.d_cond if d_cond is None else d_cond
    else:
        di = d_id
        dc = d_cond  # type: ignore[assignment]
    if not (isinstance(di, int) and di > 0 and isinstance(dc, int) and dc > 0):
        raise ValueError(f"d_id and d_cond must be positive ints, got d_id={di!r}, d_cond={dc!r}")

    if "ids.weight" in state_dict and state_dict["ids.weight"].shape[1] != di:
        raise ValueError(f"d_id={di} does not match ids.weight shape {tuple(state_dict['ids.weight'].shape)}")
    if "cond_asc.weight" in state_dict and state_dict["cond_asc.weight"].shape[1] != dc:
        raise ValueError(f"d_cond={dc} does not match cond_asc.weight shape {tuple(state_dict['cond_asc.weight'].shape)}")

    target_shapes: dict[str, tuple[int, ...]] = {
        "ban_cond_proj.weight": (dc, di + 2),
        "ban_cond_proj.bias": (dc,),
    }
    present = [k for k in RANDOM_BAN_PARAM_KEYS if k in state_dict]
    if 0 < len(present) < len(RANDOM_BAN_PARAM_KEYS):
        missing = [k for k in RANDOM_BAN_PARAM_KEYS if k not in state_dict]
        raise ValueError(f"incomplete random_ban parameters in source state_dict: present={present}, missing={missing}")

    ref_tensor = state_dict.get("cond_asc.weight")
    if ref_tensor is None:
        ref_tensor = next(iter(state_dict.values()), None)
    dtype = ref_tensor.dtype if ref_tensor is not None else torch.float32
    device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")

    out: dict[str, Tensor] = {}
    for k, v in state_dict.items():
        if k in target_shapes and tuple(v.shape) != target_shapes[k]:
            raise ValueError(f"{k}: expected shape {target_shapes[k]}, got {tuple(v.shape)}")
        out[k] = v.detach().clone()

    if not present:
        for k in RANDOM_BAN_PARAM_KEYS:
            out[k] = torch.zeros(target_shapes[k], dtype=dtype, device=device)

    return out


def migrate_random_ban_optimizer(
    opt_state: dict[str, Any],
    old_names: Sequence[str] | SpireNet,
    new_names: Sequence[str] | torch.optim.Optimizer,
) -> dict[str, Any]:
    """Remap AdamW ``state_dict`` indices by parameter name without mutating ``opt_state``.

    Accepts either:
    - ``(opt_state, old_names, new_names)`` where ``old_names`` / ``new_names`` match the flattened
      parameter order of ``opt_state['param_groups']`` and the migrated optimizer's ``param_groups``; or
    - ``(opt_state, net, optimizer)`` matching the ``Learner.load(..., migrate_random_ban_input=True)`` convention.

    All existing parameters keep their exact AdamW ``step``, ``exp_avg``, ``exp_avg_sq`` (and
    ``max_exp_avg_sq`` if present) buffers; ``ban_cond_proj.weight`` joins the trunk decay group
    and ``ban_cond_proj.bias`` joins the trunk no-decay group with fresh (empty) AdamW state.
    """
    if isinstance(old_names, SpireNet) and isinstance(new_names, torch.optim.Optimizer):
        net, optimizer = old_names, new_names
        assert net.config.random_ban_input and net.ban_cond_proj is not None, \
            "random-ban optimizer migration requires model.random_ban_input=True"
        assert not optimizer.state, "random-ban migration must precede optimizer updates"
        names_by_id = {id(p): n for n, p in net.named_parameters() if p.requires_grad}
        live_new_names = [names_by_id[id(p)] for g in optimizer.param_groups for p in g["params"]]
        old_total = sum(len(g["params"]) for g in opt_state["param_groups"])
        if old_total == len(live_new_names) - len(RANDOM_BAN_PARAM_KEYS):
            live_old_names = [n for n in live_new_names if n not in RANDOM_BAN_PARAM_KEYS]
        elif old_total == len(live_new_names):
            live_old_names = list(live_new_names)
        else:
            raise ValueError(
                f"optimizer param count mismatch: saved {old_total}, live {len(live_new_names)} "
                f"(expected {len(live_new_names) - len(RANDOM_BAN_PARAM_KEYS)} or {len(live_new_names)})"
            )
        return migrate_random_ban_optimizer(opt_state, live_old_names, live_new_names)

    assert not isinstance(old_names, SpireNet) and not isinstance(new_names, torch.optim.Optimizer)
    old_groups = opt_state["param_groups"]
    old_ids = [pid for g in old_groups for pid in g["params"]]
    if len(old_ids) != len(old_names):
        raise ValueError(f"old_names length {len(old_names)} != optimizer param count {len(old_ids)}")
    if len(set(old_names)) != len(old_names):
        raise ValueError("old_names contains duplicate parameter names")
    if len(set(new_names)) != len(new_names):
        raise ValueError("new_names contains duplicate parameter names")
    if len(set(old_ids)) != len(old_ids):
        raise ValueError("opt_state param_groups contains duplicate parameter IDs")

    old_name_to_id: dict[str, int] = dict(zip(old_names, old_ids))
    old_name_to_group: dict[str, int] = {}
    off = 0
    for gi, g in enumerate(old_groups):
        n_g = len(g["params"])
        for nm in old_names[off : off + n_g]:
            old_name_to_group[nm] = gi
        off += n_g

    missing_old = set(old_names) - set(new_names)
    if missing_old:
        raise ValueError(f"new_names dropped existing parameters: {sorted(missing_old)[:5]}")

    trunk_groups = [i for i, g in enumerate(old_groups) if not g.get("critic") and not g.get("plan")]
    if not trunk_groups:
        raise ValueError("opt_state has no trunk param group to receive new random_ban parameters")
    decay_group = trunk_groups[0]
    nodecay_group = trunk_groups[-1]

    group_params: list[list[int]] = [[] for _ in old_groups]
    new_state: dict[int, dict[str, Any]] = {}
    saved_state = opt_state.get("state", {})

    for new_id, nm in enumerate(new_names):
        if nm in old_name_to_group:
            gi = old_name_to_group[nm]
        elif nm == "ban_cond_proj.weight":
            gi = decay_group
        else:
            gi = nodecay_group
        group_params[gi].append(new_id)
        if nm in old_name_to_id:
            old_id = old_name_to_id[nm]
            if old_id in saved_state:
                new_state[new_id] = {
                    k: (v.detach().clone() if isinstance(v, Tensor) else copy.deepcopy(v))
                    for k, v in saved_state[old_id].items()
                }

    new_groups: list[dict[str, Any]] = []
    for gi, g in enumerate(old_groups):
        g_copy = {k: copy.deepcopy(v) for k, v in g.items() if k != "params"}
        g_copy["params"] = group_params[gi]
        new_groups.append(g_copy)

    return {"state": new_state, "param_groups": new_groups}


def _migrate_model_section_dict(model_sec: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(model_sec))
    ov = out.get("override")
    if isinstance(ov, Mapping):
        mc = replace(ModelConfig(**ov), random_ban_input=True)
        out["override"] = model_config_dict(mc)
        out.pop("random_ban_input", None)
    else:
        preset = out.get("preset", "2.5m")
        if preset not in PRESETS:
            raise ValueError(f"unknown model.preset {preset!r}")
        out["random_ban_input"] = True
    return out


def _expected_migrated_groups(
    new_model: Mapping[str, Tensor],
    old_opt: Mapping[str, Any],
) -> list[dict[str, Any]]:
    old_groups = old_opt["param_groups"]
    n_groups = len(old_groups)
    if n_groups == 1:
        return [{"params": list(range(len(new_model)))}]
    has_critic = any(bool(g.get("critic")) for g in old_groups)
    has_plan = any(bool(g.get("plan")) for g in old_groups)
    if has_critic:
        trunk_items = [(k, v) for k, v in new_model.items() if not k.startswith("critic.")]
        crit_items = [(k, v) for k, v in new_model.items() if k.startswith("critic.")]
        counts = [
            (sum(1 for k, v in trunk_items if not _is_no_decay_param(k, v, include_expert_biases=False)), False),
            (sum(1 for k, v in trunk_items if _is_no_decay_param(k, v, include_expert_biases=False)), False),
            (sum(1 for k, v in crit_items if not _is_no_decay_param(k, v, include_expert_biases=False)), True),
            (sum(1 for k, v in crit_items if _is_no_decay_param(k, v, include_expert_biases=False)), True),
        ]
        out: list[dict[str, Any]] = []
        off = 0
        for cnt, is_c in counts:
            if cnt > 0:
                g: dict[str, Any] = {"params": list(range(off, off + cnt))}
                if is_c:
                    g["critic"] = True
                out.append(g)
                off += cnt
        return out
    if has_plan:
        from .plan_migration import PLAN_PARAM_KEYS
        plan_set = set(PLAN_PARAM_KEYS)
        n_decay = sum(1 for k, v in new_model.items()
                      if k not in plan_set and not _is_no_decay_param(k, v, include_expert_biases=True))
        n_other = sum(1 for k, v in new_model.items()
                      if k not in plan_set and _is_no_decay_param(k, v, include_expert_biases=True))
        n_plan = sum(1 for k in new_model if k in plan_set)
        out = []
        off = 0
        for cnt, is_p in ((n_decay, False), (n_other, False), (n_plan, True)):
            if cnt > 0:
                g = {"params": list(range(off, off + cnt))}
                if is_p:
                    g["plan"] = True
                out.append(g)
                off += cnt
        return out
    n_decay = sum(1 for k, v in new_model.items() if not _is_no_decay_param(k, v, include_expert_biases=True))
    n_other = len(new_model) - n_decay
    out = []
    if n_decay > 0:
        out.append({"params": list(range(n_decay))})
    if n_other > 0:
        out.append({"params": list(range(n_decay, n_decay + n_other))})
    return out


def migrate_random_ban_checkpoint(ckpt: dict[str, Any]) -> dict[str, Any]:
    """Hot-migrate a checkpoint dict in memory to ``model.random_ban_input=True`` (exact 0.0 diff at Step 0)."""
    d_id, d_cond = _resolve_dims(ckpt)

    out: dict[str, Any] = {}
    for k, v in ckpt.items():
        if k in ("model", "ema", "state_dict", "optimizer", "config", "extra"):
            continue
        out[k] = copy.deepcopy(v)

    old_model: Mapping[str, Tensor] | None = None
    new_model: dict[str, Tensor] | None = None
    if "model" in ckpt and ckpt["model"] is not None:
        old_model = ckpt["model"]
        new_model = migrate_random_ban_weights(old_model, d_id, d_cond=d_cond)
        out["model"] = new_model
    elif "model" in ckpt:
        out["model"] = None

    if "state_dict" in ckpt and ckpt["state_dict"] is not None:
        if old_model is None:
            old_model = ckpt["state_dict"]
        out["state_dict"] = migrate_random_ban_weights(ckpt["state_dict"], d_id, d_cond=d_cond)
        if new_model is None:
            new_model = out["state_dict"]
    elif "state_dict" in ckpt:
        out["state_dict"] = None

    if "ema" in ckpt:
        out["ema"] = (
            migrate_random_ban_weights(ckpt["ema"], d_id, d_cond=d_cond)
            if ckpt["ema"] is not None
            else None
        )

    if "optimizer" in ckpt:
        if ckpt["optimizer"] is not None:
            if old_model is None or new_model is None:
                raise ValueError("cannot migrate optimizer without model state_dict")
            old_opt = ckpt["optimizer"]
            old_opt_names = _optimizer_param_names(old_model, old_opt, verify_shapes=True)
            dummy_groups = _expected_migrated_groups(new_model, old_opt)
            new_opt_names = _optimizer_param_names(new_model, {"param_groups": dummy_groups}, verify_shapes=False)
            out["optimizer"] = migrate_random_ban_optimizer(old_opt, old_opt_names, new_opt_names)
        else:
            out["optimizer"] = None

    if "config" in ckpt:
        cfg = ckpt["config"]
        if isinstance(cfg, Mapping):
            if "d_model" in cfg and "d_cond" in cfg:
                mc = replace(ModelConfig(**cfg), random_ban_input=True)
                out["config"] = model_config_dict(mc)
            elif isinstance(cfg.get("model"), Mapping):
                new_cfg = copy.deepcopy(dict(cfg))
                new_cfg["model"] = _migrate_model_section_dict(cfg["model"])
                out["config"] = new_cfg
            else:
                out["config"] = copy.deepcopy(dict(cfg))
        else:
            out["config"] = copy.deepcopy(cfg)

    if "extra" in ckpt:
        extra = ckpt["extra"]
        if isinstance(extra, Mapping):
            new_extra = copy.deepcopy(dict(extra))
            if isinstance(extra.get("model_config"), Mapping):
                mc = replace(ModelConfig(**extra["model_config"]), random_ban_input=True)
                new_extra["model_config"] = model_config_dict(mc)
            if isinstance(extra.get("model"), Mapping):
                new_extra["model"] = _migrate_model_section_dict(extra["model"])
            out["extra"] = new_extra
        else:
            out["extra"] = copy.deepcopy(extra)

    return out


def migrate_checkpoint_file(
    src: Path,
    dst: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Load ``src`` on CPU, migrate to ``model.random_ban_input=True``, and atomically save to ``dst``."""
    if dst.exists() and not overwrite:
        raise FileExistsError(f"{dst} already exists; pass --overwrite to replace")
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    migrated = migrate_random_ban_checkpoint(ckpt)
    d_id, d_cond = _resolve_dims(migrated)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(migrated, tmp)
    os.replace(tmp, dst)
    sd = migrated.get("model") or migrated.get("state_dict") or {}
    return {
        "in": str(src),
        "out": str(dst),
        "random_ban_input": True,
        "d_id": d_id,
        "d_cond": d_cond,
        "random_ban_params": sum(int(sd[k].numel()) for k in RANDOM_BAN_PARAM_KEYS if k in sd),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hot-migrate a SpireNet checkpoint to model.random_ban_input=True (exact 0.0 forward diff)."
    )
    ap.add_argument("--in", dest="src", type=Path, required=True, help="Source checkpoint path (.pt)")
    ap.add_argument("--out", dest="dst", type=Path, required=True, help="Destination checkpoint path (.pt)")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --out file")
    args = ap.parse_args(argv)
    info = migrate_checkpoint_file(args.src, args.dst, overwrite=args.overwrite)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
