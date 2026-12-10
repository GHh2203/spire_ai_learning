"""Exact zero-perturbation checkpoint hot-migration for Plan Token conditioning (``model.plan_slots``).

Adds zero-initialized ``plan_cond_emb``, ``plan_global_emb``, and ``plan_post_emb`` tables (or expands
existing tables to a larger ``plan_slots``) while preserving every existing online weight, EMA weight,
AdamW momentum/variance buffer, counter, and RNG state bit-for-bit.

Usage::

    python -m spire.plan_migration --in <src.pt> --out <dst.pt> --plan-slots <K>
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

from .model import MAX_PLAN_SLOTS, PRESETS, ModelConfig, SpireNet, model_config_dict

PLAN_PARAM_KEYS: tuple[str, str, str] = (
    "plan_cond_emb.weight",
    "plan_global_emb.weight",
    "plan_post_emb.weight",
)

_EMBEDDING_PARAM_NAMES: frozenset[str] = frozenset({
    "ids.weight",
    "type_emb.weight",
    "cond_asc.weight",
    "cond_seats.weight",
    "cond_char.weight",
    "coop_screen.weight",
    *PLAN_PARAM_KEYS,
    "relic_mech.cnt_emb.weight",
    "relic_mech.rem_emb.weight",
    "class_mech.var_val_emb.weight",
    "class_mech.arrow_emb.weight",
    "class_mech.melody_emb.weight",
    "tactical_mech.pw_amt_emb.weight",
    "critic.kind_emb.weight",
    "critic.pos_emb.weight",
    "critic.kind_bias.weight",
})


def _validate_plan_slots(plan_slots: int) -> None:
    if not (isinstance(plan_slots, int) and not isinstance(plan_slots, bool) and 1 <= plan_slots <= MAX_PLAN_SLOTS):
        raise ValueError(f"plan_slots must be an int in [1, {MAX_PLAN_SLOTS}], got {plan_slots!r}")


def _is_no_decay_param(name: str, tensor: Tensor, *, include_expert_biases: bool = True) -> bool:
    """Mirror ``learner._param_groups`` / ``critic.optimizer_groups`` decay split purely from ``state_dict``."""
    if tensor.ndim < 2:
        return True
    if name in _EMBEDDING_PARAM_NAMES or name.endswith("_emb.weight"):
        return True
    if include_expert_biases and name.endswith((".exp_b1", ".exp_b2")):
        return True
    return False


def _optimizer_param_names(
    state_dict: Mapping[str, Tensor],
    opt_state: Mapping[str, Any],
    *,
    verify_shapes: bool = True,
) -> list[str]:
    """Return parameter names in the exact flattened order of ``opt_state['param_groups']``."""
    groups = opt_state["param_groups"]
    n_groups = len(groups)
    has_critic_groups = any(bool(g.get("critic")) for g in groups)
    has_plan_group = any(bool(g.get("plan")) for g in groups)
    has_pv2_groups = any(bool(g.get("public_inputs_v2")) for g in groups)

    if n_groups == 1:
        ordered_groups = [list(state_dict.keys())]
    elif has_critic_groups:
        trunk_items = [
            (k, v) for k, v in state_dict.items()
            if not k.startswith("critic.") and not (has_pv2_groups and k.startswith("public_inputs_v2."))
        ]
        crit_items = [(k, v) for k, v in state_dict.items() if k.startswith("critic.")]
        pv2_items = [(k, v) for k, v in state_dict.items() if has_pv2_groups and k.startswith("public_inputs_v2.")]
        trunk_decay = [k for k, v in trunk_items if not _is_no_decay_param(k, v, include_expert_biases=False)]
        trunk_other = [k for k, v in trunk_items if _is_no_decay_param(k, v, include_expert_biases=False)]
        crit_decay = [k for k, v in crit_items if not _is_no_decay_param(k, v, include_expert_biases=False)]
        crit_other = [k for k, v in crit_items if _is_no_decay_param(k, v, include_expert_biases=False)]
        pv2_decay = [k for k, v in pv2_items if not _is_no_decay_param(k, v, include_expert_biases=False)]
        pv2_other = [k for k, v in pv2_items if _is_no_decay_param(k, v, include_expert_biases=False)]
        ordered_groups = [g for g in (trunk_decay, trunk_other, crit_decay, crit_other, pv2_decay, pv2_other) if g]
    else:
        plan_set = set(PLAN_PARAM_KEYS) if has_plan_group else ()
        base_items = [
            (k, v) for k, v in state_dict.items()
            if k not in plan_set and not (has_pv2_groups and k.startswith("public_inputs_v2."))
        ]
        decay = [k for k, v in base_items if not _is_no_decay_param(k, v, include_expert_biases=True)]
        other = [k for k, v in base_items if _is_no_decay_param(k, v, include_expert_biases=True)]
        plan = [k for k in state_dict if k in plan_set]
        pv2_items = [(k, v) for k, v in state_dict.items() if has_pv2_groups and k.startswith("public_inputs_v2.")]
        pv2_decay = [k for k, v in pv2_items if not _is_no_decay_param(k, v, include_expert_biases=True)]
        pv2_other = [k for k, v in pv2_items if _is_no_decay_param(k, v, include_expert_biases=True)]
        ordered_groups = [g for g in (decay, other, plan, pv2_decay, pv2_other) if g]

    if len(ordered_groups) != n_groups:
        raise ValueError(f"optimizer param_groups count mismatch: derived {len(ordered_groups)}, saved {n_groups}")
    for gi, (derived, saved_g) in enumerate(zip(ordered_groups, groups)):
        if len(derived) != len(saved_g["params"]):
            raise ValueError(
                f"optimizer param_groups[{gi}] length mismatch: derived {len(derived)}, saved {len(saved_g['params'])}"
            )

    names = [nm for grp in ordered_groups for nm in grp]
    if verify_shapes:
        saved_ids = [pid for g in groups for pid in g["params"]]
        state_map = opt_state.get("state", {})
        for pid, nm in zip(saved_ids, names):
            entry = state_map.get(pid)
            if entry is None:
                continue
            target_shape = state_dict[nm].shape
            for buf_k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if buf_k in entry and entry[buf_k].shape != target_shape:
                    raise ValueError(
                        f"AdamW state shape mismatch for {nm}.{buf_k}: "
                        f"saved {tuple(entry[buf_k].shape)} vs param {tuple(target_shape)}"
                    )
    return names


def migrate_plan_weights(
    state_dict: Mapping[str, Tensor],
    plan_slots: int | SpireNet,
    *,
    d_model: int | None = None,
    d_cond: int | None = None,
) -> dict[str, Tensor]:
    """Add exact zero-init Plan Token embedding tables (or expand existing tables to ``plan_slots``).

    Accepts either ``(state_dict, plan_slots, *, d_model, d_cond)`` or ``(state_dict, net)``
    where ``net`` is a :class:`~spire.model.SpireNet` with ``config.plan_slots > 0``.
    Never mutates ``state_dict``. All existing parameter tensors are cloned bit-for-bit.
    """
    if isinstance(plan_slots, SpireNet):
        net = plan_slots
        slots = net.config.plan_slots
        dm = net.config.d_model if d_model is None else d_model
        dc = net.config.d_cond if d_cond is None else d_cond
    else:
        slots = plan_slots
        dm = d_model  # type: ignore[assignment]
        dc = d_cond  # type: ignore[assignment]
    _validate_plan_slots(slots)
    if not (isinstance(dm, int) and dm > 0 and isinstance(dc, int) and dc > 0):
        raise ValueError(f"d_model and d_cond must be positive ints, got d_model={dm!r}, d_cond={dc!r}")

    if "cond_asc.weight" in state_dict and state_dict["cond_asc.weight"].shape[1] != dc:
        raise ValueError(
            f"d_cond={dc} does not match cond_asc.weight shape {tuple(state_dict['cond_asc.weight'].shape)}"
        )
    if "out_norm.weight" in state_dict and state_dict["out_norm.weight"].shape[0] != dm:
        raise ValueError(
            f"d_model={dm} does not match out_norm.weight shape {tuple(state_dict['out_norm.weight'].shape)}"
        )

    n_rows = slots + 1
    target_shapes: dict[str, tuple[int, int]] = {
        "plan_cond_emb.weight": (n_rows, dc),
        "plan_global_emb.weight": (n_rows, dm),
        "plan_post_emb.weight": (n_rows, dm),
    }

    present = [k for k in PLAN_PARAM_KEYS if k in state_dict]
    if 0 < len(present) < len(PLAN_PARAM_KEYS):
        missing = [k for k in PLAN_PARAM_KEYS if k not in state_dict]
        raise ValueError(f"incomplete plan parameters in source state_dict: present={present}, missing={missing}")

    ref_tensor = state_dict.get("cond_asc.weight")
    if ref_tensor is None:
        ref_tensor = next(iter(state_dict.values()), None)
    dtype = ref_tensor.dtype if ref_tensor is not None else torch.float32
    device = ref_tensor.device if ref_tensor is not None else torch.device("cpu")

    out: dict[str, Tensor] = {}
    old_rows: int | None = None
    for k, v in state_dict.items():
        if k in target_shapes:
            want_shape = target_shapes[k]
            if v.ndim != 2 or v.shape[1] != want_shape[1]:
                raise ValueError(f"{k}: expected width {want_shape[1]}, got shape {tuple(v.shape)}")
            if old_rows is None:
                old_rows = int(v.shape[0])
            elif int(v.shape[0]) != old_rows:
                raise ValueError(f"{k}: inconsistent existing plan row count {v.shape[0]} != {old_rows}")
            if v.shape[0] > n_rows:
                raise ValueError(f"{k}: cannot shrink plan_slots from {v.shape[0] - 1} to {slots}")
            if v.shape[0] == n_rows:
                out[k] = v.detach().clone()
            else:
                expanded = torch.zeros(want_shape, dtype=v.dtype, device=v.device)
                expanded[: v.shape[0]] = v.detach()
                out[k] = expanded
        else:
            out[k] = v.detach().clone()

    if not present:
        # Insert PLAN_PARAM_KEYS in exact SpireNet.__init__ instantiation order (lines 535-563: after
        # coop_screen / forecast_in / calc_in / ahead_in / relic_mech / class_mech / tactical_mech / critic,
        # and immediately before structured_obs / public_inputs_v2 / ban_cond_proj) so offline optimizer
        # param IDs match SpireNet(plan_slots=K).named_parameters() 1-to-1!
        keys = list(out.keys())
        post_plan_prefixes = ("structured_obs.", "public_inputs_v2.", "ban_cond_proj.")
        insert_before = next((i for i, k in enumerate(keys) if k.startswith(post_plan_prefixes)), len(keys))
        ordered: dict[str, Tensor] = {}
        for i, k in enumerate(keys):
            if i == insert_before:
                for pk in PLAN_PARAM_KEYS:
                    ordered[pk] = torch.zeros(target_shapes[pk], dtype=dtype, device=device)
            ordered[k] = out[k]
        if insert_before == len(keys):
            for pk in PLAN_PARAM_KEYS:
                ordered[pk] = torch.zeros(target_shapes[pk], dtype=dtype, device=device)
        out = ordered

    return out


def migrate_plan_optimizer(
    opt_state: dict[str, Any],
    old_names: Sequence[str] | SpireNet,
    new_names: Sequence[str] | torch.optim.Optimizer,
) -> dict[str, Any]:
    """Remap AdamW ``state_dict`` indices by parameter name without mutating ``opt_state``.

    Accepts either:
    - ``(opt_state, old_names, new_names)`` where ``old_names`` / ``new_names`` match the flattened
      parameter order of ``opt_state['param_groups']`` and the migrated optimizer's ``param_groups``; or
    - ``(opt_state, net, optimizer)`` matching the ``Learner.load(..., migrate_plan=True)`` convention.

    All existing parameters keep their exact AdamW ``step``, ``exp_avg``, ``exp_avg_sq`` (and
    ``max_exp_avg_sq`` if present) buffers; newly added parameters (e.g. ``PLAN_PARAM_KEYS``)
    are assigned to the non-critic no-decay group with fresh (empty) AdamW state.
    """
    if isinstance(old_names, SpireNet) and isinstance(new_names, torch.optim.Optimizer):
        net, optimizer = old_names, new_names
        assert net.config.plan_slots > 0 and net.plan_cond_emb is not None, \
            "plan optimizer migration requires model.plan_slots > 0"
        assert not optimizer.state, "plan migration must precede optimizer updates"
        names_by_id = {id(p): n for n, p in net.named_parameters()}
        live_new_names = [names_by_id[id(p)] for g in optimizer.param_groups for p in g["params"]]
        old_total = sum(len(g["params"]) for g in opt_state["param_groups"])
        if old_total == len(live_new_names) - len(PLAN_PARAM_KEYS):
            live_old_names = [n for n in live_new_names if n not in PLAN_PARAM_KEYS]
        elif old_total == len(live_new_names):
            live_old_names = list(live_new_names)
        else:
            raise ValueError(
                f"optimizer param count mismatch: saved {old_total}, live {len(live_new_names)} "
                f"(expected {len(live_new_names) - len(PLAN_PARAM_KEYS)} or {len(live_new_names)})"
            )
        if len(opt_state["param_groups"]) == len(optimizer.param_groups):
            migrated = migrate_plan_optimizer(opt_state, live_old_names, live_new_names)
        else:
            # Handle 2-group -> 3-group (separate plan LR group) cleanly on migration.
            migrated = repartition_plan_optimizer(opt_state, net, optimizer, old_names=live_old_names)
        if old_total == len(live_new_names):
            _expand_existing_plan_opt_buffers(migrated, live_new_names, dict(net.named_parameters()))
        return migrated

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

    non_critic_groups = [i for i, g in enumerate(old_groups) if not g.get("critic")]
    if not non_critic_groups:
        raise ValueError("opt_state has no non-critic param group to receive new plan parameters")
    # In standard 2-group [decay, no_decay] and 4-group [trunk_decay, trunk_no_decay, critic_decay, critic_no_decay],
    # the last non-critic group is the trunk no-decay group; in 1-group AdamW it is group 0.
    target_group = non_critic_groups[-1]

    group_params: list[list[int]] = [[] for _ in old_groups]
    new_state: dict[int, dict[str, Any]] = {}
    saved_state = opt_state.get("state", {})

    for new_id, nm in enumerate(new_names):
        gi = old_name_to_group[nm] if nm in old_name_to_group else target_group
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


def repartition_plan_optimizer(
    opt_state: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    old_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Remap saved AdamW ``opt_state`` into ``optimizer``'s live ``param_groups`` by parameter name.

    Supports seamless switching between shared trunk no-decay groups (2 groups) and a dedicated
    plan-embedding group (3 groups, ``group['plan'] = True`` with ``lr_mult``), preserving every
    existing parameter's exact ``step``, ``exp_avg``, ``exp_avg_sq`` buffers bit-for-bit.
    """
    named_sd = {n: p.detach() for n, p in model.named_parameters() if p.requires_grad}
    if old_names is None:
        old_names = _optimizer_param_names(named_sd, opt_state, verify_shapes=True)
    old_groups = opt_state["param_groups"]
    old_ids = [pid for g in old_groups for pid in g["params"]]
    if len(old_ids) != len(old_names):
        raise ValueError(f"old_names length {len(old_names)} != optimizer param count {len(old_ids)}")
    old_name_to_id = dict(zip(old_names, old_ids))
    saved_state = opt_state.get("state", {})

    names_by_id = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    live_sd = optimizer.state_dict()
    new_groups: list[dict[str, Any]] = []
    new_state: dict[int, dict[str, Any]] = {}
    new_id = 0
    for live_g_obj, live_g_sd in zip(optimizer.param_groups, live_sd["param_groups"]):
        g_ids: list[int] = []
        for p in live_g_obj["params"]:
            nm = names_by_id[id(p)]
            g_ids.append(new_id)
            old_id = old_name_to_id.get(nm)
            if old_id is not None and old_id in saved_state:
                new_state[new_id] = {
                    k: (v.detach().clone() if isinstance(v, Tensor) else copy.deepcopy(v))
                    for k, v in saved_state[old_id].items()
                }
            new_id += 1
        g_copy = {k: copy.deepcopy(v) for k, v in live_g_sd.items() if k != "params"}
        g_copy["params"] = g_ids
        new_groups.append(g_copy)
    return {"state": new_state, "param_groups": new_groups}


def _resolve_dims(ckpt: Mapping[str, Any]) -> tuple[int, int]:
    """Infer ``(d_model, d_cond)`` from checkpoint weights and/or config metadata, validating consistency."""
    d_model: int | None = None
    d_cond: int | None = None

    sd = ckpt.get("model") if isinstance(ckpt.get("model"), Mapping) else ckpt.get("state_dict")
    if isinstance(sd, Mapping):
        if "out_norm.weight" in sd:
            d_model = int(sd["out_norm.weight"].shape[0])
        elif "type_emb.weight" in sd:
            d_model = int(sd["type_emb.weight"].shape[1])
        if "cond_asc.weight" in sd:
            d_cond = int(sd["cond_asc.weight"].shape[1])

    cfg_d_model: int | None = None
    cfg_d_cond: int | None = None
    extra = ckpt.get("extra")
    if isinstance(extra, Mapping) and isinstance(extra.get("model_config"), Mapping):
        mc = ModelConfig(**extra["model_config"])
        cfg_d_model, cfg_d_cond = mc.d_model, mc.d_cond
    else:
        cfg = ckpt.get("config")
        if isinstance(cfg, Mapping):
            if "d_model" in cfg and "d_cond" in cfg:
                mc = ModelConfig(**cfg)
                cfg_d_model, cfg_d_cond = mc.d_model, mc.d_cond
            elif isinstance(cfg.get("model"), Mapping):
                msec = cfg["model"]
                ov = msec.get("override")
                if isinstance(ov, Mapping):
                    mc = ModelConfig(**ov)
                    cfg_d_model, cfg_d_cond = mc.d_model, mc.d_cond
                elif isinstance(msec.get("preset"), str):
                    mc = PRESETS[msec["preset"]]
                    cfg_d_model, cfg_d_cond = mc.d_model, mc.d_cond

    if d_model is not None and cfg_d_model is not None and d_model != cfg_d_model:
        raise ValueError(f"checkpoint weight d_model={d_model} != config d_model={cfg_d_model}")
    if d_cond is not None and cfg_d_cond is not None and d_cond != cfg_d_cond:
        raise ValueError(f"checkpoint weight d_cond={d_cond} != config d_cond={cfg_d_cond}")

    final_d_model = d_model if d_model is not None else cfg_d_model
    final_d_cond = d_cond if d_cond is not None else cfg_d_cond
    if final_d_model is None or final_d_cond is None:
        raise ValueError("cannot determine (d_model, d_cond) from checkpoint weights or config")
    return final_d_model, final_d_cond


def _migrate_model_section_dict(model_sec: Mapping[str, Any], plan_slots: int) -> dict[str, Any]:
    """Update a ``ModelSection``-shaped dict supporting both ``model.override`` and ``model.preset``."""
    out = copy.deepcopy(dict(model_sec))
    ov = out.get("override")
    if isinstance(ov, Mapping):
        mc = replace(ModelConfig(**ov), plan_slots=plan_slots)
        out["override"] = model_config_dict(mc)
        out.pop("plan_slots", None)
    else:
        preset = out.get("preset", "2.5m")
        if preset not in PRESETS:
            raise ValueError(f"unknown model.preset {preset!r}")
        out["plan_slots"] = plan_slots
    return out


def _expand_existing_plan_opt_buffers(
    new_opt: dict[str, Any],
    new_names: Sequence[str],
    new_model: Mapping[str, Tensor],
) -> None:
    """When expanding an already plan-enabled checkpoint (``0 < old_slots < plan_slots``), zero-pad
    existing AdamW moment buffers along dim 0 so shapes match the expanded ``PLAN_PARAM_KEYS``."""
    state_map = new_opt["state"]
    for pid, nm in enumerate(new_names):
        if nm not in PLAN_PARAM_KEYS or pid not in state_map:
            continue
        target_shape = new_model[nm].shape
        entry = state_map[pid]
        for buf_k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
            if buf_k not in entry:
                continue
            buf = entry[buf_k]
            if buf.shape == target_shape:
                continue
            if buf.ndim != 2 or buf.shape[1] != target_shape[1] or buf.shape[0] > target_shape[0]:
                raise ValueError(f"cannot expand {nm}.{buf_k} from {tuple(buf.shape)} to {tuple(target_shape)}")
            expanded = torch.zeros(target_shape, dtype=buf.dtype, device=buf.device)
            expanded[: buf.shape[0]] = buf
            entry[buf_k] = expanded


def migrate_plan_checkpoint(ckpt: dict[str, Any], plan_slots: int) -> dict[str, Any]:
    """Hot-migrate a checkpoint dict in memory to ``plan_slots`` (exact 0.0 forward diff at Step 0).

    Migrates ``model`` (or ``state_dict``), ``ema``, ``optimizer``, ``extra['model_config']``, and
    ``config`` (supporting ``Learner`` checkpoints, ``TrainConfig`` dicts with ``model.override`` or
    ``model.preset``, and ``spire.model.checkpoint`` dicts). Never mutates ``ckpt``.
    """
    _validate_plan_slots(plan_slots)
    d_model, d_cond = _resolve_dims(ckpt)

    out: dict[str, Any] = {}
    for k, v in ckpt.items():
        if k in ("model", "ema", "state_dict", "optimizer", "config", "extra"):
            continue
        out[k] = copy.deepcopy(v)

    old_model: Mapping[str, Tensor] | None = None
    new_model: dict[str, Tensor] | None = None
    if "model" in ckpt and ckpt["model"] is not None:
        old_model = ckpt["model"]
        new_model = migrate_plan_weights(old_model, plan_slots, d_model=d_model, d_cond=d_cond)
        out["model"] = new_model
    elif "model" in ckpt:
        out["model"] = None

    if "state_dict" in ckpt and ckpt["state_dict"] is not None:
        if old_model is None:
            old_model = ckpt["state_dict"]
        out["state_dict"] = migrate_plan_weights(ckpt["state_dict"], plan_slots, d_model=d_model, d_cond=d_cond)
        if new_model is None:
            new_model = out["state_dict"]
    elif "state_dict" in ckpt:
        out["state_dict"] = None

    if "ema" in ckpt:
        out["ema"] = (
            migrate_plan_weights(ckpt["ema"], plan_slots, d_model=d_model, d_cond=d_cond)
            if ckpt["ema"] is not None
            else None
        )

    if "optimizer" in ckpt:
        if ckpt["optimizer"] is not None:
            if old_model is None or new_model is None:
                raise ValueError("cannot migrate optimizer without model state_dict")
            old_opt = ckpt["optimizer"]
            old_opt_names = _optimizer_param_names(old_model, old_opt, verify_shapes=True)
            # Derive new optimizer-ordered parameter names with the exact same grouping rule.
            dummy_groups = _expected_migrated_groups(new_model, old_opt)
            new_opt_names = _optimizer_param_names(new_model, {"param_groups": dummy_groups}, verify_shapes=False)
            new_opt = migrate_plan_optimizer(old_opt, old_opt_names, new_opt_names)
            _expand_existing_plan_opt_buffers(new_opt, new_opt_names, new_model)
            out["optimizer"] = new_opt
        else:
            out["optimizer"] = None

    if "config" in ckpt:
        cfg = ckpt["config"]
        if isinstance(cfg, Mapping):
            if "d_model" in cfg and "d_cond" in cfg:
                mc = replace(ModelConfig(**cfg), plan_slots=plan_slots)
                out["config"] = model_config_dict(mc)
            elif isinstance(cfg.get("model"), Mapping):
                new_cfg = copy.deepcopy(dict(cfg))
                new_cfg["model"] = _migrate_model_section_dict(cfg["model"], plan_slots)
                out["config"] = new_cfg
            else:
                # Standard Learner PPOConfig dict: leave untouched so Learner.load() stays strict!
                out["config"] = copy.deepcopy(dict(cfg))
        else:
            out["config"] = copy.deepcopy(cfg)

    if "extra" in ckpt:
        extra = ckpt["extra"]
        if isinstance(extra, Mapping):
            new_extra = copy.deepcopy(dict(extra))
            if isinstance(extra.get("model_config"), Mapping):
                mc = replace(ModelConfig(**extra["model_config"]), plan_slots=plan_slots)
                new_extra["model_config"] = model_config_dict(mc)
            if isinstance(extra.get("model"), Mapping):
                new_extra["model"] = _migrate_model_section_dict(extra["model"], plan_slots)
            out["extra"] = new_extra
        else:
            out["extra"] = copy.deepcopy(extra)

    return out


def _expected_migrated_groups(
    new_model: Mapping[str, Tensor],
    old_opt: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build placeholder group descriptors with expected migrated lengths for ``_optimizer_param_names``."""
    old_groups = old_opt["param_groups"]
    n_groups = len(old_groups)
    if n_groups == 1:
        return [{"params": list(range(len(new_model)))}]
    has_critic = any(bool(g.get("critic")) for g in old_groups)
    has_plan = any(bool(g.get("plan")) for g in old_groups)
    has_pv2 = any(bool(g.get("public_inputs_v2")) for g in old_groups)
    if has_critic:
        trunk_items = [
            (k, v) for k, v in new_model.items()
            if not k.startswith("critic.") and not (has_pv2 and k.startswith("public_inputs_v2."))
        ]
        crit_items = [(k, v) for k, v in new_model.items() if k.startswith("critic.")]
        pv2_items = [(k, v) for k, v in new_model.items() if has_pv2 and k.startswith("public_inputs_v2.")]
        specs = [
            (sum(1 for k, v in trunk_items if not _is_no_decay_param(k, v, include_expert_biases=False)), {}),
            (sum(1 for k, v in trunk_items if _is_no_decay_param(k, v, include_expert_biases=False)), {}),
            (sum(1 for k, v in crit_items if not _is_no_decay_param(k, v, include_expert_biases=False)), {"critic": True}),
            (sum(1 for k, v in crit_items if _is_no_decay_param(k, v, include_expert_biases=False)), {"critic": True}),
            (sum(1 for k, v in pv2_items if not _is_no_decay_param(k, v, include_expert_biases=False)), {"public_inputs_v2": True}),
            (sum(1 for k, v in pv2_items if _is_no_decay_param(k, v, include_expert_biases=False)), {"public_inputs_v2": True}),
        ]
    else:
        plan_set = set(PLAN_PARAM_KEYS) if has_plan else ()
        base_items = [
            (k, v) for k, v in new_model.items()
            if k not in plan_set and not (has_pv2 and k.startswith("public_inputs_v2."))
        ]
        pv2_items = [(k, v) for k, v in new_model.items() if has_pv2 and k.startswith("public_inputs_v2.")]
        n_plan = sum(1 for k in new_model if k in plan_set)
        specs = [
            (sum(1 for k, v in base_items if not _is_no_decay_param(k, v, include_expert_biases=True)), {}),
            (sum(1 for k, v in base_items if _is_no_decay_param(k, v, include_expert_biases=True)), {}),
            (n_plan, {"plan": True}),
            (sum(1 for k, v in pv2_items if not _is_no_decay_param(k, v, include_expert_biases=True)), {"public_inputs_v2": True}),
            (sum(1 for k, v in pv2_items if _is_no_decay_param(k, v, include_expert_biases=True)), {"public_inputs_v2": True}),
        ]
    out: list[dict[str, Any]] = []
    off = 0
    for cnt, tags in specs:
        if cnt > 0:
            out.append({"params": list(range(off, off + cnt)), **tags})
            off += cnt
    return out


def migrate_checkpoint_file(
    src: Path,
    dst: Path,
    plan_slots: int,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Load ``src`` on CPU, migrate to ``plan_slots``, and atomically save to ``dst``."""
    _validate_plan_slots(plan_slots)
    if dst.exists() and not overwrite:
        raise FileExistsError(f"{dst} already exists; pass --overwrite to replace")
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    migrated = migrate_plan_checkpoint(ckpt, plan_slots)
    d_model, d_cond = _resolve_dims(migrated)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    torch.save(migrated, tmp)
    os.replace(tmp, dst)
    sd = migrated.get("model") or migrated.get("state_dict") or {}
    return {
        "in": str(src),
        "out": str(dst),
        "plan_slots": plan_slots,
        "d_model": d_model,
        "d_cond": d_cond,
        "plan_params": sum(int(sd[k].numel()) for k in PLAN_PARAM_KEYS if k in sd),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Hot-migrate a SpireNet checkpoint to model.plan_slots = K (exact 0.0 forward diff)."
    )
    ap.add_argument("--in", dest="src", type=Path, required=True, help="Source checkpoint path (.pt)")
    ap.add_argument("--out", dest="dst", type=Path, required=True, help="Destination checkpoint path (.pt)")
    ap.add_argument("--plan-slots", type=int, required=True, help=f"Number of archetype plan slots (1..{MAX_PLAN_SLOTS})")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting an existing --out file")
    args = ap.parse_args(argv)
    info = migrate_checkpoint_file(args.src, args.dst, args.plan_slots, overwrite=args.overwrite)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
