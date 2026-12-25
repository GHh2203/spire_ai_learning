"""Unified 6-Character & 1-4P Co-op EERA V5.3 High-Throughput PPO Trainer on Real SpireHost.

Features:
  - Multi-process & multi-threaded ``ParallelHostActorPool`` with 2-cohort Ping-Pong double
    buffering (overlapping C# ``SpireHost`` execution + Python EERA encoding with GPU inference).
  - Zero-sync GPU PPO minibatch loop (fused ``torch._foreach_lerp_`` EMA, epoch-level GPU metric
    reduction, target-KL early stopping, bf16/fp16 native Tensor-Core AMP).
  - ``PersistentGPUTrainer`` engine keeping 16-48+ warm ``SpireHost`` workers and AdamW moments
    alive across multi-GPU DiLoCo generations + warm-pool sharded A10 evaluation.
  - Strict physical seed isolation against all 14,952+ official A10 benchmark seeds.
  - Adaptive multi-role & 1-4P curriculum at Ascension 10 + 15-25% hard-loss seed replay.
  - Exact SpireNet public reward specification with annealed potential-based team HP shaping.
  - Semi-MDP Macro-Micro dual-scale GAE with Co-op ``1/n_seats`` trace scaling.
  - 51-bin HL-Gauss distributional critic + P(Win) + remaining floors + post-combat HP heads.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eera_spire.builder_host import (
    PLAYABLE_CHARACTERS,
    ActionCycleGuard,
    build_eera_from_host_frame,
    canonical_seed,
    character_ids,
    default_host_reset_flags,
    extract_v6_step_history_vec,
    make_host_process,
    random_seed_str,
    seed_to_wire,
)
from eera_spire.effect_catalog import EERACatalog, get_default_eera_catalog
from eera_spire.eval_panels import (
    EvalJob,
    evaluate_jobs_on_hosts,
    load_all_benchmark_seeds,
    load_official_1p_a10_jobs,
    load_official_coop_a10_jobs,
)
from eera_spire.model import (
    V6_HIST_FEAT_DIM,
    V6_HIST_LEN,
    V7_CHAR_TO_EXPERT,
    V7_COOP_EXPERT_IDX,
    EERAModelConfig,
    EERANetwork,
    EncodedObs,
    align_state_dict_to_network,
    collate_encoded_observations,
    configure_v7_trainable_experts,
    encode_observation,
    splice_v7_expert_state_dict,
)
from eera_spire.macro_teacher import (
    MacroTeacherClient,
    resolve_default_teachers_dir,
    should_capture_macro_payload,
)
from eera_spire.parallel_actors import ParallelHostActorPool

from spire.host import HostError
from spire.proto import ResetCmd
from spire.rewards import Facts, Outcome, RewardConfig, RoomIds, episode_targets, frame_facts
from spire.schema import G, Result
from spire.vocab import Vocab


V6_VAULT_BUCKETS: tuple[str, ...] = (
    *PLAYABLE_CHARACTERS,
    "COOP-2P",
    "COOP-3P",
    "COOP-4P",
)


def role_bucket_for_characters(characters: Sequence[str]) -> str:
    """Map any 1P or 2P-4P Co-op lineup into one of the 9 balanced V6 vault buckets."""
    if len(characters) <= 1:
        ch = str(characters[0]).upper() if characters else "IRONCLAD"
        return ch if ch in PLAYABLE_CHARACTERS else "IRONCLAD"
    n_p = min(4, max(2, len(characters)))
    return f"COOP-{n_p}P"


@dataclass
class TrainConfig:
    run_dir: str = "runs/eera_v53_unified_a10"
    num_envs: int = 8
    num_actor_procs: int | None = None
    use_parallel_pool: bool = True
    total_updates: int = 60
    steps_per_update: int = 1024
    ppo_epochs: int = 1
    minibatch_size: int = 128
    lr: float = 2.0e-4
    min_lr: float = 4.0e-5
    weight_decay: float = 1e-2
    max_grad_norm: float = 1.0
    clip_eps: float = 0.20
    target_kl: float = 0.032
    # GAE & Reward shaping
    gamma: float = 0.9998
    lam_macro: float = 0.95
    lam_micro: float = 0.95
    hp_coef_start: float = 0.12
    hp_coef_end: float = 0.03
    # Deckbuilding-focused & Full-Trajectory Scheduled DAgger (Stage 2 & Stage 3)
    episode_complete_rollout: bool = True
    confident_combat_prob_thresh: float = 0.92
    confident_combat_keep: float = 0.30
    macro_loss_weight: float = 2.20
    macro_kl_coef: float = 0.0
    full_kl_coef: float = 0.0
    dagger_beta: float = 0.0
    dagger_act_temp: float = 0.18
    teacher_temp: float = 1.0
    teachers_dir: str | None = None
    # Loss weights & decision-stratified entropy
    value_coef: float = 0.50
    pwin_coef: float = 0.25
    floors_coef: float = 0.05
    hp_aux_coef: float = 0.10
    macro_ent_coef: float = 0.018
    combat_ent_coef: float = 0.004
    # Multi-role & 1-4P sampling at Ascension 10
    ascension: int = 10
    coop_prob: float = 0.40  # 60% 1P (all 6 chars), 40% Co-op (20% 2P, 10% 3P, 10% 4P)
    hard_replay_prob: float = 0.18
    character_weights: tuple[float, ...] | None = None
    max_decisions_per_seat: int = 2200
    # EMA & Official A10 validation
    ema_decay: float = 0.995
    eval_every: int = 15
    eval_dev_per_char: int = 20
    eval_coop_limit: int = 24
    # Model size override (defaults to full EERA V5.3 d_model=384)
    d_model: int = 384
    local_layers: int = 4
    team_layers: int = 8
    decoder_layers: int = 2
    enable_v6: bool = False
    # V7.0 Multi-Expert LoRA & Stage 1 Pure Dual Action+Value Kickstart Distillation
    enable_v7_lora: bool = False
    lora_rank: int = 36
    lora_alpha: float = 72.0
    active_lora_char: str | None = None
    v7_stage1_distill: bool = False
    v7_macro_kl_temp: float = 1.15
    v7_combat_kl_temp: float = 1.00
    v7_val_distill_coef: float = 0.82
    v7_pwin_distill_blend: float = 0.75
    seed: int = 20261216
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    host_dir: str | None = None
    dotnet_bin: str | None = None
    resume: str | None = None


def seat_trace_decay(lam: float, n_seats: int) -> float:
    n_s = max(1, min(4, int(n_seats)))
    return lam if n_s == 1 else (lam ** (1.0 / n_s))


def compute_macro_micro_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    combat_id: np.ndarray,
    bootstrap_value: float,
    is_terminal: bool,
    *,
    gamma: float = 0.9998,
    lam_macro: float = 0.95,
    lam_micro: float = 0.95,
    n_seats: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Semi-MDP Macro-Micro dual-scale GAE (matching ``spire.rollout._gae_macro_micro``)."""
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    r = rewards.astype(np.float64)
    v = values.astype(np.float64)
    cid = combat_id.astype(np.int32)
    adv = np.zeros(T, dtype=np.float64)

    lm_mac = seat_trace_decay(lam_macro, n_seats)
    lm_mic = seat_trace_decay(lam_micro, n_seats)

    boot = 0.0 if is_terminal else float(bootstrap_value)
    next_v = boot
    hv = boot
    ha = 0.0
    have_macro = False
    a_mu = 0.0
    s_acc = 0.0
    dist = 0.0

    for t in range(T - 1, -1, -1):
        delta = r[t] + gamma * next_v - v[t]
        same_combat = (t < T - 1) and (cid[t] >= 0) and (cid[t + 1] == cid[t])
        a_mu = delta + gamma * lm_mic * a_mu * float(same_combat)
        if cid[t] < 0:
            disc = gamma ** (1.0 + dist)
            a_mac = r[t] + gamma * s_acc + disc * hv - v[t] + disc * lm_mac * float(have_macro) * ha
            adv[t] = a_mac
            s_acc = 0.0
            dist = 0.0
            hv = v[t]
            ha = a_mac
            have_macro = True
        else:
            adv[t] = a_mu
            s_acc = r[t] + gamma * s_acc
            dist += 1.0
        next_v = v[t]

    returns = adv + v
    return adv.astype(np.float32), returns.astype(np.float32)


@dataclass
class RolloutTransition:
    encoded: EncodedObs
    action_idx: int
    old_logp: float
    old_value: float
    advantage: float
    value_target: float
    is_macro: bool
    n_legal: int
    win_target: float
    win_mask: bool
    floors_target: float
    floors_mask: bool
    hp_target: float
    hp_mask: bool
    macro_payload: bytes | None = None
    teacher_probs: np.ndarray | None = None
    teacher_val_probs: np.ndarray | None = None
    teacher_pwin: float | None = None
    student_old_logp: float | None = None
    is_replay_demo: bool = False
    slot_id: int = -1
    prev_eng_action: int | None = None
    total_floor: int = 1
    ep_uid: str = ""


class LineupAndSeedSampler:
    """Strict zero-leakage A10 sampler across all 6 characters (1P) and 2P-4P Co-op."""

    def __init__(
        self,
        blacklist: frozenset[str],
        coop_prob: float = 0.40,
        hard_replay_prob: float = 0.15,
        character_weights: Sequence[float] | None = None,
        rng_seed: int = 42,
        enable_v6: bool = False,
        fixed_solo_char: str | None = None,
    ) -> None:
        self.blacklist = blacklist
        self.coop_prob = coop_prob
        self.hard_replay_prob = hard_replay_prob
        self.enable_v6 = bool(enable_v6)
        self.fixed_solo_char: str | None = fixed_solo_char.upper() if fixed_solo_char else None
        self.rng = np.random.default_rng(rng_seed)
        self._solo_cursor = 0
        self.hard_pool: deque[tuple[tuple[str, ...], str]] = deque(maxlen=1024 if enable_v6 else 768)
        self.char_probs: np.ndarray | None = None
        if character_weights is not None:
            self.set_character_weights(character_weights)

    def set_character_weights(self, weights: Sequence[float] | None) -> None:
        if weights is None:
            self.char_probs = None
            return
        arr = np.asarray(weights, dtype=np.float64)
        if arr.shape != (len(PLAYABLE_CHARACTERS),) or float(arr.sum()) <= 0.0:
            self.char_probs = None
            return
        arr = np.maximum(arr, 1e-3)
        self.char_probs = arr / arr.sum()

    def draw_clean_seed(self) -> str:
        while True:
            s = random_seed_str(self.rng)
            if s not in self.blacklist:
                return s

    def sample_episode_spec(
        self,
        *,
        allowed_chars: Sequence[str] | None = None,
    ) -> tuple[tuple[str, ...], str, bool]:
        """Return ``(characters_tuple, clean_seed_str, is_replayed)``."""
        if self.fixed_solo_char is not None:
            f_ch = self.fixed_solo_char
            if self.hard_pool and self.rng.random() < self.hard_replay_prob:
                same_hp = [row for row in self.hard_pool if row[0] == (f_ch,)]
                if same_hp:
                    idx = int(self.rng.integers(0, len(same_hp)))
                    chars_r, s_r = same_hp[idx]
                    assert s_r not in self.blacklist
                    return chars_r, s_r, True
            s_clean = self.draw_clean_seed()
            assert s_clean not in self.blacklist
            return (f_ch,), s_clean, False

        if allowed_chars is None and self.hard_pool and self.rng.random() < self.hard_replay_prob:
            idx = int(self.rng.integers(0, len(self.hard_pool)))
            chars, s = self.hard_pool[idx]
            assert s not in self.blacklist, f"Benchmark seed {s} leaked into hard_pool!"
            return chars, s, True

        pool_chars = tuple(allowed_chars) if allowed_chars else PLAYABLE_CHARACTERS
        if len(pool_chars) == 1:
            u = self.rng.random()
            if u >= self.coop_prob * 0.35:
                chars = (pool_chars[0],)
            else:
                n_p = 2 if self.rng.random() < 0.75 else 3
                chars = (pool_chars[0],) * n_p
        else:
            p_sub: np.ndarray | None = None
            if self.char_probs is not None and pool_chars == PLAYABLE_CHARACTERS:
                p_sub = self.char_probs
            u = self.rng.random()
            if u >= self.coop_prob:
                if p_sub is not None:
                    ch = str(self.rng.choice(pool_chars, p=p_sub))
                else:
                    ch = pool_chars[self._solo_cursor % len(pool_chars)]
                    self._solo_cursor += 1
                chars = (ch,)
            else:
                v = self.rng.random()
                n_p = 2 if v < 0.50 else (3 if v < 0.75 else 4)
                picks = self.rng.choice(pool_chars, size=n_p, replace=True, p=p_sub)
                chars = tuple(str(c) for c in picks)

        s = self.draw_clean_seed()
        assert s not in self.blacklist
        return chars, s, False

    def record_outcome(
        self,
        characters: tuple[str, ...],
        seed: str,
        win: bool,
        total_floor: int,
    ) -> None:
        c_seed = canonical_seed(seed)
        if c_seed in self.blacklist:
            return
        if win:
            return
        if not self.enable_v6:
            if total_floor >= 4:
                self.hard_pool.append((characters, c_seed))
            return

        # V6.0 Targeted Hard-Seed Replay: focus on Act 3 Final Double-Boss cliff (30.8% of Gen92 losses)
        # and FOOL / NECROBINDER Act-1 Boss bottleneck!
        n_p = len(characters)
        is_double_boss_loss = (n_p == 1 and total_floor >= 47) or (n_p >= 2 and total_floor >= 44)
        is_weak_role_act1_boss = (
            n_p == 1 and characters[0] in ("FOOL", "NECROBINDER") and 13 <= total_floor <= 17
        )
        if is_double_boss_loss or is_weak_role_act1_boss:
            self.hard_pool.append((characters, c_seed))
            self.hard_pool.append((characters, c_seed))
        elif total_floor >= 26:
            self.hard_pool.append((characters, c_seed))
        elif total_floor >= 6 and float(self.rng.random()) < 0.35:
            self.hard_pool.append((characters, c_seed))


@dataclass
class _SlotTrajectory:
    characters: tuple[str, ...]
    seed: str
    n_seats: int
    cur_encoded: EncodedObs
    cur_facts: Facts
    encoded_steps: list[EncodedObs]
    facts_list: list[Facts]
    action_indices: list[int]
    logps: list[float]
    values: list[float]
    cur_macro_payload: bytes | None = None
    macro_payloads: list[bytes | None] | None = None
    student_logps: list[float] | None = None
    cur_teacher_probs: np.ndarray | None = None
    teacher_probs_steps: list[np.ndarray | None] | None = None
    teacher_val_steps: list[np.ndarray | None] | None = None
    teacher_pwin_steps: list[float | None] | None = None
    prev_eng_actions: list[int | None] | None = None
    ep_demo_cache: list[tuple[EncodedObs, np.ndarray, int]] | None = None
    ep_v6_cache: list[tuple[EncodedObs, np.ndarray, int]] | None = None
    prev_engine_action: int | None = None
    teacher_drives: bool = False
    open_updates: int = 0
    # Used only in lightweight in-process thread fallback (num_envs < 6)
    frame: Any = None
    local_obs: Any = None
    local_hist: np.ndarray | None = None
    guard: ActionCycleGuard | None = None
    total_decisions: int = 0

    def __post_init__(self) -> None:
        if self.macro_payloads is None:
            self.macro_payloads = []
        if self.student_logps is None:
            self.student_logps = []
        if self.teacher_probs_steps is None:
            self.teacher_probs_steps = []
        if self.teacher_val_steps is None:
            self.teacher_val_steps = []
        if self.teacher_pwin_steps is None:
            self.teacher_pwin_steps = []
        if self.prev_eng_actions is None:
            self.prev_eng_actions = []
        if self.ep_demo_cache is None:
            self.ep_demo_cache = []
        if self.ep_v6_cache is None:
            self.ep_v6_cache = []
        if self.local_hist is None:
            self.local_hist = np.zeros((V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32)

    def clear_accumulated(self) -> None:
        self.encoded_steps.clear()
        self.facts_list.clear()
        self.action_indices.clear()
        self.logps.clear()
        self.values.clear()
        if self.macro_payloads is not None:
            self.macro_payloads.clear()
        if self.student_logps is not None:
            self.student_logps.clear()
        if self.teacher_probs_steps is not None:
            self.teacher_probs_steps.clear()
        if self.teacher_val_steps is not None:
            self.teacher_val_steps.clear()
        if self.teacher_pwin_steps is not None:
            self.teacher_pwin_steps.clear()
        if self.prev_eng_actions is not None:
            self.prev_eng_actions.clear()
        self.open_updates = 0


def _update_ema_fast(
    ema_params: list[torch.Tensor],
    net_params: list[torch.Tensor],
    ema_buffers: list[torch.Tensor],
    net_buffers: list[torch.Tensor],
    decay: float,
) -> None:
    """Single fused multi-tensor CUDA EMA update (~50x faster than Python loop)."""
    with torch.no_grad():
        if ema_params:
            torch._foreach_lerp_(ema_params, net_params, 1.0 - decay)
        for b_ema, b in zip(ema_buffers, net_buffers):
            b_ema.data.copy_(b.data)


def _flush_slot_segment(
    tr: _SlotTrajectory,
    terminal_or_next_facts: Facts,
    is_episode_end: bool,
    bootstrap_val: float,
    room_ids: RoomIds,
    reward_cfg: RewardConfig,
    cfg: TrainConfig,
    out_buffer: list[RolloutTransition],
    *,
    slot_id: int = -1,
) -> Outcome:
    """Convert a slot's accumulated trajectory prefix into GAE-annotated PPO transitions."""
    m = len(tr.encoded_steps)
    if m == 0:
        return Outcome.ONGOING

    facts_seq = [*tr.facts_list, terminal_or_next_facts]
    targets = episode_targets(facts_seq, room_ids, reward_cfg)
    if targets.outcome.dropped:
        return targets.outcome

    rews = targets.rewards[:m]
    vals = np.asarray(tr.values, dtype=np.float32)
    cids = targets.combat_id[:m]
    is_term_gae = bool(is_episode_end and targets.outcome.finished)

    advs, v_targets = compute_macro_micro_gae(
        rews,
        vals,
        cids,
        bootstrap_value=0.0 if is_term_gae else bootstrap_val,
        is_terminal=is_term_gae,
        gamma=cfg.gamma,
        lam_macro=cfg.lam_macro,
        lam_micro=cfg.lam_micro,
        n_seats=tr.n_seats,
    )

    has_win_label = bool(is_episode_end and targets.outcome.finished and targets.win is not None)
    win_val = float(targets.win) if has_win_label else 0.0
    has_floors = bool(has_win_label and targets.floors_left is not None)
    mp_list = tr.macro_payloads if tr.macro_payloads is not None else [None] * m
    tp_list = tr.teacher_probs_steps if tr.teacher_probs_steps is not None else [None] * m
    tv_list = tr.teacher_val_steps if tr.teacher_val_steps is not None else [None] * m
    tpw_list = tr.teacher_pwin_steps if tr.teacher_pwin_steps is not None else [None] * m
    slp_list = tr.student_logps if tr.student_logps is not None else tr.logps
    pea_list = tr.prev_eng_actions if tr.prev_eng_actions is not None else [None] * m

    for i in range(m):
        enc = tr.encoded_steps[i]
        fl_t = float(targets.floors_left[i]) / 20.0 if (has_floors and targets.floors_left is not None) else 0.0
        hp_m = bool(targets.hp_mask[i])
        hp_t = float(targets.hp_post[i]) if hp_m else 0.0
        mp_i = mp_list[i] if i < len(mp_list) else None
        tp_i = tp_list[i] if i < len(tp_list) else None
        tv_i = tv_list[i] if i < len(tv_list) else None
        tpw_i = tpw_list[i] if i < len(tpw_list) else None
        slp_i = float(slp_list[i]) if i < len(slp_list) else float(tr.logps[i])
        pea_i = pea_list[i] if i < len(pea_list) else None
        out_buffer.append(
            RolloutTransition(
                encoded=enc,
                action_idx=tr.action_indices[i],
                old_logp=tr.logps[i],
                old_value=tr.values[i],
                advantage=float(advs[i]),
                value_target=float(v_targets[i]),
                is_macro=enc.is_macro,
                n_legal=max(1, int(enc.act_allowed.sum())),
                win_target=win_val,
                win_mask=has_win_label,
                floors_target=fl_t,
                floors_mask=has_floors,
                hp_target=hp_t,
                hp_mask=hp_m,
                macro_payload=mp_i,
                teacher_probs=tp_i,
                teacher_val_probs=tv_i,
                teacher_pwin=tpw_i,
                student_old_logp=slp_i,
                slot_id=slot_id,
                prev_eng_action=pea_i,
                total_floor=max(1, int(tr.facts_list[i].total_floor)),
            )
        )
    return targets.outcome


def save_eera_checkpoint(
    path: Path,
    net: EERANetwork,
    ema_net: EERANetwork,
    optimizer: torch.optim.Optimizer | None,
    update: int,
    global_steps: int,
    best_dev_score: tuple[float, float, float],
    train_cfg: TrainConfig,
    extra_metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "format_version": 1,
        "arch": "EERA_V5.3",
        "update": update,
        "global_steps": global_steps,
        "best_dev_score": list(best_dev_score),
        "model_config": asdict(net.cfg),
        "train_config": asdict(train_cfg),
        "model_state_dict": net.state_dict(),
        "ema_state_dict": ema_net.state_dict(),
        "metrics": extra_metrics or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_compact_fp16_weights(
    path: Path,
    net: EERANetwork,
    ema_net: EERANetwork,
    *,
    update: int = 0,
    global_steps: int = 0,
    meta: dict[str, Any] | None = None,
) -> None:
    """Save compact (~155 MiB dual or ~79 MiB single) fp16 state dicts for fast 2s multi-GPU sync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    m_fp16 = {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in net.state_dict().items()}
    e_fp16 = {k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu()) for k, v in ema_net.state_dict().items()}
    payload = {
        "format_version": 2,
        "arch": "EERA_V5.3_FP16_SYNC",
        "update": update,
        "global_steps": global_steps,
        "model_config": asdict(net.cfg),
        "model_fp16": m_fp16,
        "ema_fp16": e_fp16,
        "meta": meta or {},
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def save_ema_only_fp16(path: Path, ema_net: EERANetwork) -> None:
    """Save single-dict (~76.5 MiB) EMA weights in fp16 for 2x faster sharded evaluation uploads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    e_fp16 = {
        k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
        for k, v in ema_net.state_dict().items()
    }
    payload = {
        "format_version": 2,
        "arch": "EERA_V5.3_EMA_FP16",
        "model_config": asdict(ema_net.cfg),
        "ema_fp16": e_fp16,
    }
    tmp = path.with_suffix(".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_any_state_dicts(
    path: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    """Load ``(model_state_dict_fp32, ema_state_dict_fp32, ckpt_meta)`` from full or fp16-compact .pt."""
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    if "model_fp16" in ck:
        m_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model_fp16"].items()}
        e_raw = ck.get("ema_fp16", ck["model_fp16"])
        e_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in e_raw.items()}
    elif "ema_fp16" in ck:
        e_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["ema_fp16"].items()}
        m_sd = e_sd
    else:
        m_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in ck["model_state_dict"].items()}
        e_raw = ck.get("ema_state_dict", ck["model_state_dict"])
        e_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in e_raw.items()}
    return m_sd, e_sd, ck


def merge_v6_win_vault_files(
    master_vault_path: str | Path,
    incoming_paths: Sequence[str | Path],
    *,
    blacklist: frozenset[str] | None = None,
    max_per_bucket: int = 2400,
) -> dict[str, int]:
    """Atomically merge multiple worker 9-bucket Pure-Win Vault files on disk with 0-leakage seed filtering."""
    dst = Path(master_vault_path)
    shield = blacklist if blacklist is not None else load_all_benchmark_seeds()
    buckets: dict[str, list[RolloutTransition]] = {b: [] for b in V6_VAULT_BUCKETS}
    seen_uids: dict[str, set[str]] = {b: set() for b in V6_VAULT_BUCKETS}

    all_srcs: list[Path] = []
    if dst.is_file():
        all_srcs.append(dst)
    for p in incoming_paths:
        pp = Path(p)
        if pp.is_file() and pp.resolve() != dst.resolve():
            all_srcs.append(pp)

    for sp in all_srcs:
        try:
            payload = torch.load(sp, map_location="cpu", weights_only=False)
        except Exception:
            continue
        raw_b = payload.get("buckets", {}) if isinstance(payload, dict) else {}
        for b_name in V6_VAULT_BUCKETS:
            for item in raw_b.get(b_name, ()):
                if not isinstance(item, RolloutTransition):
                    continue
                uid = str(getattr(item, "ep_uid", "") or "")
                if uid:
                    seed_part = canonical_seed(uid.split(":", 1)[0])
                    if seed_part in shield:
                        continue
                    if uid in seen_uids[b_name]:
                        continue
                    seen_uids[b_name].add(uid)
                buckets[b_name].append(item)

    trimmed: dict[str, list[RolloutTransition]] = {}
    counts: dict[str, int] = {}
    for b_name in V6_VAULT_BUCKETS:
        trimmed[b_name] = buckets[b_name][-max_per_bucket:]
        counts[b_name] = len(trimmed[b_name])

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst.with_suffix(".tmp.pt")
    torch.save(
        {
            "format_version": 1,
            "arch": "EERA_V6_PURE_WIN_VAULT",
            "max_per_bucket": max_per_bucket,
            "buckets": trimmed,
            "counts": counts,
        },
        tmp_p,
    )
    tmp_p.replace(dst)
    return counts


class PersistentGPUTrainer:
    """Warm persistent multi-env GPU PPO engine supporting multi-round DiLoCo & warm evaluation."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.rng_np = np.random.default_rng(cfg.seed + 999)

        self.run_dir = Path(cfg.run_dir)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.eval_dir = self.run_dir / "eval"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"

        self.cat = get_default_eera_catalog()
        spire_vocab = Vocab.load(self.cat.vocab_dir / "vocab.json")
        self.room_ids = RoomIds.from_vocab(spire_vocab)

        self.blacklist = load_all_benchmark_seeds()
        print(
            f"[EERA Trainer] Loaded {len(self.blacklist):,} shielded official A10 benchmark seeds (0-leakage physical isolation).",
            flush=True,
        )

        init_fixed_char = (
            cfg.active_lora_char.upper()
            if (cfg.enable_v7_lora and cfg.active_lora_char and cfg.active_lora_char.upper() in PLAYABLE_CHARACTERS)
            else None
        )
        self.sampler = LineupAndSeedSampler(
            blacklist=self.blacklist,
            coop_prob=0.0 if init_fixed_char is not None else cfg.coop_prob,
            hard_replay_prob=cfg.hard_replay_prob,
            character_weights=cfg.character_weights,
            rng_seed=cfg.seed,
            enable_v6=cfg.enable_v6,
            fixed_solo_char=init_fixed_char,
        )

        self.dev = torch.device(cfg.device)
        mcfg = EERAModelConfig(
            d_model=cfg.d_model,
            num_identities=self.cat.num_identities,
            local_layers=cfg.local_layers,
            team_layers=cfg.team_layers,
            decoder_layers=cfg.decoder_layers,
            enable_v6_adapters=bool(cfg.enable_v6),
            enable_v7_lora=bool(cfg.enable_v7_lora),
            lora_rank=int(cfg.lora_rank),
            lora_alpha=float(cfg.lora_alpha),
        )
        self.net = EERANetwork(mcfg).to(self.dev)
        self.ema_net = copy.deepcopy(self.net).to(self.dev)
        self.ema_net.requires_grad_(False)
        self.ema_net.eval()

        self.active_lora_char: str | None = None
        self._net_params: list[torch.Tensor] = list(self.net.parameters())
        self._ema_params: list[torch.Tensor] = list(self.ema_net.parameters())
        self._net_buffers: list[torch.Tensor] = [
            b for n, b in self.net.named_buffers() if not n.startswith("_v7_")
        ]
        self._ema_buffers: list[torch.Tensor] = [
            b for n, b in self.ema_net.named_buffers() if not n.startswith("_v7_")
        ]
        self.optimizer: torch.optim.Optimizer = self._build_optimizer_for_trainable(cfg.lr)

        self.cur_update = 0
        self.global_steps = 0
        self.best_dev_score: tuple[float, float, float] = (-1.0, -1.0, -1.0)

        if cfg.resume and Path(cfg.resume).is_file():
            m_sd, e_sd, ck = load_any_state_dicts(cfg.resume, device=self.dev)
            # In V7 frozen-trunk LoRA mode, anchor BOTH net and ema_net trunks identically to champion e_sd
            src_net_sd = e_sd if (cfg.enable_v7_lora and not any("v7_lora_" in k for k in m_sd)) else m_sd
            self.net.load_state_dict(align_state_dict_to_network(self.net, src_net_sd))
            self.ema_net.load_state_dict(align_state_dict_to_network(self.ema_net, e_sd))
            if "optimizer_state_dict" in ck and not cfg.enable_v7_lora:
                try:
                    self.optimizer.load_state_dict(ck["optimizer_state_dict"])
                except Exception:
                    pass
            self.cur_update = int(ck.get("update", 0))
            self.global_steps = int(ck.get("global_steps", 0))
            bds = ck.get("best_dev_score", [-1.0, -1.0, -1.0])
            self.best_dev_score = (float(bds[0]), float(bds[1]), float(bds[2]))
            print(
                f"[EERA Trainer] Resumed from {cfg.resume} at update={self.cur_update}, steps={self.global_steps:,} "
                f"(enable_v6={cfg.enable_v6}, enable_v7_lora={cfg.enable_v7_lora})",
                flush=True,
            )

        self.use_amp = self.dev.type == "cuda"
        self.use_bf16 = (
            self.use_amp and torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(self.dev)[0] >= 8
        )
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.use_amp and not self.use_bf16))

        self.use_mp_pool = bool(cfg.use_parallel_pool and cfg.num_envs >= 6)
        self.pool: ParallelHostActorPool | None = None
        self.local_hosts: list[Any] = []
        self._thread_exec: concurrent.futures.ThreadPoolExecutor | None = None
        self.teacher_client: MacroTeacherClient | None = None
        self.flags = default_host_reset_flags()
        self.slots: list[_SlotTrajectory] = []
        self.ep_stats_window: deque[dict[str, Any]] = deque(maxlen=250)
        self.per_char_floors: dict[str, deque[int]] = {c: deque(maxlen=80) for c in PLAYABLE_CHARACTERS}
        self.winning_demo_buf: deque[RolloutTransition] = deque(maxlen=28000)
        self.v6_win_vault: dict[str, deque[RolloutTransition]] = {
            b: deque(maxlen=2400) for b in V6_VAULT_BUCKETS
        }
        self._v6_win_uids: dict[str, set[str]] = {b: set() for b in V6_VAULT_BUCKETS}
        self._v6_win_ep_seq: int = 0
        self._last_stu_demo_probs: dict[int, np.ndarray | None] = {}
        self._last_teacher_val_probs: dict[int, np.ndarray | None] = {}
        self._last_teacher_pwin: dict[int, float | None] = {}
        self._wave_char_offset: int = int(cfg.seed % len(PLAYABLE_CHARACTERS))

        if cfg.enable_v7_lora and cfg.active_lora_char:
            self.set_v7_active_character(cfg.active_lora_char, reset_envs=False)

        n_params = sum(p.numel() for p in self.net.parameters())
        n_trainable = sum(p.numel() for p in self.net.parameters() if p.requires_grad)
        if self.use_mp_pool:
            self.pool = ParallelHostActorPool(
                cfg.num_envs,
                num_actor_procs=cfg.num_actor_procs,
                host_dir=cfg.host_dir,
                dotnet_bin=cfg.dotnet_bin,
                num_attr_buckets=self.net.cfg.num_attr_buckets,
            )
            print(
                f"[EERA Trainer] Device={self.dev} | Params={n_params/1e6:.2f}M (Trainable={n_trainable/1e6:.2f}M, "
                f"ActiveLoRA={self.active_lora_char}) | Envs={cfg.num_envs} "
                f"(ActorProcs={self.pool.num_actor_procs}, PingPongCohorts={len(self.pool.cohorts)}, V6={cfg.enable_v6}, V7={cfg.enable_v7_lora})",
                flush=True,
            )
            self._reset_all_mp_slots()
        else:
            self.local_hosts = [
                make_host_process(host_dir=cfg.host_dir, dotnet_bin=cfg.dotnet_bin, name=f"train_host_{i}", processor_count=1)
                for i in range(cfg.num_envs)
            ]
            self._thread_exec = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, cfg.num_envs))
            print(
                f"[EERA Trainer] Device={self.dev} | Params={n_params/1e6:.2f}M (Trainable={n_trainable/1e6:.2f}M, "
                f"ActiveLoRA={self.active_lora_char}) | Envs={cfg.num_envs} (Threaded, V6={cfg.enable_v6}, V7={cfg.enable_v7_lora})",
                flush=True,
            )
            self.slots = [self._reset_local_slot(s) for s in range(cfg.num_envs)]

    def _build_optimizer_for_trainable(self, lr: float) -> torch.optim.Optimizer:
        ema_by_name = dict(self.ema_net.named_parameters())
        net_active: list[torch.Tensor] = []
        ema_active: list[torch.Tensor] = []
        decay_params: list[torch.Tensor] = []
        nodecay_params: list[torch.Tensor] = []
        for pname, p in self.net.named_parameters():
            if not p.requires_grad:
                p.grad = None
                continue
            net_active.append(p)
            ema_active.append(ema_by_name[pname])
            if p.ndim < 2 or "ln" in pname or "bias" in pname or "emb" in pname or "bag" in pname or "seed" in pname:
                nodecay_params.append(p)
            else:
                decay_params.append(p)
        self._net_params = net_active
        self._ema_params = ema_active
        groups = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": self.cfg.weight_decay})
        if nodecay_params:
            groups.append({"params": nodecay_params, "weight_decay": 0.0})
        return torch.optim.AdamW(
            groups if groups else [{"params": list(self.net.parameters())[:1], "weight_decay": 0.0}],
            lr=float(lr),
            betas=(0.9, 0.95),
            eps=1e-8,
        )

    def set_v7_active_character(
        self,
        char_name: str | None,
        *,
        unfreeze_top_team_layers: int = 0,
        reset_envs: bool = True,
        lr: float | None = None,
    ) -> int:
        """Physically lock 40.04M trunk & inactive LoRAs, unlocking ONLY ``char_name``'s LoRA parameters."""
        if not self.cfg.enable_v7_lora:
            return sum(p.numel() for p in self.net.parameters() if p.requires_grad)

        norm_ch = char_name.strip().upper() if char_name else None
        prev_ch = self.active_lora_char
        self.active_lora_char = norm_ch
        self.cfg.active_lora_char = norm_ch

        if norm_ch in V7_CHAR_TO_EXPERT:
            active_exps: Sequence[int] | None = (V7_CHAR_TO_EXPERT[norm_ch],)
            self.sampler.fixed_solo_char = norm_ch
            self.sampler.coop_prob = 0.0
            kept_hp = [row for row in self.sampler.hard_pool if row[0] == (norm_ch,)]
            self.sampler.hard_pool.clear()
            self.sampler.hard_pool.extend(kept_hp)
        elif norm_ch == "COOP":
            active_exps = (V7_COOP_EXPERT_IDX,)
            self.sampler.fixed_solo_char = None
            self.sampler.coop_prob = 1.0
        else:
            active_exps = None
            self.sampler.fixed_solo_char = None

        n_tr = configure_v7_trainable_experts(
            self.net,
            active_exps,
            unfreeze_top_team_layers=unfreeze_top_team_layers,
        )
        if prev_ch != norm_ch or len(self._net_params) != sum(1 for p in self.net.parameters() if p.requires_grad):
            self.optimizer = self._build_optimizer_for_trainable(lr if lr is not None else self.cfg.lr)
        elif lr is not None:
            for pg in self.optimizer.param_groups:
                pg["lr"] = float(lr)

        if prev_ch != norm_ch:
            self.ep_stats_window.clear()
            if self.teacher_client is not None:
                want_roles = (norm_ch,) if (norm_ch in V7_CHAR_TO_EXPERT) else PLAYABLE_CHARACTERS
                if tuple(self.teacher_client.loaded_characters) != tuple(want_roles):
                    self.teacher_client.close()
                    self.teacher_client = None
                    if self.dev.type == "cuda":
                        torch.cuda.empty_cache()

        if (reset_envs and prev_ch != norm_ch) or (prev_ch is None and norm_ch is not None) or not self.slots:
            if self.use_mp_pool and self.pool is not None:
                self._reset_all_mp_slots()
            elif self.local_hosts:
                self.slots = [self._reset_local_slot(s) for s in range(self.cfg.num_envs)]
            if self.teacher_client is not None:
                self.teacher_client.reset_slots(None)

        n_tr = sum(p.numel() for p in self._net_params)
        print(
            f"[EERA V7 LoRA] Active expert -> {self.active_lora_char} | Trainable params = {n_tr:,} "
            f"(top_team_unfrozen={unfreeze_top_team_layers})",
            flush=True,
        )
        return n_tr

    def v6_vault_counts(self) -> dict[str, int]:
        return {b: len(self.v6_win_vault[b]) for b in V6_VAULT_BUCKETS}

    def export_v6_win_vault(self, path: str | Path) -> dict[str, int]:
        """Persist 9-bucket Pure-Win Self-Imitation Vault to disk so Colab VM rotations lose 0 wins."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        buckets_out = {b: list(self.v6_win_vault[b]) for b in V6_VAULT_BUCKETS}
        counts = {b: len(v) for b, v in buckets_out.items()}
        tmp_p = dst.with_suffix(".tmp.pt")
        torch.save(
            {
                "format_version": 1,
                "arch": "EERA_V6_PURE_WIN_VAULT",
                "max_per_bucket": 2400,
                "buckets": buckets_out,
                "counts": counts,
            },
            tmp_p,
        )
        tmp_p.replace(dst)
        return counts

    def import_v6_win_vault(self, path: str | Path) -> dict[str, int]:
        """Load & deduplicate 9-bucket Pure-Win Self-Imitation Vault from disk with 0-leakage seed verification."""
        src = Path(path)
        if not src.is_file():
            return self.v6_vault_counts()
        payload = torch.load(src, map_location="cpu", weights_only=False)
        raw_b = payload.get("buckets", {}) if isinstance(payload, dict) else {}
        for b_name in V6_VAULT_BUCKETS:
            dq = self.v6_win_vault[b_name]
            seen = self._v6_win_uids[b_name]
            for item in raw_b.get(b_name, ()):
                if not isinstance(item, RolloutTransition):
                    continue
                uid = str(getattr(item, "ep_uid", "") or "")
                if uid:
                    seed_part = canonical_seed(uid.split(":", 1)[0])
                    if seed_part in self.blacklist:
                        continue
                    if uid in seen:
                        continue
                    seen.add(uid)
                dq.append(item)
            # Keep UID set bounded to active deque contents
            if len(seen) > 4800:
                self._v6_win_uids[b_name] = {it.ep_uid for it in dq if it.ep_uid}
        return self.v6_vault_counts()

    def _ensure_macro_teacher(self, want_active: bool) -> MacroTeacherClient | None:
        """Start isolated 6-role (or 1-role V7 Stage 1) MacroTeacherWorker; close & free VRAM when inactive."""
        if not want_active:
            if self.teacher_client is not None:
                print("[EERA Trainer] teacher inactive -> shutting down MacroTeacherWorker & freeing VRAM.", flush=True)
                self.teacher_client.close()
                self.teacher_client = None
                if self.dev.type == "cuda":
                    torch.cuda.empty_cache()
            return None

        want_only: tuple[str, ...] | None = (
            (self.active_lora_char,)
            if (self.cfg.enable_v7_lora and self.active_lora_char in V7_CHAR_TO_EXPERT)
            else None
        )
        if self.teacher_client is not None:
            if want_only is None or tuple(self.teacher_client.loaded_characters) == want_only:
                return self.teacher_client
            self.teacher_client.close()
            self.teacher_client = None
            if self.dev.type == "cuda":
                torch.cuda.empty_cache()

        tdir = resolve_default_teachers_dir(self.cfg.teachers_dir)
        if tdir is None:
            print(
                f"[EERA Trainer Warning] teacher requested, "
                "but no 6-teacher directory found; proceeding without teacher KL.",
                flush=True,
            )
            return None

        self.teacher_client = MacroTeacherClient(
            tdir,
            device=str(self.dev),
            host_dir=self.cfg.host_dir,
            chunk_size=192,
            only_roles=want_only,
        )
        print(
            f"[EERA Trainer] MacroTeacherWorker READY on {self.dev} from {tdir} "
            f"(roles={self.teacher_client.loaded_characters})",
            flush=True,
        )
        return self.teacher_client

    def _reset_all_mp_slots(self) -> None:
        assert self.pool is not None
        slot_to_cohort: dict[int, int] = {}
        for c_idx, w_list in enumerate(self.pool.cohorts):
            for w in w_list:
                s0, s1 = self.pool.slot_ranges[w]
                for gs in range(s0, s1):
                    slot_to_cohort[gs] = c_idx
        specs = []
        for gs in range(self.cfg.num_envs):
            c_idx = slot_to_cohort.get(gs, 0)
            # 75% of each cohort starts homogeneous for 6x faster online teacher pass; 25% unrestricted mixed Co-op
            use_homo = (gs % 4 != 3)
            c_char = PLAYABLE_CHARACTERS[(self._wave_char_offset + self.cur_update * 2 + c_idx) % len(PLAYABLE_CHARACTERS)]
            chars, s_str, _ = self.sampler.sample_episode_spec(allowed_chars=(c_char,) if use_homo else None)
            specs.append((chars, s_str, self.cfg.ascension, self.cfg.max_decisions_per_seat))
        inits = self.pool.reset_train_all(specs)
        self._wave_char_offset = (self._wave_char_offset + 2) % len(PLAYABLE_CHARACTERS)
        self.slots = [
            _SlotTrajectory(
                characters=it.characters,
                seed=it.seed,
                n_seats=it.n_seats,
                cur_encoded=it.encoded,
                cur_facts=it.facts,
                encoded_steps=[],
                facts_list=[],
                action_indices=[],
                logps=[],
                values=[],
                cur_macro_payload=it.macro_payload,
                macro_payloads=[],
            )
            for it in inits
        ]

    def _reset_local_slot(self, slot: int) -> _SlotTrajectory:
        while True:
            chars, s_str, _ = self.sampler.sample_episode_spec()
            cids = character_ids(chars, self.cat)
            cap = self.cfg.max_decisions_per_seat * len(cids)
            try:
                f0 = self.local_hosts[slot].reset_with(
                    ResetCmd(
                        characters=cids,
                        ascension=self.cfg.ascension,
                        seed=seed_to_wire(s_str),
                        flags=self.flags,
                        max_decisions=cap,
                    )
                )
            except (HostError, OSError):
                continue
            if not f0.is_terminal:
                guard = ActionCycleGuard()
                allowed = guard.observe(f0)
                obs = build_eera_from_host_frame(f0, self.cat, validate=False)
                hist0 = np.zeros((V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32)
                enc = encode_observation(
                    obs,
                    self.cat,
                    self.net.cfg.num_attr_buckets,
                    allowed_mask=allowed,
                    v6_hist_seq=hist0.copy(),
                )
                mp0 = bytes(f0.payload)
                return _SlotTrajectory(
                    characters=chars,
                    seed=s_str,
                    n_seats=len(cids),
                    cur_encoded=enc,
                    cur_facts=frame_facts(f0),
                    encoded_steps=[],
                    facts_list=[],
                    action_indices=[],
                    logps=[],
                    values=[],
                    cur_macro_payload=mp0,
                    macro_payloads=[],
                    frame=f0,
                    local_obs=obs,
                    local_hist=hist0,
                    guard=guard,
                    total_decisions=0,
                )

    def sync_weights_from_file(self, weights_path: str | Path) -> None:
        """Load new master DiLoCo / V7 weights into ``net`` and ``ema_net`` without restarting SpireHosts."""
        m_sd, e_sd, _ = load_any_state_dicts(weights_path, device=self.dev)
        src_net_sd = e_sd if (self.cfg.enable_v7_lora and not any("v7_lora_" in k for k in m_sd)) else m_sd
        self.net.load_state_dict(align_state_dict_to_network(self.net, src_net_sd))
        self.ema_net.load_state_dict(align_state_dict_to_network(self.ema_net, e_sd))
        for tr in self.slots:
            tr.clear_accumulated()

    def evaluate_jobs_warm(
        self,
        jobs: Sequence[EvalJob],
        *,
        use_ema: bool = True,
        temperature: float = 0.0,
        max_decisions_per_seat: int = 2200,
    ) -> dict[str, Any]:
        """Evaluate ``jobs`` using standalone ``ema_net`` (zero teacher!) on the warm SpireHost pool."""
        eval_net = self.ema_net if use_ema else self.net
        if self.pool is not None:
            rep = self.pool.evaluate_jobs(
                eval_net,
                jobs,
                device=self.dev,
                temperature=temperature,
                max_decisions_per_seat=max_decisions_per_seat,
            )
            self._reset_all_mp_slots()
            if self.teacher_client is not None:
                self.teacher_client.reset_slots(None)
            return rep
        else:
            rep = evaluate_jobs_on_hosts(
                eval_net,
                jobs,
                device=self.dev,
                num_envs=len(self.local_hosts),
                temperature=temperature,
                max_decisions_per_seat=max_decisions_per_seat,
                catalog=self.cat,
                external_hosts=self.local_hosts,
            )
            self.slots = [self._reset_local_slot(s) for s in range(self.cfg.num_envs)]
            if self.teacher_client is not None:
                self.teacher_client.reset_slots(None)
            return rep

    def _harvest_winning_episode(self, tr: _SlotTrajectory, stats: dict[str, Any]) -> None:
        """Harvest winning trajectories:
        - When ``enable_v6 == True``: 9-Bucket Pure-Win Self-Imitation Vault (admits ONLY true A10 victories ``win == True``!).
        - When ``enable_v6 == False``: legacy V5.7 teacher demo replay buffer.
        """
        if self.cfg.enable_v6:
            if tr.ep_demo_cache is not None:
                tr.ep_demo_cache.clear()
            if tr.ep_v6_cache is None or not tr.ep_v6_cache:
                return
            is_win = bool(stats.get("win", 0))
            ep_seed = canonical_seed(str(stats.get("seed", "")))
            if (not is_win) or (ep_seed in self.blacklist):
                tr.ep_v6_cache.clear()
                return

            tot_fl = int(stats.get("floor", 51))
            chars = tuple(stats.get("characters", tr.characters))
            b_name = role_bucket_for_characters(chars)
            self._v6_win_ep_seq += 1
            ep_prefix = f"{ep_seed}:{'+'.join(chars)}:{self.cfg.seed}:{self._v6_win_ep_seq}"

            kept_v6: list[tuple[int, EncodedObs, np.ndarray, int]] = []
            for st_idx, (enc_d, sp_d, fl_d) in enumerate(tr.ep_v6_cache):
                if (
                    enc_d.is_macro
                    or fl_d >= 31
                    or (13 <= fl_d <= 17)
                    or float(self.rng_np.random()) < 0.45
                ):
                    kept_v6.append((st_idx, enc_d, sp_d, fl_d))
            if len(kept_v6) > 360:
                idxs = self.rng_np.choice(len(kept_v6), size=360, replace=False)
                kept_v6 = [kept_v6[int(k)] for k in sorted(idxs)]

            dq = self.v6_win_vault[b_name]
            seen = self._v6_win_uids[b_name]
            for st_idx, enc_d, sp_d, fl_d in kept_v6:
                uid = f"{ep_prefix}:{st_idx}"
                if uid in seen:
                    continue
                seen.add(uid)
                rem_fl = max(0.0, float(tot_fl - fl_d)) / 20.0
                a_star = int(np.argmax(sp_d))
                dq.append(
                    RolloutTransition(
                        encoded=enc_d,
                        action_idx=a_star,
                        old_logp=0.0,
                        old_value=0.88,
                        advantage=0.0,
                        value_target=0.0,
                        is_macro=enc_d.is_macro,
                        n_legal=max(2, int(enc_d.act_allowed.sum())),
                        win_target=1.0,
                        win_mask=False,
                        floors_target=rem_fl,
                        floors_mask=False,
                        hp_target=0.0,
                        hp_mask=False,
                        macro_payload=None,
                        teacher_probs=sp_d,
                        student_old_logp=0.0,
                        is_replay_demo=True,
                        total_floor=fl_d,
                        ep_uid=uid,
                    )
                )
            if len(seen) > 4800:
                self._v6_win_uids[b_name] = {it.ep_uid for it in dq if it.ep_uid}
            tr.ep_v6_cache.clear()
            return

        if tr.ep_demo_cache is None or not tr.ep_demo_cache:
            return
        is_win = bool(stats.get("win", 0))
        tot_fl = int(stats.get("floor", 0))
        if not (is_win or tot_fl >= 34):
            tr.ep_demo_cache.clear()
            return

        v_ret = 0.85 if is_win else 0.35
        w_lbl = 1.0 if is_win else 0.0
        kept_demos: list[tuple[EncodedObs, np.ndarray, int]] = []
        for enc_d, tp_d, fl_d in tr.ep_demo_cache:
            if enc_d.is_macro or fl_d >= 25 or float(self.rng_np.random()) < 0.35:
                kept_demos.append((enc_d, tp_d, fl_d))
        if len(kept_demos) > 420:
            idxs = self.rng_np.choice(len(kept_demos), size=420, replace=False)
            kept_demos = [kept_demos[int(k)] for k in sorted(idxs)]

        for enc_d, tp_d, fl_d in kept_demos:
            rem_fl = max(0.0, float(tot_fl - fl_d)) / 20.0
            a_star = int(np.argmax(tp_d))
            self.winning_demo_buf.append(
                RolloutTransition(
                    encoded=enc_d,
                    action_idx=a_star,
                    old_logp=0.0,
                    old_value=v_ret,
                    advantage=0.0,
                    value_target=v_ret,
                    is_macro=enc_d.is_macro,
                    n_legal=max(2, int(enc_d.act_allowed.sum())),
                    win_target=w_lbl,
                    win_mask=True,
                    floors_target=rem_fl,
                    floors_mask=True,
                    hp_target=0.0,
                    hp_mask=False,
                    macro_payload=None,
                    teacher_probs=tp_d,
                    student_old_logp=0.0,
                    is_replay_demo=True,
                )
            )
        tr.ep_demo_cache.clear()

    def _record_finished_episode(self, stats: dict[str, Any], dropped: bool) -> None:
        chars = tuple(stats["characters"])
        is_win = bool(stats["win"])
        tot_fl = int(stats["floor"])
        self.sampler.record_outcome(chars, str(stats["seed"]), is_win, tot_fl)
        if not dropped:
            self.ep_stats_window.append(stats)
            if len(chars) == 1 and chars[0] in self.per_char_floors:
                self.per_char_floors[chars[0]].append(tot_fl)

    @torch.no_grad()
    def _infer_and_sample_slots(
        self,
        slot_indices: Sequence[int],
        *,
        cur_dagger_beta: float = 0.0,
        cur_full_kl: float = 0.0,
    ) -> list[tuple[int, int, float, float, float, np.ndarray | None]]:
        """Run 1 batched GPU student pass (+ online teacher pass for DAgger or V7 Stage 1 Dual Kickstart)."""
        encs = [self.slots[s].cur_encoded for s in slot_indices]
        batch_t = collate_encoded_observations(encs, device=self.dev)
        with torch.autocast(device_type=self.dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.net(batch_t)

        logits_np = out.action_logits.float().cpu().numpy()
        values_np = out.value.float().cpu().numpy()

        beta = max(0.0, min(1.0, float(cur_dagger_beta)))
        t_kl_by_bi: dict[int, np.ndarray] = {}
        t_act_by_bi: dict[int, np.ndarray] = {}
        for s in slot_indices:
            self._last_teacher_val_probs[s] = None
            self._last_teacher_pwin[s] = None

        if self.cfg.v7_stage1_distill and (cur_full_kl > 0.0 or beta > 0.0):
            t_client = self._ensure_macro_teacher(True)
            if t_client is not None:
                s1_bis = [
                    b_i
                    for b_i, s in enumerate(slot_indices)
                    if self.slots[s].cur_macro_payload is not None
                ]
                if s1_bis:
                    raws = [self.slots[slot_indices[b_i]].cur_macro_payload for b_i in s1_bis]
                    masks = [encs[b_i].act_allowed for b_i in s1_bis]
                    sids = [slot_indices[b_i] for b_i in s1_bis]
                    prev_acts = [self.slots[slot_indices[b_i]].prev_engine_action for b_i in s1_bis]
                    kl_sub, act_sub, vd_sub, pw_sub = t_client.predict_stage1_targets_batch(
                        raws,  # type: ignore[arg-type]
                        masks,
                        combat_kl_temperature=self.cfg.v7_combat_kl_temp,
                        macro_kl_temperature=self.cfg.v7_macro_kl_temp,
                        act_temperature=self.cfg.dagger_act_temp,
                        slot_ids=sids,
                        prev_actions=prev_acts,
                    )
                    for b_i, kv, av, vdv, pwv in zip(s1_bis, kl_sub, act_sub, vd_sub, pw_sub):
                        s_slot = slot_indices[b_i]
                        if int(encs[b_i].act_allowed.sum()) >= 2:
                            t_kl_by_bi[b_i] = kv
                        if beta > 0.0 and self.slots[s_slot].teacher_drives:
                            t_act_by_bi[b_i] = av
                        self._last_teacher_val_probs[s_slot] = vdv
                        self._last_teacher_pwin[s_slot] = float(pwv)
        elif beta > 0.0 and self.teacher_client is not None:
            t_bis = [
                b_i
                for b_i, s in enumerate(slot_indices)
                if self.slots[s].teacher_drives
                and self.slots[s].cur_macro_payload is not None
                and int(encs[b_i].act_allowed.sum()) >= 2
            ]
            if t_bis:
                raws = [self.slots[slot_indices[b_i]].cur_macro_payload for b_i in t_bis]
                masks = [encs[b_i].act_allowed for b_i in t_bis]
                sids = [slot_indices[b_i] for b_i in t_bis]
                prev_acts = [self.slots[slot_indices[b_i]].prev_engine_action for b_i in t_bis]
                kl_sub, act_sub = self.teacher_client.predict_dual_probs_batch(
                    raws,  # type: ignore[arg-type]
                    masks,
                    kl_temperature=self.cfg.teacher_temp,
                    act_temperature=self.cfg.dagger_act_temp,
                    slot_ids=sids,
                    prev_actions=prev_acts,
                )
                for b_i, kv, av in zip(t_bis, kl_sub, act_sub):
                    t_kl_by_bi[b_i] = kv
                    t_act_by_bi[b_i] = av

        decisions: list[tuple[int, int, float, float, float, np.ndarray | None]] = []
        for b_i, s in enumerate(slot_indices):
            enc = encs[b_i]
            n_a = len(enc.act_rows)
            allow = enc.act_allowed[:n_a]
            n_legal = int(allow.sum())
            row_logits = logits_np[b_i, :n_a].astype(np.float64)
            row_logits = np.where(allow, row_logits, -1e9)
            row_logits -= np.max(row_logits)
            exp_l = np.where(allow, np.exp(np.clip(row_logits, -60.0, 0.0)), 0.0)
            sum_exp = float(np.sum(exp_l))
            if sum_exp <= 0.0 or not np.isfinite(sum_exp):
                probs_s = allow.astype(np.float64) / max(1.0, float(n_legal))
            else:
                probs_s = exp_l / sum_exp

            t_kl_vec: np.ndarray | None = t_kl_by_bi.get(b_i) if (cur_full_kl > 0.0 and n_legal >= 2) else None
            if b_i in t_act_by_bi:
                p_t_act = np.where(allow, t_act_by_bi[b_i].astype(np.float64), 0.0)
                s_beh = float(p_t_act.sum())
                pi_beh = (p_t_act / s_beh) if (s_beh > 0.0 and np.isfinite(s_beh)) else probs_s
            elif self.cfg.v7_stage1_distill and n_legal >= 2:
                # Crisp combat execution (0.55) to reach Act 3 Bosses + diverse macro exploration (0.85) for multi-archetype DAgger!
                stu_temp = 0.85 if enc.is_macro else 0.55
                sh_logits = np.where(allow, row_logits / stu_temp, -1e9)
                sh_logits -= np.max(sh_logits)
                sh_exp = np.where(allow, np.exp(np.clip(sh_logits, -60.0, 0.0)), 0.0)
                sh_sum = float(sh_exp.sum())
                pi_beh = (sh_exp / sh_sum) if (sh_sum > 0.0 and np.isfinite(sh_sum)) else probs_s
            elif (cur_full_kl > 0.0 or self.cfg.enable_v6) and n_legal >= 2:
                # Near-greedy student rollout (T=0.20 in V6, T=0.22 in V5.7) so student reaches Act 3 Double Boss matching T=0.0 eval!
                stu_temp = 0.20 if self.cfg.enable_v6 else 0.22
                sh_logits = np.where(allow, row_logits / stu_temp, -1e9)
                sh_logits -= np.max(sh_logits)
                sh_exp = np.where(allow, np.exp(np.clip(sh_logits, -60.0, 0.0)), 0.0)
                sh_sum = float(sh_exp.sum())
                pi_beh = (sh_exp / sh_sum) if (sh_sum > 0.0 and np.isfinite(sh_sum)) else probs_s
            else:
                pi_beh = probs_s

            a_idx = int(self.rng_np.choice(n_a, p=pi_beh))
            # Cache entropy-preserving (0.82 * natural T=1.0 + 0.18 * winning_action) target for V6 Pure-Win Vault (zero logit explosion!)
            if self.cfg.enable_v6 and (not self.cfg.v7_stage1_distill) and n_legal >= 2:
                v6_targ = 0.82 * probs_s
                v6_targ[a_idx] += 0.18
                v6_tsum = float(np.sum(v6_targ))
                self._last_stu_demo_probs[s] = (
                    (v6_targ / v6_tsum).astype(np.float32)
                    if (v6_tsum > 0.0 and np.isfinite(v6_tsum))
                    else probs_s.astype(np.float32)
                )
            else:
                self._last_stu_demo_probs[s] = None
            eng_row = int(enc.act_rows[a_idx])
            beh_lp = math.log(max(1e-12, float(pi_beh[a_idx])))
            stu_lp = math.log(max(1e-12, float(probs_s[a_idx])))
            self.slots[s].prev_engine_action = eng_row
            decisions.append((a_idx, eng_row, beh_lp, stu_lp, float(values_np[b_i]), t_kl_vec))
        return decisions

    @torch.no_grad()
    def _bootstrap_flush_slots(
        self,
        slot_list: Sequence[int],
        reward_cfg: RewardConfig,
        rollout_buf: list[RolloutTransition],
    ) -> None:
        if not slot_list:
            return
        boot_batch = collate_encoded_observations([self.slots[s].cur_encoded for s in slot_list], device=self.dev)
        with torch.autocast(device_type=self.dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
            boot_vals = self.net(boot_batch).value.float().cpu().numpy()
        for i_b, s in enumerate(slot_list):
            tr = self.slots[s]
            _flush_slot_segment(
                tr,
                tr.cur_facts,
                is_episode_end=False,
                bootstrap_val=float(boot_vals[i_b]),
                room_ids=self.room_ids,
                reward_cfg=reward_cfg,
                cfg=self.cfg,
                out_buffer=rollout_buf,
                slot_id=s,
            )
            tr.clear_accumulated()

    @torch.no_grad()
    def _collect_rollout_mp_pingpong(
        self,
        steps_target: int,
        reward_cfg: RewardConfig,
        capture_macro_offline: bool,
        *,
        cur_dagger_beta: float = 0.0,
        cur_full_kl: float = 0.0,
    ) -> list[RolloutTransition]:
        """Collect ``>= steps_target`` transitions using 2-cohort Ping-Pong GPU/SpireHost overlap."""
        assert self.pool is not None
        self.net.eval()
        rollout_buf: list[RolloutTransition] = []
        # Use rolling segment horizon during Full-KL/DAgger so 1,400-step 51-floor runs update every ~35s!
        ep_complete = bool(self.cfg.episode_complete_rollout) and (cur_full_kl <= 0.0 and cur_dagger_beta <= 0.0)
        max_dispatch = (
            max(steps_target * 2, steps_target + self.cfg.num_envs * 150)
            if (ep_complete and steps_target >= 512)
            else (steps_target * 2 if ep_complete else steps_target)
        )

        n_cohorts = len(self.pool.cohorts)
        cohort_slots: list[list[int]] = []
        for c_idx in range(n_cohorts):
            c_s: list[int] = []
            for w in self.pool.cohorts[c_idx]:
                s0, s1 = self.pool.slot_ranges[w]
                c_s.extend(range(s0, s1))
            cohort_slots.append(c_s)

        def _dispatch_cohort(c_idx: int) -> None:
            s_list = cohort_slots[c_idx]
            prev_before = [self.slots[s].prev_engine_action for s in s_list]
            decs = self._infer_and_sample_slots(
                s_list,
                cur_dagger_beta=cur_dagger_beta,
                cur_full_kl=cur_full_kl,
            )
            per_w: dict[int, list[tuple[int, int, int, tuple[str, ...], str, int, int]]] = {
                w: [] for w in self.pool.cohorts[c_idx]  # type: ignore[union-attr]
            }
            cursor = 0
            for w in self.pool.cohorts[c_idx]:  # type: ignore[union-attr]
                s0, s1 = self.pool.slot_ranges[w]  # type: ignore[union-attr]
                for local_j, g_slot in enumerate(range(s0, s1)):
                    a_idx, eng_row, beh_lp, stu_lp, val, t_kl_vec = decs[cursor]
                    pea_prev = prev_before[cursor]
                    cursor += 1
                    tr = self.slots[g_slot]
                    tr.encoded_steps.append(tr.cur_encoded)
                    tr.facts_list.append(tr.cur_facts)
                    tr.action_indices.append(a_idx)
                    tr.logps.append(beh_lp)
                    assert tr.student_logps is not None
                    tr.student_logps.append(stu_lp)
                    tr.values.append(val)
                    assert tr.teacher_probs_steps is not None
                    tr.teacher_probs_steps.append(t_kl_vec)
                    if tr.teacher_val_steps is not None:
                        tr.teacher_val_steps.append(self._last_teacher_val_probs.get(g_slot))
                    if tr.teacher_pwin_steps is not None:
                        tr.teacher_pwin_steps.append(self._last_teacher_pwin.get(g_slot))
                    assert tr.prev_eng_actions is not None
                    tr.prev_eng_actions.append(pea_prev)
                    if (not self.cfg.v7_stage1_distill) and t_kl_vec is not None and tr.ep_demo_cache is not None:
                        tr.ep_demo_cache.append((tr.cur_encoded, t_kl_vec, int(tr.cur_facts.total_floor)))
                    if self.cfg.enable_v6 and (not self.cfg.v7_stage1_distill) and tr.ep_v6_cache is not None:
                        sp_v6 = self._last_stu_demo_probs.get(g_slot)
                        if sp_v6 is not None:
                            tr.ep_v6_cache.append((tr.cur_encoded, sp_v6, int(tr.cur_facts.total_floor)))
                    assert tr.macro_payloads is not None
                    n_leg = int(tr.cur_encoded.act_allowed.sum())
                    keep_raw = (not self.cfg.v7_stage1_distill) and (t_kl_vec is None) and (
                        (cur_full_kl > 0.0) or (n_leg >= 2 and capture_macro_offline and tr.cur_encoded.is_macro)
                    )
                    tr.macro_payloads.append(tr.cur_macro_payload if keep_raw else None)
                    self.global_steps += 1
                    if self.sampler.char_probs is not None and c_idx == 1 and (self.cur_update % 2 == 1):
                        cohort_wave_char = PLAYABLE_CHARACTERS[int(np.argmax(self.sampler.char_probs))]
                    else:
                        cohort_wave_char = PLAYABLE_CHARACTERS[
                            (self._wave_char_offset + self.cur_update * 2 + c_idx) % len(PLAYABLE_CHARACTERS)
                        ]
                    use_homo_rep = (g_slot % 4 != 3) and (
                        (cur_full_kl > 0.0) or (cur_dagger_beta > 0.0 and tr.teacher_drives)
                    )
                    rep_chars, rep_seed, _ = self.sampler.sample_episode_spec(
                        allowed_chars=(cohort_wave_char,) if use_homo_rep else None
                    )
                    per_w[w].append(
                        (
                            local_j,
                            a_idx,
                            eng_row,
                            rep_chars,
                            rep_seed,
                            self.cfg.ascension,
                            self.cfg.max_decisions_per_seat,
                        )
                    )
            self.pool.send_cohort_step(c_idx, per_w)  # type: ignore[union-attr]

        def _complete_cohort(c_idx: int) -> int:
            replies = self.pool.recv_cohort_step(c_idx)  # type: ignore[union-attr]
            n_completed_steps = 0
            for w in self.pool.cohorts[c_idx]:  # type: ignore[union-attr]
                s0, _ = self.pool.slot_ranges[w]  # type: ignore[union-attr]
                for local_j, rep in enumerate(replies[w]):
                    g_slot = s0 + local_j
                    tr = self.slots[g_slot]
                    n_completed_steps += 1
                    if rep.crashed:
                        tr.clear_accumulated()
                        if tr.ep_demo_cache is not None:
                            tr.ep_demo_cache.clear()
                        if tr.ep_v6_cache is not None:
                            tr.ep_v6_cache.clear()
                        tr.prev_engine_action = None
                        tr.characters = rep.next_characters
                        tr.seed = rep.next_seed
                        tr.n_seats = rep.next_n_seats
                        tr.cur_encoded = rep.next_encoded
                        tr.cur_facts = rep.next_facts
                        tr.cur_macro_payload = rep.next_macro_payload
                    elif rep.episode_done:
                        assert rep.term_facts is not None
                        outcome = _flush_slot_segment(
                            tr,
                            rep.term_facts,
                            is_episode_end=True,
                            bootstrap_val=0.0,
                            room_ids=self.room_ids,
                            reward_cfg=reward_cfg,
                            cfg=self.cfg,
                            out_buffer=rollout_buf,
                            slot_id=g_slot,
                        )
                        if rep.ep_stats is not None:
                            if not outcome.dropped:
                                self._harvest_winning_episode(tr, rep.ep_stats)
                            self._record_finished_episode(rep.ep_stats, outcome.dropped)
                        if tr.ep_demo_cache is not None:
                            tr.ep_demo_cache.clear()
                        if tr.ep_v6_cache is not None:
                            tr.ep_v6_cache.clear()
                        tr.clear_accumulated()
                        tr.prev_engine_action = None
                        tr.characters = rep.next_characters
                        tr.seed = rep.next_seed
                        tr.n_seats = rep.next_n_seats
                        tr.cur_encoded = rep.next_encoded
                        tr.cur_facts = rep.next_facts
                        tr.cur_macro_payload = rep.next_macro_payload
                    else:
                        tr.cur_encoded = rep.next_encoded
                        tr.cur_facts = rep.next_facts
                        tr.cur_macro_payload = rep.next_macro_payload
            return n_completed_steps

        def _need_more(collected_steps: int, in_flight_steps: int) -> bool:
            if ep_complete:
                return len(rollout_buf) < steps_target and (collected_steps + in_flight_steps) < max_dispatch
            return (collected_steps + in_flight_steps) < steps_target

        collected = 0
        if n_cohorts == 2:
            _dispatch_cohort(0)
            in_flight = [True, False]
            if _need_more(0, len(cohort_slots[0])):
                _dispatch_cohort(1)
                in_flight[1] = True

            turn = 0
            while in_flight[0] or in_flight[1]:
                if not in_flight[turn]:
                    turn = 1 - turn
                collected += _complete_cohort(turn)
                in_flight[turn] = False
                other_inflight = len(cohort_slots[1 - turn]) if in_flight[1 - turn] else 0
                if _need_more(collected, other_inflight):
                    _dispatch_cohort(turn)
                    in_flight[turn] = True
                turn = 1 - turn
        else:
            while _need_more(collected, 0):
                _dispatch_cohort(0)
                collected += _complete_cohort(0)

        if not ep_complete or len(rollout_buf) < steps_target:
            open_slots = [s for s in range(self.cfg.num_envs) if len(self.slots[s].encoded_steps) > 0]
            self._bootstrap_flush_slots(open_slots, reward_cfg, rollout_buf)
        else:
            stale_slots: list[int] = []
            for s in range(self.cfg.num_envs):
                tr = self.slots[s]
                if len(tr.encoded_steps) > 0:
                    tr.open_updates += 1
                    if tr.open_updates >= 3 or len(tr.encoded_steps) >= 1800:
                        stale_slots.append(s)
            if stale_slots:
                self._bootstrap_flush_slots(stale_slots, reward_cfg, rollout_buf)

        return rollout_buf

    @torch.no_grad()
    def _collect_rollout_threaded(
        self,
        steps_target: int,
        reward_cfg: RewardConfig,
        capture_macro_offline: bool,
        *,
        cur_dagger_beta: float = 0.0,
        cur_full_kl: float = 0.0,
    ) -> list[RolloutTransition]:
        """Lightweight concurrent threaded rollout for small ``num_envs < 6`` (e.g. unit tests)."""
        assert self._thread_exec is not None
        self.net.eval()
        rollout_buf: list[RolloutTransition] = []
        ep_complete = bool(self.cfg.episode_complete_rollout) and (cur_full_kl <= 0.0 and cur_dagger_beta <= 0.0)
        max_rounds = (
            max(1, math.ceil((steps_target * 2) / self.cfg.num_envs))
            if ep_complete
            else max(1, math.ceil(steps_target / self.cfg.num_envs))
        )
        all_slots = list(range(self.cfg.num_envs))

        def _step_local(args_t: tuple[int, int, int]) -> tuple[int, bool, Facts | None, dict[str, Any] | None]:
            s, a_idx, eng_row = args_t
            tr = self.slots[s]
            assert tr.guard is not None
            if tr.local_obs is not None and tr.local_hist is not None:
                prev_fl = int(tr.frame.gvals[G.TOTAL_FLOOR]) if tr.frame is not None else 0
                h_vec = extract_v6_step_history_vec(tr.local_obs, a_idx, prev_fl)
                tr.local_hist[:-1] = tr.local_hist[1:]
                tr.local_hist[-1] = h_vec
            tr.guard.record(a_idx)
            tr.total_decisions += 1
            try:
                f_next = self.local_hosts[s].step(eng_row)
            except (HostError, OSError):
                self.slots[s] = self._reset_local_slot(s)
                self.slots[s].teacher_drives = bool(self.rng_np.random() < cur_dagger_beta)
                return (s, True, None, None)

            if f_next.is_terminal:
                tf = frame_facts(f_next)
                st = {
                    "characters": tr.characters,
                    "seed": tr.seed,
                    "lineup": "+".join(tr.characters),
                    "n_players": tr.n_seats,
                    "win": int(int(f_next.result) == int(Result.WIN)),
                    "floor": int(f_next.gvals[G.TOTAL_FLOOR]),
                    "combats": int(f_next.gvals[G.COMBATS_WON]),
                    "elites": int(f_next.gvals[G.ELITES_WON]),
                    "bosses": int(f_next.gvals[G.BOSSES_WON]),
                    "decisions": tr.total_decisions,
                }
                return (s, False, tf, st)

            tr.frame = f_next
            tr.cur_facts = frame_facts(f_next)
            allowed = tr.guard.observe(f_next)
            obs = build_eera_from_host_frame(f_next, self.cat, validate=False)
            tr.local_obs = obs
            tr.cur_encoded = encode_observation(
                obs,
                self.cat,
                self.net.cfg.num_attr_buckets,
                allowed_mask=allowed,
                v6_hist_seq=tr.local_hist.copy() if tr.local_hist is not None else None,
            )
            tr.cur_macro_payload = bytes(f_next.payload)
            return (s, False, None, None)

        dispatched = 0
        for _ in range(max_rounds):
            if ep_complete and len(rollout_buf) >= steps_target:
                break
            if (not ep_complete) and dispatched >= steps_target:
                break
            prev_before = [self.slots[s].prev_engine_action for s in all_slots]
            decs = self._infer_and_sample_slots(
                all_slots,
                cur_dagger_beta=cur_dagger_beta,
                cur_full_kl=cur_full_kl,
            )
            tasks = []
            for idx_s, (s, (a_idx, eng_row, beh_lp, stu_lp, val, t_kl_vec)) in enumerate(zip(all_slots, decs)):
                tr = self.slots[s]
                tr.encoded_steps.append(tr.cur_encoded)
                tr.facts_list.append(tr.cur_facts)
                tr.action_indices.append(a_idx)
                tr.logps.append(beh_lp)
                assert tr.student_logps is not None
                tr.student_logps.append(stu_lp)
                tr.values.append(val)
                assert tr.teacher_probs_steps is not None
                tr.teacher_probs_steps.append(t_kl_vec)
                if tr.teacher_val_steps is not None:
                    tr.teacher_val_steps.append(self._last_teacher_val_probs.get(s))
                if tr.teacher_pwin_steps is not None:
                    tr.teacher_pwin_steps.append(self._last_teacher_pwin.get(s))
                assert tr.prev_eng_actions is not None
                tr.prev_eng_actions.append(prev_before[idx_s])
                if self.cfg.enable_v6 and (not self.cfg.v7_stage1_distill) and tr.ep_v6_cache is not None:
                    sp_v6 = self._last_stu_demo_probs.get(s)
                    if sp_v6 is not None:
                        tr.ep_v6_cache.append((tr.cur_encoded, sp_v6, int(tr.cur_facts.total_floor)))
                assert tr.macro_payloads is not None
                n_leg = int(tr.cur_encoded.act_allowed.sum())
                keep_raw = (
                    (not self.cfg.v7_stage1_distill)
                    and (n_leg >= 2)
                    and (t_kl_vec is None)
                    and ((cur_full_kl > 0.0) or (capture_macro_offline and tr.cur_encoded.is_macro))
                )
                tr.macro_payloads.append(tr.cur_macro_payload if keep_raw else None)
                self.global_steps += 1
                dispatched += 1
                tasks.append((s, a_idx, eng_row))

            step_outs = list(self._thread_exec.map(_step_local, tasks))
            for s, crashed, tf, st in step_outs:
                if crashed:
                    continue
                if tf is not None and st is not None:
                    tr = self.slots[s]
                    outcome = _flush_slot_segment(
                        tr,
                        tf,
                        is_episode_end=True,
                        bootstrap_val=0.0,
                        room_ids=self.room_ids,
                        reward_cfg=reward_cfg,
                        cfg=self.cfg,
                        out_buffer=rollout_buf,
                        slot_id=s,
                    )
                    if not outcome.dropped and not self.cfg.v7_stage1_distill:
                        self._harvest_winning_episode(tr, st)
                    self._record_finished_episode(st, outcome.dropped)
                    self.slots[s] = self._reset_local_slot(s)
                    self.slots[s].teacher_drives = bool(self.rng_np.random() < cur_dagger_beta)

        if not ep_complete or len(rollout_buf) < steps_target:
            open_slots = [s for s in all_slots if len(self.slots[s].encoded_steps) > 0]
            self._bootstrap_flush_slots(open_slots, reward_cfg, rollout_buf)
        else:
            stale_slots = []
            for s in all_slots:
                tr = self.slots[s]
                if len(tr.encoded_steps) > 0:
                    tr.open_updates += 1
                    if tr.open_updates >= 3 or len(tr.encoded_steps) >= 1800:
                        stale_slots.append(s)
            if stale_slots:
                self._bootstrap_flush_slots(stale_slots, reward_cfg, rollout_buf)

        return rollout_buf

    def _prepare_train_buffer(
        self,
        raw_buf: list[RolloutTransition],
        cur_macro_kl_coef: float,
        cur_full_kl_coef: float = 0.0,
    ) -> tuple[list[RolloutTransition], float]:
        """Pre-select high-value transitions while feeding 100% chronological frames to PublicHistory via skip_forward."""
        if not raw_buf:
            return [], 0.0

        cfg = self.cfg
        all_adv = np.array([x.advantage for x in raw_buf], dtype=np.float32)
        adv_mean = float(all_adv.mean())
        adv_std = float(all_adv.std() + 1e-8)

        # Decide which transitions enter student GPU backprop AND require Teacher GPU logits FIRST!
        keep_p = 0.28 if cur_full_kl_coef > 0.0 else float(cfg.confident_combat_keep)
        prob_th = min(0.88, float(cfg.confident_combat_prob_thresh))
        keep_flags: list[bool] = [False] * len(raw_buf)
        if cfg.v7_stage1_distill:
            if len(raw_buf) < max(32, cfg.minibatch_size):
                has_multi = any(it.n_legal >= 2 for it in raw_buf)
                keep_flags = [(it.n_legal >= 2 or it.teacher_val_probs is not None) if has_multi else True for it in raw_buf]
            else:
                for idx_r, it in enumerate(raw_buf):
                    if it.n_legal <= 1:
                        if it.teacher_val_probs is not None and float(self.rng_np.random()) < 0.25:
                            keep_flags[idx_r] = True
                        continue
                    if it.is_macro or it.total_floor >= 12:
                        keep_flags[idx_r] = True
                        continue
                    if float(self.rng_np.random()) < 0.80:
                        keep_flags[idx_r] = True
                if sum(1 for kf in keep_flags if kf) < max(16, min(len(raw_buf), cfg.minibatch_size)):
                    has_multi = any(it.n_legal >= 2 for it in raw_buf)
                    keep_flags = [(it.n_legal >= 2) if has_multi else True for it in raw_buf]
        elif len(raw_buf) < max(32, cfg.minibatch_size):
            has_multi = any(it.n_legal >= 2 for it in raw_buf)
            keep_flags = [(it.n_legal >= 2) if has_multi else True for it in raw_buf]
        else:
            for idx_r, it in enumerate(raw_buf):
                if it.n_legal <= 1:
                    if abs(it.advantage - adv_mean) > 1.35 * adv_std:
                        keep_flags[idx_r] = True
                    continue
                if it.is_macro or it.total_floor >= 15:
                    keep_flags[idx_r] = True
                    continue
                ref_lp = it.student_old_logp if it.student_old_logp is not None else it.old_logp
                chosen_prob = math.exp(max(-30.0, min(0.0, ref_lp)))
                low_surprise = abs(it.advantage - adv_mean) <= 0.75 * adv_std
                if chosen_prob >= prob_th and low_surprise:
                    if float(self.rng_np.random()) < keep_p:
                        keep_flags[idx_r] = True
                else:
                    keep_flags[idx_r] = True
            if sum(1 for kf in keep_flags if kf) < max(16, min(len(raw_buf), cfg.minibatch_size)):
                has_multi = any(it.n_legal >= 2 for it in raw_buf)
                keep_flags = [(it.n_legal >= 2) if has_multi else True for it in raw_buf]

        t_teacher0 = time.time()
        want_teacher = (cur_full_kl_coef > 0.0) or (cur_macro_kl_coef > 0.0) or bool(cfg.v7_stage1_distill)
        t_client = self._ensure_macro_teacher(want_teacher)
        if t_client is not None and (not cfg.v7_stage1_distill) and (cur_full_kl_coef > 0.0 or cur_macro_kl_coef > 0.0):
            # Pass 100% chronological payloads (even n_legal==1 & subsampled Act-1) so PublicHistory step_id+1 never breaks,
            # while skip_forward=True bypasses Teacher GPU forward on every frame we will not backprop!
            seq_indices: list[int] = []
            payloads: list[bytes] = []
            masks: list[np.ndarray] = []
            sids: list[int] = []
            prev_acts: list[int | None] = []
            skip_fwd: list[bool] = []
            for idx_r, it in enumerate(raw_buf):
                if it.macro_payload is None:
                    continue
                need_gpu = (
                    keep_flags[idx_r]
                    and it.n_legal >= 2
                    and it.teacher_probs is None
                    and (cur_full_kl_coef > 0.0 or it.is_macro)
                )
                seq_indices.append(idx_r)
                payloads.append(it.macro_payload)
                masks.append(it.encoded.act_allowed)
                sids.append(it.slot_id)
                prev_acts.append(it.prev_eng_action)
                skip_fwd.append(not need_gpu)
            if payloads and not all(skip_fwd):
                probs_list = t_client.predict_probs_batch(
                    payloads,
                    masks,
                    temperature=cfg.teacher_temp,
                    slot_ids=sids,
                    prev_actions=prev_acts,
                    skip_forward=skip_fwd,
                )
                for idx_r, sk_b, p_vec in zip(seq_indices, skip_fwd, probs_list):
                    if not sk_b:
                        raw_buf[idx_r].teacher_probs = p_vec

        for it in raw_buf:
            it.macro_payload = None

        filtered: list[RolloutTransition] = [it for it, kf in zip(raw_buf, keep_flags) if kf]

        if cfg.v7_stage1_distill:
            return filtered, (time.time() - t_teacher0)

        if cfg.enable_v6:
            # 9-Bucket Pure-Win Self-Imitation Replay (~10% balanced across all populated solo + Co-op buckets!)
            non_empty_b = [b for b in V6_VAULT_BUCKETS if len(self.v6_win_vault[b]) >= 4]
            tot_vault_sz = sum(len(self.v6_win_vault[b]) for b in non_empty_b)
            if non_empty_b and tot_vault_sz >= 24:
                n_rep_tot = min(tot_vault_sz, max(27, int(round(len(filtered) * 0.10))))
                per_b = max(3, (n_rep_tot + len(non_empty_b) - 1) // len(non_empty_b))
                for b_name in non_empty_b:
                    b_list = list(self.v6_win_vault[b_name])
                    k_take = min(len(b_list), per_b)
                    pick_idxs = self.rng_np.choice(len(b_list), size=k_take, replace=False)
                    for r_k in pick_idxs:
                        filtered.append(b_list[int(r_k)])
        else:
            if cur_full_kl_coef > 0.0:
                for it in filtered:
                    if (
                        (not it.is_replay_demo)
                        and it.teacher_probs is not None
                        and it.n_legal >= 2
                        and (
                            (it.win_mask and it.win_target > 0.5 and it.total_floor >= 24)
                            or it.total_floor >= 32
                            or (it.is_macro and it.total_floor >= 16)
                        )
                    ):
                        self.winning_demo_buf.append(
                            RolloutTransition(
                                encoded=it.encoded,
                                action_idx=int(np.argmax(it.teacher_probs)),
                                old_logp=0.0,
                                old_value=it.value_target,
                                advantage=0.0,
                                value_target=it.value_target,
                                is_macro=it.is_macro,
                                n_legal=it.n_legal,
                                win_target=it.win_target,
                                win_mask=it.win_mask,
                                floors_target=it.floors_target,
                                floors_mask=it.floors_mask,
                                hp_target=it.hp_target,
                                hp_mask=it.hp_mask,
                                macro_payload=None,
                                teacher_probs=it.teacher_probs,
                                student_old_logp=0.0,
                                is_replay_demo=True,
                                total_floor=it.total_floor,
                            )
                        )

            # Compact 12.5% Act-3 / Boss winning anchor replay (low overhead, sharp late-game Double-Boss retention!)
            if cur_full_kl_coef > 0.0 and len(self.winning_demo_buf) >= 64:
                n_rep = min(len(self.winning_demo_buf), max(24, len(filtered) // 8))
                buf_list = list(self.winning_demo_buf)
                deep_pool = [d for d in buf_list if d.total_floor >= 32]
                src_pool = deep_pool if len(deep_pool) >= n_rep else buf_list
                rep_idxs = self.rng_np.choice(len(src_pool), size=min(n_rep, len(src_pool)), replace=False)
                for r_k in rep_idxs:
                    filtered.append(src_pool[int(r_k)])

        return filtered, (time.time() - t_teacher0)

    def _ppo_learn_step(
        self,
        rollout_buf: list[RolloutTransition],
        *,
        cur_macro_kl_coef: float = 0.0,
        cur_full_kl_coef: float = 0.0,
        cur_dagger_beta: float = 0.0,
    ) -> dict[str, float]:
        """Zero-sync GPU V-Trace PPO + HL-Gauss + Aux + Full-Trajectory / Macro Teacher KL update (with OOM auto-split)."""
        cfg = self.cfg
        dev = self.dev
        N_buf = len(rollout_buf)
        self.net.train()

        fresh_adv = np.array([x.advantage for x in rollout_buf if not x.is_replay_demo], dtype=np.float32)
        if fresh_adv.size == 0:
            fresh_adv = np.zeros(1, dtype=np.float32)
        adv_mean, adv_std = float(fresh_adv.mean()), float(fresh_adv.std() + 1e-8)
        macro_frac = float(sum(1 for x in rollout_buf if x.is_macro)) / max(1, N_buf)
        eff_kl_coef = float(cur_full_kl_coef if cur_full_kl_coef > 0.0 else cur_macro_kl_coef)
        beta_val = max(0.0, min(1.0, float(cur_dagger_beta)))
        is_off_beh = (beta_val > 0.0) or (cur_full_kl_coef > 0.0) or bool(cfg.enable_v6) or bool(cfg.v7_stage1_distill)
        if cfg.v7_stage1_distill:
            rl_scale = 0.0
        elif cfg.enable_v6:
            rl_scale = 0.68
        elif cur_full_kl_coef > 0.0:
            rl_scale = max(0.24, 1.0 - 0.50 * min(1.45, cur_full_kl_coef) - 0.30 * beta_val)
        elif beta_val > 0.0:
            rl_scale = max(0.24, 1.0 - 0.80 * beta_val)
        else:
            rl_scale = 1.0

        def _prio_w(it: RolloutTransition) -> float:
            wb = float(cfg.macro_loss_weight if it.is_macro else 1.0)
            if it.total_floor >= 44:
                return max(wb, 3.80 if cfg.enable_v6 else 3.40)
            if it.total_floor >= 31:
                return max(wb, 2.55 if cfg.enable_v6 else 2.45)
            if 15 <= it.total_floor <= 17:
                return max(wb, 1.90 if cfg.enable_v6 else 1.80)
            if it.total_floor >= 18:
                return max(wb, 1.65)
            return wb

        # Accumulate [pol_loss, val_loss, aux_loss, norm_ent, clip_frac, approx_kl, teacher_kl] on GPU
        tot_metrics_cpu = np.zeros(7, dtype=np.float64)
        tot_mbs = 0
        epochs_ran = 0

        def _prep_mb_cpu(mb_idx_arr: np.ndarray) -> tuple[Any, list[RolloutTransition]]:
            items = [rollout_buf[int(k)] for k in mb_idx_arr]
            cpu_b = collate_encoded_observations([it.encoded for it in items], device="cpu")
            return cpu_b, items

        def _forward_and_backward_chunk(
            chunk_batch: Any,
            chunk_items: list[RolloutTransition],
            grad_scale: float,
        ) -> torch.Tensor:
            mb_b = chunk_batch.to(dev)
            has_any_win = any((it.win_mask and (not (cfg.enable_v6 and it.is_replay_demo))) for it in chunk_items)
            has_any_fl = any((it.floors_mask and (not (cfg.enable_v6 and it.is_replay_demo))) for it in chunk_items)
            has_any_hp = any((it.hp_mask and (not (cfg.enable_v6 and it.is_replay_demo))) for it in chunk_items)
            has_any_teacher = ((eff_kl_coef > 0.0) or bool(cfg.enable_v6) or bool(cfg.v7_stage1_distill)) and any(
                (it.teacher_probs is not None and (it.n_legal >= 2 or not cfg.v7_stage1_distill)) for it in chunk_items
            )

            act_idx_t = torch.tensor([it.action_idx for it in chunk_items], dtype=torch.long, device=dev)
            old_beh_logp_t = torch.tensor([it.old_logp for it in chunk_items], dtype=torch.float32, device=dev)
            old_stu_logp_t = torch.tensor(
                [it.student_old_logp if it.student_old_logp is not None else it.old_logp for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )
            adv_t = torch.tensor(
                [0.0 if it.is_replay_demo else (it.advantage - adv_mean) / adv_std for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )
            rl_mask_t = torch.tensor(
                [0.0 if it.is_replay_demo else 1.0 for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )
            v_targ_t = torch.tensor([it.value_target for it in chunk_items], dtype=torch.float32, device=dev)
            sample_w_t = torch.tensor(
                [_prio_w(it) for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )
            sample_w_norm = sample_w_t / sample_w_t.mean().clamp_min(1e-6)
            ent_mul = 0.25 if cfg.v7_stage1_distill else (1.20 if cfg.enable_v6 else 1.00)
            ent_w_t = torch.tensor(
                [(cfg.macro_ent_coef if it.is_macro else cfg.combat_ent_coef) * ent_mul for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )
            ent_norm_t = torch.tensor(
                [max(1.0, math.log(max(2, it.n_legal))) for it in chunk_items],
                dtype=torch.float32,
                device=dev,
            )

            with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.net(mb_b)

            logits_f = out.action_logits.float()
            log_probs_all = F.log_softmax(logits_f, dim=-1)
            probs_all = torch.exp(log_probs_all) * mb_b.action_mask.float()
            new_logp = log_probs_all.gather(1, act_idx_t.unsqueeze(1)).squeeze(1)

            log_ratio_beh = (new_logp - old_beh_logp_t).clamp(-10.0, 4.0 if is_off_beh else 10.0)
            ratio_raw = torch.exp(log_ratio_beh)
            if is_off_beh:
                ratio = torch.clamp(ratio_raw, 0.0, 1.0 + cfg.clip_eps)
            else:
                ratio = ratio_raw
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
            rl_denom = rl_mask_t.sum().clamp_min(1.0)
            policy_loss = -((torch.min(surr1, surr2) * sample_w_norm * rl_mask_t).sum() / rl_denom) * rl_scale

            raw_ent = -(probs_all * log_probs_all.masked_fill(~mb_b.action_mask, 0.0)).sum(dim=-1)
            norm_ent = raw_ent / ent_norm_t
            entropy_bonus = (ent_w_t * norm_ent).mean()

            # Keep Critic V^pi(s) 100% Bellman-unbiased by excluding survivor-filtered V6 Pure-Win Vault items!
            val_sample_w = (sample_w_t * rl_mask_t) if cfg.enable_v6 else sample_w_t
            value_loss = self.net.hl_gauss_loss(out.val_logits, v_targ_t, sample_weights=val_sample_w)
            if cfg.v7_stage1_distill:
                tv_rows = [r_i for r_i, it in enumerate(chunk_items) if it.teacher_val_probs is not None]
                if tv_rows:
                    tv_np = np.stack(
                        [chunk_items[r_i].teacher_val_probs for r_i in tv_rows],  # type: ignore[misc]
                        axis=0,
                    ).astype(np.float32, copy=False)
                    tv_idx_t = torch.tensor(tv_rows, dtype=torch.long, device=dev)
                    tv_probs_t = torch.from_numpy(tv_np).to(dev)
                    v_dist_kl = self.net.hl_gauss_distill_kl(
                        out.val_logits.index_select(0, tv_idx_t),
                        tv_probs_t,
                        sample_weights=val_sample_w.index_select(0, tv_idx_t),
                    )
                    c_vd = max(0.0, min(1.0, float(cfg.v7_val_distill_coef)))
                    value_loss = c_vd * v_dist_kl + (1.0 - c_vd) * value_loss

            aux_loss = torch.zeros((), dtype=torch.float32, device=dev)
            if cfg.v7_stage1_distill and any((it.teacher_pwin is not None or it.win_mask) for it in chunk_items):
                c_pw = max(0.0, min(1.0, float(cfg.v7_pwin_distill_blend)))
                pw_targs: list[float] = []
                pw_weights: list[float] = []
                for it in chunk_items:
                    if it.teacher_pwin is not None:
                        tp_v = max(0.0, min(1.0, float(it.teacher_pwin)))
                        targ_v = (c_pw * tp_v + (1.0 - c_pw) * float(it.win_target)) if it.win_mask else tp_v
                        pw_targs.append(targ_v)
                        pw_weights.append(_prio_w(it))
                    elif it.win_mask:
                        pw_targs.append(float(it.win_target))
                        pw_weights.append(_prio_w(it))
                    else:
                        pw_targs.append(0.0)
                        pw_weights.append(0.0)
                win_targ_t = torch.tensor(pw_targs, dtype=torch.float32, device=dev)
                win_mask_f = torch.tensor(pw_weights, dtype=torch.float32, device=dev)
                pw_vec = F.binary_cross_entropy_with_logits(out.pwin_logit.float(), win_targ_t, reduction="none")
                aux_loss = aux_loss + cfg.pwin_coef * ((pw_vec * win_mask_f).sum() / win_mask_f.sum().clamp_min(1.0))
            elif has_any_win:
                win_targ_t = torch.tensor([it.win_target for it in chunk_items], dtype=torch.float32, device=dev)
                win_mask_f = torch.tensor(
                    [
                        _prio_w(it) if (it.win_mask and (not (cfg.enable_v6 and it.is_replay_demo))) else 0.0
                        for it in chunk_items
                    ],
                    dtype=torch.float32,
                    device=dev,
                )
                pw_vec = F.binary_cross_entropy_with_logits(out.pwin_logit.float(), win_targ_t, reduction="none")
                aux_loss = aux_loss + cfg.pwin_coef * ((pw_vec * win_mask_f).sum() / win_mask_f.sum().clamp_min(1.0))
            if has_any_fl:
                fl_targ_t = torch.tensor([it.floors_target for it in chunk_items], dtype=torch.float32, device=dev)
                fl_mask_f = torch.tensor(
                    [
                        _prio_w(it) if (it.floors_mask and (not (cfg.enable_v6 and it.is_replay_demo))) else 0.0
                        for it in chunk_items
                    ],
                    dtype=torch.float32,
                    device=dev,
                )
                fl_vec = F.smooth_l1_loss(out.floors_pred.float(), fl_targ_t, reduction="none")
                aux_loss = aux_loss + cfg.floors_coef * ((fl_vec * fl_mask_f).sum() / fl_mask_f.sum().clamp_min(1.0))
            if has_any_hp:
                hp_targ_t = torch.tensor([it.hp_target for it in chunk_items], dtype=torch.float32, device=dev)
                hp_mask_f = torch.tensor(
                    [1.0 if (it.hp_mask and (not (cfg.enable_v6 and it.is_replay_demo))) else 0.0 for it in chunk_items],
                    dtype=torch.float32,
                    device=dev,
                )
                hp_vec = F.smooth_l1_loss(out.hp_pred.float(), hp_targ_t, reduction="none")
                aux_loss = aux_loss + cfg.hp_aux_coef * ((hp_vec * hp_mask_f).sum() / hp_mask_f.sum().clamp_min(1.0))

            teacher_t_kl = torch.zeros((), dtype=torch.float32, device=dev)
            teacher_loss_term = torch.zeros((), dtype=torch.float32, device=dev)
            if has_any_teacher:
                B_mb, A_max = mb_b.action_mask.shape
                t_np = np.zeros((B_mb, A_max), dtype=np.float32)
                t_prio_np = np.zeros((B_mb,), dtype=np.float32)
                t_gate_np = np.zeros((B_mb,), dtype=np.float32)
                is_vault_np = np.zeros((B_mb,), dtype=np.float32)
                vault_kl_c = 0.30
                for r_i, it in enumerate(chunk_items):
                    if it.teacher_probs is not None and (it.n_legal >= 2 or not cfg.v7_stage1_distill):
                        k_len = min(A_max, len(it.teacher_probs))
                        t_np[r_i, :k_len] = it.teacher_probs[:k_len]
                        t_prio_np[r_i] = _prio_w(it)
                        if cfg.v7_stage1_distill or not cfg.enable_v6:
                            t_gate_np[r_i] = eff_kl_coef
                        elif it.is_replay_demo:
                            # 9-Bucket Pure-Win Self-Imitation Vault transition (surprise-weighted below!)
                            t_gate_np[r_i] = vault_kl_c
                            is_vault_np[r_i] = 1.0
                        elif eff_kl_coef > 0.0:
                            # V6.3 Advantage-Gated Teacher KL: release teacher ceiling 3.3x on top-18% breakthroughs while guarding all 6 roles against forgetting!
                            adv_n_i = (it.advantage - adv_mean) / adv_std
                            if adv_n_i > 0.85:
                                adv_gate = 0.30
                            elif adv_n_i > 0.20:
                                adv_gate = 0.65
                            elif adv_n_i >= -0.35:
                                adv_gate = 0.95
                            else:
                                adv_gate = 1.20
                            t_gate_np[r_i] = eff_kl_coef * adv_gate
                t_probs_t = torch.from_numpy(t_np).to(dev) * mb_b.action_mask.float()
                t_prio_t = torch.from_numpy(t_prio_np).to(dev)
                t_gate_t = torch.from_numpy(t_gate_np).to(dev)
                if cfg.enable_v6 and (not cfg.v7_stage1_distill) and float(is_vault_np.sum()) > 0.0:
                    is_vault_t = torch.from_numpy(is_vault_np).to(dev)
                    p_surprise = (1.0 - torch.sigmoid(out.pwin_logit.detach().float())).clamp(0.30, 1.0)
                    t_gate_t = torch.where(is_vault_t > 0.5, t_gate_t * (0.45 + 0.85 * p_surprise), t_gate_t)
                t_sum = t_probs_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                t_probs_t = t_probs_t / t_sum
                safe_log_ps = log_probs_all.masked_fill(~mb_b.action_mask, 0.0)
                safe_log_pt = torch.where(
                    t_probs_t > 1e-8,
                    torch.log(t_probs_t.clamp_min(1e-8)),
                    torch.zeros_like(t_probs_t),
                )
                kl_rows = (t_probs_t * (safe_log_pt - safe_log_ps)).sum(dim=-1).clamp_min(0.0)
                t_denom = t_prio_t.sum().clamp_min(1.0)
                teacher_t_kl = (kl_rows * t_prio_t).sum() / t_denom
                teacher_loss_term = (kl_rows * t_prio_t * t_gate_t).sum() / t_denom

            total_loss = (
                policy_loss
                + cfg.value_coef * value_loss
                + aux_loss
                + teacher_loss_term
                - entropy_bonus
            ) * grad_scale

            if total_loss.requires_grad:
                if self.scaler.is_enabled():
                    self.scaler.scale(total_loss).backward()
                else:
                    total_loss.backward()

            with torch.no_grad():
                stu_log_ratio = (new_logp - old_stu_logp_t).clamp(-4.0, 2.5)
                stu_ratio = torch.exp(stu_log_ratio)
                mb_clip = ((stu_ratio - 1.0).abs() > cfg.clip_eps).float().mean()
                mb_kl = ((stu_ratio - 1.0) - stu_log_ratio).mean()
                return (
                    torch.stack(
                        [
                            policy_loss.detach(),
                            value_loss.detach(),
                            aux_loss.detach(),
                            norm_ent.mean().detach(),
                            mb_clip,
                            mb_kl,
                            teacher_t_kl.detach(),
                        ]
                    )
                    * grad_scale
                )

        max_prefetch = 6
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as col_pool:
            for _epoch in range(cfg.ppo_epochs):
                perm = self.rng_np.permutation(N_buf)
                epoch_acc = torch.zeros(7, dtype=torch.float32, device=dev)
                epoch_mbs = 0

                mb_slices = [
                    perm[start : start + cfg.minibatch_size]
                    for start in range(0, N_buf, cfg.minibatch_size)
                    if len(perm[start : start + cfg.minibatch_size]) >= 4
                ]
                pending_futs: deque[concurrent.futures.Future[Any]] = deque()
                next_sl_i = 0
                while next_sl_i < min(max_prefetch, len(mb_slices)):
                    pending_futs.append(col_pool.submit(_prep_mb_cpu, mb_slices[next_sl_i]))
                    next_sl_i += 1

                while pending_futs:
                    fut = pending_futs.popleft()
                    if next_sl_i < len(mb_slices):
                        pending_futs.append(col_pool.submit(_prep_mb_cpu, mb_slices[next_sl_i]))
                        next_sl_i += 1
                    cpu_batch, mb_items = fut.result()
                    self.optimizer.zero_grad(set_to_none=True)
                    try:
                        m_vec = _forward_and_backward_chunk(cpu_batch, mb_items, 1.0)
                    except torch.cuda.OutOfMemoryError as oom_err:
                        # Clear traceback frame tensors and split dense 4P late-game minibatch into 4 micro-chunks!
                        oom_err.__traceback__ = None
                        del oom_err
                        self.optimizer.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        q_sz = max(4, (len(mb_items) + 3) // 4)
                        m_vec = torch.zeros(7, dtype=torch.float32, device=dev)
                        for q0 in range(0, len(mb_items), q_sz):
                            sub_q = mb_items[q0 : q0 + q_sz]
                            if not sub_q:
                                continue
                            bq = collate_encoded_observations([it.encoded for it in sub_q], device="cpu")
                            wq = len(sub_q) / len(mb_items)
                            m_vec = m_vec + _forward_and_backward_chunk(bq, sub_q, wq)

                    if any(p.grad is not None for p in self._net_params):
                        if self.scaler.is_enabled():
                            self.scaler.unscale_(self.optimizer)
                            nn.utils.clip_grad_norm_(self._net_params, cfg.max_grad_norm)
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                        else:
                            nn.utils.clip_grad_norm_(self._net_params, cfg.max_grad_norm)
                            self.optimizer.step()

                        _update_ema_fast(
                            self._ema_params,
                            self._net_params,
                            self._ema_buffers,
                            self._net_buffers,
                            cfg.ema_decay,
                        )

                    epoch_acc += m_vec
                    epoch_mbs += 1

                epochs_ran += 1
                if epoch_mbs > 0:
                    # Single CPU-GPU sync at end of epoch!
                    ep_vals = epoch_acc.cpu().numpy().astype(np.float64)
                    tot_metrics_cpu += ep_vals
                    tot_mbs += epoch_mbs
                    ep_kl = float(ep_vals[5] / epoch_mbs)
                    if (
                        cfg.target_kl > 0.0
                        and beta_val <= 0.0
                        and eff_kl_coef <= 0.0
                        and (not cfg.v7_stage1_distill)
                        and ep_kl > 1.5 * cfg.target_kl
                    ):
                        break

        if dev.type == "cuda":
            torch.cuda.empty_cache()

        denom = max(1, tot_mbs)
        return {
            "policy_loss": float(tot_metrics_cpu[0] / denom),
            "value_loss": float(tot_metrics_cpu[1] / denom),
            "aux_loss": float(tot_metrics_cpu[2] / denom),
            "norm_entropy": float(tot_metrics_cpu[3] / denom),
            "clip_frac": float(tot_metrics_cpu[4] / denom),
            "approx_kl": float(tot_metrics_cpu[5] / denom),
            "macro_teacher_kl": float(tot_metrics_cpu[6] / denom),
            "macro_frac": round(macro_frac, 4),
            "kept_transitions": N_buf,
            "epochs_ran": epochs_ran,
        }

    def harvest_and_distill_teacher_demos(
        self,
        *,
        rounds_per_wave: int = 1500,
        wave_char_groups: Sequence[Sequence[str]] | None = None,
        coop_prob: float = 0.35,
        distil_epochs: int = 6,
        minibatch_size: int | None = None,
        lr_start: float = 2.6e-4,
        lr_end: float = 8.0e-5,
        kl_weight: float = 2.0,
        act_temp: float = 0.14,
        kl_temp: float = 1.0,
        max_dataset_size: int = 92000,
        student_slot_frac: float = 0.34,
    ) -> dict[str, Any]:
        """High-throughput full-pool 51-floor Teacher + On-Policy Student DAgger harvest & multi-epoch GPU distillation.

        1. Runs controlled 3-character waves across ALL warm SpireHosts simultaneously (~85-105 steps/sec on T4),
           combining 66% 51-floor Teacher victories with 34% Near-Greedy Student On-Policy DAgger slots (when warm)
           across all 6 characters + 2-4P Co-op so late-game Act-3 Boss features (Calc5/Calc6) are learned with zero covariate shift.
        2. Annotates every completed run with exact ground-truth Monte-Carlo returns (``lam=1.0``), ``P(Win)``,
           ``floors_left``, and ``post_combat_HP``, and fills ``self.winning_demo_buf`` for Phase-B anchor replay.
        3. Shuts down ``MacroTeacherWorker`` to free 2.8 GiB GPU VRAM, then runs ``distil_epochs`` pure GPU epochs
           with Act-2 (1.65x) / Act-3 Boss (2.65x) priority weighting, RAM-bounded sliding prefetch, cosine LR, and Polyak EMA.
        """
        cfg = self.cfg
        dev = self.dev
        mb_sz = int(minibatch_size) if minibatch_size is not None else int(cfg.minibatch_size)
        groups: list[tuple[str, ...]] = (
            [tuple(str(c) for c in grp) for grp in wave_char_groups]
            if wave_char_groups is not None
            else [("IRONCLAD", "SILENT", "FOOL"), ("DEFECT", "REGENT", "NECROBINDER")]
        )
        t_client = self._ensure_macro_teacher(True)
        if t_client is None:
            raise RuntimeError("harvest_and_distill_teacher_demos requires 6-role MacroTeacherWorker.")

        reward_cfg = RewardConfig(
            floor=0.020,
            elite=0.065,
            boss=0.220,
            win=0.350,
            death=-0.180,
            gamma=cfg.gamma,
            hp_coef=cfg.hp_coef_end * 1.6,
        )

        orig_coop_prob = self.sampler.coop_prob
        orig_hard_prob = self.sampler.hard_replay_prob
        self.sampler.coop_prob = float(coop_prob)
        self.sampler.hard_replay_prob = 0.0

        distil_dataset: list[RolloutTransition] = []
        harvest_eps: list[dict[str, Any]] = []
        t_h0 = time.time()
        raw_steps_harvested = 0

        def _flush_harvest_trajectory(
            tr: _SlotTrajectory,
            term_or_next_facts: Facts,
            is_ep_done: bool,
            boot_val: float,
        ) -> Outcome:
            m = len(tr.encoded_steps)
            if m == 0:
                return Outcome.ONGOING
            facts_seq = [*tr.facts_list, term_or_next_facts]
            targets = episode_targets(facts_seq, self.room_ids, reward_cfg)
            if targets.outcome.dropped:
                return targets.outcome
            rews = targets.rewards[:m]
            cids = targets.combat_id[:m]
            is_term_mc = bool(is_ep_done and targets.outcome.finished)
            _, mc_returns = compute_macro_micro_gae(
                rews,
                np.zeros(m, dtype=np.float32),
                cids,
                bootstrap_value=0.0 if is_term_mc else boot_val,
                is_terminal=is_term_mc,
                gamma=cfg.gamma,
                lam_macro=1.0,
                lam_micro=1.0,
                n_seats=tr.n_seats,
            )
            has_win = bool(is_term_mc and targets.win is not None)
            win_v = float(targets.win) if has_win else 0.0
            has_fl = bool(has_win and targets.floors_left is not None)
            tp_list = tr.teacher_probs_steps if tr.teacher_probs_steps is not None else [None] * m
            max_fl_ep = int(term_or_next_facts.total_floor)

            for i in range(m):
                enc_i = tr.encoded_steps[i]
                n_leg_i = int(enc_i.act_allowed.sum())
                tp_i = tp_list[i] if i < len(tp_list) else None
                if n_leg_i < 2 or tp_i is None:
                    continue
                fl_cur = int(tr.facts_list[i].total_floor)
                # Keep 100% of Macro, Winning runs, and Floor >= 14; lightly subsample early Act-1 hallway losses
                if (not enc_i.is_macro) and (not (has_win and win_v > 0.5)) and fl_cur < 14 and max_fl_ep < 25:
                    if float(self.rng_np.random()) > 0.65:
                        continue
                fl_t = float(targets.floors_left[i]) / 20.0 if (has_fl and targets.floors_left is not None) else 0.0
                hp_m = bool(targets.hp_mask[i])
                hp_t = float(targets.hp_post[i]) if hp_m else 0.0
                item = RolloutTransition(
                    encoded=enc_i,
                    action_idx=tr.action_indices[i],
                    old_logp=0.0,
                    old_value=float(mc_returns[i]),
                    advantage=0.0,
                    value_target=float(mc_returns[i]),
                    is_macro=enc_i.is_macro,
                    n_legal=n_leg_i,
                    win_target=win_v,
                    win_mask=has_win,
                    floors_target=fl_t,
                    floors_mask=has_fl,
                    hp_target=hp_t,
                    hp_mask=hp_m,
                    macro_payload=None,
                    teacher_probs=tp_i,
                    student_old_logp=0.0,
                    is_replay_demo=True,
                    total_floor=fl_cur,
                )
                if len(distil_dataset) < max_dataset_size:
                    distil_dataset.append(item)
                else:
                    # Reservoir replacement favoring macro and late-floor Act-2/Act-3 transitions
                    r_pos = int(self.rng_np.integers(0, len(distil_dataset)))
                    old_it = distil_dataset[r_pos]
                    if old_it.total_floor >= 34 and fl_cur < 34:
                        continue
                    if enc_i.is_macro or fl_cur >= 20 or not old_it.is_macro:
                        distil_dataset[r_pos] = item
            return targets.outcome

        try:
            all_slots = list(range(cfg.num_envs))
            for w_idx, wave_chars in enumerate(groups):
                t_w0 = time.time()
                t_client.reset_slots(None)
                if self.use_mp_pool:
                    assert self.pool is not None
                    specs_w = []
                    for _gs in all_slots:
                        ch_w, sd_w, _ = self.sampler.sample_episode_spec(allowed_chars=wave_chars)
                        specs_w.append((ch_w, sd_w, cfg.ascension, cfg.max_decisions_per_seat))
                    inits_w = self.pool.reset_train_all(specs_w)
                    self.slots = [
                        _SlotTrajectory(
                            characters=it.characters,
                            seed=it.seed,
                            n_seats=it.n_seats,
                            cur_encoded=it.encoded,
                            cur_facts=it.facts,
                            encoded_steps=[],
                            facts_list=[],
                            action_indices=[],
                            logps=[],
                            values=[],
                            cur_macro_payload=it.macro_payload,
                            macro_payloads=[],
                            teacher_drives=True,
                        )
                        for it in inits_w
                    ]
                else:
                    for s in all_slots:
                        while True:
                            ch_w, sd_w, _ = self.sampler.sample_episode_spec(allowed_chars=wave_chars)
                            cids_w = character_ids(ch_w, self.cat)
                            try:
                                f0 = self.local_hosts[s].reset_with(
                                    ResetCmd(
                                        characters=cids_w,
                                        ascension=cfg.ascension,
                                        seed=seed_to_wire(sd_w),
                                        flags=self.flags,
                                        max_decisions=cfg.max_decisions_per_seat * len(cids_w),
                                    )
                                )
                            except (HostError, OSError):
                                continue
                            if not f0.is_terminal:
                                guard = ActionCycleGuard()
                                allowed = guard.observe(f0)
                                obs = build_eera_from_host_frame(f0, self.cat, validate=False)
                                enc = encode_observation(obs, self.cat, self.net.cfg.num_attr_buckets, allowed_mask=allowed)
                                self.slots[s] = _SlotTrajectory(
                                    characters=ch_w,
                                    seed=sd_w,
                                    n_seats=len(cids_w),
                                    cur_encoded=enc,
                                    cur_facts=frame_facts(f0),
                                    encoded_steps=[],
                                    facts_list=[],
                                    action_indices=[],
                                    logps=[],
                                    values=[],
                                    cur_macro_payload=bytes(f0.payload),
                                    macro_payloads=[],
                                    frame=f0,
                                    guard=guard,
                                    total_decisions=0,
                                    teacher_drives=True,
                                )
                                break

                print(
                    f"[Harvest Wave {w_idx + 1}/{len(groups)}] Roles={wave_chars} | Envs={cfg.num_envs} | Rounds={rounds_per_wave}",
                    flush=True,
                )

                for r_i in range(1, rounds_per_wave + 1):
                    q_slots: list[int] = []
                    q_raws: list[bytes] = []
                    q_masks: list[np.ndarray] = []
                    q_prevs: list[int | None] = []
                    for s in all_slots:
                        tr_s = self.slots[s]
                        n_leg_s = int(tr_s.cur_encoded.act_allowed.sum())
                        if n_leg_s >= 2 and tr_s.cur_macro_payload is not None:
                            q_slots.append(s)
                            q_raws.append(tr_s.cur_macro_payload)
                            q_masks.append(tr_s.cur_encoded.act_allowed)
                            q_prevs.append(tr_s.prev_engine_action)

                    kl_by_s: dict[int, np.ndarray] = {}
                    act_by_s: dict[int, np.ndarray] = {}
                    if q_slots:
                        kl_vecs, act_vecs = t_client.predict_dual_probs_batch(
                            q_raws,
                            q_masks,
                            kl_temperature=kl_temp,
                            act_temperature=act_temp,
                            slot_ids=q_slots,
                            prev_actions=q_prevs,
                        )
                        for s_q, kv, av in zip(q_slots, kl_vecs, act_vecs):
                            kl_by_s[s_q] = kv
                            act_by_s[s_q] = av

                    stu_act_by_s: dict[int, int] = {}
                    if student_slot_frac > 0.0 and self.global_steps > 50_000 and len(all_slots) >= 3:
                        n_stu_mod = max(2, int(round(1.0 / min(1.0, max(0.10, student_slot_frac)))))
                        stu_slots = [
                            s for s in q_slots if (s % n_stu_mod) == (n_stu_mod - 1)
                        ]
                        if stu_slots:
                            self.ema_net.eval()
                            with torch.no_grad():
                                b_stu = collate_encoded_observations(
                                    [self.slots[s].cur_encoded for s in stu_slots],
                                    device=dev,
                                )
                                with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                                    out_stu = self.ema_net(b_stu)
                                lg_stu = (out_stu.action_logits.float() / 0.20).masked_fill(~b_stu.action_mask, -1e9)
                                pr_stu = torch.softmax(lg_stu, dim=-1).cpu().numpy()
                            for bi_st, s_st in enumerate(stu_slots):
                                n_a_st = len(self.slots[s_st].cur_encoded.act_rows)
                                al_st = self.slots[s_st].cur_encoded.act_allowed[:n_a_st]
                                pv_st = np.where(al_st, pr_stu[bi_st, :n_a_st].astype(np.float64), 0.0)
                                sp_st = float(pv_st.sum())
                                if sp_st > 0.0 and np.isfinite(sp_st):
                                    pv_st /= sp_st
                                    stu_act_by_s[s_st] = int(self.rng_np.choice(n_a_st, p=pv_st))
                                else:
                                    stu_act_by_s[s_st] = int(np.argmax(al_st))

                    slot_acts: list[tuple[int, int]] = []
                    for s in all_slots:
                        tr_s = self.slots[s]
                        enc_s = tr_s.cur_encoded
                        n_a = len(enc_s.act_rows)
                        allow = enc_s.act_allowed[:n_a]
                        if s in stu_act_by_s:
                            a_idx = stu_act_by_s[s]
                            t_kl_v: np.ndarray | None = kl_by_s.get(s)
                        elif s in act_by_s:
                            p_act = np.where(allow, act_by_s[s].astype(np.float64), 0.0)
                            s_p = float(p_act.sum())
                            if s_p > 0.0 and np.isfinite(s_p):
                                p_act /= s_p
                                a_idx = int(self.rng_np.choice(n_a, p=p_act))
                            else:
                                a_idx = int(np.argmax(allow))
                            t_kl_v = kl_by_s[s]
                        else:
                            a_idx = int(np.argmax(allow)) if bool(allow.any()) else 0
                            t_kl_v = None

                        eng_row = int(enc_s.act_rows[a_idx])
                        tr_s.encoded_steps.append(enc_s)
                        tr_s.facts_list.append(tr_s.cur_facts)
                        tr_s.action_indices.append(a_idx)
                        tr_s.logps.append(0.0)
                        tr_s.values.append(0.0)
                        assert tr_s.teacher_probs_steps is not None
                        tr_s.teacher_probs_steps.append(t_kl_v)
                        if t_kl_v is not None and tr_s.ep_demo_cache is not None:
                            tr_s.ep_demo_cache.append((enc_s, t_kl_v, int(tr_s.cur_facts.total_floor)))
                        tr_s.prev_engine_action = eng_row
                        self.global_steps += 1
                        raw_steps_harvested += 1
                        slot_acts.append((a_idx, eng_row))

                    if self.use_mp_pool:
                        assert self.pool is not None
                        for c_idx in range(len(self.pool.cohorts)):
                            per_w: dict[int, list[tuple[int, int, int, tuple[str, ...], str, int, int]]] = {
                                w: [] for w in self.pool.cohorts[c_idx]
                            }
                            for w in self.pool.cohorts[c_idx]:
                                s0, s1 = self.pool.slot_ranges[w]
                                for local_j, g_slot in enumerate(range(s0, s1)):
                                    a_idx, eng_row = slot_acts[g_slot]
                                    rep_ch, rep_sd, _ = self.sampler.sample_episode_spec(allowed_chars=wave_chars)
                                    per_w[w].append(
                                        (
                                            local_j,
                                            a_idx,
                                            eng_row,
                                            rep_ch,
                                            rep_sd,
                                            cfg.ascension,
                                            cfg.max_decisions_per_seat,
                                        )
                                    )
                            self.pool.send_cohort_step(c_idx, per_w)

                        for c_idx in range(len(self.pool.cohorts)):
                            replies = self.pool.recv_cohort_step(c_idx)
                            for w in self.pool.cohorts[c_idx]:
                                s0, _ = self.pool.slot_ranges[w]
                                for local_j, rep in enumerate(replies[w]):
                                    g_slot = s0 + local_j
                                    tr_s = self.slots[g_slot]
                                    if rep.crashed:
                                        tr_s.clear_accumulated()
                                        if tr_s.ep_demo_cache is not None:
                                            tr_s.ep_demo_cache.clear()
                                        tr_s.prev_engine_action = None
                                        tr_s.characters = rep.next_characters
                                        tr_s.seed = rep.next_seed
                                        tr_s.n_seats = rep.next_n_seats
                                        tr_s.cur_encoded = rep.next_encoded
                                        tr_s.cur_facts = rep.next_facts
                                        tr_s.cur_macro_payload = rep.next_macro_payload
                                    elif rep.episode_done:
                                        assert rep.term_facts is not None
                                        outcome = _flush_harvest_trajectory(tr_s, rep.term_facts, True, 0.0)
                                        if rep.ep_stats is not None:
                                            if not outcome.dropped:
                                                harvest_eps.append(rep.ep_stats)
                                                self._harvest_winning_episode(tr_s, rep.ep_stats)
                                            self._record_finished_episode(rep.ep_stats, outcome.dropped)
                                        if tr_s.ep_demo_cache is not None:
                                            tr_s.ep_demo_cache.clear()
                                        tr_s.clear_accumulated()
                                        tr_s.prev_engine_action = None
                                        tr_s.characters = rep.next_characters
                                        tr_s.seed = rep.next_seed
                                        tr_s.n_seats = rep.next_n_seats
                                        tr_s.cur_encoded = rep.next_encoded
                                        tr_s.cur_facts = rep.next_facts
                                        tr_s.cur_macro_payload = rep.next_macro_payload
                                    else:
                                        tr_s.cur_encoded = rep.next_encoded
                                        tr_s.cur_facts = rep.next_facts
                                        tr_s.cur_macro_payload = rep.next_macro_payload
                    else:
                        assert self._thread_exec is not None

                        def _step_loc_h(s_idx: int) -> tuple[int, bool, Facts | None, dict[str, Any] | None]:
                            a_i, e_r = slot_acts[s_idx]
                            tr_l = self.slots[s_idx]
                            assert tr_l.guard is not None
                            tr_l.guard.record(a_i)
                            tr_l.total_decisions += 1
                            try:
                                fn = self.local_hosts[s_idx].step(e_r)
                            except (HostError, OSError):
                                return (s_idx, True, None, None)
                            if fn.is_terminal:
                                tf = frame_facts(fn)
                                st = {
                                    "characters": tr_l.characters,
                                    "seed": tr_l.seed,
                                    "lineup": "+".join(tr_l.characters),
                                    "n_players": tr_l.n_seats,
                                    "win": int(int(fn.result) == int(Result.WIN)),
                                    "floor": int(fn.gvals[G.TOTAL_FLOOR]),
                                    "combats": int(fn.gvals[G.COMBATS_WON]),
                                    "elites": int(fn.gvals[G.ELITES_WON]),
                                    "bosses": int(fn.gvals[G.BOSSES_WON]),
                                    "decisions": tr_l.total_decisions,
                                }
                                return (s_idx, False, tf, st)
                            tr_l.frame = fn
                            tr_l.cur_facts = frame_facts(fn)
                            allw = tr_l.guard.observe(fn)
                            ob = build_eera_from_host_frame(fn, self.cat, validate=False)
                            tr_l.cur_encoded = encode_observation(ob, self.cat, self.net.cfg.num_attr_buckets, allowed_mask=allw)
                            tr_l.cur_macro_payload = bytes(fn.payload)
                            return (s_idx, False, None, None)

                        for s_idx, crsh, tf_l, st_l in list(self._thread_exec.map(_step_loc_h, all_slots)):
                            if crsh or (tf_l is not None and st_l is not None):
                                tr_l = self.slots[s_idx]
                                if (not crsh) and tf_l is not None and st_l is not None:
                                    oc = _flush_harvest_trajectory(tr_l, tf_l, True, 0.0)
                                    if not oc.dropped:
                                        harvest_eps.append(st_l)
                                        self._harvest_winning_episode(tr_l, st_l)
                                    self._record_finished_episode(st_l, oc.dropped)
                                while True:
                                    ch_n, sd_n, _ = self.sampler.sample_episode_spec(allowed_chars=wave_chars)
                                    cids_n = character_ids(ch_n, self.cat)
                                    try:
                                        fn0 = self.local_hosts[s_idx].reset_with(
                                            ResetCmd(
                                                characters=cids_n,
                                                ascension=cfg.ascension,
                                                seed=seed_to_wire(sd_n),
                                                flags=self.flags,
                                                max_decisions=cfg.max_decisions_per_seat * len(cids_n),
                                            )
                                        )
                                    except (HostError, OSError):
                                        continue
                                    if not fn0.is_terminal:
                                        grd = ActionCycleGuard()
                                        al0 = grd.observe(fn0)
                                        ob0 = build_eera_from_host_frame(fn0, self.cat, validate=False)
                                        en0 = encode_observation(ob0, self.cat, self.net.cfg.num_attr_buckets, allowed_mask=al0)
                                        self.slots[s_idx] = _SlotTrajectory(
                                            characters=ch_n,
                                            seed=sd_n,
                                            n_seats=len(cids_n),
                                            cur_encoded=en0,
                                            cur_facts=frame_facts(fn0),
                                            encoded_steps=[],
                                            facts_list=[],
                                            action_indices=[],
                                            logps=[],
                                            values=[],
                                            cur_macro_payload=bytes(fn0.payload),
                                            macro_payloads=[],
                                            frame=fn0,
                                            guard=grd,
                                            total_decisions=0,
                                            teacher_drives=True,
                                        )
                                        break

                    if r_i % 250 == 0 or r_i == rounds_per_wave:
                        el_w = max(1e-3, time.time() - t_w0)
                        w_sps = (r_i * cfg.num_envs) / el_w
                        h_wr = float(np.mean([e["win"] for e in harvest_eps])) if harvest_eps else 0.0
                        h_fl = float(np.mean([e["floor"] for e in harvest_eps])) if harvest_eps else 0.0
                        print(
                            f"  [Wave {w_idx + 1} r={r_i}/{rounds_per_wave}] {w_sps:5.0f} st/s | "
                            f"done_eps={len(harvest_eps)} teacher_win={h_wr*100:5.1f}% fl={h_fl:5.2f} | "
                            f"dataset={len(distil_dataset):,} demo_buf={len(self.winning_demo_buf):,}",
                            flush=True,
                        )

                # Also capture any deep in-progress Act-2/Act-3 Co-op runs (>= Floor 20) at wave end
                deep_open = [
                    s
                    for s in all_slots
                    if len(self.slots[s].encoded_steps) >= 64 and int(self.slots[s].cur_facts.total_floor) >= 20
                ]
                if not distil_dataset:
                    deep_open = [s for s in all_slots if len(self.slots[s].encoded_steps) > 0]
                if deep_open:
                    with torch.no_grad():
                        b_open = collate_encoded_observations([self.slots[s].cur_encoded for s in deep_open], device=dev)
                        with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                            bv_open = self.ema_net(b_open).value.float().cpu().numpy()
                    for bi_o, s_o in enumerate(deep_open):
                        _flush_harvest_trajectory(self.slots[s_o], self.slots[s_o].cur_facts, False, float(bv_open[bi_o]))
        finally:
            self.sampler.coop_prob = orig_coop_prob
            self.sampler.hard_replay_prob = orig_hard_prob
            if self.use_mp_pool:
                self._reset_all_mp_slots()
            else:
                self.slots = [self._reset_local_slot(s) for s in range(cfg.num_envs)]

        t_harvest = time.time() - t_h0
        # Free ~2.8 GiB of SpireNet VRAM before high-throughput multi-epoch GPU backprop!
        self._ensure_macro_teacher(False)

        N_ds = len(distil_dataset)
        if N_ds == 0:
            return {
                "harvest_raw_steps": raw_steps_harvested,
                "dataset_size": 0,
                "train_win_rate": 0.0,
                "train_mean_floor": 0.0,
                "train_mean_bosses": 0.0,
            }

        self.net.train()
        mbs_per_ep = max(1, N_ds // max(4, mb_sz))
        total_mbs_plan = max(1, distil_epochs * mbs_per_ep)
        ema_reset_ep = 1 if distil_epochs >= 3 else 0
        distil_ema_decay = 0.994
        global_mb_step = 0
        last_ep_tkl = 0.0
        last_ep_vf = 0.0
        t_d0 = time.time()

        def _prep_ds_mb(idx_arr: np.ndarray) -> tuple[Any, list[RolloutTransition]]:
            its = [distil_dataset[int(k)] for k in idx_arr]
            cb = collate_encoded_observations([x.encoded for x in its], device="cpu")
            return cb, its

        def _item_distil_w(it: RolloutTransition) -> float:
            base_w = 2.40 if it.is_macro else 1.0
            if it.total_floor >= 44:
                return base_w * 3.40
            if it.total_floor >= 31:
                return base_w * 2.65
            if 15 <= it.total_floor <= 17:
                return base_w * 1.80
            if it.total_floor >= 18:
                return base_w * 1.65
            return base_w

        def _distil_chunk_step(c_batch: Any, c_items: list[RolloutTransition], g_scale: float) -> torch.Tensor:
            mb_b = c_batch.to(dev)
            has_w = any(it.win_mask for it in c_items)
            has_f = any(it.floors_mask for it in c_items)
            has_h = any(it.hp_mask for it in c_items)

            v_targ_t = torch.tensor([it.value_target for it in c_items], dtype=torch.float32, device=dev)
            sw_t = torch.tensor(
                [_item_distil_w(it) for it in c_items],
                dtype=torch.float32,
                device=dev,
            )
            ent_w_t = torch.tensor(
                [0.25 * (cfg.macro_ent_coef if it.is_macro else cfg.combat_ent_coef) for it in c_items],
                dtype=torch.float32,
                device=dev,
            )
            ent_norm_t = torch.tensor(
                [max(1.0, math.log(max(2, it.n_legal))) for it in c_items],
                dtype=torch.float32,
                device=dev,
            )

            with torch.autocast(device_type=dev.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.net(mb_b)

            logits_f = out.action_logits.float()
            log_probs_all = F.log_softmax(logits_f, dim=-1)
            probs_all = torch.exp(log_probs_all) * mb_b.action_mask.float()

            raw_ent = -(probs_all * log_probs_all.masked_fill(~mb_b.action_mask, 0.0)).sum(dim=-1)
            norm_ent = raw_ent / ent_norm_t
            ent_bonus = (ent_w_t * norm_ent).mean()

            val_loss = self.net.hl_gauss_loss(out.val_logits, v_targ_t, sample_weights=sw_t)

            aux_l = torch.zeros((), dtype=torch.float32, device=dev)
            if has_w:
                wt_t = torch.tensor([it.win_target for it in c_items], dtype=torch.float32, device=dev)
                wm_t = torch.tensor(
                    [_item_distil_w(it) if it.win_mask else 0.0 for it in c_items],
                    dtype=torch.float32,
                    device=dev,
                )
                pw_v = F.binary_cross_entropy_with_logits(out.pwin_logit.float(), wt_t, reduction="none")
                aux_l = aux_l + cfg.pwin_coef * ((pw_v * wm_t).sum() / wm_t.sum().clamp_min(1.0))
            if has_f:
                ft_t = torch.tensor([it.floors_target for it in c_items], dtype=torch.float32, device=dev)
                fm_t = torch.tensor(
                    [_item_distil_w(it) if it.floors_mask else 0.0 for it in c_items],
                    dtype=torch.float32,
                    device=dev,
                )
                fl_v = F.smooth_l1_loss(out.floors_pred.float(), ft_t, reduction="none")
                aux_l = aux_l + cfg.floors_coef * ((fl_v * fm_t).sum() / fm_t.sum().clamp_min(1.0))
            if has_h:
                ht_t = torch.tensor([it.hp_target for it in c_items], dtype=torch.float32, device=dev)
                hm_t = torch.tensor([1.0 if it.hp_mask else 0.0 for it in c_items], dtype=torch.float32, device=dev)
                hp_v = F.smooth_l1_loss(out.hp_pred.float(), ht_t, reduction="none")
                aux_l = aux_l + cfg.hp_aux_coef * ((hp_v * hm_t).sum() / hm_t.sum().clamp_min(1.0))

            B_mb, A_max = mb_b.action_mask.shape
            t_np = np.zeros((B_mb, A_max), dtype=np.float32)
            t_w_np = np.zeros((B_mb,), dtype=np.float32)
            for r_i, it in enumerate(c_items):
                if it.teacher_probs is not None:
                    k_len = min(A_max, len(it.teacher_probs))
                    t_np[r_i, :k_len] = it.teacher_probs[:k_len]
                    t_w_np[r_i] = _item_distil_w(it)
            t_probs_t = torch.from_numpy(t_np).to(dev) * mb_b.action_mask.float()
            t_w_t = torch.from_numpy(t_w_np).to(dev)
            t_probs_t = t_probs_t / t_probs_t.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            safe_lps = log_probs_all.masked_fill(~mb_b.action_mask, 0.0)
            safe_lpt = torch.where(
                t_probs_t > 1e-8,
                torch.log(t_probs_t.clamp_min(1e-8)),
                torch.zeros_like(t_probs_t),
            )
            kl_rows = (t_probs_t * (safe_lpt - safe_lps)).sum(dim=-1).clamp_min(0.0)
            t_kl = (kl_rows * t_w_t).sum() / t_w_t.sum().clamp_min(1.0)

            loss = (kl_weight * t_kl + cfg.value_coef * val_loss + aux_l - ent_bonus) * g_scale
            if self.scaler.is_enabled():
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            return torch.stack([t_kl.detach(), val_loss.detach(), aux_l.detach(), norm_ent.mean().detach()]) * g_scale

        print(
            f"[GPU Pre-Distillation] Dataset={N_ds:,} multi-legal 51-floor transitions | "
            f"Epochs={distil_epochs} | MB={mb_sz} | Cosine LR={lr_start:.2e}->{lr_end:.2e}",
            flush=True,
        )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as col_pool:
            for ep_idx in range(distil_epochs):
                t_ep0 = time.time()
                perm = self.rng_np.permutation(N_ds)
                mb_slices = [
                    perm[s0 : s0 + mb_sz]
                    for s0 in range(0, N_ds, mb_sz)
                    if len(perm[s0 : s0 + mb_sz]) >= 4
                ]
                ep_acc = torch.zeros(4, dtype=torch.float32, device=dev)
                ep_mbs = 0

                pf_q: deque[concurrent.futures.Future[Any]] = deque()
                nx_i = 0
                while nx_i < min(6, len(mb_slices)):
                    pf_q.append(col_pool.submit(_prep_ds_mb, mb_slices[nx_i]))
                    nx_i += 1

                while pf_q:
                    fut = pf_q.popleft()
                    if nx_i < len(mb_slices):
                        pf_q.append(col_pool.submit(_prep_ds_mb, mb_slices[nx_i]))
                        nx_i += 1
                    cpu_b, mb_its = fut.result()

                    prog = min(1.0, global_mb_step / max(1, total_mbs_plan - 1))
                    cur_lr = lr_end + 0.5 * (lr_start - lr_end) * (1.0 + math.cos(math.pi * prog))
                    for pg in self.optimizer.param_groups:
                        pg["lr"] = cur_lr
                    global_mb_step += 1

                    self.optimizer.zero_grad(set_to_none=True)
                    try:
                        mv = _distil_chunk_step(cpu_b, mb_its, 1.0)
                    except torch.cuda.OutOfMemoryError:
                        self.optimizer.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                        mid = max(2, len(mb_its) // 2)
                        s1, s2 = mb_its[:mid], mb_its[mid:]
                        b1 = collate_encoded_observations([x.encoded for x in s1], device="cpu")
                        b2 = collate_encoded_observations([x.encoded for x in s2], device="cpu")
                        mv = _distil_chunk_step(b1, s1, len(s1) / len(mb_its)) + _distil_chunk_step(
                            b2, s2, len(s2) / len(mb_its)
                        )

                    if self.scaler.is_enabled():
                        self.scaler.unscale_(self.optimizer)
                        nn.utils.clip_grad_norm_(self._net_params, cfg.max_grad_norm)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        nn.utils.clip_grad_norm_(self._net_params, cfg.max_grad_norm)
                        self.optimizer.step()

                    _update_ema_fast(
                        self._ema_params,
                        self._net_params,
                        self._ema_buffers,
                        self._net_buffers,
                        distil_ema_decay,
                    )
                    ep_acc += mv
                    ep_mbs += 1

                if ep_idx == ema_reset_ep:
                    # Snap EMA once net has crossed the mode-transition valley so final epochs average cleanly!
                    with torch.no_grad():
                        for p_e, p_n in zip(self._ema_params, self._net_params):
                            p_e.data.copy_(p_n.data)
                        for b_e, b_n in zip(self._ema_buffers, self._net_buffers):
                            b_e.data.copy_(b_n.data)

                ep_np = (ep_acc.cpu().numpy().astype(np.float64)) / max(1, ep_mbs)
                last_ep_tkl = float(ep_np[0])
                last_ep_vf = float(ep_np[1])
                self.cur_update += 1
                print(
                    f"  [Distil Ep {ep_idx + 1}/{distil_epochs}] mbs={ep_mbs} lr={cur_lr:.2e} | "
                    f"tkl={ep_np[0]:.4f} vf={ep_np[1]:.4f} aux={ep_np[2]:.4f} ent={ep_np[3]:.3f} | "
                    f"t={time.time() - t_ep0:.1f}s",
                    flush=True,
                )

        t_distil = time.time() - t_d0
        distil_dataset.clear()
        h_wr_f = float(np.mean([e["win"] for e in harvest_eps])) if harvest_eps else 0.0
        h_fl_f = float(np.mean([e["floor"] for e in harvest_eps])) if harvest_eps else 0.0
        h_bo_f = float(np.mean([e["bosses"] for e in harvest_eps])) if harvest_eps else 0.0
        h_el_f = float(np.mean([e["elites"] for e in harvest_eps])) if harvest_eps else 0.0
        return {
            "cur_update": self.cur_update,
            "global_steps": self.global_steps,
            "harvest_raw_steps": raw_steps_harvested,
            "dataset_size": N_ds,
            "distil_epochs": distil_epochs,
            "final_teacher_kl": round(last_ep_tkl, 4),
            "final_value_loss": round(last_ep_vf, 4),
            "harvest_episodes": len(harvest_eps),
            "train_win_rate": h_wr_f,
            "train_mean_floor": h_fl_f,
            "train_mean_elites": h_el_f,
            "train_mean_bosses": h_bo_f,
            "winning_demo_buf_size": len(self.winning_demo_buf),
            "harvest_sec": round(t_harvest, 1),
            "distil_sec": round(t_distil, 1),
        }

    def run_updates(
        self,
        num_updates: int,
        *,
        lr_override: float | None = None,
        hp_coef_override: float | None = None,
        macro_kl_override: float | None = None,
        full_kl_override: float | None = None,
        dagger_beta_override: float | None = None,
        run_periodic_eval: bool = True,
        save_checkpoints: bool = True,
    ) -> dict[str, Any]:
        """Run ``num_updates`` high-speed DAgger/PPO updates on the warm SpireHost pool."""
        cfg = self.cfg
        latest_ckpt = self.ckpt_dir / "latest.pt"
        best_ckpt = self.ckpt_dir / "best_dev_a10.pt"
        last_eval_report: dict[str, Any] = {}
        last_rec: dict[str, Any] = {}
        target_end_upd = self.cur_update + num_updates
        cur_macro_kl = float(macro_kl_override) if macro_kl_override is not None else float(cfg.macro_kl_coef)
        cur_full_kl = float(full_kl_override) if full_kl_override is not None else float(cfg.full_kl_coef)
        cur_dagger_beta = float(dagger_beta_override) if dagger_beta_override is not None else float(cfg.dagger_beta)
        want_any_teacher = (
            (cur_full_kl > 0.0) or (cur_dagger_beta > 0.0) or (cur_macro_kl > 0.0) or bool(cfg.v7_stage1_distill)
        )
        # Ensure teacher worker state matches active guidance before rollout starts
        self._ensure_macro_teacher(want_any_teacher)
        want_macro_offline = (cur_full_kl <= 0.0) and (cur_macro_kl > 0.0) and (self.teacher_client is not None)
        n_sl = len(self.slots)
        n_t_slots = int(round(max(0.0, min(1.0, cur_dagger_beta)) * n_sl))
        homo_idxs = [i for i in range(n_sl) if (i % 4 != 3)]
        hetero_idxs = [i for i in range(n_sl) if (i % 4 == 3)]
        self.rng_np.shuffle(homo_idxs)
        self.rng_np.shuffle(hetero_idxs)
        ordered_sl = homo_idxs + hetero_idxs
        t_set = set(ordered_sl[:n_t_slots])
        for idx_s, tr_s in enumerate(self.slots):
            tr_s.teacher_drives = idx_s in t_set

        for upd in range(self.cur_update + 1, target_end_upd + 1):
            self.cur_update = upd
            t_upd0 = time.time()
            frac = min(1.0, max(0.0, (upd - 1) / max(1, cfg.total_updates - 1)))

            if lr_override is not None:
                cur_lr = float(lr_override)
            else:
                cur_lr = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in self.optimizer.param_groups:
                pg["lr"] = cur_lr

            if hp_coef_override is not None:
                cur_hp_coef = float(hp_coef_override)
            else:
                cur_hp_coef = cfg.hp_coef_start + frac * (cfg.hp_coef_end - cfg.hp_coef_start)
            if cfg.enable_v6:
                reward_cfg = RewardConfig(
                    floor=0.020,
                    elite=0.068,
                    boss=0.245,
                    win=0.400,
                    death=-0.185,
                    gamma=cfg.gamma,
                    hp_coef=cur_hp_coef * 1.68,
                )
            else:
                reward_cfg = RewardConfig(
                    floor=0.020,
                    elite=0.065,
                    boss=0.220,
                    win=0.350,
                    death=-0.180,
                    gamma=cfg.gamma,
                    hp_coef=cur_hp_coef * 1.6,
                )

            # Phase A: High-throughput episode-complete rollout (with online DAgger + Full-KL when active)
            if self.use_mp_pool:
                raw_buf = self._collect_rollout_mp_pingpong(
                    cfg.steps_per_update,
                    reward_cfg,
                    want_macro_offline,
                    cur_dagger_beta=cur_dagger_beta,
                    cur_full_kl=cur_full_kl,
                )
            else:
                raw_buf = self._collect_rollout_threaded(
                    cfg.steps_per_update,
                    reward_cfg,
                    want_macro_offline,
                    cur_dagger_beta=cur_dagger_beta,
                    cur_full_kl=cur_full_kl,
                )
            t_rollout = time.time() - t_upd0
            N_raw = len(raw_buf)
            if N_raw == 0:
                continue

            # Phase B: Buffer preparation + 1-Epoch GPU V-Trace PPO + Teacher KL
            t_learn0 = time.time()
            train_buf, t_teacher = self._prepare_train_buffer(raw_buf, cur_macro_kl, cur_full_kl)
            lstats = self._ppo_learn_step(
                train_buf,
                cur_macro_kl_coef=cur_macro_kl,
                cur_full_kl_coef=cur_full_kl,
                cur_dagger_beta=cur_dagger_beta,
            )
            t_learn = time.time() - t_learn0

            mean_win = float(np.mean([e["win"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0
            mean_fl = float(np.mean([e["floor"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0
            mean_el = float(np.mean([e["elites"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0
            mean_bo = float(np.mean([e["bosses"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0
            sps = N_raw / max(1e-3, t_rollout + t_learn)
            eff_kl_disp = cur_full_kl if cur_full_kl > 0.0 else cur_macro_kl

            rec: dict[str, Any] = {
                "update": upd,
                "global_steps": self.global_steps,
                "lr": cur_lr,
                "hp_coef": cur_hp_coef,
                "macro_kl_coef": cur_macro_kl,
                "full_kl_coef": cur_full_kl,
                "dagger_beta": cur_dagger_beta,
                "transitions": N_raw,
                "steps_per_sec": round(sps, 1),
                "episodes_window": len(self.ep_stats_window),
                "train_win_rate": mean_win,
                "train_mean_floor": mean_fl,
                "train_mean_elites": mean_el,
                "train_mean_bosses": mean_bo,
                **lstats,
                "rollout_sec": round(t_rollout, 2),
                "teacher_sec": round(t_teacher, 2),
                "learn_sec": round(t_learn, 2),
            }

            print(
                f"[Upd {upd:03d}] steps={self.global_steps:,} ({sps:5.0f} st/s) | "
                f"fl={mean_fl:5.2f} win={mean_win*100:4.1f}% el={mean_el:.2f} boss={mean_bo:.3f} (beta={cur_dagger_beta:.2f}) | "
                f"pi={rec['policy_loss']:.3f} vf={rec['value_loss']:.3f} tkl={rec['macro_teacher_kl']:.3f}(w={eff_kl_disp:.2f}) "
                f"ent={rec['norm_entropy']:.3f} kl={rec['approx_kl']:.4f} | "
                f"kept={len(train_buf)}/{N_raw} t={t_rollout:.1f}+{t_learn:.1f}s",
                flush=True,
            )

            # Phase C: Optional Official A10 Dev Validation
            should_eval = run_periodic_eval and (
                (cfg.eval_every > 0 and upd % cfg.eval_every == 0) or (upd == target_end_upd)
            )
            if should_eval and cfg.eval_dev_per_char > 0:
                dev_jobs = load_official_1p_a10_jobs(split="dev1000", limit_per_character=cfg.eval_dev_per_char)
                if cfg.eval_coop_limit > 0:
                    dev_jobs.extend(load_official_coop_a10_jobs(split="val", limit=cfg.eval_coop_limit))

                dev_report = self.evaluate_jobs_warm(dev_jobs, use_ema=True, temperature=0.0)
                last_eval_report = dev_report
                dev_score = (
                    float(dev_report["win_rate"]),
                    float(dev_report["mean_floor"]),
                    float(dev_report["mean_bosses_won"]),
                )
                rec["dev_a10_win_rate"] = dev_score[0]
                rec["dev_a10_mean_floor"] = dev_score[1]
                rec["dev_a10_mean_bosses"] = dev_score[2]

                (self.eval_dir / f"dev_a10_upd_{upd:04d}.json").write_text(
                    json.dumps(dev_report, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                print(
                    f"  >>> [Official A10 Dev Eval @ Upd {upd}] episodes={dev_report['total']} "
                    f"win={dev_score[0]*100:.2f}% mean_floor={dev_score[1]:.2f} "
                    f"max_floor={dev_report['max_floor']} bosses={dev_score[2]:.3f}",
                    flush=True,
                )
                if dev_score > self.best_dev_score:
                    self.best_dev_score = dev_score
                    if save_checkpoints:
                        save_eera_checkpoint(
                            best_ckpt,
                            self.net,
                            self.ema_net,
                            self.optimizer,
                            upd,
                            self.global_steps,
                            self.best_dev_score,
                            cfg,
                            extra_metrics=rec,
                        )
                        print(f"  >>> [New Best A10 Dev Checkpoint] score={self.best_dev_score} -> {best_ckpt}", flush=True)

            last_rec = rec
            with self.metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if save_checkpoints:
                save_eera_checkpoint(
                    latest_ckpt,
                    self.net,
                    self.ema_net,
                    self.optimizer,
                    upd,
                    self.global_steps,
                    self.best_dev_score,
                    cfg,
                    extra_metrics=rec,
                )
                if not best_ckpt.is_file():
                    save_eera_checkpoint(
                        best_ckpt,
                        self.net,
                        self.ema_net,
                        self.optimizer,
                        upd,
                        self.global_steps,
                        self.best_dev_score,
                        cfg,
                        extra_metrics=rec,
                    )

        char_summary = {
            c: (round(float(np.mean(dq)), 2) if dq else 0.0) for c, dq in self.per_char_floors.items()
        }
        return {
            "latest_checkpoint": str(latest_ckpt),
            "best_checkpoint": str(best_ckpt),
            "best_dev_score": list(self.best_dev_score),
            "cur_update": self.cur_update,
            "global_steps": self.global_steps,
            "train_win_rate": float(np.mean([e["win"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0,
            "train_mean_floor": float(np.mean([e["floor"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0,
            "train_mean_elites": float(np.mean([e["elites"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0,
            "train_mean_bosses": float(np.mean([e["bosses"] for e in self.ep_stats_window])) if self.ep_stats_window else 0.0,
            "per_char_train_floors": char_summary,
            "v6_vault_counts": self.v6_vault_counts() if cfg.enable_v6 else {},
            "last_policy_loss": float(last_rec.get("policy_loss", 0.0)),
            "last_value_loss": float(last_rec.get("value_loss", 0.0)),
            "last_aux_loss": float(last_rec.get("aux_loss", 0.0)),
            "last_macro_teacher_kl": float(last_rec.get("macro_teacher_kl", 0.0)),
            "last_epochs_ran": int(last_rec.get("epochs_ran", 0)),
            "last_eval_report": last_eval_report,
        }

    def close(self) -> None:
        if self.teacher_client is not None:
            self.teacher_client.close()
            self.teacher_client = None
        if self.pool is not None:
            self.pool.close()
            self.pool = None
        if self._thread_exec is not None:
            self._thread_exec.shutdown(wait=True)
            self._thread_exec = None
        for h in self.local_hosts:
            try:
                h.close()
            except Exception:
                pass
        self.local_hosts.clear()


def train_eera(cfg: TrainConfig) -> dict[str, Any]:
    """Execute end-to-end multi-role 1-4P EERA V5.3 PPO training & A10 dev validation."""
    engine = PersistentGPUTrainer(cfg)
    try:
        rem_updates = max(0, cfg.total_updates - engine.cur_update)
        if rem_updates == 0:
            rem_updates = cfg.total_updates
        return engine.run_updates(rem_updates, run_periodic_eval=True, save_checkpoints=True)
    finally:
        engine.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Unified 6-Character & 1-4P EERA V5.3 RL Model on SpireHost.")
    ap.add_argument("--run-dir", type=str, default="runs/eera_v53_unified_a10")
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--num-actor-procs", type=int, default=None)
    ap.add_argument("--total-updates", type=int, default=60)
    ap.add_argument("--steps-per-update", type=int, default=1024)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--minibatch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--min-lr", type=float, default=4.0e-5)
    ap.add_argument("--coop-prob", type=float, default=0.40)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--eval-dev-per-char", type=int, default=20)
    ap.add_argument("--eval-coop-limit", type=int, default=24)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--local-layers", type=int, default=4)
    ap.add_argument("--team-layers", type=int, default=8)
    ap.add_argument("--decoder-layers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--host-dir", type=str, default=None)
    ap.add_argument("--dotnet", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    args = ap.parse_args()

    cfg = TrainConfig(
        run_dir=args.run_dir,
        num_envs=args.num_envs,
        num_actor_procs=args.num_actor_procs,
        total_updates=args.total_updates,
        steps_per_update=args.steps_per_update,
        ppo_epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        min_lr=args.min_lr,
        coop_prob=args.coop_prob,
        eval_every=args.eval_every,
        eval_dev_per_char=args.eval_dev_per_char,
        eval_coop_limit=args.eval_coop_limit,
        d_model=args.d_model,
        local_layers=args.local_layers,
        team_layers=args.team_layers,
        decoder_layers=args.decoder_layers,
        seed=args.seed,
        device=args.device,
        host_dir=args.host_dir,
        dotnet_bin=args.dotnet,
        resume=args.resume,
    )
    train_eera(cfg)


if __name__ == "__main__":
    main()
