"""EERA V5.3 Neural Network Architecture, Tensor Encoder & HL-Gauss Critic.

Implements ``idea/EERA.md`` Section 5 verbatim for unified 6-character + 1-4P Co-op RL:
  - Entity encoding:
      x_i = x_i^{attr} (16,384 hashed slots, [exists, asinh(v)/3], 1/sqrt(N) norm)
          + x_i^{id}   (32-dim identity embedding -> d_model)
          + x_i^{eff}  (64-dim ordered Effect clauses -> GRU(128) -> d_model; 0 if empty)
  - Stage 1 (Relational MP): hold out ``is_target_preview`` parameters; run 2 rounds of
    typed directed message passing over ``links``.
  - Stage 2 (Local Transformer): group non-preview entities into player seats (0..N_p-1)
    and public board (-1); prepend 8 learnable summary vectors per group; run 4 Pre-LN
    Transformer layers within each group -> entity detail table ``D`` + group summaries.
  - Stage 3 (Team Transformer): 1 global vector + (N_p + 1) * 8 group summaries
    (17 tokens in 1P, 41 tokens in 4P) -> 8 Pre-LN Transformer layers.
  - Stage 4 (Action Query Decoder): restore ``is_target_preview`` parameter vectors into ``D``;
    build 5-part action queries ``[D[actor], B(verb, flags, aux), D[source], D[target], sum D[previews]]``
    (5 * d_model -> d_model); run 2 Action Decoder layers (candidate self-attn + cross-attn
    over ``[team_tokens | D]``) -> masked action logits.
  - Critic & Auxiliary Heads:
    51-bin HL-Gauss distributional team value head + P(Win) head + floors_left + post-combat HP.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from eera_spire.effect_catalog import (
    CONDITION_TO_ID,
    CONDITIONS,
    DURATION_TO_ID,
    DURATIONS,
    EERACatalog,
    EFFECT_TARGETS,
    OPERATION_TO_ID,
    OPERATIONS,
    TARGET_TO_ID,
    TRIGGER_TO_ID,
    TRIGGERS,
    VALUE_REFS,
    VALUE_TO_ID,
    get_default_eera_catalog,
)
from eera_spire.schema import (
    DECISION_TYPES,
    KIND_TO_ID,
    MACRO_DECISIONS,
    REL_TO_ID,
    RELATIONS,
    VERB_TO_ID,
    VERBS,
    Observation,
)


DECISION_TO_ID: dict[str, int] = {d: i for i, d in enumerate(DECISION_TYPES)}

V6_ENT_FEAT_DIM: int = 18
V6_HIST_LEN: int = 8
V6_HIST_FEAT_DIM: int = 12

V7_CHARACTER_ORDER: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "REGENT",
    "NECROBINDER",
    "FOOL",
)
V7_CHAR_TO_EXPERT: dict[str, int] = {ch: i for i, ch in enumerate(V7_CHARACTER_ORDER)}
V7_COOP_EXPERT_IDX: int = 6
V7_NUM_EXPERTS: int = 7


@dataclass(frozen=True)
class EERAModelConfig:
    """Hyperparameters matching SpireMate EERA V5.3 (``idea/EERA.md`` Section 5) + optional V6.0/V7.0 zero-init adapters."""

    d_model: int = 384
    num_attr_buckets: int = 16384
    num_identities: int = 2048
    id_embed_dim: int = 32
    eff_embed_dim: int = 64
    eff_gru_dim: int = 128
    mp_rounds: int = 2
    group_summary_tokens: int = 8
    local_layers: int = 4
    local_heads: int = 6
    team_layers: int = 8
    team_heads: int = 6
    decoder_layers: int = 2
    decoder_heads: int = 6
    ffn_mult: int = 4
    dropout: float = 0.0
    # 51-bin HL-Gauss distributional value head
    value_bins: int = 51
    value_vmin: float = -0.5
    value_vmax: float = 2.5
    value_sigma: float = 0.05
    # V6.0 (Stage 6 + Stage 7): Zero-Init Continuous Side-Adapters & Episodic History GRU (default False for V5.7)
    enable_v6_adapters: bool = False
    # V7.0: 6 Character LoRA Experts (0..5) + 1 Co-op Synergy LoRA Expert (6) with ParameterList physical isolation
    enable_v7_lora: bool = False
    lora_rank: int = 36
    lora_alpha: float = 72.0
    num_lora_experts: int = V7_NUM_EXPERTS


@lru_cache(maxsize=65536)
def _hash_attr_slot(feature_key: str, num_buckets: int = 16384) -> int:
    """Process-deterministic CRC32 slot in ``[1, num_buckets - 1]`` (0 reserved for PAD)."""
    h = zlib.crc32(feature_key.encode("utf-8")) & 0xFFFFFFFF
    return 1 + (h % (num_buckets - 1))


@lru_cache(maxsize=4096)
def _hash_kind_cov(kind: str, cov: str, num_buckets: int) -> tuple[int, int]:
    return (
        _hash_attr_slot(f"__kind__={kind}", num_buckets),
        _hash_attr_slot(f"__cov__={cov}", num_buckets),
    )


@lru_cache(maxsize=32768)
def _hash_num_pair(kind: str, key: str, num_buckets: int) -> tuple[int, int]:
    return (
        _hash_attr_slot(f"{kind}:{key}#exists", num_buckets),
        _hash_attr_slot(f"{kind}:{key}#val", num_buckets),
    )


@lru_cache(maxsize=65536)
def _hash_cat_slot(kind: str, key: str, val: str | bool, num_buckets: int) -> int:
    return _hash_attr_slot(f"{kind}:{key}={val}", num_buckets)


class EncodedObs(NamedTuple):
    """Compact CPU numpy representation of a single EERA ``Observation`` for fast PPO replay."""

    decision_id: int
    is_macro: bool
    n_players: int
    ego: int
    n_entities: int
    # Entity arrays (length N_ent)
    kind_ids: np.ndarray          # int32 [N_ent]
    identity_ids: np.ndarray      # int32 [N_ent]
    owner_groups: np.ndarray      # int32 [N_ent] (-1 for public, 0..3 for seats)
    is_preview: np.ndarray        # bool  [N_ent]
    # Flattened CSR attribute bag for all entities in this frame
    attr_slots: np.ndarray        # int32 [N_attr_tot]
    attr_weights: np.ndarray      # float32 [N_attr_tot]
    attr_offsets: np.ndarray      # int32 [N_ent]
    # Sparse Effect sequences (only for entities with len(effects) > 0)
    eff_ent_idx: np.ndarray       # int32 [N_eff_ents]
    eff_tokens: np.ndarray        # int32 [N_eff_ents, L_eff_max, 7]
    eff_lengths: np.ndarray       # int32 [N_eff_ents]
    # Directed relational links (both forward rel_id and reverse rel_id + len(RELATIONS))
    edge_src: np.ndarray          # int32 [N_edges]
    edge_dst: np.ndarray          # int32 [N_edges]
    edge_rel: np.ndarray          # int32 [N_edges]
    # Legal action rows (length N_act)
    act_verb: np.ndarray          # int32 [N_act]
    act_actor: np.ndarray         # int32 [N_act]
    act_source: np.ndarray        # int32 [N_act] (-1 if None)
    act_target: np.ndarray        # int32 [N_act] (-1 if None)
    act_flags_aux: np.ndarray     # float32 [N_act, 10]
    act_prev_ent: np.ndarray      # int32 [N_prev_refs]
    act_prev_act: np.ndarray      # int32 [N_prev_refs]
    act_rows: np.ndarray          # int32 [N_act]
    act_allowed: np.ndarray       # bool  [N_act]
    # Optional V6.0 continuous entity side-vectors & 8-step episodic history (None in V5.7)
    v6_ent_idx: np.ndarray | None = None      # int32 [N_v6_ents]
    v6_ent_feats: np.ndarray | None = None    # float32 [N_v6_ents, V6_ENT_FEAT_DIM]
    v6_hist_seq: np.ndarray | None = None     # float32 [V6_HIST_LEN, V6_HIST_FEAT_DIM]


def with_v6_history(enc: EncodedObs, hist_seq: np.ndarray | None) -> EncodedObs:
    """Attach a copy of ``[V6_HIST_LEN, V6_HIST_FEAT_DIM]`` episodic history to ``enc``."""
    if hist_seq is None:
        return enc
    arr = np.asarray(hist_seq, dtype=np.float32)
    if arr.shape != (V6_HIST_LEN, V6_HIST_FEAT_DIM):
        raise ValueError(f"Expected v6_hist_seq shape {(V6_HIST_LEN, V6_HIST_FEAT_DIM)}, got {arr.shape}")
    return enc._replace(v6_hist_seq=arr.copy())


def _encode_flags_aux(flags: int, aux: int) -> list[float]:
    bits = [1.0 if (flags & (1 << b)) else 0.0 for b in range(8)]
    aux_exists = 1.0 if aux >= 0 else 0.0
    aux_scaled = math.asinh(float(aux)) / 3.0 if aux >= 0 else 0.0
    return bits + [aux_exists, aux_scaled]


def encode_observation(
    obs: Observation,
    catalog: EERACatalog | None = None,
    num_attr_buckets: int = 16384,
    allowed_mask: np.ndarray | None = None,
    v6_hist_seq: np.ndarray | None = None,
) -> EncodedObs:
    """Encode an EERA ``Observation`` into compact numpy arrays (called once per step)."""
    cat = catalog or get_default_eera_catalog()
    n_ent = len(obs.entities)
    kind_ids = np.empty(n_ent, dtype=np.int32)
    identity_ids = np.empty(n_ent, dtype=np.int32)
    owner_groups = np.empty(n_ent, dtype=np.int32)
    is_preview = np.empty(n_ent, dtype=np.bool_)

    attr_slots_list: list[int] = []
    attr_weights_list: list[float] = []
    attr_offsets = np.empty(n_ent, dtype=np.int32)

    eff_ent_indices: list[int] = []
    eff_seqs: list[list[tuple[int, int, int, int, int, int, int]]] = []
    max_eff_len = 0

    v6_ent_indices: list[int] = []
    v6_ent_rows: list[tuple[float, ...]] = []

    edge_src_list: list[int] = []
    edge_dst_list: list[int] = []
    edge_rel_list: list[int] = []
    n_base_rels = len(RELATIONS)
    asinh = math.asinh
    sqrt = math.sqrt
    get_id = cat.get_identity_id

    for i, ent in enumerate(obs.entities):
        ek = ent.kind
        kind_ids[i] = KIND_TO_ID[ek]
        identity_ids[i] = get_id(ek, ent.identity)
        owner_groups[i] = ent.owner_group
        is_preview[i] = ent.is_target_preview

        if ent.v6_vec is not None and len(ent.v6_vec) == V6_ENT_FEAT_DIM:
            v6_ent_indices.append(i)
            v6_ent_rows.append(ent.v6_vec)

        attr_offsets[i] = len(attr_slots_list)
        s_kind, s_cov = _hash_kind_cov(ek, ent.coverage, num_attr_buckets)
        local_slots: list[int] = [s_kind, s_cov]
        local_vals: list[float] = [1.0, 1.0]
        n_feat = 2

        for k, v in ent.attributes.items():
            if v is None:
                continue
            n_feat += 1
            if isinstance(v, (bool, str)):
                local_slots.append(_hash_cat_slot(ek, k, v, num_attr_buckets))
                local_vals.append(1.0)
            else:
                s_ex, s_vl = _hash_num_pair(ek, k, num_attr_buckets)
                local_slots.append(s_ex)
                local_vals.append(1.0)
                local_slots.append(s_vl)
                local_vals.append(asinh(float(v)) / 3.0)

        inv_sqrt = 1.0 / sqrt(float(max(1, n_feat)))
        attr_slots_list.extend(local_slots)
        attr_weights_list.extend(w * inv_sqrt for w in local_vals)

        if ent.effects:
            eff_ent_indices.append(i)
            seq_tuples: list[tuple[int, int, int, int, int, int, int]] = []
            for ef in ent.effects[:12]:
                rep_bucket = 4 if ef.repeat < 0 else min(3, max(0, int(ef.repeat)))
                seq_tuples.append(
                    (
                        TRIGGER_TO_ID.get(ef.trigger, 1),
                        OPERATION_TO_ID.get(ef.operation, 1),
                        TARGET_TO_ID.get(ef.target, 1),
                        VALUE_TO_ID.get(ef.value, 1),
                        CONDITION_TO_ID.get(ef.condition, 1),
                        DURATION_TO_ID.get(ef.duration, 1),
                        rep_bucket,
                    )
                )
            max_eff_len = max(max_eff_len, len(seq_tuples))
            eff_seqs.append(seq_tuples)

        if not ent.is_target_preview:
            for rname, dst in ent.links:
                if not obs.entities[dst].is_target_preview:
                    rid = REL_TO_ID[rname]
                    # Forward directed edge: ent -> dst (e.g. intent --attached_to--> monster)
                    edge_src_list.append(i)
                    edge_dst_list.append(dst)
                    edge_rel_list.append(rid)
                    # Reverse directed edge: dst -> ent with distinct relation type
                    edge_src_list.append(dst)
                    edge_dst_list.append(i)
                    edge_rel_list.append(rid + n_base_rels)

    if eff_ent_indices:
        n_eff = len(eff_ent_indices)
        eff_ent_arr = np.asarray(eff_ent_indices, dtype=np.int32)
        eff_tokens = np.zeros((n_eff, max_eff_len, 7), dtype=np.int32)
        eff_lengths = np.empty(n_eff, dtype=np.int32)
        for idx_e, seq_t in enumerate(eff_seqs):
            L = len(seq_t)
            eff_lengths[idx_e] = L
            eff_tokens[idx_e, :L, :] = seq_t
    else:
        eff_ent_arr = np.zeros(0, dtype=np.int32)
        eff_tokens = np.zeros((0, 0, 7), dtype=np.int32)
        eff_lengths = np.zeros(0, dtype=np.int32)

    n_act = len(obs.actions)
    act_verb = np.empty(n_act, dtype=np.int32)
    act_actor = np.empty(n_act, dtype=np.int32)
    act_source = np.full(n_act, -1, dtype=np.int32)
    act_target = np.full(n_act, -1, dtype=np.int32)
    act_flags_aux = np.empty((n_act, 10), dtype=np.float32)
    act_rows = np.empty(n_act, dtype=np.int32)
    prev_ent_list: list[int] = []
    prev_act_list: list[int] = []

    for a_i, act in enumerate(obs.actions):
        act_verb[a_i] = VERB_TO_ID[act.verb]
        act_actor[a_i] = act.actor
        if act.source is not None:
            act_source[a_i] = act.source
        if act.target is not None:
            act_target[a_i] = act.target
        act_flags_aux[a_i] = _encode_flags_aux(act.flags, act.aux)
        act_rows[a_i] = act.row
        for p_idx in act.previews:
            prev_ent_list.append(p_idx)
            prev_act_list.append(a_i)

    if allowed_mask is not None and len(allowed_mask) == n_act and bool(np.any(allowed_mask)):
        act_allowed = np.asarray(allowed_mask, dtype=np.bool_)
    else:
        act_allowed = np.ones(n_act, dtype=np.bool_)

    is_macro = (obs.decision in MACRO_DECISIONS) or (not obs.in_combat and obs.decision == "CARD_SELECT")

    if v6_ent_indices:
        v6_idx_arr: np.ndarray | None = np.asarray(v6_ent_indices, dtype=np.int32)
        v6_feat_arr: np.ndarray | None = np.asarray(v6_ent_rows, dtype=np.float32)
    else:
        v6_idx_arr = None
        v6_feat_arr = None

    if v6_hist_seq is not None:
        h_arr = np.asarray(v6_hist_seq, dtype=np.float32)
        v6_h_out: np.ndarray | None = h_arr.copy() if h_arr.shape == (V6_HIST_LEN, V6_HIST_FEAT_DIM) else None
    else:
        v6_h_out = None

    return EncodedObs(
        decision_id=DECISION_TO_ID.get(obs.decision, 0),
        is_macro=is_macro,
        n_players=max(1, int(obs.n_players)),
        ego=int(obs.ego),
        n_entities=n_ent,
        kind_ids=kind_ids,
        identity_ids=identity_ids,
        owner_groups=owner_groups,
        is_preview=is_preview,
        attr_slots=np.asarray(attr_slots_list, dtype=np.int32),
        attr_weights=np.asarray(attr_weights_list, dtype=np.float32),
        attr_offsets=attr_offsets,
        eff_ent_idx=eff_ent_arr,
        eff_tokens=eff_tokens,
        eff_lengths=eff_lengths,
        edge_src=np.asarray(edge_src_list, dtype=np.int32),
        edge_dst=np.asarray(edge_dst_list, dtype=np.int32),
        edge_rel=np.asarray(edge_rel_list, dtype=np.int32),
        act_verb=act_verb,
        act_actor=act_actor,
        act_source=act_source,
        act_target=act_target,
        act_flags_aux=act_flags_aux,
        act_prev_ent=np.asarray(prev_ent_list, dtype=np.int32),
        act_prev_act=np.asarray(prev_act_list, dtype=np.int32),
        act_rows=act_rows,
        act_allowed=act_allowed,
        v6_ent_idx=v6_idx_arr,
        v6_ent_feats=v6_feat_arr,
        v6_hist_seq=v6_h_out,
    )


@dataclass
class BatchedEERA:
    """GPU-ready collated batch supporting heterogeneous 1P-4P & variable-size entity/action sets."""

    batch_size: int
    decision_ids: Tensor          # long [B]
    n_players: Tensor             # long [B]
    ego_global_idx: Tensor        # long [B] (index into flattened entities 0..N_tot-1)
    # Flattened entities across batch (total N_tot)
    n_tot_entities: int
    ent_batch_idx: Tensor         # long [N_tot]
    ent_local_idx: Tensor         # long [N_tot] (0..N_ent_b-1)
    max_entities: int
    kind_ids: Tensor              # long [N_tot]
    identity_ids: Tensor          # long [N_tot]
    is_preview: Tensor            # bool [N_tot]
    preview_ent_idx: Tensor       # long [N_prev] (precomputed on CPU: zero GPU nonzero sync)
    # Attribute EmbeddingBag inputs
    attr_slots: Tensor            # long [N_attr_all]
    attr_weights: Tensor          # float [N_attr_all]
    attr_offsets: Tensor          # long [N_tot]
    # Effect GRU inputs (subset of entities with effects)
    eff_global_ent_idx: Tensor    # long [N_eff_all]
    eff_tokens: Tensor            # long [N_eff_all, L_eff_max, 7]
    eff_lengths: Tensor           # long [N_eff_all] (on CPU for pack_padded_sequence)
    # Stage 1 directed relational edges over trunk entities (sorted by relation ID 0..2*R-1)
    edge_src: Tensor              # long [E_all]
    edge_dst: Tensor              # long [E_all]
    edge_rel: Tensor              # long [E_all]
    edge_rel_counts: tuple[int, ...]  # CPU tuple of length 2*len(RELATIONS) for 0-sync contiguous GEMMs
    # Stage 2 Local Transformer group packing (G_tot = sum_b (n_players_b + 1))
    n_groups_tot: int
    max_grp_entities: int
    group_role_ids: Tensor        # long [G_tot] (0=acting/ego seat, 1=ally seat, 2=public board)
    group_sample_idx: Tensor      # long [G_tot] (0..B-1)
    group_slot_in_team: Tensor    # long [G_tot] (0..n_players_b)
    trunk_ent_idx: Tensor         # long [N_trunk] (indices in 0..N_tot-1)
    trunk_grp_idx: Tensor         # long [N_trunk] (0..G_tot-1)
    trunk_pos_in_grp: Tensor      # long [N_trunk] (0..max_grp_entities-1)
    group_ent_valid: Tensor       # bool [G_tot, max_grp_entities]
    # Stage 3 Team Transformer mask
    max_team_groups: int          # max_b (n_players_b + 1), up to 5
    team_group_valid: Tensor      # bool [B, max_team_groups]
    # Stage 4 Action Query inputs (padded to [B, A_max])
    max_actions: int
    action_mask: Tensor           # bool [B, A_max]
    act_verb: Tensor              # long [B, A_max]
    act_actor_global: Tensor      # long [B, A_max]
    act_source_global: Tensor     # long [B, A_max] (-1 if None)
    act_target_global: Tensor     # long [B, A_max] (-1 if None)
    act_flags_aux: Tensor         # float [B, A_max, 10]
    prev_ent_global: Tensor       # long [P_all]
    prev_flat_action: Tensor      # long [P_all] (b * A_max + a_i)
    # Optional V6.0 continuous entity side-adapter tensors & episodic history sequence
    v6_global_ent_idx: Tensor | None = None  # long [N_v6_all]
    v6_ent_feats: Tensor | None = None       # float [N_v6_all, V6_ENT_FEAT_DIM]
    v6_hist_seq: Tensor | None = None        # float [B, V6_HIST_LEN, V6_HIST_FEAT_DIM]

    def to(self, device: torch.device | str, non_blocking: bool = False) -> "BatchedEERA":
        dev = torch.device(device)
        if self.decision_ids.device == dev:
            return self
        return BatchedEERA(
            batch_size=self.batch_size,
            decision_ids=self.decision_ids.to(dev, non_blocking=non_blocking),
            n_players=self.n_players.to(dev, non_blocking=non_blocking),
            ego_global_idx=self.ego_global_idx.to(dev, non_blocking=non_blocking),
            n_tot_entities=self.n_tot_entities,
            ent_batch_idx=self.ent_batch_idx.to(dev, non_blocking=non_blocking),
            ent_local_idx=self.ent_local_idx.to(dev, non_blocking=non_blocking),
            max_entities=self.max_entities,
            kind_ids=self.kind_ids.to(dev, non_blocking=non_blocking),
            identity_ids=self.identity_ids.to(dev, non_blocking=non_blocking),
            is_preview=self.is_preview.to(dev, non_blocking=non_blocking),
            preview_ent_idx=self.preview_ent_idx.to(dev, non_blocking=non_blocking),
            attr_slots=self.attr_slots.to(dev, non_blocking=non_blocking),
            attr_weights=self.attr_weights.to(dev, non_blocking=non_blocking),
            attr_offsets=self.attr_offsets.to(dev, non_blocking=non_blocking),
            eff_global_ent_idx=self.eff_global_ent_idx.to(dev, non_blocking=non_blocking),
            eff_tokens=self.eff_tokens.to(dev, non_blocking=non_blocking),
            eff_lengths=self.eff_lengths,  # must stay on CPU for pack_padded_sequence
            edge_src=self.edge_src.to(dev, non_blocking=non_blocking),
            edge_dst=self.edge_dst.to(dev, non_blocking=non_blocking),
            edge_rel=self.edge_rel.to(dev, non_blocking=non_blocking),
            edge_rel_counts=self.edge_rel_counts,
            n_groups_tot=self.n_groups_tot,
            max_grp_entities=self.max_grp_entities,
            group_role_ids=self.group_role_ids.to(dev, non_blocking=non_blocking),
            group_sample_idx=self.group_sample_idx.to(dev, non_blocking=non_blocking),
            group_slot_in_team=self.group_slot_in_team.to(dev, non_blocking=non_blocking),
            trunk_ent_idx=self.trunk_ent_idx.to(dev, non_blocking=non_blocking),
            trunk_grp_idx=self.trunk_grp_idx.to(dev, non_blocking=non_blocking),
            trunk_pos_in_grp=self.trunk_pos_in_grp.to(dev, non_blocking=non_blocking),
            group_ent_valid=self.group_ent_valid.to(dev, non_blocking=non_blocking),
            max_team_groups=self.max_team_groups,
            team_group_valid=self.team_group_valid.to(dev, non_blocking=non_blocking),
            max_actions=self.max_actions,
            action_mask=self.action_mask.to(dev, non_blocking=non_blocking),
            act_verb=self.act_verb.to(dev, non_blocking=non_blocking),
            act_actor_global=self.act_actor_global.to(dev, non_blocking=non_blocking),
            act_source_global=self.act_source_global.to(dev, non_blocking=non_blocking),
            act_target_global=self.act_target_global.to(dev, non_blocking=non_blocking),
            act_flags_aux=self.act_flags_aux.to(dev, non_blocking=non_blocking),
            prev_ent_global=self.prev_ent_global.to(dev, non_blocking=non_blocking),
            prev_flat_action=self.prev_flat_action.to(dev, non_blocking=non_blocking),
            v6_global_ent_idx=(
                self.v6_global_ent_idx.to(dev, non_blocking=non_blocking)
                if self.v6_global_ent_idx is not None
                else None
            ),
            v6_ent_feats=(
                self.v6_ent_feats.to(dev, non_blocking=non_blocking)
                if self.v6_ent_feats is not None
                else None
            ),
            v6_hist_seq=(
                self.v6_hist_seq.to(dev, non_blocking=non_blocking)
                if self.v6_hist_seq is not None
                else None
            ),
        )


def collate_encoded_observations(
    items: Sequence[EncodedObs],
    device: torch.device | str = "cpu",
) -> BatchedEERA:
    """Collate a list of ``EncodedObs`` (1P-4P mixed allowed) into a ``BatchedEERA``."""
    B = len(items)
    if B == 0:
        raise ValueError("collate_encoded_observations requires non-empty items")

    ent_offsets = np.zeros(B + 1, dtype=np.int64)
    for b, it in enumerate(items):
        ent_offsets[b + 1] = ent_offsets[b] + it.n_entities
    n_tot = int(ent_offsets[-1])
    max_ent = max(it.n_entities for it in items)
    max_act = max(len(it.act_verb) for it in items)
    max_team_groups = max(it.n_players + 1 for it in items)

    decision_ids = np.array([it.decision_id for it in items], dtype=np.int64)
    n_players = np.array([it.n_players for it in items], dtype=np.int64)
    ego_global = np.array([ent_offsets[b] + it.ego for b, it in enumerate(items)], dtype=np.int64)

    ent_batch_idx = np.repeat(np.arange(B, dtype=np.int64), [it.n_entities for it in items])
    ent_local_idx = np.concatenate([np.arange(it.n_entities, dtype=np.int64) for it in items])
    kind_ids = np.concatenate([it.kind_ids for it in items]).astype(np.int64)
    identity_ids = np.concatenate([it.identity_ids for it in items]).astype(np.int64)
    is_preview = np.concatenate([it.is_preview for it in items])
    preview_ent_idx = np.flatnonzero(is_preview).astype(np.int64)

    # Concatenate CSR attribute bag
    attr_slots_parts: list[np.ndarray] = []
    attr_weights_parts: list[np.ndarray] = []
    attr_offsets_parts: list[np.ndarray] = []
    running_attr = 0
    for it in items:
        attr_slots_parts.append(it.attr_slots)
        attr_weights_parts.append(it.attr_weights)
        attr_offsets_parts.append(it.attr_offsets.astype(np.int64) + running_attr)
        running_attr += len(it.attr_slots)
    attr_slots = np.concatenate(attr_slots_parts).astype(np.int64)
    attr_weights = np.concatenate(attr_weights_parts).astype(np.float32)
    attr_offsets = np.concatenate(attr_offsets_parts).astype(np.int64)

    # Effect sequences across batch
    eff_items = [(b, it) for b, it in enumerate(items) if len(it.eff_ent_idx) > 0]
    if eff_items:
        max_eff_L = max(it.eff_tokens.shape[1] for _, it in eff_items)
        n_eff_all = sum(len(it.eff_ent_idx) for _, it in eff_items)
        eff_global_idx = np.empty(n_eff_all, dtype=np.int64)
        eff_tokens = np.zeros((n_eff_all, max_eff_L, 7), dtype=np.int64)
        eff_lengths = np.empty(n_eff_all, dtype=np.int64)
        cur_e = 0
        for b, it in eff_items:
            cnt_e = len(it.eff_ent_idx)
            L_e = it.eff_tokens.shape[1]
            eff_global_idx[cur_e : cur_e + cnt_e] = it.eff_ent_idx.astype(np.int64) + ent_offsets[b]
            eff_tokens[cur_e : cur_e + cnt_e, :L_e, :] = it.eff_tokens
            eff_lengths[cur_e : cur_e + cnt_e] = it.eff_lengths
            cur_e += cnt_e
    else:
        eff_global_idx = np.zeros(0, dtype=np.int64)
        eff_tokens = np.zeros((0, 0, 7), dtype=np.int64)
        eff_lengths = np.zeros(0, dtype=np.int64)

    # Optional V6.0 continuous entity side-adapter vectors & 8-step episodic history
    v6_idx_parts: list[np.ndarray] = []
    v6_feat_parts: list[np.ndarray] = []
    has_any_v6_hist = False
    for b, it in enumerate(items):
        if it.v6_ent_idx is not None and it.v6_ent_feats is not None and len(it.v6_ent_idx) > 0:
            v6_idx_parts.append(it.v6_ent_idx.astype(np.int64) + ent_offsets[b])
            v6_feat_parts.append(it.v6_ent_feats.astype(np.float32))
        if it.v6_hist_seq is not None:
            has_any_v6_hist = True

    if v6_idx_parts:
        v6_global_idx_np: np.ndarray | None = np.concatenate(v6_idx_parts)
        v6_feats_np: np.ndarray | None = np.concatenate(v6_feat_parts, axis=0)
    else:
        v6_global_idx_np = None
        v6_feats_np = None

    if has_any_v6_hist:
        v6_hist_np: np.ndarray | None = np.zeros((B, V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32)
        for b, it in enumerate(items):
            if it.v6_hist_seq is not None and it.v6_hist_seq.shape == (V6_HIST_LEN, V6_HIST_FEAT_DIM):
                v6_hist_np[b] = it.v6_hist_seq
    else:
        v6_hist_np = None

    # Directed relational edges across batch, pre-sorted by edge_rel for 0-sync GPU GEMMs
    n_dir_rels = 2 * len(RELATIONS)
    edge_src_parts: list[np.ndarray] = []
    edge_dst_parts: list[np.ndarray] = []
    edge_rel_parts: list[np.ndarray] = []
    for b, it in enumerate(items):
        if len(it.edge_src) > 0:
            off_b = ent_offsets[b]
            edge_src_parts.append(it.edge_src.astype(np.int64) + off_b)
            edge_dst_parts.append(it.edge_dst.astype(np.int64) + off_b)
            edge_rel_parts.append(it.edge_rel.astype(np.int64))
    if edge_src_parts:
        edge_src = np.concatenate(edge_src_parts)
        edge_dst = np.concatenate(edge_dst_parts)
        edge_rel = np.concatenate(edge_rel_parts)
        rel_order = np.argsort(edge_rel, kind="stable")
        edge_src = edge_src[rel_order]
        edge_dst = edge_dst[rel_order]
        edge_rel = edge_rel[rel_order]
        rel_counts_np = np.bincount(edge_rel, minlength=n_dir_rels)
        edge_rel_counts = tuple(int(c) for c in rel_counts_np[:n_dir_rels])
    else:
        edge_src = np.zeros(0, dtype=np.int64)
        edge_dst = np.zeros(0, dtype=np.int64)
        edge_rel = np.zeros(0, dtype=np.int64)
        edge_rel_counts = (0,) * n_dir_rels

    # Stage 2 Group Partitioning: for sample b, groups are seats 0..n_players_b-1 and public (slot n_players_b)
    group_roles: list[int] = []
    group_samples: list[int] = []
    group_team_slots: list[int] = []
    team_group_valid = np.zeros((B, max_team_groups), dtype=np.bool_)

    trunk_ent_list: list[np.ndarray] = []
    trunk_grp_list: list[np.ndarray] = []
    trunk_pos_list: list[np.ndarray] = []
    grp_lengths: list[int] = []

    g_cursor = 0
    for b, it in enumerate(items):
        np_b = it.n_players
        ego_group = int(it.owner_groups[it.ego]) if 0 <= it.ego < it.n_entities else 0
        off_b = int(ent_offsets[b])
        non_prev_mask = ~it.is_preview
        og = it.owner_groups

        # Seat groups 0 .. np_b - 1, followed by Public group (-1 -> slot np_b)
        for s_slot in range(np_b + 1):
            g_id = g_cursor
            g_cursor += 1
            group_samples.append(b)
            group_team_slots.append(s_slot)
            team_group_valid[b, s_slot] = True
            if s_slot < np_b:
                role = 0 if s_slot == ego_group else 1
                sel = np.flatnonzero(non_prev_mask & (og == s_slot))
            else:
                role = 2
                # Include owner_group == -1 or any out-of-range group id
                sel = np.flatnonzero(non_prev_mask & ((og < 0) | (og >= np_b)))
            group_roles.append(role)
            cnt_g = int(sel.size)
            grp_lengths.append(cnt_g)
            if cnt_g > 0:
                trunk_ent_list.append(sel.astype(np.int64) + off_b)
                trunk_grp_list.append(np.full(cnt_g, g_id, dtype=np.int64))
                trunk_pos_list.append(np.arange(cnt_g, dtype=np.int64))

    n_groups_tot = g_cursor
    max_grp_ent = max(1, max(grp_lengths) if grp_lengths else 1)
    group_ent_valid = np.zeros((n_groups_tot, max_grp_ent), dtype=np.bool_)
    for g_i, gl in enumerate(grp_lengths):
        if gl > 0:
            group_ent_valid[g_i, :gl] = True

    if trunk_ent_list:
        trunk_ent_idx = np.concatenate(trunk_ent_list)
        trunk_grp_idx = np.concatenate(trunk_grp_list)
        trunk_pos_in_grp = np.concatenate(trunk_pos_list)
    else:
        trunk_ent_idx = np.zeros(0, dtype=np.int64)
        trunk_grp_idx = np.zeros(0, dtype=np.int64)
        trunk_pos_in_grp = np.zeros(0, dtype=np.int64)

    # Stage 4 Actions (padded to [B, max_act])
    action_mask = np.zeros((B, max_act), dtype=np.bool_)
    act_verb = np.zeros((B, max_act), dtype=np.int64)
    act_actor_global = np.zeros((B, max_act), dtype=np.int64)
    act_source_global = np.full((B, max_act), -1, dtype=np.int64)
    act_target_global = np.full((B, max_act), -1, dtype=np.int64)
    act_flags_aux = np.zeros((B, max_act, 10), dtype=np.float32)

    prev_ent_parts: list[np.ndarray] = []
    prev_act_parts: list[np.ndarray] = []

    for b, it in enumerate(items):
        na = len(it.act_verb)
        off_b = int(ent_offsets[b])
        action_mask[b, :na] = it.act_allowed
        act_verb[b, :na] = it.act_verb
        act_actor_global[b, :na] = it.act_actor.astype(np.int64) + off_b
        src_b = it.act_source.astype(np.int64)
        act_source_global[b, :na] = np.where(src_b >= 0, src_b + off_b, -1)
        tgt_b = it.act_target.astype(np.int64)
        act_target_global[b, :na] = np.where(tgt_b >= 0, tgt_b + off_b, -1)
        act_flags_aux[b, :na, :] = it.act_flags_aux
        if len(it.act_prev_ent) > 0:
            prev_ent_parts.append(it.act_prev_ent.astype(np.int64) + off_b)
            prev_act_parts.append(it.act_prev_act.astype(np.int64) + b * max_act)

    if prev_ent_parts:
        prev_ent_global = np.concatenate(prev_ent_parts)
        prev_flat_action = np.concatenate(prev_act_parts)
    else:
        prev_ent_global = np.zeros(0, dtype=np.int64)
        prev_flat_action = np.zeros(0, dtype=np.int64)

    dev = torch.device(device)
    return BatchedEERA(
        batch_size=B,
        decision_ids=torch.as_tensor(decision_ids, dtype=torch.long, device=dev),
        n_players=torch.as_tensor(n_players, dtype=torch.long, device=dev),
        ego_global_idx=torch.as_tensor(ego_global, dtype=torch.long, device=dev),
        n_tot_entities=n_tot,
        ent_batch_idx=torch.as_tensor(ent_batch_idx, dtype=torch.long, device=dev),
        ent_local_idx=torch.as_tensor(ent_local_idx, dtype=torch.long, device=dev),
        max_entities=max_ent,
        kind_ids=torch.as_tensor(kind_ids, dtype=torch.long, device=dev),
        identity_ids=torch.as_tensor(identity_ids, dtype=torch.long, device=dev),
        is_preview=torch.as_tensor(is_preview, dtype=torch.bool, device=dev),
        preview_ent_idx=torch.as_tensor(preview_ent_idx, dtype=torch.long, device=dev),
        attr_slots=torch.as_tensor(attr_slots, dtype=torch.long, device=dev),
        attr_weights=torch.as_tensor(attr_weights, dtype=torch.float32, device=dev),
        attr_offsets=torch.as_tensor(attr_offsets, dtype=torch.long, device=dev),
        eff_global_ent_idx=torch.as_tensor(eff_global_idx, dtype=torch.long, device=dev),
        eff_tokens=torch.as_tensor(eff_tokens, dtype=torch.long, device=dev),
        eff_lengths=torch.as_tensor(eff_lengths, dtype=torch.long, device="cpu"),
        edge_src=torch.as_tensor(edge_src, dtype=torch.long, device=dev),
        edge_dst=torch.as_tensor(edge_dst, dtype=torch.long, device=dev),
        edge_rel=torch.as_tensor(edge_rel, dtype=torch.long, device=dev),
        edge_rel_counts=edge_rel_counts,
        n_groups_tot=n_groups_tot,
        max_grp_entities=max_grp_ent,
        group_role_ids=torch.as_tensor(group_roles, dtype=torch.long, device=dev),
        group_sample_idx=torch.as_tensor(group_samples, dtype=torch.long, device=dev),
        group_slot_in_team=torch.as_tensor(group_team_slots, dtype=torch.long, device=dev),
        trunk_ent_idx=torch.as_tensor(trunk_ent_idx, dtype=torch.long, device=dev),
        trunk_grp_idx=torch.as_tensor(trunk_grp_idx, dtype=torch.long, device=dev),
        trunk_pos_in_grp=torch.as_tensor(trunk_pos_in_grp, dtype=torch.long, device=dev),
        group_ent_valid=torch.as_tensor(group_ent_valid, dtype=torch.bool, device=dev),
        max_team_groups=max_team_groups,
        team_group_valid=torch.as_tensor(team_group_valid, dtype=torch.bool, device=dev),
        max_actions=max_act,
        action_mask=torch.as_tensor(action_mask, dtype=torch.bool, device=dev),
        act_verb=torch.as_tensor(act_verb, dtype=torch.long, device=dev),
        act_actor_global=torch.as_tensor(act_actor_global, dtype=torch.long, device=dev),
        act_source_global=torch.as_tensor(act_source_global, dtype=torch.long, device=dev),
        act_target_global=torch.as_tensor(act_target_global, dtype=torch.long, device=dev),
        act_flags_aux=torch.as_tensor(act_flags_aux, dtype=torch.float32, device=dev),
        prev_ent_global=torch.as_tensor(prev_ent_global, dtype=torch.long, device=dev),
        prev_flat_action=torch.as_tensor(prev_flat_action, dtype=torch.long, device=dev),
        v6_global_ent_idx=(
            torch.as_tensor(v6_global_idx_np, dtype=torch.long, device=dev)
            if v6_global_idx_np is not None
            else None
        ),
        v6_ent_feats=(
            torch.as_tensor(v6_feats_np, dtype=torch.float32, device=dev)
            if v6_feats_np is not None
            else None
        ),
        v6_hist_seq=(
            torch.as_tensor(v6_hist_np, dtype=torch.float32, device=dev)
            if v6_hist_np is not None
            else None
        ),
    )


# ---------------------------------------------------------------------------
# Neural Building Blocks (+ V7 Multi-Expert ParameterList LoRA)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class V7LoRARouting:
    """Precomputed per-forward V7 LoRA routing metadata (1 single 7-bool sync per forward)."""

    active_chars: tuple[int, ...]       # subset of 0..5 present in this batch
    coop_active: bool                   # True iff any sample has n_players > 1
    homogeneous_solo_char: int | None   # int in 0..5 iff len(active_chars)==1 and not coop_active
    sample_char: Tensor                 # long [B] in 0..5
    sample_coop: Tensor                 # bool [B] (n_players > 1)
    grp_char: Tensor                    # long [G_tot] in 0..5
    grp_coop: Tensor                    # bool [G_tot]
    act_char: Tensor                    # long [B, A_max] in 0..5


class MultiExpertLoRA(nn.Module):
    """7-Expert ParameterList LoRA (0..5 = 6 Characters, 6 = Co-op Synergy) with 0 cross-expert weight-decay bleed."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 36,
        alpha: float = 72.0,
        num_experts: int = V7_NUM_EXPERTS,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.num_experts = int(num_experts)
        self.scale = float(alpha) / float(max(1, rank))

        self.lora_A = nn.ParameterList(
            [nn.Parameter(torch.empty(in_features, rank)) for _ in range(num_experts)]
        )
        self.lora_B = nn.ParameterList(
            [nn.Parameter(torch.zeros(rank, out_features)) for _ in range(num_experts)]
        )
        for a_param in self.lora_A:
            nn.init.kaiming_uniform_(a_param, a=math.sqrt(5.0))

    def _apply_one(self, x: Tensor, expert_idx: int) -> Tensor:
        a_w = self.lora_A[expert_idx].to(dtype=x.dtype)
        b_w = self.lora_B[expert_idx].to(dtype=x.dtype)
        return (((x @ a_w) @ b_w) * self.scale).to(dtype=x.dtype)

    def forward(
        self,
        x: Tensor,
        expert_ids: Tensor,
        coop_mask: Tensor | None,
        routing: V7LoRARouting,
    ) -> Tensor:
        # Fast-path: 100% homogeneous 1P single-character batch -> 2 pure GEMMs, zero indexing!
        hom = routing.homogeneous_solo_char
        if hom is not None:
            return self._apply_one(x, hom)

        orig_shape = x.shape
        d_in = orig_shape[-1]
        if x.ndim == 3 and expert_ids.ndim == 1:
            # Broadcast per-sequence expert_ids [N] across sequence length L
            if len(routing.active_chars) == 1:
                delta = self._apply_one(x, routing.active_chars[0])
            else:
                delta = x.new_zeros((*orig_shape[:-1], self.out_features))
                for c in routing.active_chars:
                    sel = expert_ids == c
                    delta[sel] = self._apply_one(x[sel], c).to(dtype=delta.dtype)
            if routing.coop_active and coop_mask is not None:
                delta[coop_mask] = delta[coop_mask] + self._apply_one(
                    x[coop_mask], V7_COOP_EXPERT_IDX
                ).to(dtype=delta.dtype)
            return delta

        # Either 2D [N, D] with expert_ids [N], or 3D [B, A, D] with per-action expert_ids [B, A]
        x_flat = x.reshape(-1, d_in)
        e_flat = expert_ids.reshape(-1)
        if len(routing.active_chars) == 1:
            delta_flat = self._apply_one(x_flat, routing.active_chars[0])
        else:
            delta_flat = x_flat.new_zeros((x_flat.shape[0], self.out_features))
            for c in routing.active_chars:
                sel = e_flat == c
                delta_flat[sel] = self._apply_one(x_flat[sel], c).to(dtype=delta_flat.dtype)
        delta = delta_flat.view(*orig_shape[:-1], self.out_features)

        if routing.coop_active and coop_mask is not None:
            delta[coop_mask] = delta[coop_mask] + self._apply_one(
                x[coop_mask], V7_COOP_EXPERT_IDX
            ).to(dtype=delta.dtype)
        return delta


class MultiExpertResidualHead(nn.Module):
    """Per-expert isolated LayerNorm + Bottleneck GELU Residual Head (strictly zero-initialized output)."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        num_experts: int = V7_NUM_EXPERTS,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.hidden_features = int(hidden_features)
        self.out_features = int(out_features)
        self.lns = nn.ModuleList([nn.LayerNorm(in_features) for _ in range(num_experts)])
        self.head_A = nn.ParameterList(
            [nn.Parameter(torch.empty(in_features, hidden_features)) for _ in range(num_experts)]
        )
        self.head_B = nn.ParameterList(
            [nn.Parameter(torch.zeros(hidden_features, out_features)) for _ in range(num_experts)]
        )
        self.head_bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(out_features)) for _ in range(num_experts)]
        )
        for a_param in self.head_A:
            nn.init.kaiming_uniform_(a_param, a=math.sqrt(5.0))

    def _apply_one(self, x: Tensor, expert_idx: int) -> Tensor:
        h = self.lns[expert_idx](x)
        h = F.gelu(h @ self.head_A[expert_idx].to(dtype=h.dtype))
        out = h @ self.head_B[expert_idx].to(dtype=h.dtype) + self.head_bias[expert_idx].to(dtype=h.dtype)
        return out.to(dtype=x.dtype)

    def forward(
        self,
        x: Tensor,
        expert_ids: Tensor,
        coop_mask: Tensor | None,
        routing: V7LoRARouting,
    ) -> Tensor:
        hom = routing.homogeneous_solo_char
        if hom is not None:
            return self._apply_one(x, hom)

        orig_shape = x.shape
        x_flat = x.reshape(-1, self.in_features)
        e_flat = expert_ids.reshape(-1)
        if len(routing.active_chars) == 1:
            delta_flat = self._apply_one(x_flat, routing.active_chars[0])
        else:
            delta_flat = x_flat.new_zeros((x_flat.shape[0], self.out_features))
            for c in routing.active_chars:
                sel = e_flat == c
                delta_flat[sel] = self._apply_one(x_flat[sel], c).to(dtype=delta_flat.dtype)
        delta = delta_flat.view(*orig_shape[:-1], self.out_features)

        if routing.coop_active and coop_mask is not None:
            delta[coop_mask] = delta[coop_mask] + self._apply_one(
                x[coop_mask], V7_COOP_EXPERT_IDX
            ).to(dtype=delta.dtype)
        return delta


class PreLNSelfAttentionBlock(nn.Module):
    """Pre-LayerNorm Multi-Head Self-Attention block using PyTorch SDPA (+ optional V7 Multi-Expert LoRA)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        *,
        enable_v7_lora: bool = False,
        lora_rank: int = 36,
        lora_alpha: float = 72.0,
        num_lora_experts: int = V7_NUM_EXPERTS,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.enable_v7_lora = bool(enable_v7_lora)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        if self.enable_v7_lora:
            self.v7_lora_qkv = MultiExpertLoRA(d_model, 3 * d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_out = MultiExpertLoRA(d_model, d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_ffn1 = MultiExpertLoRA(d_model, ffn_mult * d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_ffn2 = MultiExpertLoRA(ffn_mult * d_model, d_model, lora_rank, lora_alpha, num_lora_experts)

    def forward(
        self,
        x: Tensor,
        valid_mask: Tensor | None = None,
        *,
        lora_expert_ids: Tensor | None = None,
        lora_coop_mask: Tensor | None = None,
        lora_routing: V7LoRARouting | None = None,
    ) -> Tensor:
        """``x``: [N, L, D]; ``valid_mask``: bool [N, L] (True = valid token)."""
        N, L, D = x.shape
        use_lora = self.enable_v7_lora and (lora_routing is not None) and (lora_expert_ids is not None)
        h = self.ln1(x)
        qkv_lin = self.qkv(h)
        if use_lora:
            assert lora_expert_ids is not None and lora_routing is not None
            qkv_lin = qkv_lin + self.v7_lora_qkv(h, lora_expert_ids, lora_coop_mask, lora_routing)
        qkv = qkv_lin.view(N, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [N, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if valid_mask is not None:
            # Boolean SDPA mask: True means attend, shape [N, 1, 1, L]
            attn_mask = valid_mask[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(N, L, D)
        attn_upd = self.out_proj(out)
        if use_lora:
            assert lora_expert_ids is not None and lora_routing is not None
            attn_upd = attn_upd + self.v7_lora_out(out, lora_expert_ids, lora_coop_mask, lora_routing)
        x = x + attn_upd

        h2 = self.ln2(x)
        if use_lora:
            assert lora_expert_ids is not None and lora_routing is not None
            ff_mid = F.gelu(self.ffn[0](h2) + self.v7_lora_ffn1(h2, lora_expert_ids, lora_coop_mask, lora_routing))
            ff_upd = self.ffn[2](ff_mid) + self.v7_lora_ffn2(ff_mid, lora_expert_ids, lora_coop_mask, lora_routing)
            x = x + ff_upd
        else:
            x = x + self.ffn(h2)
        if valid_mask is not None:
            x = x * valid_mask.unsqueeze(-1).to(x.dtype)
        return x


class ActionDecoderLayer(nn.Module):
    """Action Query Decoder layer: candidate Self-Attention + Cross-Attention over [Team | Entities]."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_mult: int = 4,
        dropout: float = 0.0,
        *,
        enable_v7_lora: bool = False,
        lora_rank: int = 36,
        lora_alpha: float = 72.0,
        num_lora_experts: int = V7_NUM_EXPERTS,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.enable_v7_lora = bool(enable_v7_lora)

        # 1. Candidate Self-Attention
        self.ln_self = nn.LayerNorm(d_model)
        self.qkv_self = nn.Linear(d_model, 3 * d_model)
        self.proj_self = nn.Linear(d_model, d_model)

        # 2. Cross-Attention over [Team tokens | All Entity Details D]
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_mem = nn.LayerNorm(d_model)
        self.q_cross = nn.Linear(d_model, d_model)
        self.kv_cross = nn.Linear(d_model, 2 * d_model)
        self.proj_cross = nn.Linear(d_model, d_model)

        # 3. FFN
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )
        if self.enable_v7_lora:
            self.v7_lora_qkv_self = MultiExpertLoRA(d_model, 3 * d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_proj_self = MultiExpertLoRA(d_model, d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_q_cross = MultiExpertLoRA(d_model, d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_kv_cross = MultiExpertLoRA(d_model, 2 * d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_proj_cross = MultiExpertLoRA(d_model, d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_ffn1 = MultiExpertLoRA(d_model, ffn_mult * d_model, lora_rank, lora_alpha, num_lora_experts)
            self.v7_lora_ffn2 = MultiExpertLoRA(ffn_mult * d_model, d_model, lora_rank, lora_alpha, num_lora_experts)

    def forward(
        self,
        q_act: Tensor,
        act_valid: Tensor,
        memory: Tensor,
        mem_valid: Tensor,
        *,
        act_expert_ids: Tensor | None = None,
        mem_expert_ids: Tensor | None = None,
        coop_mask: Tensor | None = None,
        lora_routing: V7LoRARouting | None = None,
    ) -> Tensor:
        B, A, D = q_act.shape
        M = memory.shape[1]
        use_lora = (
            self.enable_v7_lora
            and (lora_routing is not None)
            and (act_expert_ids is not None)
            and (mem_expert_ids is not None)
        )

        # Candidate self-attention
        hs = self.ln_self(q_act)
        qkv_s = self.qkv_self(hs)
        if use_lora:
            assert act_expert_ids is not None and lora_routing is not None
            qkv_s = qkv_s + self.v7_lora_qkv_self(hs, act_expert_ids, coop_mask, lora_routing)
        qkv = qkv_s.view(B, A, 3, self.n_heads, self.head_dim)
        qs, ks, vs = (t.transpose(1, 2) for t in qkv.unbind(dim=2))
        self_mask = act_valid[:, None, None, :]
        sa = F.scaled_dot_product_attention(
            qs, ks, vs,
            attn_mask=self_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        sa_flat = sa.transpose(1, 2).contiguous().view(B, A, D)
        sa_upd = self.proj_self(sa_flat)
        if use_lora:
            assert act_expert_ids is not None and lora_routing is not None
            sa_upd = sa_upd + self.v7_lora_proj_self(sa_flat, act_expert_ids, coop_mask, lora_routing)
        q_act = q_act + sa_upd

        # Cross-attention to [team_tokens | D]
        hq = self.ln_q(q_act)
        hm = self.ln_mem(memory)
        qc_lin = self.q_cross(hq)
        kv_lin = self.kv_cross(hm)
        if use_lora:
            assert act_expert_ids is not None and mem_expert_ids is not None and lora_routing is not None
            qc_lin = qc_lin + self.v7_lora_q_cross(hq, act_expert_ids, coop_mask, lora_routing)
            kv_lin = kv_lin + self.v7_lora_kv_cross(hm, mem_expert_ids, coop_mask, lora_routing)
        qc = qc_lin.view(B, A, self.n_heads, self.head_dim).transpose(1, 2)
        kv = kv_lin.view(B, M, 2, self.n_heads, self.head_dim)
        kc, vc = (t.transpose(1, 2) for t in kv.unbind(dim=2))
        cross_mask = mem_valid[:, None, None, :]
        ca = F.scaled_dot_product_attention(
            qc, kc, vc,
            attn_mask=cross_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        ca_flat = ca.transpose(1, 2).contiguous().view(B, A, D)
        ca_upd = self.proj_cross(ca_flat)
        if use_lora:
            assert act_expert_ids is not None and lora_routing is not None
            ca_upd = ca_upd + self.v7_lora_proj_cross(ca_flat, act_expert_ids, coop_mask, lora_routing)
        q_act = q_act + ca_upd

        # FFN
        hf = self.ln_ffn(q_act)
        if use_lora:
            assert act_expert_ids is not None and lora_routing is not None
            ff_mid = F.gelu(self.ffn[0](hf) + self.v7_lora_ffn1(hf, act_expert_ids, coop_mask, lora_routing))
            ff_upd = self.ffn[2](ff_mid) + self.v7_lora_ffn2(ff_mid, act_expert_ids, coop_mask, lora_routing)
            q_act = q_act + ff_upd
        else:
            q_act = q_act + self.ffn(hf)
        q_act = q_act * act_valid.unsqueeze(-1).to(q_act.dtype)
        return q_act


class RelationalMessagePassingRound(nn.Module):
    """Single directed typed relational message-passing round (EERA Section 5.2.1).

    Groups edges by relation ID (12 directed relations) and applies ``nn.Linear`` GEMMs,
    avoiding ``[E, D, D]`` weight materialization (~400x lower VRAM, Tensor-Core accelerated).
    """

    def __init__(self, d_model: int, num_directed_rels: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_directed_rels = num_directed_rels
        self.ln_in = nn.LayerNorm(d_model)
        self.rel_projs = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_directed_rels)])
        for lin in self.rel_projs:
            nn.init.xavier_uniform_(lin.weight, gain=0.5)
            nn.init.zeros_(lin.bias)

        self.gate = nn.Linear(2 * d_model, d_model)
        self.ln_post = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.GELU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(
        self,
        x: Tensor,
        edge_src: Tensor,
        edge_dst: Tensor,
        edge_rel: Tensor,
        trunk_mask: Tensor,
        edge_rel_counts: tuple[int, ...] | None = None,
    ) -> Tensor:
        if edge_src.numel() == 0:
            return x + self.ffn(self.ln_post(x)) * trunk_mask.unsqueeze(-1).to(x.dtype)

        h = self.ln_in(x)
        src_h = h.index_select(0, edge_src)  # [E, D]
        dst_h = h.index_select(0, edge_dst)  # [E, D]

        if edge_rel_counts is not None:
            # Zero-sync contiguous relation GEMMs (edges are pre-sorted by edge_rel on CPU)
            msg_parts: list[Tensor] = []
            offset = 0
            for r_id, cnt in enumerate(edge_rel_counts):
                if cnt > 0:
                    msg_parts.append(self.rel_projs[r_id](src_h[offset : offset + cnt]))
                    offset += cnt
            msg = torch.cat(msg_parts, dim=0)
        else:
            first_out = self.rel_projs[0](src_h[:1])
            msg = first_out.new_zeros((src_h.shape[0], self.d_model))
            for r_id, proj in enumerate(self.rel_projs):
                sel = torch.nonzero(edge_rel == r_id, as_tuple=False).squeeze(-1)
                if sel.numel() > 0:
                    m_r = proj(src_h.index_select(0, sel))
                    msg.index_copy_(0, sel, m_r.to(msg.dtype))

        gate = torch.sigmoid(self.gate(torch.cat([dst_h.to(msg.dtype), msg], dim=-1)))
        gated_msg = gate * msg

        agg = torch.zeros_like(x)
        agg.index_add_(0, edge_dst, gated_msg.to(agg.dtype))

        deg = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        deg.index_add_(0, edge_dst, torch.ones(edge_dst.shape[0], dtype=x.dtype, device=x.device))
        agg = agg / torch.sqrt(deg.clamp_min(1.0)).unsqueeze(-1)

        upd = self.ffn(self.ln_post(x + agg))
        return x + upd * trunk_mask.unsqueeze(-1).to(x.dtype)


@dataclass
class EERAOutput:
    """Outputs of a forward pass through ``EERANetwork``."""

    action_logits: Tensor   # [B, A_max] (-1e9 on padded slots)
    value: Tensor           # [B] expected scalar team value from HL-Gauss distribution
    val_logits: Tensor      # [B, K] 51-bin HL-Gauss logits
    pwin_logit: Tensor      # [B] P(Win) auxiliary logit
    floors_pred: Tensor     # [B] remaining floors prediction
    hp_pred: Tensor         # [B] post-combat team HP fraction prediction


class EERANetwork(nn.Module):
    """Unified 6-Character & 1-4P Co-op EERA V5.3 Policy + Distributional Value Network."""

    def __init__(self, cfg: EERAModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or EERAModelConfig()
        D = self.cfg.d_model

        # 5.1 Branch 1: Hashed Attribute EmbeddingBag (16,384 slots -> D)
        self.attr_bag = nn.EmbeddingBag(
            self.cfg.num_attr_buckets,
            D,
            mode="sum",
            padding_idx=0,
        )
        nn.init.normal_(self.attr_bag.weight, std=0.02)
        with torch.no_grad():
            self.attr_bag.weight[0].zero_()
        self.attr_ln = nn.LayerNorm(D)

        # 5.1 Branch 2: Identity Embedding (num_identities -> 32 -> D)
        self.id_emb = nn.Embedding(self.cfg.num_identities, self.cfg.id_embed_dim, padding_idx=0)
        self.id_proj = nn.Linear(self.cfg.id_embed_dim, D)

        # 5.1 Branch 3: Intra-object Ordered Effect GRU (64 -> GRU(128) -> D)
        ed = self.cfg.eff_embed_dim
        self.eff_trig_emb = nn.Embedding(len(TRIGGERS) + 2, ed, padding_idx=0)
        self.eff_op_emb = nn.Embedding(len(OPERATIONS) + 2, ed, padding_idx=0)
        self.eff_tgt_emb = nn.Embedding(len(EFFECT_TARGETS) + 2, ed, padding_idx=0)
        self.eff_val_emb = nn.Embedding(len(VALUE_REFS) + 2, ed, padding_idx=0)
        self.eff_cond_emb = nn.Embedding(len(CONDITIONS) + 2, ed, padding_idx=0)
        self.eff_dur_emb = nn.Embedding(len(DURATIONS) + 2, ed, padding_idx=0)
        self.eff_rep_emb = nn.Embedding(6, ed)
        self.eff_gru = nn.GRU(
            input_size=ed,
            hidden_size=self.cfg.eff_gru_dim,
            num_layers=1,
            batch_first=True,
        )
        self.eff_proj = nn.Linear(self.cfg.eff_gru_dim, D)

        # 5.2.1 Stage 1: 2 rounds of typed directed relational message passing
        num_dir_rels = 2 * len(RELATIONS)
        self.mp_rounds = nn.ModuleList(
            [RelationalMessagePassingRound(D, num_dir_rels) for _ in range(self.cfg.mp_rounds)]
        )

        # 5.2.2 Stage 2: Grouped 4-layer Local Transformer with 8 learnable summary tokens
        K_sum = self.cfg.group_summary_tokens
        # Role-specific summary seeds: 0 = acting/ego player, 1 = teammate player, 2 = public board
        self.group_summary_seeds = nn.Parameter(torch.randn(3, K_sum, D) * 0.02)
        self.group_role_bias = nn.Embedding(3, D)
        self.local_blocks = nn.ModuleList(
            [
                PreLNSelfAttentionBlock(
                    D,
                    self.cfg.local_heads,
                    self.cfg.ffn_mult,
                    self.cfg.dropout,
                    enable_v7_lora=self.cfg.enable_v7_lora,
                    lora_rank=self.cfg.lora_rank,
                    lora_alpha=self.cfg.lora_alpha,
                    num_lora_experts=self.cfg.num_lora_experts,
                )
                for _ in range(self.cfg.local_layers)
            ]
        )

        # 5.2.3 Stage 3: 8-layer Team Transformer (1 global token + group summaries)
        self.global_seed = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.decision_emb = nn.Embedding(len(DECISION_TYPES) + 2, D)
        self.n_players_emb = nn.Embedding(6, D)
        self.team_blocks = nn.ModuleList(
            [
                PreLNSelfAttentionBlock(
                    D,
                    self.cfg.team_heads,
                    self.cfg.ffn_mult,
                    self.cfg.dropout,
                    enable_v7_lora=self.cfg.enable_v7_lora,
                    lora_rank=self.cfg.lora_rank,
                    lora_alpha=self.cfg.lora_alpha,
                    num_lora_experts=self.cfg.num_lora_experts,
                )
                for _ in range(self.cfg.team_layers)
            ]
        )
        self.team_ln = nn.LayerNorm(D)

        # 5.2.4 Stage 4: Action Query Decoder (restore target previews + 5-part query + 2 decoder layers)
        self.preview_restore = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.detail_ln = nn.LayerNorm(D)

        self.verb_emb = nn.Embedding(len(VERBS) + 2, D)
        self.flags_aux_proj = nn.Sequential(
            nn.Linear(10, D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.query_proj = nn.Sequential(
            nn.Linear(5 * D, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.action_decoder = nn.ModuleList(
            [
                ActionDecoderLayer(
                    D,
                    self.cfg.decoder_heads,
                    self.cfg.ffn_mult,
                    self.cfg.dropout,
                    enable_v7_lora=self.cfg.enable_v7_lora,
                    lora_rank=self.cfg.lora_rank,
                    lora_alpha=self.cfg.lora_alpha,
                    num_lora_experts=self.cfg.num_lora_experts,
                )
                for _ in range(self.cfg.decoder_layers)
            ]
        )
        self.policy_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, 1),
        )

        # Critic & Auxiliary Heads (51-bin HL-Gauss + P(Win) + Floors + Post-Combat HP)
        # Conditioned on [team_cls, D[ego]] so both team macro survival and ego context inform value
        self.critic_fuse = nn.Sequential(
            nn.LayerNorm(2 * D),
            nn.Linear(2 * D, D),
            nn.GELU(),
        )
        K_bins = self.cfg.value_bins
        self.val_dist = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
            nn.GELU(),
            nn.Linear(D, K_bins),
        )
        self.pwin_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 1),
        )
        self.aux_head = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Linear(D // 2, 2),  # [floors_left, hp_post]
        )

        # Precompute HL-Gauss bin edges & centers
        edges = torch.linspace(self.cfg.value_vmin, self.cfg.value_vmax, K_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("val_edges", edges)
        self.register_buffer("val_centers", centers)

        # V6.0 (Stage 6 + Stage 7): Zero-Init Continuous Side-Adapters & 8-Step Episodic History GRU
        # Only instantiated when enable_v6_adapters=True so V5.7 state_dict() stays 100% untouched!
        if self.cfg.enable_v6_adapters:
            self.v6_ent_in = nn.Sequential(
                nn.LayerNorm(V6_ENT_FEAT_DIM),
                nn.Linear(V6_ENT_FEAT_DIM, D // 2),
                nn.GELU(),
            )
            self.v6_ent_out = nn.Linear(D // 2, D)
            nn.init.zeros_(self.v6_ent_out.weight)
            nn.init.zeros_(self.v6_ent_out.bias)

            self.v6_hist_ln = nn.LayerNorm(V6_HIST_FEAT_DIM)
            self.v6_hist_gru = nn.GRU(
                input_size=V6_HIST_FEAT_DIM,
                hidden_size=128,
                num_layers=1,
                batch_first=True,
            )
            self.v6_hist_out = nn.Linear(128, D)
            nn.init.zeros_(self.v6_hist_out.weight)
            nn.init.zeros_(self.v6_hist_out.bias)

        # V7.0: 7-Expert Isolated LoRAs (0..5 = 6 Characters, 6 = Co-op Synergy)
        if self.cfg.enable_v7_lora:
            r_lora = self.cfg.lora_rank
            a_lora = self.cfg.lora_alpha
            n_exp = self.cfg.num_lora_experts
            self.v7_lora_preview1 = MultiExpertLoRA(D, D, r_lora, a_lora, n_exp)
            self.v7_lora_preview2 = MultiExpertLoRA(D, D, r_lora, a_lora, n_exp)
            self.v7_lora_query0 = MultiExpertLoRA(5 * D, D, r_lora, a_lora, n_exp)
            self.v7_lora_query3 = MultiExpertLoRA(D, D, r_lora, a_lora, n_exp)
            self.v7_lora_policy_head = MultiExpertResidualHead(D, 128, 1, n_exp)
            self.v7_lora_critic_head = MultiExpertResidualHead(2 * D, 256, K_bins + 3, n_exp)

            id_tbl = torch.zeros(max(2048, self.cfg.num_identities), dtype=torch.long)
            try:
                cat = get_default_eera_catalog()
                for c_idx, ch_name in enumerate(V7_CHARACTER_ORDER):
                    pid = int(cat.get_identity_id("player", ch_name))
                    if 0 <= pid < id_tbl.numel():
                        id_tbl[pid] = c_idx
            except Exception:
                pass
            self.register_buffer("_v7_id_to_char", id_tbl, persistent=False)

    def _build_v7_routing(self, batch: BatchedEERA) -> V7LoRARouting:
        id_tbl = self._v7_id_to_char
        max_id = id_tbl.numel() - 1
        dev = batch.decision_ids.device
        B = batch.batch_size

        ego_ent_ids = batch.identity_ids.index_select(0, batch.ego_global_idx).clamp(0, max_id)
        sample_char = id_tbl.index_select(0, ego_ent_ids)  # [B]
        sample_coop = batch.n_players > 1  # [B]

        grp_char = sample_char.index_select(0, batch.group_sample_idx).clone()  # [G_tot]
        if batch.trunk_ent_idx.numel() > 0:
            player_kind_id = KIND_TO_ID["player"]
            t_kinds = batch.kind_ids.index_select(0, batch.trunk_ent_idx)
            is_pl = t_kinds == player_kind_id
            if bool(is_pl.any()):
                p_ents = batch.trunk_ent_idx[is_pl]
                p_grps = batch.trunk_grp_idx[is_pl]
                p_ids = batch.identity_ids.index_select(0, p_ents).clamp(0, max_id)
                grp_char[p_grps] = id_tbl.index_select(0, p_ids)
        grp_coop = sample_coop.index_select(0, batch.group_sample_idx)

        max_ent_idx = max(0, batch.n_tot_entities - 1)
        act_actor_clamped = batch.act_actor_global.clamp(0, max_ent_idx).reshape(-1)
        act_ids = batch.identity_ids.index_select(0, act_actor_clamped).clamp(0, max_id)
        act_char_raw = id_tbl.index_select(0, act_ids).view(B, batch.max_actions)
        act_char = torch.where(batch.action_mask, act_char_raw, sample_char.unsqueeze(1))

        all_c = torch.cat([sample_char, grp_char, act_char.reshape(-1)], dim=0)
        c_Grid = torch.arange(len(V7_CHARACTER_ORDER), device=dev).unsqueeze(0)
        c_present = (all_c.unsqueeze(1) == c_Grid).any(dim=0)
        flags7 = torch.cat([c_present, sample_coop.any().unsqueeze(0)], dim=0).tolist()
        active_chars = tuple(i for i in range(len(V7_CHARACTER_ORDER)) if flags7[i]) or (0,)
        coop_active = bool(flags7[len(V7_CHARACTER_ORDER)])
        hom = active_chars[0] if (len(active_chars) == 1 and not coop_active) else None

        return V7LoRARouting(
            active_chars=active_chars,
            coop_active=coop_active,
            homogeneous_solo_char=hom,
            sample_char=sample_char,
            sample_coop=sample_coop,
            grp_char=grp_char,
            grp_coop=grp_coop,
            act_char=act_char,
        )

    def _encode_entities(self, batch: BatchedEERA) -> Tensor:
        """Compute initial entity embeddings ``x_i = x_attr + x_id + x_eff (+ x_v6)`` ([N_tot, D])."""
        x_attr = self.attr_ln(
            self.attr_bag(
                batch.attr_slots,
                batch.attr_offsets,
                per_sample_weights=batch.attr_weights,
            )
        )
        id_clamped = batch.identity_ids.clamp(0, self.cfg.num_identities - 1)
        x_id = self.id_proj(self.id_emb(id_clamped))
        x = x_attr + x_id

        if batch.eff_global_ent_idx.numel() > 0:
            t = batch.eff_tokens  # [N_eff, L, 7]
            e_emb = (
                self.eff_trig_emb(t[..., 0])
                + self.eff_op_emb(t[..., 1])
                + self.eff_tgt_emb(t[..., 2])
                + self.eff_val_emb(t[..., 3])
                + self.eff_cond_emb(t[..., 4])
                + self.eff_dur_emb(t[..., 5])
                + self.eff_rep_emb(t[..., 6])
            )
            packed = nn.utils.rnn.pack_padded_sequence(
                e_emb,
                batch.eff_lengths,
                batch_first=True,
                enforce_sorted=False,
            )
            _, h_n = self.eff_gru(packed)  # [1, N_eff, eff_gru_dim]
            x_eff = self.eff_proj(h_n.squeeze(0))
            x = x.index_add(0, batch.eff_global_ent_idx, x_eff.to(x.dtype))

        if (
            self.cfg.enable_v6_adapters
            and batch.v6_global_ent_idx is not None
            and batch.v6_ent_feats is not None
            and batch.v6_global_ent_idx.numel() > 0
        ):
            v6_h = self.v6_ent_in(batch.v6_ent_feats)
            v6_delta = self.v6_ent_out(v6_h)
            x = x.index_add(0, batch.v6_global_ent_idx, v6_delta.to(x.dtype))

        return x

    def forward(self, batch: BatchedEERA) -> EERAOutput:
        B = batch.batch_size
        D = self.cfg.d_model
        K_sum = self.cfg.group_summary_tokens
        dev = batch.decision_ids.device
        v7_rt = self._build_v7_routing(batch) if self.cfg.enable_v7_lora else None

        # 5.1 Initial three-branch entity representations (+ V6 continuous side-adapter when enabled)
        x_init = self._encode_entities(batch)  # [N_tot, D]
        trunk_mask = ~batch.is_preview

        # 5.2.1 Stage 1: 2 rounds of relational message passing on non-preview entities
        h_trunk = x_init * trunk_mask.unsqueeze(-1).to(x_init.dtype)
        for mp in self.mp_rounds:
            h_trunk = mp(h_trunk, batch.edge_src, batch.edge_dst, batch.edge_rel, trunk_mask, batch.edge_rel_counts)

        # 5.2.2 Stage 2: Grouped 4-layer Local Transformer
        G_tot = batch.n_groups_tot
        L_ent = batch.max_grp_entities
        grp_ent_buf = h_trunk.new_zeros((G_tot, L_ent, D))
        if batch.trunk_ent_idx.numel() > 0:
            grp_ent_buf[batch.trunk_grp_idx, batch.trunk_pos_in_grp] = h_trunk.index_select(0, batch.trunk_ent_idx)

        sum_seeds = self.group_summary_seeds.index_select(0, batch.group_role_ids)  # [G_tot, K_sum, D]
        grp_tokens = torch.cat([sum_seeds, grp_ent_buf], dim=1)  # [G_tot, K_sum + L_ent, D]
        sum_valid = torch.ones((G_tot, K_sum), dtype=torch.bool, device=dev)
        grp_valid = torch.cat([sum_valid, batch.group_ent_valid], dim=1)

        for blk in self.local_blocks:
            if v7_rt is not None:
                grp_tokens = blk(
                    grp_tokens,
                    grp_valid,
                    lora_expert_ids=v7_rt.grp_char,
                    lora_coop_mask=v7_rt.grp_coop,
                    lora_routing=v7_rt,
                )
            else:
                grp_tokens = blk(grp_tokens, grp_valid)

        grp_summaries = grp_tokens[:, :K_sum, :] + self.group_role_bias(batch.group_role_ids).unsqueeze(1)
        grp_ent_out = grp_tokens[:, K_sum:, :]

        # Assemble full entity detail table D_flat ([N_tot, D]):
        # trunk entities get Local Transformer outputs; held-out target previews are restored now!
        detail_flat = grp_ent_out.new_zeros((batch.n_tot_entities, D))
        if batch.trunk_ent_idx.numel() > 0:
            detail_flat.index_copy_(
                0,
                batch.trunk_ent_idx,
                grp_ent_out[batch.trunk_grp_idx, batch.trunk_pos_in_grp].to(detail_flat.dtype),
            )
        if batch.preview_ent_idx.numel() > 0:
            prev_idx = batch.preview_ent_idx
            x_prev = x_init.index_select(0, prev_idx)
            if v7_rt is not None:
                prev_b = batch.ent_batch_idx.index_select(0, prev_idx)
                prev_c = v7_rt.sample_char.index_select(0, prev_b)
                prev_coop = v7_rt.sample_coop.index_select(0, prev_b)
                p_ln = self.preview_restore[0](x_prev)
                p_mid = F.gelu(self.preview_restore[1](p_ln) + self.v7_lora_preview1(p_ln, prev_c, prev_coop, v7_rt))
                restored = self.preview_restore[3](p_mid) + self.v7_lora_preview2(p_mid, prev_c, prev_coop, v7_rt)
            else:
                restored = self.preview_restore(x_prev)
            detail_flat.index_copy_(0, prev_idx, restored.to(detail_flat.dtype))
        detail_flat = self.detail_ln(detail_flat)

        # 5.2.3 Stage 3: 8-layer Team Transformer over [1 global token + (N_p + 1) * 8 summaries]
        M_grp = batch.max_team_groups
        team_grp_buf = detail_flat.new_zeros((B, M_grp, K_sum, D))
        team_grp_buf[batch.group_sample_idx, batch.group_slot_in_team] = grp_summaries.to(team_grp_buf.dtype)
        team_sum_seq = team_grp_buf.view(B, M_grp * K_sum, D)
        team_sum_valid = batch.team_group_valid.unsqueeze(-1).expand(B, M_grp, K_sum).reshape(B, M_grp * K_sum)

        glob_tok = (
            self.global_seed.expand(B, 1, D)
            + self.decision_emb(batch.decision_ids).unsqueeze(1)
            + self.n_players_emb(batch.n_players.clamp(0, 5)).unsqueeze(1)
        )
        if self.cfg.enable_v6_adapters and batch.v6_hist_seq is not None:
            _, h_hist = self.v6_hist_gru(self.v6_hist_ln(batch.v6_hist_seq))  # [1, B, 128]
            hist_delta = self.v6_hist_out(h_hist.squeeze(0)).unsqueeze(1)
            glob_tok = glob_tok + hist_delta.to(glob_tok.dtype)

        team_seq = torch.cat([glob_tok.to(team_sum_seq.dtype), team_sum_seq], dim=1)
        team_valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), team_sum_valid], dim=1)

        for tblk in self.team_blocks:
            if v7_rt is not None:
                team_seq = tblk(
                    team_seq,
                    team_valid,
                    lora_expert_ids=v7_rt.sample_char,
                    lora_coop_mask=v7_rt.sample_coop,
                    lora_routing=v7_rt,
                )
            else:
                team_seq = tblk(team_seq, team_valid)
        team_seq = self.team_ln(team_seq) * team_valid.unsqueeze(-1).to(team_seq.dtype)

        # 5.2.4 Stage 4: Action Query Decoder
        # Unpack entity details per sample -> [B, N_ent_max, D] for cross-attention memory
        D_padded = detail_flat.new_zeros((B, batch.max_entities, D))
        D_padded[batch.ent_batch_idx, batch.ent_local_idx] = detail_flat
        D_valid = torch.zeros((B, batch.max_entities), dtype=torch.bool, device=dev)
        D_valid[batch.ent_batch_idx, batch.ent_local_idx] = True

        memory = torch.cat([team_seq.to(D_padded.dtype), D_padded], dim=1)
        mem_valid = torch.cat([team_valid, D_valid], dim=1)

        # Build 5-part Action Query: [D[actor], B(verb,flags,aux), D[source], D[target], sum D[previews]]
        A_max = batch.max_actions
        q_actor = detail_flat.index_select(0, batch.act_actor_global.view(-1)).view(B, A_max, D)
        q_action_info = (self.verb_emb(batch.act_verb) + self.flags_aux_proj(batch.act_flags_aux)).to(q_actor.dtype)

        src_valid = batch.act_source_global >= 0
        src_clamped = batch.act_source_global.clamp_min(0)
        q_source = detail_flat.index_select(0, src_clamped.view(-1)).view(B, A_max, D)
        q_source = q_source * src_valid.unsqueeze(-1).to(q_source.dtype)

        tgt_valid = batch.act_target_global >= 0
        tgt_clamped = batch.act_target_global.clamp_min(0)
        q_target = detail_flat.index_select(0, tgt_clamped.view(-1)).view(B, A_max, D)
        q_target = q_target * tgt_valid.unsqueeze(-1).to(q_target.dtype)

        q_preview_flat = detail_flat.new_zeros((B * A_max, D))
        if batch.prev_ent_global.numel() > 0:
            p_vecs = detail_flat.index_select(0, batch.prev_ent_global)
            q_preview_flat.index_add_(0, batch.prev_flat_action, p_vecs.to(q_preview_flat.dtype))
        q_preview = q_preview_flat.view(B, A_max, D)

        q_cat = torch.cat([q_actor, q_action_info, q_source, q_target, q_preview], dim=-1)
        if v7_rt is not None:
            q0 = self.query_proj[0](q_cat) + self.v7_lora_query0(q_cat, v7_rt.act_char, v7_rt.sample_coop, v7_rt)
            q_mid = F.gelu(self.query_proj[1](q0))
            q_proj_out = self.query_proj[3](q_mid) + self.v7_lora_query3(q_mid, v7_rt.act_char, v7_rt.sample_coop, v7_rt)
            q_act = q_proj_out * batch.action_mask.unsqueeze(-1).to(q_cat.dtype)
        else:
            q_act = self.query_proj(q_cat) * batch.action_mask.unsqueeze(-1).to(q_cat.dtype)

        for dec in self.action_decoder:
            if v7_rt is not None:
                q_act = dec(
                    q_act,
                    batch.action_mask,
                    memory,
                    mem_valid,
                    act_expert_ids=v7_rt.act_char,
                    mem_expert_ids=v7_rt.sample_char,
                    coop_mask=v7_rt.sample_coop,
                    lora_routing=v7_rt,
                )
            else:
                q_act = dec(q_act, batch.action_mask, memory, mem_valid)

        raw_logits = self.policy_head(q_act).squeeze(-1).float()  # [B, A_max] in fp32
        if v7_rt is not None:
            pol_delta = self.v7_lora_policy_head(q_act, v7_rt.act_char, v7_rt.sample_coop, v7_rt).squeeze(-1).float()
            raw_logits = raw_logits + pol_delta
        action_logits = raw_logits.masked_fill(~batch.action_mask, -1e9)

        # Critic & Auxiliary Heads (always returned in fp32)
        team_cls = team_seq[:, 0, :]
        ego_vec = detail_flat.index_select(0, batch.ego_global_idx).to(team_cls.dtype)
        critic_in = torch.cat([team_cls, ego_vec], dim=-1)
        critic_h = self.critic_fuse(critic_in)

        val_logits = self.val_dist(critic_h).float()  # [B, 51]
        pwin_logit = self.pwin_head(critic_h).squeeze(-1).float()
        aux_out = self.aux_head(critic_h).float()

        if v7_rt is not None:
            c_delta = self.v7_lora_critic_head(critic_in, v7_rt.sample_char, v7_rt.sample_coop, v7_rt).float()
            K_b = self.cfg.value_bins
            val_logits = val_logits + c_delta[:, :K_b]
            pwin_logit = pwin_logit + c_delta[:, K_b]
            aux_out = aux_out + c_delta[:, K_b + 1 : K_b + 3]

        val_probs = F.softmax(val_logits, dim=-1)
        value = (val_probs * self.val_centers.float().unsqueeze(0)).sum(dim=-1)
        floors_pred = aux_out[:, 0]
        hp_pred = torch.sigmoid(aux_out[:, 1])

        return EERAOutput(
            action_logits=action_logits,
            value=value,
            val_logits=val_logits,
            pwin_logit=pwin_logit,
            floors_pred=floors_pred,
            hp_pred=hp_pred,
        )

    def hl_gauss_loss(
        self,
        val_logits: Tensor,
        target_returns: Tensor,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        """Histogram Loss with Gaussian target smoothing (Imani & White 2018)."""
        sigma = max(1e-4, float(self.cfg.value_sigma))
        sqrt2_sigma = math.sqrt(2.0) * sigma
        t = target_returns.float().clamp(self.cfg.value_vmin, self.cfg.value_vmax).unsqueeze(-1)  # [B, 1]
        edges = self.val_edges.float().unsqueeze(0)  # [1, K + 1]
        cdf = 0.5 * (1.0 + torch.erf((edges - t) / sqrt2_sigma))
        target_probs = cdf[:, 1:] - cdf[:, :-1]
        target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_probs = F.log_softmax(val_logits.float(), dim=-1)
        per_sample = -(target_probs * log_probs).sum(dim=-1)
        if sample_weights is not None:
            w = sample_weights.float()
            return (per_sample * w).sum() / w.sum().clamp_min(1e-6)
        return per_sample.mean()

    def hl_gauss_distill_kl(
        self,
        val_logits: Tensor,
        teacher_val_probs: Tensor,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        """KL(p_teacher_51 || p_student_51) for 51-bin distributional value Kickstart distillation."""
        pt = teacher_val_probs.float().clamp_min(0.0)
        pt = pt / pt.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        log_pt = torch.where(pt > 1e-8, torch.log(pt.clamp_min(1e-8)), torch.zeros_like(pt))
        log_ps = F.log_softmax(val_logits.float(), dim=-1)
        kl_per = (pt * (log_pt - log_ps)).sum(dim=-1).clamp_min(0.0)
        if sample_weights is not None:
            w = sample_weights.float()
            return (kl_per * w).sum() / w.sum().clamp_min(1e-6)
        return kl_per.mean()


def is_v7_expert_param_key(key: str, expert_idx: int) -> bool:
    """Return True iff ``key`` belongs strictly to V7 LoRA expert ``expert_idx`` (0..6)."""
    if "v7_lora_" not in key:
        return False
    sub = key.split("v7_lora_", 1)[1]
    return sub.endswith(f".{expert_idx}") or (f".lns.{expert_idx}." in sub)


def configure_v7_trainable_experts(
    net: EERANetwork,
    active_experts: Sequence[int] | None,
    *,
    unfreeze_top_team_layers: int = 0,
) -> list[nn.Parameter]:
    """Freeze the entire 40.04M trunk & non-active experts, unlocking ONLY ``active_experts`` LoRA parameters."""
    if active_experts is None:
        for p in net.parameters():
            p.requires_grad_(True)
        return list(net.parameters())

    active_set = {int(e) for e in active_experts}
    n_team = len(net.team_blocks)
    top_start = max(0, n_team - max(0, int(unfreeze_top_team_layers)))
    trainable: list[nn.Parameter] = []
    for name, param in net.named_parameters():
        allow = any(is_v7_expert_param_key(name, e_idx) for e_idx in active_set)
        if (not allow) and unfreeze_top_team_layers > 0 and name.startswith("team_blocks.") and ("v7_lora_" not in name):
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit() and int(parts[1]) >= top_start:
                allow = True
        param.requires_grad_(allow)
        if allow:
            trainable.append(param)
    return trainable


def splice_v7_expert_state_dict(
    dst_sd: dict[str, Tensor],
    src_sd: dict[str, Tensor],
    expert_indices: int | Sequence[int],
) -> dict[str, Tensor]:
    """Return a state_dict copying ONLY ``expert_indices``' V7 LoRA tensors from ``src_sd`` onto ``dst_sd``."""
    exp_list = (int(expert_indices),) if isinstance(expert_indices, int) else tuple(int(e) for e in expert_indices)
    out_sd = dict(dst_sd)
    for k, dst_v in dst_sd.items():
        if k in src_sd and any(is_v7_expert_param_key(k, e_idx) for e_idx in exp_list):
            out_sd[k] = src_sd[k].detach().to(device=dst_v.device, dtype=dst_v.dtype).clone()
    return out_sd


def align_state_dict_to_network(
    net: EERANetwork,
    sd: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Align a V5.x, V6.0, or V7.0 state_dict to ``net`` with zero perturbation on shared trunk/heads."""
    ref_sd = net.state_dict()
    aligned: dict[str, Tensor] = {}
    for k, ref_v in ref_sd.items():
        if k in sd:
            src_v = sd[k]
            if tuple(src_v.shape) != tuple(ref_v.shape):
                raise ValueError(
                    f"Checkpoint shape mismatch for key {k!r}: got {tuple(src_v.shape)}, expected {tuple(ref_v.shape)}"
                )
            aligned[k] = src_v.to(device=ref_v.device, dtype=ref_v.dtype)
        elif k.startswith("v6_") or ("v7_lora_" in k):
            aligned[k] = ref_v.detach().clone()
        else:
            raise KeyError(f"Missing required trunk parameter {k!r} when aligning checkpoint to EERANetwork")
    return aligned

