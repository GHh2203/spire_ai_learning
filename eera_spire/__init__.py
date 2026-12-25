"""EERA (Entity-Effect-Relation-Action) Unified Multi-Role & 1-4P Co-op RL Stack for STS2."""

from eera_spire.effect_catalog import EERACatalog, get_default_eera_catalog
from eera_spire.eval_panels import merge_eval_reports
from eera_spire.model import (
    BatchedEERA,
    EERAModelConfig,
    EERANetwork,
    EERAOutput,
    EncodedObs,
    collate_encoded_observations,
    encode_observation,
)
from eera_spire.parallel_actors import ParallelHostActorPool
from eera_spire.schema import (
    DECISION_TYPES,
    ENTITY_KINDS,
    MACRO_DECISIONS,
    RELATIONS,
    VERBS,
    Action,
    Effect,
    Entity,
    Observation,
    validate_bindings,
)
from eera_spire.trainer import (
    PersistentGPUTrainer,
    TrainConfig,
    load_any_state_dicts,
    save_compact_fp16_weights,
    train_eera,
)

__all__ = [
    "Action",
    "BatchedEERA",
    "DECISION_TYPES",
    "EERACatalog",
    "EERAModelConfig",
    "EERANetwork",
    "EERAOutput",
    "ENTITY_KINDS",
    "Effect",
    "EncodedObs",
    "Entity",
    "MACRO_DECISIONS",
    "Observation",
    "ParallelHostActorPool",
    "PersistentGPUTrainer",
    "RELATIONS",
    "TrainConfig",
    "VERBS",
    "collate_encoded_observations",
    "encode_observation",
    "get_default_eera_catalog",
    "load_any_state_dicts",
    "merge_eval_reports",
    "save_compact_fp16_weights",
    "train_eera",
    "validate_bindings",
]
