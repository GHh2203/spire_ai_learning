"""Spire V2 — 分层时空记忆、世界模型预测、多流派锚点导航、信念搜索、多人联机与开放词表 Mod 适配模块包."""

from .knowledge_bank import AutoCatalogSemanticBank
from .synergy_discoverer import compute_shapley_synergy_matrix, discover_archetype_anchors
from .temporal_network import SpireTemporalPredictorNet
from .anchor_navigator import ProgressiveAnchorNavigator
from .advisor_adapter import SpireV2AdvisorAdapter
from .enhanced_spirenet import EnhancedSpireNetV2
from .combat_search import DeterminizedBeliefSearcher, TacticalCard, TacticalCombatSnapshot, cvar_risk_score
from .coop_mappo_wrapper import EgoCentricCoopPolicyNet, hl_gauss_target
from .open_vocab_mod_encoder import CompositionalCardFeaturizer, OpenVocabMechanicsProjector, evaluate_zero_shot_mod_holdout

__all__ = [
    "AutoCatalogSemanticBank",
    "compute_shapley_synergy_matrix",
    "discover_archetype_anchors",
    "SpireTemporalPredictorNet",
    "ProgressiveAnchorNavigator",
    "SpireV2AdvisorAdapter",
    "EnhancedSpireNetV2",
    "DeterminizedBeliefSearcher",
    "TacticalCard",
    "TacticalCombatSnapshot",
    "cvar_risk_score",
    "EgoCentricCoopPolicyNet",
    "hl_gauss_target",
    "CompositionalCardFeaturizer",
    "OpenVocabMechanicsProjector",
    "evaluate_zero_shot_mod_holdout",
]
