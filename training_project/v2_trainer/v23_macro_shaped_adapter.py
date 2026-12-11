"""V2.3+ 全五角色宏观势函数塑形、地图整幕前瞻、守关Boss/战损趋势、分场景高构筑熵、主干高层微解冻与 Boss-CVaR 搜索蒸馏引擎.

完整覆盖全部确认的策略升级 (严格零数据泄露: 物理屏蔽全部 12,000 个官方基准种子):
  1. 分级诅咒势函数惩罚 (Tiered Curse Potential): 重度诅咒 -0.12, 普通诅咒 -0.045, 多诅咒/幕末 x1.5 放大, 删诅咒返还正向势能;
  2. Boss 前留药水势函数 + 濒死豁免 (Pre-Boss Potion Conservation): 幕末/终局双 Boss 前非 Boss 战安全血量喝药扣分,
     濒死危机 (HP < 30% 或当回合预计跌破 16 HP) 完全免罚;
  3. K=35 精简通关平方奖 (+0.006 * (35-d)^2, 严格仅在 WIN 时发放) + 全 5 官方角色动态浮动软上限 K_eff 与 >=3 张同名牌堆叠惩罚;
  4. 仅保留第一幕 (Act 1) 精英奖励 (+0.025), 第二、三幕 (Act 2 & Act 3) 精英奖励严格设为 0.0;
  5. 调小战损指标与辅助 Loss 系数 (hp_coef=0.025, vf_coef=0.08, fut_coef=0.08, kl_coef=0.035);
  6. 分场景探索熵 (构筑宏观决策步保持高熵 macro_ent_coef=0.018 全程不退火! 战斗微操步保持稳健低熵 combat_ent_coef=0.004);
  7. 新增两大显式特征:
       - 地图整幕路线前瞻 (Map DAG Lookahead: 从当前位置及每个可选地图节点到 Boss 前的可达火堆数、商店数、必经精英数与上限精英数)
       - 本幕守关 Boss 身份 (12 大 STS2 Boss 精确独热编码, 支持 A10 第三幕双 Boss 同时激活) + 近期掉血趋势 (近 3 层净血量斜率与战斗均损 EMA);
  8. H100 深度档联合更新: SpireNet 主干高层 Transformer 微解冻 (top_k blocks + pointer/aux heads, 冻结原版 teacher_net 做 KL 锚点)
     + 在线 Linux fork(2) Boss-CVaR 专家迭代 (ExIt) 搜索蒸馏.
"""
from __future__ import annotations

import collections
import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STS2_SEVERE_CURSES: frozenset[str] = frozenset(
    {
        "NORMALITY",
        "GREED",
        "ENTHRALLED",
        "DEBT",
        "BAD_LUCK",
        "FOLLY",
        "REGRET",
        "DOUBT",
        "SHAME",
        "DECAY",
        "WRITHE",
        "SPORE_MIND",
        "POOR_SLEEP",
    }
)
STS2_MILD_CURSES: frozenset[str] = frozenset(
    {"GUILTY", "INJURY", "CURSE_OF_THE_BELL", "CLUMSY", "ASCENDERS_BANE"}
)
STS2_ALL_CURSES: frozenset[str] = STS2_SEVERE_CURSES | STS2_MILD_CURSES

# 全部 12 个 STS2 官方守关 Boss 遭遇 ID (按 vocab["categories"]["encounter"] 标准名排序)
STS2_BOSS_ENCOUNTERS: tuple[str, ...] = (
    "AEONGLASS_BOSS",
    "CEREMONIAL_BEAST_BOSS",
    "KAISER_CRAB_BOSS",
    "KNOWLEDGE_DEMON_BOSS",
    "LAGAVULIN_MATRIARCH_BOSS",
    "QUEEN_BOSS",
    "SOUL_FYSH_BOSS",
    "TEST_SUBJECT_BOSS",
    "THE_INSATIABLE_BOSS",
    "THE_KIN_BOSS",
    "VANTOM_BOSS",
    "WATERFALL_GIANT_BOSS",
)
BOSS_INDEX_MAP: Mapping[str, int] = {name: idx for idx, name in enumerate(STS2_BOSS_ENCOUNTERS)}

# ===================== 全 5 官方角色核心成长、过牌引擎、可堆叠豁免牌与 5 大流派锚点 =====================

CLASS_SCALING_ENGINES: Mapping[str, frozenset[str]] = {
    "DEFECT": frozenset(
        {
            "DEFRAGMENT", "BIASED_COGNITION", "CAPACITOR", "LOOP", "ECHO_FORM",
            "COOLANT", "SUBROUTINE", "HAILSTORM", "CONSUME", "CREATIVE_AI",
            "SUPERCRITICAL", "TESLA_COIL", "HOTFIX", "SYNCHRONIZE", "MODDED",
            "DATA_DISK", "RUNIC_CAPACITOR", "INSERTER", "GOLD_PLATED_CABLES", "ICE_CREAM",
        }
    ),
    "IRONCLAD": frozenset(
        {
            "CORRUPTION", "FEEL_NO_PAIN", "DARK_EMBRACE", "DEMON_FORM", "INFLAME",
            "RUPTURE", "BARRICADE", "JUGGERNAUT", "CRIMSON_MANTLE", "COLOSSUS",
            "DOMINATE", "PACTS_END", "STONE_ARMOR", "UNMOVABLE", "BRIMSTONE",
            "CHARONS_ASHES", "DEAD_BRANCH", "PAPER_PHROG",
        }
    ),
    "SILENT": frozenset(
        {
            "ACCURACY", "AFTERIMAGE", "FOOTWORK", "NOXIOUS_FUMES", "ENVENOM",
            "ACCELERANT", "PHANTOM_BLADES", "SERPENT_FORM", "WRAITH_FORM",
            "WELL_LAID_PLANS", "MASTER_PLANNER", "NIGHTMARE", "TOOLS_OF_THE_TRADE",
            "OUTBREAK", "KUNAI", "SHURIKEN", "TOUGH_BANDAGES", "SNECKO_SKULL",
        }
    ),
    "REGENT": frozenset(
        {
            "FURNACE", "SEEKING_EDGE", "SWORD_SAGE", "PARRY", "CONQUEROR",
            "THE_SMITH", "GENESIS", "THE_SEALED_THRONE", "ARSENAL",
            "PILLAR_OF_CREATION", "SUPERMASSIVE", "VOID_FORM", "TYRANNY",
            "CONSTELLATION", "CHILD_OF_THE_STARS", "ICE_CREAM",
        }
    ),
    "NECROBINDER": frozenset(
        {
            "REAPER_FORM", "END_OF_DAYS", "SHROUD", "DEVOUR_LIFE", "SOULBOUND",
            "SOUL_STORM", "NECRO_MASTERY", "LEGION_OF_BONE", "SPIRIT_OF_ASH",
            "CALL_OF_THE_VOID", "EIDOLON", "DANSE_MACABRE", "FORBIDDEN_GRIMOIRE",
            "THE_SCYTHE", "BOUND_PHYLACTERY", "PHYLACTERY_UNBOUND", "UNDYING_SIGIL",
        }
    ),
}

CLASS_DRAW_ENGINES: Mapping[str, frozenset[str]] = {
    "DEFECT": frozenset(
        {"SKIM", "COOLHEADED", "COMPILE_DRIVER", "ITERATION", "OVERCLOCK", "SCRAPE", "FTL", "MACHINE_LEARNING", "REBOOT"}
    ),
    "IRONCLAD": frozenset(
        {"BURNING_PACT", "OFFERING", "DARK_EMBRACE", "BATTLE_TRANCE", "POMMEL_STRIKE", "SHRUG_IT_OFF", "STOKE", "EVIL_EYE"}
    ),
    "SILENT": frozenset(
        {
            "ACROBATICS", "ADRENALINE", "BACKFLIP", "CALCULATED_GAMBLE", "DAGGER_THROW",
            "ESCAPE_PLAN", "EXPERTISE", "PREDATOR", "PREPARED", "REFLEX", "TOOLS_OF_THE_TRADE",
        }
    ),
    "REGENT": frozenset(
        {"GLOW", "ORBIT", "SPECTRUM_SHIFT", "DECISIONS_DECISIONS", "ROYAL_GAMBLE", "GLIMMER", "PALE_BLUE_DOT", "CONVERGENCE"}
    ),
    "NECROBINDER": frozenset(
        {"GLIMPSE_BEYOND", "SEANCE", "PAGESTORM", "PULL_FROM_BELOW", "FETCH", "DREDGE", "BORROWED_TIME", "CAPTURE_SPIRIT"}
    ),
}

# 允许合法堆叠 >=3 张的核心机制同名牌 (不触发重复塞牌惩罚)
CLASS_STACKABLE_CORE: Mapping[str, frozenset[str]] = {
    "DEFECT": frozenset({"CLAW", "COOLHEADED", "DEFRAGMENT", "CAPACITOR"}),
    "IRONCLAD": frozenset({"ANGER", "SHRUG_IT_OFF", "POMMEL_STRIKE", "FEEL_NO_PAIN"}),
    "SILENT": frozenset({"CLOAK_AND_DAGGER", "BLADE_DANCE", "ACROBATICS", "BACKFLIP", "PREPARED", "FOOTWORK"}),
    "REGENT": frozenset({"SOVEREIGN_BLADE", "REFINE_BLADE", "GLOW", "SHINING_STRIKE"}),
    "NECROBINDER": frozenset({"SOUL", "BLIGHT_STRIKE", "POKE", "BONE_SHARDS"}),
}

CLASS_ARCHETYPE_ANCHORS: Mapping[str, tuple[frozenset[str], ...]] = {
    "DEFECT": (
        frozenset({"COLD_SNAP", "COOLHEADED", "GLACIER", "CHILL", "HAILSTORM", "HIBERNATE", "ICE_LANCE", "DEFRAGMENT", "BIASED_COGNITION", "CAPACITOR", "LOOP", "COOLANT"}),
        frozenset({"DARKNESS", "CONSUMING_SHADOW", "NULL", "SHADOW_SHIELD", "MULTI_CAST", "DUALCAST", "QUADCAST", "LOOP", "TESLA_COIL", "VOLTAIC"}),
        frozenset({"CLAW", "ALL_FOR_ONE", "ONE_FOR_ALL", "SCRAPE", "FTL", "BEAM_CELL", "GO_FOR_THE_EYES", "OVERCLOCK", "REBOOT", "SUBROUTINE"}),
        frozenset({"FUSION", "DOUBLE_ENERGY", "TURBO", "METEOR_STRIKE", "TEMPEST", "SUPERCRITICAL", "ENERGY_SURGE", "ICE_CREAM", "SKIM"}),
        frozenset({"ECHO_FORM", "CREATIVE_AI", "STORM", "BUFFER", "MACHINE_LEARNING", "WHITE_NOISE", "THUNDER", "SMOKESTACK", "TRASH_TO_TREASURE"}),
    ),
    "IRONCLAD": (
        frozenset({"CORRUPTION", "FEEL_NO_PAIN", "DARK_EMBRACE", "FIEND_FIRE", "SECOND_WIND", "BURNING_PACT", "TRUE_GRIT", "ASHEN_STRIKE", "PACTS_END", "STOKE"}),
        frozenset({"RUPTURE", "BLOODLETTING", "HEMOKINESIS", "OFFERING", "BLOOD_WALL", "CRIMSON_MANTLE", "INFERNO", "TEAR_ASUNDER", "BRAND"}),
        frozenset({"DEMON_FORM", "INFLAME", "DOMINATE", "WHIRLWIND", "SWORD_BOOMERANG", "TWIN_STRIKE", "HEAVY_BLADE", "RAMPAGE", "ONE_TWO_PUNCH", "THRASH"}),
        frozenset({"BARRICADE", "BODY_SLAM", "IMPERVIOUS", "FLAME_BARRIER", "JUGGERNAUT", "SHRUG_IT_OFF", "STONE_ARMOR", "UNMOVABLE", "DEMONIC_SHIELD"}),
        frozenset({"BASH", "UPPERCUT", "THUNDERCLAP", "COLOSSUS", "BULLY", "CRUELTY", "MOLTEN_FIST", "VICIOUS", "VULNERABLE", "PAPER_PHROG"}),
    ),
    "SILENT": (
        frozenset({"NOXIOUS_FUMES", "DEADLY_POISON", "BOUNCING_FLASK", "ACCELERANT", "CORROSIVE_WAVE", "ENVENOM", "OUTBREAK", "BUBBLE_BUBBLE", "POISONED_STAB"}),
        frozenset({"BLADE_DANCE", "CLOAK_AND_DAGGER", "ACCURACY", "AFTERIMAGE", "INFINITE_BLADES", "PHANTOM_BLADES", "FAN_OF_KNIVES", "FINISHER", "UP_MY_SLEEVE"}),
        frozenset({"ACROBATICS", "CALCULATED_GAMBLE", "PREPARED", "REFLEX", "TACTICIAN", "MASTER_PLANNER", "TOOLS_OF_THE_TRADE", "HAND_TRICK", "SNEAKY", "SURVIVOR"}),
        frozenset({"ADRENALINE", "BACKFLIP", "EXPERTISE", "GRAND_FINALE", "WELL_LAID_PLANS", "ESCAPE_PLAN", "PREDATOR", "SPEEDSTER"}),
        frozenset({"WRAITH_FORM", "FOOTWORK", "MALAISE", "NIGHTMARE", "BURST", "BULLET_TIME", "PIERCING_WAIL", "SERPENT_FORM", "BLUR", "THE_HUNT"}),
    ),
    "REGENT": (
        frozenset({"SOVEREIGN_BLADE", "FURNACE", "SEEKING_EDGE", "SWORD_SAGE", "PARRY", "CONQUEROR", "REFINE_BLADE", "THE_SMITH", "BEAT_INTO_SHAPE", "SUMMON_FORTH"}),
        frozenset({"GENESIS", "THE_SEALED_THRONE", "GATHER_LIGHT", "GLOW", "ROYAL_GAMBLE", "SEVEN_STARS", "CONSTELLATION", "CHILD_OF_THE_STARS", "BLACK_HOLE", "ASTRAL_PULSE"}),
        frozenset({"ARSENAL", "PILLAR_OF_CREATION", "SUPERMASSIVE", "HEIRLOOM_HAMMER", "MANIFEST_AUTHORITY", "QUASAR", "SPECTRUM_SHIFT", "BUNDLE_OF_JOY"}),
        frozenset({"GUARDS", "CHARGE", "BEGONE", "MINION_STRIKE", "MINION_DIVE_BOMB", "MINION_SACRIFICE", "LARGESSE"}),
        frozenset({"VOID_FORM", "TYRANNY", "I_AM_INVINCIBLE", "FOREGONE_CONCLUSION", "COSMIC_INDIFFERENCE", "MONOLOGUE", "MAKE_IT_SO", "ORBIT"}),
    ),
    "NECROBINDER": (
        frozenset({"REAPER_FORM", "END_OF_DAYS", "COUNTDOWN", "DEATHBRINGER", "OBLIVION", "SCOURGE", "SHROUD", "NO_ESCAPE", "MISERY", "TIMES_UP", "BLIGHT_STRIKE"}),
        frozenset({"CAPTURE_SPIRIT", "DIRGE", "GLIMPSE_BEYOND", "SEANCE", "SOUL", "SOULBOUND", "DEVOUR_LIFE", "SOUL_STORM", "HAUNT", "SEVERANCE"}),
        frozenset({"NECRO_MASTERY", "LEGION_OF_BONE", "BONE_SHARDS", "FLATTEN", "PROTECTOR", "SIC_EM", "SENTRY_MODE", "UNLEASH", "SACRIFICE", "REANIMATE"}),
        frozenset({"CALL_OF_THE_VOID", "SPIRIT_OF_ASH", "EIDOLON", "PAGESTORM", "PULL_FROM_BELOW", "BANSHEES_CRY", "VEILPIERCER", "SCULPTING_STRIKE"}),
        frozenset({"FORBIDDEN_GRIMOIRE", "THE_SCYTHE", "DANSE_MACABRE", "ERADICATE", "BORROWED_TIME", "DEATH_MARCH", "NEUROSURGE", "SHARED_FATE", "UNDEATH"}),
    ),
}

CAUSAL_FEATURE_NAMES: tuple[str, ...] = (
    "severe_curse_gain",
    "mild_curse_gain",
    "curse_removal",
    "safe_nonboss_pot_use",
    "preboss_pot_acquire",
    "deck_bloat_pick",
    "bloated_card_skip",
    "act23_wounded_elite",
    "curse_or_preboss_shop_route",
    "wounded_rest_route",
)

STS2_SEED_ALPHABET = tuple("0123456789ABCDEFGHJKLMNPQRSTUVWXYZ")


def load_all_benchmark_forbidden_seeds(
    repo_root: Path | None = None,
    characters: Sequence[str] | None = None,
) -> set[str]:
    """加载全部官方角色的 dev1000 + blind1000 基准种子作为随机训练禁用集合, 确保全角色 100% 零数据泄露."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    forbidden: set[str] = set()
    eval_dir = root / "training_project" / "spirenet" / "eval" / "panels"
    char_list = tuple(c.upper() for c in characters) if characters else (
        "DEFECT", "IRONCLAD", "SILENT", "REGENT", "NECROBINDER", "FOOL"
    )
    for ch in char_list:
        for suffix in ("a10-dev1000.json", "a10-blind1000.json"):
            p = eval_dir / f"{ch}-{suffix}"
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                seeds = data["seeds"] if isinstance(data, dict) and "seeds" in data else data
                for item in seeds:
                    sd = item["seed"] if isinstance(item, dict) else str(item)
                    forbidden.add(sd.upper().replace("O", "0").replace("I", "1").strip())
    return forbidden


class UnlimitedFreshSeedStream:
    """无限全新随机 STS2 种子生成器 (82% 全新随机种子 + 18% 自发掘随机难例重放)."""

    def __init__(
        self,
        forbidden: set[str],
        rng_seed: int = 20261212,
        hard_replay_prob: float = 0.18,
    ) -> None:
        self.forbidden = forbidden
        self.rng = np.random.default_rng(rng_seed)
        self.hard_replay_prob = hard_replay_prob
        self.generated_unique: set[str] = set()
        self.hard_loss_ring: collections.deque[str] = collections.deque(maxlen=160)
        self.hard_loss_set: set[str] = set()

    def record_outcome(self, seed_str: str, won: bool) -> bool:
        if not won:
            if seed_str not in self.hard_loss_set:
                self.hard_loss_ring.append(seed_str)
                self.hard_loss_set.add(seed_str)
            return False
        return seed_str in self.hard_loss_set

    def next_seed(self) -> tuple[str, bool]:
        if len(self.hard_loss_ring) >= 3 and float(self.rng.random()) < self.hard_replay_prob:
            idx = int(self.rng.integers(0, len(self.hard_loss_ring)))
            return self.hard_loss_ring[idx], True
        while True:
            cand = "".join(
                STS2_SEED_ALPHABET[int(x)] for x in self.rng.integers(0, len(STS2_SEED_ALPHABET), size=12)
            )
            if cand not in self.forbidden and cand not in self.generated_unique:
                self.generated_unique.add(cand)
                return cand, False


class EpisodeTrendTracker:
    """追踪单局逐层血量轨迹与近期战斗掉血斜率 (支持 fork 克隆以保障精确前缀重放等价性)."""

    def __init__(self) -> None:
        self.floor_hp: dict[int, float] = {}
        self.last_floor: int = -1
        self.last_hp_ratio: float = 1.0
        self.combat_loss_ema: float = 0.0

    def reset(self) -> None:
        self.floor_hp.clear()
        self.last_floor = -1
        self.last_hp_ratio = 1.0
        self.combat_loss_ema = 0.0

    def snapshot(self) -> dict[str, Any]:
        return {
            "floor_hp": dict(self.floor_hp),
            "last_floor": self.last_floor,
            "last_hp_ratio": self.last_hp_ratio,
            "combat_loss_ema": self.combat_loss_ema,
        }

    @classmethod
    def from_snapshot(cls, snap: Mapping[str, Any] | None) -> "EpisodeTrendTracker":
        tr = cls()
        if snap:
            tr.floor_hp = {int(k): float(v) for k, v in dict(snap.get("floor_hp", {})).items()}
            tr.last_floor = int(snap.get("last_floor", -1))
            tr.last_hp_ratio = float(snap.get("last_hp_ratio", 1.0))
            tr.combat_loss_ema = float(snap.get("combat_loss_ema", 0.0))
        return tr

    def observe(self, total_floor: int, hp_ratio: float) -> tuple[float, float]:
        """更新并返回 (hp_delta_3fl [-1, 1], combat_loss_ema [0, 1])."""
        if self.last_floor < 0:
            self.last_floor = total_floor
            self.last_hp_ratio = hp_ratio
            self.floor_hp[total_floor] = hp_ratio
        elif total_floor > self.last_floor:
            drop = max(0.0, self.last_hp_ratio - hp_ratio)
            self.combat_loss_ema = 0.72 * self.combat_loss_ema + 0.28 * drop
            self.last_floor = total_floor
            self.floor_hp[total_floor] = hp_ratio
            self.last_hp_ratio = hp_ratio
        else:
            self.last_hp_ratio = hp_ratio
            if total_floor not in self.floor_hp:
                self.floor_hp[total_floor] = hp_ratio

        ref_fl = max(0, total_floor - 3)
        ref_hp = self.floor_hp.get(ref_fl)
        if ref_hp is None and self.floor_hp:
            earlier = [fl for fl in self.floor_hp if fl <= total_floor]
            target_fl = min(earlier, key=lambda x: abs(x - ref_fl)) if earlier else total_floor
            ref_hp = self.floor_hp.get(target_fl, hp_ratio)
        delta_3fl = float(np.clip(hp_ratio - (ref_hp if ref_hp is not None else hp_ratio), -1.0, 1.0))
        return delta_3fl, float(np.clip(self.combat_loss_ema * 3.0, 0.0, 1.5))


def compute_map_dag_lookahead(
    map_nodes: np.ndarray | None,
    map_edges: np.ndarray | None,
    mpt_cat: Any,
    MapNodeCol: Any,
    MapEdgeCol: Any,
    cur_row: int,
    cur_col: int,
) -> tuple[dict[int, tuple[int, int, int, int]], tuple[int, int, int, int]]:
    """在整幕 MAP_NODES / MAP_EDGES 有向无环图上执行 O(V+E) 逆向动态规划.

    返回:
      - node_stats[u] = (max_rests, max_shops, min_elites, max_elites) 从节点行 u 到本幕 Boss 前的整条路径统计
      - cur_ahead     = (max_rests, max_shops, min_elites, max_elites) 从玩家当前坐标出发的前方全局可达统计
    """
    if map_nodes is None or len(map_nodes) == 0:
        return {}, (0, 0, 0, 0)

    n_nodes = len(map_nodes)
    succ: list[list[int]] = [[] for _ in range(n_nodes)]
    if map_edges is not None and len(map_edges) > 0:
        c_from = int(MapEdgeCol.FROM_NODE_ROW)
        c_to = int(MapEdgeCol.TO_NODE_ROW)
        for e in map_edges:
            u = int(e[c_from])
            v = int(e[c_to])
            if 0 <= u < n_nodes and 0 <= v < n_nodes and u != v:
                succ[u].append(v)

    c_row = int(MapNodeCol.ROW)
    c_col = int(MapNodeCol.COL)
    c_pt = int(MapNodeCol.POINT_TYPE)
    entries = mpt_cat.entries if mpt_cat is not None else ()

    is_rest = [0] * n_nodes
    is_shop = [0] * n_nodes
    is_elite = [0] * n_nodes
    rows = [0] * n_nodes
    cur_node_idx = -1
    for i in range(n_nodes):
        r_i = int(map_nodes[i, c_row])
        col_i = int(map_nodes[i, c_col])
        rows[i] = r_i
        if r_i == cur_row and col_i == cur_col:
            cur_node_idx = i
        pt_id = int(map_nodes[i, c_pt])
        pt_name = entries[pt_id] if 0 <= pt_id < len(entries) else ""
        if pt_name == "RestSite":
            is_rest[i] = 1
        elif pt_name == "Shop":
            is_shop[i] = 1
        elif pt_name == "Elite":
            is_elite[i] = 1

    order = sorted(range(n_nodes), key=lambda idx: rows[idx], reverse=True)
    max_r = [0] * n_nodes
    max_s = [0] * n_nodes
    min_e = [0] * n_nodes
    max_e = [0] * n_nodes

    for u in order:
        ch = [v for v in succ[u] if rows[v] > rows[u]]
        if ch:
            max_r[u] = is_rest[u] + max(max_r[v] for v in ch)
            max_s[u] = is_shop[u] + max(max_s[v] for v in ch)
            min_e[u] = is_elite[u] + min(min_e[v] for v in ch)
            max_e[u] = is_elite[u] + max(max_e[v] for v in ch)
        else:
            max_r[u] = is_rest[u]
            max_s[u] = is_shop[u]
            min_e[u] = is_elite[u]
            max_e[u] = is_elite[u]

    node_stats = {u: (max_r[u], max_s[u], min_e[u], max_e[u]) for u in range(n_nodes)}

    if cur_node_idx >= 0 and succ[cur_node_idx]:
        ch0 = succ[cur_node_idx]
        cur_ahead = (
            max(max_r[v] for v in ch0),
            max(max_s[v] for v in ch0),
            min(min_e[v] for v in ch0),
            max(max_e[v] for v in ch0),
        )
    else:
        future_nodes = [u for u in range(n_nodes) if rows[u] > cur_row]
        if future_nodes:
            min_next_row = min(rows[u] for u in future_nodes)
            front = [u for u in future_nodes if rows[u] == min_next_row]
            cur_ahead = (
                max(max_r[v] for v in front),
                max(max_s[v] for v in front),
                min(min_e[v] for v in front),
                max(max_e[v] for v in front),
            )
        else:
            cur_ahead = (0, 0, 0, 0)

    return node_stats, cur_ahead


@dataclass(frozen=True)
class V23RewardShapingConfig:
    win_reward: float = 1.0
    death_penalty: float = -0.15
    floor_step: float = 0.005
    boss_kill_bonus: float = 0.08
    # (4) 仅保留第一幕精英奖励 (+0.025), 第二、三幕严格设为 0.0!
    act1_elite_bonus: float = 0.025
    act23_elite_bonus: float = 0.0
    # (5) 战损势函数系数调小至 0.025, 辅助与 KL 系数同步下调!
    hp_coef: float = 0.025
    vf_coef: float = 0.08
    fut_coef: float = 0.08
    kl_coef: float = 0.035
    # (6) 分场景探索熵: 构筑宏观步保持高探索熵 0.018 全程不退火! 战斗出牌步保持稳健低熵 0.004!
    macro_ent_coef: float = 0.018
    combat_ent_coef: float = 0.004
    ent_coef: float = 0.004  # 兼容旧字段别名 (= combat_ent_coef)
    exit_distill_coef: float = 0.25  # 在线 Boss-CVaR 搜索蒸馏交叉熵系数
    ppo_clip: float = 0.22
    # (1) 分级诅咒势函数系数
    severe_curse_weight: float = 0.12
    mild_curse_weight: float = 0.045
    clumsy_curse_weight: float = 0.020
    # (2) Boss 前留药水势函数权重与濒死豁免线
    early_potion_weight: float = 0.004
    pre_boss_potion_weight: float = 0.032
    final_double_boss_potion_weight: float = 0.045
    lethal_hp_ratio_exempt: float = 0.30
    lethal_post_hp_exempt: float = 16.0
    # (3) K=35 精简卡组通关平方奖励 + 动态浮动软上限膨胀惩罚 + 同名牌堆叠惩罚
    small_deck_win_bound: int = 35
    small_deck_quad_coef: float = 0.006
    small_deck_max_n: int = 12
    base_free_deck_cap: int = 33
    bloat_quad_coef: float = 0.0045
    duplicate_3plus_penalty: float = 0.025
    gamma: float = 0.997
    gae_lambda: float = 0.96


class V23MacroShapedAdapter(nn.Module):
    """Wide & Deep 双时钟宏观风险 + 整幕路线前瞻 + 守关Boss/战损趋势残差适配器.

    - macro_dim = 40: [0..23] 核心宏观/流派特征 + [24..35] 12 大守关 Boss 独热身份 + [36..39] 近期战损斜率 & 整幕火堆/商店前瞻;
    - act_feat_dim = 28: [0..17] 动作协同与地图整幕路线前瞻统计 + [18..27] 10 维因果宏观风险 Wide 直连特征;
    - 向后兼容自动零填充: 若传入旧版 24 维 macro_ctx 或 24 维 act_feats, 自动零填充至标准维度.
    - Step-0 严格零输出: causal_linear, act_res_out, val_res_out 全零初始化 -> 初始 Δlogits == 0, Δvalue == 0.
    """

    def __init__(
        self,
        d_model: int = 384,
        macro_dim: int = 40,
        micro_dim: int = 12,
        act_feat_dim: int = 28,
        causal_dim: int = 10,
        d_macro: int = 44,
        d_micro: int = 48,
    ) -> None:
        super().__init__()
        self.version = "v2.3_macro_shaped"
        self.d_model = d_model
        self.macro_dim = macro_dim
        self.micro_dim = micro_dim
        self.act_feat_dim = act_feat_dim
        self.causal_dim = causal_dim
        self.d_macro = d_macro
        self.d_micro = d_micro

        self.macro_gru = nn.GRUCell(macro_dim, d_macro)
        self.micro_gru = nn.GRUCell(d_model + micro_dim, d_micro)

        ctx_dim = d_model + d_macro + d_micro
        self.future_head = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

        act_in_dim = ctx_dim + 4 + act_feat_dim
        self.act_res_hidden = nn.Sequential(
            nn.LayerNorm(act_in_dim),
            nn.Linear(act_in_dim, 72),
            nn.GELU(),
        )
        self.act_res_out = nn.Linear(72, 1)
        self.causal_linear = nn.Linear(causal_dim, 1, bias=False)
        nn.init.zeros_(self.act_res_out.weight)
        nn.init.zeros_(self.act_res_out.bias)
        nn.init.zeros_(self.causal_linear.weight)

        val_in_dim = ctx_dim + 4
        self.val_res_hidden = nn.Sequential(
            nn.LayerNorm(val_in_dim),
            nn.Linear(val_in_dim, 64),
            nn.GELU(),
        )
        self.val_res_out = nn.Linear(64, 1)
        nn.init.zeros_(self.val_res_out.weight)
        nn.init.zeros_(self.val_res_out.bias)

    def init_memories(self, batch_size: int = 1, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d_macro, device=device),
            torch.zeros(batch_size, self.d_micro, device=device),
        )

    def _align_dims(self, macro_ctx: torch.Tensor, act_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if macro_ctx.shape[-1] < self.macro_dim:
            macro_ctx = F.pad(macro_ctx, (0, self.macro_dim - macro_ctx.shape[-1]))
        elif macro_ctx.shape[-1] > self.macro_dim:
            macro_ctx = macro_ctx[..., : self.macro_dim]

        if act_feats.shape[-1] < self.act_feat_dim:
            # 旧版 24 维 act_feats 中 [0..15] 为基础特征, [16..23] 为前 8 维因果特征
            if act_feats.shape[-1] == 24 and self.act_feat_dim == 28 and self.causal_dim == 10:
                z2 = torch.zeros(*act_feats.shape[:-1], 2, dtype=act_feats.dtype, device=act_feats.device)
                act_feats = torch.cat([act_feats[..., :16], z2, act_feats[..., 16:24], z2], dim=-1)
            else:
                act_feats = F.pad(act_feats, (0, self.act_feat_dim - act_feats.shape[-1]))
        elif act_feats.shape[-1] > self.act_feat_dim:
            act_feats = act_feats[..., : self.act_feat_dim]
        return macro_ctx, act_feats

    def forward(
        self,
        g_tok: torch.Tensor,
        macro_ctx: torch.Tensor,
        micro_evt: torch.Tensor,
        act_feats: torch.Tensor,
        act_mask: torch.Tensor,
        h_macro: torch.Tensor,
        h_micro: torch.Tensor,
        update_macro_clock: torch.Tensor | bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        macro_ctx, act_feats = self._align_dims(macro_ctx, act_feats)
        b_sz, a_len, _ = act_feats.shape
        if isinstance(update_macro_clock, torch.Tensor):
            cand_mac = self.macro_gru(macro_ctx, h_macro)
            m_bool = update_macro_clock.to(dtype=torch.bool, device=h_macro.device).view(-1, 1)
            new_h_macro = torch.where(m_bool, cand_mac, h_macro)
        else:
            new_h_macro = self.macro_gru(macro_ctx, h_macro) if update_macro_clock else h_macro

        new_h_micro = self.micro_gru(torch.cat([g_tok, micro_evt], dim=-1), h_micro)
        ctx = torch.cat([g_tok, new_h_macro, new_h_micro], dim=-1)
        pred_future = torch.sigmoid(self.future_head(ctx))

        ctx_exp = ctx.unsqueeze(1).expand(b_sz, a_len, -1)
        pf_exp = pred_future.detach().unsqueeze(1).expand(b_sz, a_len, -1)
        act_in = torch.cat([ctx_exp, pf_exp, act_feats], dim=-1)

        deep_delta = self.act_res_out(self.act_res_hidden(act_in)).squeeze(-1)
        causal_feats = act_feats[..., -self.causal_dim :]
        wide_delta = self.causal_linear(causal_feats).squeeze(-1)

        raw_delta_lg = deep_delta + wide_delta
        bounded_delta_lg = 2.2 * torch.tanh(raw_delta_lg / 2.2)
        delta_logits = torch.where(act_mask, bounded_delta_lg, torch.zeros_like(bounded_delta_lg))

        val_in = torch.cat([ctx, pred_future.detach()], dim=-1)
        delta_val = 1.8 * torch.tanh(self.val_res_out(self.val_res_hidden(val_in)).squeeze(-1) / 1.8)
        return delta_logits, delta_val, pred_future, new_h_macro, new_h_micro


def compute_curse_potential(severe_cnt: int, mild_cnt: int, clumsy_cnt: int, act_floor: int, cfg: V23RewardShapingConfig) -> float:
    base_neg = -(
        severe_cnt * cfg.severe_curse_weight
        + mild_cnt * cfg.mild_curse_weight
        + clumsy_cnt * cfg.clumsy_curse_weight
    )
    tot_bad = severe_cnt + mild_cnt
    mult = 1.5 if (tot_bad >= 2 or (tot_bad >= 1 and act_floor >= 12)) else 1.0
    return base_neg * mult


def compute_potion_potential(n_potions: int, act_floor: int, total_floor: int, cfg: V23RewardShapingConfig) -> float:
    if total_floor >= 43:
        w = cfg.final_double_boss_potion_weight
    elif act_floor >= 11:
        w = cfg.pre_boss_potion_weight
    else:
        w = cfg.early_potion_weight
    return float(n_potions) * w


def resolve_frame_character(frame: Any, vocab: Any, schema_mod: Any, fallback: str = "DEFECT") -> str:
    seats = frame.tables[int(schema_mod.Table.SEATS)]
    char_cat = vocab.categories.get("character")
    if seats is not None and len(seats) > 0 and char_cat is not None:
        cid = int(seats[0, int(schema_mod.SeatCol.CHARACTER_ID)])
        if 0 <= cid < len(char_cat.entries):
            nm = char_cat.entries[cid].upper()
            if nm in CLASS_SCALING_ENGINES:
                return nm
    up = fallback.strip().upper()
    return up if up in CLASS_SCALING_ENGINES else "DEFECT"


def extract_v23_step_features(
    frame: Any,
    base_logits: np.ndarray,
    base_pwin: float,
    vocab: Any,
    schema_mod: Any,
    cfg: V23RewardShapingConfig = V23RewardShapingConfig(),
    *,
    character_name: str | None = None,
    ep_tracker: EpisodeTrendTracker | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, dict[str, Any]]:
    """提取全 5 角色通用的 V2.3+ (macro_ctx [40], micro_evt [12], act_feats [A, 28], snapshot [4], is_macro, step_facts)."""
    G = schema_mod.G
    Kind = schema_mod.Kind
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    Zone = schema_mod.Zone
    ItemZone = schema_mod.ItemZone
    RelicCol = schema_mod.RelicCol
    PotionCol = schema_mod.PotionCol
    CreatureCol = schema_mod.CreatureCol
    IntentCol = schema_mod.IntentCol
    ActionCol = schema_mod.ActionCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    RefCol = schema_mod.RefCol
    RefCategory = schema_mod.RefCategory
    MapNodeCol = schema_mod.MapNodeCol
    MapEdgeCol = schema_mod.MapEdgeCol
    Verb = schema_mod.Verb
    CardSelectSub = schema_mod.CardSelectSub

    char_key = resolve_frame_character(frame, vocab, schema_mod, fallback=character_name or "DEFECT")
    scaling_set = CLASS_SCALING_ENGINES[char_key]
    draw_set = CLASS_DRAW_ENGINES[char_key]
    stackable_set = CLASS_STACKABLE_CORE[char_key]
    arch_anchors = CLASS_ARCHETYPE_ANCHORS[char_key]

    g = frame.gvals
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    kind_sub = int(g[G.KIND_SUB]) if len(g) > int(G.KIND_SUB) else 0
    total_floor = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0
    act_idx = int(g[G.ACT_INDEX]) if len(g) > int(G.ACT_INDEX) else 0
    act_floor = int(g[G.ACT_FLOOR]) if len(g) > int(G.ACT_FLOOR) else (total_floor % 17)
    cur_row = int(g[G.CUR_ROW]) if len(g) > int(G.CUR_ROW) else -1
    cur_col = int(g[G.CUR_COL]) if len(g) > int(G.CUR_COL) else -1
    turn = float(g[G.COMBAT_ROUND]) if len(g) > int(G.COMBAT_ROUND) else 0.0
    in_combat = int(g[G.IN_COMBAT]) > 0 if len(g) > int(G.IN_COMBAT) else False
    elites_won = int(g[G.ELITES_WON]) if len(g) > int(G.ELITES_WON) else 0
    bosses_won = int(g[G.BOSSES_WON]) if len(g) > int(G.BOSSES_WON) else 0

    # 本幕守关 Boss 身份提取 (G.BOSS_ENCOUNTER + A10 第三幕第二守关 Boss G.SECOND_BOSS_ENCOUNTER)
    boss_onehot = np.zeros(len(STS2_BOSS_ENCOUNTERS), dtype=np.float32)
    enc_cat = vocab.categories.get("encounter")
    if enc_cat is not None:
        for b_slot in (int(G.BOSS_ENCOUNTER), int(G.SECOND_BOSS_ENCOUNTER)):
            if len(g) > b_slot:
                bid = int(g[b_slot])
                if 0 < bid < len(enc_cat.entries):
                    bname = enc_cat.entries[bid]
                    if bname in BOSS_INDEX_MAP:
                        boss_onehot[BOSS_INDEX_MAP[bname]] = 1.0

    room_name = ""
    if len(g) > int(G.ROOM_TYPE):
        rcat = vocab.categories.get("enum:RoomType")
        rid = int(g[G.ROOM_TYPE])
        if rcat is not None and 0 <= rid < len(rcat.entries):
            room_name = rcat.entries[rid]
    is_boss_room = "Boss" in room_name

    cur_hp, max_hp, cur_block, gold, energy, pot_slots, true_deck_count = 60.0, 75.0, 0.0, 99.0, 3.0, 3, 12
    seats = frame.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > 0:
        s0 = seats[0]
        cur_hp = float(max(0, int(s0[int(SeatCol.HP)])))
        max_hp = float(max(1, int(s0[int(SeatCol.MAX_HP)])))
        cur_block = float(max(0, int(s0[int(SeatCol.BLOCK)])))
        gold = float(max(0, int(s0[int(SeatCol.GOLD)])))
        energy = float(max(0, int(s0[int(SeatCol.ENERGY)])))
        pot_slots = max(1, int(s0[int(SeatCol.POTION_SLOTS)]))
        dc_seat = int(s0[int(SeatCol.DECK_COUNT)])
        if dc_seat > 0:
            true_deck_count = dc_seat

    hp_ratio = min(1.0, cur_hp / max_hp)
    max_hp_norm = min(1.5, max_hp / 80.0)
    gold_norm = math.log1p(gold) / 7.0
    energy_norm = min(1.5, energy / 4.0)
    block_norm = min(1.5, cur_block / 40.0)

    # 近期掉血趋势 (近 3 层净血量斜率 + 近期战斗均损 EMA)
    hp_delta_3fl, recent_loss_ema = (0.0, 0.0)
    if ep_tracker is not None:
        hp_delta_3fl, recent_loss_ema = ep_tracker.observe(total_floor, hp_ratio)

    cards = frame.tables[int(Table.CARDS)]
    relics = frame.tables[int(Table.RELICS)]
    potions = frame.tables[int(Table.POTIONS)]
    options = frame.tables[int(Table.OPTIONS)]
    refs = frame.tables[int(Table.REFS)]
    map_nodes = frame.tables[int(Table.MAP_NODES)]
    map_edges = frame.tables[int(Table.MAP_EDGES)]
    creatures = frame.tables[int(Table.CREATURES)]
    intents = frame.tables[int(Table.INTENTS)]

    card_cat = vocab.categories.get("card") or vocab.categories.get("card_model")
    relic_cat = vocab.categories.get("relic") or vocab.categories.get("relic_model")
    mpt_cat = vocab.categories.get("enum:MapPointType")

    # 整幕地图路线前瞻 (当前前方可达火堆/商店/必经精英统计 + 选路帧每个候选节点精确整幕统计)
    map_node_stats: dict[int, tuple[int, int, int, int]] = {}
    cur_map_ahead = (0, 0, 0, 0)
    if map_nodes is not None and len(map_nodes) > 0:
        map_node_stats, cur_map_ahead = compute_map_dag_lookahead(
            map_nodes, map_edges, mpt_cat, MapNodeCol, MapEdgeCol, cur_row, cur_col
        )

    owned_card_counts: collections.Counter[str] = collections.Counter()
    owned_relics: set[str] = set()
    n_hand, n_upg_cards, counted_cards = 0, 0, 0
    severe_curses, mild_curses, clumsy_curses = 0, 0, 0

    if cards is not None and len(cards) > 0:
        has_deck_zone = bool(np.any(cards[:, int(CardCol.ZONE)] == int(Zone.DECK)))
        valid_zones = (int(Zone.DECK),) if has_deck_zone else (
            int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD), int(Zone.PLAY)
        )
        for r in cards:
            zn = int(r[int(CardCol.ZONE)])
            cnt = max(1, int(r[int(CardCol.COUNT)]))
            if zn == int(Zone.HAND):
                n_hand += cnt
            if zn in valid_zones:
                counted_cards += cnt
                if int(r[int(CardCol.UPGRADE_LEVEL)]) > 0:
                    n_upg_cards += cnt
                cid = int(r[int(CardCol.CARD_ID)])
                if card_cat is not None and 0 <= cid < len(card_cat.entries):
                    cnm = card_cat.entries[cid]
                    owned_card_counts[cnm] += cnt
                    if cnm in STS2_SEVERE_CURSES:
                        severe_curses += cnt
                    elif cnm in ("CLUMSY", "ASCENDERS_BANE"):
                        clumsy_curses += cnt
                    elif cnm in STS2_MILD_CURSES:
                        mild_curses += cnt
    if counted_cards > true_deck_count:
        true_deck_count = counted_cards

    if relics is not None and relic_cat is not None and len(relics) > 0:
        for rr in relics:
            if int(rr[int(RelicCol.ZONE)]) == int(ItemZone.OWNED):
                rid = int(rr[int(RelicCol.RELIC_ID)])
                if 0 <= rid < len(relic_cat.entries):
                    owned_relics.add(relic_cat.entries[rid])

    n_owned_potions = 0
    if potions is not None and len(potions) > 0:
        for pr in potions:
            if int(pr[int(PotionCol.ZONE)]) == int(ItemZone.OWNED) and int(pr[int(PotionCol.POTION_ID)]) > 0:
                n_owned_potions += 1

    unique_owned = set(owned_card_counts.keys()) | owned_relics
    n_draw_engines = sum(owned_card_counts[c] for c in draw_set if c in owned_card_counts)
    n_class_scaling = sum(owned_card_counts[c] for c in scaling_set if c in owned_card_counts) + sum(
        1 for r in owned_relics if r in scaling_set
    )
    k_eff = cfg.base_free_deck_cap + min(4, n_draw_engines) + (2 if n_class_scaling >= 1 else 0)
    bloat_over = max(0, true_deck_count - k_eff)

    arch_hits = np.array(
        [sum(1.0 for it in unique_owned if it in anchor_set) for anchor_set in arch_anchors],
        dtype=np.float32,
    )
    if float(arch_hits.sum()) > 0:
        exp_a = np.exp((arch_hits - arch_hits.max()) * 1.1)
        arch_probs = (exp_a / exp_a.sum()).astype(np.float32)
    else:
        arch_probs = np.full(5, 0.2, dtype=np.float32)

    enemy_hp_sum, alive_foes, incoming_dmg = 0.0, 0.0, 0.0
    if creatures is not None and len(creatures) > 0:
        for cr in creatures:
            if int(cr[int(CreatureCol.KIND)]) != int(schema_mod.CreatureKind.PLAYER) and int(cr[int(CreatureCol.ALIVE)]) > 0:
                if int(cr[int(CreatureCol.SEAT)]) < 0:
                    enemy_hp_sum += float(max(0, int(cr[int(CreatureCol.HP)])))
                    alive_foes += 1.0
                    ioff = int(cr[int(CreatureCol.INTENT_OFF)])
                    icnt = int(cr[int(CreatureCol.INTENT_CNT)])
                    if intents is not None and icnt > 0:
                        for ir in intents[ioff : ioff + icnt]:
                            dmg = max(0, int(ir[int(IntentCol.DMG_SEAT0)]))
                            hits = max(1, int(ir[int(IntentCol.HITS)]))
                            incoming_dmg += float(dmg * hits)

    threat_norm = min(1.0, enemy_hp_sum / (150.0 + 35.0 * max(1, total_floor)))
    boss_proximity = min(1.0, max(0.0, float(act_floor) / 16.0))
    is_pre_boss_zone = (act_floor >= 11) or (total_floor >= 43)
    expected_post_hp = cur_hp + cur_block - incoming_dmg
    is_lethal_crisis = in_combat and (
        hp_ratio < cfg.lethal_hp_ratio_exempt or expected_post_hp <= cfg.lethal_post_hp_exempt
    )

    macro_ctx = np.zeros(40, dtype=np.float32)
    macro_core = [
        total_floor / 50.0,
        (act_idx + 1.0) / 3.0,
        hp_ratio,
        max_hp_norm,
        gold_norm,
        min(2.0, true_deck_count / 30.0),
        min(1.0, n_upg_cards / max(1.0, float(true_deck_count))),
        boss_proximity,
        float(total_floor >= 48),
        min(1.5, float(severe_curses * 2 + mild_curses) / 3.0),
        min(1.0, float(n_owned_potions) / float(pot_slots)),
        min(1.5, float(bloat_over) / 10.0),
        min(1.0, float(n_class_scaling) / 3.0),
        float(act_idx == 0),
        float(kind == int(Kind.CARD_REWARD)),
        float(kind == int(Kind.MAP)),
        float(kind == int(Kind.SHOP)),
        float(kind == int(Kind.EVENT)),
        float(base_pwin),
        *arch_probs.tolist(),  # [19..23]
    ]
    macro_ctx[:24] = macro_core
    macro_ctx[24:36] = boss_onehot
    macro_ctx[36] = hp_delta_3fl
    macro_ctx[37] = recent_loss_ema
    macro_ctx[38] = min(1.0, float(cur_map_ahead[0]) / 4.0)  # 整幕前方最大可达火堆数
    macro_ctx[39] = min(1.0, float(cur_map_ahead[1]) / 3.0)  # 整幕前方最大可达商店数

    micro_evt = np.array(
        [
            float(in_combat),
            min(1.5, turn / 10.0),
            energy_norm,
            min(1.0, n_hand / 10.0),
            block_norm,
            threat_norm,
            min(1.0, alive_foes / 4.0),
            hp_ratio,
            min(1.5, incoming_dmg / max(1.0, cur_hp + cur_block)),
            boss_proximity,
            float(base_pwin),
            float(is_lethal_crisis),
        ],
        dtype=np.float32,
    )

    # 逐动作 28 维特征: [0..17] 动作属性/流派协同/整幕地图路线前瞻 + [18..27] 10 维因果宏观风险直连特征
    n_act = max(1, len(base_logits))
    act_feats = np.zeros((n_act, 28), dtype=np.float32)
    finite = np.isfinite(base_logits)
    if np.any(finite):
        max_lg = float(np.max(base_logits[finite]))
        shifted = np.where(finite, base_logits - max_lg, -20.0)
        exp_l = np.where(finite, np.exp(np.clip(shifted, -20.0, 0.0)), 0.0)
        probs = exp_l / max(1e-8, float(np.sum(exp_l)))
    else:
        shifted = np.zeros(n_act, dtype=np.float32)
        probs = np.full(n_act, 1.0 / n_act, dtype=np.float32)

    curse_type_id = -1
    ct_cat = vocab.categories.get("enum:CardType")
    if ct_cat is not None and "Curse" in ct_cat.entries:
        curse_type_id = ct_cat.entries.index("Curse")
    option_has_struct_curse: set[int] = set()
    if hasattr(frame, "tables") and len(frame.tables) > 20 and frame.tables[20] is not None:
        sref = frame.tables[20]
        if sref.ndim == 2 and sref.shape[1] == 7 and curse_type_id >= 0:
            for sr in sref:
                if int(sr[0]) == int(Table.OPTIONS) and int(sr[2]) == 1 and int(sr[3]) == curse_type_id:
                    option_has_struct_curse.add(int(sr[1]))

    actions_tbl = frame.tables[int(Table.ACTIONS)]
    is_deck_removal_select = (kind == int(Kind.CARD_SELECT)) and (kind_sub == int(CardSelectSub.DECK_REMOVAL))

    for a_i in range(n_act):
        if not finite[a_i]:
            continue
        act_feats[a_i, 0] = float(probs[a_i])
        act_feats[a_i, 1] = float(np.clip(shifted[a_i] / 5.0, -2.0, 0.0))
        act_feats[a_i, 2] = 1.0 if probs[a_i] == float(np.max(probs)) else 0.0
        act_feats[a_i, 3] = float(base_pwin)
        if actions_tbl is None or a_i >= len(actions_tbl):
            continue

        arow = actions_tbl[a_i]
        verb = int(arow[int(ActionCol.VERB)])
        stbl = int(arow[int(ActionCol.SRC_TABLE)])
        srow = int(arow[int(ActionCol.SRC_ROW)])
        trow = int(arow[int(ActionCol.TGT_ROW)])
        if 0 <= verb < 6:
            act_feats[a_i, 4 + verb] = 1.0
        act_feats[a_i, 15] = hp_ratio

        # 因果指标槽 [18..27]:
        # 18: severe_curse_gain            (事件/选项获得重度诅咒 NORMALITY/GREED 等)
        # 19: mild_curse_gain              (事件/选项获得普通诅咒 GUILTY/INJURY 等)
        # 20: curse_removal                (商店/删牌界面移除诅咒)
        # 21: safe_nonboss_pot_use         (非 Boss 战且无生命危险时消耗药水)
        # 22: preboss_pot_acquire          (空药水栏时在奖励/Boss前商店获取药水)
        # 23: deck_bloat_pick              (超动态上限 K_eff 继续抓非核心牌 / >=3张重复牌)
        # 24: bloated_card_skip            (超动态上限 K_eff 时选择 SKIP 跳过抓牌)
        # 25: act23_wounded_elite          (第 2/3 幕无精英奖且状态不佳时硬闯/必经精英)
        # 26: curse_or_preboss_shop_route  (身负诅咒/高金币/缺药水时选前方可达商店的路线)
        # 27: wounded_rest_route           (近期掉血急剧或残血时选前方多火堆的安全路线)

        picked_card_name: str | None = None
        syn = 0.0
        if stbl == int(Table.CARDS) and cards is not None and 0 <= srow < len(cards):
            crow = cards[srow]
            cid = int(crow[int(CardCol.CARD_ID)])
            upg = float(int(crow[int(CardCol.UPGRADE_LEVEL)]) > 0)
            cost = float(max(0, int(crow[int(CardCol.ENERGY_COST)]))) / 3.0
            act_feats[a_i, 10] = upg
            act_feats[a_i, 11] = min(1.5, cost)
            if card_cat is not None and 0 <= cid < len(card_cat.entries):
                cname = card_cat.entries[cid]
                syn = sum(
                    float(arch_probs[k_i]) * (1.0 if cname in arch_anchors[k_i] else 0.0)
                    for k_i in range(len(arch_anchors))
                )
                dup_cnt = owned_card_counts[cname]
                dup_pen = 0.0 if cname in stackable_set else 0.18 * max(0, dup_cnt - 1)
                act_feats[a_i, 12] = float(syn)
                act_feats[a_i, 13] = float(syn - dup_pen)
                if verb == int(Verb.PICK_OFFER_CARD):
                    picked_card_name = cname
                elif is_deck_removal_select and cname in STS2_ALL_CURSES:
                    act_feats[a_i, 20] = 1.5 if cname in STS2_SEVERE_CURSES else 1.0

        if stbl == int(Table.OPTIONS) and options is not None and 0 <= srow < len(options):
            orow = options[srow]
            okind = int(orow[int(OptionCol.KIND)])
            rtbl = int(orow[int(OptionCol.REF_TABLE)])
            rrow = int(orow[int(OptionCol.REF_ROW)])
            roff = int(orow[int(OptionCol.REF_OFF)])
            rcnt = int(orow[int(OptionCol.REF_CNT)])

            if srow in option_has_struct_curse:
                act_feats[a_i, 19] = max(act_feats[a_i, 19], 1.0)
            if refs is not None and rcnt > 0:
                for ref_r in refs[roff : roff + rcnt]:
                    if int(ref_r[int(RefCol.CATEGORY)]) == int(RefCategory.CARD):
                        rcid = int(ref_r[int(RefCol.VOCAB_ID)])
                        if card_cat is not None and 0 <= rcid < len(card_cat.entries):
                            rcname = card_cat.entries[rcid]
                            if okind == int(OptionKind.EVENT_OPTION):
                                mult_c = 1.4 if (severe_curses + mild_curses >= 1 or act_floor >= 11) else 1.0
                                if rcname in STS2_SEVERE_CURSES:
                                    act_feats[a_i, 18] = max(act_feats[a_i, 18], 1.0 * mult_c)
                                elif rcname in STS2_ALL_CURSES:
                                    act_feats[a_i, 19] = max(act_feats[a_i, 19], 1.0 * mult_c)

            if okind == int(OptionKind.SHOP_ENTRY):
                if rtbl == int(Table.CARDS) and cards is not None and 0 <= rrow < len(cards):
                    cid_s = int(cards[rrow, int(CardCol.CARD_ID)])
                    if card_cat is not None and 0 <= cid_s < len(card_cat.entries):
                        picked_card_name = card_cat.entries[cid_s]
                        syn = sum(
                            float(arch_probs[k_i]) * (1.0 if picked_card_name in arch_anchors[k_i] else 0.0)
                            for k_i in range(len(arch_anchors))
                        )
                elif rtbl == int(Table.POTIONS) and n_owned_potions < pot_slots and is_pre_boss_zone:
                    act_feats[a_i, 22] = 1.0
            elif okind == int(OptionKind.REWARD_ITEM) and rtbl == int(Table.POTIONS) and n_owned_potions < pot_slots:
                act_feats[a_i, 22] = 1.0 if is_pre_boss_zone else 0.45

        if picked_card_name is not None:
            is_core = (picked_card_name in scaling_set) or (picked_card_name in draw_set) or (syn >= 0.48)
            dup_c = owned_card_counts[picked_card_name]
            bloat_score = 0.0
            if true_deck_count >= k_eff and not is_core:
                bloat_score += min(1.5, 0.35 + 0.14 * float(true_deck_count - k_eff + 1))
            if dup_c >= 2 and picked_card_name not in stackable_set and picked_card_name not in scaling_set:
                bloat_score += 0.65 * float(dup_c - 1)
            act_feats[a_i, 23] = min(2.0, bloat_score)

        if kind == int(Kind.CARD_REWARD) and verb in (int(Verb.SKIP), int(Verb.PROCEED)) and true_deck_count >= k_eff:
            act_feats[a_i, 24] = min(1.5, 0.30 + 0.12 * float(true_deck_count - k_eff + 1))

        if verb in (int(Verb.USE_POTION), int(Verb.DISCARD_POTION)):
            if (not is_boss_room) and (not is_lethal_crisis):
                if total_floor >= 43:
                    act_feats[a_i, 21] = 1.35
                elif act_floor >= 11:
                    act_feats[a_i, 21] = 1.0
                else:
                    act_feats[a_i, 21] = 0.25

        # 地图选路动作 (Verb.TRAVEL): 同时结合当前格属性与整幕 DAG 前瞻 (前方可达火堆、商店、必经精英)!
        if verb == int(Verb.TRAVEL) and map_nodes is not None and 0 <= srow < len(map_nodes):
            pt_id = int(map_nodes[srow, int(MapNodeCol.POINT_TYPE)])
            pt_name = mpt_cat.entries[pt_id] if (mpt_cat is not None and 0 <= pt_id < len(mpt_cat.entries)) else ""
            r_max, s_max, e_min, e_max = map_node_stats.get(srow, (0, 0, 0, 0))
            act_feats[a_i, 14] = 1.0 if pt_name == "Elite" else (-0.5 if pt_name in ("RestSite", "Shop") else 0.0)
            act_feats[a_i, 16] = min(1.0, float(r_max) / 4.0)  # 该路线整幕可达火堆数
            act_feats[a_i, 17] = min(1.0, float(s_max) / 3.0)  # 该路线整幕可达商店数

            if pt_name == "Elite" or e_min >= 1:
                if act_idx >= 1:
                    elite_risk = (0.75 if pt_name == "Elite" else 0.35 * min(2, e_min))
                    if hp_ratio < 0.72 or severe_curses > 0 or hp_delta_3fl < -0.15:
                        act_feats[a_i, 25] = elite_risk * (1.25 - 0.5 * hp_ratio)
                    else:
                        act_feats[a_i, 25] = 0.30 * elite_risk
                elif act_idx == 0 and hp_ratio >= 0.65 and pt_name == "Elite":
                    act_feats[a_i, 25] = -0.35

            # 身负诅咒 / 高金币 / 幕末缺药水 -> 偏好前方有商店的路线
            needs_shop = (severe_curses + mild_curses > 0) or (gold >= 165.0) or (is_pre_boss_zone and n_owned_potions < pot_slots and gold >= 75.0)
            if needs_shop and s_max >= 1:
                shop_urg = 1.25 if severe_curses > 0 else (0.85 if mild_curses > 0 else 0.55)
                act_feats[a_i, 26] = min(1.5, shop_urg * (1.0 if pt_name == "Shop" else 0.65 * min(2, s_max)))

            # 残血或近 3 层持续流血 -> 偏好前方多火堆且少必经精英的恢复路线
            needs_rest = (hp_ratio < 0.62) or (hp_delta_3fl < -0.18) or (recent_loss_ema > 0.35)
            if needs_rest and r_max >= 1:
                rest_urg = min(1.5, (1.0 - hp_ratio) + max(0.0, -hp_delta_3fl))
                act_feats[a_i, 27] = min(1.5, rest_urg * (1.0 if pt_name == "RestSite" else 0.5 * min(3, r_max)))

        if trow >= 0 and stbl == int(Table.CARDS) and creatures is not None and 0 <= trow < len(creatures):
            thp = float(max(1, int(creatures[trow, int(CreatureCol.HP)])))
            act_feats[a_i, 14] = float(1.0 / (1.0 + thp / 40.0))

    snapshot = np.array([hp_ratio, min(1.5, true_deck_count / 30.0), gold_norm, float(base_pwin)], dtype=np.float32)
    is_macro = kind in (
        int(Kind.MAP),
        int(Kind.CARD_REWARD),
        int(Kind.SHOP),
        int(Kind.REST),
        int(Kind.EVENT),
        int(Kind.REWARD),
        int(Kind.TREASURE),
        int(Kind.BUNDLE),
    ) or is_deck_removal_select

    step_facts = {
        "character": char_key,
        "total_floor": total_floor,
        "act_idx": act_idx,
        "act_floor": act_floor,
        "hp_ratio": hp_ratio,
        "hp_delta_3fl": hp_delta_3fl,
        "elites_won": elites_won,
        "bosses_won": bosses_won,
        "severe_curses": severe_curses,
        "mild_curses": mild_curses,
        "clumsy_curses": clumsy_curses,
        "n_potions": n_owned_potions,
        "deck_count": true_deck_count,
        "k_eff": k_eff,
        "is_boss_room": is_boss_room,
        "is_lethal_crisis": is_lethal_crisis,
    }
    return macro_ctx, micro_evt, act_feats, snapshot, is_macro, step_facts


def compute_v23_trajectory_returns(
    steps: Sequence[dict[str, Any]],
    won: bool,
    cfg: V23RewardShapingConfig = V23RewardShapingConfig(),
) -> tuple[np.ndarray, np.ndarray]:
    t_len = len(steps)
    if t_len == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    rewards = np.zeros(t_len, dtype=np.float32)
    dup_slot = 23 if steps[0]["af"].shape[-1] >= 28 else 21
    for t in range(t_len):
        f_cur = steps[t]["facts"]
        phi_hp_cur = cfg.hp_coef * float(f_cur["hp_ratio"])
        phi_curse_cur = compute_curse_potential(
            int(f_cur["severe_curses"]), int(f_cur["mild_curses"]), int(f_cur["clumsy_curses"]), int(f_cur["act_floor"]), cfg
        )
        phi_pot_cur = compute_potion_potential(
            int(f_cur["n_potions"]), int(f_cur["act_floor"]), int(f_cur["total_floor"]), cfg
        )

        r_step = 0.0
        if t + 1 < t_len:
            f_nxt = steps[t + 1]["facts"]
            d_floor = max(0, int(f_nxt["total_floor"]) - int(f_cur["total_floor"]))
            r_step += cfg.floor_step * float(min(3, d_floor))

            d_el = max(0, int(f_nxt["elites_won"]) - int(f_cur["elites_won"]))
            if d_el > 0:
                el_bonus = cfg.act1_elite_bonus if int(f_cur["act_idx"]) == 0 else cfg.act23_elite_bonus
                r_step += el_bonus * float(d_el)

            d_bs = max(0, int(f_nxt["bosses_won"]) - int(f_cur["bosses_won"]))
            r_step += cfg.boss_kill_bonus * float(d_bs)

            phi_hp_nxt = cfg.hp_coef * float(f_nxt["hp_ratio"])
            r_step += cfg.gamma * phi_hp_nxt - phi_hp_cur

            phi_curse_nxt = compute_curse_potential(
                int(f_nxt["severe_curses"]), int(f_nxt["mild_curses"]), int(f_nxt["clumsy_curses"]), int(f_nxt["act_floor"]), cfg
            )
            r_step += cfg.gamma * phi_curse_nxt - phi_curse_cur

            phi_pot_nxt = compute_potion_potential(
                int(f_nxt["n_potions"]), int(f_nxt["act_floor"]), int(f_nxt["total_floor"]), cfg
            )
            d_pot_term = cfg.gamma * phi_pot_nxt - phi_pot_cur
            if d_pot_term < 0 and (bool(f_cur["is_boss_room"]) or bool(f_cur["is_lethal_crisis"])):
                d_pot_term = 0.0
            r_step += d_pot_term

            d_cards = int(f_nxt["deck_count"]) - int(f_cur["deck_count"])
            over_cur = max(0, int(f_cur["deck_count"]) - int(f_cur["k_eff"]))
            over_nxt = max(0, int(f_nxt["deck_count"]) - int(f_nxt["k_eff"]))
            if d_cards > 0 and over_nxt > over_cur:
                r_step -= cfg.bloat_quad_coef * float(over_nxt * over_nxt - over_cur * over_cur)

            af_taken = steps[t]["af"][int(steps[t]["act"])]
            if float(af_taken[dup_slot]) > 0.55 and d_cards > 0:
                r_step -= cfg.duplicate_3plus_penalty * min(1.2, float(af_taken[dup_slot]) - 0.4)
        else:
            if won:
                final_d = int(f_cur["deck_count"])
                n_under = min(cfg.small_deck_max_n, max(0, cfg.small_deck_win_bound - final_d))
                small_win_bonus = cfg.small_deck_quad_coef * float(n_under * n_under)
                r_step += cfg.win_reward + small_win_bonus
            else:
                r_step += cfg.death_penalty

        rewards[t] = float(r_step)

    returns = np.zeros(t_len, dtype=np.float32)
    running_ret = 0.0
    for t in range(t_len - 1, -1, -1):
        running_ret = float(rewards[t]) + cfg.gamma * running_ret
        returns[t] = running_ret

    advantages = np.zeros(t_len, dtype=np.float32)
    for t in range(t_len):
        p0 = float(steps[t]["pwin"])
        baseline_v = p0 * cfg.win_reward + (1.0 - p0) * cfg.death_penalty
        advantages[t] = returns[t] - baseline_v

    return rewards, advantages


def configure_trunk_top_unfreeze(net: nn.Module, top_k_blocks: int = 2) -> list[nn.Parameter]:
    """冻结 SpireNet 底层词表与早期 Transformer 层, 仅微解冻顶层 top_k_blocks + 输出归一化与策略/辅助头."""
    for p in net.parameters():
        p.requires_grad_(False)
    if top_k_blocks <= 0:
        return []

    trainable: list[nn.Parameter] = []
    blocks = getattr(net, "blocks", None)
    if blocks is not None and len(blocks) > 0:
        k = min(int(top_k_blocks), len(blocks))
        for blk in list(blocks)[-k:]:
            for p in blk.parameters():
                p.requires_grad_(True)
                trainable.append(p)

    for head_attr in ("out_norm", "act_refs", "act_ctx", "act_score", "aux_head", "value_head", "val_dist"):
        mod = getattr(net, head_attr, None)
        if isinstance(mod, nn.Module):
            for p in mod.parameters():
                p.requires_grad_(True)
                trainable.append(p)
    return trainable


def snapshot_trainable_trunk_state(net: nn.Module) -> dict[str, torch.Tensor]:
    """仅保存 SpireNet 中可训练顶层参数的轻量级副本 (~12-18 MB), 用于 EMA 平滑与检查点落盘."""
    return {
        name: param.detach().clone()
        for name, param in net.named_parameters()
        if param.requires_grad
    }


def load_partial_trunk_state(net: nn.Module, partial_state: Mapping[str, torch.Tensor]) -> None:
    if not partial_state:
        return
    param_map = dict(net.named_parameters())
    with torch.no_grad():
        for name, val in partial_state.items():
            if name in param_map:
                param_map[name].copy_(val.to(device=param_map[name].device, dtype=param_map[name].dtype))


def clone_owned_sample(s: Any) -> Any:
    """复制轻量级独立 Sample (~3KB), 不持有整块 EncodedBatch 缓冲区引用."""
    cls = type(s)
    return cls(
        s.types.copy(),
        s.raw.copy(),
        s.rel.copy(),
        s.edges.copy(),
        s.cond.copy(),
        s.counts,
        s.history.copy(),
        None if getattr(s, "ban_cards", None) is None else s.ban_cards.copy(),
    )


def train_trunk_top_and_exit_step(
    loaded_model: Any,
    teacher_net: nn.Module,
    adapter: V23MacroShapedAdapter,
    trunk_optimizer: torch.optim.Optimizer,
    trajectories: Sequence[dict[str, Any]],
    exit_samples: Sequence[dict[str, Any]],
    cfg: V23RewardShapingConfig,
    *,
    action_alpha: float = 1.0,
    max_ppo_frames: int = 128,
    max_exit_frames: int = 64,
    batch_to_fn: Any = None,
) -> dict[str, float]:
    """在 H100 上对 SpireNet 解冻顶层 + V23MacroShapedAdapter 执行端到端 bf16 联合微调与在线 Boss-CVaR ExIt 搜索蒸馏."""
    device = loaded_model.device
    net = loaded_model.net
    tok = loaded_model.tok

    ppo_pool: list[tuple[dict[str, Any], float, float]] = []
    for tr in trajectories:
        steps = tr.get("steps", [])
        if len(steps) < 2:
            continue
        won = bool(tr["win"])
        _, advs = compute_v23_trajectory_returns(steps, won, cfg)
        if tr.get("is_rescued_hard_seed") and won:
            advs = np.maximum(advs, 0.15) * 1.5
        for st, adv_v in zip(steps, advs):
            if st.get("sample") is not None and st.get("hm") is not None:
                ppo_pool.append((st, float(adv_v), 1.0 if won else 0.0))

    exit_pool = [ex for ex in exit_samples if ex.get("sample") is not None and ex.get("hm") is not None]
    if not ppo_pool and not exit_pool:
        return {"trunk_loss": 0.0, "exit_ce": 0.0, "trunk_kl": 0.0}

    rng = np.random.default_rng(20261215 + len(ppo_pool) + len(exit_pool))
    chosen_ppo: list[tuple[dict[str, Any], float, float]] = []
    if ppo_pool:
        adv_arr_all = np.array([x[1] for x in ppo_pool], dtype=np.float32)
        a_mean = float(np.mean(adv_arr_all))
        a_std = max(1e-4, float(np.std(adv_arr_all)))
        # 优先采样宏观决策步与高绝对优势关键帧
        weights = np.array(
            [(2.2 if x[0].get("is_mac") else 1.0) * (0.5 + min(2.5, abs(x[1] - a_mean) / a_std)) for x in ppo_pool],
            dtype=np.float64,
        )
        weights /= max(1e-8, weights.sum())
        k_ppo = min(len(ppo_pool), max_ppo_frames)
        idxs = rng.choice(len(ppo_pool), size=k_ppo, replace=False, p=weights)
        chosen_ppo = [
            (ppo_pool[int(i)][0], float(np.clip((ppo_pool[int(i)][1] - a_mean) / a_std, -3.0, 3.0)), ppo_pool[int(i)][2])
            for i in idxs
        ]

    chosen_exit: list[dict[str, Any]] = []
    if exit_pool:
        k_ex = min(len(exit_pool), max_exit_frames)
        ex_idxs = rng.choice(len(exit_pool), size=k_ex, replace=False)
        chosen_exit = [exit_pool[int(i)] for i in ex_idxs]

    all_samples = [x[0]["sample"] for x in chosen_ppo] + [ex["sample"] for ex in chosen_exit]
    n_ppo = len(chosen_ppo)
    n_tot = len(all_samples)
    if n_tot == 0:
        return {"trunk_loss": 0.0, "exit_ce": 0.0, "trunk_kl": 0.0}

    collated = tok.collate(all_samples)
    if batch_to_fn is not None:
        dev_batch = batch_to_fn(collated, device, non_blocking=(device.type == "cuda"))
    else:
        dev_batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in collated.items()}

    use_bf16 = device.type == "cuda"
    net.train()
    adapter.train()
    trunk_optimizer.zero_grad()

    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        t_out, _, _ = teacher_net._forward(dev_batch)
        t_logits_full = t_out["logits"].float()

    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16):
        s_out, s_htok, _ = net._forward(dev_batch)
        s_logits_full = s_out["logits"].float()
        s_pwin_lg = s_out["pwin_logit"].float()
        s_g = s_htok[:, 0, :].float()

    max_a = int(s_logits_full.shape[1])
    mac_np = np.zeros((n_tot, adapter.macro_dim), dtype=np.float32)
    mic_np = np.zeros((n_tot, adapter.micro_dim), dtype=np.float32)
    af_np = np.zeros((n_tot, max_a, adapter.act_feat_dim), dtype=np.float32)
    hm_np = np.zeros((n_tot, adapter.d_macro), dtype=np.float32)
    hc_np = np.zeros((n_tot, adapter.d_micro), dtype=np.float32)
    ismac_np = np.zeros((n_tot,), dtype=bool)

    recs_meta = [x[0] for x in chosen_ppo] + chosen_exit
    for i, rec in enumerate(recs_meta):
        mac_v = rec["mac"]
        mac_np[i, : min(adapter.macro_dim, len(mac_v))] = mac_v[: adapter.macro_dim]
        mic_np[i] = rec["mic"]
        af_v = rec["af"]
        na_i = min(max_a, af_v.shape[0])
        if af_v.shape[1] == adapter.act_feat_dim:
            af_np[i, :na_i] = af_v[:na_i]
        else:
            af_np[i, :na_i, : min(adapter.act_feat_dim, af_v.shape[1])] = af_v[:na_i, : adapter.act_feat_dim]
        hm_np[i] = rec["hm"]
        hc_np[i] = rec["hc"]
        ismac_np[i] = bool(rec.get("is_mac", False))

    a_mask = torch.isfinite(s_logits_full) & (s_logits_full > -1e8)
    empty_r = ~a_mask.any(dim=-1)
    safe_mask = a_mask.clone()
    if bool(empty_r.any()):
        safe_mask[empty_r, 0] = True

    d_lg, d_val, _, _, _ = adapter(
        s_g,
        torch.from_numpy(mac_np).to(device),
        torch.from_numpy(mic_np).to(device),
        torch.from_numpy(af_np).to(device),
        safe_mask,
        torch.from_numpy(hm_np).to(device),
        torch.from_numpy(hc_np).to(device),
        update_macro_clock=torch.from_numpy(ismac_np).to(device),
    )

    safe_t_lg = torch.where(safe_mask, torch.clamp(torch.nan_to_num(t_logits_full, nan=-1e4, neginf=-1e4, posinf=50.0), -50.0, 50.0), torch.full_like(t_logits_full, -1e4))
    safe_s_lg = torch.where(safe_mask, torch.clamp(torch.nan_to_num(s_logits_full, nan=-1e4, neginf=-1e4, posinf=50.0), -50.0, 50.0), torch.full_like(s_logits_full, -1e4))
    comb_lg = torch.where(safe_mask, safe_s_lg + float(action_alpha) * d_lg, torch.full_like(safe_s_lg, -1e4))

    t_probs = F.softmax(safe_t_lg, dim=-1)
    t_logp = F.log_softmax(safe_t_lg, dim=-1)
    c_probs = F.softmax(comb_lg, dim=-1)
    c_logp = F.log_softmax(comb_lg, dim=-1)

    kl_all = (t_probs * (t_logp - c_logp)).sum(dim=-1)
    ent_all = -(c_probs * c_logp).sum(dim=-1)
    ismac_t = torch.from_numpy(ismac_np).to(device)
    ent_coef_vec = torch.where(
        ismac_t,
        torch.full_like(ent_all, cfg.macro_ent_coef),
        torch.full_like(ent_all, cfg.combat_ent_coef),
    )

    total_loss = cfg.kl_coef * kl_all.mean()
    ppo_val_term = 0.0
    if n_ppo > 0:
        acts_p = torch.tensor([min(max_a - 1, max(0, int(x[0]["act"]))) for x in chosen_ppo], dtype=torch.long, device=device)
        advs_p = torch.tensor([x[1] for x in chosen_ppo], dtype=torch.float32, device=device)
        wons_p = torch.tensor([x[2] for x in chosen_ppo], dtype=torch.float32, device=device)
        old_lp_p = torch.tensor([float(np.clip(x[0].get("behav_logp", -1.0), -30.0, 0.0)) for x in chosen_ppo], dtype=torch.float32, device=device)

        chosen_lp = c_logp[:n_ppo].gather(1, acts_p.unsqueeze(1)).squeeze(1)
        ratio = torch.exp(torch.clamp(chosen_lp - old_lp_p, -5.0, 5.0))
        surr1 = ratio * advs_p
        surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * advs_p
        mac_b = torch.where(ismac_t[:n_ppo], torch.full_like(advs_p, 1.45), torch.ones_like(advs_p))
        n_leg = a_mask[:n_ppo].sum(dim=-1)
        pi_p = torch.where(n_leg >= 2, -torch.minimum(surr1, surr2) * mac_b - ent_coef_vec[:n_ppo] * ent_all[:n_ppo], torch.zeros_like(advs_p))
        vf_p = F.binary_cross_entropy_with_logits(s_pwin_lg[:n_ppo] + d_val[:n_ppo], wons_p)
        l_p = pi_p.mean() + cfg.vf_coef * vf_p
        total_loss = total_loss + l_p
        ppo_val_term = float(l_p.detach().item())

    exit_ce_val = 0.0
    if chosen_exit:
        tgt_p_np = np.zeros((len(chosen_exit), max_a), dtype=np.float32)
        for j, ex in enumerate(chosen_exit):
            tp = ex["target_probs"]
            na_e = min(max_a, len(tp))
            tgt_p_np[j, :na_e] = tp[:na_e]
            row_s = float(tgt_p_np[j].sum())
            if row_s > 1e-6:
                tgt_p_np[j] /= row_s
            else:
                ba = min(max_a - 1, max(0, int(ex["best_act"])))
                tgt_p_np[j, ba] = 1.0
        tgt_p_t = torch.from_numpy(tgt_p_np).to(device)
        ex_logp = c_logp[n_ppo:]
        ce_ex = -(tgt_p_t * ex_logp).sum(dim=-1).mean()
        total_loss = total_loss + cfg.exit_distill_coef * ce_ex
        exit_ce_val = float(ce_ex.detach().item())

    if torch.isfinite(total_loss):
        total_loss.backward()
        trainable_params = [p for group in trunk_optimizer.param_groups for p in group["params"] if p.grad is not None]
        gn = nn.utils.clip_grad_norm_(trainable_params, 0.65) if trainable_params else torch.tensor(0.0)
        if torch.isfinite(gn):
            trunk_optimizer.step()
        else:
            trunk_optimizer.zero_grad()
    else:
        trunk_optimizer.zero_grad()

    net.eval()
    adapter.eval()
    return {
        "trunk_loss": round(float(total_loss.detach().item()) if torch.isfinite(total_loss) else 0.0, 5),
        "trunk_ppo_val": round(ppo_val_term, 5),
        "exit_ce": round(exit_ce_val, 5),
        "trunk_kl": round(float(kl_all.detach().mean().item()), 6),
    }


def train_v23_adapter_batched(
    adapter: V23MacroShapedAdapter,
    trajectories: list[dict[str, Any]],
    device: torch.device,
    cfg: V23RewardShapingConfig = V23RewardShapingConfig(),
    *,
    epochs: int = 6,
    lr: float = 2.0e-4,
    batch_trajs: int = 24,
    optimizer: torch.optim.Optimizer | None = None,
    action_alpha: float = 1.0,
    exit_samples: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """GPU 批量序列展开 MaskablePPO + 分场景高构筑探索熵 (不退火) + 在线 Boss-CVaR ExIt 搜索蒸馏训练器."""
    valid_trajs = [tr for tr in trajectories if len(tr.get("steps", [])) >= 2]
    if not valid_trajs:
        return {"pi_loss": 0.0, "vf_bce": 0.0, "future_mse": 0.0, "mean_kl_to_teacher": 0.0, "exit_ce": 0.0}

    prepared: list[dict[str, Any]] = []
    all_advs_list: list[np.ndarray] = []
    for tr in valid_trajs:
        steps = tr["steps"]
        won = bool(tr["win"])
        rews, advs = compute_v23_trajectory_returns(steps, won, cfg)
        if tr.get("is_rescued_hard_seed") and won:
            advs = np.maximum(advs, 0.15) * 1.5
        all_advs_list.append(advs)
        prepared.append({"steps": steps, "won": 1.0 if won else 0.0, "advs": advs, "rews": rews})

    cat_adv = np.concatenate(all_advs_list, axis=0)
    adv_mean = float(np.mean(cat_adv))
    adv_std = max(1e-4, float(np.std(cat_adv)))
    for item in prepared:
        item["norm_advs"] = np.clip((item["advs"] - adv_mean) / adv_std, -3.5, 3.5).astype(np.float32)

    adapter.train()
    opt = optimizer if optimizer is not None else torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(20261211 + len(prepared))

    last_pi, last_vf, last_fut, last_kl, last_exit = 0.0, 0.0, 0.0, 0.0, 0.0
    for _ep in range(epochs):
        perm = rng.permutation(len(prepared))
        ep_pi, ep_vf, ep_fut, ep_kl, ep_steps = 0.0, 0.0, 0.0, 0.0, 0

        for start in range(0, len(perm), batch_trajs):
            b_idx = perm[start : start + batch_trajs]
            batch = [prepared[int(i)] for i in b_idx]
            bsz = len(batch)
            t_max = max(len(x["steps"]) for x in batch)
            max_a = max(max(len(s["base_lg"]) for s in x["steps"]) for x in batch)

            g_arr = np.zeros((bsz, t_max, adapter.d_model), dtype=np.float32)
            mac_arr = np.zeros((bsz, t_max, adapter.macro_dim), dtype=np.float32)
            mic_arr = np.zeros((bsz, t_max, adapter.micro_dim), dtype=np.float32)
            af_arr = np.zeros((bsz, t_max, max_a, adapter.act_feat_dim), dtype=np.float32)
            lg_arr = np.full((bsz, t_max, max_a), -1e4, dtype=np.float32)
            mask_arr = np.zeros((bsz, t_max, max_a), dtype=bool)
            act_arr = np.zeros((bsz, t_max), dtype=np.int64)
            ismac_arr = np.zeros((bsz, t_max), dtype=bool)
            valid_arr = np.zeros((bsz, t_max), dtype=bool)
            adv_arr = np.zeros((bsz, t_max), dtype=np.float32)
            old_lp_arr = np.zeros((bsz, t_max), dtype=np.float32)
            has_old_lp_arr = np.zeros((bsz, t_max), dtype=bool)
            pwin_arr = np.zeros((bsz, t_max), dtype=np.float32)
            won_arr = np.zeros((bsz,), dtype=np.float32)
            fut_tgt_arr = np.zeros((bsz, t_max, 4), dtype=np.float32)

            for bi, item in enumerate(batch):
                st_list = item["steps"]
                tl = len(st_list)
                won_arr[bi] = item["won"]
                adv_arr[bi, :tl] = item["norm_advs"]
                for ti, st in enumerate(st_list):
                    na = len(st["base_lg"])
                    g_arr[bi, ti] = np.nan_to_num(st["g"].astype(np.float32), nan=0.0, posinf=50.0, neginf=-50.0)
                    mac_v = np.nan_to_num(st["mac"], nan=0.0, posinf=50.0, neginf=-50.0)
                    mac_arr[bi, ti, : min(adapter.macro_dim, len(mac_v))] = mac_v[: adapter.macro_dim]
                    mic_arr[bi, ti] = np.nan_to_num(st["mic"], nan=0.0, posinf=50.0, neginf=-50.0)
                    af_v = np.nan_to_num(st["af"].astype(np.float32), nan=0.0, posinf=20.0, neginf=-20.0)
                    if af_v.shape[1] == adapter.act_feat_dim:
                        af_arr[bi, ti, :na] = af_v
                    elif af_v.shape[1] == 24 and adapter.act_feat_dim == 28:
                        af_arr[bi, ti, :na, :16] = af_v[:, :16]
                        af_arr[bi, ti, :na, 18:26] = af_v[:, 16:24]
                    else:
                        af_arr[bi, ti, :na, : min(adapter.act_feat_dim, af_v.shape[1])] = af_v[:, : adapter.act_feat_dim]

                    raw_lg = st["base_lg"]
                    fin_m = np.isfinite(raw_lg)
                    mask_arr[bi, ti, :na] = fin_m
                    lg_arr[bi, ti, :na] = np.where(fin_m, np.clip(np.nan_to_num(raw_lg, nan=-1e4, posinf=50.0, neginf=-1e4), -50.0, 50.0), -1e4)
                    act_arr[bi, ti] = min(max(0, int(st["act"])), max(0, na - 1))
                    ismac_arr[bi, ti] = bool(st["is_mac"])
                    valid_arr[bi, ti] = True
                    pwin_arr[bi, ti] = float(np.clip(np.nan_to_num(float(st["pwin"]), nan=0.5), 1e-4, 1.0 - 1e-4))
                    if "behav_logp" in st and np.isfinite(float(st["behav_logp"])):
                        old_lp_arr[bi, ti] = float(np.clip(float(st["behav_logp"]), -30.0, 0.0))
                        has_old_lp_arr[bi, ti] = True
                    nxt_snap = st_list[min(tl - 1, ti + 1)]["snap"]
                    fut_tgt_arr[bi, ti, :3] = nxt_snap[:3]
                    fut_tgt_arr[bi, ti, 3] = item["won"]

            g_t = torch.from_numpy(g_arr).to(device)
            mac_t = torch.from_numpy(mac_arr).to(device)
            mic_t = torch.from_numpy(mic_arr).to(device)
            af_t = torch.from_numpy(af_arr).to(device)
            lg_t = torch.from_numpy(lg_arr).to(device)
            mask_all_t = torch.from_numpy(mask_arr).to(device)
            act_t = torch.from_numpy(act_arr).to(device)
            ismac_t = torch.from_numpy(ismac_arr).to(device)
            valid_t = torch.from_numpy(valid_arr).to(device)
            adv_t = torch.from_numpy(adv_arr).to(device)
            old_lp_t = torch.from_numpy(old_lp_arr).to(device)
            has_old_lp_t = torch.from_numpy(has_old_lp_arr).to(device)
            pwin_t = torch.from_numpy(pwin_arr).to(device)
            won_t = torch.from_numpy(won_arr).to(device)
            fut_tgt_t = torch.from_numpy(fut_tgt_arr).to(device)

            opt.zero_grad()
            hm, hc = adapter.init_memories(bsz, device)
            step_losses: list[torch.Tensor] = []

            for ti in range(t_max):
                v_mask = valid_t[:, ti]
                if not bool(v_mask.any()):
                    break
                a_mask = mask_all_t[:, ti]
                empty_row = ~a_mask.any(dim=-1)
                safe_a_mask = a_mask.clone()
                if bool(empty_row.any()):
                    safe_a_mask[empty_row, 0] = True

                d_lg, d_val, p_fut, nhm, nhc = adapter(
                    g_t[:, ti],
                    mac_t[:, ti],
                    mic_t[:, ti],
                    af_t[:, ti],
                    safe_a_mask,
                    hm,
                    hc,
                    update_macro_clock=ismac_t[:, ti],
                )
                hm = torch.where(v_mask.unsqueeze(-1), nhm, hm)
                hc = torch.where(v_mask.unsqueeze(-1), nhc, hc)

                safe_base_lg = torch.where(safe_a_mask, lg_t[:, ti], torch.full_like(lg_t[:, ti], -1e4))
                comb_lg = torch.where(
                    safe_a_mask, safe_base_lg + float(action_alpha) * d_lg, torch.full_like(safe_base_lg, -1e4)
                )

                base_probs = F.softmax(safe_base_lg, dim=-1)
                base_logp = F.log_softmax(safe_base_lg, dim=-1)
                new_probs = F.softmax(comb_lg, dim=-1)
                new_logp = F.log_softmax(comb_lg, dim=-1)

                kl_vec = (base_probs * (base_logp - new_logp)).sum(dim=-1)
                ent_vec = -(new_probs * new_logp).sum(dim=-1)
                chosen_logp = new_logp.gather(1, act_t[:, ti].unsqueeze(1)).squeeze(1)

                adv_cur = adv_t[:, ti]
                mac_boost = torch.where(ismac_t[:, ti], torch.full_like(adv_cur, 1.45), torch.ones_like(adv_cur))
                # 分场景探索熵: 宏观构筑步全程保持高熵 macro_ent_coef (0.018 不退火!), 战斗出牌步保持稳健低熵 combat_ent_coef (0.004)
                ent_coef_vec = torch.where(
                    ismac_t[:, ti],
                    torch.full_like(ent_vec, cfg.macro_ent_coef),
                    torch.full_like(ent_vec, cfg.combat_ent_coef),
                )
                n_legal = a_mask.sum(dim=-1)

                ratio = torch.exp(torch.clamp(chosen_logp - old_lp_t[:, ti], -6.0, 6.0))
                surr1 = ratio * adv_cur
                surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_cur
                ppo_pi = -torch.minimum(surr1, surr2)

                pos_w = torch.clamp(torch.exp(torch.clamp(adv_cur, 0.0, 1.5) * 0.9) - 0.85, 0.0, 2.5)
                neg_w = torch.clamp((-adv_cur) * 0.5, 0.0, 0.8)
                awac_pi = torch.where(adv_cur >= 0, -pos_w * chosen_logp, neg_w * chosen_logp)

                raw_pi = torch.where(has_old_lp_t[:, ti], ppo_pi, awac_pi)
                pi_vec = torch.where(n_legal >= 2, raw_pi * mac_boost - ent_coef_vec * ent_vec, torch.zeros_like(raw_pi))

                p0_clamped = torch.clamp(pwin_t[:, ti], 1e-4, 1.0 - 1e-4)
                base_v_lg = torch.log(p0_clamped / (1.0 - p0_clamped))
                vf_vec = F.binary_cross_entropy_with_logits(base_v_lg + d_val, won_t, reduction="none")
                fut_vec = F.mse_loss(p_fut, fut_tgt_t[:, ti], reduction="none").mean(dim=-1)

                tot_vec = pi_vec + cfg.kl_coef * kl_vec + cfg.vf_coef * vf_vec + cfg.fut_coef * fut_vec
                step_losses.append(tot_vec[v_mask].mean())

                with torch.no_grad():
                    n_v = int(v_mask.sum().item())
                    ep_pi += float(pi_vec[v_mask].sum().item())
                    ep_vf += float(vf_vec[v_mask].sum().item())
                    ep_fut += float(fut_vec[v_mask].sum().item())
                    ep_kl += float(kl_vec[v_mask].sum().item())
                    ep_steps += n_v

            if step_losses:
                loss_b = torch.stack(step_losses).mean()
                # 若存在在线 Boss-CVaR 搜索蒸馏缓冲样本, 在每个 Adapter 更新步同步蒸馏进残差头!
                if exit_samples:
                    ex_sub = [
                        exit_samples[int(j)]
                        for j in rng.choice(len(exit_samples), size=min(len(exit_samples), 48), replace=False)
                    ]
                    ex_b = len(ex_sub)
                    ex_max_a = max(len(ex["base_lg"]) for ex in ex_sub)
                    ex_g = np.zeros((ex_b, adapter.d_model), dtype=np.float32)
                    ex_mac = np.zeros((ex_b, adapter.macro_dim), dtype=np.float32)
                    ex_mic = np.zeros((ex_b, adapter.micro_dim), dtype=np.float32)
                    ex_af = np.zeros((ex_b, ex_max_a, adapter.act_feat_dim), dtype=np.float32)
                    ex_lg = np.full((ex_b, ex_max_a), -1e4, dtype=np.float32)
                    ex_mask = np.zeros((ex_b, ex_max_a), dtype=bool)
                    ex_hm = np.zeros((ex_b, adapter.d_macro), dtype=np.float32)
                    ex_hc = np.zeros((ex_b, adapter.d_micro), dtype=np.float32)
                    ex_tgt = np.zeros((ex_b, ex_max_a), dtype=np.float32)
                    for ei, ex in enumerate(ex_sub):
                        na_e = len(ex["base_lg"])
                        ex_g[ei] = np.nan_to_num(ex["g"], nan=0.0, posinf=50.0, neginf=-50.0)
                        ex_mac[ei, : min(adapter.macro_dim, len(ex["mac"]))] = ex["mac"][: adapter.macro_dim]
                        ex_mic[ei] = ex["mic"]
                        ex_af[ei, :na_e, : min(adapter.act_feat_dim, ex["af"].shape[1])] = ex["af"][:, : adapter.act_feat_dim]
                        rlg = ex["base_lg"]
                        fm = np.isfinite(rlg)
                        ex_mask[ei, :na_e] = fm
                        ex_lg[ei, :na_e] = np.where(fm, np.clip(np.nan_to_num(rlg, nan=-1e4, neginf=-1e4, posinf=50.0), -50.0, 50.0), -1e4)
                        ex_hm[ei] = ex["hm"]
                        ex_hc[ei] = ex["hc"]
                        tp = ex["target_probs"]
                        ex_tgt[ei, : min(ex_max_a, len(tp))] = tp[:ex_max_a]
                        rs = float(ex_tgt[ei].sum())
                        if rs > 1e-6:
                            ex_tgt[ei] /= rs
                        else:
                            ex_tgt[ei, min(ex_max_a - 1, max(0, int(ex["best_act"])))] = 1.0

                    ex_mask_t = torch.from_numpy(ex_mask).to(device)
                    emp_e = ~ex_mask_t.any(dim=-1)
                    if bool(emp_e.any()):
                        ex_mask_t[emp_e, 0] = True
                    ex_dlg, _, _, _, _ = adapter(
                        torch.from_numpy(ex_g).to(device),
                        torch.from_numpy(ex_mac).to(device),
                        torch.from_numpy(ex_mic).to(device),
                        torch.from_numpy(ex_af).to(device),
                        ex_mask_t,
                        torch.from_numpy(ex_hm).to(device),
                        torch.from_numpy(ex_hc).to(device),
                        update_macro_clock=False,
                    )
                    ex_comb = torch.where(
                        ex_mask_t,
                        torch.from_numpy(ex_lg).to(device) + float(action_alpha) * ex_dlg,
                        torch.full_like(ex_dlg, -1e4),
                    )
                    ex_logp = F.log_softmax(ex_comb, dim=-1)
                    ex_ce = -(torch.from_numpy(ex_tgt).to(device) * ex_logp).sum(dim=-1).mean()
                    loss_b = loss_b + cfg.exit_distill_coef * ex_ce
                    last_exit = float(ex_ce.detach().item())

                if torch.isfinite(loss_b):
                    loss_b.backward()
                    grad_norm = nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
                    if torch.isfinite(grad_norm):
                        opt.step()
                    else:
                        opt.zero_grad()
                else:
                    opt.zero_grad()

        denom = max(1, ep_steps)
        last_pi = ep_pi / denom
        last_vf = ep_vf / denom
        last_fut = ep_fut / denom
        last_kl = ep_kl / denom

    adapter.eval()
    return {
        "pi_loss": round(last_pi, 5),
        "vf_bce": round(last_vf, 5),
        "future_mse": round(last_fut, 5),
        "mean_kl_to_teacher": round(last_kl, 6),
        "exit_ce": round(last_exit, 5),
        "learned_causal_weights": {
            name: round(float(adapter.causal_linear.weight[0, idx].item()), 4)
            for idx, name in enumerate(CAUSAL_FEATURE_NAMES[: adapter.causal_dim])
        },
    }
