"""五角色专职路由底座 + 顶层跨座位 Co-op Router MoE + 模块 A/B 团队塑形与 51-Bin HL-Gauss 联合 PPO 引擎.

核心架构特性:
  1. 座位置换等变 (Seat-Permutation Equivariant): 跨座位 Transformer 不注入固定座位号位置编码, 交换 0~3 号位输出严格对称;
  2. 人数残差专家 (Seat-Count MoE Experts): 针对 2P / 3P / 4P 挂载独立残差专家 (1P 物理旁路输出 0.0, 单人胜率 100% 零退化);
  3. 联合战斗先后手路由 (Seat Router Head) + 跨队友动作指针残差头 (Co-op Action Pointer Residual):
       l_joint(a) = l_specialist[c(s_a)](a) + g_router * I[multi_acting] * log P_router(s_a) + alpha * Delta_coop(a)
     Step-0 严格全零残差初始化, 无缝承接 5 个官方满级单人专家权重, 并支持后续单人 V2.3+ 毕业权重热插拔;
  4. HL-Gauss 51-Bin 分布式团队价值头 ([-0.5, 2.5]): 累计负向塑形势能加 -0.28 tanh 平滑软底, 彻底杜绝价值截断;
  5. 精确追踪三大核心在线/验收指标: 团队通关率 (Team Win Rate)、宝箱零撞车率 (Treasure Zero-Collision Rate)、路线一致率 (Route Consensus Rate).
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from training_project.v2_trainer.v23_macro_shaped_adapter import (
    BOSS_INDEX_MAP,
    CLASS_DRAW_ENGINES,
    CLASS_SCALING_ENGINES,
    CLASS_STACKABLE_CORE,
    STS2_MILD_CURSES,
    STS2_SEVERE_CURSES,
    EpisodeTrendTracker,
    V23RewardShapingConfig,
    compute_map_dag_lookahead,
)

ALL_5_CHARS: tuple[str, ...] = ("DEFECT", "IRONCLAD", "SILENT", "REGENT", "NECROBINDER")
CHAR_TO_IDX: Mapping[str, int] = {c: i for i, c in enumerate(ALL_5_CHARS)}

# 多人专属卡与跨队友配合卡集合 (源自 STS2 catalog.json 真实词表)
COOP_ALLY_GUARD_CARDS: frozenset[str] = frozenset(
    {
        "INTERCEPT", "LIFT", "DEMONIC_SHIELD", "RALLY", "COVERING_FIRE",
        "HIBERNATE", "BEACON_OF_HOPE", "TANK", "MIMIC",
    }
)
COOP_FIRST_MOVER_STARTERS: frozenset[str] = frozenset(
    {
        "FLANKING", "KNOCKDOWN", "TAG_TEAM", "BELIEVE_IN_YOU", "ENERGY_SURGE",
        "HUDDLE_UP", "COORDINATE", "CONCOCT", "ENRAPTURE", "ENSEMBLE",
        "ONE_FOR_ALL", "BLAZE", "SIGNAL_BOOST", "CONSTELLATION", "IGNITION",
        "TUTOR", "LARGESSE", "GLIMPSE_BEYOND", "BLADE_SYMPHONY", "PLOT",
        "BASH", "UPPERCUT", "THUNDERCLAP", "SHOCKWAVE", "BEAM_CELL", "TRIP",
    }
)
COOP_MP_SYNERGY_CARDS: frozenset[str] = (
    COOP_ALLY_GUARD_CARDS
    | COOP_FIRST_MOVER_STARTERS
    | frozenset(
        {
            "COMPOST", "FADE", "GANG_UP", "HAMMER_TIME", "IMITATION_LEARNING",
            "LEGION_OF_BONE", "MIDNIGHT", "OUTRAGE", "SELF_DEPRECATE", "SNEAKY",
            "SOULBOUND", "THE_BALL", "UNDERWORLD", "YOGA", "CACOPHONY",
            "FRIENDSHIP", "SHARED_FATE", "STRATAGEM",
        }
    )
)

# 职业专属遗物关键词启发池 (用于宝箱分遗物时识别“是否该让给还没投票的特定职业队友”)
CLASS_FAVORED_RELICS: Mapping[str, frozenset[str]] = {
    "DEFECT": frozenset({"DATA_DISK", "RUNIC_CAPACITOR", "INSERTER", "GOLD_PLATED_CABLES", "NUCLEAR_BATTERY", "SYMBIOTIC_VIRUS", "EMOTION_CHIP"}),
    "IRONCLAD": frozenset({"CHARONS_ASHES", "PAPER_PHROG", "BRIMSTONE", "RED_SKULL", "CHAMPION_BELT", "SELF_FORMING_CLAY", "MAGIC_FLOWER"}),
    "SILENT": frozenset({"TOUGH_BANDAGES", "TINGSHA", "SNECKO_SKULL", "WRIST_BLADE", "PAPER_KRANE", "THE_SPECIMEN", "TWISTED_FUNNEL"}),
    "REGENT": frozenset({"CHILD_OF_THE_STARS", "ICE_CREAM", "ROYAL_SEAL", "CROWN", "STAR_CHART"}),
    "NECROBINDER": frozenset({"BOUND_PHYLACTERY", "PHYLACTERY_UNBOUND", "UNDYING_SIGIL", "FORBIDDEN_GRIMOIRE", "THE_SCYTHE"}),
}

COOP_CAUSAL_FEATURE_NAMES: tuple[str, ...] = (
    "treasure_collision_pick",         # 0: 点击已被队友投过的宝箱遗物 (强负向)
    "treasure_unclaimed_pick",         # 1: 在有人已投票时主动选无人认领的宝箱遗物 (正向)
    "treasure_yield_to_better_ally",   # 2: 把更契合未投票队友流派的遗物让出 (正向)
    "map_follow_team_consensus",       # 3: 跟随队友已投地图节点达成路线共识 (正向)
    "map_split_team_vote",             # 4: 在队友已投票时强行分票撕裂路线 (负向)
    "ally_lethal_rescue_action",       # 5: 队友濒死/致死危机时喂药水/挡刀/MEND救人 (强正向)
    "combo_starter_first_mover",       # 6: 队友尚有能量/攻击牌时先手打易伤/增伤/传能牌 (正向)
    "premature_end_turn_with_combo",   # 7: 手握可用团队配合牌却提前结束回合 (负向)
    "role_complement_card_pick",       # 8: 选牌/商店补齐团队短板 (缺前排拿防/挡刀, 缺输出拿成长)
    "severe_curse_gain",               # 9: 模块A 拿重度诅咒
    "curse_removal",                   # 10: 模块A 删诅咒
    "safe_nonboss_potion_use",         # 11: 模块A Boss前全队安全时乱喝药水
    "deck_bloat_pick",                 # 12: 模块A 超动态软上限继续塞牌
    "act23_wounded_elite_route",       # 13: 模块A 第2/3幕全队残血强闯精英路线
)

SEAT_FEAT_DIM = 48
TEAM_FEAT_DIM = 56
ACT_FEAT_DIM = 40


def _symlog(x: float, scale: float = 1.0) -> float:
    v = float(x) * scale
    return float(math.copysign(math.log1p(abs(v)), v))


def hl_gauss_target_probs(targets: torch.Tensor, edges: torch.Tensor, vmin: float, vmax: float, sigma: float) -> torch.Tensor:
    """计算截断高斯直方图目标分布 (B, K), 严格对齐官方 51-bin HL-Gauss 价值头."""
    y = targets.float().clamp(vmin, vmax).unsqueeze(-1)
    cdf = torch.erf((edges.unsqueeze(0) - y) * (1.0 / (math.sqrt(2.0) * sigma)))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / (cdf[:, -1:] - cdf[:, :1]).clamp_min(1e-12)


@dataclass
class CoopRewardConfig:
    win_reward: float = 1.0
    wipe_penalty: float = -0.25
    floor_step: float = 0.005
    boss_kill_bonus: float = 0.08
    act1_elite_bonus: float = 0.025
    act23_elite_bonus: float = 0.0
    hp_coef: float = 0.025
    vf_coef: float = 0.08
    pwin_coef: float = 0.08
    kl_coef: float = 0.030
    macro_ent_coef: float = 0.012
    combat_ent_coef: float = 0.004
    ppo_clip: float = 0.20
    # 模块 A 个人与团队平均纪律系数
    severe_curse_weight: float = 0.12
    mild_curse_weight: float = 0.045
    pre_boss_potion_weight: float = 0.030
    final_double_boss_potion_weight: float = 0.042
    lethal_hp_ratio_exempt: float = 0.30
    lethal_post_hp_exempt: float = 16.0
    small_deck_k: int = 35
    small_deck_quad_coef: float = 0.006
    small_deck_max_diff: int = 12
    bloat_soft_penalty: float = 0.012
    duplicate_3plus_penalty: float = 0.014
    neg_potential_floor: float = -0.28  # tanh 平滑软下限, 防止越过 HL-Gauss vmin=-0.5
    # 纯通关率导向: 移除人为宝箱防撞车扣分与盲从路线加分 (避免为了防撞车被迫拿负面垃圾遗物!), 仅在真正提升团队通关率时自然协同
    treasure_collision_step_penalty: float = 0.0
    map_consensus_bonus: float = 0.0


class EpisodeCoopTracker:
    """单局多座状态跟踪器: 维护每座位掉血趋势、同层跨座位候选池可见性 (TeamOffersVisible) 与三大验收指标."""

    def __init__(self, n_seats: int = 4) -> None:
        self.n_seats = n_seats
        self.seat_trends: list[EpisodeTrendTracker] = [EpisodeTrendTracker() for _ in range(4)]
        self.current_floor: int = -1
        # 同层各座位已公开的选牌/商店候选摘要: seat -> {"scaling": int, "guard": int, "draw": int, "mp": int}
        self.floor_offer_summary: dict[int, dict[str, int]] = {}
        # 宝箱投票轮跟踪: floor -> {seat: option_idx}
        self.treasure_votes_by_floor: dict[int, dict[int, int]] = {}
        self.treasure_expected_voters: dict[int, int] = {}
        self.treasure_step_collisions: int = 0
        # 地图路线投票轮跟踪 (仅统计可选路线数 >= 2 的真实分岔点): (act, cur_row, cur_col) -> {seat: target_node_row}
        self.map_votes_by_loc: dict[tuple[int, int, int], dict[int, int]] = {}
        self.map_expected_voters: dict[tuple[int, int, int], int] = {}
        # 缓存各座位主牌组构成 (当 DeckInCombat=OFF 时, 战斗帧复用最近一次非战斗帧主牌组快照, 保持势函数 Phi(s) 连续且底座零分布偏移)
        self.cached_deck_counts: list[dict[str, int]] = [{} for _ in range(4)]

    def reset(self, n_seats: int) -> None:
        self.n_seats = int(n_seats)
        for tr in self.seat_trends:
            tr.reset()
        self.current_floor = -1
        self.floor_offer_summary.clear()
        self.treasure_votes_by_floor.clear()
        self.treasure_expected_voters.clear()
        self.treasure_step_collisions = 0
        self.map_votes_by_loc.clear()
        self.map_expected_voters.clear()
        for d in self.cached_deck_counts:
            d.clear()

    def sync_or_get_deck_counts(
        self,
        fr: Any,
        card_entries: Sequence[str],
        schema_mod: Any,
        n_seats: int,
    ) -> tuple[list[int], list[dict[str, int]]]:
        """若当前帧包含 Zone.DECK 则刷新并返回精确主牌组; 若战斗内隐藏了 Zone.DECK 则平滑回退至缓存快照."""
        Table = schema_mod.Table
        CardCol = schema_mod.CardCol
        Zone = schema_mod.Zone
        SeatCol = schema_mod.SeatCol

        cards = fr.tables[int(Table.CARDS)]
        per_seat: list[dict[str, int]] = [{} for _ in range(n_seats)]
        sizes = [0] * n_seats
        saw_deck_row = False
        if cards is not None and len(cards) > 0:
            for row in cards:
                if int(row[int(CardCol.ZONE)]) == int(Zone.DECK):
                    s = int(row[int(CardCol.SEAT)])
                    if 0 <= s < n_seats:
                        saw_deck_row = True
                        cnt = max(1, int(row[int(CardCol.COUNT)]))
                        cid = int(row[int(CardCol.CARD_ID)])
                        cname = card_entries[cid] if 0 <= cid < len(card_entries) else ""
                        sizes[s] += cnt
                        per_seat[s][cname] = per_seat[s].get(cname, 0) + cnt
        if saw_deck_row:
            for s in range(min(4, n_seats)):
                self.cached_deck_counts[s] = dict(per_seat[s])
            return sizes, per_seat

        seats_tbl = fr.tables[int(Table.SEATS)]
        for s in range(n_seats):
            cached = dict(self.cached_deck_counts[s]) if s < 4 else {}
            per_seat[s] = cached
            c_sum = sum(cached.values())
            if c_sum > 0:
                sizes[s] = c_sum
            elif seats_tbl is not None and s < len(seats_tbl):
                sizes[s] = max(0, int(seats_tbl[s, int(SeatCol.DECK_COUNT)]))
        return sizes, per_seat

    def on_floor(self, total_floor: int) -> None:
        if total_floor != self.current_floor:
            self.current_floor = total_floor
            self.floor_offer_summary.clear()

    def record_offer_exposure(self, seat: int, scaling: int, guard: int, draw: int, mp: int) -> None:
        if 0 <= seat < 4:
            self.floor_offer_summary[seat] = {
                "scaling": int(scaling),
                "guard": int(guard),
                "draw": int(draw),
                "mp": int(mp),
            }

    def record_decision_telemetry(
        self,
        fr: Any,
        chosen_action_idx: int,
        schema_mod: Any,
    ) -> tuple[bool, bool]:
        """记录本步的宝箱投票与地图路线投票, 返回 (treasure_collided_this_step, map_matched_consensus_this_step)."""
        if self.n_seats <= 1:
            return False, False
        G = schema_mod.G
        Kind = schema_mod.Kind
        Table = schema_mod.Table
        ActionCol = schema_mod.ActionCol
        Verb = schema_mod.Verb
        OptionCol = schema_mod.OptionCol
        OptionFlag = schema_mod.OptionFlag
        SeatCol = schema_mod.SeatCol

        g = fr.gvals
        kind = int(g[G.KIND])
        acts = fr.tables[int(Table.ACTIONS)]
        if acts is None or chosen_action_idx < 0 or chosen_action_idx >= len(acts):
            return False, False

        a_row = acts[chosen_action_idx]
        verb = int(a_row[int(ActionCol.VERB)])
        seat = int(a_row[int(ActionCol.SEAT)])
        src_row = int(a_row[int(ActionCol.SRC_ROW)])
        total_floor = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0

        seats_tbl = fr.tables[int(Table.SEATS)]
        n_present = len(seats_tbl) if seats_tbl is not None else self.n_seats

        collided_now = False
        consensus_now = False

        # 1. 宝箱遗物投票统计 (Kind.TREASURE + Verb.CHOOSE_OPTION)
        if kind == int(Kind.TREASURE) and verb == int(Verb.CHOOSE_OPTION):
            opts = fr.tables[int(Table.OPTIONS)]
            n_relics = len(opts) if opts is not None else 0
            if n_relics >= 2 and 0 <= src_row < n_relics:
                flags = int(opts[src_row, int(OptionCol.FLAGS)])
                prior_votes_mask = (flags >> 7) & 0xF
                # 检查是否明明还有未被投过的遗物, 却点了已被队友投过的遗物
                any_unvoted = False
                for r_i in range(n_relics):
                    if (((int(opts[r_i, int(OptionCol.FLAGS)]) >> 7) & 0xF) == 0):
                        any_unvoted = True
                        break
                if prior_votes_mask != 0 and any_unvoted:
                    collided_now = True
                    self.treasure_step_collisions += 1
                vmap = self.treasure_votes_by_floor.setdefault(total_floor, {})
                vmap[seat] = src_row
                self.treasure_expected_voters[total_floor] = max(
                    self.treasure_expected_voters.get(total_floor, 0), min(n_present, n_relics)
                )

        # 2. 地图路线投票统计 (Kind.MAP + Verb.TRAVEL, 仅统计可选 TRAVEL 节点数 >= 2 的真实分岔点!)
        elif kind == int(Kind.MAP) and verb == int(Verb.TRAVEL):
            travel_rows = [int(r[int(ActionCol.SRC_ROW)]) for r in acts if int(r[int(ActionCol.VERB)]) == int(Verb.TRAVEL)]
            distinct_travel_nodes = set(travel_rows)
            if len(distinct_travel_nodes) >= 2:
                act_idx = int(g[G.ACT_INDEX]) if len(g) > int(G.ACT_INDEX) else 0
                cur_r = int(g[G.CUR_ROW]) if len(g) > int(G.CUR_ROW) else -1
                cur_c = int(g[G.CUR_COL]) if len(g) > int(G.CUR_COL) else -1
                loc_key = (act_idx, cur_r, cur_c)
                vmap = self.map_votes_by_loc.setdefault(loc_key, {})
                if vmap:
                    # 已有前序队友投票: 检查当前座位是否投了完全同一节点
                    existing_nodes = set(vmap.values())
                    if len(existing_nodes) == 1 and src_row in existing_nodes:
                        consensus_now = True
                vmap[seat] = src_row
                self.map_expected_voters[loc_key] = max(self.map_expected_voters.get(loc_key, 0), n_present)

        return collided_now, consensus_now

    def summarize_episode_metrics(self) -> dict[str, int]:
        """汇总本局完成的宝箱投票轮数/零撞车轮数、地图分岔投票轮数/全票一致轮数."""
        tr_rounds = 0
        tr_zero_col = 0
        for fl, vmap in self.treasure_votes_by_floor.items():
            if len(vmap) >= 2:
                tr_rounds += 1
                if len(set(vmap.values())) == len(vmap):
                    tr_zero_col += 1

        mp_rounds = 0
        mp_consensus = 0
        for loc, vmap in self.map_votes_by_loc.items():
            if len(vmap) >= 2:
                mp_rounds += 1
                if len(set(vmap.values())) == 1:
                    mp_consensus += 1

        return {
            "treasure_rounds": tr_rounds,
            "treasure_zero_collision_rounds": tr_zero_col,
            "treasure_step_collisions": self.treasure_step_collisions,
            "map_branch_rounds": mp_rounds,
            "map_consensus_rounds": mp_consensus,
        }


def compute_team_state_potential(
    fr: Any,
    vocab: Any,
    schema_mod: Any,
    cfg: CoopRewardConfig,
    tracker: EpisodeCoopTracker | None = None,
) -> tuple[float, dict[str, Any]]:
    """计算多座团队状态势函数 Phi(s): 团队均血(倒地归零复活恢复) + 分级诅咒 + Boss前留药水(全队濒死豁免) + 动态牌组软上限."""
    G = schema_mod.G
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    Zone = schema_mod.Zone
    PotionCol = schema_mod.PotionCol
    ItemZone = schema_mod.ItemZone
    IntentCol = schema_mod.IntentCol

    g = fr.gvals
    seats = fr.tables[int(Table.SEATS)]
    n_seats = max(1, len(seats)) if seats is not None else 1
    act_idx = int(g[G.ACT_INDEX]) if len(g) > int(G.ACT_INDEX) else 0
    act_fl = int(g[G.ACT_FLOOR]) if len(g) > int(G.ACT_FLOOR) else 0
    tot_fl = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0
    in_combat = bool(g[G.IN_COMBAT]) if len(g) > int(G.IN_COMBAT) else False

    char_entries = vocab.categories["character"].entries
    card_entries = vocab.categories["card"].entries

    # 统计每座位血量与预计本回合受到伤害 (用于全队濒死药水豁免判定)
    incoming_by_seat = [0] * 4
    intents = fr.tables[int(Table.INTENTS)]
    if in_combat and intents is not None and len(intents) > 0:
        for row in intents:
            hits = max(1, int(row[int(IntentCol.HITS)]))
            for s in range(min(4, n_seats)):
                dmg_s = int(row[int(IntentCol.DMG_SEAT0) + s])
                if dmg_s > 0:
                    incoming_by_seat[s] += dmg_s * hits

    hp_ratios: list[float] = []
    any_teammate_in_crisis = False
    seat_char_names: list[str] = []
    open_pot_slots = [0] * n_seats

    if seats is not None and len(seats) > 0:
        for s in range(n_seats):
            row = seats[s]
            cid = int(row[int(SeatCol.CHARACTER_ID)])
            cname = char_entries[cid] if 0 <= cid < len(char_entries) else "DEFECT"
            seat_char_names.append(cname)
            alive = int(row[int(SeatCol.ALIVE)]) > 0
            hp = max(0, int(row[int(SeatCol.HP)])) if alive else 0
            mhp = max(1, int(row[int(SeatCol.MAX_HP)]))
            blk = max(0, int(row[int(SeatCol.BLOCK)]))
            ratio = float(hp) / float(mhp) if alive else 0.0
            hp_ratios.append(ratio)
            open_pot_slots[s] = max(0, int(row[int(SeatCol.POTION_SLOTS)]))
            post_hp = (hp + blk) - incoming_by_seat[s]
            if alive and (ratio < cfg.lethal_hp_ratio_exempt or (in_combat and post_hp < cfg.lethal_post_hp_exempt)):
                any_teammate_in_crisis = True
    else:
        hp_ratios = [1.0]
        seat_char_names = ["DEFECT"]

    mean_hp_ratio = float(sum(hp_ratios) / max(1, len(hp_ratios)))
    phi_hp = cfg.hp_coef * mean_hp_ratio

    # 统计每座位主牌组、诅咒、成长/过牌引擎与同名重复度 (兼容 DeckInCombat=OFF 缓存回退)
    severe_curses = 0
    mild_curses = 0
    bloat_pen_sum = 0.0

    if tracker is not None:
        deck_sizes, per_seat_counts = tracker.sync_or_get_deck_counts(fr, card_entries, schema_mod, n_seats)
        for s in range(n_seats):
            for cname, cnt in per_seat_counts[s].items():
                if cname in STS2_SEVERE_CURSES:
                    severe_curses += cnt
                elif cname in STS2_MILD_CURSES:
                    mild_curses += cnt
    else:
        cards = fr.tables[int(Table.CARDS)]
        deck_sizes = [0] * n_seats
        per_seat_counts = [{} for _ in range(n_seats)]
        if cards is not None and len(cards) > 0:
            for row in cards:
                z = int(row[int(CardCol.ZONE)])
                s = int(row[int(CardCol.SEAT)])
                if z == int(Zone.DECK) and 0 <= s < n_seats:
                    cnt = max(1, int(row[int(CardCol.COUNT)]))
                    cid = int(row[int(CardCol.CARD_ID)])
                    cname = card_entries[cid] if 0 <= cid < len(card_entries) else ""
                    deck_sizes[s] += cnt
                    per_seat_counts[s][cname] = per_seat_counts[s].get(cname, 0) + cnt
                    if cname in STS2_SEVERE_CURSES:
                        severe_curses += cnt
                    elif cname in STS2_MILD_CURSES:
                        mild_curses += cnt

    for s in range(n_seats):
        ch = seat_char_names[s]
        cmap = per_seat_counts[s]
        draw_cnt = sum(v for k, v in cmap.items() if k in CLASS_DRAW_ENGINES.get(ch, frozenset()))
        scale_cnt = sum(v for k, v in cmap.items() if k in CLASS_SCALING_ENGINES.get(ch, frozenset()))
        k_eff = 27.0 + 1.5 * min(6, draw_cnt) + 0.8 * min(5, scale_cnt)
        excess = max(0.0, float(deck_sizes[s]) - k_eff)
        dup_excess = sum(
            max(0, v - 2)
            for k, v in cmap.items()
            if v >= 3
            and not k.startswith(("STRIKE", "DEFEND"))
            and k not in CLASS_STACKABLE_CORE.get(ch, frozenset())
            and k not in STS2_SEVERE_CURSES
            and k not in STS2_MILD_CURSES
        )
        bloat_pen_sum += cfg.bloat_soft_penalty * excess + cfg.duplicate_3plus_penalty * float(dup_excess)

    curse_mult = 1.35 if (severe_curses + mild_curses) >= 2 or act_fl >= 13 else 1.0
    neg_curse = -curse_mult * (
        cfg.severe_curse_weight * float(severe_curses) + cfg.mild_curse_weight * float(mild_curses)
    ) / float(n_seats)
    neg_bloat = -bloat_pen_sum / float(n_seats)

    # 统计全队持有药水势能 (幕末 Boss 前鼓励留药水, 但若任一队友濒死则豁免扣分)
    potions = fr.tables[int(Table.POTIONS)]
    held_potions = 0
    if potions is not None and len(potions) > 0:
        for row in potions:
            if int(row[int(PotionCol.ZONE)]) == int(ItemZone.OWNED):
                held_potions += 1
    total_slots = max(1, sum(open_pot_slots))
    pot_fill = min(1.0, float(held_potions) / float(total_slots))
    if tot_fl >= 44:
        pot_w = cfg.final_double_boss_potion_weight
    elif act_fl >= 11:
        pot_w = cfg.pre_boss_potion_weight
    else:
        pot_w = 0.004
    phi_pot = pot_w * pot_fill

    # 对负向塑形势能施加平滑软底 (-0.28 * tanh), 彻底防止越过 HL-Gauss vmin = -0.5
    raw_neg = neg_curse + neg_bloat
    floor_mag = abs(cfg.neg_potential_floor)
    bounded_neg = -floor_mag * math.tanh(abs(raw_neg) / max(1e-6, floor_mag)) if raw_neg < 0.0 else 0.0

    total_phi = phi_hp + phi_pot + bounded_neg
    info = {
        "mean_hp_ratio": mean_hp_ratio,
        "any_crisis": any_teammate_in_crisis,
        "deck_sizes": deck_sizes,
        "severe_curses": severe_curses,
        "mild_curses": mild_curses,
        "held_potions": held_potions,
        "phi_pot": phi_pot,
    }
    return float(total_phi), info


def compute_win_small_deck_bonus(deck_sizes: Sequence[int], cfg: CoopRewardConfig) -> float:
    """仅在团队通关 (WIN) 时发放 K=35 精简卡组平方奖励 (按全队座位均值结算)."""
    if not deck_sizes:
        return 0.0
    acc = 0.0
    for d in deck_sizes:
        diff = min(cfg.small_deck_max_diff, max(0, cfg.small_deck_k - int(d)))
        acc += cfg.small_deck_quad_coef * float(diff * diff)
    return float(acc / len(deck_sizes))


def extract_coop_step_features(
    fr: Any,
    vocab: Any,
    schema_mod: Any,
    tracker: EpisodeCoopTracker,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从当前帧提取全对称多座特征:
      - seat_feats: [4, SEAT_FEAT_DIM=48]
      - seat_mask:  [4] bool (实际在场座位)
      - team_feats: [TEAM_FEAT_DIM=56]
      - act_feats:  [A, ACT_FEAT_DIM=40]
      - act_seats:  [A] int64 (每个合法动作所属行动座位 0..3)
      - act_tgts:   [A] int64 (每个合法动作指向的目标队友座位 0..3, 无队友目标则为 -1)
    """
    G = schema_mod.G
    Kind = schema_mod.Kind
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    CreatureCol = schema_mod.CreatureCol
    CreatureKind = schema_mod.CreatureKind
    IntentCol = schema_mod.IntentCol
    RelicCol = schema_mod.RelicCol
    PotionCol = schema_mod.PotionCol
    ItemZone = schema_mod.ItemZone
    MapNodeCol = schema_mod.MapNodeCol
    MapEdgeCol = schema_mod.MapEdgeCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    ActionCol = schema_mod.ActionCol
    Verb = schema_mod.Verb
    Zone = schema_mod.Zone

    g = fr.gvals
    kind = int(g[G.KIND])
    n_seats_g = max(1, min(4, int(g[G.N_SEATS])))
    act_idx = int(g[G.ACT_INDEX]) if len(g) > int(G.ACT_INDEX) else 0
    act_fl = int(g[G.ACT_FLOOR]) if len(g) > int(G.ACT_FLOOR) else 0
    tot_fl = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0
    in_combat = bool(g[G.IN_COMBAT]) if len(g) > int(G.IN_COMBAT) else False
    c_round = int(g[G.COMBAT_ROUND]) if len(g) > int(G.COMBAT_ROUND) else 0
    cur_row = int(g[G.CUR_ROW]) if len(g) > int(G.CUR_ROW) else -1
    cur_col = int(g[G.CUR_COL]) if len(g) > int(G.CUR_COL) else -1

    tracker.on_floor(tot_fl)

    char_entries = vocab.categories["character"].entries
    card_entries = vocab.categories["card"].entries
    relic_entries = vocab.categories["relic"].entries
    enc_entries = vocab.categories["encounter"].entries
    mpt_cat = vocab.categories.get("enum:MapPointType")
    mend_id = vocab.categories["rest_option"].index.get("MEND", -1) if "rest_option" in vocab.categories else -1

    seats_tbl = fr.tables[int(Table.SEATS)]
    n_seats = min(4, len(seats_tbl)) if (seats_tbl is not None and len(seats_tbl) > 0) else n_seats_g

    seat_feats = np.zeros((4, SEAT_FEAT_DIM), dtype=np.float32)
    seat_mask = np.zeros((4,), dtype=bool)
    seat_mask[:n_seats] = True

    # 敌人与每座位受击伤害统计
    creatures = fr.tables[int(Table.CREATURES)]
    intents = fr.tables[int(Table.INTENTS)]
    incoming_by_seat = [0] * 4
    creature_to_seat: dict[int, int] = {}
    n_enemies_alive = 0
    enemy_hp_sum = 0

    if creatures is not None and len(creatures) > 0:
        for c_i, row in enumerate(creatures):
            ck = int(row[int(CreatureCol.KIND)])
            cs = int(row[int(CreatureCol.SEAT)])
            alive = int(row[int(CreatureCol.ALIVE)]) > 0
            if ck == int(CreatureKind.PLAYER) and 0 <= cs < 4:
                creature_to_seat[c_i] = cs
            elif ck == int(CreatureKind.ENEMY) and alive:
                n_enemies_alive += 1
                enemy_hp_sum += max(0, int(row[int(CreatureCol.HP)]))

    if in_combat and intents is not None and len(intents) > 0:
        for row in intents:
            hits = max(1, int(row[int(IntentCol.HITS)]))
            for s in range(n_seats):
                d_s = int(row[int(IntentCol.DMG_SEAT0) + s])
                if d_s > 0:
                    incoming_by_seat[s] += d_s * hits

    # 统计每座位的牌组构成、手牌可执行能力与当层公开 Offer
    cards = fr.tables[int(Table.CARDS)]
    deck_cnt = [0] * 4
    scale_cnt = [0] * 4
    draw_cnt = [0] * 4
    guard_cnt = [0] * 4
    mp_cnt = [0] * 4
    sev_cnt = [0] * 4
    mld_cnt = [0] * 4
    hand_playable_attacks = [0] * 4
    hand_combo_starters = [0] * 4
    deck_name_counts: list[dict[str, int]] = [{} for _ in range(4)]

    seat_chars: list[str] = ["DEFECT"] * 4
    seat_hp_ratio = [1.0] * 4
    seat_in_lethal = [False] * 4
    seat_energy = [0] * 4
    seat_ready_end = [False] * 4

    if seats_tbl is not None:
        for s in range(n_seats):
            row = seats_tbl[s]
            cid = int(row[int(SeatCol.CHARACTER_ID)])
            cname = char_entries[cid] if 0 <= cid < len(char_entries) else "DEFECT"
            seat_chars[s] = cname
            c_slot = CHAR_TO_IDX.get(cname, 0)
            seat_feats[s, c_slot] = 1.0  # 0..4: 5 职业独热

            alive = int(row[int(SeatCol.ALIVE)]) > 0
            hp = max(0, int(row[int(SeatCol.HP)])) if alive else 0
            mhp = max(1, int(row[int(SeatCol.MAX_HP)]))
            blk = max(0, int(row[int(SeatCol.BLOCK)]))
            gold = max(0, int(row[int(SeatCol.GOLD)]))
            en = max(0, int(row[int(SeatCol.ENERGY)]))
            men = max(1, int(row[int(SeatCol.MAX_ENERGY)]))
            r_end = int(row[int(SeatCol.READY_TO_END_TURN)]) > 0

            hp_r = float(hp) / float(mhp) if alive else 0.0
            seat_hp_ratio[s] = hp_r
            seat_energy[s] = en
            seat_ready_end[s] = r_end
            inc_s = incoming_by_seat[s]
            lethal_s = alive and (hp_r < 0.30 or (in_combat and (hp + blk - inc_s) <= 8))
            seat_in_lethal[s] = lethal_s

            d3fl, loss_ema = tracker.seat_trends[s].observe(tot_fl, hp_r)
            scr = int(g[int(G.SEAT_SCREEN0) + s]) if len(g) > int(G.SEAT_SCREEN0) + s else 0
            st_bits = int(g[int(G.SEAT_STATUS0) + s]) if len(g) > int(G.SEAT_STATUS0) + s else 0

            seat_feats[s, 5] = 1.0 if alive else 0.0
            seat_feats[s, 6] = hp_r
            seat_feats[s, 7] = _symlog(hp, 0.05)
            seat_feats[s, 8] = _symlog(blk, 0.08)
            seat_feats[s, 9] = _symlog(gold, 0.01)
            seat_feats[s, 10] = min(2.0, float(en) / float(men))
            seat_feats[s, 11] = 1.0 if r_end else 0.0
            seat_feats[s, 12] = _symlog(inc_s, 0.05)
            seat_feats[s, 13] = _symlog(hp + blk - inc_s, 0.05)
            seat_feats[s, 14] = 1.0 if lethal_s else 0.0
            seat_feats[s, 15] = d3fl
            seat_feats[s, 16] = loss_ema
            seat_feats[s, 17] = float(scr) / 15.0
            for b_k in range(6):
                seat_feats[s, 18 + b_k] = 1.0 if ((st_bits >> b_k) & 1) else 0.0

    offer_scale_cur, offer_guard_cur, offer_draw_cur, offer_mp_cur = 0, 0, 0, 0
    acting_seat_g = int(g[G.ACTING_SEAT]) if len(g) > int(G.ACTING_SEAT) else -1

    synced_sizes, synced_decks = tracker.sync_or_get_deck_counts(fr, card_entries, schema_mod, n_seats)
    for s in range(n_seats):
        deck_cnt[s] = synced_sizes[s]
        deck_name_counts[s] = dict(synced_decks[s])
        ch = seat_chars[s]
        for cname, cnt in synced_decks[s].items():
            if cname in CLASS_SCALING_ENGINES.get(ch, frozenset()):
                scale_cnt[s] += cnt
            if cname in CLASS_DRAW_ENGINES.get(ch, frozenset()):
                draw_cnt[s] += cnt
            if cname in COOP_ALLY_GUARD_CARDS or "DEFEND" in cname or "BLOCK" in cname or "SHIELD" in cname:
                guard_cnt[s] += cnt
            if cname in COOP_MP_SYNERGY_CARDS:
                mp_cnt[s] += cnt
            if cname in STS2_SEVERE_CURSES:
                sev_cnt[s] += cnt
            elif cname in STS2_MILD_CURSES:
                mld_cnt[s] += cnt

    if cards is not None and len(cards) > 0:
        for row in cards:
            z = int(row[int(CardCol.ZONE)])
            s = int(row[int(CardCol.SEAT)])
            if not (0 <= s < n_seats):
                continue
            cid = int(row[int(CardCol.CARD_ID)])
            cname = card_entries[cid] if 0 <= cid < len(card_entries) else ""
            ch = seat_chars[s]
            if z == int(Zone.HAND):
                hflags = int(row[int(CardCol.HAND_FLAGS)])
                can_play = (hflags & 1) != 0
                if can_play:
                    if cname in COOP_FIRST_MOVER_STARTERS:
                        hand_combo_starters[s] += 1
                    if "STRIKE" in cname or cname not in COOP_ALLY_GUARD_CARDS:
                        hand_playable_attacks[s] += 1
            elif z == int(Zone.OFFER) and s == acting_seat_g:
                is_sc = cname in CLASS_SCALING_ENGINES.get(ch, frozenset())
                is_dr = cname in CLASS_DRAW_ENGINES.get(ch, frozenset())
                is_gd = cname in COOP_ALLY_GUARD_CARDS or "DEFEND" in cname or "BLOCK" in cname or "SHIELD" in cname
                is_mp = cname in COOP_MP_SYNERGY_CARDS
                offer_scale_cur += int(is_sc)
                offer_guard_cur += int(is_gd)
                offer_draw_cur += int(is_dr)
                offer_mp_cur += int(is_mp)

    if 0 <= acting_seat_g < n_seats and kind in (int(Kind.CARD_REWARD), int(Kind.SHOP)):
        tracker.record_offer_exposure(acting_seat_g, offer_scale_cur, offer_guard_cur, offer_draw_cur, offer_mp_cur)

    # 遗物与药水计数
    relics_tbl = fr.tables[int(Table.RELICS)]
    potions_tbl = fr.tables[int(Table.POTIONS)]
    rel_cnt = [0] * 4
    pot_cnt = [0] * 4
    if relics_tbl is not None:
        for row in relics_tbl:
            s = int(row[int(RelicCol.SEAT)])
            if 0 <= s < n_seats and int(row[int(RelicCol.ZONE)]) == int(ItemZone.OWNED):
                rel_cnt[s] += 1
    if potions_tbl is not None:
        for row in potions_tbl:
            s = int(row[int(PotionCol.SEAT)])
            if 0 <= s < n_seats and int(row[int(PotionCol.ZONE)]) == int(ItemZone.OWNED):
                pot_cnt[s] += 1

    for s in range(n_seats):
        d_sz = max(1, deck_cnt[s])
        seat_feats[s, 24] = float(deck_cnt[s]) / 40.0
        seat_feats[s, 25] = float(scale_cnt[s]) / float(d_sz)
        seat_feats[s, 26] = float(draw_cnt[s]) / float(d_sz)
        seat_feats[s, 27] = float(guard_cnt[s]) / float(d_sz)
        seat_feats[s, 28] = float(mp_cnt[s]) / float(d_sz)
        seat_feats[s, 29] = float(sev_cnt[s]) * 0.5
        seat_feats[s, 30] = float(mld_cnt[s]) * 0.5
        seat_feats[s, 31] = float(rel_cnt[s]) / 15.0
        seat_feats[s, 32] = float(pot_cnt[s]) / 4.0
        seat_feats[s, 33] = float(hand_playable_attacks[s]) / 6.0
        seat_feats[s, 34] = float(hand_combo_starters[s]) / 3.0
        # 写入同层已可见的该座位候选池特征 (TeamOffersVisible)
        off_info = tracker.floor_offer_summary.get(s)
        if off_info is not None:
            seat_feats[s, 35] = 1.0
            seat_feats[s, 36] = float(off_info["scaling"]) / 4.0
            seat_feats[s, 37] = float(off_info["guard"]) / 4.0
            seat_feats[s, 38] = float(off_info["draw"]) / 4.0
            seat_feats[s, 39] = float(off_info["mp"]) / 4.0

    # 全局团队特征 team_feats [56]
    team_feats = np.zeros((TEAM_FEAT_DIM,), dtype=np.float32)
    team_feats[n_seats - 1] = 1.0  # 0..3: 人数 1..4 独热
    team_feats[4] = float(act_idx) / 3.0
    team_feats[5] = float(act_fl) / 17.0
    team_feats[6] = float(tot_fl) / 50.0
    team_feats[7] = 1.0 if in_combat else 0.0
    team_feats[8] = min(2.0, float(c_round) / 12.0)
    if 0 <= kind < 12:
        team_feats[9 + kind] = 1.0  # 9..20: DecisionKind 独热

    # 12 大守关 Boss 独热 (21..32, 兼容 A10 双 Boss)
    for b_col in (int(G.BOSS_ENCOUNTER), int(G.SECOND_BOSS_ENCOUNTER)):
        if len(g) > b_col:
            bid = int(g[b_col])
            if 0 <= bid < len(enc_entries):
                bname = enc_entries[bid]
                if bname in BOSS_INDEX_MAP:
                    team_feats[21 + BOSS_INDEX_MAP[bname]] = 1.0

    map_nodes = fr.tables[int(Table.MAP_NODES)]
    map_edges = fr.tables[int(Table.MAP_EDGES)]
    node_dag, cur_ahead = compute_map_dag_lookahead(
        map_nodes, map_edges, mpt_cat, MapNodeCol, MapEdgeCol, cur_row, cur_col
    )
    team_feats[33] = float(cur_ahead[0]) / 4.0  # 可达火堆
    team_feats[34] = float(cur_ahead[1]) / 3.0  # 可达商店
    team_feats[35] = float(cur_ahead[2]) / 3.0  # 必经精英
    team_feats[36] = float(cur_ahead[3]) / 4.0  # 上限精英

    live_hps = [seat_hp_ratio[s] for s in range(n_seats)]
    team_feats[37] = float(np.mean(live_hps))
    team_feats[38] = float(np.min(live_hps))
    team_feats[39] = float(np.max(live_hps))
    team_feats[40] = float(sum(1 for s in range(n_seats) if seat_feats[s, 5] > 0.5)) / float(n_seats)
    team_feats[41] = 1.0 if any(seat_in_lethal[:n_seats]) else 0.0
    team_feats[42] = float(sum(pot_cnt[:n_seats])) / float(3 * n_seats)
    team_feats[43] = float(n_enemies_alive) / 5.0
    team_feats[44] = _symlog(enemy_hp_sum, 0.01)
    team_feats[45] = _symlog(sum(incoming_by_seat[:n_seats]), 0.03)
    team_scale_total = sum(scale_cnt[:n_seats])
    team_guard_total = sum(guard_cnt[:n_seats])
    team_feats[46] = float(team_scale_total) / float(4 * n_seats)
    team_feats[47] = float(team_guard_total) / float(6 * n_seats)

    # 预扫描地图与选项上的队友已投票分布
    map_votes_per_node: dict[int, list[int]] = {}
    any_map_vote = False
    if map_nodes is not None and len(map_nodes) > 0:
        for n_i in range(len(map_nodes)):
            fl_bits = int(map_nodes[n_i, int(MapNodeCol.FLAGS)])
            voters = [s for s in range(n_seats) if ((fl_bits >> (4 + s)) & 1)]
            if voters:
                map_votes_per_node[n_i] = voters
                any_map_vote = True

    opt_tbl = fr.tables[int(Table.OPTIONS)]
    opt_votes_per_row: dict[int, list[int]] = {}
    any_opt_vote = False
    any_unvoted_opt = False
    if opt_tbl is not None and len(opt_tbl) > 0:
        for o_i in range(len(opt_tbl)):
            fl_bits = int(opt_tbl[o_i, int(OptionCol.FLAGS)])
            voters = [s for s in range(n_seats) if ((fl_bits >> (7 + s)) & 1)]
            if voters:
                opt_votes_per_row[o_i] = voters
                any_opt_vote = True
            else:
                any_unvoted_opt = True

    team_feats[48] = 1.0 if any_map_vote else 0.0
    team_feats[49] = 1.0 if any_opt_vote else 0.0

    # 构建每个合法动作的协同关系特征 act_feats [A, 40]
    # 注意: 前 14 列严格对应 COOP_CAUSAL_FEATURE_NAMES, 供因果协同权重直接打分!
    acts = fr.tables[int(Table.ACTIONS)]
    n_acts = len(acts) if acts is not None else 0
    act_feats = np.zeros((max(1, n_acts), ACT_FEAT_DIM), dtype=np.float32)
    act_seats = np.zeros((max(1, n_acts),), dtype=np.int64)
    act_tgts = np.full((max(1, n_acts),), -1, dtype=np.int64)

    lowest_ally_hp = min(seat_hp_ratio[:n_seats]) if n_seats > 0 else 1.0

    for a_i in range(n_acts):
        row = acts[a_i]
        verb = int(row[int(ActionCol.VERB)])
        s_a = max(0, min(n_seats - 1, int(row[int(ActionCol.SEAT)])))
        src_t = int(row[int(ActionCol.SRC_TABLE)])
        src_r = int(row[int(ActionCol.SRC_ROW)])
        tgt_r = int(row[int(ActionCol.TGT_ROW)])
        aux = int(row[int(ActionCol.AUX)])
        act_seats[a_i] = s_a

        tgt_seat = -1
        if tgt_r >= 0 and tgt_r in creature_to_seat:
            cand_s = creature_to_seat[tgt_r]
            if 0 <= cand_s < n_seats:
                tgt_seat = cand_s

        # MEND 火堆帮队友回血: aux 存目标座位号
        is_mend = False
        if (
            kind == int(Kind.REST)
            and verb == int(Verb.CHOOSE_OPTION)
            and opt_tbl is not None
            and 0 <= src_r < len(opt_tbl)
            and int(opt_tbl[src_r, int(OptionCol.KIND)]) == int(OptionKind.REST_OPTION)
            and int(opt_tbl[src_r, int(OptionCol.KEY_ID)]) == mend_id
        ):
            is_mend = True
            if 0 <= aux < n_seats:
                tgt_seat = aux

        act_tgts[a_i] = tgt_seat

        # --- 1. 宝箱零撞车与让遗物特征 (cols 0, 1, 2) ---
        if kind == int(Kind.TREASURE) and verb == int(Verb.CHOOSE_OPTION) and opt_tbl is not None and 0 <= src_r < len(opt_tbl):
            voters = opt_votes_per_row.get(src_r, [])
            if voters and any_unvoted_opt:
                act_feats[a_i, 0] = 1.0  # 0: treasure_collision_pick
            elif (not voters) and any_opt_vote:
                act_feats[a_i, 1] = 1.0  # 1: treasure_unclaimed_pick
            # 判断该遗物是否专属契合某个尚未投票的队友职业
            ref_t = int(opt_tbl[src_r, int(OptionCol.REF_TABLE)])
            ref_r = int(opt_tbl[src_r, int(OptionCol.REF_ROW)])
            if ref_t == int(Table.RELICS) and relics_tbl is not None and 0 <= ref_r < len(relics_tbl):
                rid = int(relics_tbl[ref_r, int(RelicCol.RELIC_ID)])
                rname = relic_entries[rid] if 0 <= rid < len(relic_entries) else ""
                my_fav = rname in CLASS_FAVORED_RELICS.get(seat_chars[s_a], frozenset())
                ally_unvoted_fav = any(
                    (other_s != s_a)
                    and (rname in CLASS_FAVORED_RELICS.get(seat_chars[other_s], frozenset()))
                    and all(other_s not in vlist for vlist in opt_votes_per_row.values())
                    for other_s in range(n_seats)
                )
                if my_fav and not voters:
                    act_feats[a_i, 20] = 1.0
                if ally_unvoted_fav and not my_fav:
                    act_feats[a_i, 2] = -1.0  # 抢走未投票队友本命遗物为负, 让出为正

        # --- 2. 地图路线共识与 DAG 路线前瞻特征 (cols 3, 4, 13, 21..25) ---
        if kind == int(Kind.MAP) and verb == int(Verb.TRAVEL) and map_nodes is not None and 0 <= src_r < len(map_nodes):
            voters = map_votes_per_node.get(src_r, [])
            if any_map_vote:
                if voters:
                    act_feats[a_i, 3] = float(len(voters)) / float(max(1, n_seats - 1))  # 3: map_follow_team_consensus
                else:
                    act_feats[a_i, 4] = 1.0  # 4: map_split_team_vote
            pt_id = int(map_nodes[src_r, int(MapNodeCol.POINT_TYPE)])
            pt_name = mpt_cat.entries[pt_id] if (mpt_cat is not None and 0 <= pt_id < len(mpt_cat.entries)) else ""
            dag_st = node_dag.get(src_r, (0, 0, 0, 0))
            act_feats[a_i, 21] = float(dag_st[0]) / 4.0
            act_feats[a_i, 22] = float(dag_st[1]) / 3.0
            act_feats[a_i, 23] = 1.0 if pt_name == "RestSite" else 0.0
            act_feats[a_i, 24] = 1.0 if pt_name == "Shop" else 0.0
            if pt_name == "Elite" and act_idx >= 1 and float(np.min(live_hps)) < 0.55:
                act_feats[a_i, 13] = 1.0  # 13: act23_wounded_elite_route

        # --- 3. 濒死队友救援 (MEND / 挡刀卡 / 投掷药水) & 同回合先后手配合 (cols 5, 6, 7) ---
        card_name = ""
        if src_t == int(Table.CARDS) and cards is not None and 0 <= src_r < len(cards):
            cid = int(cards[src_r, int(CardCol.CARD_ID)])
            card_name = card_entries[cid] if 0 <= cid < len(card_entries) else ""

        if tgt_seat >= 0 and tgt_seat != s_a:
            ally_hp = seat_hp_ratio[tgt_seat]
            is_rescue_tool = (
                is_mend
                or verb == int(Verb.USE_POTION)
                or card_name in COOP_ALLY_GUARD_CARDS
            )
            if is_rescue_tool and (seat_in_lethal[tgt_seat] or ally_hp <= lowest_ally_hp + 0.05):
                act_feats[a_i, 5] = 1.0 - ally_hp  # 5: ally_lethal_rescue_action
            act_feats[a_i, 25] = 1.0
            act_feats[a_i, 26] = ally_hp

        if in_combat and verb == int(Verb.PLAY_CARD):
            teammates_have_gas = any(
                (other_s != s_a) and (not seat_ready_end[other_s]) and (seat_energy[other_s] > 0 or hand_playable_attacks[other_s] > 0)
                for other_s in range(n_seats)
            )
            if card_name in COOP_FIRST_MOVER_STARTERS and teammates_have_gas:
                act_feats[a_i, 6] = 1.0  # 6: combo_starter_first_mover
            if card_name in COOP_MP_SYNERGY_CARDS:
                act_feats[a_i, 27] = 1.0

        if in_combat and verb == int(Verb.END_TURN):
            if hand_combo_starters[s_a] > 0 and seat_energy[s_a] > 0:
                act_feats[a_i, 7] = 1.0  # 7: premature_end_turn_with_combo

        # --- 4. 选牌/商店团队分工互补 & 模块 A 个人纪律特征 (cols 8..12) ---
        if verb in (int(Verb.PICK_OFFER_CARD), int(Verb.CHOOSE_OPTION), int(Verb.SELECT_CARD)) and card_name:
            ch = seat_chars[s_a]
            is_remove = kind == int(Kind.CARD_SELECT) and (
                "TO_REMOVE" in (vocab.categories["prompt_key"].entries[int(g[G.PROMPT_KEY])] if (len(g) > int(G.PROMPT_KEY) and 0 <= int(g[G.PROMPT_KEY]) < len(vocab.categories["prompt_key"].entries)) else "")
            )
            if card_name in STS2_SEVERE_CURSES:
                if is_remove:
                    act_feats[a_i, 10] = 1.0  # 10: curse_removal
                else:
                    act_feats[a_i, 9] = 1.0   # 9: severe_curse_gain
            elif card_name in STS2_MILD_CURSES and is_remove:
                act_feats[a_i, 10] = 0.6

            if not is_remove and kind in (int(Kind.CARD_REWARD), int(Kind.SHOP)):
                # 团队缺前排时拿守护牌, 或团队缺成长输出时拿核心成长/联机配合牌
                if (team_guard_total < 4 * n_seats and card_name in COOP_ALLY_GUARD_CARDS) or (
                    team_scale_total < 2 * n_seats and card_name in CLASS_SCALING_ENGINES.get(ch, frozenset())
                ) or (n_seats >= 2 and card_name in COOP_MP_SYNERGY_CARDS):
                    act_feats[a_i, 8] = 1.0  # 8: role_complement_card_pick

                cmap = deck_name_counts[s_a]
                dr_c = sum(v for k, v in cmap.items() if k in CLASS_DRAW_ENGINES.get(ch, frozenset()))
                sc_c = sum(v for k, v in cmap.items() if k in CLASS_SCALING_ENGINES.get(ch, frozenset()))
                k_eff = 27.0 + 1.5 * min(6, dr_c) + 0.8 * min(5, sc_c)
                if float(deck_cnt[s_a]) >= k_eff and card_name not in CLASS_SCALING_ENGINES.get(ch, frozenset()):
                    act_feats[a_i, 12] = 1.0  # 12: deck_bloat_pick

        if verb == int(Verb.USE_POTION):
            is_boss_room = any(team_feats[21:33] > 0.5) and act_fl >= 15
            any_crisis = any(seat_in_lethal[:n_seats])
            if (not is_boss_room) and (not any_crisis) and (act_fl >= 10 or tot_fl >= 42):
                act_feats[a_i, 11] = 1.0  # 11: safe_nonboss_potion_use

        # 基础动作类型编码 (cols 28..39)
        if 0 <= verb < 12:
            act_feats[a_i, 28 + verb] = 1.0

    return seat_feats, seat_mask, team_feats, act_feats, act_seats, act_tgts


class _CrossSeatBlock(nn.Module):
    """座位置换等变的跨座位自注意力层 + 人数路由残差专家 (Seat-Count MoE: 2P / 3P / 4P)."""

    def __init__(self, d_model: int = 384, n_heads: int = 8, d_ff: int = 1024, d_coop_exp: int = 384) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_ff, d_model),
        )
        # 3 个人数协同专家 (slot 0->2P, slot 1->3P, slot 2->4P), w2 零初始化保障平滑接入
        self.exp_w1 = nn.Parameter(torch.randn(3, d_model, d_coop_exp) * 0.02)
        self.exp_b1 = nn.Parameter(torch.zeros(3, d_coop_exp))
        self.exp_w2 = nn.Parameter(torch.zeros(3, d_coop_exp, d_model))
        self.exp_b2 = nn.Parameter(torch.zeros(3, d_model))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor, n_seats: torch.Tensor) -> torch.Tensor:
        """x: [B, 5, D] (token 0 = TEAM_GLOBAL, tokens 1..4 = SEATS 0..3); key_padding_mask: [B, 5] (True=pad)."""
        h = self.ln1(x)
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        h2 = self.ln2(x)
        out = x + self.ff(h2)

        # Seat-Count MoE 路由 (n_seats == 1 时严格乘 0 物理旁路)
        is_multi = (n_seats >= 2).to(out.dtype).view(-1, 1, 1)
        exp_idx = (n_seats.clamp(2, 4) - 2).long()  # 2P->0, 3P->1, 4P->2
        w1 = self.exp_w1[exp_idx]
        b1 = self.exp_b1[exp_idx].unsqueeze(1)
        w2 = self.exp_w2[exp_idx]
        b2 = self.exp_b2[exp_idx].unsqueeze(1)
        eh = F.gelu(torch.bmm(h2, w1) + b1, approximate="tanh")
        eo = torch.bmm(eh, w2) + b2
        return out + is_multi * eo


class CoopRouterMoE(nn.Module):
    """顶层跨座位协同调度网络 (~5.4M 参数), Step-0 输出严格 0.0 残差, 100% 兼容 5 个角色专职底座."""

    def __init__(
        self,
        d_model: int = 384,
        mem_dim: int = 256,
        n_layers: int = 3,
        value_bins: int = 51,
        value_vmin: float = -0.5,
        value_vmax: float = 2.5,
        value_sigma: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.mem_dim = mem_dim
        self.value_bins = value_bins
        self.value_vmin = value_vmin
        self.value_vmax = value_vmax
        self.value_sigma = value_sigma

        # 5 职业隐空间对齐残差投影 (对齐 12 层 Defect 与 8 层其他职业的 384 维语义空间, 零初始化残差)
        self.char_align_ln = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(len(ALL_5_CHARS))])
        self.char_align_res = nn.Parameter(torch.zeros(len(ALL_5_CHARS), d_model, d_model))

        self.seat_feat_proj = nn.Sequential(
            nn.Linear(SEAT_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )
        self.team_feat_proj = nn.Sequential(
            nn.Linear(TEAM_FEAT_DIM, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(approximate="tanh"),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList([_CrossSeatBlock(d_model=d_model, n_heads=8, d_ff=1024, d_coop_exp=384) for _ in range(n_layers)])
        self.out_ln = nn.LayerNorm(d_model)

        # 宏观跨层与微观回合内双记忆 GRU
        self.macro_gru = nn.GRUCell(d_model, mem_dim)
        self.micro_gru = nn.GRUCell(d_model, mem_dim)

        # 1. 同回合先后手调度头 Seat Router Head (Step-0 router_gate=0.0 -> 零偏移)
        self.seat_router_mlp = nn.Sequential(
            nn.Linear(d_model * 2 + mem_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, 1),
        )
        nn.init.zeros_(self.seat_router_mlp[-1].weight)
        nn.init.zeros_(self.seat_router_mlp[-1].bias)
        # Step-0 时 seat_router_mlp 末层全零已严格保证 router_bonus == 0.0;
        # router_gate 初始化为 0.5 避免 (0 * 0) 鞍点导致 seat_router_mlp 梯度恒为零!
        self.router_gate = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        # 2. 跨队友动作指针残差头 Co-op Action Pointer Residual Head (Step-0 零初始化)
        ptr_in_dim = d_model * 3 + mem_dim * 2 + ACT_FEAT_DIM
        self.act_ptr_mlp = nn.Sequential(
            nn.Linear(ptr_in_dim, 384),
            nn.LayerNorm(384),
            nn.GELU(approximate="tanh"),
            nn.Linear(384, 192),
            nn.GELU(approximate="tanh"),
            nn.Linear(192, 1),
        )
        nn.init.zeros_(self.act_ptr_mlp[-1].weight)
        nn.init.zeros_(self.act_ptr_mlp[-1].bias)

        # 14 维显式因果协同与纪律偏置 (Step-0 零初始化)
        self.causal_coop_w = nn.Parameter(torch.zeros(len(COOP_CAUSAL_FEATURE_NAMES)))

        # 3. 51-Bin HL-Gauss 团队分布式价值头 + 团队胜率头
        val_in_dim = d_model + mem_dim * 2
        self.val_dist_head = nn.Sequential(
            nn.LayerNorm(val_in_dim),
            nn.Linear(val_in_dim, 256),
            nn.GELU(approximate="tanh"),
            nn.Linear(256, value_bins),
        )
        self.pwin_res_head = nn.Sequential(
            nn.LayerNorm(val_in_dim),
            nn.Linear(val_in_dim, 128),
            nn.GELU(approximate="tanh"),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.pwin_res_head[-1].weight)
        nn.init.zeros_(self.pwin_res_head[-1].bias)

        edges = torch.linspace(value_vmin, value_vmax, value_bins + 1, dtype=torch.float32)
        self.register_buffer("val_edges", edges, persistent=False)
        self.register_buffer("val_centers", 0.5 * (edges[:-1] + edges[1:]), persistent=False)

    def init_memories(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.mem_dim, dtype=torch.float32, device=device),
            torch.zeros(batch_size, self.mem_dim, dtype=torch.float32, device=device),
        )

    def forward(
        self,
        seat_g: torch.Tensor,          # [B, 4, 384] 各座位对应专职模型输出的 trunk_g
        seat_char_ids: torch.Tensor,   # [B, 4] int64 in 0..4
        seat_feats: torch.Tensor,      # [B, 4, SEAT_FEAT_DIM]
        seat_mask: torch.Tensor,       # [B, 4] bool
        team_feats: torch.Tensor,      # [B, TEAM_FEAT_DIM]
        act_feats: torch.Tensor,       # [B, A, ACT_FEAT_DIM]
        act_seats: torch.Tensor,       # [B, A] int64 in 0..3
        act_tgts: torch.Tensor,        # [B, A] int64 in -1..3
        act_mask: torch.Tensor,        # [B, A] bool
        h_macro: torch.Tensor,         # [B, mem_dim]
        h_micro: torch.Tensor,         # [B, mem_dim]
        in_combat: torch.Tensor,       # [B] bool
    ) -> dict[str, torch.Tensor]:
        B, A, _ = act_feats.shape
        n_seats = seat_mask.long().sum(dim=1).clamp(1, 4)  # [B]
        is_multi_run = (n_seats >= 2).to(seat_g.dtype)     # [B]

        # 1. 对齐 5 个职业专职底座的 384 维表征
        aligned_g = torch.zeros_like(seat_g)
        for c_idx in range(len(ALL_5_CHARS)):
            cmask = (seat_char_ids == c_idx) & seat_mask
            if bool(cmask.any()):
                g_sub = seat_g[cmask]
                g_ln = self.char_align_ln[c_idx](g_sub)
                aligned_g[cmask] = g_sub + g_ln @ self.char_align_res[c_idx]

        s_tok = aligned_g + self.seat_feat_proj(seat_feats)
        s_tok = s_tok * seat_mask.unsqueeze(-1).to(s_tok.dtype)
        t_tok = self.team_feat_proj(team_feats).unsqueeze(1)  # [B, 1, D]

        tokens = torch.cat([t_tok, s_tok], dim=1)  # [B, 5, D]
        pad_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool, device=seat_mask.device), ~seat_mask],
            dim=1,
        )
        for blk in self.blocks:
            tokens = blk(tokens, pad_mask, n_seats)
        tokens = self.out_ln(tokens)

        h_team = tokens[:, 0, :]     # [B, D]
        h_seats = tokens[:, 1:, :]   # [B, 4, D]

        # 2. 更新双尺度时序记忆 (非战斗步更新宏观记忆并重置微观记忆; 战斗步更新微观记忆)
        cand_macro = self.macro_gru(h_team, h_macro)
        cand_micro = self.micro_gru(h_team, h_micro)
        ic_col = in_combat.view(B, 1)
        next_h_macro = torch.where(ic_col, h_macro, cand_macro)
        next_h_micro = torch.where(ic_col, cand_micro, torch.zeros_like(h_micro))

        # 3. 同回合先后手调度头 (Seat Router): 仅当当前帧 >= 2 个座位同时拥有合法动作时生效
        seat_has_act = torch.zeros(B, 4, dtype=torch.bool, device=seat_g.device)
        b_idx_grid = torch.arange(B, device=seat_g.device).unsqueeze(1).expand(B, A)
        valid_s = act_seats.clamp(0, 3)
        seat_has_act[b_idx_grid[act_mask], valid_s[act_mask]] = True
        multi_acting = (seat_has_act.long().sum(dim=1) >= 2).to(seat_g.dtype)  # [B]

        router_in = torch.cat(
            [
                h_seats,
                h_team.unsqueeze(1).expand(B, 4, self.d_model),
                next_h_micro.unsqueeze(1).expand(B, 4, self.mem_dim),
            ],
            dim=-1,
        )
        raw_seat_scores = self.seat_router_mlp(router_in).squeeze(-1)  # [B, 4]
        masked_seat_scores = raw_seat_scores.masked_fill(~seat_has_act, -1e9)
        seat_log_probs = F.log_softmax(masked_seat_scores, dim=-1)     # [B, 4]
        # 居中化使得 Step-0 或均匀分布时零偏移: log P(s) - mean_{active} log P(s)
        active_cnt = seat_has_act.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_lp = (seat_log_probs * seat_has_act.float()).sum(dim=-1, keepdim=True) / active_cnt
        centered_seat_lp = (seat_log_probs - mean_lp) * seat_has_act.float()
        per_act_router = centered_seat_lp.gather(1, valid_s)  # [B, A]
        router_bonus = (torch.tanh(self.router_gate) * 1.5) * multi_acting.unsqueeze(-1) * per_act_router

        # 4. 跨队友动作指针残差头
        h_actor = h_seats.gather(1, valid_s.unsqueeze(-1).expand(B, A, self.d_model))
        has_tgt = (act_tgts >= 0) & (act_tgts < 4)
        safe_tgt = act_tgts.clamp(0, 3)
        h_target = h_seats.gather(1, safe_tgt.unsqueeze(-1).expand(B, A, self.d_model)) * has_tgt.unsqueeze(-1).to(h_seats.dtype)

        ptr_in = torch.cat(
            [
                h_team.unsqueeze(1).expand(B, A, self.d_model),
                next_h_macro.unsqueeze(1).expand(B, A, self.mem_dim),
                next_h_micro.unsqueeze(1).expand(B, A, self.mem_dim),
                h_actor,
                h_target,
                act_feats,
            ],
            dim=-1,
        )
        raw_mlp_delta = self.act_ptr_mlp(ptr_in).squeeze(-1)  # [B, A]
        # 动作子空间门控 (Action-Subspace Gating):
        #   - 非战斗宏观步 (宝箱/路线/火堆MEND/选牌/商店/事件): 100% 开放 act_ptr_mlp;
        #   - 战斗内跨队友目标步 (投掷药水/友军护盾牌 has_tgt) 或显式联机协同牌 (act_feats[..., 5:13]): 100% 开放 act_ptr_mlp;
        #   - 战斗内纯个人常规单卡微操: 锁定信任千万局 27.86M 底座的座位内牌序 (mlp_delta=0), 仅由跨座位 router_bonus 调度谁先出手!
        has_coop_combat_feat = act_feats[:, :, 5:13].abs().sum(dim=-1) > 1e-5
        allow_ptr = (~in_combat.unsqueeze(-1)) | has_tgt | has_coop_combat_feat
        mlp_delta = (1.5 * torch.tanh(raw_mlp_delta / 1.5)) * allow_ptr.to(raw_mlp_delta.dtype)
        n_causal = len(COOP_CAUSAL_FEATURE_NAMES)
        causal_delta = torch.matmul(act_feats[:, :, :n_causal], self.causal_coop_w)  # [B, A]

        delta_logits = is_multi_run.unsqueeze(-1) * (router_bonus + mlp_delta + causal_delta)
        delta_logits = delta_logits.masked_fill(~act_mask, 0.0)

        # 5. 51-Bin HL-Gauss 团队价值与胜率预测
        v_in = torch.cat([h_team, next_h_macro, next_h_micro], dim=-1)
        val_logits = self.val_dist_head(v_in)  # [B, 51]
        val_probs = F.softmax(val_logits.float(), dim=-1)
        value = (val_probs * self.val_centers.unsqueeze(0)).sum(dim=-1)  # [B]
        pwin_delta = self.pwin_res_head(v_in).squeeze(-1)                # [B]

        return {
            "delta_logits": delta_logits,
            "val_logits": val_logits,
            "value": value,
            "pwin_delta": pwin_delta,
            "next_h_macro": next_h_macro,
            "next_h_micro": next_h_micro,
            "seat_router_lp": seat_log_probs,
        }


def compute_coop_ppo_loss_and_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    transitions: Sequence[dict[str, Any]],
    cfg: CoopRewardConfig,
    device: torch.device,
    *,
    ppo_epochs: int = 4,
    minibatch_size: int = 256,
    action_alpha: float = 1.0,
    fixed_minibatches_per_epoch: int | None = None,
) -> dict[str, float]:
    """在收集的多座轨迹上执行 GAE(gamma=0.998, lam=0.95) + 51-Bin HL-Gauss 价值更新 + 屏蔽失误队友梯度的联合 PPO 更新."""
    if not transitions:
        return {"loss": 0.0, "kl": 0.0, "val_loss": 0.0, "policy_steps": 0.0}

    n = len(transitions)
    max_a = max(int(len(t["base_logits"])) for t in transitions)

    # 1. 按 env_episode 分组逆序计算 GAE 与回报
    gamma = 0.998
    gae_lam = 0.95
    returns_np = np.zeros((n,), dtype=np.float32)
    adv_np = np.zeros((n,), dtype=np.float32)

    by_ep: dict[int, list[int]] = {}
    for idx, t in enumerate(transitions):
        by_ep.setdefault(int(t["ep_uid"]), []).append(idx)

    for _, idxs in by_ep.items():
        gae = 0.0
        for pos in range(len(idxs) - 1, -1, -1):
            cur_i = idxs[pos]
            tr = transitions[cur_i]
            r = float(tr["reward"])
            v = float(tr["old_value"])
            done = bool(tr["done"])
            next_v = 0.0 if (done or pos == len(idxs) - 1) else float(transitions[idxs[pos + 1]]["old_value"])
            delta = r + (0.0 if done else gamma * next_v) - v
            gae = delta + (0.0 if done else gamma * gae_lam * gae)
            adv_np[cur_i] = float(gae)
            returns_np[cur_i] = float(gae + v)

    # 拼装张量
    raw_mod = model.module if hasattr(model, "module") else model
    d_model = int(raw_mod.d_model)
    mem_dim = int(raw_mod.mem_dim)

    seat_g_t = np.zeros((n, 4, d_model), dtype=np.float32)
    seat_cid_t = np.zeros((n, 4), dtype=np.int64)
    seat_f_t = np.zeros((n, 4, SEAT_FEAT_DIM), dtype=np.float32)
    seat_m_t = np.zeros((n, 4), dtype=bool)
    team_f_t = np.zeros((n, TEAM_FEAT_DIM), dtype=np.float32)
    act_f_t = np.zeros((n, max_a, ACT_FEAT_DIM), dtype=np.float32)
    act_s_t = np.zeros((n, max_a), dtype=np.int64)
    act_tg_t = np.full((n, max_a), -1, dtype=np.int64)
    act_m_t = np.zeros((n, max_a), dtype=bool)
    base_lg_t = np.full((n, max_a), -1e9, dtype=np.float32)
    h_mac_t = np.zeros((n, mem_dim), dtype=np.float32)
    h_mic_t = np.zeros((n, mem_dim), dtype=np.float32)
    in_comb_t = np.zeros((n,), dtype=bool)
    tau_t = np.ones((n,), dtype=np.float32)
    chosen_t = np.zeros((n,), dtype=np.int64)
    old_lp_t = np.zeros((n,), dtype=np.float32)
    policy_valid_t = np.ones((n,), dtype=bool)
    base_pwin_lg_t = np.zeros((n,), dtype=np.float32)
    ep_won_t = np.zeros((n,), dtype=np.float32)

    for i, tr in enumerate(transitions):
        na = len(tr["base_logits"])
        seat_g_t[i] = tr["seat_g"]
        seat_cid_t[i] = tr["seat_char_ids"]
        seat_f_t[i] = tr["seat_feats"]
        seat_m_t[i] = tr["seat_mask"]
        team_f_t[i] = tr["team_feats"]
        act_f_t[i, :na] = tr["act_feats"]
        act_s_t[i, :na] = tr["act_seats"]
        act_tg_t[i, :na] = tr["act_tgts"]
        blg = np.asarray(tr["base_logits"], dtype=np.float32)
        fin = np.isfinite(blg)
        act_m_t[i, :na] = fin
        base_lg_t[i, :na] = np.where(fin, blg, -1e9)
        h_mac_t[i] = tr["h_macro"]
        h_mic_t[i] = tr["h_micro"]
        in_comb_t[i] = bool(tr["in_combat"])
        tau_t[i] = max(0.05, float(tr.get("tau", 1.0)))
        chosen_t[i] = int(tr["action"])
        old_lp_t[i] = float(tr["old_logp"])
        # 屏蔽模拟失误人类队友的动作步梯度 + 单合法动作无选择步
        policy_valid_t[i] = (not bool(tr.get("is_noisy_partner", False))) and (int(fin.sum()) >= 2)
        p0 = float(np.clip(tr.get("base_pwin", 0.5), 1e-4, 1.0 - 1e-4))
        base_pwin_lg_t[i] = math.log(p0 / (1.0 - p0))
        ep_won_t[i] = float(tr.get("ep_won", 0.5))

    # 仅在有效策略步上标准化 Advantage
    if bool(policy_valid_t.any()):
        v_adv = adv_np[policy_valid_t]
        adv_np = (adv_np - float(v_adv.mean())) / float(v_adv.std() + 1e-6)
    else:
        adv_np = (adv_np - float(adv_np.mean())) / float(adv_np.std() + 1e-6)

    T_seat_g = torch.from_numpy(seat_g_t).to(device)
    T_seat_cid = torch.from_numpy(seat_cid_t).to(device)
    T_seat_f = torch.from_numpy(seat_f_t).to(device)
    T_seat_m = torch.from_numpy(seat_m_t).to(device)
    T_team_f = torch.from_numpy(team_f_t).to(device)
    T_act_f = torch.from_numpy(act_f_t).to(device)
    T_act_s = torch.from_numpy(act_s_t).to(device)
    T_act_tg = torch.from_numpy(act_tg_t).to(device)
    T_act_m = torch.from_numpy(act_m_t).to(device)
    T_base_lg = torch.from_numpy(base_lg_t).to(device)
    T_hmac = torch.from_numpy(h_mac_t).to(device)
    T_hmic = torch.from_numpy(h_mic_t).to(device)
    T_inc = torch.from_numpy(in_comb_t).to(device)
    T_tau = torch.from_numpy(tau_t).to(device)
    T_chosen = torch.from_numpy(chosen_t).to(device)
    T_old_lp = torch.from_numpy(old_lp_t).to(device)
    T_pol_mask = torch.from_numpy(policy_valid_t).to(device)
    T_adv = torch.from_numpy(adv_np).to(device)
    T_ret = torch.from_numpy(returns_np).to(device)
    T_bpwin_lg = torch.from_numpy(base_pwin_lg_t).to(device)
    T_won = torch.from_numpy(ep_won_t).to(device)

    model.train()
    rng_perm = torch.Generator(device="cpu")
    rng_perm.manual_seed(202612 + n)

    tot_loss, tot_kl, tot_vloss, n_mb = 0.0, 0.0, 0.0, 0
    val_edges = raw_mod.val_edges

    num_mbs = (
        int(fixed_minibatches_per_epoch)
        if (fixed_minibatches_per_epoch is not None and fixed_minibatches_per_epoch > 0)
        else max(1, (n + minibatch_size - 1) // minibatch_size)
    )
    for _ in range(ppo_epochs):
        perm = torch.randperm(n, generator=rng_perm).to(device)
        if num_mbs * minibatch_size > n:
            reps = (num_mbs * minibatch_size + n - 1) // n
            perm = perm.repeat(reps)
        for mb_idx in range(num_mbs):
            lo = mb_idx * minibatch_size
            mb = perm[lo : min(len(perm), lo + minibatch_size)]
            out = model(
                T_seat_g[mb],
                T_seat_cid[mb],
                T_seat_f[mb],
                T_seat_m[mb],
                T_team_f[mb],
                T_act_f[mb],
                T_act_s[mb],
                T_act_tg[mb],
                T_act_m[mb],
                T_hmac[mb],
                T_hmic[mb],
                T_inc[mb],
            )
            tau_mb = T_tau[mb].unsqueeze(1)
            joint_lg = ((T_base_lg[mb] + action_alpha * out["delta_logits"]) / tau_mb).masked_fill(~T_act_m[mb], -1e9)
            log_probs = F.log_softmax(joint_lg, dim=-1)
            probs = log_probs.exp()

            base_lp = F.log_softmax((T_base_lg[mb] / tau_mb).masked_fill(~T_act_m[mb], -1e9), dim=-1)
            kl_per = (probs * (log_probs - base_lp)).sum(dim=-1)
            ent_per = -(probs * log_probs * T_act_m[mb].float()).sum(dim=-1)

            chosen_lp = log_probs.gather(1, T_chosen[mb].unsqueeze(1)).squeeze(1)
            ratio = torch.exp((chosen_lp - T_old_lp[mb]).clamp(-6.0, 6.0))
            adv_mb = T_adv[mb]
            surr1 = ratio * adv_mb
            surr2 = torch.clamp(ratio, 1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_mb
            pol_surr = -torch.minimum(surr1, surr2)

            ent_w = torch.where(T_inc[mb], cfg.combat_ent_coef, cfg.macro_ent_coef)
            pm = T_pol_mask[mb].float()
            pm_denom = pm.sum().clamp_min(1.0)

            pol_loss = ((pol_surr - ent_w * ent_per + cfg.kl_coef * kl_per) * pm).sum() / pm_denom

            # 51-Bin HL-Gauss 团队价值交叉熵损失 (全步更新)
            target_probs = hl_gauss_target_probs(
                T_ret[mb], val_edges, raw_mod.value_vmin, raw_mod.value_vmax, raw_mod.value_sigma
            )
            val_logp = F.log_softmax(out["val_logits"].float(), dim=-1)
            val_loss = -(target_probs * val_logp).sum(dim=-1).mean()

            # 团队胜率辅助 BCE 损失
            pwin_loss = F.binary_cross_entropy_with_logits(T_bpwin_lg[mb] + out["pwin_delta"].float(), T_won[mb])

            # 确保 DDP 下所有参数均参与计算图 (0 * sum 防止极端全单步 minibatch 出现 unused parameter)
            zero_touch = 0.0 * sum(p.sum() for p in model.parameters())
            loss = pol_loss + cfg.vf_coef * val_loss + cfg.pwin_coef * pwin_loss + zero_touch

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot_loss += float(loss.detach().item())
            tot_kl += float(((kl_per * pm).sum() / pm_denom).detach().item())
            tot_vloss += float(val_loss.detach().item())
            n_mb += 1

    model.eval()
    return {
        "loss": round(tot_loss / max(1, n_mb), 5),
        "kl": round(tot_kl / max(1, n_mb), 5),
        "val_loss": round(tot_vloss / max(1, n_mb), 5),
        "policy_steps": float(policy_valid_t.sum()),
    }


def _swap_seat_col_0_and_s(col_arr: np.ndarray, ego_seat: int) -> None:
    """将整型列中的座位号 0 与 ego_seat 原地对调 (保留 -1 敌人与其余队友座位号不变)."""
    m0 = col_arr == 0
    ms = col_arr == ego_seat
    col_arr[m0] = ego_seat
    col_arr[ms] = 0


def _swap_bit_pair_inplace(flags_arr: np.ndarray, bit0: int, bits: int) -> None:
    """将整型位掩码列中的 bit0 与 bits 原地对调."""
    b0 = (flags_arr >> bit0) & 1
    bs = (flags_arr >> bits) & 1
    diff = b0 ^ bs
    if bool(np.any(diff != 0)):
        flags_arr ^= (diff << bit0) | (diff << bits)


def ego_canonicalize_frame_for_seat(
    fr: Any,
    ego_seat: int,
    mend_key_id: int,
    schema_mod: Any,
) -> Any:
    """将多座联机 Frame 无损转换为 ego_seat 的第一主视角 (Seat-0 / 1P 分布对齐) Frame.

    核心保证:
      1. 所有表 (CREATURES / CARDS / RELICS / POTIONS / OPTIONS / MAP_NODES / ACTIONS) 的行顺序与行数 100% 不变,
         一切跨表行指针 (SRC_ROW / TGT_ROW / OWNER_ROW / LINK_ROW / REF_ROW / APPLIER_ROW) 与动作下标 100% 恒等有效;
      2. GLOBAL 写入 ACTING_SEAT=0, N_SEATS=1, PLAYERS_ALIVE=ego_alive, 消除 COMBAT 下 ACTING_SEAT=-1 导致的
         ClassControl / Calc6 误读 0 号位手牌与未训练 p:seat=0 / p:n_seats=2..4 分布偏移;
      3. 当 ego_seat > 0 时, 对调 Table.SEATS 第 0 行与第 ego_seat 行, 并在所有含 SEAT 列的表以及
         INTENTS.DMG_SEAT{0<->s}、FORECAST.DMG_SEAT{0<->s}、投票位、火堆 MEND 目标位上精确对调 0 <-> ego_seat;
      4. 屏蔽非主视角座位在 TURN / TURN_CALC6 / POT_CALC / CARD_X_CALC trailer 表中的子行, 杜绝 RelicMech 与 Calc5/6
         把 4 个玩家的承伤/药水/算子特征累加到主视角 GLOBAL 上.
    """
    G = schema_mod.G
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    CreatureCol = schema_mod.CreatureCol
    RelicCol = schema_mod.RelicCol
    PotionCol = schema_mod.PotionCol
    OrbCol = schema_mod.OrbCol
    ArrowCol = schema_mod.ArrowCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    MapNodeCol = schema_mod.MapNodeCol
    ActionCol = schema_mod.ActionCol
    IntentCol = schema_mod.IntentCol
    ForecastCol = schema_mod.ForecastCol
    Kind = schema_mod.Kind

    n_seats = int(fr.gvals[G.N_SEATS]) if len(fr.gvals) > int(G.N_SEATS) else 1
    acting_raw = int(fr.gvals[G.ACTING_SEAT]) if len(fr.gvals) > int(G.ACTING_SEAT) else 0
    if n_seats <= 1 and ego_seat == 0 and acting_raw == 0:
        return fr

    word_bytes = int(schema_mod.WORD)
    glob_w0 = int(schema_mod.GLOBAL_OFFSET) // word_bytes
    glob_len = int(schema_mod.GLOBAL_LEN)
    n_cols = schema_mod.N_COLS

    buf = bytearray(fr.payload)
    w = np.frombuffer(buf, dtype="<i4")
    g = w[glob_w0 : glob_w0 + glob_len]

    t_seats = int(Table.SEATS)
    ns_rows, ns_off = int(fr.rows[t_seats]), int(fr.offsets[t_seats])
    ego_cre_row = -1
    ego_alive = 1
    if ns_rows > 0 and 0 <= ego_seat < ns_rows:
        seats_tbl = w[ns_off : ns_off + ns_rows * int(n_cols[t_seats])].reshape(ns_rows, int(n_cols[t_seats]))
        ego_cre_row = int(seats_tbl[ego_seat, int(SeatCol.CREATURE_ROW)])
        ego_alive = 1 if int(seats_tbl[ego_seat, int(SeatCol.ALIVE)]) > 0 else 0
        if ego_seat > 0:
            tmp_row = seats_tbl[0].copy()
            seats_tbl[0] = seats_tbl[ego_seat]
            seats_tbl[ego_seat] = tmp_row
            seats_tbl[0, int(SeatCol.SEAT)] = 0
            seats_tbl[ego_seat, int(SeatCol.SEAT)] = ego_seat

    g[int(G.ACTING_SEAT)] = 0
    g[int(G.N_SEATS)] = 1
    if len(g) > int(G.PLAYERS_ALIVE):
        g[int(G.PLAYERS_ALIVE)] = ego_alive

    if ego_seat > 0:
        s0_scr, ss_scr = int(G.SEAT_SCREEN0), int(G.SEAT_SCREEN0) + ego_seat
        s0_sts, ss_sts = int(G.SEAT_STATUS0), int(G.SEAT_STATUS0) + ego_seat
        g[s0_scr], g[ss_scr] = int(g[ss_scr]), int(g[s0_scr])
        g[s0_sts], g[ss_sts] = int(g[ss_sts]), int(g[s0_sts])

        for t_enum, c_enum in (
            (Table.CARDS, CardCol.SEAT),
            (Table.CREATURES, CreatureCol.SEAT),
            (Table.RELICS, RelicCol.SEAT),
            (Table.POTIONS, PotionCol.SEAT),
            (Table.ORBS, OrbCol.SEAT),
            (Table.ARROWS, ArrowCol.SEAT),
            (Table.OPTIONS, OptionCol.SEAT),
            (Table.ACTIONS, ActionCol.SEAT),
        ):
            ti = int(t_enum)
            nr, off = int(fr.rows[ti]), int(fr.offsets[ti])
            if nr > 0:
                nc = int(n_cols[ti])
                tbl = w[off : off + nr * nc].reshape(nr, nc)
                _swap_seat_col_0_and_s(tbl[:, int(c_enum)], ego_seat)

        # 对调 OPTIONS 与 MAP_NODES 中的座位投票位掩码
        t_opt = int(Table.OPTIONS)
        nr_opt, off_opt = int(fr.rows[t_opt]), int(fr.offsets[t_opt])
        opt_tbl = None
        if nr_opt > 0:
            nc_opt = int(n_cols[t_opt])
            opt_tbl = w[off_opt : off_opt + nr_opt * nc_opt].reshape(nr_opt, nc_opt)
            _swap_bit_pair_inplace(opt_tbl[:, int(OptionCol.FLAGS)], 7, 7 + ego_seat)

        t_mn = int(Table.MAP_NODES)
        nr_mn, off_mn = int(fr.rows[t_mn]), int(fr.offsets[t_mn])
        if nr_mn > 0:
            nc_mn = int(n_cols[t_mn])
            mn_tbl = w[off_mn : off_mn + nr_mn * nc_mn].reshape(nr_mn, nc_mn)
            _swap_bit_pair_inplace(mn_tbl[:, int(MapNodeCol.FLAGS)], 4, 4 + ego_seat)

        # 火堆 MEND 动作的 AUX 列存放目标队友座位号, 需同步对调 0 <-> ego_seat 以满足 target != seat
        if int(g[int(G.KIND)]) == int(Kind.REST) and opt_tbl is not None:
            t_act = int(Table.ACTIONS)
            nr_act, off_act = int(fr.rows[t_act]), int(fr.offsets[t_act])
            if nr_act > 0:
                nc_act = int(n_cols[t_act])
                act_tbl = w[off_act : off_act + nr_act * nc_act].reshape(nr_act, nc_act)
                for r_i in range(nr_act):
                    if int(act_tbl[r_i, int(ActionCol.SRC_TABLE)]) == t_opt:
                        sr = int(act_tbl[r_i, int(ActionCol.SRC_ROW)])
                        if 0 <= sr < nr_opt:
                            if (
                                int(opt_tbl[sr, int(OptionCol.KIND)]) == int(OptionKind.REST_OPTION)
                                and (mend_key_id < 0 or int(opt_tbl[sr, int(OptionCol.KEY_ID)]) == mend_key_id)
                            ):
                                aux_v = int(act_tbl[r_i, int(ActionCol.AUX)])
                                if aux_v == 0:
                                    act_tbl[r_i, int(ActionCol.AUX)] = ego_seat
                                elif aux_v == ego_seat:
                                    act_tbl[r_i, int(ActionCol.AUX)] = 0

        # 对调敌人意图 INTENTS 与未来预测 FORECAST 中针对座位 0 与座位 ego_seat 的预计伤害列
        t_int = int(Table.INTENTS)
        nr_int, off_int = int(fr.rows[t_int]), int(fr.offsets[t_int])
        if nr_int > 0:
            nc_int = int(n_cols[t_int])
            int_tbl = w[off_int : off_int + nr_int * nc_int].reshape(nr_int, nc_int)
            c0, cs = int(IntentCol.DMG_SEAT0), int(IntentCol.DMG_SEAT0) + ego_seat
            tmp_c = int_tbl[:, c0].copy()
            int_tbl[:, c0] = int_tbl[:, cs]
            int_tbl[:, cs] = tmp_c

        if getattr(fr, "fc_rows", -1) > 0 and getattr(fr, "fc_off", -1) >= 0:
            fc_nc = int(schema_mod.FORECAST_N_COLS)
            fc_tbl = w[fr.fc_off : fr.fc_off + fr.fc_rows * fc_nc].reshape(fr.fc_rows, fc_nc)
            c0, cs = int(ForecastCol.DMG_SEAT0), int(ForecastCol.DMG_SEAT0) + ego_seat
            tmp_fc = fc_tbl[:, c0].copy()
            fc_tbl[:, c0] = fc_tbl[:, cs]
            fc_tbl[:, cs] = tmp_fc

    # 隔离 Trailer 子表中的非主视角行 (即使 ego_seat == 0 在多座局中也有必要, 防止 4 人承伤/药水被累加到单人底座 GLOBAL!)
    if n_seats > 1 and ego_cre_row >= 0:
        cc_rows = getattr(fr, "cc_rows", None)
        cc_off = getattr(fr, "cc_off", None)
        if cc_rows is not None and cc_off is not None and cc_rows[0] > 0:
            tu_nc = int(schema_mod.CALC_N_COLS[0])
            tu_tbl = w[cc_off[0] : cc_off[0] + cc_rows[0] * tu_nc].reshape(cc_rows[0], tu_nc)
            for r_i in range(cc_rows[0]):
                if int(tu_tbl[r_i, 0]) != ego_cre_row:
                    tu_tbl[r_i, 0] = -4096
                    tu_tbl[r_i, 1:] = 0

        c6_rows = getattr(fr, "c6_rows", None)
        c6_off = getattr(fr, "c6_off", None)
        if c6_rows is not None and c6_off is not None and len(c6_rows) > 1 and c6_rows[1] > 0:
            tc6_nc = int(schema_mod.CALC6_N_COLS[1])
            tc6_tbl = w[c6_off[1] : c6_off[1] + c6_rows[1] * tc6_nc].reshape(c6_rows[1], tc6_nc)
            for r_i in range(c6_rows[1]):
                if int(tc6_tbl[r_i, 0]) != ego_cre_row:
                    tc6_tbl[r_i, 0] = -1
                    tc6_tbl[r_i, 1:] = 0

        c5_rows = getattr(fr, "c5_rows", None)
        c5_off = getattr(fr, "c5_off", None)
        if c5_rows is not None and c5_off is not None:
            # POT_CALC (k=0): 仅保留现属于 seat 0 的药水计算行
            t_pot = int(Table.POTIONS)
            nr_pot, off_pot = int(fr.rows[t_pot]), int(fr.offsets[t_pot])
            if c5_rows[0] > 0 and nr_pot >= 0:
                pot_nc = int(n_cols[t_pot])
                pot_tbl = w[off_pot : off_pot + nr_pot * pot_nc].reshape(nr_pot, pot_nc) if nr_pot > 0 else None
                pc_nc = int(schema_mod.CALC5_N_COLS[0])
                pc_tbl = w[c5_off[0] : c5_off[0] + c5_rows[0] * pc_nc].reshape(c5_rows[0], pc_nc)
                for r_i in range(c5_rows[0]):
                    opr = int(pc_tbl[r_i, 0])
                    if pot_tbl is None or not (0 <= opr < nr_pot) or int(pot_tbl[opr, int(PotionCol.SEAT)]) != 0:
                        pc_tbl[r_i, 0] = -1
                        pc_tbl[r_i, 1:] = 0
            # CARD_X_CALC (k=1): 仅保留现属于 seat 0 的 X 牌计算行
            t_crd = int(Table.CARDS)
            nr_crd, off_crd = int(fr.rows[t_crd]), int(fr.offsets[t_crd])
            if len(c5_rows) > 1 and c5_rows[1] > 0 and nr_crd >= 0:
                crd_nc = int(n_cols[t_crd])
                crd_tbl = w[off_crd : off_crd + nr_crd * crd_nc].reshape(nr_crd, crd_nc) if nr_crd > 0 else None
                cx_nc = int(schema_mod.CALC5_N_COLS[1])
                cx_tbl = w[c5_off[1] : c5_off[1] + c5_rows[1] * cx_nc].reshape(c5_rows[1], cx_nc)
                for r_i in range(c5_rows[1]):
                    ocr = int(cx_tbl[r_i, 0])
                    if crd_tbl is None or not (0 <= ocr < nr_crd) or int(crd_tbl[ocr, int(CardCol.SEAT)]) != 0:
                        cx_tbl[r_i, 0] = -1
                        cx_tbl[r_i, 1:] = 0

    ego_fr = copy.copy(fr)
    ego_fr.payload = bytes(buf)
    ego_fr._words = None
    ego_fr._glob = None
    ego_fr._gvals = None
    ego_fr._tables = None
    return ego_fr


def mask_non_ego_tokens_in_batch(
    batch: dict[str, torch.Tensor],
    layout: Any,
    ent_enum: Any,
    schema_mod: Any,
) -> None:
    """在 collate 后的 CPU Batch 上原地屏蔽非主视角队友的私有 Token (保留被主视角动作直接指向的友军目标 Token).

    这使得 27.86M 单人专职底座的自注意力序列 100% 回归纯净单人 Token 分布 (无百张队友手牌/遗物注意力稀释),
    同时对 AnyAlly 友军护盾/投药与火堆 MEND 的目标 Token 保持 100% 正常可见.
    """
    tok_mask = batch["tok_mask"]  # [B, T]
    B, T = tok_mask.shape
    BT = B * T
    if BT == 0:
        return
    Nk = int(batch["kid_mask"].shape[0])
    Nv = int(batch["var_mask"].shape[0])
    A = int(batch["act_mask"].shape[1])
    N = BT + Nk + Nv + B * A
    act_start = BT + Nk + Nv

    dest = batch["dest"]      # [M]
    types = batch["types"]    # [M]
    raw = batch["raw"]        # [M, W]
    rel = batch["rel"]        # [M, 3]

    s_seat = int(layout.slot(ent_enum.SEAT, schema_mod.SeatCol.SEAT))
    c_seat = int(layout.slot(ent_enum.CARD, schema_mod.CardCol.SEAT))
    r_seat = int(layout.slot(ent_enum.RELIC, schema_mod.RelicCol.SEAT))
    p_seat = int(layout.slot(ent_enum.POTION, schema_mod.PotionCol.SEAT))
    o_seat = int(layout.slot(ent_enum.ORB, schema_mod.OrbCol.SEAT))
    ar_seat = int(layout.slot(ent_enum.ARROW, schema_mod.ArrowCol.SEAT))
    cr_seat = int(layout.slot(ent_enum.CREATURE, schema_mod.CreatureCol.SEAT))
    a_seat = int(layout.slot(ent_enum.ACTION, schema_mod.ActionCol.SEAT))

    # 1. 收集主视角动作 (SEAT == 0) 直接引用的所有 Token (例如 AnyAlly 指向的队友 Creature 或 MEND 指向的队友 Seat)
    is_ego_act = (dest >= act_start) & (dest < N) & (types == int(ent_enum.ACTION)) & (raw[:, a_seat] == 0)
    protected_bt = torch.zeros((BT,), dtype=torch.bool)
    if bool(is_ego_act.any()):
        act_refs = rel[is_ego_act].reshape(-1)
        valid_refs = act_refs[(act_refs >= 0) & (act_refs < BT)]
        if valid_refs.numel() > 0:
            protected_bt[valid_refs] = True
    # 永远保护每个样本的 GLOBAL (t=0) 与 DECISION (t=1)
    b_arange = torch.arange(B, dtype=torch.long)
    protected_bt[b_arange * T] = True
    if T > 1:
        protected_bt[b_arange * T + 1] = True

    # 2. 识别所有属于队友 (SEAT != 0, 生物为 SEAT > 0 以保留 SEAT == -1 的全部敌人) 的私有 Token
    is_tok = (dest >= 0) & (dest < BT)
    non_ego_tok = is_tok & (
        ((types == int(ent_enum.SEAT)) & (raw[:, s_seat] != 0))
        | ((types == int(ent_enum.CARD)) & (raw[:, c_seat] != 0))
        | ((types == int(ent_enum.RELIC)) & (raw[:, r_seat] != 0))
        | ((types == int(ent_enum.POTION)) & (raw[:, p_seat] != 0))
        | ((types == int(ent_enum.ORB)) & (raw[:, o_seat] != 0))
        | ((types == int(ent_enum.ARROW)) & (raw[:, ar_seat] != 0))
        | ((types == int(ent_enum.CREATURE)) & (raw[:, cr_seat] > 0))
    )
    if not bool(non_ego_tok.any()):
        return

    cand_idx = torch.nonzero(non_ego_tok, as_tuple=False).squeeze(1)
    cand_bt = dest[cand_idx]
    to_drop_mask = ~protected_bt[cand_bt]
    if not bool(to_drop_mask.any()):
        return

    drop_m = cand_idx[to_drop_mask]
    drop_bt = cand_bt[to_drop_mask]

    masked_bt = torch.zeros((BT,), dtype=torch.bool)
    masked_bt[drop_bt] = True

    # 屏蔽注意力掩码并将被屏蔽的队友私有 Token 置为 PAD(0)
    tok_mask.view(-1)[drop_bt] = False
    types[drop_m] = 0
    raw[drop_m] = 0

    # 将依附于被屏蔽队友 Token 的子表行 (kids/vars) 同步导向 sink 行 N, 彻底消除残余散射
    is_kid_or_var = (dest >= BT) & (dest < act_start)
    rel0 = rel[:, 0]
    orphan_kids = is_kid_or_var & (rel0 >= 0) & (rel0 < BT)
    if bool(orphan_kids.any()):
        ok_idx = torch.nonzero(orphan_kids, as_tuple=False).squeeze(1)
        hit_masked = masked_bt[rel0[ok_idx]]
        if bool(hit_masked.any()):
            rm_k = ok_idx[hit_masked]
            types[rm_k] = 0
            raw[rm_k] = 0
            rel[rm_k] = N

