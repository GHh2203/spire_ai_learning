"""冲击 99%+ 胜率核心模块：确定性斩杀/存活微求解器 + 隐信息信念重采样风险厌恶搜索 (Determinized CVaR Search)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np


def cvar_risk_score(outcomes: Sequence[float] | np.ndarray, risk_weight: float = 0.45, alpha: float = 0.25) -> float:
    """计算期望均值与最差 alpha-分位条件风险价值 (CVaR) 的混合稳健得分.

    Score = (1 - risk_weight) * E[V] + risk_weight * E[V | V <= Quantile_alpha(V)]
    在高胜率爬塔 (冲击 99%+) 中，宁可选 100% 稳活掉 2 血的路线，也不选均值略高但 20% 鬼抽当场暴毙的路线。
    """
    arr = np.asarray(outcomes, dtype=np.float64)
    if arr.size == 0:
        return -1e9
    mean_v = float(arr.mean())
    sorted_v = np.sort(arr)
    k_worst = max(1, int(np.ceil(alpha * arr.size)))
    cvar_v = float(sorted_v[:k_worst].mean())
    return (1.0 - risk_weight) * mean_v + risk_weight * cvar_v


@dataclass(frozen=True)
class TacticalCard:
    name: str
    cost: int
    damage: int = 0
    block: int = 0
    draw: int = 0


@dataclass
class TacticalCombatSnapshot:
    """公平公开视野下的战斗快照：已知手牌、已知牌库顶 (占卜/预见)、以及无序剩余抽牌堆多重集."""

    player_hp: int
    player_block: int
    energy: int
    enemy_hp: int
    enemy_incoming_damage: int
    hand: tuple[TacticalCard, ...]
    known_draw_top: tuple[TacticalCard, ...]
    unordered_draw_pile: tuple[TacticalCard, ...]


class DeterminizedBeliefSearcher:
    """不偷看真实洗牌顺序的在线信念重采样搜索器 (L1 微求解器 + L2 K-平行宇宙 CVaR 推演)."""

    def __init__(self, n_determinizations: int = 16, risk_weight: float = 0.5, cvar_alpha: float = 0.25) -> None:
        self.n_determinizations = n_determinizations
        self.risk_weight = risk_weight
        self.cvar_alpha = cvar_alpha

    @staticmethod
    def _simulate_after_first_card(
        snap: TacticalCombatSnapshot,
        card_idx: int,
        sampled_draw_order: Sequence[TacticalCard],
    ) -> float:
        """执行第一步动作后，按确定化牌序抽牌并用贪心微求解完成当前回合结算，返回回合价值."""
        hp = snap.player_hp
        blk = snap.player_block
        en = snap.energy
        ehp = snap.enemy_hp
        hand = list(snap.hand)
        draw_queue = list(snap.known_draw_top) + list(sampled_draw_order)

        if 0 <= card_idx < len(hand):
            c = hand.pop(card_idx)
            if c.cost > en:
                return -10.0  # 非法动作
            en -= c.cost
            ehp -= c.damage
            blk += c.block
            for _ in range(c.draw):
                if draw_queue:
                    hand.append(draw_queue.pop(0))

        # 后续手牌微求解：注意 0 费牌 (如爪击) 在 en == 0 时依然合法可出！
        while ehp > 0:
            playable = [i for i, c in enumerate(hand) if c.cost <= en]
            if not playable:
                break
            total_avail_dmg = sum(hand[i].damage for i in playable if hand[i].cost == 0)
            best_i = max(
                playable,
                key=lambda i: (
                    1000.0 if (hand[i].damage + total_avail_dmg >= ehp) else 0.0,
                    min(max(0, snap.enemy_incoming_damage - blk), hand[i].block) * 2.5 + hand[i].damage,
                ),
            )
            c2 = hand.pop(best_i)
            en -= c2.cost
            ehp -= c2.damage
            blk += c2.block
            for _ in range(c2.draw):
                if draw_queue:
                    hand.append(draw_queue.pop(0))

        if ehp <= 0:
            return 1.0  # 当场斩杀获胜

        hp_loss = max(0, snap.enemy_incoming_damage - blk)
        if hp_loss >= hp:
            return -1.0  # 当场暴毙 (-1.0 重罚)

        survive_hp_ratio = (hp - hp_loss) / max(1.0, float(hp))
        enemy_kill_prog = 1.0 - max(0.0, float(ehp)) / max(1.0, float(snap.enemy_hp))
        return 0.4 * survive_hp_ratio + 0.3 * enemy_kill_prog

    def select_action(self, snap: TacticalCombatSnapshot, seed: int = 0) -> tuple[int, dict[str, object]]:
        """在合法手牌下标 [0..len(hand)-1] (以及 -1 代表直接结束回合) 中选出最稳健最优动作."""
        legal_indices = [i for i, c in enumerate(snap.hand) if c.cost <= snap.energy] + [-1]

        # L1 精确微求解器：检查是否存在不依赖未知抽牌 (draw=0 或仅用 known_draw_top) 即可 100% 当场斩杀的动作
        for idx in legal_indices:
            if idx >= 0 and snap.hand[idx].draw == 0:
                v_det = self._simulate_after_first_card(snap, idx, ())
                if v_det >= 1.0:
                    return idx, {"solver": "L1_guaranteed_lethal", "score": 1.0}

        # L2 K-平行宇宙隐信息重采样 + CVaR 风险厌恶打分
        rng = np.random.default_rng(seed)
        base_pool = list(snap.unordered_draw_pile)
        action_scores: dict[int, float] = {}
        action_means: dict[int, float] = {}
        action_worst: dict[int, float] = {}

        shuffles: list[list[TacticalCard]] = []
        for _ in range(self.n_determinizations):
            perm = list(base_pool)
            rng.shuffle(perm)
            shuffles.append(perm)

        for idx in legal_indices:
            vals = [self._simulate_after_first_card(snap, idx, perm) for perm in shuffles]
            action_scores[idx] = cvar_risk_score(vals, self.risk_weight, self.cvar_alpha)
            action_means[idx] = float(np.mean(vals))
            action_worst[idx] = float(np.min(vals))

        best_action = max(legal_indices, key=lambda a: action_scores[a])
        return best_action, {
            "solver": "L2_determinized_cvar",
            "scores": action_scores,
            "means": action_means,
            "worst_case": action_worst,
        }


def benchmark_belief_search_vs_mean_greedy(n_episodes: int = 200) -> dict[str, float]:
    """经典冲 99% 胜率残局基准测试：
    玩家剩 10 血、3 费，Boss 本回合即将重击 18 伤、剩 22 血：
      - 手牌 0 ('赌命过牌斩'): 2费打 10 抽 2 张；抽牌堆里有 3 张 '0费爪击(打12)' 和 2 张 '诅咒废牌(0伤)'。
        均值期望很高，但一旦连抽 2 张废牌（或只剩 1 费不够挡）就会当场暴毙 (死亡率 ~20%)！
      - 手牌 1 ('稳健冰河护盾'): 2费叠 15 甲 + 手牌 2 ('1费电击打6'): 100% 稳定只掉 0~3 血稳活进下回合必杀！
    对比只看期望均值的风险中性策略 vs Determinized CVaR 信念搜索的存活率。
    """
    gamble_card = TacticalCard("GAMBLE_DRAW_SLASH", cost=2, damage=10, block=0, draw=2)
    safe_glacier = TacticalCard("SAFE_GLACIER_WALL", cost=2, damage=0, block=15, draw=0)
    zap_poke = TacticalCard("ZAP_STRIKE", cost=1, damage=6, block=4, draw=0)

    claw = TacticalCard("ZERO_CLAW_12", cost=0, damage=12, block=0, draw=0)
    curse = TacticalCard("CURSE_CLUMSY", cost=9, damage=0, block=0, draw=0)
    # 3 张爪击 + 2 张诅咒：抽 2 张有 90% 概率至少抽到 1 张爪击当场斩杀 (+1.0)，但有 C(2,2)/C(5,2)=10% 概率连抽双诅咒当场暴毙 (-1.0)！
    # 风险中性均值 E[V] = 0.9*(+1.0) + 0.1*(-1.0) = +0.80 > 稳健冰河叠甲 (+0.48)，导致纯均值模型必赌、胜率锁死在 ~90%；
    # 而 CVaR 尾部风险信念搜索识别出最差 20% 分位的死亡风险，果断选择 100% 满挡稳活进下回合必杀！
    draw_multiset = (claw, claw, claw, curse, curse)

    mean_neutral_searcher = DeterminizedBeliefSearcher(n_determinizations=48, risk_weight=0.0)
    cvar_robust_searcher = DeterminizedBeliefSearcher(n_determinizations=48, risk_weight=0.80, cvar_alpha=0.05)

    rng = np.random.default_rng(2026)
    neutral_survive = 0
    cvar_survive = 0

    for ep in range(n_episodes):
        snap = TacticalCombatSnapshot(
            player_hp=8,
            player_block=0,
            energy=3,
            enemy_hp=22,
            enemy_incoming_damage=18,
            hand=(gamble_card, safe_glacier, zap_poke),
            known_draw_top=(),
            unordered_draw_pile=draw_multiset,
        )
        true_order = list(draw_multiset)
        rng.shuffle(true_order)

        a_neutral, _ = mean_neutral_searcher.select_action(snap, seed=100 + ep)
        a_cvar, _ = cvar_robust_searcher.select_action(snap, seed=100 + ep)

        v_true_neutral = DeterminizedBeliefSearcher._simulate_after_first_card(snap, a_neutral, true_order)
        v_true_cvar = DeterminizedBeliefSearcher._simulate_after_first_card(snap, a_cvar, true_order)

        if v_true_neutral > -0.99:
            neutral_survive += 1
        if v_true_cvar > -0.99:
            cvar_survive += 1

    return {
        "risk_neutral_survival_rate": round(neutral_survive / n_episodes, 4),
        "cvar_belief_search_survival_rate": round(cvar_survive / n_episodes, 4),
    }
