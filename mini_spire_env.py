import copy
import random
import numpy as np

# 卡牌定义（id=0 留给“空槽位”）
CARD_INFO = {
    "打击": {"id": 1, "cost": 1, "damage": 6, "block": 0, "vuln": 0},
    "防御": {"id": 2, "cost": 1, "damage": 0, "block": 5, "vuln": 0},
    "痛击": {"id": 3, "cost": 2, "damage": 8, "block": 0, "vuln": 2},
}


class MiniSpireEnv:
    """
    遵循 Gymnasium 风格接口的迷你杀戮尖塔环境。
    - 动作空间: 离散 6 个动作 (0~4 打出对应槽位手牌, 5 结束回合)
    - 观测空间: 长度 27 的 float32 向量 (全部归一化到大约 0~1 之间，方便神经网络学习！)
    """

    ACTION_DIM = 6
    OBS_DIM = 27

    def __init__(self, max_turns=25):
        self.max_turns = max_turns
        self.reset()

    def clone(self):
        """克隆当前战斗状态（阶段 4 做决策时搜索会用到！）"""
        return copy.deepcopy(self)

    def reset(self, seed=None):
        if seed is not None:
            random.seed(seed)

        self.player_hp = 40
        self.player_max_hp = 40
        self.player_block = 0
        self.energy = 3

        self.enemy_hp = 42
        self.enemy_max_hp = 42
        self.enemy_block = 0
        self.enemy_vuln = 0

        self.turn = 1
        self.done = False
        self.won = False

        self.draw_pile = ["打击"] * 4 + ["防御"] * 4 + ["痛击"] * 2
        random.shuffle(self.draw_pile)
        self.discard_pile = []
        self.hand = []

        self._draw_cards(5)
        self._roll_enemy_intent()
        return self._get_obs(), {"action_mask": self.get_action_mask(), "won": False}

    def _draw_cards(self, n):
        for _ in range(n):
            if not self.draw_pile:
                if not self.discard_pile:
                    break
                self.draw_pile = self.discard_pile[:]
                self.discard_pile = []
                random.shuffle(self.draw_pile)
            self.hand.append(self.draw_pile.pop())

    def _roll_enemy_intent(self):
        if random.random() < 0.65:
            self.enemy_intent_type = "attack"
            self.enemy_intent_dmg = random.randint(10, 14)
        else:
            self.enemy_intent_type = "defend"
            self.enemy_intent_dmg = 0

    def get_action_mask(self):
        mask = np.zeros(self.ACTION_DIM, dtype=np.bool_)
        for i in range(min(len(self.hand), 5)):
            if self.energy >= CARD_INFO[self.hand[i]]["cost"]:
                mask[i] = True
        mask[5] = True
        return mask

    def _get_obs(self):
        """
        把当前牌局翻译成长度 27 的数字向量：
        - [0..6] 全局状态（7维）：玩家血量比、玩家格挡、能量、敌人血量比、敌人格挡、敌人易伤、敌人意图伤害
        - [7..26] 5 个手牌槽位，每个槽位 4 维（共 20 维）：
            [是否打击, 是否防御, 是否痛击, 考虑易伤后的“计算伤害”(Computed Consequence)]
        """
        obs = np.zeros(self.OBS_DIM, dtype=np.float32)
        obs[0] = self.player_hp / self.player_max_hp
        obs[1] = min(self.player_block, 30) / 30.0
        obs[2] = self.energy / 3.0
        obs[3] = self.enemy_hp / self.enemy_max_hp
        obs[4] = min(self.enemy_block, 20) / 20.0
        obs[5] = min(self.enemy_vuln, 5) / 5.0
        obs[6] = self.enemy_intent_dmg / 20.0

        # 编码 5 个手牌槽位（借鉴 AlphaDefect 的“实体 + 计算后果”思想）
        for i in range(min(len(self.hand), 5)):
            card_name = self.hand[i]
            card = CARD_INFO[card_name]
            base = 7 + i * 4
            if card_name == "打击":
                obs[base + 0] = 1.0
            elif card_name == "防御":
                obs[base + 1] = 1.0
            elif card_name == "痛击":
                obs[base + 2] = 1.0
            # 计算后果：考虑敌人易伤后，这张牌此刻打出去实际能打多少点伤害
            effective_dmg = card["damage"] * (1.5 if self.enemy_vuln > 0 else 1.0)
            obs[base + 3] = effective_dmg / 15.0

        return obs

    def step(self, action):
        assert not self.done, "战斗已结束，请先 reset()"
        mask = self.get_action_mask()
        if not mask[action]:
            raise ValueError(f"非法动作 {action}，mask={mask}")

        reward = 0.0
        truncated = False

        if action < 5:
            card_name = self.hand.pop(action)
            card = CARD_INFO[card_name]
            self.energy -= card["cost"]
            self.player_block += card["block"]

            if card["damage"] > 0:
                dmg = int(card["damage"] * (1.5 if self.enemy_vuln > 0 else 1.0))
                blocked = min(self.enemy_block, dmg)
                self.enemy_block -= blocked
                hp_dmg = dmg - blocked
                self.enemy_hp -= hp_dmg
                reward += hp_dmg * 0.02

            if card["vuln"] > 0:
                self.enemy_vuln += card["vuln"]

            self.discard_pile.append(card_name)

            if self.enemy_hp <= 0:
                self.enemy_hp = 0
                self.done = True
                self.won = True
                reward += 1.0 + 0.5 * (self.player_hp / self.player_max_hp)
        else:
            self.discard_pile.extend(self.hand)
            self.hand = []

            self.enemy_block = 0
            if self.enemy_intent_type == "attack":
                dmg = self.enemy_intent_dmg
                hp_loss = max(0, dmg - self.player_block)
                self.player_hp -= hp_loss
                reward -= hp_loss * 0.03
            else:
                self.enemy_block += 6

            if self.enemy_vuln > 0:
                self.enemy_vuln -= 1

            if self.player_hp <= 0:
                self.player_hp = 0
                self.done = True
                self.won = False
                reward -= 1.0
            elif self.turn >= self.max_turns:
                self.done = True
                self.won = False
                truncated = True
                reward -= 0.5
            else:
                self.turn += 1
                self.player_block = 0
                self.energy = 3
                self._draw_cards(5)
                self._roll_enemy_intent()

        info = {"action_mask": self.get_action_mask(), "won": self.won}
        return self._get_obs(), float(reward), self.done, truncated, info
