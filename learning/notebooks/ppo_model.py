import torch
import torch.nn as nn
from torch.distributions import Categorical


class SpireActorCritic(nn.Module):
    """极简版 Actor-Critic 神经网络（支持动作掩码）"""

    def __init__(self, obs_dim=27, action_dim=6, hidden_dim=64):
        super().__init__()
        # 共享身体：读懂当前局面
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        # 策略头（Actor）：决定出哪张牌
        self.policy_head = nn.Linear(hidden_dim, action_dim)
        # 价值头（Critic）：评估当前局势好不好
        self.value_head = nn.Linear(hidden_dim, 1)

    def forward(self, obs, action_mask=None):
        feat = self.backbone(obs)
        logits = self.policy_head(feat)
        value = self.value_head(feat).squeeze(-1)

        # 动作掩码：把所有非法动作的 logit 设为极小值，Softmax 后概率为 0
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask, -1e9)

        return logits, value

    def get_action_and_value(self, obs, action_mask, action=None, deterministic=False):
        logits, value = self.forward(obs, action_mask)
        dist = Categorical(logits=logits)
        if action is None:
            if deterministic:
                action = torch.argmax(logits, dim=-1)  # 推理/考试时选概率最大的（贪心）
            else:
                action = dist.sample()                 # 训练时按概率采样（保持探索）
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value
