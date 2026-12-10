"""层级 2 & 3 核心神经网络：双时钟 GRU (Macro+Micro) + 未来世界模型预测反哺 (Predict-then-Act)."""
from __future__ import annotations

import torch
import torch.nn as nn


class SpireTemporalPredictorNet(nn.Module):
    """
    三合一时空预测决策网络：
      • macro_gru       : 慢时钟（每层跳动），维护当局成长轨迹与目标锚点意图
      • micro_gru       : 快时钟（每步跳动），锁定本场我方出牌序列与怪物周期规律
      • future_predictor: 先预测未来物理结果 [停手掉血, 下回合继承能量, 球被动伤害, Boss大招预警]
      • policy / value  : 显式吃进 [局势表征 s_t | 未来预期 p_future] 做零伏笔决策！
    """

    def __init__(
        self,
        obs_dim: int = 87,
        micro_evt_dim: int = 12,
        macro_dim: int = 36,
        action_dim: int = 8,
        use_temporal_and_predictor: bool = True,
    ) -> None:
        super().__init__()
        self.use_v2 = use_temporal_and_predictor
        self.macro_hidden_dim = 24
        self.micro_hidden_dim = 32

        self.macro_gru = nn.GRUCell(macro_dim, self.macro_hidden_dim)
        self.micro_gru = nn.GRUCell(micro_evt_dim, self.micro_hidden_dim)

        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, 96),
            nn.GELU(),
            nn.LayerNorm(96),
        )

        trunk_in = 96 + (self.macro_hidden_dim + self.micro_hidden_dim if self.use_v2 else 0)
        self.trunk = nn.Sequential(
            nn.Linear(trunk_in, 64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.GELU(),
        )

        self.future_predictor = nn.Sequential(
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 4),
        )

        head_in = 64 + (4 if self.use_v2 else 0)
        self.policy_head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Linear(64, action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(head_in, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def init_memories(self, batch_size: int = 1, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.macro_hidden_dim, device=device),
            torch.zeros(batch_size, self.micro_hidden_dim, device=device),
        )

    def forward_step(
        self,
        curr_obs: torch.Tensor,
        micro_evt: torch.Tensor,
        macro_vec: torch.Tensor,
        action_mask: torch.Tensor,
        h_macro: torch.Tensor,
        h_micro: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        obs_feat = self.obs_encoder(curr_obs)
        if self.use_v2:
            new_h_macro = self.macro_gru(macro_vec, h_macro)
            new_h_micro = self.micro_gru(micro_evt, h_micro)
            s_t = self.trunk(torch.cat([obs_feat, new_h_macro, new_h_micro], dim=-1))
            raw_pred = self.future_predictor(s_t)
            pred_future = torch.cat(
                [torch.sigmoid(raw_pred[:, :3]) * 1.2, torch.sigmoid(raw_pred[:, 3:4])],
                dim=-1,
            )
            decision_feat = torch.cat([s_t, pred_future.detach()], dim=-1)
        else:
            new_h_macro, new_h_micro = h_macro, h_micro
            s_t = self.trunk(obs_feat)
            pred_future = torch.zeros(curr_obs.shape[0], 4, device=curr_obs.device)
            decision_feat = s_t

        logits = self.policy_head(decision_feat).masked_fill(~action_mask, -1e9)
        value = self.value_head(decision_feat).squeeze(-1)
        return logits, value, pred_future, new_h_macro, new_h_micro
