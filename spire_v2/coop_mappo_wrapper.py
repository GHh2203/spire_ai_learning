"""2~4 人多人联机协同爬塔 (Co-op MARL) 原型：自我中心座位对称编码 + 集中式团队 51 格 HL-Gauss 价值分布头."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def hl_gauss_target(returns: torch.Tensor, vmin: float = -0.5, vmax: float = 2.5, n_bins: int = 51, sigma: float = 0.05) -> torch.Tensor:
    """将连续团队回报标量投影为 HL-Gauss 高斯平滑直方图概率分布标签 (B, n_bins)."""
    edges = torch.linspace(vmin, vmax, n_bins + 1, device=returns.device, dtype=returns.dtype)
    clipped = returns.clamp(vmin, vmax).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - clipped) / (sigma * (2.0 ** 0.5))))
    probs = cdf[:, 1:] - cdf[:, :-1]
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class EgoCentricCoopPolicyNet(nn.Module):
    """
    支持 1~4 人联机合作的座位对称策略与团队分布价值网络 (Seat-Symmetric Ego-Centric MAPPO):
      1. 自我中心置换 (Ego-Centric Permutation):
         将当前行动玩家座位 acting_seat 移到 0 号位 (Ego)，其余队友放入无位置偏置的集合注意力槽位，
         保证任意调换队友座位顺序时，当前玩家的策略打分与全队联合估值严格不变 (置换不变性)！
      2. 跨队友手牌意图协同注意力 (Teammate Hand & Intent Cross-Attention):
         支持识别队友易伤铺垫、残血队友护甲支援 (mend_target) 与集火目标对齐。
      3. 团队共享 51 格 HL-Gauss 分布价值头 (Centralized Team Distributional Critic):
         以全队共同通关回报作为统一目标，消除抢金币/抢遗物的自私策略。
    """

    def __init__(
        self,
        seat_feat_dim: int = 24,
        global_feat_dim: int = 16,
        action_feat_dim: int = 24,
        d_model: int = 64,
        n_heads: int = 4,
        value_bins: int = 51,
        vmin: float = -0.5,
        vmax: float = 2.5,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.value_bins = value_bins
        self.register_buffer("bin_centers", torch.linspace(vmin, vmax, value_bins))

        self.ego_encoder = nn.Sequential(nn.Linear(seat_feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.ally_encoder = nn.Sequential(nn.Linear(seat_feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())
        self.global_encoder = nn.Sequential(nn.Linear(global_feat_dim, d_model), nn.LayerNorm(d_model), nn.GELU())

        # 无顺序位置编码的集合注意力：保证队友槽位 1..N-1 任意换座结果严格一致
        self.coop_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm2 = nn.LayerNorm(d_model)

        # 支持指向特定队友 (target_seat) 的指针动作打分头
        self.action_proj = nn.Sequential(nn.Linear(action_feat_dim, d_model), nn.GELU())
        self.pointer_scorer = nn.Sequential(
            nn.LayerNorm(d_model * 3),
            nn.Linear(d_model * 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

        # 集中式团队共享 51 格 HL-Gauss 价值分布头
        self.team_value_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, value_bins),
        )

    def forward(
        self,
        seat_feats: torch.Tensor,
        seat_alive_mask: torch.Tensor,
        acting_seat: torch.Tensor,
        global_feat: torch.Tensor,
        action_feats: torch.Tensor,
        action_target_seat: torch.Tensor,
        action_legal_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        参数:
          seat_feats        : (B, S, seat_feat_dim), S in [1..4]
          seat_alive_mask   : (B, S) bool, 存活玩家掩码
          acting_seat       : (B,) long, 当前正在决策的座位号
          global_feat       : (B, global_feat_dim) 场上怪物/楼层全局特征
          action_feats      : (B, A, action_feat_dim) 候选动作自身特征
          action_target_seat: (B, A) long, 若动作指向某位玩家则为对应座位号 0..S-1，否则为 -1
          action_legal_mask : (B, A) bool
        """
        b_sz, n_seats, _ = seat_feats.shape
        device = seat_feats.device

        # 1. 构建 Ego vs Ally 角色区分编码（不依赖座位编号 1/2/3 的绝对顺序！）
        ego_tokens = self.ego_encoder(seat_feats)
        ally_tokens = self.ally_encoder(seat_feats)

        seat_indices = torch.arange(n_seats, device=device).unsqueeze(0).expand(b_sz, n_seats)
        is_ego = seat_indices == acting_seat.unsqueeze(1)
        seat_tokens = torch.where(is_ego.unsqueeze(-1), ego_tokens, ally_tokens)

        g_tok = self.global_encoder(global_feat).unsqueeze(1)  # (B, 1, d)
        all_tokens = torch.cat([g_tok, seat_tokens], dim=1)  # (B, 1 + S, d)
        pad_mask = torch.cat(
            [torch.zeros(b_sz, 1, dtype=torch.bool, device=device), ~seat_alive_mask],
            dim=1,
        )

        # 2. 集合自注意力交互
        attn_out, _ = self.coop_attn(all_tokens, all_tokens, all_tokens, key_padding_mask=pad_mask, need_weights=False)
        h = self.norm1(all_tokens + attn_out)
        h = self.norm2(h + self.ffn(h))

        h_global = h[:, 0, :]  # (B, d)
        h_seats = h[:, 1:, :]  # (B, S, d)
        h_ego = h_seats[torch.arange(b_sz, device=device), acting_seat]  # (B, d)

        # 3. 动作指针打分 (自动抓出该动作指向的目标队友/自身 Token，例如支援护甲/治疗动作)
        a_emb = self.action_proj(action_feats)  # (B, A, d)
        has_seat_tgt = (action_target_seat >= 0) & (action_target_seat < n_seats)
        clamped_tgt = action_target_seat.clamp(0, n_seats - 1)
        batch_grid = torch.arange(b_sz, device=device).unsqueeze(1).expand_as(clamped_tgt)
        tgt_tok = torch.where(
            has_seat_tgt.unsqueeze(-1),
            h_seats[batch_grid, clamped_tgt],
            h_global.unsqueeze(1).expand_as(a_emb),
        )
        ego_exp = h_ego.unsqueeze(1).expand_as(a_emb)
        raw_logits = self.pointer_scorer(torch.cat([a_emb, ego_exp, tgt_tok], dim=-1)).squeeze(-1)
        masked_logits = raw_logits.masked_fill(~action_legal_mask, float("-inf"))

        # 4. 集中式团队联合价值分布 (对所有存活玩家的表示做置换不变平均池化 + 全局 Token)
        alive_f = seat_alive_mask.float().unsqueeze(-1)
        team_pool = (h_seats * alive_f).sum(dim=1) / alive_f.sum(dim=1).clamp_min(1.0)
        val_logits = self.team_value_head(torch.cat([h_global, team_pool], dim=-1))
        val_probs = F.softmax(val_logits, dim=-1)
        team_value = (val_probs * self.bin_centers.unsqueeze(0)).sum(dim=-1)

        return {
            "logits": masked_logits,
            "team_value": team_value,
            "team_value_logits": val_logits,
            "team_value_probs": val_probs,
        }
