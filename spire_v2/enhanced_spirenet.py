"""直接在 SpireAdvisor 原生 SpireNet (Entity Transformer) 架构上挂载零门控残差增强模块 (EnhancedSpireNetV2)."""
from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn


class EnhancedSpireNetV2(nn.Module):
    """
    基于 SpireAdvisor 原版 SpireNet 的同架构零门控残差增强模型：
      • 底层主干 (100% 复用原版)：SpireAdvisor 的 FeatureDecoder + StaticPrior + FiLM Entity Transformer + Pointer Head + 51格价值头
      • 增强层 1 (双时钟记忆)  ：Macro-GRU (慢时钟锚点战略记忆) + Micro-GRU (快时钟跨帧序列记忆，挂在 SpireNet 的 0号 GLOBAL Token 上)
      • 增强层 2 (未来预测反哺)：FutureFramePredictor 自监督预测下一帧 [停手掉血, 下回合继承能量, 球被动伤害, Boss周期重击预警]，并执行 Predict-then-Act 反哺
      • 增强层 3 (多流派锚点残差)：将每个候选动作在 SpireNet 中的源实体 Token 与 [记忆上下文 | 未来预测 | 流派协同偏置] 融合，经零初始化层叠加 Δlogits 与 Δvalue

    零初始化保证 (Bit-Exact Parity at Step 0)：
      刚挂载或刚加载官方 .pt 权重时，Δlogits == 0 且 Δvalue == 0，输出与原版 SpireAdvisor 逐比特 100% 一致，可无损热升级！
    """

    def __init__(
        self,
        base_spirenet: nn.Module,
        macro_ctx_dim: int = 36,
        micro_evt_dim: int = 8,
        d_macro: int = 24,
        d_micro: int = 32,
    ) -> None:
        super().__init__()
        self.base_net = base_spirenet
        d_model = int(base_spirenet.config.d_model)
        self.d_model = d_model
        self.d_macro = d_macro
        self.d_micro = d_micro

        # 1. 快慢双时钟循环记忆
        self.macro_gru = nn.GRUCell(macro_ctx_dim, d_macro)
        self.micro_gru = nn.GRUCell(d_model + micro_evt_dim, d_micro)

        ctx_dim = d_model + d_macro + d_micro

        # 2. 自监督未来帧世界模型预测头: [停手掉血, 下回合继承能量, 球被动伤害, Boss下回合重击概率]
        self.future_head = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, 48),
            nn.GELU(),
            nn.Linear(48, 4),
        )

        # 3. Predict-then-Act 零初始化指针动作残差头 (融合 SpireNet 源实体 Token + 时空上下文 + 未来预测 + 流派协同分)
        act_in_dim = d_model + ctx_dim + 4 + 1
        self.act_res_hidden = nn.Sequential(
            nn.LayerNorm(act_in_dim),
            nn.Linear(act_in_dim, 64),
            nn.GELU(),
        )
        self.act_res_out = nn.Linear(64, 1)
        nn.init.zeros_(self.act_res_out.weight)
        nn.init.zeros_(self.act_res_out.bias)

        # 4. 零初始化局势价值残差头
        val_in_dim = ctx_dim + 4
        self.val_res_hidden = nn.Sequential(
            nn.LayerNorm(val_in_dim),
            nn.Linear(val_in_dim, 48),
            nn.GELU(),
        )
        self.val_res_out = nn.Linear(48, 1)
        nn.init.zeros_(self.val_res_out.weight)
        nn.init.zeros_(self.val_res_out.bias)

    def init_memories(
        self, batch_size: int = 1, device: torch.device | str = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d_macro, device=device),
            torch.zeros(batch_size, self.d_micro, device=device),
        )

    def _extract_action_source_tokens(self, batch: dict[str, Any], h_tokens: torch.Tensor) -> torch.Tensor:
        """直接顺着 SpireAdvisor 原生 Batch['rel'] 指针，抓出每个候选动作对应的 SpireNet 源实体 Token (B, A, d_model)."""
        b_sz, t_len, d = h_tokens.shape
        a_len = batch["act_mask"].shape[1]
        nk = batch["kid_mask"].shape[0]
        nv = batch["var_mask"].shape[0]
        bt = b_sz * t_len
        a0 = bt + nk + nv
        n_total = a0 + b_sz * a_len

        full_r0 = torch.full((n_total + 2,), bt, dtype=torch.long, device=h_tokens.device)
        full_r0.index_copy_(0, batch["dest"], batch["rel"][:, 0])
        act_src = full_r0[a0:n_total]  # (B * A,)
        valid = act_src < bt
        h_flat = h_tokens.reshape(bt, d)
        gathered = h_flat[act_src.clamp(0, bt - 1)]
        src_tok = torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return src_tok.view(b_sz, a_len, d)

    def forward_enhanced(
        self,
        batch: dict[str, Any],
        macro_ctx: torch.Tensor,
        micro_evt: torch.Tensor,
        h_macro: torch.Tensor,
        h_micro: torch.Tensor,
        action_anchor_bias: torch.Tensor | None = None,
        update_macro_clock: bool | torch.Tensor = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        在原版 SpireNet._forward(batch) 之上执行三层时空记忆与未来预测反哺增强。
        支持标量 bool 或逐样本 (B,) bool Tensor 的 update_macro_clock 批量时钟掩码！
        返回: (enhanced_outputs_dict, pred_future, new_h_macro, new_h_micro)
        """
        base_out, h_tokens, _ = self.base_net._forward(batch)
        g_tok = h_tokens[:, 0, :]  # SpireNet Entity Transformer 汇聚全场后的 0号 GLOBAL 向量 (B, d_model)
        act_mask = batch["act_mask"]
        b_sz, a_len = act_mask.shape

        if isinstance(update_macro_clock, torch.Tensor):
            cand_macro = self.macro_gru(macro_ctx, h_macro)
            mask_b = update_macro_clock.to(dtype=torch.bool, device=h_macro.device).view(-1, 1)
            new_h_macro = torch.where(mask_b, cand_macro, h_macro)
        else:
            new_h_macro = self.macro_gru(macro_ctx, h_macro) if update_macro_clock else h_macro
        new_h_micro = self.micro_gru(torch.cat([g_tok.detach(), micro_evt], dim=-1), h_micro)

        temporal_ctx = torch.cat([g_tok, new_h_macro, new_h_micro], dim=-1)
        raw_pred = self.future_head(temporal_ctx)
        pred_future = torch.cat(
            [torch.sigmoid(raw_pred[:, :3]) * 1.2, torch.sigmoid(raw_pred[:, 3:4])],
            dim=-1,
        )

        # Predict-then-Act: 将预测的未来向量与多流派协同分拼入每个候选动作的源实体 Token
        src_tok = self._extract_action_source_tokens(batch, h_tokens)  # (B, A, d_model)
        ctx_exp = temporal_ctx.unsqueeze(1).expand(b_sz, a_len, -1)
        pf_exp = pred_future.detach().unsqueeze(1).expand(b_sz, a_len, -1)
        if action_anchor_bias is None:
            bias_exp = torch.zeros(b_sz, a_len, 1, device=g_tok.device, dtype=g_tok.dtype)
        elif action_anchor_bias.dim() == 2:
            # 自适应截断或补零对齐 batch padding 后的 a_len
            cur_a = action_anchor_bias.shape[1]
            if cur_a < a_len:
                pad_z = torch.zeros(b_sz, a_len - cur_a, device=g_tok.device, dtype=g_tok.dtype)
                bias_2d = torch.cat([action_anchor_bias.to(device=g_tok.device, dtype=g_tok.dtype), pad_z], dim=1)
            else:
                bias_2d = action_anchor_bias[:, :a_len].to(device=g_tok.device, dtype=g_tok.dtype)
            bias_exp = bias_2d.unsqueeze(-1)
        else:
            bias_exp = action_anchor_bias.to(device=g_tok.device, dtype=g_tok.dtype)

        act_feat = torch.cat([src_tok, ctx_exp, pf_exp, bias_exp], dim=-1)
        delta_logits = self.act_res_out(self.act_res_hidden(act_feat)).squeeze(-1)
        enhanced_logits = base_out["logits"] + torch.where(act_mask, delta_logits, torch.zeros_like(delta_logits))

        val_feat = torch.cat([temporal_ctx, pred_future.detach()], dim=-1)
        delta_val = self.val_res_out(self.val_res_hidden(val_feat)).squeeze(-1)
        enhanced_value = base_out["value"] + delta_val

        out = dict(base_out)
        out["logits"] = enhanced_logits
        out["value"] = enhanced_value
        out["base_logits"] = base_out["logits"]
        out["delta_logits"] = delta_logits
        return out, pred_future, new_h_macro, new_h_micro
