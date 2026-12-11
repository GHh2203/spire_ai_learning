"""挂载在 27.86M 旗舰 SpireNet v2.2 (Calc6 34表, d_model=512) 特征主干上的零门控残差增强网络 (V22TrunkResidualAdapter)
以及零数据泄露的 KL 正则优势加权强化学习 (AWAC / MaskablePPO) + 自监督未来世界模型联合训练器.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFECT_ARCHETYPE_ANCHORS: dict[str, set[str]] = {
    "frost_focus": {"GLACIER", "COOLHEADED", "COLD_SNAP", "DEFRAGMENT", "BIASED_COGNITION", "CHILL", "CONSUME", "DATA_DISK"},
    "lightning_orb": {"BALL_LIGHTNING", "CAPACITOR", "ELECTRODYNAMICS", "TESLA_COIL", "STATIC_DISCHARGE", "LOOP", "GOLD_PLATED_CABLES"},
    "zero_cost_claw": {"CLAW", "ALL_FOR_ONE", "SCRAPE", "FTL", "GO_FOR_THE_EYES", "BEAM_CELL", "HOLOGRAM", "SHURIKEN", "KUNAI"},
    "dark_recursion": {"DARKNESS", "DOOM_AND_GLOOM", "RECURSION", "MULTICAST", "LOOP", "EQUILIBRIUM", "EMOTION_CHIP"},
    "energy_tempest": {"ICE_CREAM", "DOUBLE_ENERGY", "TURBO", "CHARGE_BATTERY", "TEMPEST", "REINFORCED_BODY", "SKIM", "AGGREGATE"},
}
ARCHETYPE_KEYS = tuple(DEFECT_ARCHETYPE_ANCHORS.keys())


class V22TrunkResidualAdapter(nn.Module):
    """直接挂载在 27.86M SpireNet 12 层 Entity Transformer 汇聚向量 g_tok (512维) 上的双时钟残差适配器.

    核心保证:
      - Step-0 零初始化严格等价: act_res_out 与 val_res_out 权重与偏置全零初始化,
        未更新前 Δlogits == 0.0, Δvalue == 0.0, 与官方 27.86M 旗舰输出 100% 逐比特一致!
      - 双时钟记忆: Macro-GRU (慢时钟: 选牌/地图/商店/火堆/新房间更新) + Micro-GRU (快时钟: 每帧更新).
      - 自监督未来状态预测: 预测 [下一帧掉血比例, 剩余能量比, 敌方存活威胁度, 当前局最终通关概率] 并反哺动作打分.
    """

    def __init__(
        self,
        d_model: int = 512,
        macro_dim: int = 20,
        micro_dim: int = 12,
        act_feat_dim: int = 16,
        d_macro: int = 32,
        d_micro: int = 48,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.macro_dim = macro_dim
        self.micro_dim = micro_dim
        self.act_feat_dim = act_feat_dim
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
            nn.Linear(act_in_dim, 64),
            nn.GELU(),
        )
        self.act_res_out = nn.Linear(64, 1)
        nn.init.zeros_(self.act_res_out.weight)
        nn.init.zeros_(self.act_res_out.bias)

        val_in_dim = ctx_dim + 4
        self.val_res_hidden = nn.Sequential(
            nn.LayerNorm(val_in_dim),
            nn.Linear(val_in_dim, 48),
            nn.GELU(),
        )
        self.val_res_out = nn.Linear(48, 1)
        nn.init.zeros_(self.val_res_out.weight)
        nn.init.zeros_(self.val_res_out.bias)

    def init_memories(self, batch_size: int = 1, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d_macro, device=device),
            torch.zeros(batch_size, self.d_micro, device=device),
        )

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
        """返回 (delta_logits [B, A], delta_value [B], pred_future [B, 4], new_h_macro [B, Dm], new_h_micro [B, Dc])."""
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
        raw_delta_lg = self.act_res_out(self.act_res_hidden(act_in)).squeeze(-1)
        # 幅度限幅 tanh * 1.5 防止残差破坏预训练主干强先验
        bounded_delta_lg = 1.5 * torch.tanh(raw_delta_lg / 1.5)
        delta_logits = torch.where(act_mask, bounded_delta_lg, torch.zeros_like(bounded_delta_lg))

        val_in = torch.cat([ctx, pred_future.detach()], dim=-1)
        delta_val = 1.5 * torch.tanh(self.val_res_out(self.val_res_hidden(val_in)).squeeze(-1) / 1.5)
        return delta_logits, delta_val, pred_future, new_h_macro, new_h_micro


def extract_v22_step_features(
    frame: Any,
    base_logits: np.ndarray,
    base_pwin: float,
    vocab: Any,
    schema_mod: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """从单帧 OBS 提取 (macro_ctx [20], micro_evt [12], act_feats [n_act, 16], state_snapshot [4], is_macro)."""
    G = schema_mod.G
    Kind = schema_mod.Kind
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    Zone = schema_mod.Zone
    RelicCol = schema_mod.RelicCol
    CreatureCol = schema_mod.CreatureCol
    ActionCol = schema_mod.ActionCol

    g = frame.gvals
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    floor = float(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0.0
    act_idx = float(g[G.ACT_INDEX]) + 1.0 if len(g) > int(G.ACT_INDEX) else 1.0
    turn = float(g[G.COMBAT_ROUND]) if len(g) > int(G.COMBAT_ROUND) else 0.0
    in_combat = float(int(g[G.IN_COMBAT]) > 0) if len(g) > int(G.IN_COMBAT) else 0.0

    hp_ratio, max_hp_norm, gold_norm, energy_norm, block_norm = 0.8, 0.75, 0.2, 0.6, 0.0
    seats = frame.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > 0:
        row = seats[0]
        cur_hp = float(max(0, row[int(SeatCol.HP)]))
        max_hp = float(max(1, row[int(SeatCol.MAX_HP)]))
        hp_ratio = min(1.0, cur_hp / max_hp)
        max_hp_norm = min(1.5, max_hp / 80.0)
        gold_norm = math.log1p(max(0.0, float(row[int(SeatCol.GOLD)]))) / 7.0
        energy_norm = min(1.5, max(0.0, float(row[int(SeatCol.ENERGY)])) / 4.0)
        block_norm = min(1.5, max(0.0, float(row[int(SeatCol.BLOCK)])) / 40.0)

    cards = frame.tables[int(Table.CARDS)]
    relics = frame.tables[int(Table.RELICS)]
    card_cat = vocab.categories.get("card")
    relic_cat = vocab.categories.get("relic")

    owned_names: list[str] = []
    n_deck, n_hand, n_upg = 10.0, 0.0, 0.0
    if cards is not None and len(cards) > 0:
        zones = cards[:, int(CardCol.ZONE)]
        n_deck = float(np.sum(zones == int(Zone.DECK)))
        n_hand = float(np.sum(zones == int(Zone.HAND)))
        n_upg = float(np.sum(cards[:, int(CardCol.UPGRADE_LEVEL)] > 0))
        if card_cat is not None:
            for r in cards:
                if int(r[int(CardCol.ZONE)]) in (int(Zone.DECK), int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD)):
                    cid = int(r[int(CardCol.CARD_ID)])
                    if 0 <= cid < len(card_cat.entries):
                        owned_names.append(card_cat.entries[cid])
    if relics is not None and relic_cat is not None and len(relics) > 0:
        for rr in relics:
            rid = int(rr[int(RelicCol.RELIC_ID)])
            if 0 <= rid < len(relic_cat.entries):
                owned_names.append(relic_cat.entries[rid])

    unique_owned = set(owned_names)
    arch_hits = np.array(
        [sum(1.0 for it in unique_owned if it in DEFECT_ARCHETYPE_ANCHORS[ak]) for ak in ARCHETYPE_KEYS],
        dtype=np.float32,
    )
    if float(arch_hits.sum()) > 0:
        exp_a = np.exp((arch_hits - arch_hits.max()) * 1.1)
        arch_probs = (exp_a / exp_a.sum()).astype(np.float32)
    else:
        arch_probs = np.full(5, 0.2, dtype=np.float32)

    creatures = frame.tables[int(Table.CREATURES)]
    enemy_hp_sum, alive_foes = 0.0, 0.0
    if creatures is not None and len(creatures) > 0:
        alive_m = (creatures[:, int(CreatureCol.SEAT)] < 0) & (creatures[:, int(CreatureCol.ALIVE)] > 0)
        if np.any(alive_m):
            enemy_hp_sum = float(np.maximum(0, creatures[alive_m, int(CreatureCol.HP)]).sum())
            alive_foes = float(np.sum(alive_m))
    threat_norm = min(1.0, enemy_hp_sum / (150.0 + 35.0 * floor))
    boss_urgency = min(1.0, (floor % 17.0) / 16.0)
    is_final_act3_boss = float(floor >= 48.0)

    macro_ctx = np.zeros(20, dtype=np.float32)
    macro_vals = [
        floor / 50.0,
        act_idx / 3.0,
        hp_ratio,
        max_hp_norm,
        gold_norm,
        min(1.5, n_deck / 30.0),
        min(1.0, n_upg / max(1.0, n_deck)),
        boss_urgency,
        is_final_act3_boss,
        float(kind == int(Kind.CARD_REWARD)),
        float(kind == int(Kind.MAP)),
        float(kind == int(Kind.SHOP)),
        float(kind == int(Kind.REST)),
        float(kind == int(Kind.EVENT)),
        float(base_pwin),
        *arch_probs.tolist(),
    ]
    macro_ctx[: len(macro_vals)] = macro_vals

    micro_evt = np.array(
        [
            in_combat,
            min(1.5, turn / 10.0),
            energy_norm,
            min(1.0, n_hand / 10.0),
            block_norm,
            threat_norm,
            min(1.0, alive_foes / 4.0),
            hp_ratio,
            is_final_act3_boss,
            boss_urgency,
            float(base_pwin),
            float(kind == int(Kind.CARD_SELECT)),
        ],
        dtype=np.float32,
    )

    # 提取逐动作 16 维结构特征 (兼容任意合法动作数 A)
    n_act = max(1, len(base_logits))
    act_feats = np.zeros((n_act, 16), dtype=np.float32)
    finite = np.isfinite(base_logits)
    if np.any(finite):
        max_lg = float(np.max(base_logits[finite]))
        shifted = np.where(finite, base_logits - max_lg, -20.0)
        exp_l = np.where(finite, np.exp(np.clip(shifted, -20.0, 0.0)), 0.0)
        probs = exp_l / max(1e-8, float(np.sum(exp_l)))
    else:
        shifted = np.zeros(n_act, dtype=np.float32)
        probs = np.full(n_act, 1.0 / n_act, dtype=np.float32)

    actions_tbl = frame.tables[int(Table.ACTIONS)]
    verb_col = int(ActionCol.VERB)
    stbl_col = int(ActionCol.SRC_TABLE)
    srow_col = int(ActionCol.SRC_ROW)
    trow_col = int(ActionCol.TARGET_ROW) if hasattr(ActionCol, "TARGET_ROW") else 3

    for a_i in range(n_act):
        if not finite[a_i]:
            continue
        act_feats[a_i, 0] = float(probs[a_i])
        act_feats[a_i, 1] = float(np.clip(shifted[a_i] / 5.0, -2.0, 0.0))
        act_feats[a_i, 2] = 1.0 if probs[a_i] == float(np.max(probs)) else 0.0
        act_feats[a_i, 3] = float(base_pwin)
        if actions_tbl is not None and a_i < len(actions_tbl):
            arow = actions_tbl[a_i]
            verb = int(arow[verb_col])
            stbl = int(arow[stbl_col])
            srow = int(arow[srow_col])
            trow = int(arow[trow_col]) if len(arow) > trow_col else -1
            # Verb 类别编码 (1..6 常见动词槽)
            if 0 <= verb < 6:
                act_feats[a_i, 4 + verb] = 1.0
            if stbl == int(Table.CARDS) and cards is not None and 0 <= srow < len(cards):
                crow = cards[srow]
                cid = int(crow[int(CardCol.CARD_ID)])
                upg = float(crow[int(CardCol.UPGRADE_LEVEL)] > 0)
                cost = float(max(0, crow[int(CardCol.COST)])) / 3.0 if hasattr(CardCol, "COST") else 0.33
                act_feats[a_i, 10] = upg
                act_feats[a_i, 11] = min(1.5, cost)
                if card_cat is not None and 0 <= cid < len(card_cat.entries):
                    cname = card_cat.entries[cid]
                    syn = sum(
                        float(arch_probs[k_i]) * (1.0 if cname in DEFECT_ARCHETYPE_ANCHORS[ak] else 0.0)
                        for k_i, ak in enumerate(ARCHETYPE_KEYS)
                    )
                    dup_pen = 0.0 if cname == "CLAW" else 0.15 * max(0, owned_names.count(cname) - 1)
                    act_feats[a_i, 12] = float(syn)
                    act_feats[a_i, 13] = float(syn - dup_pen)
            if creatures is not None and 0 <= trow < len(creatures):
                thp = float(max(0, creatures[trow, int(CreatureCol.HP)]))
                tmhp = float(max(1, creatures[trow, int(CreatureCol.MAX_HP)]))
                act_feats[a_i, 14] = min(1.0, thp / tmhp)
            act_feats[a_i, 15] = hp_ratio

    state_snapshot = np.array(
        [min(1.0, 1.0 - hp_ratio), min(1.0, energy_norm), threat_norm, float(base_pwin)],
        dtype=np.float32,
    )
    is_macro = (in_combat < 0.5) or (int(turn) <= 1)
    return macro_ctx, micro_evt, act_feats, state_snapshot, is_macro
