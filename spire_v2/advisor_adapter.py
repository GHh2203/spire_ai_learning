"""双轨兼容适配器：直接读取 SpireAdvisor 真实二进制 OBS Frame，驱动 SpireAgent V2 三层架构推理."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
import numpy as np
import torch

from .knowledge_bank import AutoCatalogSemanticBank
from .temporal_network import SpireTemporalPredictorNet
from .anchor_navigator import ProgressiveAnchorNavigator


class SpireV2AdvisorAdapter:
    """
    将 SpireAdvisor C# Mod 发来的真实二进制 OBS Frame 无缝桥接到 SpireAgent V2：
      1. 用 SpireAdvisor 原生 parse_frame 零拷贝解包真实游戏状态（层数、血量、手牌/牌组真实 ID、遗物真实 ID、怪物、合法动作）；
      2. 通过 ProgressiveAnchorNavigator 识别当前锁定流派锚点与缺口向量 ΔZ；
      3. 通过 SpireTemporalPredictorNet 更新快慢双时钟 GRU，输出 4 项跨回合未来预测与合法动作推荐概率！
    """

    def __init__(
        self,
        advisor_repo_dir: Path | str,
        anchor_ckpt_path: Path | str | None = None,
        combat_ckpt_path: Path | str | None = None,
    ) -> None:
        self.advisor_dir = Path(advisor_repo_dir).resolve()
        server_dir = self.advisor_dir / "server"
        if str(server_dir) not in sys.path:
            sys.path.insert(0, str(server_dir))

        from spire import schema as S
        from spire.proto import parse_frame
        from spire.vocab import Vocab, Catalog

        self.S = S
        self.parse_frame = parse_frame
        self.vocab = Vocab.load(self.advisor_dir / "vocab" / "vocab.json")
        self.catalog = Catalog.load(self.advisor_dir / "vocab" / "catalog.json", self.vocab)
        self.bank = AutoCatalogSemanticBank(self.vocab, self.catalog, embed_dim=32)

        if anchor_ckpt_path and Path(anchor_ckpt_path).exists():
            ack = torch.load(anchor_ckpt_path, map_location="cpu", weights_only=False)
            anchors = ack["anchors"]
            items = ack.get("items", [])
            single_wr = ack.get("single_wr", {})
            lift_mat = ack["lift_matrix"].numpy() if "lift_matrix" in ack else None
            g_mean = self.bank.card_emb.mean(axis=0)
        else:
            g_mean = self.bank.card_emb.mean(axis=0)
            anchors = {
                "default_orb": {
                    "hub": "TESLA_COIL",
                    "members": ["TESLA_COIL", "CAPACITOR", "DEFRAGMENT", "BALL_LIGHTNING"],
                    "z_star": torch.tensor(self.bank.card_emb[self.vocab.id("card", "TESLA_COIL")]),
                    "safe_hp_threshold": 40,
                }
            }
            items, single_wr, lift_mat = [], {}, None

        self.navigator = ProgressiveAnchorNavigator(
            self.vocab,
            self.bank.card_emb,
            self.bank.relic_emb,
            anchors,
            g_mean,
            items=items,
            single_wr=single_wr,
            lift_matrix=lift_mat,
        )

        self.net = SpireTemporalPredictorNet(use_temporal_and_predictor=True)
        if combat_ckpt_path and Path(combat_ckpt_path).exists():
            self.net.load_state_dict(torch.load(combat_ckpt_path, map_location="cpu", weights_only=True))
        self.net.eval()
        self.h_macro, self.h_micro = self.net.init_memories(1)

    def infer_from_obs_bytes(self, frame_bytes: bytes) -> dict[str, Any]:
        """接收 SpireAdvisor 真实二进制 OBS Frame，返回 V2 流派导航 + 未来预测 + 动作推荐."""
        S = self.S
        frame = self.parse_frame(frame_bytes)
        floor = int(frame.glob[int(S.G.TOTAL_FLOOR)])

        cards_tbl = frame.tables[int(S.Table.CARDS)]
        relics_tbl = frame.tables[int(S.Table.RELICS)]
        creatures_tbl = frame.tables[int(S.Table.CREATURES)]
        actions_tbl = frame.tables[int(S.Table.ACTIONS)]

        hand_cards: list[tuple[int, int]] = []
        all_deck_names: list[str] = []
        for row in cards_tbl:
            cid = int(row[int(S.CardCol.CARD_ID)])
            up = int(row[int(S.CardCol.UPGRADE_LEVEL)])
            zone = int(row[int(S.CardCol.ZONE)])
            cname = self.vocab.name("card", cid)
            all_deck_names.append(cname)
            if zone == int(S.Zone.HAND):
                hand_cards.append((cid, up))

        relic_names = [self.vocab.name("relic", int(r[int(S.RelicCol.RELIC_ID)])) for r in relics_tbl]
        best_arch, arch_weights, z_target = self.navigator.infer_archetype_weights(all_deck_names, relic_names)

        # 构建 87 维微观输入与 36 维宏观输入送进 SpireTemporalPredictorNet
        p_hp = int(creatures_tbl[0, int(S.CreatureCol.HP)]) if len(creatures_tbl) > 0 else 50
        p_max_hp = max(1, int(creatures_tbl[0, int(S.CreatureCol.MAX_HP)])) if len(creatures_tbl) > 0 else 75
        e_hp = int(creatures_tbl[1, int(S.CreatureCol.HP)]) if len(creatures_tbl) > 1 else 100
        e_max_hp = max(1, int(creatures_tbl[1, int(S.CreatureCol.MAX_HP)])) if len(creatures_tbl) > 1 else 200
        has_ice = 1.0 if "ICE_CREAM" in relic_names else 0.0

        deck_sem = (
            np.mean([self.bank.card_emb[self.vocab.id("card", c)] for c in all_deck_names], axis=0)
            if all_deck_names
            else np.zeros(32, dtype=np.float32)
        )
        macro_vec = np.concatenate(
            [z_target - deck_sem, np.array([p_hp / p_max_hp, has_ice, 0.0, len(all_deck_names) / 15.0], dtype=np.float32)]
        ).astype(np.float32)

        globals_micro = np.array(
            [p_hp / p_max_hp, 0.0, 0.5, 0.0, 0.375, 0.16, 0.0, has_ice, e_hp / e_max_hp, 0.3],
            dtype=np.float32,
        )
        hand_feats = np.zeros((7, 11), dtype=np.float32)
        for i, (cid, up) in enumerate(hand_cards[:7]):
            ent = self.catalog.entry("card", cid) or {}
            hand_feats[i, :8] = self.bank.card_emb[cid, :8]
            hand_feats[i, 8] = max(0, ent.get("energy_cost", 1)) / 3.0
            hand_feats[i, 9] = 1.0 if ent.get("costs_x") else 0.0
            hand_feats[i, 10] = float(up)

        curr_obs = np.concatenate([globals_micro, hand_feats.reshape(-1)])
        n_legal = min(len(actions_tbl), 8)
        act_mask = np.zeros(8, dtype=np.bool_)
        act_mask[: max(1, n_legal)] = True

        with torch.no_grad():
            logits, val, pred_f, self.h_macro, self.h_micro = self.net.forward_step(
                torch.tensor(curr_obs).unsqueeze(0),
                torch.zeros(1, 12),
                torch.tensor(macro_vec).unsqueeze(0),
                torch.tensor(act_mask).unsqueeze(0),
                self.h_macro,
                self.h_micro,
            )
            probs = torch.softmax(logits, dim=-1)[0].numpy()
            pf = pred_f[0].numpy()

        return {
            "floor": floor,
            "active_archetype": f"{best_arch}({self.navigator.anchors[best_arch]['hub']})",
            "archetype_weights": arch_weights,
            "value_estimate": round(float(val.item()), 4),
            "future_prediction": {
                "expected_hp_loss_if_end": round(float(pf[0] * 40), 1),
                "next_turn_energy_if_end": round(float(pf[1] * 10), 1),
                "passive_orb_dmg": round(float(pf[2] * 30), 1),
                "boss_big_hit_warning_prob": round(float(pf[3]), 3),
            },
            "action_probs": [round(float(probs[i]), 4) for i in range(n_legal)],
        }
