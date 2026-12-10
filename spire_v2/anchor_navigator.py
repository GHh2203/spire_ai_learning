"""层级 2 宏观运营导航器：基于层数距离逐步放大的多流派锚点软检索与路线/抓牌/营火决策."""
from __future__ import annotations

from typing import Any
import numpy as np


class ProgressiveAnchorNavigator:
    """多流派锚点软检索 + 基于层数距离逐步放大的抓牌、路线避战与营火规划器."""

    STARTER_CARDS = frozenset({"STRIKE_DEFECT", "DEFEND_DEFECT", "ZAP", "DUALCAST"})
    STARTER_RELICS = frozenset({"CRACKED_CORE"})

    def __init__(
        self,
        vocab: Any,
        card_emb: np.ndarray,
        relic_emb: np.ndarray,
        anchors: dict[str, Any],
        global_sem_mean: np.ndarray,
        items: list[str] | None = None,
        single_wr: dict[str, float] | None = None,
        lift_matrix: np.ndarray | None = None,
    ) -> None:
        self.vocab = vocab
        self.card_emb = card_emb
        self.relic_emb = relic_emb
        self.anchors = anchors
        self.global_sem_mean = global_sem_mean
        self.items = items or []
        self.item_to_idx = {n: i for i, n in enumerate(self.items)}
        self.single_wr = single_wr or {}
        self.lift_matrix = lift_matrix

    def infer_archetype_weights(
        self, deck_names: list[str], relic_names: list[str]
    ) -> tuple[str, dict[str, float], np.ndarray]:
        acq_cards = [c for c in deck_names if c not in self.STARTER_CARDS]
        acq_relics = [r for r in relic_names if r not in self.STARTER_RELICS]

        vecs = [self.card_emb[self.vocab.id("card", c)] - self.global_sem_mean for c in acq_cards] + [
            self.relic_emb[self.vocab.id("relic", r)] - self.global_sem_mean for r in acq_relics
        ]
        z_now = np.mean(vecs, axis=0) if vecs else np.zeros_like(self.global_sem_mean)
        norm = float(np.linalg.norm(z_now))
        if norm > 1e-8:
            z_now = z_now / norm

        cur_list = acq_cards + [f"RELIC:{r}" for r in acq_relics]
        keys, logits, z_list = [], [], []
        for k, info in self.anchors.items():
            zk = info["z_star"].numpy() if hasattr(info["z_star"], "numpy") else np.asarray(info["z_star"])
            hits = sum(1.6 if it.startswith("RELIC:") else 1.0 for it in cur_list if it in info["members"])
            logits.append(float(np.dot(z_now, zk)) * 2.5 + 0.95 * hits)
            keys.append(k)
            z_list.append(zk)

        probs = np.exp(np.array(logits) - np.max(logits))
        probs = probs / probs.sum()
        best_key = keys[int(np.argmax(probs))]
        z_target = sum(float(w) * zk for w, zk in zip(probs, z_list))
        return best_key, dict(zip(keys, [round(float(p), 3) for p in probs])), z_target

    def pick_card_reward(
        self,
        floor: int,
        deck_names: list[str],
        relic_names: list[str],
        offered: list[str],
        boss_floor: int = 16,
    ) -> str | None:
        best_k, _, z_target = self.infer_archetype_weights(deck_names, relic_names)
        boss_urgency = 0.90 ** max(0, boss_floor - floor)
        early_weight = 1.0 - boss_urgency

        acq_items = [c for c in deck_names if c not in ("STRIKE_DEFECT", "DEFEND_DEFECT")] + [
            f"RELIC:{r}" for r in relic_names if r not in self.STARTER_RELICS
        ]
        has_def = any(c in ("GLACIER", "COLD_SNAP", "COOLHEADED") for c in deck_names)
        best_score = 0.12 if floor >= 10 else -1e9
        chosen = None

        for card in offered:
            c_vec = self.card_emb[self.vocab.id("card", card)] - self.global_sem_mean
            c_vec = c_vec / max(float(np.linalg.norm(c_vec)), 1e-8)

            base_str = self.single_wr.get(card, 0.22)
            def_bonus = 0.22 if (not has_def and card in ("GLACIER", "COLD_SNAP", "COOLHEADED")) else 0.0

            pairwise_syn = 0.0
            if self.lift_matrix is not None and card in self.item_to_idx:
                c_idx = self.item_to_idx[card]
                pairwise_syn = sum(
                    max(-0.05, float(self.lift_matrix[c_idx, self.item_to_idx[it]]))
                    for it in set(acq_items)
                    if it in self.item_to_idx
                )

            in_best = 1.0 if card in self.anchors[best_k]["members"] else 0.0
            align = float(np.dot(c_vec, z_target)) * 0.25 + 0.22 * in_best + 0.85 * pairwise_syn

            dup_cnt = deck_names.count(card)
            dup_pen = 0.0 if card == "CLAW" else (0.30 * max(0, dup_cnt - 1))

            total = (0.75 * early_weight + 0.45) * (base_str + def_bonus) + (0.65 + 1.25 * boss_urgency) * align - dup_pen
            if total > best_score:
                best_score = total
                chosen = card
        return chosen
