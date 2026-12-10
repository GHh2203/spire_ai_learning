"""开放词表第三方 Mod 新角色零海训适配器 (Open-Vocab Compositional Mechanics Projector).

不依赖死板的 vocab.json 固定卡牌整数 ID，直接从 SpireHost --export-vocab 导出的 catalog.json 条目
（费用、类型、作用范围、稀有度、vars 字节码变量类与数值、以及 [gold] 机制词条）合成与 SpireNet 兼容的实体表示。
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spire_v2.knowledge_bank import AutoCatalogSemanticBank, STOPWORDS

CORE_CARD_TYPES = ("Attack", "Skill", "Power", "Status", "Curse")
CORE_TARGETS = ("Self", "AnyEnemy", "AllEnemies", "RandomEnemy", "AnyPlayer", "AllAllies", "None")
CORE_RARITIES = ("Basic", "Common", "Uncommon", "Rare", "Special", "Ancient")
CORE_VAR_CLASSES = (
    "DamageVar",
    "BlockVar",
    "CardsVar",
    "EnergyVar",
    "PowerVar",
    "MagicVar",
    "HealVar",
    "GoldVar",
    "SummonVar",
    "OrbSlotsVar",
    "StarsVar",
    "RepeatVar",
)


def _symlog(x: float) -> float:
    return math.copysign(math.log1p(abs(x)), x)


class CompositionalCardFeaturizer:
    """将任意官方或第三方创意工坊 Mod 的 catalog.json 卡牌条目转换为固定维度的零 ID 组合机制特征向量."""

    def __init__(self, max_keyword_vocab: int = 96) -> None:
        self.max_keyword_vocab = max_keyword_vocab
        self.keyword_to_idx: dict[str, int] = {}

    @staticmethod
    def _extract_keywords(entry: dict[str, Any]) -> list[str]:
        raw = str(entry.get("text", ""))
        toks: list[str] = []
        for g_tag in re.findall(r"\[gold\](.*?)\[/gold\]", raw):
            clean = re.sub(r"[^A-Z0-9]+", "_", g_tag.upper()).strip("_")
            if clean:
                toks.append(f"G_{clean}")
        stripped = re.sub(r"\[/?[a-z]+\]|\{[^}]*\}", " ", raw.upper())
        for w in re.findall(r"[A-Z]{3,}", stripped):
            if w not in STOPWORDS:
                toks.append(f"W_{w}")
        return toks

    def fit_from_catalog(self, vocab: Any, catalog: Any, train_card_ids: list[int] | None = None) -> None:
        ids = train_card_ids if train_card_ids is not None else list(range(2, vocab.size("card")))
        df: Counter[str] = Counter()
        for cid in ids:
            ent = catalog.entry("card", cid) or {}
            for kw in set(self._extract_keywords(ent)):
                df[kw] += 1
        top_kws = [k for k, _ in df.most_common(self.max_keyword_vocab)]
        self.keyword_to_idx = {k: i for i, k in enumerate(top_kws)}

    @property
    def feature_dim(self) -> int:
        # 6 (费用特征) + len(TYPES) + len(TARGETS) + len(RARITIES) + 2*len(VAR_CLASSES) + keyword_vocab
        return (
            6
            + len(CORE_CARD_TYPES)
            + len(CORE_TARGETS)
            + len(CORE_RARITIES)
            + 2 * len(CORE_VAR_CLASSES)
            + len(self.keyword_to_idx)
        )

    def encode_card_entry(self, entry: dict[str, Any]) -> np.ndarray:
        vec = np.zeros(self.feature_dim, dtype=np.float32)
        if not entry:
            return vec

        # 1. 费用特征 (6维)
        cost = float(entry.get("energy_cost", -1))
        costs_x = bool(entry.get("costs_x", False))
        vec[0] = _symlog(max(0.0, cost)) if cost >= 0 else 0.0
        vec[1] = 1.0 if (cost == 0 and not costs_x) else 0.0
        vec[2] = 1.0 if costs_x else 0.0
        vec[3] = 1.0 if cost < 0 else 0.0
        vec[4] = 1.0 if cost >= 3 else 0.0
        vec[5] = 1.0 if bool(entry.get("exhaust", False) or "Exhaust" in str(entry.get("text", ""))) else 0.0
        off = 6

        # 2. 卡牌类型、目标、稀有度 One-Hot
        ctype = str(entry.get("type", ""))
        if ctype in CORE_CARD_TYPES:
            vec[off + CORE_CARD_TYPES.index(ctype)] = 1.0
        off += len(CORE_CARD_TYPES)

        ttype = str(entry.get("target_type", ""))
        if ttype in CORE_TARGETS:
            vec[off + CORE_TARGETS.index(ttype)] = 1.0
        off += len(CORE_TARGETS)

        rarity = str(entry.get("rarity", ""))
        if rarity in CORE_RARITIES:
            vec[off + CORE_RARITIES.index(rarity)] = 1.0
        off += len(CORE_RARITIES)

        # 3. 底层字节码变量类 vars (存在标志 + symlog 数值大小)
        vars_dict = entry.get("vars") or {}
        for vinfo in vars_dict.values():
            vcls = str(vinfo.get("var_class", ""))
            base_val = float(vinfo.get("base_value", vinfo.get("value", 1.0)) or 1.0)
            if abs(base_val) > 1e6:
                base_val = 0.0
            if vcls in CORE_VAR_CLASSES:
                idx = CORE_VAR_CLASSES.index(vcls)
                vec[off + 2 * idx] = 1.0
                vec[off + 2 * idx + 1] = _symlog(base_val)
        off += 2 * len(CORE_VAR_CLASSES)

        # 4. 词条关键词袋 (L2 归一化)
        kws = self._extract_keywords(entry)
        kw_slice = vec[off:]
        for kw in kws:
            if kw in self.keyword_to_idx:
                kw_slice[self.keyword_to_idx[kw]] += 1.0
        kw_norm = float(np.linalg.norm(kw_slice))
        if kw_norm > 1e-6:
            vec[off:] = kw_slice / kw_norm
        return vec


class OpenVocabMechanicsProjector(nn.Module):
    """将零 ID 组合机制特征直接投影到 SpireNet 实体语义先验空间 (供新安装第三方 Mod 角色 Zero-Shot 使用)."""

    def __init__(self, in_dim: int, out_dim: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, out_dim),
        )

    def forward(self, mech_x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(mech_x), dim=-1)


def evaluate_zero_shot_mod_holdout(vocab: Any, catalog: Any, embed_dim: int = 32, epochs: int = 120) -> dict[str, float]:
    """留出测试 (模拟全新第三方 Mod 角色):
    将真实《杀戮尖塔 2》卡牌库的 80% 作为“已知官方角色卡”训练 OpenVocabMechanicsProjector，
    将剩余 20% 完全从未在训练中见过的卡牌当作“新安装的创意工坊 Mod 角色卡”做 Zero-Shot 投影，
    对比它与真实全局语义向量的余弦相似度 vs 传统随机 <UNK> ID 向量的余弦相似度。
    """
    bank = AutoCatalogSemanticBank(vocab, catalog, embed_dim=embed_dim)
    valid_cids = [cid for cid in range(2, vocab.size("card")) if (catalog.entry("card", cid) or {}).get("text")]

    rng = np.random.default_rng(2026)
    perm = list(valid_cids)
    rng.shuffle(perm)
    split = int(0.8 * len(perm))
    train_ids, unseen_mod_ids = perm[:split], perm[split:]

    featurizer = CompositionalCardFeaturizer(max_keyword_vocab=96)
    featurizer.fit_from_catalog(vocab, catalog, train_card_ids=train_ids)

    x_train = torch.tensor(
        np.stack([featurizer.encode_card_entry(catalog.entry("card", i) or {}) for i in train_ids]),
        dtype=torch.float32,
    )
    y_train = F.normalize(
        torch.tensor(np.stack([bank.card_emb[i] for i in train_ids]), dtype=torch.float32),
        dim=-1,
    )

    x_mod = torch.tensor(
        np.stack([featurizer.encode_card_entry(catalog.entry("card", i) or {}) for i in unseen_mod_ids]),
        dtype=torch.float32,
    )
    y_mod = F.normalize(
        torch.tensor(np.stack([bank.card_emb[i] for i in unseen_mod_ids]), dtype=torch.float32),
        dim=-1,
    )

    torch.manual_seed(42)
    projector = OpenVocabMechanicsProjector(featurizer.feature_dim, out_dim=embed_dim)
    opt = torch.optim.AdamW(projector.parameters(), lr=3e-3, weight_decay=1e-4)

    for _ in range(epochs):
        opt.zero_grad()
        pred = projector(x_train)
        loss = (1.0 - (pred * y_train).sum(dim=-1)).mean()
        loss.backward()
        opt.step()

    projector.eval()
    with torch.no_grad():
        mod_pred = projector(x_mod)
        zero_shot_cos = float((mod_pred * y_mod).sum(dim=-1).mean().item())
        rand_unk = F.normalize(torch.randn_like(y_mod), dim=-1)
        unk_baseline_cos = float((rand_unk * y_mod).sum(dim=-1).mean().item())

    return {
        "n_train_official_cards": len(train_ids),
        "n_unseen_mod_cards": len(unseen_mod_ids),
        "random_unk_id_cosine": round(unk_baseline_cos, 4),
        "open_vocab_zero_shot_cosine": round(zero_shot_cos, 4),
    }
