"""层级 1：零人工规则的全局静态知识底座（自动解析 catalog.json 的 [gold] 标签与 var_class，SVD 压缩）."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any
import numpy as np

STOPWORDS = frozenset({
    "THE", "AND", "FOR", "YOUR", "YOU", "THIS", "THAT", "INTO", "FROM", "WITH",
    "EACH", "ALL", "ANY", "ARE", "NOT", "HAS", "HAVE", "ITS", "PER", "NOW",
    "GOLD", "BLUE", "RED", "DIFF", "SHOW", "IFUPGRADED", "PLURAL", "ENERGYICONS",
})


class AutoCatalogSemanticBank:
    """零硬编码静态图鉴知识库：离线一次性构建全游戏 721 张牌 + 318 个遗物的稠密语义向量，爬塔时按 ID O(1) 调取."""

    def __init__(self, vocab: Any, catalog: Any, embed_dim: int = 32) -> None:
        self.vocab = vocab
        self.catalog = catalog
        self.embed_dim = embed_dim
        self._build_unified_semantic_space()

    def _extract_tokens(self, ent: dict[str, Any], is_relic: bool) -> list[str]:
        feats: list[str] = []
        if not ent:
            return feats
        if not is_relic:
            cost = ent.get("energy_cost", -1)
            if ent.get("costs_x"):
                feats.extend(["COST_X", "TERMINAL_SCALING"])
            elif cost == 0:
                feats.extend(["COST_ZERO", "ZERO_SYNERGY"])
            elif cost >= 3:
                feats.append("COST_HIGH")
            elif cost >= 0:
                feats.append(f"COST_{cost}")
            feats.append(f"TYPE_{ent.get('type', 'UNK')}")
            feats.append(f"TARGET_{ent.get('target_type', 'UNK')}")

        raw_txt = str(ent.get("text", ""))
        for g_tag in re.findall(r"\[gold\](.*?)\[/gold\]", raw_txt):
            clean_tag = re.sub(r"[^A-Z0-9]+", "_", g_tag.upper()).strip("_")
            if clean_tag:
                feats.extend([f"GOLD_{clean_tag}", f"GOLD_{clean_tag}"])

        for vname, vinfo in (ent.get("vars") or {}).items():
            vcls = vinfo.get("var_class", "")
            if vcls:
                feats.append(f"VARCLS_{vcls}")
            feats.append(f"VARNAME_{vname.upper()}")

        stripped = re.sub(r"\[/?[a-z]+\]|\{[^}]*\}", " ", raw_txt.upper())
        if "0 " in stripped or "0-COST" in raw_txt.upper() or "ALL 0" in stripped:
            feats.extend(["COST_ZERO", "ZERO_SYNERGY"])
        for word in re.findall(r"[A-Z]{3,}", stripped):
            if word not in STOPWORDS:
                feats.append(f"WORD_{word}")
        return feats

    def _build_unified_semantic_space(self) -> None:
        n_cards = self.vocab.size("card")
        n_relics = self.vocab.size("relic")
        docs: list[list[str]] = []
        df: Counter[str] = Counter()

        for cid in range(n_cards):
            toks = self._extract_tokens(self.catalog.entry("card", cid) or {}, is_relic=False)
            docs.append(toks)
            for t in set(toks):
                df[t] += 1
        for rid in range(n_relics):
            toks = self._extract_tokens(self.catalog.entry("relic", rid) or {}, is_relic=True)
            docs.append(toks)
            for t in set(toks):
                df[t] += 1

        self.feat_vocab = sorted([t for t, c in df.items() if c >= 2])
        f2i = {f: i for i, f in enumerate(self.feat_vocab)}

        n_total = len(docs)
        mat = np.zeros((n_total, len(self.feat_vocab)), dtype=np.float32)
        for row_idx, toks in enumerate(docs):
            counts = Counter(toks)
            for t, cnt in counts.items():
                if t in f2i:
                    idf = np.log((n_total + 1.0) / (df[t] + 1.0)) + 1.0
                    mat[row_idx, f2i[t]] = (1.0 + np.log(cnt)) * idf

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat_norm = mat / np.maximum(norms, 1e-8)
        u_mat, s_vals, _ = np.linalg.svd(mat_norm, full_matrices=False)
        emb = u_mat[:, : self.embed_dim] * np.sqrt(s_vals[: self.embed_dim])
        emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)

        self.card_emb = emb[:n_cards].astype(np.float32)
        self.relic_emb = emb[n_cards:].astype(np.float32)
