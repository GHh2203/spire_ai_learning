"""Catalog helpers shared by plans, random card bans and the evaluation tools.

Zero hardcoded card names, mechanic names, or archetype / family tables: the draftable card pool of a character and
its mechanic card groups are computed from ``catalog.json``.
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np

from .vocab import Catalog, Vocab

_DRAFTABLE_RARITIES = frozenset(("Common", "Uncommon", "Rare"))
_EXCLUDED_FALLBACK_RARITIES = frozenset(("Basic", "Curse", "Status", "Token", "Quest"))

# Purely generic English, UI-markup, and universal card-game grammar stopwords (zero mechanic/card/character names).
_GENERIC_STOPWORDS = frozenset((
    "this", "that", "with", "from", "into", "your", "they", "them", "then", "when", "card", "cards", "turn",
    "deal", "gain", "play", "draw", "cost", "costs", "more", "less", "each", "next", "have", "been", "were",
    "will", "only", "also", "than", "over", "some", "once", "uses", "time", "times", "after", "before", "other",
    "another", "first", "last", "every", "until", "while", "where", "which", "their", "there", "these", "those",
    "about", "above", "below", "under", "during", "through", "without", "between", "again", "still", "most",
    "much", "many", "very", "just", "even", "back", "both", "same", "does", "doing", "done", "make", "made",
    "take", "takes", "taken", "give", "gives", "given", "onto", "upon", "here", "what", "whom",
    "damage", "enemy", "enemies", "combat", "hand", "pile", "deck", "block", "attack", "attacks", "skill", "skills",
    "power", "powers", "energy", "random", "choose", "target", "player", "players", "ally", "allies",
    "whenever", "cannot", "could", "would", "should", "additional", "instead", "extra", "equal", "double",
    "twice", "triple", "half", "total", "remaining", "current", "unblocked", "played", "drawn", "gained", "dealt",
    "apply", "applied", "create", "created", "repeat", "effect", "effects", "start", "number", "amount", "value",
    "zero", "single", "multi", "base", "diff", "show", "plural", "energyicons", "energyprefix",
    "hitcount", "calculationbase", "calculateddamage", "extradamage", "calculatedblock", "extrablock",
    "calculationextra", "calculatedhit",
    "maxhp", "gold", "potion", "potions", "relic", "relics", "floor", "room", "boss", "elite",
))

_RE_PLURAL = re.compile(r"\{[^{}]*?:plural:([^|{}]*)\|[^{}]*\}")
_RE_SHOW = re.compile(r"\{[^{}]*?:show:([^|{}]*)(?:\|[^{}]*)?\}")
_RE_CHOOSE = re.compile(r"\{[^{}]*?:choose\([^)]*\):([^|{}]*)\|[^{}]*\}")
_RE_BRACE = re.compile(r"\{[^{}]*\}")
_RE_HIGHLIGHT = re.compile(r"\[[a-z]+\](.*?)\[/[a-z]+\]", flags=re.IGNORECASE | re.DOTALL)
_RE_TAG = re.compile(r"\[/?[a-z]+\]", flags=re.IGNORECASE)
_RE_ALPHA = re.compile(r"[A-Za-z]+")
_RE_ALPHA4 = re.compile(r"[A-Za-z]{4,}")
_RE_NONALPHA = re.compile(r"[^a-z]+")


def draftable_card_pools(vocab: Vocab, catalog: Catalog | None) -> dict[int, np.ndarray]:
    """Per character vocab id (>= 2): sorted int64 array of its draftable individual card ids.

    Reads ``character`` and ``rarity in ("Common", "Uncommon", "Rare")`` directly from ``catalog``.
    Falls back to non-basic character cards if a character has no matching rarities, or all real
    cards (vocab ids ``>= 2``) when ``catalog`` is absent.
    """
    n_chars = vocab.size("character")
    n_cards = vocab.size("card")
    all_cards = np.arange(2, n_cards, dtype=np.int64)
    if catalog is None or "card" not in catalog.entries:
        return {ch: all_cards.copy() for ch in range(2, n_chars)}

    char_entries = vocab["character"].entries
    draftable: dict[int, list[int]] = {ch: [] for ch in range(2, n_chars)}
    fallback: dict[int, list[int]] = {ch: [] for ch in range(2, n_chars)}
    for cid in catalog.entries["card"]:
        if cid < 2:
            continue
        rec = catalog.entry("card", cid, 0)
        if not rec:
            continue
        ch_name = rec.get("character")
        if not ch_name:
            continue
        ch_id = vocab.id("character", str(ch_name))
        if ch_id < 2 or ch_id >= n_chars or char_entries[ch_id] != ch_name:
            continue
        rarity = str(rec.get("rarity") or "")
        if rarity in _DRAFTABLE_RARITIES:
            draftable[ch_id].append(int(cid))
        elif rarity not in _EXCLUDED_FALLBACK_RARITIES:
            fallback[ch_id].append(int(cid))

    pools: dict[int, np.ndarray] = {}
    for ch in range(2, n_chars):
        ids = draftable[ch] or fallback[ch]
        pools[ch] = np.sort(np.asarray(ids, dtype=np.int64)) if ids else all_cards.copy()
    return pools


def _unwrap_templates(text: str) -> str:
    """Unwrap STS2 localization templates (plural / show / choose) into their surface text branch."""
    prev = ""
    while prev != text:
        prev = text
        text = _RE_PLURAL.sub(r"\1", text)
        text = _RE_SHOW.sub(r"\1", text)
        text = _RE_CHOOSE.sub(r"\1", text)
        text = _RE_BRACE.sub(" ", text)
    return text


def _canonical_stem(token: str, *, min_len: int = 3) -> str:
    """Normalize a variable/keyword/tag/text token to a lowercase root stem without hardcoded terms."""
    t = _RE_NONALPHA.sub("", token.lower())
    if len(t) < min_len:
        return ""
    if t.endswith("power") and len(t) > 7:
        t = t[:-5]
    if t.endswith("ies") and len(t) > 5:
        t = t[:-3] + "y"
    elif t.endswith("es") and len(t) > 5 and t[-3] in "shxz":
        t = t[:-2]
    elif t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        t = t[:-1]
    if t.endswith("ed") and len(t) > 5:
        t = t[:-2]
    elif t.endswith("ing") and len(t) > 6:
        t = t[:-3]
    return t if len(t) >= min_len else ""


def discover_mechanic_groups(
    vocab: Vocab,
    catalog: Catalog | None,
    *,
    min_size: int = 3,
    max_frac: float = 0.25,
    max_size: int = 18,
    dedup_jaccard: float = 0.85,
) -> dict[int, tuple[tuple[str, np.ndarray], ...]]:
    """Automatically compute per-character mechanic card groups from ``catalog.json`` (zero hardcoded lists).

    For each character's draftable pool, extracts normalized stems from card ``vars`` keys, ``keywords``,
    ``tags``, highlighted markup spans in ``text`` (after unwrapping localization templates), and informative
    plain-text content words. Groups outside ``[min_size, min(max_size, max(6, int(max_frac * pool)))]`` are
    dropped, and near-duplicate card sets (Jaccard >= ``dedup_jaccard``) are collapsed keeping the larger set.
    """
    pools = draftable_card_pools(vocab, catalog)
    if catalog is None or "card" not in catalog.entries:
        return {ch: () for ch in pools}

    out: dict[int, tuple[tuple[str, np.ndarray], ...]] = {}
    for ch, pool in pools.items():
        if len(pool) < min_size:
            out[ch] = ()
            continue
        raw: dict[str, set[int]] = defaultdict(set)
        for cid_np in pool:
            cid = int(cid_np)
            rec = catalog.entry("card", cid, 0)
            if not rec:
                continue
            feats: set[str] = set()
            vars_obj = rec.get("vars")
            if isinstance(vars_obj, dict):
                for vk in vars_obj:
                    s = _canonical_stem(str(vk), min_len=3)
                    if s and s not in _GENERIC_STOPWORDS:
                        feats.add(s)
            for kw in rec.get("keywords") or ():
                s = _canonical_stem(str(kw), min_len=3)
                if s and s not in _GENERIC_STOPWORDS:
                    feats.add(s)
            for tg in rec.get("tags") or ():
                s = _canonical_stem(str(tg), min_len=2)
                if s and s not in _GENERIC_STOPWORDS:
                    feats.add(s)
            txt_raw = rec.get("text") or rec.get("plain_text") or ""
            if txt_raw:
                txt = _unwrap_templates(str(txt_raw))
                for span in _RE_HIGHLIGHT.findall(txt):
                    words = _RE_ALPHA.findall(span)
                    if len(words) >= 2:
                        joined = "".join(w.lower() for w in words)
                        if len(joined) >= 4 and joined not in _GENERIC_STOPWORDS:
                            feats.add(joined)
                    for w in words:
                        s = _canonical_stem(w, min_len=3)
                        if s and s not in _GENERIC_STOPWORDS:
                            feats.add(s)
                plain = _RE_TAG.sub(" ", txt)
                for w in _RE_ALPHA4.findall(plain):
                    s = _canonical_stem(w, min_len=4)
                    if s and s not in _GENERIC_STOPWORDS:
                        feats.add(s)
            for feat in feats:
                raw[feat].add(cid)

        cap_size = min(max_size, max(6, int(max_frac * len(pool))))
        cands = [(k, sorted(v)) for k, v in raw.items() if min_size <= len(v) <= cap_size]
        cands.sort(key=lambda item: (-len(item[1]), item[0]))
        kept: list[tuple[str, set[int], np.ndarray]] = []
        for key, ids in cands:
            ss = set(ids)
            dup = False
            for _kk, ks, _arr in kept:
                inter = len(ss & ks)
                if inter and inter / len(ss | ks) >= dedup_jaccard:
                    dup = True
                    break
            if not dup:
                kept.append((key, ss, np.asarray(ids, dtype=np.int64)))
        out[ch] = tuple((key, arr) for key, _ss, arr in kept)
    return out


def shop_card_section_keys(vocab: Vocab) -> frozenset[int]:
    """Vocab ids in ``shop_section`` corresponding to single-card additions or removals."""
    if "shop_section" not in vocab.categories:
        return frozenset()
    entries = vocab["shop_section"].entries
    out: list[int] = []
    for name in ("CHARACTER_CARD", "COLORLESS_CARD", "CARD_REMOVAL"):
        idx = vocab.id("shop_section", name)
        if 0 <= idx < len(entries) and entries[idx] == name:
            out.append(idx)
    return frozenset(out)
