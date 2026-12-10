"""Per-episode random card ban (:class:`RandomBanConfig`, :class:`RandomBanSampler`, telemetry).

Zero hardcoded card names, character names, mechanic groups, or enemy names exist in this module:
each active ban episode draws a uniform random subset of a character's non-basic draftable cards
from :func:`spire.mechanics.draftable_card_pools` and masks those cards on ``CARD_REWARD`` and
``SHOP`` screens through the existing ``CYCLE_BAN_SLOTS`` action mask (zero new network inputs).
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .mechanics import draftable_card_pools
from .metrics import COUNTED
from .proto import Frame
from .schema import ActionCol, CardCol, G, Kind, OptionCol, OptionKind, Table, Verb
from .tokenize import CYCLE_BAN_SLOTS, MAX_RANDOM_BAN_CARDS
from .vocab import Catalog, Vocab

_PICK = int(Verb.PICK_OFFER_CARD)
_CHOOSE = int(Verb.CHOOSE_OPTION)
_DISCARD_POTION = int(Verb.DISCARD_POTION)
_CARD_REWARD = int(Kind.CARD_REWARD)
_SHOP = int(Kind.SHOP)
_OPT_SHOP = int(OptionKind.SHOP_ENTRY)
_A_VERB = int(ActionCol.VERB)
_A_SRC_T = int(ActionCol.SRC_TABLE)
_A_SRC_R = int(ActionCol.SRC_ROW)
_T_CARDS = int(Table.CARDS)
_T_OPTIONS = int(Table.OPTIONS)
_C_ID = int(CardCol.CARD_ID)
_O_KIND = int(OptionCol.KIND)
_O_KEY = int(OptionCol.KEY_ID)
_O_REF_T = int(OptionCol.REF_TABLE)
_O_REF_R = int(OptionCol.REF_ROW)

_DET_DOMAIN = "spire-random-ban:v1"
_STAT_KEYS = (
    "ban_episodes",
    "free_episodes",
    "ban_wins",
    "ban_losses",
    "free_wins",
    "free_losses",
    "ban_screens",
    "ban_actions_masked",
    "ban_capacity_hits",
    "ban_cards_sum",
)


def _canonical_seed(seed: str) -> str:
    """``SeedHelper.CanonicalizeSeed``: upper case, O -> 0, I -> 1, trimmed."""
    return seed.upper().replace("O", "0").replace("I", "1").strip()


def pack_ban_cards(
    banned_cards: Sequence[int] | frozenset[int],
    width: int = MAX_RANDOM_BAN_CARDS,
) -> NDArray[np.int16]:
    """Encode an episode's banned card vocab IDs into a fixed-width sorted int16 vector (0 = PAD)."""
    out = np.zeros(width, np.int16)
    if not banned_cards:
        return out
    ids = sorted({int(c) for c in banned_cards if int(c) > 0})
    if not ids:
        return out
    n = min(len(ids), width)
    assert ids[n - 1] <= 32767, f"card vocab id {ids[n - 1]} exceeds int16 max"
    out[:n] = ids[:n]
    return out


def _shop_buy_card_keys(vocab: Vocab) -> frozenset[int]:
    """Vocab ids in ``shop_section`` corresponding to purchasable cards (excluding removal/relic/potion)."""
    if "shop_section" not in vocab.categories:
        return frozenset()
    entries = vocab["shop_section"].entries
    out: list[int] = []
    for name in ("CHARACTER_CARD", "COLORLESS_CARD"):
        idx = vocab.id("shop_section", name)
        if 0 <= idx < len(entries) and entries[idx] == name:
            out.append(idx)
    return frozenset(out)


@dataclass(frozen=True)
class RandomBanConfig:
    """Training configuration for per-episode random card bans (default OFF = bit-identical no-op)."""

    p_episode: float = 0.0
    ban_frac: float = 0.30
    seed: int = 0

    def __post_init__(self) -> None:
        assert (
            not isinstance(self.p_episode, bool)
            and isinstance(self.p_episode, (int, float))
            and math.isfinite(self.p_episode)
            and 0.0 <= self.p_episode <= 1.0
        ), f"random_ban.p_episode {self.p_episode!r}: must be finite in [0.0, 1.0]"
        assert (
            not isinstance(self.ban_frac, bool)
            and isinstance(self.ban_frac, (int, float))
            and math.isfinite(self.ban_frac)
            and 0.0 <= self.ban_frac < 1.0
        ), f"random_ban.ban_frac {self.ban_frac!r}: must be finite in [0.0, 1.0)"
        if self.p_episode > 0.0:
            assert self.ban_frac > 0.0, (
                f"random_ban.p_episode={self.p_episode} requires 0.0 < ban_frac < 1.0, got {self.ban_frac}"
            )
        assert isinstance(self.seed, int) and not isinstance(self.seed, bool), (
            f"random_ban.seed {self.seed!r}: must be int"
        )

    @property
    def on(self) -> bool:
        return self.p_episode > 0.0


class RandomBanSampler:
    """Episode-level random card ban sampler and ``CARD_REWARD`` / ``SHOP`` action-row masker.

    Precomputes per-character non-basic draftable card pools via :func:`draftable_card_pools` and
    purchasable shop card section keys from ``vocab``. Contains zero hardcoded character, card,
    mechanic, or enemy names.
    """

    def __init__(self, cfg: RandomBanConfig, vocab: Vocab, catalog: Catalog | None) -> None:
        self.cfg = cfg
        self.pools: dict[int, NDArray[np.int64]] = draftable_card_pools(vocab, catalog)
        self.shop_card_keys: frozenset[int] = _shop_buy_card_keys(vocab)
        self._char_names: tuple[str, ...] = (
            tuple(vocab["character"].entries) if "character" in vocab.categories else ()
        )
        self._card_names: tuple[str, ...] = (
            tuple(vocab["card"].entries) if "card" in vocab.categories else ()
        )

    def _char_name(self, char_id: int) -> str:
        return self._char_names[char_id] if 0 <= char_id < len(self._char_names) else str(char_id)

    def card_names(self, card_ids: Sequence[int] | frozenset[int]) -> list[str]:
        """Sorted card vocab names for ``card_ids`` (for telemetry / JSONL logs)."""
        names = self._card_names
        n = len(names)
        return sorted(names[int(cid)] for cid in card_ids if 0 <= int(cid) < n)

    @staticmethod
    def _ban_count(pool_size: int, ban_frac: float) -> int:
        if pool_size <= 0 or ban_frac <= 0.0:
            return 0
        return min(pool_size, max(1, round(pool_size * ban_frac)))

    def sample_episode(self, characters: Sequence[int], rng: np.random.Generator) -> frozenset[int]:
        """Sample an episode's banned card set with probability ``cfg.p_episode``; ``frozenset()`` otherwise."""
        if not self.cfg.on:
            return frozenset()
        if float(rng.random()) >= self.cfg.p_episode:
            return frozenset()
        banned: set[int] = set()
        for ch in dict.fromkeys(int(c) for c in characters):
            pool = self.pools.get(ch)
            if pool is None or len(pool) == 0:
                continue
            k = self._ban_count(len(pool), self.cfg.ban_frac)
            if k > 0:
                chosen = rng.choice(pool, size=k, replace=False)
                banned.update(int(x) for x in chosen.tolist())
        return frozenset(banned)

    def deterministic_ban_set(
        self,
        characters: Sequence[int],
        episode_seed: str,
        *,
        ban_frac: float,
        salt: int,
    ) -> frozenset[int]:
        """Deterministically derive per-seed banned cards from ``(salt, canonical_seed(episode_seed), char_name)``."""
        assert (
            not isinstance(ban_frac, bool)
            and isinstance(ban_frac, (int, float))
            and math.isfinite(ban_frac)
            and 0.0 <= ban_frac < 1.0
        ), f"ban_frac {ban_frac!r}: must be finite in [0.0, 1.0)"
        assert isinstance(salt, int) and not isinstance(salt, bool), f"salt {salt!r}: must be int"
        if ban_frac == 0.0:
            return frozenset()
        canon = _canonical_seed(str(episode_seed))
        banned: set[int] = set()
        for ch in dict.fromkeys(int(c) for c in characters):
            pool = self.pools.get(ch)
            if pool is None or len(pool) == 0:
                continue
            char_name = self._char_name(ch)
            payload = f"{_DET_DOMAIN}|{salt}|{canon}|{char_name}".encode("utf-8")
            digest = hashlib.sha256(payload).digest()
            rng = np.random.default_rng(list(struct.unpack("<4Q", digest)))
            k = self._ban_count(len(pool), ban_frac)
            if k > 0:
                chosen = rng.choice(pool, size=k, replace=False)
                banned.update(int(x) for x in chosen.tolist())
        return frozenset(banned)

    def ban_action_rows(
        self,
        frame: Frame,
        existing_bans: Sequence[int],
        banned_cards: frozenset[int],
    ) -> tuple[int, ...]:
        """Return legal action rows that pick or buy a card in ``banned_cards``.

        Covers ``CARD_REWARD`` (``Verb.PICK_OFFER_CARD``) and ``SHOP`` (``Verb.CHOOSE_OPTION`` on a
        ``SHOP_ENTRY`` option with ``KEY_ID in ("CHARACTER_CARD", "COLORLESS_CARD")`` and
        ``REF_TABLE == Table.CARDS``).

        Safety invariant: NEVER returns rows whose banning on top of ``existing_bans`` would leave
        zero legal actions on ``frame`` (returns ``()`` instead).
        """
        if not banned_cards:
            return ()
        g = frame.gvals
        kind = int(g[G.KIND])
        if kind != _CARD_REWARD and kind != _SHOP:
            return ()
        n_act = frame.n_actions
        if n_act <= 1:
            return ()
        existing_set = {int(b) for b in existing_bans if 0 <= int(b) < n_act}
        remaining_before = n_act - len(existing_set)
        if remaining_before <= 1:
            return ()

        acts = frame.actions
        cards = frame.table(Table.CARDS)
        cand: list[int] = []

        if kind == _CARD_REWARD:
            for r in range(n_act):
                if r in existing_set:
                    continue
                if int(acts[r, _A_VERB]) == _PICK and int(acts[r, _A_SRC_T]) == _T_CARDS:
                    sr = int(acts[r, _A_SRC_R])
                    if 0 <= sr < len(cards) and int(cards[sr, _C_ID]) in banned_cards:
                        cand.append(r)
        else:
            skeys = self.shop_card_keys
            if not skeys:
                return ()
            opts = frame.table(Table.OPTIONS)
            for r in range(n_act):
                if r in existing_set:
                    continue
                if int(acts[r, _A_VERB]) == _CHOOSE and int(acts[r, _A_SRC_T]) == _T_OPTIONS:
                    sr = int(acts[r, _A_SRC_R])
                    if not (0 <= sr < len(opts)):
                        continue
                    if int(opts[sr, _O_KIND]) != _OPT_SHOP:
                        continue
                    if int(opts[sr, _O_KEY]) not in skeys:
                        continue
                    if int(opts[sr, _O_REF_T]) != _T_CARDS:
                        continue
                    rr = int(opts[sr, _O_REF_R])
                    if 0 <= rr < len(cards) and int(cards[rr, _C_ID]) in banned_cards:
                        cand.append(r)

        if not cand or len(cand) >= remaining_before:
            return ()
        return tuple(cand)


def stamp_random_ban_history(
    history: NDArray[np.int16],
    frame: Frame,
    sampler: RandomBanSampler,
    banned_cards: frozenset[int],
    *,
    allow_evict_soft_potion: bool = False,
) -> tuple[tuple[int, ...], int]:
    """Merge random-ban action rows into ``history[-CYCLE_BAN_SLOTS:]`` in place.

    Preserves existing cycle/commit bans, enforces the safety invariant (never leaves zero legal
    actions), and respects ``CYCLE_BAN_SLOTS``. When ``allow_evict_soft_potion=True`` (used only on
    copied evaluation buffers), soft ``DISCARD_POTION`` bans yield slots to random-ban rows.

    Returns ``(applied_ban_rows, capacity_hits)``.
    """
    if not banned_cards:
        return (), 0
    slots = history[-CYCLE_BAN_SLOTS:]
    if int(slots[0]) < 0:  # removal rule single-row encoding (never CARD_REWARD / SHOP)
        return (), 0
    n_act = frame.n_actions
    if n_act <= 1:
        return (), 0
    cur = [int(v) - 1 for v in slots.tolist() if int(v) > 0 and 0 <= int(v) - 1 < n_act]
    cur = list(dict.fromkeys(cur))

    if allow_evict_soft_potion:
        acts = frame.actions
        core = [r for r in cur if int(acts[r, _A_VERB]) != _DISCARD_POTION]
        soft = [r for r in cur if int(acts[r, _A_VERB]) == _DISCARD_POTION]
        cand = sampler.ban_action_rows(frame, core, banned_cards)
        if not cand:
            return (), 0
        rem = max(0, CYCLE_BAN_SLOTS - len(core))
        applied = list(cand[:rem])
        cap_hits = len(cand) - len(applied)
        merged = list(core) + applied
        pot_cap = min(CYCLE_BAN_SLOTS, max(0, n_act - 1))
        for r in soft:
            if r not in merged and len(merged) < pot_cap:
                merged.append(r)
        slots[:] = 0
        if merged:
            slots[:len(merged)] = [r + 1 for r in merged]
        return tuple(applied), cap_hits

    cand = sampler.ban_action_rows(frame, cur, banned_cards)
    if not cand:
        return (), 0
    rem = min(max(0, CYCLE_BAN_SLOTS - len(cur)), max(0, n_act - 1 - len(cur)))
    applied = list(cand[:rem])
    cap_hits = len(cand) - len(applied)
    if not applied:
        return (), cap_hits
    merged = list(cur) + applied
    slots[:] = 0
    slots[:len(merged)] = [r + 1 for r in merged]
    return tuple(applied), cap_hits


class RandomBanStats:
    """Actor-side per-interval telemetry accumulator for per-episode random card bans."""

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self.ban_episodes: int = 0
        self.free_episodes: int = 0
        self.ban_wins: int = 0
        self.ban_losses: int = 0
        self.free_wins: int = 0
        self.free_losses: int = 0
        self.ban_screens: int = 0
        self.ban_actions_masked: int = 0
        self.ban_capacity_hits: int = 0
        self.ban_cards_sum: int = 0

    def record_episode_start(self, n_banned_cards: int) -> None:
        n = int(n_banned_cards)
        if n > 0:
            self.ban_episodes += 1
            self.ban_cards_sum += n
        else:
            self.free_episodes += 1

    def record_ban(self, n_masked: int, capacity_hits: int = 0) -> None:
        if n_masked > 0:
            self.ban_screens += 1
            self.ban_actions_masked += int(n_masked)
        if capacity_hits > 0:
            self.ban_capacity_hits += int(capacity_hits)

    def record_episode_end(self, is_ban: bool, result: str) -> None:
        if result not in COUNTED:
            return
        if is_ban:
            if result == "win":
                self.ban_wins += 1
            else:
                self.ban_losses += 1
        else:
            if result == "win":
                self.free_wins += 1
            else:
                self.free_losses += 1

    def take(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "ban_episodes": self.ban_episodes,
            "free_episodes": self.free_episodes,
            "ban_wins": self.ban_wins,
            "ban_losses": self.ban_losses,
            "free_wins": self.free_wins,
            "free_losses": self.free_losses,
            "ban_screens": self.ban_screens,
            "ban_actions_masked": self.ban_actions_masked,
            "ban_capacity_hits": self.ban_capacity_hits,
            "ban_cards_sum": self.ban_cards_sum,
            "ban_cards_mean": round(self.ban_cards_sum / self.ban_episodes, 2) if self.ban_episodes > 0 else None,
        }
        self._reset()
        return out


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den > 0 else None


def _mean(total: int, count: int) -> float | None:
    return round(total / count, 2) if count > 0 else None


def merge_random_ban_reports(
    reports: Sequence[Mapping[str, Any]],
    totals: dict[str, Any],
) -> dict[str, Any]:
    """Fold actor-report ``random_ban`` intervals into cumulative ``totals`` and return the supervisor summary."""
    iv: dict[str, int] = dict.fromkeys(_STAT_KEYS, 0)
    for k in _STAT_KEYS:
        totals.setdefault(k, 0)

    for r in reports:
        rb = r.get("random_ban")
        if not rb:
            continue
        for k in _STAT_KEYS:
            v = int(rb.get(k, 0))
            iv[k] += v
            totals[k] = int(totals[k]) + v

    def _view(d: Mapping[str, Any]) -> dict[str, Any]:
        be = int(d["ban_episodes"])
        fe = int(d["free_episodes"])
        bw = int(d["ban_wins"])
        bl = int(d["ban_losses"])
        fw = int(d["free_wins"])
        fl = int(d["free_losses"])
        return {
            "ban_episodes": be,
            "free_episodes": fe,
            "ban_episode_share": _rate(be, be + fe),
            "ban_wins": bw,
            "ban_losses": bl,
            "ban_win_rate": _rate(bw, bw + bl),
            "free_wins": fw,
            "free_losses": fl,
            "free_win_rate": _rate(fw, fw + fl),
            "ban_screens": int(d["ban_screens"]),
            "ban_actions_masked": int(d["ban_actions_masked"]),
            "ban_capacity_hits": int(d["ban_capacity_hits"]),
            "ban_cards_mean": _mean(int(d["ban_cards_sum"]), be),
        }

    out = _view(iv)
    out["totals"] = _view(totals)
    return out
