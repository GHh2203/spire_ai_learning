"""Greedy 4-seat panel evaluation with one habit forced on top of the policy (notes/habit; ``spire.habit``).

Writes into ``--out``: the evaluation result (``<panel>/<tag>.json`` + ``.episodes.jsonl``), ``games.jsonl`` (one row
per game: result, floor, bosses, death location, habit counters, always-on ``card_reward_offers``, Act-3 Boss A door
deck snapshots ``act3_door_*``, plus optional plan-selection telemetry) and ``gamelog/`` (full decision records of the
games with seed id < ``--gamelog-games``)."""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import shutil
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

from .actor import RULES_KEYS, EpisodeJob, PolicyOut, TorchPolicy
from .cycle import CycleBan
from .evalpanel import evaluate, load_catalog, load_panel, load_policy_net
from .gamelog import GameLogger
from .habit import HabitOverride, HabitRecorder, write_rows
from .history import PublicHistory
from .host import real_host_spec
from .plans import PlanAdvisor, PlanLibrary, stamp_plan_ban_history
from .proto import Frame, parse_frame
from .random_ban import RandomBanConfig, RandomBanSampler, pack_ban_cards, stamp_random_ban_history
from .removal import load_rule
from .schema import ActionCol, CardCol, G, Kind, MsgType, ResetFlag, SeatCol, Table, Verb, Zone, reset_flags_for
from .synth import keep_trailers, strip_map_in_combat
from .tokenize import CYCLE_BAN_SLOTS, EncodedBatch, Sample, Tokenizer, _frame_bytes, batch_to
from .train import HostSection, make_hosts

PLAN_ASC_MASK = 0xFF
PLAN_ID_SHIFT = 8

_KIND_MAP = int(Kind.MAP)
_KIND_COMBAT = int(Kind.COMBAT)
_KIND_CARD_REWARD = int(Kind.CARD_REWARD)
_KIND_SHOP = int(Kind.SHOP)
_MSG_OBS = int(MsgType.OBS)
_ZONE_DECK = int(Zone.DECK)
_ZONE_OFFER = int(Zone.OFFER)
_COMBAT_DECK_ZONES = (
    int(Zone.HAND),
    int(Zone.DRAW),
    int(Zone.DISCARD),
    int(Zone.EXHAUST),
    int(Zone.PLAY),
)
_VERB_PICK_OFFER = int(Verb.PICK_OFFER_CARD)
_VERB_DISCARD_POTION = int(Verb.DISCARD_POTION)
_VERB_USE_POTION = int(Verb.USE_POTION)


def pack_plan_cond(asc: int, plan_id: int) -> int:
    """Pack ascension (low byte) and plan id (high byte) into ``cond[:, 0]``."""
    return (int(asc) & PLAN_ASC_MASK) | (int(plan_id) << PLAN_ID_SHIFT)


def _extract_zone_card_counts(frame: Frame, zones: tuple[int, ...], *, seat: int) -> list[tuple[int, int]]:
    """Return ``[(card_id, count), ...]`` from ``Table.CARDS`` for ``seat`` in ``zones``."""
    cards = frame.table(Table.CARDS)
    if len(cards) == 0:
        return []
    zcol = cards[:, CardCol.ZONE]
    scol = cards[:, CardCol.SEAT]
    if len(zones) == 1:
        mask = (zcol == zones[0]) & (scol == seat)
    else:
        mask = np.isin(zcol, zones) & (scol == seat)
    rows = np.flatnonzero(mask)
    if len(rows) == 0:
        return []
    cids = cards[rows, CardCol.CARD_ID].tolist()
    cnts = cards[rows, CardCol.COUNT].tolist()
    return [(int(cid), int(cnt) if int(cnt) > 1 else 1) for cid, cnt in zip(cids, cnts)]


def _card_counts_to_names(counts: Sequence[tuple[int, int]], card_names: Sequence[str]) -> list[str]:
    """Expand ``(card_id, count)`` pairs to sorted uppercase base card names preserving duplicates."""
    out: list[str] = []
    n_names = len(card_names)
    for cid, cnt in counts:
        if 2 <= cid < n_names:
            name = str(card_names[cid]).strip().upper()
            if name and name not in ("<PAD>", "<UNK>"):
                out.extend([name] * (cnt if cnt > 1 else 1))
    out.sort()
    return out


def extract_deck_cards(
    frame: Frame,
    card_names: Sequence[str],
    *,
    seat: int | None = None,
    zones: tuple[int, ...] = (_ZONE_DECK,),
) -> list[str]:
    """Extract sorted uppercase card names (preserving duplicates) from ``zones`` for ``seat``."""
    s = int(frame.gvals[G.ACTING_SEAT]) if seat is None else int(seat)
    return _card_counts_to_names(_extract_zone_card_counts(frame, zones, seat=s), card_names)


def extract_card_reward_offers(frame: Frame, card_names: Sequence[str]) -> list[str]:
    """Extract offered card vocab names from a ``CARD_REWARD`` frame for the acting seat."""
    cards = frame.table(Table.CARDS)
    if len(cards) == 0:
        return []
    seat = int(frame.gvals[G.ACTING_SEAT])
    mask = (cards[:, CardCol.ZONE] == _ZONE_OFFER) & (cards[:, CardCol.SEAT] == seat)
    rows = np.flatnonzero(mask)
    if len(rows) > 0:
        order = np.argsort(cards[rows, CardCol.POS], kind="stable")
        rows = rows[order]
    else:
        acts = frame.actions
        picks = np.flatnonzero(
            (acts[:, ActionCol.VERB] == _VERB_PICK_OFFER) & (acts[:, ActionCol.SRC_TABLE] == int(Table.CARDS))
        )
        rows = acts[picks, ActionCol.SRC_ROW]
    out: list[str] = []
    n_names = len(card_names)
    for r in rows.tolist():
        if 0 <= r < len(cards):
            cid = int(cards[r, CardCol.CARD_ID])
            if 0 <= cid < n_names:
                out.append(str(card_names[cid]))
    return out


@dataclass
class _PlanEpisode:
    key: tuple[str, str, int] | None
    cur_plan: int = 0
    last_switch_floor: int = -999
    plan_switches: int = 0
    plan_history: list[dict[str, Any]] = field(default_factory=list)
    card_reward_offers: list[dict[str, Any]] = field(default_factory=list)
    _last_offer_key: tuple[int, int, tuple[str, ...]] | None = None
    _last_offer_step: int = -10
    _last_offer_non_terminal: bool = False
    act3_door_reached: bool = False
    act3_door_deck_size: int | None = None
    act3_door_deck: list[str] | None = None
    act3_door_plan: int | None = None
    act3_door_hp_frac: float | None = None
    _boss_turns: dict[tuple[int, int], int] = field(default_factory=dict)
    _elite_turns: dict[tuple[int, int], int] = field(default_factory=dict)
    _last_ooc_deck: dict[int, list[tuple[int, int]]] = field(default_factory=dict)
    card_reward_screens: int = 0
    card_reward_any_plan_beats_free_004: int = 0
    plan_commit_eligible: int = 0
    plan_commit_overrides: int = 0
    plan_ban_screens: int = 0
    plan_ban_actions_masked: int = 0
    banned_cards: frozenset[int] = field(default_factory=frozenset)
    banned_card_names: list[str] = field(default_factory=list)
    banned_vec: np.ndarray | None = None
    random_ban_screens: int = 0
    random_ban_actions_masked: int = 0


class PlanSelectorController:
    """Inference-time ``V(s, plan)`` / ``P(win | s, plan)`` selector with hysteresis, always-on offer logging,
    Act-3 Boss A door deck snapshot telemetry, and optional ``mode == "ban"`` / fixed-seed random-ban action masking.

    Evaluates candidate plans ``0..plan_slots`` in one batched forward pass ONLY on ``CARD_REWARD``
    (and optionally ``SHOP``) screens, switches plan only when margin >= ``hysteresis`` and
    ``floor - last_switch_floor >= min_floor_gap``, and stamps ``cur_plan`` into ``cond[:, 0]`` (plus
    ban ``CYCLE_BAN_SLOTS`` into ``history`` when active) on every step with zero extra forward
    passes on other screens. Even when ``plan_select == 'off'`` and ``plan_fixed < 0``, records
    exogenous ``card_reward_offers`` and Act-3 door deck snapshots with negligible overhead.
    """

    def __init__(
        self,
        net: Any,
        tok: Tokenizer,
        *,
        plan_select: str = "off",
        plan_slots: int = 0,
        hysteresis: float = 0.04,
        min_floor_gap: int = 0,
        eval_shop: bool = False,
        plan_fixed: int = -1,
        log_offers: bool = True,
        plan_lib: PlanLibrary | None = None,
        random_ban_sampler: RandomBanSampler | None = None,
        random_ban_frac: float = 0.0,
        random_ban_seed: int = 20261127,
        device: str | torch.device | None = None,
        stream: Any = None,
    ) -> None:
        assert plan_select in ("off", "value", "pwin"), f"invalid plan_select {plan_select!r}"
        assert plan_slots >= 0, f"plan_slots must be >= 0, got {plan_slots}"
        assert hysteresis >= 0.0, f"hysteresis must be >= 0, got {hysteresis}"
        assert min_floor_gap >= 0, f"min_floor_gap must be >= 0, got {min_floor_gap}"
        assert not (plan_select != "off" and plan_fixed >= 0), "cannot combine plan_select with plan_fixed"
        if plan_select != "off":
            assert plan_slots >= 1, "plan_select requires plan_slots >= 1"
        if plan_fixed > 0:
            pure_ban = (plan_lib is not None and plan_lib.is_ban_plan(plan_fixed))
            if not (pure_ban and plan_slots == 0):
                assert plan_slots >= plan_fixed, f"plan_fixed={plan_fixed} exceeds plan_slots={plan_slots}"
        assert math.isfinite(random_ban_frac) and 0.0 <= random_ban_frac < 1.0, (
            f"random_ban_frac must be in [0.0, 1.0), got {random_ban_frac}"
        )
        assert isinstance(random_ban_seed, int) and not isinstance(random_ban_seed, bool), (
            f"random_ban_seed must be int, got {random_ban_seed!r}"
        )

        self.net = net
        self.tok = tok
        self.plan_select = plan_select
        self.plan_slots = int(plan_slots)
        self.hysteresis = float(hysteresis)
        self.min_floor_gap = int(min_floor_gap)
        self.eval_shop = bool(eval_shop)
        self.plan_fixed = int(plan_fixed)
        self.plan_active = (plan_select != "off") or (plan_fixed >= 0)
        self.plan_lib = plan_lib
        if plan_lib is not None and plan_lib.has_ban_plans and self.plan_active:
            assert tok.config.cycle_ban, "ban plans in habit_eval require tokenizer.cycle_ban = true"
        self.random_ban_sampler = random_ban_sampler
        self.random_ban_frac = float(random_ban_frac)
        self.random_ban_seed = int(random_ban_seed)
        self.random_ban_active = self.random_ban_frac > 0.0
        self.random_ban_input = bool(getattr(getattr(net, "config", None), "random_ban_input", False))
        if self.random_ban_active:
            assert self.random_ban_sampler is not None, "random_ban_frac > 0 requires random_ban_sampler"
            assert tok.config.cycle_ban, "random_ban in habit_eval requires tokenizer.cycle_ban = true"
        self.log_offers = bool(log_offers or self.plan_active)
        self.stream = stream
        if device is not None:
            self.device = torch.device(device)
        else:
            dev = torch.device("cpu")
            if hasattr(net, "parameters"):
                first_p = next(net.parameters(), None)
                if first_p is not None:
                    dev = first_p.device
            self.device = dev
        self._card_names: Sequence[str] = tok.vocab["card"].entries if "card" in tok.vocab.categories else ()
        self._boss_room_id: int = (
            tok.vocab.id("enum:RoomType", "Boss")
            if ("enum:RoomType" in tok.vocab.categories and "Boss" in tok.vocab["enum:RoomType"].index)
            else -1
        )
        self._elite_room_id: int = (
            tok.vocab.id("enum:RoomType", "Elite")
            if ("enum:RoomType" in tok.vocab.categories and "Elite" in tok.vocab["enum:RoomType"].index)
            else -1
        )
        self._init_plan = self.plan_fixed if self.plan_fixed >= 0 else 0

        self._active: dict[int, _PlanEpisode] = {}
        self._by_key: dict[tuple[str, str, int], _PlanEpisode] = {}
        self._frame_to_env: dict[int, int] = {}
        self._env_last_fid: dict[int, int] = {}
        self._cur_enc: EncodedBatch | None = None
        self._cur_frames: list[Frame] = []
        self._cur_env_ids: list[int] = []
        self.eval_forward_calls: int = 0
        self.eval_screens: int = 0
        self.card_reward_screens: int = 0
        self.card_reward_any_plan_beats_free_004: int = 0
        self.plan_beats_free_004_by_plan: dict[str, int] = {
            str(p): 0 for p in range(1, self.plan_slots + 1)
        }
        self.plan_ban_screens: int = 0
        self.plan_ban_actions_masked: int = 0
        self.plan_ban_capacity_hits: int = 0
        self.random_ban_screens: int = 0
        self.random_ban_actions_masked: int = 0
        self.random_ban_capacity_hits: int = 0
        self.random_ban_episodes: int = 0
        self.random_ban_card_count_sum: int = 0

    def _new_episode(self, key: tuple[str, str, int] | None) -> _PlanEpisode:
        ep = _PlanEpisode(key=key, cur_plan=self._init_plan)
        if key is not None:
            self._by_key[key] = ep
        return ep

    def _episode_for(self, env_id: int) -> _PlanEpisode:
        ep = self._active.get(env_id)
        if ep is None:
            ep = self._new_episode(None)
            self._active[env_id] = ep
        return ep

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        if job is None:
            self._active.pop(env_id, None)
            return
        key = (str(job.seed_id), str(job.lineup), int(job.ascension))
        ep = self._new_episode(key)
        if self.random_ban_active:
            assert self.random_ban_sampler is not None
            ep_seed = job.seed if job.seed else str(job.seed_id)
            banned = self.random_ban_sampler.deterministic_ban_set(
                job.characters,
                ep_seed,
                ban_frac=self.random_ban_frac,
                salt=self.random_ban_seed,
            )
            ep.banned_cards = banned
            ep.banned_card_names = self.random_ban_sampler.card_names(banned)
            ep.banned_vec = pack_ban_cards(banned) if banned else None
            self.random_ban_episodes += 1
            self.random_ban_card_count_sum += len(banned)
        self._active[env_id] = ep

    def tag_frame(self, frame: Frame, env_id: int) -> None:
        old_fid = self._env_last_fid.get(env_id)
        if old_fid is not None and self._frame_to_env.get(old_fid) == env_id:
            del self._frame_to_env[old_fid]
        fid = id(frame)
        self._env_last_fid[env_id] = fid
        self._frame_to_env[fid] = env_id

    def register_encoded(self, enc: EncodedBatch, ordered_frames: list[Frame]) -> None:
        env_ids: list[int] = []
        for f in ordered_frames:
            eid = self._frame_to_env.pop(id(f), -1)
            assert eid >= 0, "untagged frame reached PlanSelectorController.register_encoded"
            env_ids.append(eid)
        self._cur_enc = enc
        self._cur_frames = ordered_frames
        self._cur_env_ids = env_ids

    def _should_eval_screen(self, frame: Frame) -> bool:
        if self.plan_select == "off" or self.plan_slots < 1:
            return False
        kind = int(frame.gvals[G.KIND])
        return kind == _KIND_CARD_REWARD or (self.eval_shop and kind == _KIND_SHOP)

    def _eval_plan_scores(
        self,
        base_samples: Sequence[Sample],
        base_frames: Sequence[Frame] | None = None,
        base_banned: Sequence[frozenset[int]] | None = None,
    ) -> np.ndarray:
        """Score ``plan_id = 0..plan_slots`` for every sample in ``base_samples`` in ONE batched forward pass."""
        n_choices = self.plan_slots + 1
        expanded: list[Sample] = []
        has_ban = self.plan_lib is not None and self.plan_lib.has_ban_plans
        for idx, s in enumerate(base_samples):
            asc = int(s.cond[0]) & PLAN_ASC_MASK
            fr = base_frames[idx] if base_frames is not None else None
            rb = base_banned[idx] if base_banned is not None else frozenset()
            for p in range(n_choices):
                c = s.cond.copy()
                c[0] = pack_plan_cond(asc, p)
                h = s.history
                copied = False
                if has_ban and fr is not None and self.plan_lib is not None and self.plan_lib.is_ban_plan(p):
                    h = s.history.copy()
                    copied = True
                    stamp_plan_ban_history(h, fr, self.plan_lib, p, allow_evict_soft_potion=True)
                if self.random_ban_active and rb and fr is not None and self.random_ban_sampler is not None:
                    if not copied:
                        h = s.history.copy()
                    stamp_random_ban_history(h, fr, self.random_ban_sampler, rb, allow_evict_soft_potion=True)
                bc = pack_ban_cards(rb) if (self.random_ban_input and self.random_ban_active and rb) else s.ban_cards
                expanded.append(Sample(s.types, s.raw, s.rel, s.edges, c, s.counts, h, bc))
        batch = self.tok.collate(expanded)
        dev = self.device
        use_bf16 = dev.type == "cuda"
        stream_ctx = torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()
        with stream_ctx, torch.inference_mode(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            b_dev = batch_to(batch, dev) if dev.type != "cpu" else batch
            out = self.net(b_dev)
            if self.plan_select == "pwin":
                vals = torch.sigmoid(out["pwin_logit"].float())
            else:
                vals = out["value"].float()
            scores = vals.detach().cpu().numpy().astype(np.float64, copy=False)
        self.eval_forward_calls += 1
        return scores.reshape(len(base_samples), n_choices)

    def _apply_plan_decision(self, ep: _PlanEpisode, frame: Frame, scores: np.ndarray) -> None:
        g = frame.gvals
        floor = int(g[G.TOTAL_FLOOR])
        act = int(g[G.ACT_INDEX]) + 1
        try:
            kind_name = Kind(int(g[G.KIND])).name
        except ValueError:
            kind_name = str(int(g[G.KIND]))
        old_p = ep.cur_plan
        best_p = int(np.argmax(scores))
        margin = float(scores[best_p]) - float(scores[old_p])
        margin_ok = (margin >= self.hysteresis - 1e-7) if self.hysteresis > 0.0 else (margin > 0.0)
        gap_ok = (floor - ep.last_switch_floor) >= self.min_floor_gap
        switched = (best_p != old_p) and margin_ok and gap_ok
        if switched:
            ep.cur_plan = best_p
            ep.last_switch_floor = floor
            ep.plan_switches += 1
        if int(g[G.KIND]) == _KIND_CARD_REWARD and len(scores) >= 2:
            self.card_reward_screens += 1
            ep.card_reward_screens += 1
            free_v = float(scores[0])
            any_beat = False
            for p in range(1, len(scores)):
                if float(scores[p]) - free_v >= 0.04 - 1e-7:
                    pk = str(p)
                    self.plan_beats_free_004_by_plan[pk] = self.plan_beats_free_004_by_plan.get(pk, 0) + 1
                    any_beat = True
            if any_beat:
                self.card_reward_any_plan_beats_free_004 += 1
                ep.card_reward_any_plan_beats_free_004 += 1
        ep.plan_history.append({
            "floor": floor,
            "act": act,
            "kind": kind_name,
            "prev": old_p,
            "next": ep.cur_plan,
            "switched": switched,
            "scores": [round(float(x), 4) for x in scores.tolist()],
        })

    def prepare_frames_and_samples(
        self,
        frames: Sequence[Frame],
        samples: Sequence[Sample],
        env_ids: Sequence[int],
    ) -> None:
        """Evaluate plan switches for eligible frames in one batched forward pass, then stamp ``cond[0]`` and ban slots."""
        cand_idx: list[int] = []
        cand_samples: list[Sample] = []
        cand_frames: list[Frame] = []
        for idx, (frame, samp) in enumerate(zip(frames, samples)):
            if self._should_eval_screen(frame):
                cand_idx.append(idx)
                cand_samples.append(samp)
                cand_frames.append(frame)
        if cand_samples:
            self.eval_screens += len(cand_samples)
            cand_banned = (
                [self._episode_for(env_ids[i]).banned_cards for i in cand_idx]
                if self.random_ban_active else None
            )
            score_mat = self._eval_plan_scores(cand_samples, cand_frames, cand_banned)
            for row_i, idx in enumerate(cand_idx):
                ep = self._episode_for(env_ids[idx])
                self._apply_plan_decision(ep, frames[idx], score_mat[row_i])
        if self.plan_active:
            has_ban = self.plan_lib is not None and self.plan_lib.has_ban_plans
            for frame, samp, eid in zip(frames, samples, env_ids):
                ep = self._episode_for(eid)
                if self.plan_slots > 0:
                    samp.cond[0] = pack_plan_cond(int(samp.cond[0]), ep.cur_plan)
                if has_ban and self.plan_lib is not None and self.plan_lib.is_ban_plan(ep.cur_plan):
                    applied, cap_hits = stamp_plan_ban_history(
                        samp.history, frame, self.plan_lib, ep.cur_plan, allow_evict_soft_potion=False
                    )
                    if applied:
                        self.plan_ban_screens += 1
                        self.plan_ban_actions_masked += len(applied)
                        ep.plan_ban_screens += 1
                        ep.plan_ban_actions_masked += len(applied)
                    if cap_hits:
                        self.plan_ban_capacity_hits += cap_hits
        if self.random_ban_active:
            assert self.random_ban_sampler is not None
            for frame, samp, eid in zip(frames, samples, env_ids):
                ep = self._episode_for(eid)
                if ep.banned_cards:
                    if self.random_ban_input and ep.banned_vec is not None:
                        samp.ban_cards = ep.banned_vec.copy()
                    applied, cap_hits = stamp_random_ban_history(
                        samp.history, frame, self.random_ban_sampler, ep.banned_cards,
                        allow_evict_soft_potion=False,
                    )
                    if applied:
                        self.random_ban_screens += 1
                        self.random_ban_actions_masked += len(applied)
                        ep.random_ban_screens += 1
                        ep.random_ban_actions_masked += len(applied)
                    if cap_hits:
                        self.random_ban_capacity_hits += cap_hits

    def prepare_slice(self, enc: EncodedBatch, lo: int, hi: int) -> None:
        """Prepare slice ``lo:hi`` of an ``EncodedBatch`` immediately prior to policy inference."""
        assert self._cur_enc is enc, "EncodedBatch mismatch in PlanSelectorController.prepare_slice"
        frames = self._cur_frames[lo:hi]
        env_ids = self._cur_env_ids[lo:hi]
        cand_pos: list[int] = []
        cand_samples: list[Sample] = []
        cand_frames: list[Frame] = []
        for k, frame in enumerate(frames):
            if self._should_eval_screen(frame):
                cand_pos.append(k)
                cand_samples.append(enc.sample(lo + k))
                cand_frames.append(frame)
        if cand_samples:
            self.eval_screens += len(cand_samples)
            cand_banned = (
                [self._episode_for(env_ids[k]).banned_cards for k in cand_pos]
                if self.random_ban_active else None
            )
            score_mat = self._eval_plan_scores(cand_samples, cand_frames, cand_banned)
            for row_i, k in enumerate(cand_pos):
                ep = self._episode_for(env_ids[k])
                self._apply_plan_decision(ep, frames[k], score_mat[row_i])
        if self.plan_active:
            has_ban = self.plan_lib is not None and self.plan_lib.has_ban_plans
            for k, eid in enumerate(env_ids):
                ep = self._episode_for(eid)
                enc.cond[lo + k, 0] = pack_plan_cond(int(enc.cond[lo + k, 0]), ep.cur_plan)
                if has_ban and self.plan_lib is not None and self.plan_lib.is_ban_plan(ep.cur_plan):
                    applied, cap_hits = stamp_plan_ban_history(
                        enc.history[lo + k], frames[k], self.plan_lib, ep.cur_plan, allow_evict_soft_potion=False
                    )
                    if applied:
                        self.plan_ban_screens += 1
                        self.plan_ban_actions_masked += len(applied)
                        ep.plan_ban_screens += 1
                        ep.plan_ban_actions_masked += len(applied)
                    if cap_hits:
                        self.plan_ban_capacity_hits += cap_hits
        if self.random_ban_active:
            assert self.random_ban_sampler is not None
            for k, eid in enumerate(env_ids):
                ep = self._episode_for(eid)
                if ep.banned_cards:
                    if self.random_ban_input and ep.banned_vec is not None:
                        enc.ensure_ban_cards()[lo + k] = ep.banned_vec
                    applied, cap_hits = stamp_random_ban_history(
                        enc.history[lo + k], frames[k], self.random_ban_sampler, ep.banned_cards,
                        allow_evict_soft_potion=False,
                    )
                    if applied:
                        self.random_ban_screens += 1
                        self.random_ban_actions_masked += len(applied)
                        ep.random_ban_screens += 1
                        ep.random_ban_actions_masked += len(applied)
                    if cap_hits:
                        self.random_ban_capacity_hits += cap_hits

    def _capture_act3_door(self, ep: _PlanEpisode, frame: Frame, seat: int) -> None:
        """Capture Act-3 Boss A door deck, size, active plan, and HP fraction once per episode."""
        ep.act3_door_reached = True
        ep.act3_door_plan = ep.cur_plan

        seats = frame.table(Table.SEATS)
        seat_deck_count = 0
        hp_frac: float | None = None
        if len(seats) > 0:
            srow = seats[seat] if 0 <= seat < len(seats) else seats[0]
            seat_deck_count = int(srow[SeatCol.DECK_COUNT])
            max_hp = int(srow[SeatCol.MAX_HP])
            if max_hp > 0:
                hp_frac = round(float(int(srow[SeatCol.HP])) / float(max_hp), 4)
            else:
                tot_mhp = int(seats[:, SeatCol.MAX_HP].sum())
                if tot_mhp > 0:
                    hp_frac = round(float(int(seats[:, SeatCol.HP].sum())) / float(tot_mhp), 4)
        ep.act3_door_hp_frac = hp_frac

        # Master deck resolution:
        # 1. Zone.DECK directly on this frame (when DECK_IN_COMBAT enabled or synthetic frames)
        deck_counts = _extract_zone_card_counts(frame, (_ZONE_DECK,), seat=seat)
        if not deck_counts:
            # 2. Cached Zone.DECK from the last out-of-combat frame (exact master deck on real host)
            cached_counts = ep._last_ooc_deck.get(seat, ())
            cached_total = sum(cnt for _, cnt in cached_counts)
            if cached_counts and (seat_deck_count <= 0 or cached_total == seat_deck_count):
                deck_counts = list(cached_counts)
            else:
                # 3. Combat piles fallback (if no prior OOC frame, or e.g. a rest removal before AUTO_SINGLE Boss)
                pile_counts = _extract_zone_card_counts(frame, _COMBAT_DECK_ZONES, seat=seat)
                pile_total = sum(cnt for _, cnt in pile_counts)
                if pile_counts and (not cached_counts or (seat_deck_count > 0 and pile_total == seat_deck_count)):
                    deck_counts = pile_counts
                elif cached_counts:
                    deck_counts = list(cached_counts)

        if deck_counts:
            deck_names = _card_counts_to_names(deck_counts, self._card_names)
            ep.act3_door_deck = deck_names
            ep.act3_door_deck_size = len(deck_names)
        else:
            ep.act3_door_deck = None
            ep.act3_door_deck_size = seat_deck_count if seat_deck_count > 0 else None

    def observe_decision(self, env_id: int, frame: Frame, action: int) -> None:
        """Record ``CARD_REWARD`` offers, cache pre-combat deck, and capture Act-3 Boss A door snapshot."""
        ep = self._episode_for(env_id)
        g = frame.gvals
        kind = int(g[G.KIND])
        if int(g[G.IN_COMBAT]) != 0:
            rt = int(g[G.ROOM_TYPE])
            tkey = (int(g[G.TOTAL_FLOOR]), int(g[G.COMBAT_ROUND]))
            if self._boss_room_id >= 0 and rt == self._boss_room_id:
                ep._boss_turns[tkey] = ep._boss_turns.get(tkey, 0) + 1
            elif self._elite_room_id >= 0 and rt == self._elite_room_id:
                ep._elite_turns[tkey] = ep._elite_turns.get(tkey, 0) + 1
        if not ep.act3_door_reached:
            if int(g[G.IN_COMBAT]) == 0:
                cards = frame.table(Table.CARDS)
                if len(cards) > 0:
                    deck_rows = np.flatnonzero(cards[:, CardCol.ZONE] == _ZONE_DECK)
                    if len(deck_rows) > 0:
                        by_seat: dict[int, list[tuple[int, int]]] = {}
                        seats_col = cards[deck_rows, CardCol.SEAT].tolist()
                        cids_col = cards[deck_rows, CardCol.CARD_ID].tolist()
                        cnts_col = cards[deck_rows, CardCol.COUNT].tolist()
                        for s, cid, cnt in zip(seats_col, cids_col, cnts_col):
                            by_seat.setdefault(int(s), []).append((int(cid), int(cnt) if int(cnt) > 1 else 1))
                        ep._last_ooc_deck = by_seat
            elif (
                kind == _KIND_COMBAT
                and int(g[G.ACT_INDEX]) == 2
                and self._boss_room_id >= 0
                and int(g[G.ROOM_TYPE]) == self._boss_room_id
            ):
                self._capture_act3_door(ep, frame, int(g[G.ACTING_SEAT]))

        if not self.log_offers:
            return
        if kind == _KIND_CARD_REWARD:
            floor = int(g[G.TOTAL_FLOOR])
            act = int(g[G.ACT_INDEX]) + 1
            cards = extract_card_reward_offers(frame, self._card_names)
            key = (floor, act, tuple(cards))
            is_dup = (
                ep._last_offer_non_terminal
                and ep._last_offer_key == key
                and frame.step_id == ep._last_offer_step + 1
            )
            if not is_dup:
                ep.card_reward_offers.append({"floor": floor, "act": act, "cards": cards})
            verb = int(frame.actions[action, ActionCol.VERB]) if 0 <= action < frame.n_actions else -1
            if ep.card_reward_offers and verb not in (_VERB_DISCARD_POTION, _VERB_USE_POTION):
                picked_name = None
                if 0 <= action < frame.n_actions and verb == int(Verb.PICK_OFFER_CARD):
                    st = int(frame.actions[action, ActionCol.SRC_TABLE])
                    sr = int(frame.actions[action, ActionCol.SRC_ROW])
                    if st == int(Table.CARDS):
                        ct = frame.table(Table.CARDS)
                        if 0 <= sr < len(ct):
                            cid = int(ct[sr, CardCol.CARD_ID])
                            if 0 <= cid < len(self._card_names):
                                picked_name = str(self._card_names[cid])
                ep.card_reward_offers[-1]["picked"] = picked_name
            ep._last_offer_key = key
            ep._last_offer_step = int(frame.step_id)
            ep._last_offer_non_terminal = verb in (_VERB_DISCARD_POTION, _VERB_USE_POTION)
        else:
            ep._last_offer_non_terminal = False

    def attach_to_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        """Attach plan telemetry, ``card_reward_offers``, and Act-3 door snapshots to finished ``games.jsonl`` rows."""
        for row in rows:
            key = (str(row["seed_id"]), str(row["lineup"]), int(row["ascension"]))
            ep = self._by_key.get(key)
            if ep is None:
                continue
            if self.plan_active:
                row["final_plan"] = ep.cur_plan
                row["plan_switches"] = ep.plan_switches
                row["plan_history"] = ep.plan_history
                row["card_reward_screens"] = ep.card_reward_screens
                row["card_reward_any_plan_beats_free_004"] = ep.card_reward_any_plan_beats_free_004
                row["plan_commit_eligible"] = ep.plan_commit_eligible
                row["plan_commit_overrides"] = ep.plan_commit_overrides
                if self.plan_lib is not None and self.plan_lib.has_ban_plans:
                    row["plan_ban_screens"] = ep.plan_ban_screens
                    row["plan_ban_actions_masked"] = ep.plan_ban_actions_masked
            if self.random_ban_active:
                row["random_ban_screens"] = ep.random_ban_screens
                row["random_ban_actions_masked"] = ep.random_ban_actions_masked
                row["random_ban_card_count"] = len(ep.banned_cards)
                row["banned_cards"] = list(ep.banned_card_names)
            if self.log_offers:
                row["card_reward_offers"] = ep.card_reward_offers
            row["act3_door_reached"] = bool(ep.act3_door_reached)
            row["act3_door_deck_size"] = ep.act3_door_deck_size
            row["act3_door_deck"] = ep.act3_door_deck
            row["act3_door_plan"] = ep.act3_door_plan
            row["act3_door_hp_frac"] = ep.act3_door_hp_frac
            row["boss_turn_decisions"] = list(ep._boss_turns.values())
            row["elite_turn_decisions"] = list(ep._elite_turns.values())

    def summary_dict(self, commit_override: "_PlanCommitOverride | None" = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "eval_screens": self.eval_screens,
            "eval_forward_calls": self.eval_forward_calls,
            "card_reward_screens": self.card_reward_screens,
            "card_reward_any_plan_beats_free_004": self.card_reward_any_plan_beats_free_004,
            "card_reward_any_plan_beats_free_004_share": (
                round(self.card_reward_any_plan_beats_free_004 / self.card_reward_screens, 4)
                if self.card_reward_screens > 0 else None
            ),
            "plan_beats_free_004_by_plan": dict(self.plan_beats_free_004_by_plan),
            "plan_commit": commit_override is not None,
            "plan_ban_screens": self.plan_ban_screens,
            "plan_ban_actions_masked": self.plan_ban_actions_masked,
        }
        if (self.plan_lib is not None and self.plan_lib.has_ban_plans) or self.plan_ban_capacity_hits:
            out["plan_ban_capacity_hits"] = self.plan_ban_capacity_hits
        if commit_override is not None:
            out["plan_commit_deck_cap"] = commit_override.deck_cap
            out["plan_commit_eligible"] = commit_override.eligible
            out["plan_commit_overrides"] = commit_override.overrides
        return out

    def random_ban_summary_dict(self) -> dict[str, Any]:
        return {
            "random_ban_frac": self.random_ban_frac,
            "random_ban_seed": self.random_ban_seed,
            "random_ban_episodes": self.random_ban_episodes,
            "random_ban_card_count": (
                round(self.random_ban_card_count_sum / self.random_ban_episodes, 2)
                if self.random_ban_episodes > 0 else 0.0
            ),
            "random_ban_screens": self.random_ban_screens,
            "random_ban_actions_masked": self.random_ban_actions_masked,
            "random_ban_capacity_hits": self.random_ban_capacity_hits,
        }

    def get_episode_state(self, env_id: int) -> _PlanEpisode:
        return self._episode_for(env_id)


class _RandomBanOverflowOverride:
    """Safety backstop for fixed-seed random-ban eval if bans exceed ``CYCLE_BAN_SLOTS``.

    Under normal frames all random-ban rows are already masked to ``-inf`` in ``SpireNet`` via
    ``history[-CYCLE_BAN_SLOTS:]`` so this returns ``None`` with zero action changes. If an extreme
    screen overflows the 6 ban slots and greedy ``argmax`` would pick an unmasked banned card, this
    picks the highest-scoring remaining legal action instead.
    """

    def __init__(self, base: Any, controller: PlanSelectorController, sampler: RandomBanSampler) -> None:
        self._base = base
        self._ctl = controller
        self._sampler = sampler

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        self._base.on_job(env_id, job)

    def __call__(
        self,
        env_id: int,
        f: Frame,
        sample: Sample,
        scores: np.ndarray,
        banned: Sequence[int],
    ) -> int | None:
        ep = self._ctl.get_episode_state(env_id)
        ban_rows: set[int] = set()
        if ep.banned_cards:
            ban_rows = set(self._sampler.ban_action_rows(f, banned, ep.banned_cards))
        base_a = self._base(env_id, f, sample, scores, banned)
        if not ban_rows:
            return base_a
        s_act = scores[: f.n_actions]
        chosen = base_a if base_a is not None else int(np.argmax(s_act))
        if chosen not in ban_rows:
            return base_a
        masked = s_act.astype(np.float64, copy=True)
        for r in ban_rows:
            if 0 <= r < len(masked):
                masked[r] = -np.inf
        for b in banned:
            bi = int(b)
            if 0 <= bi < len(masked):
                masked[bi] = -np.inf
        if not np.isfinite(masked).any():
            return base_a
        picked = int(np.argmax(masked))
        prev = self._base.last.get(env_id)
        greedy_row = prev[2] if (prev is not None and prev[0] == f.episode_id and prev[1] == f.step_id) else chosen
        self._base.last[env_id] = (f.episode_id, f.step_id, greedy_row, picked, "random_ban")
        return picked

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _PlanBanOverflowOverride:
    """Safety backstop for eval ban plans if existing cycle/potion bans plus plan bans exceed CYCLE_BAN_SLOTS.

    Under normal frames all ban rows are already masked to ``-inf`` in ``SpireNet`` via
    ``history[-CYCLE_BAN_SLOTS:]`` so this returns ``None`` with zero action changes. If an extreme
    screen overflows the 6 ban slots and greedy ``argmax`` would pick an unmasked banned card, this
    picks the highest-scoring remaining legal action instead.
    """

    def __init__(self, base: Any, controller: PlanSelectorController, plan_lib: PlanLibrary) -> None:
        self._base = base
        self._ctl = controller
        self._plan_lib = plan_lib

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        self._base.on_job(env_id, job)

    def __call__(
        self,
        env_id: int,
        f: Frame,
        sample: Sample,
        scores: np.ndarray,
        banned: Sequence[int],
    ) -> int | None:
        ep = self._ctl.get_episode_state(env_id)
        ban_rows: set[int] = set()
        if self._plan_lib.is_ban_plan(ep.cur_plan):
            ban_rows = set(self._plan_lib.ban_action_rows(f, banned, ep.cur_plan))
        base_a = self._base(env_id, f, sample, scores, banned)
        if not ban_rows:
            return base_a
        s_act = scores[: f.n_actions]
        chosen = base_a if base_a is not None else int(np.argmax(s_act))
        if chosen not in ban_rows:
            return base_a
        masked = s_act.astype(np.float64, copy=True)
        for r in ban_rows:
            if 0 <= r < len(masked):
                masked[r] = -np.inf
        for b in banned:
            bi = int(b)
            if 0 <= bi < len(masked):
                masked[bi] = -np.inf
        if not np.isfinite(masked).any():
            return base_a
        picked = int(np.argmax(masked))
        prev = self._base.last.get(env_id)
        greedy_row = prev[2] if (prev is not None and prev[0] == f.episode_id and prev[1] == f.step_id) else chosen
        self._base.last[env_id] = (f.episode_id, f.step_id, greedy_row, picked, "plan_ban")
        return picked

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _PlanCommitOverride:
    """Eval-time plan-commitment override matching training commit behaviour.

    When an episode's active plan ``cur_plan > 0`` at a ``CARD_REWARD`` screen and at least one legal
    offered card belongs to that plan (via :meth:`PlanAdvisor.card_reward_partition`, respecting
    ``deck_cap`` and ``banned``), deterministically selects the policy's highest-logit offered card
    of that plan.
    """

    def __init__(
        self,
        base: HabitOverride,
        controller: PlanSelectorController,
        advisor: PlanAdvisor,
    ) -> None:
        self._base = base
        self._ctl = controller
        self._advisor = advisor
        self.deck_cap: int = advisor.deck_cap
        self.eligible: int = 0
        self.overrides: int = 0

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        self._base.on_job(env_id, job)

    def __call__(
        self,
        env_id: int,
        f: Frame,
        sample: Sample,
        scores: np.ndarray,
        banned: Sequence[int],
    ) -> int | None:
        base_a = self._base(env_id, f, sample, scores, banned)
        if base_a is not None:
            return base_a
        ep = self._ctl.get_episode_state(env_id)
        if ep.cur_plan <= 0 or int(f.gvals[G.KIND]) != _KIND_CARD_REWARD:
            return None
        s_act = scores[: f.n_actions]
        legal = np.isfinite(s_act)
        plan_rows, has_other = self._advisor.card_reward_partition(f, banned, ep.cur_plan, legal=legal)
        if not len(plan_rows) or not has_other:
            return None
        best_row = int(plan_rows[int(np.argmax(s_act[plan_rows]))])
        masked = np.where(legal, s_act, -np.inf)
        if banned:
            for b in banned:
                bi = int(b)
                if 0 <= bi < len(masked):
                    masked[bi] = -np.inf
        greedy_row = int(np.argmax(masked))
        self.eligible += 1
        ep.plan_commit_eligible += 1
        if best_row != greedy_row:
            self.overrides += 1
            ep.plan_commit_overrides += 1
            self._base.last[env_id] = (f.episode_id, f.step_id, greedy_row, best_row, "plan_commit")
        return best_row

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _PlanHostProxy:
    """Thin Host proxy tagging every received OBS frame with its ``env_id``."""

    def __init__(self, host: Any, env_id: int, controller: PlanSelectorController) -> None:
        self._host = host
        self._env_id = env_id
        self._ctl = controller

    def receive(self, item: Any) -> Frame:
        f = self._host.receive(item)
        if f.msg_type == _MSG_OBS:
            self._ctl.tag_frame(f, self._env_id)
        return f

    def deliver(self, item: Any) -> Frame:
        f = self._host.deliver(item)
        if f.msg_type == _MSG_OBS:
            self._ctl.tag_frame(f, self._env_id)
        return f

    def __getattr__(self, name: str) -> Any:
        return getattr(self._host, name)


class _TerminalRecorderHostProxy:
    """Thin Host proxy forwarding full TERMINAL frames (post-final-action) to ``HabitRecorder.observe_terminal``."""

    def __init__(self, host: Any, env_id: int, recorder: HabitRecorder) -> None:
        self._host = host
        self._env_id = env_id
        self._recorder = recorder

    def receive(self, item: Any) -> Frame:
        f = self._host.receive(item)
        if f.is_terminal:
            self._recorder.observe_terminal(self._env_id, f)
        return f

    def deliver(self, item: Any) -> Frame:
        f = self._host.deliver(item)
        if f.is_terminal:
            self._recorder.observe_terminal(self._env_id, f)
        return f

    def __getattr__(self, name: str) -> Any:
        return getattr(self._host, name)


class _PlanTokenizerProxy:
    """Thin Tokenizer proxy registering each ``EncodedBatch``'s ordered frames for plan stamping."""

    def __init__(self, tok: Tokenizer, controller: PlanSelectorController) -> None:
        self._tok = tok
        self._ctl = controller

    def encode_batch(self, frames: Sequence[Frame], *, sort: bool = False) -> EncodedBatch:
        enc = self._tok.encode_batch(frames, sort=sort)
        ordered = [frames[int(i)] for i in enc.order.tolist()] if enc.order is not None else list(frames)
        self._ctl.register_encoded(enc, ordered)
        return enc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


class _PlanPolicyWrapper:
    """Policy wrapper applying ``PlanSelectorController.prepare_slice`` right before inference."""

    def __init__(self, base: TorchPolicy, controller: PlanSelectorController) -> None:
        self._base = base
        self._ctl = controller

    def launch_encoded(
        self,
        enc: EncodedBatch,
        lo: int,
        hi: int,
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> Any:
        self._ctl.prepare_slice(enc, lo, hi)
        return self._base.launch_encoded(enc, lo, hi, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit)

    def launch(
        self,
        samples: Sequence[Sample],
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> Any:
        return self._base.launch(samples, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit)

    def done(self, handle: Any) -> bool:
        return self._base.done(handle)

    def finish(self, handle: Any) -> Any:
        return self._base.finish(handle)

    def close(self) -> None:
        self._base.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


# =========================================================================== dual-checkpoint evaluation


def _sigmoid_f64(x: float) -> float:
    """Numerically stable scalar logistic sigmoid returning a probability in [0.0, 1.0]."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _json_threshold(value: float) -> float | str:
    return float(value) if math.isfinite(value) else str(value)


def union_reset_flags(*tokenizers: Tokenizer) -> int:
    """Union of host RESET flags needed to satisfy every tokenizer in ``tokenizers``."""
    return reset_flags_for(
        any(t.config.forecast for t in tokenizers),
        calc=any(t.config.calc for t in tokenizers),
        map_in_combat=any(t.config.route_summary for t in tokenizers),
        known_draw_positions=any(t.config.known_draw_positions for t in tokenizers),
        structured_obs=any(t.config.structured_obs for t in tokenizers),
        public_inputs_v2=any(t.config.public_inputs_v2 for t in tokenizers),
    )


def adapt_frame_for_tokenizer(
    frame: Frame,
    tok: Tokenizer,
    *,
    host_map_in_combat: bool = False,
) -> Frame:
    """Adapt a frame carrying a superset of trailers / combat-map tables to match ``tok.config``.

    Returns ``frame`` unchanged (zero-copy) whenever trailers and combat-map presence already match.
    """
    has_fc = frame.fc_rows >= 0
    has_cc = frame.cc_rows is not None
    has_sr = frame.sr_rows >= 0
    has_pv2 = frame.pub_rows is not None
    has_hd = frame.hd_rows >= 0
    want_fc = tok.config.forecast
    want_cc = tok.config.calc
    want_sr = tok.config.structured_obs
    want_pv2 = tok.config.public_inputs_v2
    want_hd = tok.allow_hidden
    assert not want_fc or has_fc, "frame lacks FORECAST trailer required by tokenizer"
    assert not want_cc or has_cc, "frame lacks CALC trailers required by tokenizer"
    assert not want_hd or has_hd, "frame lacks HDRAW trailer required by tokenizer"

    need_strip_map = (
        host_map_in_combat
        and not tok.config.route_summary
        and tok.config.map_tokens == "frame"
        and int(frame.gvals[G.IN_COMBAT]) == 1
        and int(frame.gvals[G.KIND]) != _KIND_MAP
        and (frame.rows[int(Table.MAP_NODES)] > 0 or frame.rows[int(Table.MAP_EDGES)] > 0)
    )
    need_trailer_change = (
        (has_fc != want_fc)
        or (has_cc != want_cc)
        or (has_sr and not want_sr)
        or (has_pv2 and not want_pv2)
        or (has_hd != want_hd)
    )
    if not need_strip_map and not need_trailer_change:
        return frame

    payload = _frame_bytes(frame)
    if need_strip_map:
        payload = strip_map_in_combat(payload)
    if need_trailer_change:
        payload = keep_trailers(
            payload, forecast=want_fc, calc=want_cc, structured_obs=(has_sr and want_sr),
            public_inputs_v2=(has_pv2 and want_pv2), hidden=want_hd,
        )
    return parse_frame(payload)


def _apply_actor_cycle_mask(
    logits_row: np.ndarray,
    n_act: int,
    actor_bans: np.ndarray,
    actor_rules_mode: str,
) -> tuple[np.ndarray, int, float, float] | None:
    """Apply Actor's CYCLE_BAN_SLOTS mask onto Specialist logits if any Actor-banned action is still finite.

    Returns ``None`` on the fast path when no finite action needs masking; otherwise returns
    ``(masked_logits, greedy_action, logp, entropy)``.
    """
    if not np.any(actor_bans):
        return None
    s_act = logits_row[:n_act]
    to_mask = np.zeros(n_act, dtype=bool)
    only = int(actor_bans[0])
    if only < 0 and actor_rules_mode != "free":
        keep_row = -only - 1
        if 0 <= keep_row < n_act:
            to_mask[:] = True
            to_mask[keep_row] = False
    for slot in actor_bans.tolist():
        if slot > 0:
            row = slot - 1
            if 0 <= row < n_act:
                to_mask[row] = True
    if not np.any(to_mask & np.isfinite(s_act)):
        return None
    masked_act = np.where(to_mask, -np.inf, s_act)
    if not np.isfinite(masked_act).any():
        return None
    out_logits = logits_row.copy()
    out_logits[:n_act] = masked_act
    legal = np.isfinite(out_logits)
    zm = np.where(legal, out_logits, -np.inf)
    mx = float(zm.max())
    e = np.where(legal, np.exp(zm - mx), 0.0)
    s = float(e.sum())
    logp_all = np.where(legal, zm - mx - math.log(s), 0.0)
    probs = e / s
    a = int(np.argmax(zm))
    ent = float(-(probs * logp_all).sum())
    return out_logits, a, float(logp_all[a]), ent


@dataclass
class _DualEpisode:
    key: tuple[str, str, int] | None
    switched: bool = False
    decisions: int = 0
    switch_floor: int | None = None
    switch_decision: int | None = None
    switch_primary_wr: float | None = None
    switch_specialist_wr: float | None = None
    switch_margin: float | None = None
    max_margin_seen: float | None = None
    card_reward_checks: int = 0
    spec_history: PublicHistory | None = None
    spec_cycle: CycleBan | None = None
    _pending_spec_frame: Frame | None = None
    _pending_spec_sample: Sample | None = None

    def telemetry_dict(self) -> dict[str, Any]:
        return {
            "switched_to_specialist": bool(self.switched),
            "switch_floor": self.switch_floor,
            "switch_decision": self.switch_decision,
            "switch_primary_wr": self.switch_primary_wr,
            "switch_specialist_wr": self.switch_specialist_wr,
            "switch_margin": self.switch_margin,
            "max_margin_seen": self.max_margin_seen,
        }


@dataclass
class _DualLaunched:
    mode: str  # "primary_only" | "specialist_only" | "mixed"
    n: int
    frames: list[Frame]
    env_ids: list[int]
    h_p: Any = None
    h_s: Any = None
    prim_rows: list[int] = field(default_factory=list)
    prim_full_slice: bool = False
    spec_rows: list[int] = field(default_factory=list)
    spec_only_set: set[int] = field(default_factory=set)
    check_rows: list[int] = field(default_factory=list)
    adapted_s: list[Frame] = field(default_factory=list)
    spec_samples: list[Sample] = field(default_factory=list)
    actor_bans: np.ndarray | None = None


class DualCheckpointController:
    """Dual-checkpoint evaluation controller with sticky one-way switching at ``CARD_REWARD`` decisions.

    Every episode starts on Primary. Before each ``CARD_REWARD`` decision while still on Primary,
    evaluates both ``primary_pred_wr = sigmoid(pwin_logit_primary)`` and
    ``specialist_pred_wr = sigmoid(pwin_logit_specialist)`` using each model's own architecture and
    tokenizer. If ``specialist_pred_wr - primary_pred_wr > switch_threshold`` (strict inequality;
    ``+inf`` never switches), permanently switches to Specialist starting with that ``CARD_REWARD``
    decision and for all remaining decisions of the episode (never switching back and skipping
    Primary inference on subsequent steps of that episode).
    """

    def __init__(
        self,
        primary_policy: TorchPolicy,
        primary_tok: Tokenizer,
        specialist_policy: TorchPolicy,
        specialist_tok: Tokenizer,
        *,
        switch_threshold: float = 0.0,
        reset_flags: int | None = None,
        plan_ctl: PlanSelectorController | None = None,
    ) -> None:
        assert not math.isnan(switch_threshold), f"switch_threshold must not be NaN, got {switch_threshold!r}"
        assert getattr(primary_policy, "include_pwin", False), (
            "DualCheckpointController requires primary_policy with include_pwin=True"
        )
        assert getattr(specialist_policy, "include_pwin", False), (
            "DualCheckpointController requires specialist_policy with include_pwin=True"
        )
        self.primary_policy = primary_policy
        self.primary_tok = primary_tok
        self.specialist_policy = specialist_policy
        self.specialist_tok = specialist_tok
        self.switch_threshold = float(switch_threshold)
        self.reset_flags = (
            union_reset_flags(primary_tok, specialist_tok)
            if reset_flags is None else int(reset_flags)
        )
        self._host_map_in_combat = bool(self.reset_flags & int(ResetFlag.MAP_IN_COMBAT))
        self._actor_rules_mode = primary_tok.config.rules_mode
        self.plan_ctl = plan_ctl
        self._spec_removal = (
            load_rule(specialist_tok.vocab, specialist_tok.config.removal_ratings)
            if specialist_tok.config.removal_rule else None
        )

        self._active: dict[int, _DualEpisode] = {}
        self._by_key: dict[tuple[str, str, int], _DualEpisode] = {}
        self._frame_to_env: dict[int, int] = {}
        self._env_last_fid: dict[int, int] = {}
        self._cur_enc: EncodedBatch | None = None
        self._cur_frames: list[Frame] = []
        self._cur_env_ids: list[int] = []

        self.card_reward_checks: int = 0
        self.switches: int = 0
        self.primary_decisions: int = 0
        self.specialist_decisions: int = 0
        self.primary_forward_rows: int = 0
        self.specialist_forward_rows: int = 0

    def _new_episode(self, key: tuple[str, str, int] | None) -> _DualEpisode:
        st = self.specialist_tok
        spec_hist = PublicHistory(st.width) if st.config.public_history else None
        spec_cyc = (
            CycleBan(
                st.vocab,
                commit_select=st.config.commit_select,
                removal=self._spec_removal,
                mode=st.config.rules_mode,
                mask_dominated_potion_discard=st.config.mask_dominated_potion_discard,
            )
            if st.config.cycle_ban else None
        )
        ep = _DualEpisode(key=key, spec_history=spec_hist, spec_cycle=spec_cyc)
        if key is not None:
            self._by_key[key] = ep
        return ep

    def _episode_for(self, env_id: int) -> _DualEpisode:
        ep = self._active.get(env_id)
        if ep is None:
            ep = self._new_episode(None)
            self._active[env_id] = ep
        return ep

    def get_episode_state(self, env_id: int) -> _DualEpisode:
        return self._episode_for(env_id)

    def on_job(self, env_id: int, job: EpisodeJob | None) -> None:
        if job is None:
            self._active.pop(env_id, None)
            return
        key = (str(job.seed_id), str(job.lineup), int(job.ascension))
        self._active[env_id] = self._new_episode(key)

    def tag_frame(self, frame: Frame, env_id: int) -> None:
        old_fid = self._env_last_fid.get(env_id)
        if old_fid is not None and self._frame_to_env.get(old_fid) == env_id:
            del self._frame_to_env[old_fid]
        fid = id(frame)
        self._env_last_fid[env_id] = fid
        self._frame_to_env[fid] = env_id

    def encode_primary_batch(self, frames: Sequence[Frame], *, sort: bool = False) -> EncodedBatch:
        env_ids: list[int] = []
        for f in frames:
            eid = self._frame_to_env.pop(id(f), -1)
            assert eid >= 0, "untagged frame reached DualCheckpointController.encode_primary_batch"
            env_ids.append(eid)
        adapted_p = [
            adapt_frame_for_tokenizer(f, self.primary_tok, host_map_in_combat=self._host_map_in_combat)
            for f in frames
        ]
        enc = self.primary_tok.encode_batch(adapted_p, sort=sort)
        if enc.order is not None:
            order = enc.order.tolist()
            ordered_frames = [frames[int(i)] for i in order]
            ordered_env_ids = [env_ids[int(i)] for i in order]
        else:
            ordered_frames = list(frames)
            ordered_env_ids = env_ids
        self._cur_enc = enc
        self._cur_frames = ordered_frames
        self._cur_env_ids = ordered_env_ids
        return enc

    def _prepare_specialist_batch(
        self,
        raw_frames: Sequence[Frame],
        env_ids: Sequence[int],
        *,
        fork_cycle_flags: Sequence[bool],
    ) -> tuple[EncodedBatch, list[Frame], list[Sample]]:
        adapted_s = [
            adapt_frame_for_tokenizer(f, self.specialist_tok, host_map_in_combat=self._host_map_in_combat)
            for f in raw_frames
        ]
        spec_enc = self.specialist_tok.encode_batch(adapted_s, sort=False)
        spec_samples = spec_enc.samples()
        rban_ctl = (
            self.plan_ctl
            if (self.plan_ctl is not None and self.plan_ctl.random_ban_active
                and self.plan_ctl.random_ban_sampler is not None)
            else None
        )
        for j, (f_s, samp, eid, fork_cyc) in enumerate(zip(adapted_s, spec_samples, env_ids, fork_cycle_flags)):
            ep = self._episode_for(eid)
            if ep.spec_history is not None:
                spec_enc.history[j] = ep.spec_history.observe(f_s)
                ep._pending_spec_frame = f_s
                ep._pending_spec_sample = samp
            if ep.spec_cycle is not None:
                if fork_cyc:
                    ep.spec_cycle.fork().observe(f_s, samp)
                else:
                    ep.spec_cycle.observe(f_s, samp)
                    ep._pending_spec_frame = f_s
                    ep._pending_spec_sample = samp
            if rban_ctl is not None and rban_ctl.random_ban_sampler is not None:
                rb = rban_ctl.get_episode_state(eid).banned_cards
                if rb:
                    stamp_random_ban_history(
                        spec_enc.history[j], f_s, rban_ctl.random_ban_sampler, rb, allow_evict_soft_potion=False
                    )
        return spec_enc, adapted_s, spec_samples

    def launch_encoded(
        self,
        enc: EncodedBatch,
        lo: int,
        hi: int,
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> _DualLaunched:
        assert self._cur_enc is enc, "EncodedBatch mismatch in DualCheckpointController.launch_encoded"
        frames = self._cur_frames[lo:hi]
        env_ids = self._cur_env_ids[lo:hi]
        n = hi - lo

        if self.plan_ctl is not None and (self.plan_ctl.plan_active or self.plan_ctl.random_ban_active):
            self.plan_ctl.prepare_slice(enc, lo, hi)

        prim_rows: list[int] = []
        spec_only_rows: list[int] = []
        check_rows: list[int] = []
        for r in range(n):
            ep = self._episode_for(env_ids[r])
            if ep.switched:
                spec_only_rows.append(r)
            else:
                prim_rows.append(r)
                if int(frames[r].gvals[G.KIND]) == _KIND_CARD_REWARD:
                    check_rows.append(r)

        # Fast path 1: all rows on Primary and no CARD_REWARD checks -> bit-identical to single-checkpoint mode.
        if len(prim_rows) == n and not check_rows:
            h_p = self.primary_policy.launch_encoded(
                enc, lo, hi, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit
            )
            self.primary_forward_rows += n
            return _DualLaunched(mode="primary_only", n=n, frames=frames, env_ids=env_ids, h_p=h_p)

        # Fast path 2: all rows already switched to Specialist -> skip Primary completely.
        if len(spec_only_rows) == n:
            spec_enc, adapted_s, spec_samples = self._prepare_specialist_batch(
                frames, env_ids, fork_cycle_flags=[False] * n
            )
            actor_bans = enc.history[lo:hi, -CYCLE_BAN_SLOTS:].copy()
            h_s = self.specialist_policy.launch_encoded(
                spec_enc, 0, n, n_actions, rng=rng, greedy_rows=greedy_rows
            )
            self.specialist_forward_rows += n
            return _DualLaunched(
                mode="specialist_only",
                n=n,
                frames=frames,
                env_ids=env_ids,
                h_s=h_s,
                adapted_s=adapted_s,
                spec_samples=spec_samples,
                actor_bans=actor_bans,
            )

        # Path 3: mixed batch or contains unswitched CARD_REWARD check rows.
        h_p: Any = None
        prim_full_slice = False
        if prim_rows:
            if len(prim_rows) == n:
                # Keep full-slice batch shape bit-identical to single-checkpoint mode for exact parity.
                h_p = self.primary_policy.launch_encoded(
                    enc, lo, hi, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit
                )
                prim_full_slice = True
            else:
                p_samples = [enc.sample(lo + r) for r in prim_rows]
                p_nact = n_actions[prim_rows]
                p_greedy = None if greedy_rows is None else greedy_rows[prim_rows]
                p_crit = None if crit is None else crit[prim_rows]
                h_p = self.primary_policy.launch(
                    p_samples, p_nact, rng=rng, greedy_rows=p_greedy, crit=p_crit
                )
            self.primary_forward_rows += len(prim_rows)

        spec_only_set = set(spec_only_rows)
        check_set = set(check_rows)
        spec_rows = sorted(spec_only_set | check_set)
        s_frames = [frames[r] for r in spec_rows]
        s_env_ids = [env_ids[r] for r in spec_rows]
        s_fork_cyc = [r in check_set for r in spec_rows]
        spec_enc, adapted_s, spec_samples = self._prepare_specialist_batch(
            s_frames, s_env_ids, fork_cycle_flags=s_fork_cyc
        )
        s_nact = n_actions[spec_rows]
        s_greedy = None if greedy_rows is None else greedy_rows[spec_rows]
        h_s = self.specialist_policy.launch_encoded(
            spec_enc, 0, len(spec_rows), s_nact, rng=rng, greedy_rows=s_greedy
        )
        self.specialist_forward_rows += len(spec_rows)
        actor_bans = enc.history[lo:hi, -CYCLE_BAN_SLOTS:].copy()
        return _DualLaunched(
            mode="mixed",
            n=n,
            frames=frames,
            env_ids=env_ids,
            h_p=h_p,
            h_s=h_s,
            prim_rows=prim_rows,
            prim_full_slice=prim_full_slice,
            spec_rows=spec_rows,
            spec_only_set=spec_only_set,
            check_rows=check_rows,
            adapted_s=adapted_s,
            spec_samples=spec_samples,
            actor_bans=actor_bans,
        )

    def done(self, handle: _DualLaunched) -> bool:
        if handle.h_p is not None and not self.primary_policy.done(handle.h_p):
            return False
        if handle.h_s is not None and not self.specialist_policy.done(handle.h_s):
            return False
        return True

    def finish(self, handle: _DualLaunched) -> PolicyOut:
        if handle.mode == "primary_only":
            return self.primary_policy.finish(handle.h_p)

        if handle.mode == "specialist_only":
            out_s = self.specialist_policy.finish(handle.h_s)
            if handle.actor_bans is not None and out_s.logits is not None and np.any(handle.actor_bans):
                logits_c: np.ndarray | None = None
                actions_c: np.ndarray | None = None
                logp_c: np.ndarray | None = None
                ent_c: np.ndarray | None = None
                for r in range(handle.n):
                    adj = _apply_actor_cycle_mask(
                        out_s.logits[r],
                        handle.frames[r].n_actions,
                        handle.actor_bans[r],
                        self._actor_rules_mode,
                    )
                    if adj is not None:
                        if logits_c is None:
                            logits_c = out_s.logits.copy()
                            actions_c = out_s.actions.copy()
                            logp_c = out_s.logp.copy()
                            ent_c = out_s.entropy.copy() if out_s.entropy is not None else None
                        assert actions_c is not None and logp_c is not None
                        logits_c[r], actions_c[r], logp_c[r], e_val = adj
                        if ent_c is not None:
                            ent_c[r] = e_val
                if logits_c is not None:
                    assert actions_c is not None and logp_c is not None
                    out_s = dataclasses.replace(
                        out_s, actions=actions_c, logp=logp_c, entropy=ent_c, logits=logits_c
                    )
            return out_s

        # Mixed or CARD_REWARD switch-evaluation batch
        out_p = self.primary_policy.finish(handle.h_p) if handle.h_p is not None else None
        out_s = self.specialist_policy.finish(handle.h_s)
        p_pos = {r: j for j, r in enumerate(handle.prim_rows)}
        s_pos = {r: j for j, r in enumerate(handle.spec_rows)}

        switched_now: set[int] = set()
        for r in handle.check_rows:
            assert out_p is not None and out_p.pwin_logit is not None
            assert out_s.pwin_logit is not None
            pj = p_pos[r]
            sj = s_pos[r]
            prim_wr = _sigmoid_f64(float(out_p.pwin_logit[pj]))
            spec_wr = _sigmoid_f64(float(out_s.pwin_logit[sj]))
            margin = spec_wr - prim_wr
            ep = self._episode_for(handle.env_ids[r])
            ep.card_reward_checks += 1
            self.card_reward_checks += 1
            if math.isfinite(margin):
                ep.max_margin_seen = margin if ep.max_margin_seen is None else max(ep.max_margin_seen, margin)
            if math.isfinite(margin) and margin > self.switch_threshold:
                ep.switched = True
                ep.switch_floor = int(handle.frames[r].gvals[G.TOTAL_FLOOR])
                ep.switch_decision = ep.decisions
                ep.switch_primary_wr = prim_wr
                ep.switch_specialist_wr = spec_wr
                ep.switch_margin = margin
                self.switches += 1
                if ep.spec_cycle is not None:
                    ep.spec_cycle.observe(handle.adapted_s[sj], handle.spec_samples[sj])
                    ep._pending_spec_frame = handle.adapted_s[sj]
                    ep._pending_spec_sample = handle.spec_samples[sj]
                switched_now.add(r)

        # Exact parity fast return when no episode in the slice is on Specialist (before or after check)
        if handle.prim_full_slice and not switched_now:
            assert out_p is not None
            return dataclasses.replace(
                out_p,
                collate_ns=out_p.collate_ns + out_s.collate_ns,
                gpu_ns=out_p.gpu_ns + out_s.gpu_ns,
                wait_ns=out_p.wait_ns + out_s.wait_ns,
            )

        n = handle.n
        a_p = out_p.logits.shape[1] if (out_p is not None and out_p.logits is not None) else 0
        a_s = out_s.logits.shape[1] if out_s.logits is not None else 0
        a_max = max(a_p, a_s)

        actions = np.empty(n, dtype=np.int64)
        logp = np.empty(n, dtype=np.float32)
        value = np.empty(n, dtype=np.float32)
        entropy = np.empty(n, dtype=np.float32)
        logits = np.full((n, a_max), -np.inf, dtype=np.float32)
        has_combat = (out_p is not None and out_p.combat is not None) or (out_s.combat is not None)
        combat = np.empty(n, dtype=bool) if has_combat else None
        pwin_logit = np.empty(n, dtype=np.float32)

        for r in range(n):
            if r in handle.spec_only_set or r in switched_now:
                sj = s_pos[r]
                assert out_s.logits is not None
                s_row = out_s.logits[sj]
                adj = (
                    _apply_actor_cycle_mask(
                        s_row,
                        handle.frames[r].n_actions,
                        handle.actor_bans[r],
                        self._actor_rules_mode,
                    )
                    if handle.actor_bans is not None else None
                )
                if adj is not None:
                    m_logits, m_act, m_lp, m_ent = adj
                    logits[r, :a_s] = m_logits
                    actions[r] = m_act
                    logp[r] = m_lp
                    entropy[r] = m_ent
                else:
                    logits[r, :a_s] = s_row
                    actions[r] = out_s.actions[sj]
                    logp[r] = out_s.logp[sj]
                    entropy[r] = out_s.entropy[sj] if out_s.entropy is not None else 0.0
                value[r] = out_s.value[sj]
                if combat is not None and out_s.combat is not None:
                    combat[r] = out_s.combat[sj]
                if out_s.pwin_logit is not None:
                    pwin_logit[r] = out_s.pwin_logit[sj]
            else:
                assert out_p is not None and out_p.logits is not None
                pj = p_pos[r]
                logits[r, :a_p] = out_p.logits[pj]
                actions[r] = out_p.actions[pj]
                logp[r] = out_p.logp[pj]
                value[r] = out_p.value[pj]
                entropy[r] = out_p.entropy[pj] if out_p.entropy is not None else 0.0
                if combat is not None and out_p.combat is not None:
                    combat[r] = out_p.combat[pj]
                if out_p.pwin_logit is not None:
                    pwin_logit[r] = out_p.pwin_logit[pj]

        return PolicyOut(
            actions=actions,
            logp=logp,
            value=value,
            entropy=entropy,
            collate_ns=(0 if out_p is None else out_p.collate_ns) + out_s.collate_ns,
            gpu_ns=(0 if out_p is None else out_p.gpu_ns) + out_s.gpu_ns,
            wait_ns=(0 if out_p is None else out_p.wait_ns) + out_s.wait_ns,
            logits=logits,
            combat=combat,
            pwin_logit=pwin_logit,
        )

    def observe_decision(self, env_id: int, frame: Frame, action: int) -> None:
        ep = self._episode_for(env_id)
        ep.decisions += 1
        if ep.switched:
            self.specialist_decisions += 1
        else:
            self.primary_decisions += 1

        if ep.spec_history is not None:
            if (
                ep.spec_history.observed == (frame.episode_id, frame.step_id)
                and ep._pending_spec_frame is not None
                and ep._pending_spec_sample is not None
            ):
                ep.spec_history.record(ep._pending_spec_frame, ep._pending_spec_sample, action)
            else:
                f_s = adapt_frame_for_tokenizer(
                    frame, self.specialist_tok, host_map_in_combat=self._host_map_in_combat
                )
                s_samp = self.specialist_tok.encode(f_s)
                ep.spec_history.observe(f_s)
                ep.spec_history.record(f_s, s_samp, action)

        if ep.spec_cycle is not None:
            if (
                ep.spec_cycle.observed == (frame.episode_id, frame.step_id)
                and ep._pending_spec_frame is not None
            ):
                ep.spec_cycle.record(ep._pending_spec_frame, action)

        ep._pending_spec_frame = None
        ep._pending_spec_sample = None

    def episode_telemetry(self, rec: Mapping[str, Any]) -> dict[str, Any]:
        key = (str(rec["seed_id"]), str(rec["lineup"]), int(rec["ascension"]))
        ep = self._by_key.get(key)
        if ep is None:
            return {
                "switched_to_specialist": False,
                "switch_floor": None,
                "switch_decision": None,
                "switch_primary_wr": None,
                "switch_specialist_wr": None,
                "switch_margin": None,
                "max_margin_seen": None,
            }
        return ep.telemetry_dict()

    def attach_to_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        for row in rows:
            row.update(self.episode_telemetry(row))

    def summary_dict(self, episodes_or_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        total = len(episodes_or_rows)
        sw_rows: list[Mapping[str, Any]] = []
        unsw_rows: list[Mapping[str, Any]] = []
        for r in episodes_or_rows:
            tel = r if "switched_to_specialist" in r else self.episode_telemetry(r)
            if bool(tel.get("switched_to_specialist", False)):
                sw_rows.append(r)
            else:
                unsw_rows.append(r)
        n_sw = len(sw_rows)
        n_unsw = len(unsw_rows)
        sw_wins = sum(1 for r in sw_rows if (bool(r["win"]) if "win" in r else r.get("result") == "win"))
        unsw_wins = sum(1 for r in unsw_rows if (bool(r["win"]) if "win" in r else r.get("result") == "win"))
        sw_floors = [
            int(r["switch_floor"]) for r in sw_rows
            if r.get("switch_floor") is not None
        ]
        sw_margins = [
            float(r["switch_margin"]) for r in sw_rows
            if r.get("switch_margin") is not None
        ]
        return {
            "switch_threshold": _json_threshold(self.switch_threshold),
            "total_games": total,
            "switch_count": n_sw,
            "switch_rate": (n_sw / total) if total > 0 else None,
            "switched_games": n_sw,
            "switched_wins": sw_wins,
            "switched_win_rate": (sw_wins / n_sw) if n_sw > 0 else None,
            "unswitched_games": n_unsw,
            "unswitched_wins": unsw_wins,
            "unswitched_win_rate": (unsw_wins / n_unsw) if n_unsw > 0 else None,
            "mean_switch_floor": float(np.mean(sw_floors)) if sw_floors else None,
            "mean_switch_margin": float(np.mean(sw_margins)) if sw_margins else None,
            "card_reward_checks": self.card_reward_checks,
            "primary_decisions": self.primary_decisions,
            "specialist_decisions": self.specialist_decisions,
            "primary_forward_rows": self.primary_forward_rows,
            "specialist_forward_rows": self.specialist_forward_rows,
        }

    def refresh(self) -> bool:
        a = self.primary_policy.refresh()
        b = self.specialist_policy.refresh()
        return a or b

    def close(self) -> None:
        self.primary_policy.close()
        self.specialist_policy.close()


class DualHostProxy:
    """Host proxy tagging every received OBS frame for ``DualCheckpointController`` (and optional plan controller)."""

    def __init__(
        self,
        host: Any,
        env_id: int,
        dual_ctl: DualCheckpointController,
        plan_ctl: PlanSelectorController | None = None,
    ) -> None:
        self._host = host
        self._env_id = env_id
        self._dual = dual_ctl
        self._plan = plan_ctl

    def _tag(self, f: Frame) -> Frame:
        if f.msg_type == _MSG_OBS:
            self._dual.tag_frame(f, self._env_id)
            if self._plan is not None:
                self._plan.tag_frame(f, self._env_id)
        return f

    def receive(self, item: Any) -> Frame:
        return self._tag(self._host.receive(item))

    def deliver(self, item: Any) -> Frame:
        return self._tag(self._host.deliver(item))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._host, name)


class DualTokenizerProxy:
    """Tokenizer proxy adapting frames for Primary and registering raw frames for ``DualCheckpointController``."""

    def __init__(
        self,
        primary_tok: Tokenizer,
        dual_ctl: DualCheckpointController,
        plan_ctl: PlanSelectorController | None = None,
    ) -> None:
        self._tok = primary_tok
        self._dual = dual_ctl
        self._plan = plan_ctl

    def encode_batch(self, frames: Sequence[Frame], *, sort: bool = False) -> EncodedBatch:
        enc = self._dual.encode_primary_batch(frames, sort=sort)
        if self._plan is not None:
            ordered = [frames[int(i)] for i in enc.order.tolist()] if enc.order is not None else list(frames)
            self._plan.register_encoded(enc, ordered)
        return enc

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tok, name)


class DualPolicyWrapper:
    """Policy wrapper routing inference batches through ``DualCheckpointController``."""

    needs_samples = True

    def __init__(self, dual_ctl: DualCheckpointController) -> None:
        self._dual = dual_ctl

    @property
    def version(self) -> int:
        return self._dual.primary_policy.version

    def launch_encoded(
        self,
        enc: EncodedBatch,
        lo: int,
        hi: int,
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> _DualLaunched:
        return self._dual.launch_encoded(enc, lo, hi, n_actions, rng=rng, greedy_rows=greedy_rows, crit=crit)

    def launch(
        self,
        samples: Sequence[Sample],
        n_actions: np.ndarray,
        rng: np.random.Generator | None = None,
        greedy_rows: np.ndarray | None = None,
        crit: np.ndarray | None = None,
    ) -> Any:
        raise RuntimeError("DualPolicyWrapper requires Actor launch_encoded path with DualTokenizerProxy")

    def done(self, handle: _DualLaunched) -> bool:
        return self._dual.done(handle)

    def finish(self, handle: _DualLaunched) -> PolicyOut:
        return self._dual.finish(handle)

    def refresh(self) -> bool:
        return self._dual.refresh()

    def close(self) -> None:
        self._dual.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dual.primary_policy, name)


def build_dual_eval(
    primary_net: Any,
    primary_tok: Tokenizer,
    specialist_net: Any,
    specialist_tok: Tokenizer,
    hosts: Sequence[Any],
    *,
    switch_threshold: float = 0.0,
    seed: int = 20261115,
    primary_version: int = 0,
    specialist_version: int = 0,
    use_graphs: bool = False,
    plan_ctl: PlanSelectorController | None = None,
    plan_proxy: bool = False,
) -> tuple[DualPolicyWrapper, DualTokenizerProxy, list[DualHostProxy], DualCheckpointController]:
    """Python API helper wiring heterogeneous Primary + Specialist models for ``evalpanel.evaluate``."""
    prim_pol = TorchPolicy(
        primary_net, primary_tok, mode="greedy", seed=seed, version=primary_version,
        use_graphs=use_graphs, include_pwin=True,
    )
    spec_pol = TorchPolicy(
        specialist_net, specialist_tok, mode="greedy", seed=seed, version=specialist_version,
        use_graphs=use_graphs, include_pwin=True,
    )
    ctl = DualCheckpointController(
        prim_pol, primary_tok, spec_pol, specialist_tok,
        switch_threshold=switch_threshold,
        plan_ctl=plan_ctl if plan_proxy else None,
    )
    p_ctl = plan_ctl if plan_proxy else None
    eval_hosts = [DualHostProxy(h, i, ctl, p_ctl) for i, h in enumerate(hosts)]
    eval_tok = DualTokenizerProxy(primary_tok, ctl, p_ctl)
    eval_policy = DualPolicyWrapper(ctl)
    return eval_policy, eval_tok, eval_hosts, ctl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--host-config", required=True)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--habit", required=True, help="baseline | combo | combo2 | smith:0.5 | no_elite:1-2 | ... (+)")
    ap.add_argument("--commit-select", choices=("on", "off"), required=True,
                    help="tokenizer.commit_select for this evaluation (CANCEL of upgrade / enchant prompts masked)")
    ap.add_argument("--removal-rule", required=True,
                    help="off | <removal-ratings.json>: tokenizer.removal_rule for this evaluation (spire.removal)")
    ap.add_argument("--rules-mode", choices=("free",), default=None,
                    help="free: play a rules_mode teach checkpoint with the removal prompt offered in full (spire.rules; "
                         "default: the checkpoint's mode)")
    ap.add_argument("--mask-reward-relic-before-card", choices=("on", "off"), default=None,
                    help="override tokenizer.mask_reward_relic_before_card for this evaluation "
                         "(mask Kind.REWARD card rewards while a card-add-hook relic is unclaimed; "
                         "default: the checkpoint's tokenizer setting)")
    ap.add_argument("--mask-dominated-potion-discard", choices=("on", "off"), default=None,
                    help="override tokenizer.mask_dominated_potion_discard for this evaluation "
                         "(default: the checkpoint's tokenizer setting)")
    ap.add_argument("--reset-flags", type=int, default=None,
                    help="explicit host RESET flags bitmask (e.g. 16775963 for PubV2+Calc3, 33553179 for PubV2+Calc4; "
                         "default: checkpoint extra['actor_reset_flags'] if recorded, else reset_flags_for(tok))")
    ap.add_argument("--envs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", choices=("ema", "online"), default="ema")
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--max-episode-decisions", type=int, default=20000)
    ap.add_argument("--round-budget-s", type=float, default=36000.0)
    ap.add_argument("--gamelog-games", type=int, default=5,
                    help="keep full decision records of seed ids below this (0: no game logger; spire.gamelog logs "
                         "multi-seat games only)")
    ap.add_argument("--no-graphs", action="store_true", help="eager inference (no CUDA graphs)")
    ap.add_argument("--plan-select", choices=("off", "value", "pwin"), default="off",
                    help="inference-time plan selection mode (default: off)")
    ap.add_argument("--plan-slots", type=int, default=0,
                    help="number of plan slots (0 = auto-detect from model.config.plan_slots)")
    ap.add_argument("--plan-hysteresis", type=float, default=0.04,
                    help="minimum score margin required to switch plans")
    ap.add_argument("--plan-min-floor-gap", type=int, default=0,
                    help="minimum floors between plan switches")
    ap.add_argument("--plan-eval-shop", action="store_true",
                    help="also evaluate plan switch before SHOP screens")
    ap.add_argument("--plan-fixed", type=int, default=-1,
                    help="force a constant plan id every step for diagnostics (-1 = disabled)")
    ap.add_argument("--plan-commit", action="store_true",
                    help="commit to offered cards of the active non-free plan at CARD_REWARD screens (matches training)")
    ap.add_argument("--plans-file", default="",
                    help="external character plans JSON path (required for --plan-commit or mode='ban' action masking)")
    ap.add_argument("--plan-commit-deck-cap", type=int, default=26,
                    help="deck size cap for --plan-commit (0 = no cap; default 26 matching training)")
    ap.add_argument("--log-offers", action="store_true",
                    help="record per-game CARD_REWARD offers in games.jsonl (always enabled; kept for CLI compatibility)")
    ap.add_argument("--random-ban-frac", type=float, default=0.0,
                    help="fraction of non-basic draftable cards deterministically banned per seed on CARD_REWARD & SHOP (0.0 = off)")
    ap.add_argument("--random-ban-seed", type=int, default=20261127,
                    help="deterministic SHA-256 salt for per-seed fixed-ban evaluation")
    ap.add_argument("--specialist-checkpoint", default=None,
                    help="optional specialist checkpoint for dual-checkpoint evaluation (omitted = unchanged single mode)")
    ap.add_argument("--switch-threshold", type=float, default=0.0,
                    help="P(win)_specialist - P(win)_primary threshold (> strict) at CARD_REWARD to switch permanently (inf = never)")
    ap.add_argument("--specialist-weights", choices=("ema", "online"), default=None,
                    help="weights key to load from --specialist-checkpoint (default: match --weights)")
    ap.add_argument("--specialist-rules-mode", choices=("free", "mask", "teach"), default=None,
                    help="optional rules_mode override for --specialist-checkpoint (default: auto-aligned with --removal-rule / --rules-mode)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    assert 1 <= a.envs <= 16
    assert a.plan_slots >= 0
    assert a.plan_hysteresis >= 0.0
    assert a.plan_min_floor_gap >= 0
    assert a.plan_commit_deck_cap >= 0
    assert math.isfinite(a.random_ban_frac) and 0.0 <= a.random_ban_frac < 1.0, (
        f"--random-ban-frac must be in [0.0, 1.0), got {a.random_ban_frac}"
    )
    assert not math.isnan(a.switch_threshold), f"--switch-threshold must not be NaN, got {a.switch_threshold!r}"
    assert not (a.plan_select != "off" and a.plan_fixed >= 0), "cannot combine --plan-select with --plan-fixed"
    if a.plan_commit:
        assert a.plans_file, "--plan-commit requires --plans-file"
        assert a.plan_select != "off" or a.plan_fixed > 0, "--plan-commit requires --plan-select or --plan-fixed > 0"

    torch.set_num_threads(2)
    spec = real_host_spec(a.host_config)
    net, tok, version, extra = load_policy_net(a.checkpoint, device=a.device, weights=a.weights,
                                             vocab_path=spec.vocab, catalog_path=spec.catalog)
    trained_commit = tok.config.commit_select
    assert tok.config.cycle_ban, "commit_select uses the cycle-ban mask"
    trained_removal = tok.config.removal_rule
    trained_reward_relic_mask = tok.config.mask_reward_relic_before_card
    reward_relic_mask = (
        trained_reward_relic_mask
        if a.mask_reward_relic_before_card is None
        else (a.mask_reward_relic_before_card == "on")
    )
    trained_potion_discard_mask = tok.config.mask_dominated_potion_discard
    potion_discard_mask = (
        trained_potion_discard_mask
        if a.mask_dominated_potion_discard is None
        else (a.mask_dominated_potion_discard == "on")
    )
    rule = "" if a.removal_rule == "off" else a.removal_rule
    tok.config = dataclasses.replace(tok.config, commit_select=a.commit_select == "on", removal_rule=bool(rule),
                                     removal_ratings=rule, mask_reward_relic_before_card=reward_relic_mask,
                                     mask_dominated_potion_discard=potion_discard_mask)
    trained_rules = tok.config.rules_mode
    if a.rules_mode == "free":
        assert trained_rules in ("teach", "free"), f"--rules-mode free needs a teach checkpoint, not {trained_rules}"
        tok.config = dataclasses.replace(tok.config, rules_mode="free")
        net.rules_mode = "free"

    dual_active = a.specialist_checkpoint is not None
    spec_net: Any = None
    spec_tok: Tokenizer | None = None
    spec_version: int = -1
    spec_weights: str = a.specialist_weights or a.weights
    spec_trained_rules: str = ""
    if dual_active:
        spec_net, spec_tok, spec_version, spec_extra = load_policy_net(
            a.specialist_checkpoint,
            device=a.device,
            weights=spec_weights,
            vocab_path=spec.vocab,
            catalog_path=spec.catalog,
        )
        assert int(spec_extra["catalog_hash"]) == int(extra["catalog_hash"]), (
            "specialist and primary checkpoints must share the same host catalog hash"
        )
        spec_trained_rules = spec_tok.config.rules_mode
        if spec_tok.config.cycle_ban:
            if not rule:
                spec_rules = "mask"
                if spec_net.rules_mode != "mask":
                    spec_net.rules_mode = "mask"
            elif a.specialist_rules_mode is not None:
                spec_rules = a.specialist_rules_mode
                spec_net.rules_mode = spec_rules
            elif a.rules_mode == "free" and spec_trained_rules in ("teach", "free"):
                spec_rules = "free"
                spec_net.rules_mode = "free"
            else:
                spec_rules = spec_trained_rules
            spec_tok.config = dataclasses.replace(
                spec_tok.config,
                commit_select=a.commit_select == "on",
                removal_rule=bool(rule),
                removal_ratings=rule,
                rules_mode=spec_rules,
            )

    panel = load_panel(a.panel)
    catalog = load_catalog(str(spec.catalog), tok.vocab)
    assert catalog is not None
    a.out.mkdir(parents=True, exist_ok=True)
    override = HabitOverride(a.habit, tok.vocab, catalog)
    recorder = HabitRecorder(override)
    glog_dir = a.out / "gamelog"
    glog_meta: dict[str, Any] = {
        "checkpoint": str(a.checkpoint), "version": version,
        "weights": a.weights, "mode": "greedy", "panel": panel.name,
        "habit": a.habit,
    }
    if dual_active:
        glog_meta.update({
            "dual_eval": True,
            "specialist_checkpoint": str(a.specialist_checkpoint),
            "specialist_version": spec_version,
            "specialist_weights": spec_weights,
            "switch_threshold": _json_threshold(a.switch_threshold),
        })
    gamelog = GameLogger(tok.vocab, glog_dir, glog_meta) if a.gamelog_games > 0 else None

    plan_active = (a.plan_select != "off") or (a.plan_fixed >= 0)
    random_ban_active = a.random_ban_frac > 0.0
    need_proxy = plan_active or random_ban_active
    log_offers = True  # always-on exogenous offer logging & Act-3 door deck telemetry (even on --plan-select off)
    auto_plan_slots = int(getattr(getattr(net, "config", None), "plan_slots", 0) or 0)
    resolved_plan_slots = a.plan_slots if a.plan_slots > 0 else auto_plan_slots

    plan_lib: PlanLibrary | None = None
    if a.plans_file:
        plan_lib = PlanLibrary.load(a.plans_file, tok.vocab, catalog)
        if plan_active:
            pure_ban = (a.plan_select == "off" and a.plan_fixed > 0 and plan_lib.is_ban_plan(a.plan_fixed))
            if not (pure_ban and resolved_plan_slots == 0):
                assert resolved_plan_slots >= plan_lib.k, (
                    f"plan_slots={resolved_plan_slots} < plans_file K={plan_lib.k}"
                )

    random_ban_sampler: RandomBanSampler | None = (
        RandomBanSampler(
            RandomBanConfig(p_episode=0.0, ban_frac=a.random_ban_frac, seed=a.random_ban_seed),
            tok.vocab,
            catalog,
        )
        if random_ban_active else None
    )

    use_graphs = a.device != "cpu" and not a.no_graphs
    base_policy = TorchPolicy(net, tok, mode="greedy", seed=a.seed, version=version,
                              use_graphs=use_graphs, include_pwin=dual_active)
    plan_ctl = PlanSelectorController(
        net,
        tok,
        plan_select=a.plan_select,
        plan_slots=resolved_plan_slots,
        hysteresis=a.plan_hysteresis,
        min_floor_gap=a.plan_min_floor_gap,
        eval_shop=a.plan_eval_shop,
        plan_fixed=a.plan_fixed,
        log_offers=log_offers,
        plan_lib=plan_lib,
        random_ban_sampler=random_ban_sampler,
        random_ban_frac=a.random_ban_frac,
        random_ban_seed=a.random_ban_seed,
        device=a.device,
        stream=base_policy.stream,
    )

    dual_ctl: DualCheckpointController | None = None
    if dual_active:
        assert spec_net is not None and spec_tok is not None
        spec_policy = TorchPolicy(spec_net, spec_tok, mode="greedy", seed=a.seed, version=spec_version,
                                  use_graphs=use_graphs, include_pwin=True)
        dual_ctl = DualCheckpointController(
            base_policy,
            tok,
            spec_policy,
            spec_tok,
            switch_threshold=a.switch_threshold,
            plan_ctl=plan_ctl if need_proxy else None,
        )

    plan_commit_override: _PlanCommitOverride | None = None
    eval_override: Any = override
    if a.plan_commit:
        assert plan_lib is not None
        plan_advisor = PlanAdvisor(plan_lib, tok.vocab, teach_shop=False, deck_cap=a.plan_commit_deck_cap)
        plan_commit_override = _PlanCommitOverride(override, plan_ctl, plan_advisor)
        eval_override = plan_commit_override
    if plan_active and plan_lib is not None and plan_lib.has_ban_plans:
        eval_override = _PlanBanOverflowOverride(eval_override, plan_ctl, plan_lib)
    if random_ban_active and random_ban_sampler is not None:
        eval_override = _RandomBanOverflowOverride(eval_override, plan_ctl, random_ban_sampler)

    def on_decision(env_id: int, f: Frame, action: int) -> None:
        recorder.observe(env_id, f, action)
        plan_ctl.observe_decision(env_id, f, action)
        if dual_ctl is not None:
            dual_ctl.observe_decision(env_id, f, action)
        if gamelog is not None:
            gamelog.observe(env_id, f, action)

    def on_job(env_id: int, job: EpisodeJob | None) -> None:
        eval_override.on_job(env_id, job)
        plan_ctl.on_job(env_id, job)
        if dual_ctl is not None:
            dual_ctl.on_job(env_id, job)

    hosts = make_hosts(HostSection(real=True, real_config=a.host_config, transport="stdio", priority="below_normal",
                                   max_restarts=0), a.envs, seed=a.seed, log_dir=a.out / "host-logs", name="habit",
                       expected_hashes=(tok.vocab.hash, int(extra["catalog_hash"])))
    if dual_ctl is not None:
        p_proxy = plan_ctl if need_proxy else None
        eval_hosts: Sequence[Any] = [DualHostProxy(h, i, dual_ctl, p_proxy) for i, h in enumerate(hosts)]
        eval_tok: Any = DualTokenizerProxy(tok, dual_ctl, p_proxy)
        eval_policy: Any = DualPolicyWrapper(dual_ctl)
    else:
        eval_hosts = (
            [_PlanHostProxy(h, i, plan_ctl) for i, h in enumerate(hosts)]
            if need_proxy else hosts
        )
        eval_tok = _PlanTokenizerProxy(tok, plan_ctl) if need_proxy else tok
        eval_policy = _PlanPolicyWrapper(base_policy, plan_ctl) if need_proxy else base_policy

    eval_hosts = [_TerminalRecorderHostProxy(h, i, recorder) for i, h in enumerate(eval_hosts)]

    # Resolve host RESET flags: explicit --reset-flags > checkpoint extra['actor_reset_flags'] > tokenizer defaults.
    ckpt_reset_flags = extra.get("actor_reset_flags")
    resolved_reset_flags: int | None
    if a.reset_flags is not None:
        resolved_reset_flags = int(a.reset_flags) & ~int(ResetFlag.HIDDEN)
        if dual_ctl is not None:
            resolved_reset_flags |= int(dual_ctl.reset_flags)
    elif dual_ctl is not None:
        resolved_reset_flags = int(dual_ctl.reset_flags)
        if ckpt_reset_flags is not None:
            resolved_reset_flags |= int(ckpt_reset_flags) & ~int(ResetFlag.HIDDEN)
    elif ckpt_reset_flags is not None:
        resolved_reset_flags = int(ckpt_reset_flags) & ~int(ResetFlag.HIDDEN)
    else:
        resolved_reset_flags = None

    effective_reset_flags = (
        resolved_reset_flags
        if resolved_reset_flags is not None
        else reset_flags_for(
            tok.config.forecast,
            calc=tok.config.calc,
            map_in_combat=tok.config.route_summary,
            known_draw_positions=tok.config.known_draw_positions,
            structured_obs=tok.config.structured_obs,
            public_inputs_v2=tok.config.public_inputs_v2,
        )
    )

    info: dict[str, Any] = {"checkpoint": str(a.checkpoint), "version": version, "mode": "greedy",
                            "weights": a.weights, "habit": a.habit, "commit_select": a.commit_select == "on",
                            "commit_select_trained": trained_commit, "removal_rule": rule or "off",
                            "removal_rule_trained": trained_removal, "rules_mode": tok.config.rules_mode,
                            "rules_mode_trained": trained_rules,
                            "mask_reward_relic_before_card": tok.config.mask_reward_relic_before_card,
                            "mask_reward_relic_before_card_trained": trained_reward_relic_mask,
                            "mask_dominated_potion_discard": tok.config.mask_dominated_potion_discard,
                            "mask_dominated_potion_discard_trained": trained_potion_discard_mask,
                            "reset_flags": int(effective_reset_flags),
                            "log_offers": log_offers,
                            "act3_door_telemetry": True}
    if dual_ctl is not None:
        assert spec_tok is not None
        info.update({
            "dual_eval": True,
            "specialist_checkpoint": str(a.specialist_checkpoint),
            "specialist_version": spec_version,
            "specialist_weights": spec_weights,
            "specialist_rules_mode": spec_tok.config.rules_mode,
            "specialist_rules_mode_trained": spec_trained_rules,
            "switch_threshold": _json_threshold(a.switch_threshold),
        })
    if plan_active:
        info.update({
            "plan_select": a.plan_select,
            "plan_slots": resolved_plan_slots,
            "plan_hysteresis": a.plan_hysteresis,
            "plan_min_floor_gap": a.plan_min_floor_gap,
            "plan_eval_shop": bool(a.plan_eval_shop),
            "plan_fixed": a.plan_fixed,
            "plan_commit": bool(a.plan_commit),
            "plans_file": str(a.plans_file) if a.plans_file else "",
            "plan_commit_deck_cap": int(a.plan_commit_deck_cap) if a.plan_commit else 0,
        })
    if random_ban_active:
        info.update({
            "random_ban_frac": float(a.random_ban_frac),
            "random_ban_seed": int(a.random_ban_seed),
        })
    eval_tag = (
        f"v{version}-dual-v{spec_version}-{a.habit.replace(':', '')}"
        if dual_ctl is not None else f"v{version}-{a.habit.replace(':', '')}"
    )
    try:
        result, path = evaluate(
            panel, eval_policy, eval_tok, eval_hosts, tag=eval_tag,
            policy_info=info, out_dir=a.out, hosts_info=a.host_config, max_batch=a.envs,
            max_episode_decisions=a.max_episode_decisions, round_budget_s=a.round_budget_s,
            on_decision=on_decision, override=eval_override, on_job=on_job,
            reset_flags=resolved_reset_flags,
            episode_extra=(dual_ctl.episode_telemetry if dual_ctl is not None else None),
        )
    finally:
        eval_policy.close()
        for h in hosts:
            h.close()
    rows = recorder.rows(result.episodes, a.gamelog_games)
    plan_ctl.attach_to_rows(rows)
    if dual_ctl is not None:
        dual_ctl.attach_to_rows(rows)
    write_rows(rows, a.out / "games.jsonl")
    index = gamelog.finish(result.episodes) if gamelog is not None else []
    kept = 0
    for r in index:
        if r["seed_id"] is not None and int(r["seed_id"]) < a.gamelog_games:
            kept += 1
        else:
            (glog_dir / r["path"]).unlink()
    summary = {"info": info, "panel": panel.name, "result": str(path), "summary": result.summary,
               "partial": result.partial, "games": len(rows), "gamelogs_kept": kept,
               "seconds": result.seconds, "decisions": result.decisions,
               "games_at_cap": sum(e["result"] == "decision_cap" for e in result.episodes)}
    if tok.config.rules_mode != "mask":  # spire.rules telemetry: sums over the games (per game: the episodes)
        summary["rules"] = {k: sum(e["rules"][k] for e in result.episodes) for k in RULES_KEYS}
    if plan_active:
        summary["plan_eval"] = plan_ctl.summary_dict(plan_commit_override)
    if random_ban_active:
        summary["random_ban_eval"] = plan_ctl.random_ban_summary_dict()
    if dual_ctl is not None:
        summary["dual_eval"] = dual_ctl.summary_dict(result.episodes)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    shutil.rmtree(a.out / "host-logs")  # kept only when the evaluation failed
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
