"""Comprehensive test suite for Directive 3: Per-Episode Random Card Ban (spire.random_ban & habit_eval)."""
from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import EpisodeJob, TorchPolicy
from spire.cycle import CycleBan
from spire.evalpanel import evaluate, make_panel
from spire.mechanics import draftable_card_pools
from spire.habit import HabitOverride, HabitRecorder
from spire.habit_eval import (
    PlanSelectorController,
    _PlanHostProxy,
    _PlanPolicyWrapper,
    _PlanTokenizerProxy,
    _RandomBanOverflowOverride,
)
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, parse_frame
from spire.random_ban import (
    RandomBanConfig,
    RandomBanSampler,
    RandomBanStats,
    merge_random_ban_reports,
    stamp_random_ban_history,
)
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureKind,
    G,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    Table,
    Verb,
    Zone,
)
from spire.synth import FakeHost, FakeHostConfig, FrameBuilder
from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

PY = Path(__file__).resolve().parents[1]
LIVE_VOCAB_DIRS = (
    PY.parent / "host" / "vocab",
)
TINY_PLAN0 = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=0)


def _live_vocab_dir() -> Path | None:
    for d in LIVE_VOCAB_DIRS:
        if (d / "vocab.json").is_file() and (d / "catalog.json").is_file():
            return d
    return None


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=1), v)
    return v, c


def _mk_card_reward(
    vocab: Vocab,
    offer_cids: list[int],
    *,
    character: str = "SILENT",
    floor: int = 5,
    step_id: int = 1,
    episode_id: int = 1,
    include_skip: bool = True,
    include_potion_discard: bool = False,
    potion_slots: int = 3,
    n_potions: int = 1,
) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.IN_COMBAT] = 0
    fb.add(
        Table.SEATS,
        seat=0,
        character_id=vocab.id("character", character),
        hp=60,
        max_hp=70,
        alive=1,
        deck_count=12,
        potion_slots=potion_slots,
        private_visible=1,
    )
    for pos, cid in enumerate(offer_cids):
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=cid, upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow)
    if include_skip:
        orow = fb.add(
            Table.OPTIONS,
            kind=int(OptionKind.CARD_REWARD_ALT),
            seat=0,
            pos=0,
            key_id=vocab.id("card_reward_alt", "SKIP"),
        )
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    if include_potion_discard:
        for slot in range(n_potions):
            prow = fb.add(Table.POTIONS, seat=0, zone=1, slot=slot, potion_id=2)
            fb.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=0, src_table=int(Table.POTIONS), src_row=prow)
    return parse_frame(fb.build(hashes=False))


def _mk_shop(
    vocab: Vocab,
    char_cids: list[int],
    colorless_cids: list[int] = (),
    *,
    character: str = "SILENT",
    floor: int = 6,
    step_id: int = 2,
    episode_id: int = 1,
    include_relic: bool = True,
    include_proceed: bool = True,
) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.glob[G.KIND] = int(Kind.SHOP)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.IN_COMBAT] = 0
    fb.add(
        Table.SEATS,
        seat=0,
        character_id=vocab.id("character", character),
        hp=60,
        max_hp=70,
        alive=1,
        deck_count=12,
        private_visible=1,
    )
    pos = 0
    for cid in char_cids:
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=cid, upgrade_level=0)
        orow = fb.add(
            Table.OPTIONS,
            kind=int(OptionKind.SHOP_ENTRY),
            seat=0,
            pos=pos,
            key_id=vocab.id("shop_section", "CHARACTER_CARD"),
            ref_table=int(Table.CARDS),
            ref_row=crow,
        )
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1
    for cid in colorless_cids:
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=cid, upgrade_level=0)
        orow = fb.add(
            Table.OPTIONS,
            kind=int(OptionKind.SHOP_ENTRY),
            seat=0,
            pos=pos,
            key_id=vocab.id("shop_section", "COLORLESS_CARD"),
            ref_table=int(Table.CARDS),
            ref_row=crow,
        )
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1
    if include_relic:
        o_rel = fb.add(
            Table.OPTIONS,
            kind=int(OptionKind.SHOP_ENTRY),
            seat=0,
            pos=pos,
            key_id=vocab.id("shop_section", "RELIC"),
        )
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_rel)
        pos += 1
    if include_proceed:
        fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_combat(vocab: Vocab, *, character: str = "SILENT", floor: int = 1, step_id: int = 0) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = step_id
    fb.glob[G.KIND] = int(Kind.COMBAT)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.ROOM_TYPE] = vocab.id("enum:RoomType", "Monster")
    fb.glob[G.IN_COMBAT] = 1
    fb.glob[G.COMBAT_ROUND] = 1
    fb.add(
        Table.SEATS,
        seat=0,
        character_id=vocab.id("character", character),
        hp=60,
        max_hp=70,
        alive=1,
        deck_count=12,
        private_visible=1,
    )
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=0, hp=60, max_hp=70, alive=1)
    fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=2, hp=30, max_hp=30, alive=1, hittable=1)
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    crow = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=3, upgrade_level=0)
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=1)
    return parse_frame(fb.build(hashes=False))


def _card_action_rows(frame: Frame, target_cids: set[int]) -> set[int]:
    out: set[int] = set()
    acts = frame.actions
    cards = frame.table(Table.CARDS)
    kind = int(frame.gvals[G.KIND])
    if kind == int(Kind.CARD_REWARD):
        for r in range(frame.n_actions):
            if int(acts[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD) and int(acts[r, ActionCol.SRC_TABLE]) == int(Table.CARDS):
                sr = int(acts[r, ActionCol.SRC_ROW])
                if int(cards[sr, CardCol.CARD_ID]) in target_cids:
                    out.add(r)
    elif kind == int(Kind.SHOP):
        opts = frame.table(Table.OPTIONS)
        for r in range(frame.n_actions):
            if int(acts[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts[r, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                sr = int(acts[r, ActionCol.SRC_ROW])
                if int(opts[sr, OptionCol.KIND]) == int(OptionKind.SHOP_ENTRY) and int(opts[sr, OptionCol.REF_TABLE]) == int(Table.CARDS):
                    rr = int(opts[sr, OptionCol.REF_ROW])
                    if int(cards[rr, CardCol.CARD_ID]) in target_cids:
                        out.add(r)
    return out


# =========================================================================== 1. AST zero-hardcoding check


def test_zero_hardcoded_names_in_random_ban_and_habit_eval() -> None:
    """Strictly verify zero hardcoded character, card, mechanic, or enemy literals exist in spire/random_ban.py."""
    forbidden = {
        # Characters
        "IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL",
        "ironclad", "silent", "defect", "necrobinder", "regent", "fool",
        # Cards (Regent, Silent, Fool, Ironclad, Defect, Necrobinder)
        "SOVEREIGN_BLADE", "FORGE", "BEACON_OF_HOPE", "ROYAL_DECREE", "CROWN",
        "ACCURACY", "BLADE_DANCE", "NOXIOUS_FUMES", "DEADLY_POISON", "ACCELERANT",
        "TACTICIAN", "REFLEX", "TWIN_SHOT", "QUIVER", "MYTHIC_FORM", "WAH_SYMPHONY",
        "MOTIF", "BASH", "STRIKE", "DEFEND", "ZAP", "DUALCAST", "OSTY",
        # Mechanic / family / enemy names
        "poison", "shiv", "sly", "arrow", "melody", "sadness", "star", "stars", "forge", "blade", "doom",
        "orb", "frost", "lightning", "dark", "plasma", "exhaust", "strength",
        "THE_ARCHITECT", "QUEEN", "CEREMONIAL_BEAST", "TEST_SUBJECT", "KNOWLEDGE_DEMON",
    }
    for rel in ("random_ban.py", "habit_eval.py"):
        path = PY / "spire" / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        literals = {
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        hits = literals & forbidden
        assert not hits, f"{rel} contains forbidden hardcoded literal(s): {sorted(hits)}"


# =========================================================================== 2. RandomBanConfig validation


def test_random_ban_config_defaults_and_validation() -> None:
    cfg_off = RandomBanConfig()
    assert cfg_off.p_episode == 0.0
    assert cfg_off.ban_frac == 0.30
    assert cfg_off.seed == 0
    assert cfg_off.on is False

    # p_episode=0.0 with ban_frac=0.0 is allowed (inactive no-op)
    assert RandomBanConfig(p_episode=0.0, ban_frac=0.0).on is False

    cfg_on = RandomBanConfig(p_episode=0.20, ban_frac=0.30, seed=12345)
    assert cfg_on.on is True
    assert RandomBanConfig(p_episode=1.0, ban_frac=0.5).on is True

    for kwargs in (
        {"p_episode": -0.01},
        {"p_episode": 1.01},
        {"p_episode": math.nan},
        {"p_episode": math.inf},
        {"p_episode": True},
        {"ban_frac": -0.1},
        {"ban_frac": 1.0},
        {"ban_frac": 1.5},
        {"ban_frac": math.nan},
        {"ban_frac": True},
        {"p_episode": 0.20, "ban_frac": 0.0},
        {"seed": True},
        {"seed": 1.5},
    ):
        with pytest.raises(AssertionError):
            RandomBanConfig(**kwargs)  # type: ignore[arg-type]


# =========================================================================== 3. sample_episode & pool purity


def test_sample_episode_rate_exact_count_and_non_basic_purity(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, _ = synth_vc
    raw_cat = make_synthetic_catalog(vocab, seed=7)
    char_name = vocab["character"].entries[2]
    char_id = 2

    # Explicitly assign a known mix of excluded rarities + 30 draftable cards for char_id=2.
    # Synthetic vocab card ids start at 2.
    excluded_rarities = ["Basic", "Basic", "Curse", "Status", "Token", "Quest"]
    draftable_rarities = ["Common"] * 12 + ["Uncommon"] * 10 + ["Rare"] * 8  # total 30 -> round(30*0.30) == 9
    expected_excluded: set[int] = set()
    expected_draftable: set[int] = set()
    all_cids = sorted(int(k) for k in raw_cat["categories"]["card"].keys())
    assert len(all_cids) >= len(excluded_rarities) + len(draftable_rarities)

    for idx, cid in enumerate(all_cids):
        levels = raw_cat["categories"]["card"][str(cid)]
        if idx < len(excluded_rarities):
            for lv in levels:
                lv["character"] = char_name
                lv["rarity"] = excluded_rarities[idx]
            expected_excluded.add(cid)
        elif idx < len(excluded_rarities) + len(draftable_rarities):
            for lv in levels:
                lv["character"] = char_name
                lv["rarity"] = draftable_rarities[idx - len(excluded_rarities)]
            expected_draftable.add(cid)
        else:
            # Assign remaining cards to another character so char_id=2 pool is exact
            other_char = vocab["character"].entries[3]
            for lv in levels:
                lv["character"] = other_char
                lv["rarity"] = "Common"

    catalog = Catalog(raw_cat, vocab)

    # 1. OFF config is an exact no-op
    sampler_off = RandomBanSampler(RandomBanConfig(p_episode=0.0, ban_frac=0.30), vocab, catalog)
    rng_off = np.random.default_rng(1)
    for _ in range(50):
        assert sampler_off.sample_episode((char_id,), rng_off) == frozenset()

    # 2. Active config: 20% ban episodes, exact round(0.30 * 30) = 9 non-basic draftable cards
    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.20, ban_frac=0.30, seed=11), vocab, catalog)
    assert set(sampler.pools[char_id].tolist()) == expected_draftable
    assert not (expected_draftable & expected_excluded)

    rng = np.random.default_rng(20261127)
    n_trials = 2000
    n_ban = 0
    seen_sets: set[frozenset[int]] = set()
    for _ in range(n_trials):
        bset = sampler.sample_episode((char_id,), rng)
        if bset:
            n_ban += 1
            assert len(bset) == round(0.30 * len(expected_draftable)) == 9
            assert bset <= expected_draftable
            assert bset.isdisjoint(expected_excluded)
            seen_sets.add(bset)
    rate = n_ban / n_trials
    assert 0.17 <= rate <= 0.23, f"expected ~0.20 ban rate, got {rate:.4f}"
    assert len(seen_sets) > 100  # diverse random subsets across episodes

    # 3. Multi-character lineup samples from both distinct character pools
    other_id = 3
    other_pool = set(sampler.pools[other_id].tolist())
    sampler_all = RandomBanSampler(RandomBanConfig(p_episode=1.0, ban_frac=0.30), vocab, catalog)
    multi = sampler_all.sample_episode((char_id, other_id), np.random.default_rng(99))
    assert len(multi & expected_draftable) == round(0.30 * len(expected_draftable))
    assert len(multi & other_pool) == round(0.30 * len(other_pool))
    assert multi.isdisjoint(expected_excluded)


def test_live_v01140_draftable_pools_and_30pct_counts() -> None:
    vdir = _live_vocab_dir()
    if vdir is None:
        pytest.skip("live v0.114.0 vocab/catalog not present on disk")
    vocab = Vocab.load(vdir / "vocab.json")
    catalog = Catalog.load(vdir / "catalog.json", vocab)
    sampler = RandomBanSampler(RandomBanConfig(p_episode=1.0, ban_frac=0.30), vocab, catalog)
    rng = np.random.default_rng(42)
    char_entries = vocab["character"].entries
    checked = 0
    for ch_id, pool in sampler.pools.items():
        cname = char_entries[ch_id].upper()
        if cname.startswith("<") or "DEPRECATED" in cname or "RANDOM" in cname or "ROTATING" in cname:
            continue
        assert len(pool) >= 50, f"unexpectedly small draftable pool for {cname}: {len(pool)}"
        bset = sampler.sample_episode((ch_id,), rng)
        assert len(bset) == round(len(pool) * 0.30)
        for cid in bset:
            rec = catalog.entry("card", cid, 0)
            assert rec is not None
            assert rec.get("character") == char_entries[ch_id]
            assert rec.get("rarity") in ("Common", "Uncommon", "Rare")
        checked += 1
    assert checked >= 5
    # Verify REGENT specifically has 85 non-basic draftable cards -> 26 banned at 30%
    regent_id = vocab.id("character", "REGENT")
    regent_pool = sampler.pools[regent_id]
    regent_ban = sampler.deterministic_ban_set((regent_id,), "REGENT000001", ban_frac=0.30, salt=20261127)
    assert len(regent_ban) == round(len(regent_pool) * 0.30)
    assert all(
        catalog.entry("card", cid, 0)["rarity"] in ("Common", "Uncommon", "Rare")  # type: ignore[index]
        for cid in regent_ban
    )


# =========================================================================== 4. ban_action_rows & safety invariant


def test_ban_action_rows_card_reward_shop_and_safety_invariant(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    ch_id = vocab.id("character", "SILENT")
    pool = [int(x) for x in draftable_card_pools(vocab, catalog)[ch_id].tolist()]
    ban_ids, safe_ids = pool[:4], pool[4:8]
    banned = frozenset(ban_ids)
    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.20, ban_frac=0.30), vocab, catalog)

    # 1. CARD_REWARD: masks ONLY banned offered cards; leaves safe card, SKIP, and DISCARD_POTION untouched
    f_cr = _mk_card_reward(
        vocab, [ban_ids[0], ban_ids[1], safe_ids[0]], include_skip=True, include_potion_discard=True
    )
    exp_cr = _card_action_rows(f_cr, set(ban_ids))
    assert len(exp_cr) == 2
    got_cr = sampler.ban_action_rows(f_cr, (), banned)
    assert set(got_cr) == exp_cr
    assert sampler.ban_action_rows(f_cr, (), frozenset()) == ()
    # Existing bans dedup cleanly
    one = got_cr[0]
    assert set(sampler.ban_action_rows(f_cr, (one,), banned)) == exp_cr - {one}

    # 2. SHOP: masks BOTH CHARACTER_CARD and COLORLESS_CARD, leaves safe cards, RELIC, and PROCEED untouched
    f_shop = _mk_shop(vocab, [ban_ids[0], safe_ids[0]], [ban_ids[1], safe_ids[1]], include_relic=True, include_proceed=True)
    exp_shop = _card_action_rows(f_shop, set(ban_ids))
    assert len(exp_shop) == 2
    assert set(sampler.ban_action_rows(f_shop, (), banned)) == exp_shop

    # 3. COMBAT: always returns ()
    assert sampler.ban_action_rows(_mk_combat(vocab), (), banned) == ()

    # 4. Safety invariant: NEVER leave 0 legal actions
    f_all_banned = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1]], include_skip=False)
    assert sampler.ban_action_rows(f_all_banned, (), banned) == ()

    f_shop_all_banned = _mk_shop(vocab, [ban_ids[0]], [ban_ids[1]], include_relic=False, include_proceed=False)
    assert sampler.ban_action_rows(f_shop_all_banned, (), banned) == ()

    f_pair = _mk_card_reward(vocab, [ban_ids[0], safe_ids[0]], include_skip=False)
    safe_row = next(iter(_card_action_rows(f_pair, {safe_ids[0]})))
    ban_row = next(iter(_card_action_rows(f_pair, {ban_ids[0]})))
    assert sampler.ban_action_rows(f_pair, (), banned) == (ban_row,)
    assert sampler.ban_action_rows(f_pair, (safe_row,), banned) == ()  # banning ban_row too would leave 0 legal!


# =========================================================================== 5. CycleBan + SpireNet (plan_slots=0)


def test_cycle_ban_and_plan0_spirenet_mask_without_new_inputs(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    ch_id = vocab.id("character", "SILENT")
    pool = [int(x) for x in draftable_card_pools(vocab, catalog)[ch_id].tolist()]
    ban_ids, safe_ids = pool[:4], pool[4:8]
    banned = frozenset(ban_ids)
    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.20, ban_frac=0.30), vocab, catalog)

    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, commit_select=True, mask_dominated_potion_discard=True), native=False)
    torch.manual_seed(13)
    net = SpireNet(tok.layout, TINY_PLAN0, catalog).eval()
    assert net.config.plan_slots == 0
    assert net.plan_cond_emb is None

    # 1. CycleBan.observe priority (extra_bans before soft DISCARD_POTION) & existing ban marker slots
    f_crowded = _mk_card_reward(
        vocab, [ban_ids[0], ban_ids[1], ban_ids[2], ban_ids[3], ban_ids[0]],
        include_skip=True, include_potion_discard=True, potion_slots=3, n_potions=2,
    )
    s_crowded = tok.encode(f_crowded)
    base_history_len = s_crowded.history.shape[0]
    ban_rows_5 = sampler.ban_action_rows(f_crowded, (), banned)
    assert len(ban_rows_5) == 5

    cyc = CycleBan(vocab, commit_select=True, mask_dominated_potion_discard=True)
    cyc.observe(f_crowded, s_crowded, extra_bans=ban_rows_5)
    assert s_crowded.history.shape[0] == base_history_len  # ZERO new input dimensions!
    assert cyc.extra_bans_applied == ban_rows_5
    assert cyc.extra_ban_capacity_hits == 0
    assert len(cyc.active_bans) == CYCLE_BAN_SLOTS  # 5 random bans + 1 dominated potion discard
    assert set(ban_rows_5) <= set(cyc.active_bans)
    assert s_crowded.history[-CYCLE_BAN_SLOTS:].tolist() == [a + 1 for a in cyc.active_bans]

    # 2. SpireNet (plan_slots=0) masks banned rows to -inf and never selects a +100.0 biased banned card
    f_cr = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1], safe_ids[0]], include_skip=True)
    s_cr = tok.encode(f_cr)
    ban_rows = sampler.ban_action_rows(f_cr, (), banned)
    assert len(ban_rows) == 2

    cyc2 = CycleBan(vocab, commit_select=True)
    cyc2.observe(f_cr, s_cr, extra_bans=ban_rows)
    assert set(int(v) - 1 for v in s_cr.history[-CYCLE_BAN_SLOTS:].tolist() if int(v) > 0) == set(ban_rows)

    def _bias_hook(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        biased = out.clone()
        for r in ban_rows:
            biased[r] = biased[r] + 100.0
        return biased

    hook = net.act_score.register_forward_hook(_bias_hook)
    try:
        out = net(tok.collate([s_cr]))
        logits = out["logits"][0, :f_cr.n_actions].detach().cpu().numpy()
        for r in ban_rows:
            assert not np.isfinite(logits[r])
        safe_rows = [r for r in range(f_cr.n_actions) if r not in ban_rows]
        assert all(np.isfinite(logits[r]) for r in safe_rows)
        assert int(np.argmax(logits)) not in ban_rows
    finally:
        hook.remove()

    # 3. Safety invariant in CycleBan when extra_bans covers all actions
    f_pair = _mk_card_reward(vocab, [ban_ids[0], safe_ids[0]], include_skip=False)
    s_pair = tok.encode(f_pair)
    cyc3 = CycleBan(vocab, commit_select=True)
    cyc3.observe(f_pair, s_pair, extra_bans=(0, 1))
    assert cyc3.extra_bans_applied == ()
    assert cyc3.active_bans == ()
    assert s_pair.history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS


# =========================================================================== 6. deterministic_ban_set


def test_deterministic_ban_set_reproducible_across_processes_and_sensitive_to_seed(
    synth_vc: tuple[Vocab, Catalog],
) -> None:
    vocab, catalog = synth_vc
    ch_id = vocab.id("character", "SILENT")
    pool = draftable_card_pools(vocab, catalog)[ch_id]
    sampler = RandomBanSampler(RandomBanConfig(), vocab, catalog)

    # Identical across repeated calls & canonicalization (o/O -> 0, i/I -> 1, whitespace)
    b1 = sampler.deterministic_ban_set((ch_id,), "o1iABCDE2345", ban_frac=0.30, salt=20261127)
    b2 = sampler.deterministic_ban_set((ch_id,), "  011abcde2345 ", ban_frac=0.30, salt=20261127)
    assert b1 == b2
    assert len(b1) == round(len(pool) * 0.30)

    # Different seeds -> distinct ban sets
    sets_by_seed = {
        sampler.deterministic_ban_set((ch_id,), f"SEED000000{i:02d}", ban_frac=0.30, salt=20261127)
        for i in range(20)
    }
    assert len(sets_by_seed) == 20

    # Different salt -> different ban set
    b_alt_salt = sampler.deterministic_ban_set((ch_id,), "011ABCDE2345", ban_frac=0.30, salt=20261128)
    assert b_alt_salt != b1

    # ban_frac=0.0 -> empty
    assert sampler.deterministic_ban_set((ch_id,), "011ABCDE2345", ban_frac=0.0, salt=20261127) == frozenset()

    # Cross-process determinism (independent Python interpreter run!)
    code = (
        "import json; "
        "from spire.vocab import Vocab, Catalog, make_synthetic_vocab, make_synthetic_catalog; "
        "from spire.random_ban import RandomBanConfig, RandomBanSampler; "
        "v = Vocab(make_synthetic_vocab()); c = Catalog(make_synthetic_catalog(v, seed=1), v); "
        "s = RandomBanSampler(RandomBanConfig(), v, c); "
        "ch = v.id('character', 'SILENT'); "
        "print(json.dumps(sorted(s.deterministic_ban_set((ch,), '011ABCDE2345', ban_frac=0.30, salt=20261127))))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(PY),
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(proc.stdout.strip()) == sorted(b1)


# =========================================================================== 7. RandomBanStats & merge_random_ban_reports


def test_random_ban_stats_and_merge_reports() -> None:
    st0 = RandomBanStats()
    st1 = RandomBanStats()

    # Actor 0: 2 ban eps (20 & 22 cards -> mean 21.0), 3 free eps; 1 ban win, 1 ban loss, 2 free wins, 1 shutdown ignored
    st0.record_episode_start(20)
    st0.record_episode_start(22)
    st0.record_episode_start(0)
    st0.record_episode_start(0)
    st0.record_episode_start(0)
    st0.record_ban(2, capacity_hits=0)
    st0.record_ban(1, capacity_hits=1)
    st0.record_episode_end(True, "win")
    st0.record_episode_end(True, "loss")
    st0.record_episode_end(False, "win")
    st0.record_episode_end(False, "win")
    st0.record_episode_end(False, "shutdown")  # uncounted

    # Actor 1: 1 ban ep (24 cards), 2 free eps; 0 ban wins, 1 ban loss, 1 free win, 1 free decision_cap (loss)
    st1.record_episode_start(24)
    st1.record_episode_start(0)
    st1.record_episode_start(0)
    st1.record_ban(3, capacity_hits=0)
    st1.record_episode_end(True, "loss")
    st1.record_episode_end(False, "win")
    st1.record_episode_end(False, "decision_cap")

    r0 = st0.take()
    r1 = st1.take()
    assert r0["ban_cards_mean"] == 21.0
    assert st0.take()["ban_episodes"] == 0  # reset on take()

    totals: dict[str, Any] = {}
    m1 = merge_random_ban_reports([{"random_ban": r0}, {"random_ban": r1}, {}], totals)
    assert m1["ban_episodes"] == 3
    assert m1["free_episodes"] == 5
    assert m1["ban_episode_share"] == pytest.approx(3 / 8, abs=1e-4)
    assert m1["ban_wins"] == 1 and m1["ban_losses"] == 2
    assert m1["ban_win_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m1["free_wins"] == 3 and m1["free_losses"] == 1
    assert m1["free_win_rate"] == pytest.approx(3 / 4, abs=1e-4)
    assert m1["ban_screens"] == 3
    assert m1["ban_actions_masked"] == 6
    assert m1["ban_capacity_hits"] == 1
    assert m1["ban_cards_mean"] == pytest.approx((20 + 22 + 24) / 3, abs=1e-6)
    assert m1["totals"]["ban_episodes"] == 3
    assert m1["totals"]["ban_cards_mean"] == pytest.approx(22.0)

    # Second interval accumulates cleanly into totals
    st0.record_episode_start(26)
    st0.record_episode_end(True, "win")
    m2 = merge_random_ban_reports([{"random_ban": st0.take()}], totals)
    assert m2["ban_episodes"] == 1 and m2["ban_cards_mean"] == 26.0
    assert m2["totals"]["ban_episodes"] == 4
    assert m2["totals"]["ban_wins"] == 2 and m2["totals"]["ban_losses"] == 2
    assert m2["totals"]["ban_win_rate"] == 0.5
    assert m2["totals"]["ban_cards_mean"] == pytest.approx((20 + 22 + 24 + 26) / 4, abs=1e-6)


# =========================================================================== 8. habit_eval fixed-ban evaluation


def test_habit_eval_fixed_random_ban_plan0_masking_overflow_and_telemetry(
    synth_vc: tuple[Vocab, Catalog],
) -> None:
    vocab, catalog = synth_vc
    ch_id = vocab.id("character", "SILENT")
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, commit_select=True), native=False)
    torch.manual_seed(31)
    net = SpireNet(tok.layout, TINY_PLAN0, catalog).eval()
    base_pol = TorchPolicy(net, tok, mode="greedy", seed=0, use_graphs=False)

    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.0, ban_frac=0.30, seed=20261127), vocab, catalog)
    seed_str = "SEEDRBAN0001"
    banned = sampler.deterministic_ban_set((ch_id,), seed_str, ban_frac=0.30, salt=20261127)
    pool = set(draftable_card_pools(vocab, catalog)[ch_id].tolist())
    safe = sorted(pool - banned)
    ban_list = sorted(banned)
    assert len(ban_list) >= 3 and len(safe) >= 2

    f_cr = _mk_card_reward(vocab, [ban_list[0], ban_list[1], safe[0]], floor=4, step_id=1, include_skip=True)
    f_shop = _mk_shop(vocab, [ban_list[0], safe[0]], [ban_list[2]], floor=6, step_id=2, include_proceed=True)
    cr_ban_rows = sorted(sampler.ban_action_rows(f_cr, (), banned))
    shop_ban_rows = sorted(sampler.ban_action_rows(f_shop, (), banned))
    assert len(cr_ban_rows) == 2 and len(shop_ban_rows) == 2

    target_bias_rows: list[int] = []

    def _bias(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if not target_bias_rows:
            return out
        b = out.clone()
        for r in target_bias_rows:
            if r < b.shape[0]:
                b[r] = b[r] + 100.0
        return b

    hook = net.act_score.register_forward_hook(_bias)
    try:
        # 1. Baseline (random_ban_frac=0.0): +100 biased card IS chosen
        ctl_off = PlanSelectorController(net, tok, plan_select="off", plan_slots=0, random_ban_frac=0.0, device="cpu")
        tok_off = _PlanTokenizerProxy(tok, ctl_off)
        pol_off = _PlanPolicyWrapper(base_pol, ctl_off)
        job = EpisodeJob((ch_id,), "SILENT", 10, seed_str, "0")
        ctl_off.on_job(0, job)
        target_bias_rows[:] = [cr_ban_rows[0]]
        ctl_off.tag_frame(f_cr, 0)
        enc_off = tok_off.encode_batch([f_cr], sort=True)
        out_off = pol_off.finish(pol_off.launch_encoded(enc_off, 0, 1, np.array([f_cr.n_actions], np.int64)))
        assert int(out_off.actions[0]) == cr_ban_rows[0]

        # 2. Fixed-ban eval (plan_slots=0, plan_select="off", random_ban_frac=0.30):
        #    masks banned cards on CARD_REWARD & SHOP with ZERO extra forward calls & untouched cond[:, 0]!
        ctl = PlanSelectorController(
            net,
            tok,
            plan_select="off",
            plan_slots=0,
            random_ban_sampler=sampler,
            random_ban_frac=0.30,
            random_ban_seed=20261127,
            device="cpu",
        )
        tok_p = _PlanTokenizerProxy(tok, ctl)
        pol_p = _PlanPolicyWrapper(base_pol, ctl)
        ctl.on_job(0, job)
        assert ctl.get_episode_state(0).banned_cards == banned

        target_bias_rows[:] = list(cr_ban_rows)
        ctl.tag_frame(f_cr, 0)
        enc_cr = tok_p.encode_batch([f_cr], sort=True)
        out_cr = pol_p.finish(pol_p.launch_encoded(enc_cr, 0, 1, np.array([f_cr.n_actions], np.int64)))
        assert int(enc_cr.cond[0, 0]) == 10  # ascension untouched, NO plan bits packed!
        assert int(out_cr.actions[0]) not in cr_ban_rows
        assert all(not np.isfinite(out_cr.logits[0, r]) for r in cr_ban_rows)
        assert set(int(v) - 1 for v in enc_cr.history[0, -CYCLE_BAN_SLOTS:].tolist() if int(v) > 0) == set(cr_ban_rows)

        target_bias_rows[:] = list(shop_ban_rows)
        ctl.tag_frame(f_shop, 0)
        enc_sh = tok_p.encode_batch([f_shop], sort=True)
        out_sh = pol_p.finish(pol_p.launch_encoded(enc_sh, 0, 1, np.array([f_shop.n_actions], np.int64)))
        assert int(enc_sh.cond[0, 0]) == 10
        assert int(out_sh.actions[0]) not in shop_ban_rows
        assert all(not np.isfinite(out_sh.logits[0, r]) for r in shop_ban_rows)
        assert set(int(v) - 1 for v in enc_sh.history[0, -CYCLE_BAN_SLOTS:].tolist() if int(v) > 0) == set(shop_ban_rows)

        # Telemetry in summary & games.jsonl rows
        assert ctl.eval_forward_calls == 0
        rb_sum = ctl.random_ban_summary_dict()
        assert rb_sum["random_ban_frac"] == 0.30
        assert rb_sum["random_ban_seed"] == 20261127
        assert rb_sum["random_ban_episodes"] == 1
        assert rb_sum["random_ban_card_count"] == float(len(banned))
        assert rb_sum["random_ban_screens"] == 2
        assert rb_sum["random_ban_actions_masked"] == len(cr_ban_rows) + len(shop_ban_rows)

        rows = [{"seed": seed_str, "seed_id": 0, "lineup": "SILENT", "ascension": 10, "win": True}]
        ctl.attach_to_rows(rows)
        assert "final_plan" not in rows[0]
        assert rows[0]["random_ban_screens"] == 2
        assert rows[0]["random_ban_actions_masked"] == len(cr_ban_rows) + len(shop_ban_rows)
        assert rows[0]["random_ban_card_count"] == len(banned)
        assert rows[0]["banned_cards"] == sampler.card_names(banned)

        # Baseline controller (random_ban_frac=0.0) attaches zero random_ban_* keys
        rows_off = [{"seed": seed_str, "seed_id": 0, "lineup": "SILENT", "ascension": 10, "win": True}]
        ctl_off.attach_to_rows(rows_off)
        assert "banned_cards" not in rows_off[0]
        assert "random_ban_screens" not in rows_off[0]
        assert "random_ban_card_count" not in rows_off[0]

        # Independent second controller with identical (seed, char, salt) yields identical banned_cards
        ctl2 = PlanSelectorController(
            net,
            tok,
            plan_select="off",
            plan_slots=0,
            random_ban_sampler=sampler,
            random_ban_frac=0.30,
            random_ban_seed=20261127,
            device="cpu",
        )
        ctl2.on_job(0, job)
        assert ctl2.get_episode_state(0).banned_cards == ctl.get_episode_state(0).banned_cards
        assert ctl2.get_episode_state(0).banned_card_names == ctl.get_episode_state(0).banned_card_names

        # 3. _RandomBanOverflowOverride safety backstop + HabitRecorder compatibility
        raw_cat = make_synthetic_catalog(vocab, seed=1)
        for idx, (_cid, levels) in enumerate(sorted(raw_cat["categories"]["card"].items())):
            for lv in levels:
                if idx < 6:
                    lv["type"] = "Attack"
                    lv["is_basic_strike_or_defend"] = True
                    lv["tags"] = ["Strike"]
                elif idx < 12:
                    lv["type"] = "Skill"
                    lv["is_basic_strike_or_defend"] = True
                    lv["tags"] = ["Defend"]
                else:
                    lv["is_basic_strike_or_defend"] = False
        habit_cat = Catalog(raw_cat, vocab)
        base_ov = HabitOverride("baseline", vocab, habit_cat)
        rec = HabitRecorder(base_ov)
        rb_ov = _RandomBanOverflowOverride(base_ov, ctl, sampler)
        scores_overflow = np.full(f_cr.n_actions, -1.0, dtype=np.float32)
        scores_overflow[cr_ban_rows[0]] = 50.0
        safe_row = next(iter(_card_action_rows(f_cr, {safe[0]})))
        scores_overflow[safe_row] = 5.0
        picked = rb_ov(0, f_cr, tok.encode(f_cr), scores_overflow, ())
        assert picked == safe_row
        assert base_ov.last[0][3] == safe_row and base_ov.last[0][4] == "random_ban"
        rec.observe(0, f_cr, picked)
    finally:
        hook.remove()

    # 4. stamp_random_ban_history soft-potion eviction mode matches CycleBan priority
    f_pot = _mk_card_reward(
        vocab, [ban_list[0], ban_list[1], safe[0]],
        include_skip=True, include_potion_discard=True, potion_slots=3, n_potions=2,
    )
    s_pot = tok.encode(f_pot)
    pot_rows = [r for r in range(f_pot.n_actions) if int(f_pot.actions[r, ActionCol.VERB]) == int(Verb.DISCARD_POTION)]
    s_pot.history[-CYCLE_BAN_SLOTS : -CYCLE_BAN_SLOTS + len(pot_rows)] = [r + 1 for r in pot_rows]
    applied, cap_hits = stamp_random_ban_history(
        s_pot.history, f_pot, sampler, banned, allow_evict_soft_potion=True
    )
    assert len(applied) == 2 and cap_hits == 0
    slots = [int(v) - 1 for v in s_pot.history[-CYCLE_BAN_SLOTS:].tolist() if int(v) > 0]
    assert set(applied) <= set(slots)


def test_habit_eval_random_ban_end_to_end_with_fake_hosts(tmp_path: Path) -> None:
    """Exercise full fixed-ban eval wiring through evalpanel.evaluate() on a plan_slots=0 model."""
    vocab = Vocab(make_synthetic_vocab())
    raw_cat = make_synthetic_catalog(vocab, seed=1)
    for idx, (_cid, levels) in enumerate(sorted(raw_cat["categories"]["card"].items())):
        for lv in levels:
            if idx < 6:
                lv["type"] = "Attack"
                lv["is_basic_strike_or_defend"] = True
                lv["tags"] = ["Strike"]
            elif idx < 12:
                lv["type"] = "Skill"
                lv["is_basic_strike_or_defend"] = True
                lv["tags"] = ["Defend"]
            else:
                lv["is_basic_strike_or_defend"] = False
    catalog = Catalog(raw_cat, vocab)
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True), native=False)
    net = SpireNet(tok.layout, TINY_PLAN0, catalog).eval()
    base_policy = TorchPolicy(net, tok, mode="greedy", seed=7, version=1, use_graphs=False)
    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.0, ban_frac=0.30, seed=20261127), vocab, catalog)
    ctl = PlanSelectorController(
        net,
        tok,
        plan_select="off",
        plan_slots=0,
        random_ban_sampler=sampler,
        random_ban_frac=0.30,
        random_ban_seed=20261127,
        device="cpu",
    )
    override = HabitOverride("baseline", vocab, catalog)
    eval_ov = _RandomBanOverflowOverride(override, ctl, sampler)
    recorder = HabitRecorder(override)
    panel = make_panel("rban-smoke", 4, ["SILENT"], [10], rng_seed=42)
    fake_cfg = FakeHostConfig(mean_decisions=20.0, hashes=False)
    raw_hosts = [FakeHost(seed=200 + i, config=fake_cfg) for i in range(2)]
    proxy_hosts = [_PlanHostProxy(h, i, ctl) for i, h in enumerate(raw_hosts)]
    proxy_tok = _PlanTokenizerProxy(tok, ctl)
    wrapped_pol = _PlanPolicyWrapper(base_policy, ctl)

    def on_decision(env_id: int, f: Frame, action: int) -> None:
        recorder.observe(env_id, f, action)
        ctl.observe_decision(env_id, f, action)

    def on_job(env_id: int, job: EpisodeJob | None) -> None:
        eval_ov.on_job(env_id, job)
        ctl.on_job(env_id, job)

    try:
        res, _ = evaluate(
            panel,
            wrapped_pol,
            proxy_tok,  # type: ignore[arg-type]
            proxy_hosts,  # type: ignore[arg-type]
            tag="rban-smoke",
            policy_info={"random_ban_frac": 0.30, "random_ban_seed": 20261127},
            out_dir=tmp_path,
            max_batch=2,
            on_decision=on_decision,
            override=eval_ov,
            on_job=on_job,
        )
    finally:
        wrapped_pol.close()
        for h in raw_hosts:
            h.close()

    rows = recorder.rows(res.episodes, keep_forced=0)
    ctl.attach_to_rows(rows)
    assert len(rows) == 4
    assert ctl.eval_forward_calls == 0
    rb_sum = ctl.random_ban_summary_dict()
    assert rb_sum["random_ban_episodes"] == 4
    assert rb_sum["random_ban_card_count"] > 0
    ch_id = vocab.id("character", "SILENT")
    for r in rows:
        expected = sampler.card_names(
            sampler.deterministic_ban_set((ch_id,), r["seed"], ban_frac=0.30, salt=20261127)
        )
        assert r["banned_cards"] == expected
        assert r["random_ban_card_count"] == len(expected)
        assert "random_ban_screens" in r and "random_ban_actions_masked" in r
        assert "final_plan" not in r
