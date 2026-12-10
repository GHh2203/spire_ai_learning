"""Tests for the universal Reward Screen Relic-Before-Card-Reward Action Mask."""
from __future__ import annotations

import dataclasses
import json
import os
import struct
from copy import deepcopy
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch

from spire import evalpanel, h5eval, habit_eval
from spire.actor import Actor, ActorConfig, EpisodeJob, JobList, TorchPolicy
from spire.cycle import (
    REWARD_RELIC_BEFORE_CARD_NAMES,
    CycleBan,
    CycleStatus,
    reward_relic_before_card_ids,
    reward_relic_before_card_rows,
)
from spire.evalpanel import evaluate, load_policy_net, make_panel, save_panel
from spire.host import Host, HostConfig, HostProcess, RealHostSpec
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import Frame, ResetCmd, parse_frame
from spire.rewards import RewardConfig, RoomIds
from spire.rollout import RolloutConfig, RolloutStore
from spire.schema import (
    ActionCol,
    FrameFlag,
    G,
    ItemZone,
    Kind,
    MapNodeCol,
    MsgType,
    OptionCol,
    OptionFlag,
    OptionKind,
    PotionFlag,
    RelicCol,
    Result,
    Table,
    TerminalReason,
    Verb,
)
from spire.synth import FrameBuilder
from spire.tokenize import CYCLE_BAN_SLOTS, Tokenizer, TokenizerConfig
from spire.train import TrainConfig, build, config_dict
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

TINY = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16)

REPO = Path(__file__).resolve().parents[2]
V01140_VOCAB_CANDIDATES = (
    REPO / "host" / "vocab",
)
V01140_HOST_EXE = REPO / "host" / "out" / "bin" / "SpireHost" / "release" / "SpireHost.exe"
V01140_GAME_DIR = REPO / "host" / "game"

EXPECTED_V01140_RELIC_IDS: dict[str, int] = {
    "BOOK_OF_FIVE_RINGS": 31,
    "LUCKY_FYSH": 152,
    "MOLTEN_EGG": 167,
    "TOXIC_EGG": 288,
    "FROZEN_EGG": 103,
    "FRESNEL_LENS": 102,
}


def _v01140_vocab_dir() -> Path | None:
    for d in V01140_VOCAB_CANDIDATES:
        if (d / "vocab.json").is_file() and (d / "catalog.json").is_file():
            return d
    return None


@pytest.fixture(scope="module")
def reward_vocab() -> Vocab:
    """Synthetic vocab augmented with all 6 target relics + 2 non-target relics for deterministic unit tests."""
    raw = deepcopy(dict(make_synthetic_vocab()))
    entries = list(raw["categories"]["relic"]["entries"])
    for name in (*REWARD_RELIC_BEFORE_CARD_NAMES, "BURNING_BLOOD", "AKABEKO"):
        if name not in entries:
            entries.append(name)
    raw["categories"]["relic"]["entries"] = entries
    return Vocab(raw)


def _make_reward_frame(
    vocab: Vocab,
    *,
    offer_relics: Sequence[str] = (),
    owned_relics: Sequence[str] = (),
    card_rewards: Sequence[str] = ("Card",),
    include_gold: bool = False,
    include_potion: bool = False,
    include_proceed: bool = True,
    include_relic_actions: bool = True,
    n_dominated_potions: int = 0,
    n_seats: int = 1,
    acting_seat: int = 0,
    character: str = "IRONCLAD",
    episode_id: int = 1,
    step_id: int = 0,
    kind: Kind = Kind.REWARD,
    relic_option_flags: int = 0,
) -> Frame:
    b = FrameBuilder(MsgType.OBS)
    b.episode_id = episode_id
    b.step_id = step_id
    b.glob[G.KIND] = int(kind)
    b.glob[G.N_SEATS] = n_seats
    b.glob[G.ACTING_SEAT] = acting_seat
    b.glob[G.ASCENSION] = 10
    b.glob[G.ACT_INDEX] = 0
    b.glob[G.TOTAL_FLOOR] = 7
    b.glob[G.IN_COMBAT] = 0

    ch_id = vocab.id("character", character) if character in vocab["character"].index else 2
    for s in range(n_seats):
        b.add(
            Table.SEATS,
            seat=s,
            character_id=ch_id,
            creature_row=-1,
            private_visible=1,
            alive=1,
            hp=60,
            max_hp=80,
            potion_slots=max(3, n_dominated_potions + 1),
        )

    for idx, rname in enumerate(owned_relics):
        b.add(
            Table.RELICS,
            seat=acting_seat,
            zone=int(ItemZone.OWNED),
            pos=idx,
            relic_id=vocab.id("relic", rname),
        )

    for slot in range(n_dominated_potions):
        pr = b.add(
            Table.POTIONS,
            seat=acting_seat,
            zone=int(ItemZone.OWNED),
            slot=slot,
            potion_id=2 + (slot % 3),
            flags=int(PotionFlag.DISCARDABLE),
        )
        b.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=acting_seat, src_table=int(Table.POTIONS), src_row=pr)

    pos = 0
    if include_gold:
        orow = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.REWARD_ITEM),
            seat=acting_seat,
            pos=pos,
            key_id=vocab.id("enum:RewardType", "Gold"),
            amount=30,
        )
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=acting_seat, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1

    if include_potion:
        pr = b.add(Table.POTIONS, seat=acting_seat, zone=int(ItemZone.OFFER), slot=pos, potion_id=2)
        orow = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.REWARD_ITEM),
            seat=acting_seat,
            pos=pos,
            key_id=vocab.id("enum:RewardType", "Potion"),
            ref_table=int(Table.POTIONS),
            ref_row=pr,
        )
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=acting_seat, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1

    for rname in offer_relics:
        rr = b.add(
            Table.RELICS,
            seat=acting_seat,
            zone=int(ItemZone.OFFER),
            pos=pos,
            relic_id=vocab.id("relic", rname),
        )
        orow = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.REWARD_ITEM),
            seat=acting_seat,
            pos=pos,
            key_id=vocab.id("enum:RewardType", "Relic"),
            flags=relic_option_flags,
            ref_table=int(Table.RELICS),
            ref_row=rr,
        )
        if include_relic_actions:
            b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=acting_seat, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1

    for ctype in card_rewards:
        orow = b.add(
            Table.OPTIONS,
            kind=int(OptionKind.REWARD_ITEM),
            seat=acting_seat,
            pos=pos,
            key_id=vocab.id("enum:RewardType", ctype),
        )
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=acting_seat, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1

    if include_proceed:
        b.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=acting_seat)

    return parse_frame(b.build(hashes=False))


def _action_rows_for_reward_type(frame: Frame, vocab: Vocab, reward_type_name: str) -> list[int]:
    key = vocab.id("enum:RewardType", reward_type_name)
    opts = frame.table(Table.OPTIONS)
    acts = frame.actions
    out: list[int] = []
    for a in range(frame.n_actions):
        if int(acts[a, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION) and int(acts[a, ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
            oi = int(acts[a, ActionCol.SRC_ROW])
            if int(opts[oi, OptionCol.KIND]) == int(OptionKind.REWARD_ITEM) and int(opts[oi, OptionCol.KEY_ID]) == key:
                out.append(a)
    return out


# =========================================================================== 1. v0.114.0 vocab verification


def test_v01140_vocab_resolves_all_six_target_relics_and_reward_types() -> None:
    vdir = _v01140_vocab_dir()
    if vdir is None:
        pytest.skip("v0.114.0 vocab/catalog not present on disk")
    vocab = Vocab.load(vdir / "vocab.json")
    catalog = Catalog.load(vdir / "catalog.json", vocab)

    assert len(REWARD_RELIC_BEFORE_CARD_NAMES) == 6
    relic_ids, card_keys, relic_key = reward_relic_before_card_ids(vocab)
    assert len(relic_ids) == 6
    for name, expected_id in EXPECTED_V01140_RELIC_IDS.items():
        actual = vocab.id("relic", name)
        assert actual == expected_id, f"{name}: expected {expected_id}, got {actual}"
        assert actual in relic_ids
        assert vocab.name("relic", actual) == name
        assert catalog.entry("relic", actual) is not None, f"missing catalog entry for {name}"

    assert card_keys == frozenset({vocab.id("enum:RewardType", "Card"), vocab.id("enum:RewardType", "SpecialCard")})
    assert vocab.name("enum:RewardType", relic_key) == "Relic"
    assert vocab.id("enum:RewardType", "Card") == 3
    assert vocab.id("enum:RewardType", "Relic") == 6
    assert vocab.id("enum:RewardType", "SpecialCard") == 9


# =========================================================================== 2. All 6 target relics + variants


@pytest.mark.parametrize("relic_name", REWARD_RELIC_BEFORE_CARD_NAMES)
def test_each_target_relic_masks_card_reward_and_keeps_relic_legal(reward_vocab: Vocab, relic_name: str) -> None:
    tok = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))
    net = SpireNet(tok.layout, TINY).eval()
    frame = _make_reward_frame(
        reward_vocab,
        offer_relics=(relic_name,),
        card_rewards=("Card",),
        include_gold=True,
        include_potion=True,
        include_proceed=True,
    )
    card_rows = _action_rows_for_reward_type(frame, reward_vocab, "Card")
    relic_rows = _action_rows_for_reward_type(frame, reward_vocab, "Relic")
    assert len(card_rows) == 1 and len(relic_rows) == 1

    cb = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    sample = tok.encode(frame)
    status = cb.observe(frame, sample)

    assert status.banned is True
    assert status.all_banned is False
    assert status.reward_relic_mask is True
    assert cb.active_bans == tuple(card_rows)
    assert cb.reward_relic_bans_applied == tuple(card_rows)
    assert sample.history[-CYCLE_BAN_SLOTS] == card_rows[0] + 1
    assert relic_rows[0] not in cb.active_bans

    # SpireNet masks the Card reward to -inf even when biased +100.0; relic & other rewards remain finite.
    def _bias_card(_m: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        biased = out.clone()
        biased[card_rows[0]] = biased[card_rows[0]] + 100.0
        return biased

    hook = net.act_score.register_forward_hook(_bias_card)
    try:
        with torch.no_grad():
            logits = net(tok.collate([sample]))["logits"][0, :frame.n_actions]
    finally:
        hook.remove()

    assert not torch.isfinite(logits[card_rows[0]])
    for r in range(frame.n_actions):
        if r != card_rows[0]:
            assert torch.isfinite(logits[r])
    assert int(torch.argmax(logits)) != card_rows[0]


def test_special_card_extra_card_black_star_and_multiseat(reward_vocab: Vocab) -> None:
    tok = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))

    # Prayer Wheel (2 Card rewards) + SpecialCard reward + target relic
    f_multi = _make_reward_frame(
        reward_vocab,
        offer_relics=("FRESNEL_LENS",),
        card_rewards=("Card", "Card", "SpecialCard"),
        include_proceed=True,
    )
    all_card_rows = sorted(
        _action_rows_for_reward_type(f_multi, reward_vocab, "Card")
        + _action_rows_for_reward_type(f_multi, reward_vocab, "SpecialCard")
    )
    assert len(all_card_rows) == 3
    cb = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    s_multi = tok.encode(f_multi)
    st = cb.observe(f_multi, s_multi)
    assert st.banned and st.reward_relic_mask
    assert sorted(cb.active_bans) == all_card_rows

    # Black Star: 2 relics (1 target + 1 non-target), then after claiming target only non-target remains
    f_bs1 = _make_reward_frame(reward_vocab, offer_relics=("BURNING_BLOOD", "TOXIC_EGG"), card_rewards=("Card",), step_id=0)
    cb_bs = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    s1 = tok.encode(f_bs1)
    st1 = cb_bs.observe(f_bs1, s1)
    assert st1.reward_relic_mask and cb_bs.active_bans == tuple(_action_rows_for_reward_type(f_bs1, reward_vocab, "Card"))
    relic_rows_1 = _action_rows_for_reward_type(f_bs1, reward_vocab, "Relic")
    cb_bs.record(f_bs1, relic_rows_1[1])

    f_bs2 = _make_reward_frame(
        reward_vocab,
        offer_relics=("BURNING_BLOOD",),
        owned_relics=("TOXIC_EGG",),
        card_rewards=("Card",),
        step_id=1,
    )
    s2 = tok.encode(f_bs2)
    st2 = cb_bs.observe(f_bs2, s2)
    assert not st2.reward_relic_mask and cb_bs.active_bans == ()

    # Multi-seat co-op (acting_seat=2 of 4 seats)
    f_coop = _make_reward_frame(
        reward_vocab,
        offer_relics=("LUCKY_FYSH",),
        card_rewards=("Card",),
        n_seats=4,
        acting_seat=2,
        character="SILENT",
    )
    cb_coop = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    s_coop = tok.encode(f_coop)
    st_coop = cb_coop.observe(f_coop, s_coop)
    assert st_coop.reward_relic_mask and cb_coop.active_bans == tuple(_action_rows_for_reward_type(f_coop, reward_vocab, "Card"))


# =========================================================================== 3. Non-target / claimed / non-REWARD


@pytest.mark.parametrize("non_target", ("BURNING_BLOOD", "AKABEKO"))
def test_non_target_relic_does_not_mask_card_reward(reward_vocab: Vocab, non_target: str) -> None:
    tok = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))
    frame = _make_reward_frame(reward_vocab, offer_relics=(non_target,), card_rewards=("Card",), include_proceed=True)
    cb = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    sample = tok.encode(frame)
    status = cb.observe(frame, sample)
    assert status == CycleStatus()
    assert cb.active_bans == ()
    assert cb.reward_relic_bans_applied == ()


def test_claimed_or_absent_or_already_owned_target_relic_does_not_mask(reward_vocab: Vocab) -> None:
    tok = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))
    # Target relic is OWNED (already claimed), NOT offered in OPTIONS
    frame = _make_reward_frame(
        reward_vocab,
        offer_relics=(),
        owned_relics=REWARD_RELIC_BEFORE_CARD_NAMES,
        card_rewards=("Card",),
        include_proceed=True,
    )
    cb = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    sample = tok.encode(frame)
    status = cb.observe(frame, sample)
    assert status == CycleStatus()
    assert cb.active_bans == ()

    # Locked or already-chosen flag on relic option -> NOT treated as claimable target relic
    f_locked = _make_reward_frame(
        reward_vocab,
        offer_relics=("MOLTEN_EGG",),
        card_rewards=("Card",),
        include_proceed=True,
        relic_option_flags=int(OptionFlag.WAS_CHOSEN),
    )
    cb_l = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    assert cb_l.observe(f_locked, tok.encode(f_locked)) == CycleStatus()

    # Non-REWARD screen (e.g. Kind.SHOP) -> never masked
    f_shop = _make_reward_frame(
        reward_vocab,
        offer_relics=("MOLTEN_EGG",),
        card_rewards=("Card",),
        include_proceed=True,
        kind=Kind.SHOP,
    )
    cb_s = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    assert cb_s.observe(f_shop, tok.encode(f_shop)) == CycleStatus()


# =========================================================================== 4. Safety pass-through & priority


def test_safety_passthrough_when_card_reward_is_only_legal_action(reward_vocab: Vocab) -> None:
    tok = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))
    net = SpireNet(tok.layout, TINY).eval()

    # Edge case 1: Target relic present in OPTIONS + RELICS(OFFER), yet Card reward is the ONLY legal action!
    f_only_card = _make_reward_frame(
        reward_vocab,
        offer_relics=("MOLTEN_EGG",),
        card_rewards=("Card",),
        include_proceed=False,
        include_relic_actions=False,
    )
    assert f_only_card.n_actions == 1
    cb = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    s = tok.encode(f_only_card)
    status = cb.observe(f_only_card, s)
    assert status == CycleStatus()
    assert cb.active_bans == ()
    assert s.history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS
    with torch.no_grad():
        logits = net(tok.collate([s]))["logits"][0, :1]
    assert torch.isfinite(logits[0])

    # Edge case 2: Target relic in OPTIONS without legal action, Card + PROCEED in ACTIONS -> do NOT mask Card
    f_unclaimable = _make_reward_frame(
        reward_vocab,
        offer_relics=("FROZEN_EGG",),
        card_rewards=("Card",),
        include_proceed=True,
        include_relic_actions=False,
    )
    cb2 = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    assert cb2.observe(f_unclaimable, tok.encode(f_unclaimable)) == CycleStatus()
    assert cb2.active_bans == ()

    # Edge case 3: DisallowSkipping (only Relic + Card legal). Normally Card IS masked.
    # If the Relic action is excluded (e.g. cycle-banned in core), Card passes through unmasked!
    f_two = _make_reward_frame(
        reward_vocab,
        offer_relics=("BOOK_OF_FIVE_RINGS",),
        card_rewards=("Card",),
        include_proceed=False,
        include_relic_actions=True,
    )
    assert f_two.n_actions == 2
    relic_row = _action_rows_for_reward_type(f_two, reward_vocab, "Relic")[0]
    card_row = _action_rows_for_reward_type(f_two, reward_vocab, "Card")[0]
    rids, ckeys, rkey = reward_relic_before_card_ids(reward_vocab)
    assert reward_relic_before_card_rows(f_two, rids, ckeys, rkey) == [card_row]
    assert reward_relic_before_card_rows(f_two, rids, ckeys, rkey, excluded=(relic_row,)) == []

    # Edge case 4: Priority over dominated DISCARD_POTION (6 dominated potions must NEVER evict reward relic mask)
    f_pots = _make_reward_frame(
        reward_vocab,
        offer_relics=("MOLTEN_EGG",),
        card_rewards=("Card",),
        include_proceed=True,
        n_dominated_potions=6,
    )
    card_row_p = _action_rows_for_reward_type(f_pots, reward_vocab, "Card")[0]
    relic_row_p = _action_rows_for_reward_type(f_pots, reward_vocab, "Relic")[0]
    cb_p = CycleBan(reward_vocab, mask_dominated_potion_discard=True, mask_reward_relic_before_card=True)
    s_p = tok.encode(f_pots)
    st_p = cb_p.observe(f_pots, s_p)
    assert st_p.banned and st_p.reward_relic_mask and not st_p.all_banned
    assert len(cb_p.active_bans) == CYCLE_BAN_SLOTS
    assert card_row_p in cb_p.active_bans
    assert cb_p.active_bans[0] == card_row_p
    assert relic_row_p not in cb_p.active_bans


# =========================================================================== 5. Default config OFF & config_dict / fork


def test_default_config_off_bit_identical_and_validation(reward_vocab: Vocab) -> None:
    cfg_default = TokenizerConfig()
    assert cfg_default.mask_reward_relic_before_card is False

    with pytest.raises(AssertionError, match="mask_reward_relic_before_card uses the cycle-ban mask"):
        TokenizerConfig(cycle_ban=False, mask_reward_relic_before_card=True)

    # config_dict omits mask_reward_relic_before_card when False, preserves when True
    tc_off = TrainConfig(run_name="off-test", tokenizer=TokenizerConfig(cycle_ban=True))
    d_off = config_dict(tc_off)
    assert "mask_reward_relic_before_card" not in d_off["tokenizer"]
    assert build(TrainConfig, d_off).tokenizer.mask_reward_relic_before_card is False

    tc_on = TrainConfig(
        run_name="on-test",
        tokenizer=TokenizerConfig(cycle_ban=True, mask_reward_relic_before_card=True),
    )
    d_on = config_dict(tc_on)
    assert d_on["tokenizer"]["mask_reward_relic_before_card"] is True
    assert build(TrainConfig, d_on).tokenizer.mask_reward_relic_before_card is True

    # Default CycleBan produces zero masking and bit-identical Sample history
    tok_off = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    frame = _make_reward_frame(reward_vocab, offer_relics=("MOLTEN_EGG",), card_rewards=("Card",), include_proceed=True)
    s_base = tok_off.encode(frame)
    hist_before = s_base.history.copy()
    cb_off = CycleBan(reward_vocab)
    assert cb_off.mask_reward_relic_before_card is False
    st = cb_off.observe(frame, s_base)
    assert st == CycleStatus()
    assert cb_off.active_bans == ()
    assert np.array_equal(s_base.history, hist_before)

    # CycleBan.fork preserves mask_reward_relic_before_card and reward_relic_bans_applied
    cb_on = CycleBan(reward_vocab, mask_reward_relic_before_card=True)
    s_on = tok_off.encode(frame)
    cb_on.observe(frame, s_on)
    relic_row = _action_rows_for_reward_type(frame, reward_vocab, "Relic")[0]
    cb_on.record(frame, relic_row)
    forked = cb_on.fork()
    assert forked.mask_reward_relic_before_card is True
    assert forked.reward_relic_bans_applied == cb_on.reward_relic_bans_applied


# =========================================================================== 6. Training (Actor) & Eval (habit_eval / evalpanel / h5eval)


class _ScriptedRewardRelicHost(Host):
    """Deterministic host emitting Kind.REWARD(target_relic + Card + PROCEED) -> next REWARD -> TERMINAL."""

    reader_threads = False

    def __init__(self, vocab: Vocab, relic_name: str = "MOLTEN_EGG", catalog_hash: int = 0) -> None:
        super().__init__(reset_timeout=5.0, step_timeout=5.0, expected_hashes=None)
        self.vocab = vocab
        self.relic_name = relic_name
        self.catalog_hash = catalog_hash
        self._ep = 0
        self._step = 0
        self._claimed_relic = False
        self._claimed_card = False
        self._cur_frame: Frame | None = None
        self.taken_sequence: list[str] = []

    def _build_state(self) -> Frame:
        if self._claimed_card or self._step >= 3:
            b = FrameBuilder(MsgType.TERMINAL)
            b.episode_id = self._ep
            b.step_id = self._step
            b.flags = int(FrameFlag.TERMINAL)
            b.result = int(Result.WIN)
            b.glob[G.KIND] = int(Kind.TERMINAL)
            b.glob[G.N_SEATS] = 1
            b.glob[G.ACTING_SEAT] = 0
            b.glob[G.TOTAL_FLOOR] = 7
            b.glob[G.TERMINAL_REASON] = int(TerminalReason.WIN)
            b.glob[G.POLICY_DECISIONS] = self._step
            b.add(Table.SEATS, seat=0, character_id=self.vocab.id("character", "IRONCLAD"), hp=60, max_hp=80, alive=1)
            return parse_frame(b.build(hashes=False))
        return _make_reward_frame(
            self.vocab,
            offer_relics=() if self._claimed_relic else (self.relic_name,),
            owned_relics=(self.relic_name,) if self._claimed_relic else (),
            card_rewards=("Card",),
            include_proceed=True,
            episode_id=self._ep,
            step_id=self._step,
        )

    def _emit_frame(self, f: Frame) -> None:
        assert self._sink is not None
        self._sink(self.generation, bytearray(f.payload))

    def _send(self, message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:  # RESET
            self._ep += 1
            self._step = 0
            self._claimed_relic = False
            self._claimed_card = False
            self._cur_frame = self._build_state()
            self._emit_frame(self._cur_frame)
        elif cmd_type == 2:  # STEP
            _, _, _, action_index = struct.unpack_from("<4i", body, 0)
            assert self._cur_frame is not None
            f = self._cur_frame
            act = f.actions[action_index]
            verb = int(act[ActionCol.VERB])
            if verb == int(Verb.PROCEED):
                self.taken_sequence.append("PROCEED")
                self._claimed_card = True
            elif verb == int(Verb.CHOOSE_OPTION) and int(act[ActionCol.SRC_TABLE]) == int(Table.OPTIONS):
                opt = f.table(Table.OPTIONS)[int(act[ActionCol.SRC_ROW])]
                rtype = self.vocab.name("enum:RewardType", int(opt[OptionCol.KEY_ID]))
                self.taken_sequence.append(rtype)
                if rtype == "Relic":
                    self._claimed_relic = True
                elif rtype in ("Card", "SpecialCard"):
                    self._claimed_card = True
            self._step += 1
            self._cur_frame = self._build_state()
            self._emit_frame(self._cur_frame)

    def _recv(self, timeout: float) -> bytes | bytearray:
        raise NotImplementedError

    def close(self) -> None:
        pass


def _make_card_biased_net(tok: Tokenizer, catalog: Catalog) -> SpireNet:
    """Create a TINY SpireNet whose logits strongly prefer Card (+100) over Relic (+50) over PROCEED (0)."""
    torch.manual_seed(7)
    net = SpireNet(tok.layout, TINY, catalog).eval()
    orig_forward = net.forward

    def _biased_forward(batch: Any, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        out = orig_forward(batch, *args, **kwargs)
        logits = out["logits"].clone()
        act_mask = batch["act_mask"]
        for i in range(logits.shape[0]):
            k = int(act_mask[i].sum().item())
            if k == 3:
                # 0=Relic, 1=Card, 2=PROCEED (preserve -inf mask!)
                prefs = torch.tensor([50.0, 100.0, 0.0], device=logits.device, dtype=logits.dtype)
                logits[i, :3] = torch.where(torch.isfinite(logits[i, :3]), prefs, logits[i, :3])
            elif k == 2:
                # 0=Card, 1=PROCEED
                prefs = torch.tensor([100.0, 0.0], device=logits.device, dtype=logits.dtype)
                logits[i, :2] = torch.where(torch.isfinite(logits[i, :2]), prefs, logits[i, :2])
        out = dict(out)
        out["logits"] = logits
        return out

    net.forward = _biased_forward  # type: ignore[method-assign]
    return net


def test_actor_training_path_applies_reward_relic_mask_and_counts_telemetry(reward_vocab: Vocab) -> None:
    catalog = Catalog(make_synthetic_catalog(reward_vocab, seed=1), reward_vocab)
    job = EpisodeJob((reward_vocab.id("character", "IRONCLAD"),), "IRONCLAD", 10, "SEED00000001", "0")
    room_ids = RoomIds.from_vocab(reward_vocab)

    # 1. Default OFF (train mode with RolloutStore): policy picks Card (+100) before Relic (+50); cycle_ban_decisions == 0
    tok_off = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=False))
    net_off = _make_card_biased_net(tok_off, catalog)
    pol_off = TorchPolicy(net_off, tok_off, mode="sample", seed=1, use_graphs=False)
    segs_off: list[Any] = []
    store_off = RolloutStore(segs_off.append, room_ids, config=RolloutConfig(), rewards=RewardConfig())
    host_off = _ScriptedRewardRelicHost(reward_vocab, "MOLTEN_EGG", catalog.hash)
    actor_off = Actor([host_off], pol_off, tok_off, JobList([job]), ActorConfig(mode="train", max_batch=4), store=store_off)
    cnt_off = actor_off.run()
    assert host_off.taken_sequence == ["Card"]
    assert cnt_off.cycle_ban_decisions == 0
    assert len(segs_off) == 1
    assert segs_off[0].samples[0].history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS

    # 2. Enabled ON (train mode with RolloutStore): Card (+100) is masked to -inf while MOLTEN_EGG is unclaimed ->
    #    policy MUST claim Relic first, THEN Card! Stored sample history carries the ban slot & telemetry counts it.
    tok_on = Tokenizer(reward_vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_reward_relic_before_card=True))
    net_on = _make_card_biased_net(tok_on, catalog)
    pol_on = TorchPolicy(net_on, tok_on, mode="sample", seed=1, use_graphs=False)
    segs_on: list[Any] = []
    store_on = RolloutStore(segs_on.append, room_ids, config=RolloutConfig(), rewards=RewardConfig())
    host_on = _ScriptedRewardRelicHost(reward_vocab, "MOLTEN_EGG", catalog.hash)
    actor_on = Actor([host_on], pol_on, tok_on, JobList([job]), ActorConfig(mode="train", max_batch=4), store=store_on)
    cnt_on = actor_on.run()
    assert host_on.taken_sequence == ["Relic", "Card"]
    assert cnt_on.cycle_ban_decisions == 1
    assert len(segs_on) == 1 and len(segs_on[0].samples) == 2
    # Step 0 had Card (action row 1) masked -> ban slot stores action+1 == 2; Step 1 (relic claimed) has all zeros.
    assert segs_on[0].samples[0].history[-CYCLE_BAN_SLOTS] == 2
    assert segs_on[0].samples[1].history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS


def _write_test_checkpoint(
    path: Path,
    vocab_path: Path,
    cat_path: Path,
    vocab: Vocab,
    catalog: Catalog,
    *,
    mask_reward_relic_before_card: bool | None,
) -> None:
    tok_cfg = TokenizerConfig(
        public_history=True,
        cycle_ban=True,
        commit_select=True,
        mask_reward_relic_before_card=bool(mask_reward_relic_before_card),
    )
    tok = Tokenizer(vocab, tok_cfg)
    torch.manual_seed(7)
    net = SpireNet(tok.layout, TINY, catalog).eval()
    tok_dict = dataclasses.asdict(tok_cfg)
    if mask_reward_relic_before_card is None:
        del tok_dict["mask_reward_relic_before_card"]  # legacy checkpoint without the key
    extra = {
        "vocab": str(vocab_path),
        "catalog": str(cat_path),
        "vocab_hash": vocab.hash,
        "catalog_hash": catalog.hash,
        "tokenizer": tok_dict,
        "model_config": model_config_dict(TINY),
        "run": "reward-mask-test",
    }
    sd = net.state_dict()
    torch.save({"model": sd, "ema": sd, "counters": {"version": 1}, "extra": extra}, path)


def test_checkpoint_load_and_habit_eval_cli_override_matrix(
    reward_vocab: Vocab, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog_raw = make_synthetic_catalog(reward_vocab, seed=1)
    catalog = Catalog(catalog_raw, reward_vocab)
    vocab_path = tmp_path / "vocab.json"
    cat_path = tmp_path / "catalog.json"
    vocab_path.write_text(json.dumps(reward_vocab.raw), encoding="utf-8")
    cat_path.write_text(json.dumps(catalog_raw), encoding="utf-8")

    ckpt_legacy = tmp_path / "legacy.pt"
    ckpt_off = tmp_path / "off.pt"
    ckpt_on = tmp_path / "on.pt"
    _write_test_checkpoint(ckpt_legacy, vocab_path, cat_path, reward_vocab, catalog, mask_reward_relic_before_card=None)
    _write_test_checkpoint(ckpt_off, vocab_path, cat_path, reward_vocab, catalog, mask_reward_relic_before_card=False)
    _write_test_checkpoint(ckpt_on, vocab_path, cat_path, reward_vocab, catalog, mask_reward_relic_before_card=True)

    # Checkpoint loading preserves flag and defaults legacy checkpoints to False
    _, tok_l, _, _ = load_policy_net(ckpt_legacy, device="cpu")
    _, tok_f, _, _ = load_policy_net(ckpt_off, device="cpu")
    _, tok_t, _, _ = load_policy_net(ckpt_on, device="cpu")
    assert tok_l.config.mask_reward_relic_before_card is False
    assert tok_f.config.mask_reward_relic_before_card is False
    assert tok_t.config.mask_reward_relic_before_card is True

    # Full habit_eval.main() matrix over (ckpt_flag x cli_override)
    panel = make_panel("reward-mask-p", 1, ["IRONCLAD"], [10], rng_seed=1)
    panel_path = save_panel(panel, tmp_path)
    fake_spec = RealHostSpec(command=("fake",), vocab=vocab_path, catalog=cat_path, env={})

    orig_load = habit_eval.load_policy_net

    def _patched_load(*args: Any, **kwargs: Any) -> tuple[SpireNet, Tokenizer, int, dict[str, Any]]:
        net, tok, ver, extra = orig_load(*args, **kwargs)
        # Re-apply deterministic card-biased logits on top of the loaded checkpoint net
        orig_fwd = net.forward

        def _biased_fwd(batch: Any, *fa: Any, **fkw: Any) -> dict[str, torch.Tensor]:
            out = orig_fwd(batch, *fa, **fkw)
            logits = out["logits"].clone()
            act_mask = batch["act_mask"]
            for i in range(logits.shape[0]):
                k = int(act_mask[i].sum().item())
                if k == 3:
                    prefs = torch.tensor([50.0, 100.0, 0.0], device=logits.device, dtype=logits.dtype)
                    logits[i, :3] = torch.where(torch.isfinite(logits[i, :3]), prefs, logits[i, :3])
                elif k == 2:
                    prefs = torch.tensor([100.0, 0.0], device=logits.device, dtype=logits.dtype)
                    logits[i, :2] = torch.where(torch.isfinite(logits[i, :2]), prefs, logits[i, :2])
            out = dict(out)
            out["logits"] = logits
            return out

        net.forward = _biased_fwd  # type: ignore[method-assign]
        return net, tok, ver, extra

    monkeypatch.setattr(habit_eval, "real_host_spec", lambda _p=None: fake_spec)
    monkeypatch.setattr(habit_eval, "load_policy_net", _patched_load)

    cases = [
        ("off_default", ckpt_off, None, False, False, ["Card"]),
        ("off_override_on", ckpt_off, "on", True, False, ["Relic", "Card"]),
        ("on_default", ckpt_on, None, True, True, ["Relic", "Card"]),
        ("on_override_off", ckpt_on, "off", False, True, ["Card"]),
    ]
    for label, ckpt, cli_val, exp_active, exp_trained, exp_seq in cases:
        hosts_created: list[_ScriptedRewardRelicHost] = []

        def _make_hosts(_sec: Any, n: int, **_kw: Any) -> list[_ScriptedRewardRelicHost]:
            hs = [_ScriptedRewardRelicHost(reward_vocab, "MOLTEN_EGG", catalog.hash) for _ in range(n)]
            hosts_created.extend(hs)
            return hs

        monkeypatch.setattr(habit_eval, "make_hosts", _make_hosts)
        out_dir = tmp_path / f"eval_{label}"
        (out_dir / "host-logs").mkdir(parents=True, exist_ok=True)
        argv = [
            "--checkpoint", str(ckpt),
            "--host-config", str(tmp_path / "dummy.toml"),
            "--panel", str(panel_path),
            "--habit", "baseline",
            "--commit-select", "on",
            "--removal-rule", "off",
            "--envs", "1",
            "--device", "cpu",
            "--no-graphs",
            "--gamelog-games", "0",
            "--out", str(out_dir),
        ]
        if cli_val is not None:
            argv.extend(["--mask-reward-relic-before-card", cli_val])
        rc = habit_eval.main(argv)
        assert rc == 0, label
        assert len(hosts_created) == 1
        assert hosts_created[0].taken_sequence == exp_seq, (label, hosts_created[0].taken_sequence)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["info"]["mask_reward_relic_before_card"] is exp_active, label
        assert summary["info"]["mask_reward_relic_before_card_trained"] is exp_trained, label

    # Also verify evalpanel.main CLI override (--mask-reward-relic-before-card on vs off)
    ep_seen: list[tuple[bool, list[str]]] = []
    orig_eval = evalpanel.evaluate
    ep_out_dir = tmp_path / "ep_results"
    monkeypatch.setattr(evalpanel, "load_policy_net", _patched_load)
    monkeypatch.setattr(
        evalpanel,
        "evaluate",
        lambda *ea, **ekw: orig_eval(*ea, **{**ekw, "out_dir": ep_out_dir}),
    )
    for cli_val, exp_active, exp_seq in (("on", True, ["Relic", "Card"]), ("off", False, ["Card"])):
        hosts_ep: list[_ScriptedRewardRelicHost] = []

        def _fake_hosts_ep(n: int, _cfg: Any, _seed: int) -> list[_ScriptedRewardRelicHost]:
            hs = [_ScriptedRewardRelicHost(reward_vocab, "MOLTEN_EGG", catalog.hash) for _ in range(n)]
            hosts_ep.extend(hs)
            return hs

        monkeypatch.setattr(evalpanel, "_fake_hosts", _fake_hosts_ep)
        rc = evalpanel.main([
            "eval",
            "--panel", str(panel_path),
            "--checkpoint", str(ckpt_off),
            "--envs", "1",
            "--device", "cpu",
            "--tag", f"ep-{cli_val}",
            "--mask-reward-relic-before-card", cli_val,
        ])
        assert rc == 0
        assert hosts_ep[0].taken_sequence == exp_seq
        res_json = json.loads((ep_out_dir / panel.name / f"ep-{cli_val}.json").read_text(encoding="utf-8"))
        assert res_json["policy"]["mask_reward_relic_before_card"] is exp_active
        ep_seen.append((exp_active, hosts_ep[0].taken_sequence))
    assert len(ep_seen) == 2

    # Also verify h5eval.main CLI accepts --mask-reward-relic-before-card on/off and applies override to tok.config
    h5_panel = make_panel("reward-mask-h5", 1, ["IRONCLAD+IRONCLAD+IRONCLAD+IRONCLAD"], [10], rng_seed=2)
    h5_panel_path = save_panel(h5_panel, tmp_path)
    seen_h5_flags: list[bool] = []
    monkeypatch.setattr(h5eval, "load_policy_net", _patched_load)

    def _capture_evaluate(panel_: Any, policy_: Any, tok_: Any, hosts_: Any, **kw: Any) -> Any:
        seen_h5_flags.append(bool(tok_.config.mask_reward_relic_before_card))
        assert kw["policy_info"]["mask_reward_relic_before_card"] is tok_.config.mask_reward_relic_before_card
        raise RuntimeError("stop-after-verify")

    monkeypatch.setattr(h5eval, "evaluate", _capture_evaluate)
    for cli_val, exp_active in (("on", True), ("off", False)):
        with pytest.raises(RuntimeError, match="stop-after-verify"):
            h5eval.main([
                "--checkpoint", str(ckpt_off),
                "--panel", str(h5_panel_path),
                "--modes", "greedy",
                "--envs", "1",
                "--device", "cpu",
                "--out", str(tmp_path / f"h5_{cli_val}"),
                "--mask-reward-relic-before-card", cli_val,
            ])
        assert seen_h5_flags[-1] is exp_active


# =========================================================================== 7. Real v0.114.0 SpireHost frame check


def test_real_v01140_host_reward_screen_encoding() -> None:
    if not V01140_HOST_EXE.is_file() or not (V01140_GAME_DIR / "sts2.dll").is_file():
        pytest.skip("local v0.114.0 SpireHost.exe / game dir not present")
    vocab_dir = V01140_HOST_EXE.parent / "vocab"
    vocab = Vocab.load(vocab_dir / "vocab.json")
    catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
    env = dict(os.environ)
    env["SPIREHOST_GAME_DIR"] = str(V01140_GAME_DIR)
    cfg = HostConfig(
        command=(str(V01140_HOST_EXE), "--serve", "--allow-debug-options", "--hp", "9999"),
        env=env,
        expected_hashes=(vocab.hash, catalog.hash),
        start_timeout=30.0,
        reset_timeout=20.0,
        step_timeout=10.0,
    )
    hp = HostProcess(cfg)
    try:
        rng = np.random.default_rng(42)
        verified_relic_reward = False
        rids, ckeys, rkey = reward_relic_before_card_ids(vocab)
        for ep in range(4):
            f = hp.reset(1000 + ep, (vocab.id("character", "IRONCLAD"),), ascension=0)
            for _ in range(400):
                if f.msg_type != MsgType.OBS:
                    break
                if int(f.gvals[G.KIND]) == int(Kind.REWARD):
                    opts = f.table(Table.OPTIONS)
                    relics = f.table(Table.RELICS)
                    relic_rows = _action_rows_for_reward_type(f, vocab, "Relic")
                    card_rows = _action_rows_for_reward_type(f, vocab, "Card")
                    if relic_rows and card_rows:
                        oi = int(f.actions[relic_rows[0], ActionCol.SRC_ROW])
                        assert int(opts[oi, OptionCol.REF_TABLE]) == int(Table.RELICS)
                        ri = int(opts[oi, OptionCol.REF_ROW])
                        assert int(relics[ri, RelicCol.ZONE]) == int(ItemZone.OFFER)
                        observed_rid = int(relics[ri, RelicCol.RELIC_ID])

                        # If observed relic is treated as target -> masks ONLY the Card reward rows!
                        masked_if_target = reward_relic_before_card_rows(f, frozenset({observed_rid}), ckeys, rkey)
                        assert masked_if_target == card_rows
                        # If observed relic is NOT in target set -> masks nothing!
                        if observed_rid not in rids:
                            assert reward_relic_before_card_rows(f, rids, ckeys, rkey) == []

                        # Claim the relic and confirm it disappears from OPTIONS and mask clears
                        f2 = hp.step(relic_rows[0])
                        if int(f2.gvals[G.KIND]) == int(Kind.REWARD):
                            assert reward_relic_before_card_rows(f2, frozenset({observed_rid}), ckeys, rkey) == []
                        verified_relic_reward = True
                        break
                a_idx = int(rng.integers(0, f.n_actions))
                if int(f.gvals[G.KIND]) == int(Kind.COMBAT):
                    plays = [i for i in range(f.n_actions) if int(f.actions[i, ActionCol.VERB]) == int(Verb.PLAY_CARD)]
                    if plays:
                        a_idx = plays[0]
                elif int(f.gvals[G.KIND]) == int(Kind.MAP):
                    nodes = f.table(Table.MAP_NODES)
                    elites = [
                        i for i in range(f.n_actions)
                        if int(f.actions[i, ActionCol.VERB]) == int(Verb.TRAVEL)
                        and vocab.name("enum:MapPointType", int(nodes[int(f.actions[i, ActionCol.SRC_ROW]), MapNodeCol.POINT_TYPE])) == "Elite"
                    ]
                    if elites:
                        a_idx = elites[0]
                f = hp.step(a_idx)
            if verified_relic_reward:
                break
        assert verified_relic_reward, "failed to reach a real Kind.REWARD frame with RelicReward + CardReward"
    finally:
        hp.close()
