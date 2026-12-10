"""Unit tests for Batch 0 + Batch 1 core fixes:
1. Calc3 ResetFlag bits 14..23 in schema.py + checkpoint_extra persistence in train.py.
2. train.py ActorConfig pile_cap_exclude_exhaust forwarding.
3. cycle.py strictly-dominated action masks:
   - TINY_MAILBOX removed from REST potion-discard exemption
   - PETRIFIED_TOAD gated on (not in_combat and owned >= slots)
   - BELT_BUCKLE gated on in_combat
   - DELICATE_FROND gated on not in_combat
   - Per-row ENTROPIC_BREW masking (lone EntropicBrew masked, other potions unmasked; 2x EntropicBrew unmasked)
   - BOWLER_HAT / DRAGON_FRUIT mask RewardType.Gold (unless player owns ECTOPLASM)
   - GnarledHammer (SHARP) / Kifuda (ADROIT) mask early CONFIRM_SELECTION when SEL_COUNT < SEL_MAX
   - CycleBan.fork() invariants preserved
"""
from __future__ import annotations

import inspect
import os
from pathlib import Path

import pytest

from spire.cycle import CycleBan, entropic_brew_potion_id
from spire.proto import parse_frame
from spire.schema import (
    ActionCol,
    CardSelectSub,
    G,
    ItemZone,
    Kind,
    OptionKind,
    RESET_FLAGS_CALC3_ALL,
    ResetFlag,
    Table,
    Verb,
    Zone,
    reset_flags_for,
)
from spire.synth import FrameBuilder
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.train import ActorSection, TrainConfig, actor_main, checkpoint_extra
from spire.vocab import Vocab, make_synthetic_vocab


def _load_real_or_synth_vocab() -> Vocab:
    env_dir = os.environ.get("SPIREHOST_VOCAB_DIR")
    cands = ([Path(env_dir) / "vocab.json"] if env_dir else []) + [
        Path(__file__).resolve().parents[2] / "host" / "vocab" / "vocab.json",
    ]
    for p in cands:
        if p.exists():
            return Vocab.load(p)
    return Vocab(make_synthetic_vocab())


def _make_potion_frame(
    vocab: Vocab,
    *,
    kind: Kind,
    slots: int,
    pot_ids: list[int],
    owned_relic_names: list[str] = (),
    drinkable_indices: set[int] = frozenset(),
) -> object:
    b = FrameBuilder()
    b.episode_id, b.step_id = 1, 1
    b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.ACTING_SEAT] = int(kind), 1, 0
    b.glob[G.IN_COMBAT] = 1 if kind == Kind.COMBAT else 0
    b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=60, max_hp=80, potion_slots=slots)
    ridx = vocab["relic"].index
    for n in owned_relic_names:
        if n in ridx:
            b.add(Table.RELICS, zone=int(ItemZone.OWNED), seat=0, relic_id=ridx[n])
    b.add(Table.ACTIONS, verb=int(Verb.END_TURN if kind == Kind.COMBAT else Verb.PROCEED), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
    for pos, pid in enumerate(pot_ids):
        pr = b.add(Table.POTIONS, zone=int(ItemZone.OWNED), seat=0, slot=pos, potion_id=pid)
        if pos in drinkable_indices:
            b.add(Table.ACTIONS, verb=int(Verb.USE_POTION), seat=0, src_table=int(Table.POTIONS), src_row=pr, tgt_row=-1)
        b.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=0, src_table=int(Table.POTIONS), src_row=pr, tgt_row=-1)
    return parse_frame(b.build(hashes=True))


def test_calc3_reset_flags_and_train_extra() -> None:
    assert int(RESET_FLAGS_CALC3_ALL) == (0x3FF << 14) == 16760832
    f_no_c3 = reset_flags_for(
        True, calc=True, map_in_combat=True, known_draw_positions=True, structured_obs=True, public_inputs_v2=True
    )
    assert f_no_c3 == 15131
    f_c3 = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
    )
    assert f_c3 == 16775963

    # checkpoint_extra persists actor_reset_flags (with HIDDEN stripped)
    v = _load_real_or_synth_vocab()
    cfg = TrainConfig(run_name="test-calc3", actor=ActorSection(reset_flags=16775963 | int(ResetFlag.HIDDEN)))
    extra = checkpoint_extra(cfg, v, None)
    assert extra["actor_reset_flags"] == 16775963

    # train.py actor_main passes pile_cap_exclude_exhaust to ActorConfig
    src = inspect.getsource(actor_main)
    assert "pile_cap_exclude_exhaust=a.pile_cap_exclude_exhaust" in src


def test_potion_discard_relic_exemptions_and_entropic_per_row() -> None:
    vocab = _load_real_or_synth_vocab()
    ridx = vocab["relic"].index
    pidx = vocab["potion"].index
    if "TINY_MAILBOX" not in ridx or "PETRIFIED_TOAD" not in ridx or "BELT_BUCKLE" not in ridx:
        pytest.skip("requires real v0.114.0 vocab")
    ent_id = entropic_brew_potion_id(vocab)
    other_id = next(i for name, i in pidx.items() if i > 1 and i != ent_id)
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, mask_dominated_potion_discard=True), native=True)

    # 1. TINY_MAILBOX at REST (full or non-full) -> MUST mask DISCARD_POTION!
    for slots in (2, 3):
        f = _make_potion_frame(vocab, kind=Kind.REST, slots=slots, pot_ids=[other_id, other_id], owned_relic_names=["TINY_MAILBOX"])
        cb = CycleBan(vocab, mask_dominated_potion_discard=True)
        cb.observe(f, tok.encode(f))
        assert len(cb.active_bans) == 2

    # 2. PETRIFIED_TOAD: masked when owned < slots or in COMBAT; unmasked ONLY when owned >= slots and non-combat
    f_toad_empty = _make_potion_frame(vocab, kind=Kind.REST, slots=3, pot_ids=[other_id], owned_relic_names=["PETRIFIED_TOAD"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_toad_empty, tok.encode(f_toad_empty))
    assert len(cb.active_bans) == 1

    f_toad_full_rest = _make_potion_frame(vocab, kind=Kind.REST, slots=2, pot_ids=[other_id, other_id], owned_relic_names=["PETRIFIED_TOAD"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_toad_full_rest, tok.encode(f_toad_full_rest))
    assert cb.active_bans == ()

    f_toad_empty_combat = _make_potion_frame(vocab, kind=Kind.COMBAT, slots=3, pot_ids=[other_id], owned_relic_names=["PETRIFIED_TOAD"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_toad_empty_combat, tok.encode(f_toad_empty_combat))
    assert len(cb.active_bans) == 1

    # 3. BELT_BUCKLE: masked at REST/MAP, unmasked ONLY in COMBAT
    f_bb_rest = _make_potion_frame(vocab, kind=Kind.REST, slots=2, pot_ids=[other_id], owned_relic_names=["BELT_BUCKLE"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_bb_rest, tok.encode(f_bb_rest))
    assert len(cb.active_bans) == 1

    f_bb_combat = _make_potion_frame(vocab, kind=Kind.COMBAT, slots=2, pot_ids=[other_id], owned_relic_names=["BELT_BUCKLE"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_bb_combat, tok.encode(f_bb_combat))
    assert cb.active_bans == ()

    # 4. DELICATE_FROND: masked in COMBAT (empty slot), unmasked at REST
    f_df_combat = _make_potion_frame(vocab, kind=Kind.COMBAT, slots=3, pot_ids=[other_id], owned_relic_names=["DELICATE_FROND"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_df_combat, tok.encode(f_df_combat))
    assert len(cb.active_bans) == 1

    f_df_rest = _make_potion_frame(vocab, kind=Kind.REST, slots=3, pot_ids=[other_id], owned_relic_names=["DELICATE_FROND"])
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_df_rest, tok.encode(f_df_rest))
    assert cb.active_bans == ()

    # 5. ENTROPIC_BREW per-row: [Other, EntropicBrew] masks ONLY EntropicBrew discard, leaves Other legal!
    f_ent1 = _make_potion_frame(vocab, kind=Kind.REST, slots=3, pot_ids=[other_id, ent_id], drinkable_indices={1})
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb.observe(f_ent1, tok.encode(f_ent1))
    assert len(cb.active_bans) == 1
    banned_row = cb.active_bans[0]
    assert int(f_ent1.actions[banned_row, ActionCol.SRC_ROW]) == 1
    # Two EntropicBrews: neither masked
    f_ent2 = _make_potion_frame(vocab, kind=Kind.REST, slots=3, pot_ids=[ent_id, ent_id], drinkable_indices={0, 1})
    cb2 = CycleBan(vocab, mask_dominated_potion_discard=True)
    cb2.observe(f_ent2, tok.encode(f_ent2))
    assert cb2.active_bans == ()

    # fork() invariant check
    cb_fork = CycleBan(vocab, commit_select=True, mask_dominated_potion_discard=True, mask_reward_relic_before_card=True)
    cb_fork2 = cb_fork.fork()
    assert set(vars(cb_fork2)) == set(vars(cb_fork))


def test_bowler_hat_gold_mask_and_ectoplasm_exemption() -> None:
    vocab = _load_real_or_synth_vocab()
    ridx = vocab["relic"].index
    kidx = vocab["enum:RewardType"].index
    if "BOWLER_HAT" not in ridx or "Gold" not in kidx or "Relic" not in kidx:
        pytest.skip("requires real v0.114.0 vocab")
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, mask_reward_relic_before_card=True), native=True)

    def _rew_frame(offer_relic: str, owned_ectoplasm: bool = False) -> object:
        b = FrameBuilder()
        b.episode_id, b.step_id = 1, 1
        b.glob[G.KIND], b.glob[G.N_SEATS], b.glob[G.ACTING_SEAT] = int(Kind.REWARD), 1, 0
        b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=60, max_hp=80, potion_slots=3)
        rr = b.add(Table.RELICS, zone=int(ItemZone.OFFER), seat=0, relic_id=ridx[offer_relic])
        if owned_ectoplasm:
            b.add(Table.RELICS, zone=int(ItemZone.OWNED), seat=0, relic_id=ridx["ECTOPLASM"])
        o0 = b.add(Table.OPTIONS, kind=int(OptionKind.REWARD_ITEM), key_id=kidx["Gold"])
        o1 = b.add(Table.OPTIONS, kind=int(OptionKind.REWARD_ITEM), key_id=kidx["Relic"], ref_table=int(Table.RELICS), ref_row=rr)
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o0, tgt_row=-1)
        b.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o1, tgt_row=-1)
        return parse_frame(b.build(hashes=True))

    for rname in ("BOWLER_HAT", "DRAGON_FRUIT"):
        f = _rew_frame(rname, owned_ectoplasm=False)
        cb = CycleBan(vocab, mask_reward_relic_before_card=True)
        cb.observe(f, tok.encode(f))
        assert cb.active_bans == (0,)

        f_ecto = _rew_frame(rname, owned_ectoplasm=True)
        cb2 = CycleBan(vocab, mask_reward_relic_before_card=True)
        cb2.observe(f_ecto, tok.encode(f_ecto))
        assert cb2.active_bans == ()


def test_gnarled_hammer_kifuda_early_confirm_masked() -> None:
    vocab = _load_real_or_synth_vocab()
    if "enchantment" not in vocab.categories or "SHARP" not in vocab["enchantment"].index:
        pytest.skip("requires real v0.114.0 vocab")
    sharp_id = vocab["enchantment"].index["SHARP"]
    tok = Tokenizer(vocab, TokenizerConfig(cycle_ban=True, commit_select=True), native=True)

    def _enchant_frame(sel_count: int, sel_max: int) -> object:
        b = FrameBuilder()
        b.episode_id, b.step_id = 1, 1
        b.glob[G.KIND], b.glob[G.KIND_SUB], b.glob[G.N_SEATS], b.glob[G.ACTING_SEAT] = (
            int(Kind.CARD_SELECT), int(CardSelectSub.DECK_ENCHANT), 1, 0
        )
        b.glob[G.SEL_MIN], b.glob[G.SEL_MAX], b.glob[G.SEL_COUNT] = 1, sel_max, sel_count
        b.add(Table.SEATS, seat=0, character_id=2, creature_row=0, private_visible=1, alive=1, hp=60, max_hp=80, potion_slots=3)
        c0 = b.add(Table.CARDS, zone=int(Zone.CHOICE), seat=0, card_id=2, count=1)
        b.add(Table.CARDS, zone=int(Zone.PREVIEW), seat=0, card_id=2, count=1, enchant_id=sharp_id, link_row=c0)
        b.add(Table.ACTIONS, verb=int(Verb.SELECT_CARD), seat=0, src_table=int(Table.CARDS), src_row=c0, tgt_row=-1)
        b.add(Table.ACTIONS, verb=int(Verb.CONFIRM_SELECTION), seat=0, src_table=-1, src_row=-1, tgt_row=-1)
        return parse_frame(b.build(hashes=True))

    f_early = _enchant_frame(sel_count=1, sel_max=3)
    cb = CycleBan(vocab, commit_select=True)
    cb.observe(f_early, tok.encode(f_early))
    assert cb.active_bans == (1,)

    f_full = _enchant_frame(sel_count=3, sel_max=3)
    cb2 = CycleBan(vocab, commit_select=True)
    cb2.observe(f_full, tok.encode(f_full))
    assert cb2.active_bans == ()
