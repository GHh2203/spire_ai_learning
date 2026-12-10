"""Module 2 (§10b) verification suite: PlanLibrary, PlanAdvisor, annealing, Actor pivot truncation, Learner & Train."""
from __future__ import annotations

import ast
import copy
import json
import struct
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeJob, EpisodeSampler, JobList, PolicyOut, TorchPolicy
from spire.host import Host
from spire.ipc import decode_segment, pack_segment
from spire.learner import Learner, PPOConfig
from spire.metrics import ActionStats, EpisodeRecord, JsonlWriter, MetricsWriter, read_jsonl
from spire.model import ModelConfig, SpireNet
from spire.plans import (
    MAX_PLAN_SLOTS,
    PLAN_ASC_MASK,
    PLAN_ID_SHIFT,
    PlanAdvisor,
    PlanConfig,
    PlanLibrary,
    PlannedEpisodeRecord,
    PlanStats,
    merge_plan_reports,
    pack_plan_cond,
    plan_teach_scale,
    unpack_plan_cond,
    unpack_plan_ids,
)
from spire.proto import Frame, parse_frame
from spire.rewards import RewardConfig, RoomIds
from spire.rollout import EpisodeMeta, GAEConfig, RolloutConfig, RolloutStore, Segment, SegmentEnd, build_batch
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    FrameFlag,
    G,
    Kind,
    MsgType,
    OptionCol,
    OptionKind,
    Result,
    SeatCol,
    Table,
    TerminalReason,
    Verb,
    Zone,
)
from spire.synth import FrameBuilder
from spire.tokenize import EncodedBatch, Sample, Tokenizer, TokenizerConfig
from spire.train import Aggregator, TrainConfig, build, check_plans, config_dict
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

PY = Path(__file__).resolve().parents[1]
CONFIGS = PY / "configs"
LIVE_VOCAB_DIRS = (
    PY.parent / "host" / "vocab",
)
TINY = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16)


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


# =========================================================================== 1. Bit-packing & Annealing


def test_plan_cond_bit_packing() -> None:
    assert PLAN_ASC_MASK == 0xFF and PLAN_ID_SHIFT == 8 and MAX_PLAN_SLOTS == 15
    for asc in range(21):
        assert pack_plan_cond(asc, 0) == asc
        assert unpack_plan_cond(asc) == (asc, 0)
        for pid in range(MAX_PLAN_SLOTS + 1):
            packed = pack_plan_cond(asc, pid)
            assert 0 <= packed <= np.iinfo(np.int16).max
            assert unpack_plan_cond(int(np.int16(packed))) == (asc, pid)
    arr = np.asarray([pack_plan_cond(10, p) for p in range(6)], dtype=np.int16)
    assert unpack_plan_ids(arr).tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(AssertionError):
        pack_plan_cond(10, -1)
    with pytest.raises(AssertionError):
        pack_plan_cond(10, MAX_PLAN_SLOTS + 1)


def test_plan_teach_scale_linear_annealing() -> None:
    assert plan_teach_scale(PlanConfig(), 0) == 0.0
    assert plan_teach_scale(PlanConfig(file="p.json", teach_bonus=0.0), 0) == 0.0
    # Constant when fade == 0
    cfg_const = PlanConfig(file="p.json", teach_bonus=0.12, teach_fade_updates=0, teach_start_update=50)
    assert plan_teach_scale(cfg_const, 0) == pytest.approx(0.12)
    assert plan_teach_scale(cfg_const, 1000) == pytest.approx(0.12)
    # Linear decay from start_update over fade_updates, clamped at 0.0
    cfg_fade = PlanConfig(file="p.json", teach_bonus=0.20, teach_fade_updates=100, teach_start_update=50)
    assert plan_teach_scale(cfg_fade, 0) == pytest.approx(0.20)
    assert plan_teach_scale(cfg_fade, 50) == pytest.approx(0.20)
    assert plan_teach_scale(cfg_fade, 75) == pytest.approx(0.15)
    assert plan_teach_scale(cfg_fade, 100) == pytest.approx(0.10)
    assert plan_teach_scale(cfg_fade, 150) == pytest.approx(0.0)
    assert plan_teach_scale(cfg_fade, 999) == pytest.approx(0.0)


# =========================================================================== 2. Live v0.114.0 PlanLibrary & AST mandate


def test_plan_library_live_v01140_fool_and_silent() -> None:
    vdir = _live_vocab_dir()
    if vdir is None:
        pytest.skip("live v0.114.0 vocab/catalog not present on disk")
    vocab = Vocab.load(vdir / "vocab.json")
    catalog = Catalog.load(vdir / "catalog.json", vocab)
    card_entries = vocab["card"].entries

    fool_lib = PlanLibrary.load(CONFIGS / "fool_plans_v01140.json", vocab, catalog)
    assert fool_lib.character == "FOOL" and fool_lib.k == 3
    assert [p.id for p in fool_lib.plans] == [1, 2, 3]
    assert [p.name for p in fool_lib.plans] == ["arrow", "melody", "sadness"]
    fool_sets = {p.name: {card_entries[cid] for cid in p.card_ids} for p in fool_lib.plans}
    assert len(fool_sets["arrow"]) >= 30
    assert {"TWIN_SHOT", "QUIVER", "RECALL", "HONING", "SERRATED_ARROWS", "EXPLOSIVE_ARROWS", "UPROOT"} <= fool_sets["arrow"]
    assert len(fool_sets["melody"]) >= 20
    assert {"WAH_BLAST", "CHO_LIMBS", "KI_REST", "SONG_PATH"} <= fool_sets["melody"]
    assert len(fool_sets["sadness"]) >= 10
    assert {"OPTIMISM", "SORROWFUL_STRIKE", "ECSTASY", "ANGUISH"} <= fool_sets["sadness"]

    silent_lib = PlanLibrary.load(CONFIGS / "silent_plans_v01140.json", vocab, catalog)
    assert silent_lib.character == "SILENT" and silent_lib.k == 3
    assert [p.id for p in silent_lib.plans] == [1, 2, 3]
    assert [p.name for p in silent_lib.plans] == ["poison", "shiv", "sly"]
    silent_sets = {p.name: {card_entries[cid] for cid in p.card_ids} for p in silent_lib.plans}
    assert len(silent_sets["poison"]) >= 10
    assert {"NOXIOUS_FUMES", "DEADLY_POISON", "ACCELERANT", "BOUNCING_FLASK"} <= silent_sets["poison"]
    assert len(silent_sets["shiv"]) >= 10
    assert {"BLADE_DANCE", "ACCURACY", "CLOAK_AND_DAGGER", "KNIFE_TRAP"} <= silent_sets["shiv"]
    assert len(silent_sets["sly"]) >= 15
    assert {"TACTICIAN", "REFLEX", "ACROBATICS", "CALCULATED_GAMBLE"} <= silent_sets["sly"]


def test_plan_library_validation_errors(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    from spire.mechanics import draftable_card_pools
    ch_id = vocab.id("character", "SILENT")
    pool = [int(x) for x in draftable_card_pools(vocab, catalog)[ch_id].tolist()]
    card_names = [vocab["card"].entries[i] for i in pool[:10]]
    base = {
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "p1", "weight": 1.0, "mechanic_groups": [], "include_cards": card_names[:4]},
            {"id": 2, "name": "p2", "weight": 0.5, "mechanic_groups": [], "include_cards": card_names[4:8]},
        ],
    }
    lib = PlanLibrary.from_dict(base, vocab, catalog)
    assert lib.k == 2 and lib.plan_name(0) == "free" and lib.plan_name(1) == "p1"

    # Non-contiguous ids
    bad_ids = copy.deepcopy(base)
    bad_ids["plans"][1]["id"] = 3
    with pytest.raises(ValueError, match="contiguous"):
        PlanLibrary.from_dict(bad_ids, vocab, catalog)

    # Fewer than 3 cards
    too_few = copy.deepcopy(base)
    too_few["plans"][0]["include_cards"] = card_names[:2]
    with pytest.raises(ValueError, match="minimum 3"):
        PlanLibrary.from_dict(too_few, vocab, catalog)

    # Unknown mechanic group
    bad_grp = copy.deepcopy(base)
    bad_grp["plans"][0]["mechanic_groups"] = ["nonexistent_group_xyz"]
    with pytest.raises(ValueError, match="unknown mechanic group"):
        PlanLibrary.from_dict(bad_grp, vocab, catalog)

    # Unknown card
    bad_card = copy.deepcopy(base)
    bad_card["plans"][0]["include_cards"] = [*card_names[:3], "NOT_A_REAL_CARD"]
    with pytest.raises(ValueError, match="unknown card"):
        PlanLibrary.from_dict(bad_card, vocab, catalog)


def test_zero_hardcoded_card_or_family_names_in_plan_training_code() -> None:
    """Strictly verify zero hardcoded SILENT or FOOL card/mechanic/family literals inside spire/ plan modules."""
    forbidden = {
        # SILENT cards & families
        "ACCURACY", "TACTICIAN", "REFLEX", "BLADE_DANCE", "NOXIOUS_FUMES", "DEADLY_POISON",
        "PHANTOM_BLADES", "KNIFE_TRAP", "CALCULATED_GAMBLE", "ACROBATICS", "BUBBLE_BUBBLE",
        "CORROSIVE_WAVE", "POISONED_STAB", "BOUNCING_FLASK", "ENVENOM", "CLOAK_AND_DAGGER",
        "INFINITE_BLADES", "ACCELERANT", "CONCOCT", "HAZE", "MIRAGE", "OUTBREAK", "SNAKEBITE",
        "shiv", "sly", "slypay", "poison", "no_poison",
        # FOOL cards & families
        "TWIN_SHOT", "HEAVY_SHOT", "TRICK_SHOT", "QUIVER", "RECALL", "UPROOT", "HONING",
        "SERRATED_ARROWS", "EXPLOSIVE_ARROWS", "WAH_BLAST", "CHO_LIMBS", "OPTIMISM",
        "arrow", "melody", "sadness", "impal", "dislodge",
    }
    for rel in ("plans.py", "cycle.py", "actor.py", "learner.py", "train.py", "habit_eval.py"):
        path = PY / "spire" / rel
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        literals = {
            node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        hits = literals & forbidden
        assert not hits, f"{rel} contains forbidden hardcoded card/family literal(s): {sorted(hits)}"


# =========================================================================== 3. PlanAdvisor unit tests


def _mk_card_reward(
    vocab: Vocab,
    offer_cids: list[int],
    *,
    character: str = "SILENT",
    floor: int = 6,
    step_id: int = 2,
    episode_id: int = 1,
    deck_count: int = 12,
    include_skip: bool = True,
    include_potion_discard: bool = False,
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
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", character), hp=60, max_hp=70, alive=1,
           deck_count=deck_count, private_visible=1)
    for idx, cid in enumerate(offer_cids):
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=idx, count=1, card_id=cid, upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow)
    if include_skip:
        skip_key = vocab.id("card_reward_alt", "SKIP")
        orow = fb.add(Table.OPTIONS, kind=int(OptionKind.CARD_REWARD_ALT), seat=0, pos=0, key_id=skip_key)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    if include_potion_discard:
        prow = fb.add(Table.POTIONS, seat=0, zone=1, slot=0, potion_id=2)
        fb.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=0, src_table=int(Table.POTIONS), src_row=prow)
    return parse_frame(fb.build(hashes=False))


def _mk_shop(vocab: Vocab, shop_cids: list[int], *, character: str = "SILENT", deck_count: int = 12) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 4
    fb.glob[G.KIND] = int(Kind.SHOP)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 7
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", character), hp=60, max_hp=70, alive=1,
           deck_count=deck_count, private_visible=1)
    for idx, cid in enumerate(shop_cids):
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=idx, count=1, card_id=cid, upgrade_level=0)
        orow = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=idx,
                      key_id=vocab.id("shop_section", "CHARACTER_CARD"), ref_table=int(Table.CARDS), ref_row=crow)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    o_rel = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=len(shop_cids),
                   key_id=vocab.id("shop_section", "RELIC"))
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_rel)
    fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _mk_combat(vocab: Vocab, *, character: str = "SILENT", floor: int = 1, step_id: int = 0, episode_id: int = 1) -> Frame:
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = episode_id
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
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", character), hp=60, max_hp=70, alive=1,
           deck_count=12, private_visible=1)
    fb.add(Table.CREATURES, kind=int(CreatureKind.PLAYER), seat=0, pos=0, model_id=0, hp=60, max_hp=70, alive=1)
    fb.add(Table.CREATURES, kind=int(CreatureKind.ENEMY), seat=-1, pos=0, model_id=2, hp=30, max_hp=30, alive=1, hittable=1)
    fb.add(Table.ACTIONS, verb=int(Verb.END_TURN), seat=0, src_table=-1, src_row=-1)
    crow = fb.add(Table.CARDS, zone=int(Zone.HAND), seat=0, pos=0, count=1, card_id=3, upgrade_level=0)
    fb.add(Table.ACTIONS, verb=int(Verb.PLAY_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow, tgt_row=1)
    return parse_frame(fb.build(hashes=False))


def _mk_terminal(vocab: Vocab, *, character: str = "SILENT", win: bool = True, floor: int = 12,
                 step_id: int = 5, episode_id: int = 1) -> Frame:
    fb = FrameBuilder(MsgType.TERMINAL)
    fb.episode_id = episode_id
    fb.step_id = step_id
    fb.flags = int(FrameFlag.TERMINAL)
    fb.result = int(Result.WIN if win else Result.LOSS)
    fb.glob[G.KIND] = int(Kind.TERMINAL)
    fb.glob[G.TERMINAL_REASON] = int(TerminalReason.WIN if win else TerminalReason.DEATH)
    fb.glob[G.POLICY_DECISIONS] = step_id
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = floor
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", character),
           hp=50 if win else 0, max_hp=70, alive=1 if win else 0, deck_count=14, private_visible=1)
    return parse_frame(fb.build(hashes=False))


def _synth_plan_lib(vocab: Vocab, catalog: Catalog) -> tuple[PlanLibrary, list[int], list[int], int]:
    from spire.mechanics import draftable_card_pools
    ch_id = vocab.id("character", "SILENT")
    pool = [int(x) for x in draftable_card_pools(vocab, catalog)[ch_id].tolist()]
    assert len(pool) >= 12
    p1_ids, p2_ids, off_id = pool[0:4], pool[4:8], pool[8]
    ce = vocab["card"].entries
    lib = PlanLibrary.from_dict({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1_ids]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2_ids]},
        ],
    }, vocab, catalog)
    return lib, p1_ids, p2_ids, off_id


def test_plan_advisor_card_reward_shop_and_deck_cap(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    adv = PlanAdvisor(lib, vocab, teach_shop=False, deck_cap=25)

    # CARD_REWARD: locate rows by verb/card_id (FrameBuilder canonicalises row order!)
    f = _mk_card_reward(vocab, [p1[0], off], deck_count=15, include_skip=True, include_potion_discard=True)
    acts, cards = f.actions, f.table(Table.CARDS)
    row_p1 = next(r for r in range(f.n_actions) if int(acts[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                  and int(cards[acts[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == p1[0])
    row_off = next(r for r in range(f.n_actions) if int(acts[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                   and int(cards[acts[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == off)
    row_skip = next(r for r in range(f.n_actions) if int(acts[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION))
    row_pot = next(r for r in range(f.n_actions) if int(acts[r, ActionCol.VERB]) == int(Verb.DISCARD_POTION))

    assert adv.judge(f, (), row_p1, 0) == 0  # free plan never taught
    assert adv.judge(f, (), row_p1, 1) == 1  # picked plan-1 card
    assert adv.judge(f, (), row_off, 1) == -1  # picked off-plan card
    assert adv.judge(f, (), row_skip, 1) == -1  # skipped while plan-1 card offered
    assert adv.judge(f, (), row_pot, 1) == 0  # potion discard is never judged
    assert adv.judge(f, (row_p1,), row_off, 1) == 0  # plan card banned -> no plan card available
    assert adv.judge(f, (), row_p1, 2) == 0  # neither card is in plan 2 -> 0

    # Deck cap yields
    f_cap = _mk_card_reward(vocab, [p1[0], off], deck_count=25, include_skip=True)
    acts_c, cards_c = f_cap.actions, f_cap.table(Table.CARDS)
    rc_p1 = next(r for r in range(f_cap.n_actions) if int(acts_c[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                 and int(cards_c[acts_c[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == p1[0])
    rc_off = next(r for r in range(f_cap.n_actions) if int(acts_c[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                  and int(cards_c[acts_c[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == off)
    assert adv.judge(f_cap, (), rc_p1, 1) == 0
    assert adv.judge(f_cap, (), rc_off, 1) == 0

    # Only plan cards offered (no off-plan and no skip) -> no choice between plan vs non-plan -> 0
    f_only = _mk_card_reward(vocab, [p1[0], p1[1]], deck_count=15, include_skip=False)
    assert adv.judge(f_only, (), 0, 1) == 0

    # Wrong character -> 0
    f_other_char = _mk_card_reward(vocab, [p1[0], off], character="IRONCLAD", deck_count=15)
    assert adv.judge(f_other_char, (), 0, 1) == 0

    # SHOP teaching off vs on
    f_shop = _mk_shop(vocab, [p1[0], off], deck_count=15)
    sa, sc, so = f_shop.actions, f_shop.table(Table.CARDS), f_shop.table(Table.OPTIONS)
    sr_p1 = next(r for r in range(f_shop.n_actions) if int(sa[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION)
                 and int(so[sa[r, ActionCol.SRC_ROW], OptionCol.REF_TABLE]) == int(Table.CARDS)
                 and int(sc[so[sa[r, ActionCol.SRC_ROW], OptionCol.REF_ROW], CardCol.CARD_ID]) == p1[0])
    sr_off = next(r for r in range(f_shop.n_actions) if int(sa[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION)
                  and int(so[sa[r, ActionCol.SRC_ROW], OptionCol.REF_TABLE]) == int(Table.CARDS)
                  and int(sc[so[sa[r, ActionCol.SRC_ROW], OptionCol.REF_ROW], CardCol.CARD_ID]) == off)
    sr_rel = next(r for r in range(f_shop.n_actions) if int(sa[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION)
                  and int(so[sa[r, ActionCol.SRC_ROW], OptionCol.KEY_ID]) == vocab.id("shop_section", "RELIC"))
    sr_proc = next(r for r in range(f_shop.n_actions) if int(sa[r, ActionCol.VERB]) == int(Verb.PROCEED))
    assert adv.judge(f_shop, (), sr_p1, 1) == 0  # teach_shop=False
    adv_shop = PlanAdvisor(lib, vocab, teach_shop=True, deck_cap=25)
    assert adv_shop.judge(f_shop, (), sr_p1, 1) == 1
    assert adv_shop.judge(f_shop, (), sr_off, 1) == -1
    assert adv_shop.judge(f_shop, (), sr_rel, 1) == 0  # RELIC buy is not penalized
    assert adv_shop.judge(f_shop, (), sr_proc, 1) == -1  # PROCEED while plan card offered


# =========================================================================== 4. Actor + RolloutStore + Learner E2E


class _ScriptedPlanHost(Host):
    """In-process deterministic host emitting combat -> CARD_REWARD (floor 6) -> combat -> CARD_REWARD (floor 10) -> TERMINAL."""

    reader_threads = False

    def __init__(self, vocab: Vocab, offer_cids: list[int], *, n_episodes: int = 8) -> None:
        super().__init__(reset_timeout=5.0, step_timeout=5.0, expected_hashes=None)
        self.vocab = vocab
        self.offer_cids = offer_cids
        self.n_episodes = n_episodes
        self._ep = 0
        self._step = 0
        self._seq: list[Frame] = []
        self.sent_actions: list[tuple[int, int, int]] = []

    def _emit(self, f: Frame) -> None:
        assert self._sink is not None
        self._sink(self.generation, bytearray(f.payload))

    def _send(self, message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:  # RESET
            self._ep += 1
            self._step = 0
            ep = self._ep
            self._seq = [
                _mk_combat(self.vocab, floor=1, step_id=0, episode_id=ep),
                _mk_combat(self.vocab, floor=3, step_id=1, episode_id=ep),
                _mk_card_reward(self.vocab, self.offer_cids, floor=6, step_id=2, episode_id=ep, include_skip=True),
                _mk_combat(self.vocab, floor=7, step_id=3, episode_id=ep),
                _mk_card_reward(self.vocab, self.offer_cids, floor=10, step_id=4, episode_id=ep, include_skip=True),
                _mk_terminal(self.vocab, win=(ep % 2 == 1), floor=12, step_id=5, episode_id=ep),
            ]
            self._emit(self._seq[0])
        elif cmd_type == 2:  # STEP
            _, _, step_id, action = struct.unpack_from("<4i", body, 0)
            self.sent_actions.append((self._ep, step_id, action))
            self._step += 1
            self._emit(self._seq[self._step])

    def _recv(self, timeout: float) -> bytes | bytearray:
        raise NotImplementedError

    def close(self) -> None:
        pass


class _PlanValuePolicy:
    """Deterministic policy whose V(s, plan) = 0.10 + 0.25 * plan_id (read straight from cond[:, 0])."""

    needs_samples = True

    def __init__(self, *, action_pick: int = 0) -> None:
        self.version = 0
        self.action_pick = action_pick

    def _eval(self, cond0: np.ndarray, n_actions: np.ndarray) -> PolicyOut:
        n = len(cond0)
        pids = unpack_plan_ids(cond0)
        values = (0.10 + 0.25 * pids).astype(np.float32)
        actions = np.minimum(np.full(n, self.action_pick, np.int64), np.maximum(n_actions - 1, 0))
        logp = -np.log(np.maximum(n_actions, 1).astype(np.float32))
        ent = np.log(np.maximum(n_actions, 1).astype(np.float32))
        return PolicyOut(actions, logp, values, ent, beh_temp=np.ones(n, np.float32))

    def launch(self, samples: Sequence[Sample], n_actions: np.ndarray, **_: Any) -> PolicyOut:
        cond0 = np.fromiter((int(s.cond[0]) for s in samples), np.int32, len(samples))
        return self._eval(cond0, n_actions)

    def launch_encoded(self, enc: EncodedBatch, lo: int, hi: int, n_actions: np.ndarray, **_: Any) -> PolicyOut:
        return self._eval(enc.cond[lo:hi, 0], n_actions)

    def done(self, handle: PolicyOut) -> bool:
        return True

    def finish(self, handle: PolicyOut) -> PolicyOut:
        return handle

    def refresh(self) -> bool:
        return False


def test_actor_plan_stamping_unbiased_pivot_truncation_and_learner(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    plan_file = tmp_path / "silent_synth_plans.json"
    ce = vocab["card"].entries
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2]},
        ],
    }), encoding="utf-8")

    # Offer row 0 = p1[0] (plan 1), row 1 = p2[0] (plan 2), row 2 = off, row 3 = SKIP
    offer_cids = [p1[0], p2[0], off]
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))

    # 1. Forced-pivot run (p_pivot=1.0, pivot_floor_min=6, pivot_floor_max=6) to assert exact boundary math
    segs_piv: list[Segment] = []
    recs_piv: list[EpisodeRecord] = []
    store_piv = RolloutStore(
        segs_piv.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=True, beh_temp=True,
    )
    pcfg_piv = PlanConfig(
        file=str(plan_file), p_free=0.35, p_pivot=1.0, pivot_floor_min=6, pivot_floor_max=6,
        pivot_from_free=True, teach_bonus=0.10, teach_fade_updates=10, teach_start_update=2, seed=7,
    )
    # Find which canonical action row in the CARD_REWARD frame corresponds to p1[0]
    probe_cr = _mk_card_reward(vocab, offer_cids, floor=6, step_id=2, episode_id=1, include_skip=True)
    p1_action_row = next(
        r for r in range(probe_cr.n_actions)
        if int(probe_cr.actions[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
        and int(probe_cr.table(Table.CARDS)[probe_cr.actions[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == p1[0]
    )

    jobs = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"00000000000{i}") for i in range(6)]
    host = _ScriptedPlanHost(vocab, offer_cids, n_episodes=6)
    pol = _PlanValuePolicy(action_pick=p1_action_row)  # on CARD_REWARD picks p1[0]: +1 for plan 1, -1 for plan 2
    actor = Actor(
        [host], pol, tok, JobList(jobs), ActorConfig(mode="train", max_batch=4),
        store=store_piv, on_episode=recs_piv.append, catalog=catalog,
        plans=pcfg_piv, plan_library=lib, plan_seed=42,
    )
    actor.run()

    assert len(recs_piv) == 6
    assert all(isinstance(r, PlannedEpisodeRecord) for r in recs_piv)
    # Every game ran exactly 5 decisions (no double-counting of the pivot CARD_REWARD frame)
    assert all(r.decisions == 5 for r in recs_piv)
    assert all(r.pivoted for r in recs_piv)
    assert all(r.plan_final in (1, 2) and r.plan_final != r.plan_init for r in recs_piv)
    # Each game produced 2 segments: pre-pivot (2 steps, TRUNCATED) + post-pivot (3 steps, TERMINAL)
    assert len(segs_piv) == 12
    for ep_idx in range(6):
        s_pre, s_post = segs_piv[2 * ep_idx], segs_piv[2 * ep_idx + 1]
        rec = recs_piv[ep_idx]
        assert isinstance(rec, PlannedEpisodeRecord)
        old_p, new_p = rec.plan_init, rec.plan_final
        assert len(s_pre) == 2 and s_pre.end == SegmentEnd.TRUNCATED
        assert len(s_post) == 3 and s_post.end == SegmentEnd.TERMINAL
        assert s_pre.meta.episode_uid != s_post.meta.episode_uid
        # Pre-pivot cond[:, 0] carries old_p, bootstrap carries exact V(s_pivot, old_p) and sample_old!
        assert [unpack_plan_cond(int(s.cond[0])) for s in s_pre.samples] == [(10, old_p)] * 2
        assert s_pre.bootstrap_value == pytest.approx(0.10 + 0.25 * old_p, abs=1e-6)
        assert s_pre.bootstrap_sample is not None
        assert unpack_plan_cond(int(s_pre.bootstrap_sample.cond[0])) == (10, old_p)
        # Post-pivot cond[:, 0] carries new_p on ALL 3 steps (including step 0 = the pivot CARD_REWARD!)
        assert [unpack_plan_cond(int(s.cond[0])) for s in s_post.samples] == [(10, new_p)] * 3
        # Step 0 and step 2 of post-pivot are CARD_REWARDs: taught under new_p!
        assert s_post.advice_rule is not None and s_post.advice_sign is not None
        expected_rule = new_p - 1  # 0 habit rules -> offset 0
        expected_sign = 1 if new_p == 1 else -1  # policy always picks row 0 = p1[0]
        assert s_post.advice_rule.tolist() == [expected_rule, -1, expected_rule]
        assert s_post.advice_sign.tolist() == [expected_sign, 0, expected_sign]
        # IPC round-trip preserves cond[:, 0], bootstrap_sample.cond[0], advice_rule, advice_sign
        dec_pre = decode_segment(pack_segment(s_pre))
        assert unpack_plan_cond(int(dec_pre.bootstrap_sample.cond[0])) == (10, old_p)
        dec_post = decode_segment(pack_segment(s_post))
        assert unpack_plan_ids(dec_post.samples.cond[:, 0]).tolist() == [new_p] * 3
        assert dec_post.advice_rule.tolist() == [expected_rule, -1, expected_rule]

    rep = actor.take_report()
    assert "plans" in rep
    assert rep["plans"]["plan_pivots"] == 6
    assert sum(rep["plans"]["plan_steps"].values()) == 30
    assert sum(rep["plans"]["plan_wins"].values()) == 3
    assert sum(rep["plans"]["plan_losses"].values()) == 3
    assert sum(rep["plans"]["plan_teach_judged"].values()) == 12  # 2 CARD_REWARDs x 6 games

    # 2. Mixed stochastic run (p_free=0.35, p_pivot=0.5) confirms both pivoted & non-pivoted and free & planned
    segs_mix: list[Segment] = []
    recs_mix: list[EpisodeRecord] = []
    store_mix = RolloutStore(
        segs_mix.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=True, beh_temp=True,
    )
    pcfg_mix = PlanConfig(
        file=str(plan_file), p_free=0.35, p_pivot=0.5, pivot_floor_min=4, pivot_floor_max=10,
        pivot_from_free=True, teach_bonus=0.10, teach_fade_updates=10, teach_start_update=2, seed=9,
    )
    jobs_mix = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"100000000{i:03d}") for i in range(40)]
    Actor(
        [_ScriptedPlanHost(vocab, offer_cids, n_episodes=40)], pol, tok, JobList(jobs_mix),
        ActorConfig(mode="train", max_batch=8), store=store_mix, on_episode=recs_mix.append,
        catalog=catalog, plans=pcfg_mix, plan_library=lib, plan_seed=123,
    ).run()
    assert len(recs_mix) == 40
    inits = {r.plan_init for r in recs_mix}  # type: ignore[attr-defined]
    pivs = [r.pivoted for r in recs_mix]  # type: ignore[attr-defined]
    assert {0, 1, 2} <= inits
    assert any(pivs) and not all(pivs)
    assert any(r.plan_init == 0 and r.pivoted and r.plan_final > 0 for r in recs_mix)  # type: ignore[attr-defined]

    # 3. Learner verification: exact annealed plan bonus on advantages ONLY, returns bit-identical, plan metrics exact!
    torch.manual_seed(0)
    net_a = SpireNet(tok.layout, TINY, catalog)
    net_b = copy.deepcopy(net_a)
    gae_cfg = GAEConfig(gamma=0.999, lam=0.95, macro_micro=True, stitch_segments=True)

    # Learner A: teach_bonus = 0.20, start_update = 1, fade_updates = 4 (u=0 -> 0.20, u=1 -> 0.20, u=2 -> 0.15, u=5 -> 0.0)
    pcfg_lr = PlanConfig(file=str(plan_file), teach_bonus=0.20, teach_fade_updates=4, teach_start_update=1)
    ppo_teach = PPOConfig(epochs=1, minibatch=128, micro_batch=64, lr=1e-4, bf16=False, adv_norm=False,
                          gae=gae_cfg, plans=pcfg_lr)
    ppo_notaught = PPOConfig(epochs=1, minibatch=128, micro_batch=64, lr=1e-4, bf16=False, adv_norm=False,
                             gae=gae_cfg, plans=PlanConfig(file=str(plan_file), teach_bonus=0.0))
    lr_t = Learner(net_a, tok, ppo_teach, device="cpu", fast=False)
    lr_0 = Learner(net_b, tok, ppo_notaught, device="cpu", fast=False)

    # Verify _policy_advantages shifts ONLY judged plan steps by exact +-plan_bonus, returns untouched!
    rb = build_batch(segs_piv, gae_cfg, 0)
    adv_raw = lr_0._policy_advantages(rb, plan_bonus=0.0)
    adv_shifted = lr_t._policy_advantages(rb, plan_bonus=0.20)
    diff = adv_shifted - adv_raw
    judged_mask = rb.advice_rule >= 0
    assert judged_mask.any()
    assert np.allclose(diff[~judged_mask], 0.0, atol=1e-7)
    assert np.allclose(diff[judged_mask], np.where(rb.advice_sign[judged_mask] > 0, 0.20, -0.20), atol=1e-6)

    # Run Learner.update at updates 0, 1, 2, 5 and verify annealing + plan_v_mean / spread metrics!
    m0 = lr_t.update(segs_piv)
    assert m0["plan_teach_bonus_cur"] == pytest.approx(0.20)
    assert "plan_v_mean" in m0 and "plan_v_spread" in m0 and "plan_teach" in m0
    # Verify exact V(s, plan) means recovered from cond[:, 0]!
    for pid_str, v_mean in m0["plan_v_mean"].items():
        assert v_mean == pytest.approx(0.10 + 0.25 * int(pid_str), abs=1e-5)
    assert m0["plan_v_spread"] > 0.20
    # Returns in Learner with teaching == returns without teaching (bit-identical!)
    m_base = lr_0.update(segs_piv)
    assert m0["return_mean"] == pytest.approx(m_base["return_mean"], abs=1e-7)

    # Advance update counter and verify linear annealing via prepare() + update_prepared()
    segs_v1 = [copy.copy(s) for s in segs_piv]
    m1 = lr_t.update(segs_v1)  # update=1 -> still 0.20
    assert m1["plan_teach_bonus_cur"] == pytest.approx(0.20)
    prep2 = lr_t.prepare(segs_v1, lr_t.version)  # update=2 -> 0.15
    assert prep2.plan_teach_bonus == pytest.approx(0.15)
    m2 = lr_t.update_prepared(prep2)
    assert m2["plan_teach_bonus_cur"] == pytest.approx(0.15)

    # Verify compatibility with an existing habit rule (offset shift & no index-out-of-bounds!)
    ppo_combo = PPOConfig(epochs=1, minibatch=128, micro_batch=64, lr=1e-4, bf16=False, adv_norm=False,
                          gae=gae_cfg, advice=(("sly_discard", 0.05),), plans=pcfg_lr)
    lr_combo = Learner(SpireNet(tok.layout, TINY, catalog), tok, ppo_combo, device="cpu", fast=False)
    segs_combo = []
    for s in segs_piv:
        sc = copy.copy(s)
        ar = s.advice_rule.copy()
        sc.advice_rule = np.where(ar >= 0, ar + 1, ar).astype(np.int8)  # offset by 1 habit rule
        segs_combo.append(sc)
    # Also mark one non-plan step as judged by habit rule 0
    segs_combo[0].advice_rule[0] = 0
    segs_combo[0].advice_sign[0] = 1
    mc = lr_combo.update(segs_combo)
    assert mc["plan_teach_bonus_cur"] == pytest.approx(0.20)
    assert mc["advice"]["sly_discard"]["judged"] == 1
    assert sum(v["judged"] for v in mc["plan_teach"].values()) == 12


# =========================================================================== 5. Config, check_plans & Aggregator


def test_train_config_check_plans_and_aggregator(synth_vc: tuple[Vocab, Catalog], tmp_path: Path) -> None:
    vocab, catalog = synth_vc
    _, p1, p2, _ = _synth_plan_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "plans.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2]},
        ],
    }), encoding="utf-8")

    # Default OFF omits plans / plan_slots / migrate_plan from config_dict and PPOConfig.to_dict
    off = build(TrainConfig, {"run_name": "off", "run_root": str(tmp_path)})
    d_off = config_dict(off)
    assert "plans" not in d_off["ppo"]
    assert "plan_slots" not in d_off["model"]
    assert "migrate_plan" not in d_off
    assert "plans" not in PPOConfig().to_dict()
    assert check_plans(off) is None

    # keep_bootstrap_sample=False is refused
    bad_boot = build(TrainConfig, {
        "run_name": "bad-boot", "run_root": str(tmp_path),
        "rollout": {"keep_bootstrap_sample": False},
        "ppo": {"plans": {"file": str(plan_file)}},
    })
    with pytest.raises(AssertionError, match="keep_bootstrap_sample"):
        check_plans(bad_boot, vocab, catalog)

    # plan_slots < K is refused
    bad_slots = build(TrainConfig, {
        "run_name": "bad-slots", "run_root": str(tmp_path),
        "ppo": {"plans": {"file": str(plan_file)}},
    })
    with pytest.raises(AssertionError, match="plan_slots"):
        check_plans(bad_slots, vocab, catalog)

    # plan_slots >= K passes check_plans and round-trips through config_dict + ModelSection.config()
    good_cfg = build(TrainConfig, {
        "run_name": "good-plans", "run_root": str(tmp_path),
        "model": {"override": {"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "d_id": 8, "d_cond": 8,
                               "d_static": 16}, "plan_slots": 2},
        "ppo": {"plans": {"file": str(plan_file), "teach_bonus": 0.1}},
    })
    lib_checked = check_plans(good_cfg, vocab, catalog)
    assert lib_checked is not None and lib_checked.k == 2
    assert good_cfg.model.config().plan_slots == 2
    d_good = config_dict(good_cfg)
    assert d_good["model"]["plan_slots"] == 2 and d_good["ppo"]["plans"]["teach_bonus"] == 0.1

    # End-to-end Learner.load(..., migrate_plan=True) from a plan_slots=0 checkpoint into plan_slots=2
    tok = Tokenizer(vocab)
    torch.manual_seed(0)
    net0 = SpireNet(tok.layout, TINY, catalog)
    lr0 = Learner(net0, tok, PPOConfig(epochs=1, minibatch=32, micro_batch=16, bf16=False), device="cpu", fast=False)
    # Run one tiny dummy update so AdamW optimizer state is populated before saving
    f_c = _mk_combat(vocab)
    s_c = tok.encode(f_c)
    seg0 = Segment(
        meta=EpisodeMeta(0, 0, (vocab.id("character", "SILENT"),), 10),
        start=0, samples=[s_c, s_c], actions=np.array([0, 0], np.int64),
        logp=np.array([-0.7, -0.7], np.float32), values=np.array([0.1, 0.1], np.float32),
        kinds=np.array([int(Kind.COMBAT), int(Kind.COMBAT)], np.int8), n_legal=np.array([2, 2], np.int16),
        policy_version=np.array([0, 0], np.int64), end=SegmentEnd.TERMINAL,
        rewards=np.array([0.0, 1.0], np.float32), combat_id=np.array([0, 0], np.int32),
        win=np.array([1.0, 1.0], np.float32), win_mask=np.array([True, True], bool),
        floors_left=np.array([1.0, 0.0], np.float32), hp_post=np.array([0.8, 0.8], np.float32),
        hp_mask=np.array([True, True], bool),
    )
    lr0.update([seg0])
    ckpt_path = tmp_path / "pre_plan.pt"
    lr0.save(ckpt_path)

    mcfg_p = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=2)
    net_p = SpireNet(tok.layout, mcfg_p, catalog)
    ppo_p = PPOConfig(epochs=1, minibatch=32, micro_batch=16, bf16=False,
                      plans=PlanConfig(file=str(plan_file), teach_bonus=0.0))
    lr_p = Learner(net_p, tok, ppo_p, device="cpu", fast=False)
    lr_p.load(ckpt_path, migrate_plan=True)
    assert lr_p.updates == 1 and lr_p.version == 1
    assert torch.equal(lr_p.model.plan_cond_emb.weight, torch.zeros_like(lr_p.model.plan_cond_emb.weight))

    # Aggregator folds actor plan reports and PlannedEpisodeRecord into metrics.jsonl & episodes.jsonl
    cfg_on = build(TrainConfig, {
        "run_name": "agg-plan", "run_root": str(tmp_path),
        "ppo": {"plans": {"file": str(plan_file), "teach_bonus": 0.1}},
    })
    mw = MetricsWriter(tmp_path / "metrics.jsonl")
    ew = JsonlWriter(tmp_path / "episodes.jsonl")
    errw = JsonlWriter(tmp_path / "errors.jsonl")
    agg = Aggregator(cfg_on, mw, ew, errw, {})
    ep_rec = PlannedEpisodeRecord(lineup="SILENT", ascension=10, result="win", floor=50, decisions=120,
                                  plan_init=0, plan_final=1, pivoted=True)
    agg.handle("episode", 0, ep_rec.as_dict())
    agg.handle("actor", 0, {
        "seconds": 5.0, "decisions": 120, "stage_ns": {"encode": 1000},
        "counters": {"card_offer_reopens": 0, "cycle_ban_decisions": 0, "cycle_ban_all_banned": 0,
                     "cycle_ban_capacity_hits": 0, "combat_steps": 80, "combat_nonargmax": 10,
                     "noncombat_steps": 40, "noncombat_nonargmax": 5},
        "host": {}, "rollout": {"wins": 1, "losses": 0, "host_truncated": 0, "steps_released": 120},
        "actions": ActionStats().take(),
        "actor_latency_ms": [1.0, 2.0], "host_latency_ms": [1.0, 2.0], "infer_ms": [1.0, 2.0],
        "batch_mean": 4.0, "batch_max": 8, "version": 0, "envs_alive": 1, "envs": 1, "throttled_s": 0.0,
        "plans": {
            "plan_names": {"0": "free", "1": "alpha", "2": "beta"},
            "plan_steps": {"0": 40, "1": 80, "2": 0},
            "plan_wins": {"0": 0, "1": 1, "2": 0},
            "plan_losses": {"0": 0, "1": 0, "2": 0},
            "plan_pivots": 1,
            "plan_teach_judged": {"1": 6, "2": 0},
            "plan_teach_followed": {"1": 5, "2": 0},
        },
    })
    agg.emit_train(5.0)
    mw.close(); ew.close(); errw.close()

    eps = list(read_jsonl(tmp_path / "episodes.jsonl"))
    assert len(eps) == 1 and eps[0]["plan_init"] == 0 and eps[0]["plan_final"] == 1 and eps[0]["pivoted"] is True
    ms = [r for r in read_jsonl(tmp_path / "metrics.jsonl") if r["kind"] == "train"]
    assert len(ms) == 1 and "plans" in ms[0]
    pblock = ms[0]["plans"]
    assert pblock["plan_pivots"] == 1
    assert pblock["plan_steps"]["1"] == 80
    assert pblock["plan_win_rate"]["1"] == pytest.approx(1.0)
    assert pblock["plan_teach_follow_rate"]["1"] == pytest.approx(5 / 6, abs=1e-4)


# =========================================================================== 6. §14 Plan Commit, 10x Plan LR & Follow-Gated Hold


def test_plan_commit_exact_logp_with_combat_temp_and_actor_stats(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """commit_eps=0.8 mixes b=(1-eps)q + eps U_F with exact t_keep/t_add accounting, zero first_minibatch_kl
    even with combat_temperature=0.8 + exploration_by_kind, and reports base policy follow rate separately."""
    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "commit_plans.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2]},
        ],
    }), encoding="utf-8")

    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=2)
    torch.manual_seed(11)
    net = SpireNet(tok.layout, mcfg, catalog)
    expl = ((int(Kind.CARD_REWARD), 0.025), (int(Kind.COMBAT), 0.01))
    pol = TorchPolicy(
        net, tok, mode="sample", temperature=1.0, use_graphs=False, seed=77,
        exploration_by_kind=expl, combat_temperature=0.8,
    )

    offer_cids = [p1[0], p2[0], off]
    segs: list[Segment] = []
    store = RolloutStore(
        segs.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=True, taste=True, beh_temp=True,
    )
    pcfg = PlanConfig(
        file=str(plan_file), p_free=0.2, p_pivot=0.3, pivot_floor_min=6, pivot_floor_max=6,
        teach_bonus=0.5, teach_hold_until_follow=0.8, teach_fade_updates=10,
        commit_eps=0.8, plan_lr_mult=10.0, deck_cap=26, seed=13,
    )
    jobs = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"200000000{i:03d}") for i in range(40)]
    actor = Actor(
        [_ScriptedPlanHost(vocab, offer_cids, n_episodes=40)], pol, tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=8), store=store, catalog=catalog,
        plans=pcfg, plan_library=lib, plan_seed=99,
    )
    actor.run()
    rep = actor.take_report()
    p_rep = rep["plans"]
    assert sum(p_rep["plan_commit_steps"].values()) > 20
    # Acted follow rate is strongly pushed above 0.8 by commit_eps=0.8, while base policy prob stays near ~1/4.
    merged = merge_plan_reports([rep], {})
    assert merged["plan_teach_follow_rate"]["1"] > 0.70
    assert 0.05 < merged["plan_policy_prob_mean"]["1"] < 0.60

    # IPC round-trip preserves t_keep / t_add, and Learner sees exact 0.0 first_minibatch_kl!
    dec_segs = [decode_segment(pack_segment(s)) for s in segs]
    assert any((s.t_keep < 1.0).any() for s in dec_segs)
    gae_cfg = GAEConfig(gamma=0.999, lam=0.95, macro_micro=True, stitch_segments=True)
    ppo = PPOConfig(
        epochs=1, minibatch=512, micro_batch=128, lr=1e-4, bf16=False,
        exploration_by_kind=expl, combat_temperature=0.8, gae=gae_cfg, plans=pcfg,
    )
    learner = Learner(copy.deepcopy(net), tok, ppo, device="cpu", fast=False, plan_k=2)
    m = learner.update(dec_segs)
    assert m["first_minibatch_kl"] < 1e-8, f"expected exact log b(a) accounting, got KL={m['first_minibatch_kl']}"
    assert m["plan_commit_steps"] > 20
    assert m["plan_lr"] == pytest.approx(1e-3)
    assert m["plan_teach_bonus_cur"] == pytest.approx(0.5)
    assert m["plan_teach_released_at"] is None


def test_plan_lr_mult_repartition_and_step_ratio(synth_vc: tuple[Vocab, Catalog], tmp_path: Path) -> None:
    """plan_lr_mult=10 gives plan embeddings 10x step size and repartitions 2-group <-> 3-group checkpoints seamlessly."""
    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "lr_plans.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2]},
        ],
    }), encoding="utf-8")

    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=2)
    torch.manual_seed(5)
    net_base = SpireNet(tok.layout, mcfg, catalog)
    pol = _PlanValuePolicy(action_pick=0)
    segs: list[Segment] = []
    store = RolloutStore(
        segs.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=True, beh_temp=True,
    )
    jobs = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"300000000{i:03d}") for i in range(12)]
    Actor(
        [_ScriptedPlanHost(vocab, [p1[0], p2[0], off], n_episodes=12)], pol, tok, JobList(jobs),
        ActorConfig(mode="train", max_batch=8), store=store, catalog=catalog,
        plans=PlanConfig(file=str(plan_file), p_free=0.2, p_pivot=0.0, teach_bonus=0.25),
        plan_library=lib, plan_seed=5,
    ).run()

    gae_cfg = GAEConfig(gamma=0.999, lam=0.95, macro_micro=True, stitch_segments=True)
    ppo_1x = PPOConfig(
        epochs=1, minibatch=512, micro_batch=128, lr=1e-4, bf16=False, kl_lr_target=0.01,
        gae=gae_cfg, plans=PlanConfig(file=str(plan_file), teach_bonus=0.25, plan_lr_mult=1.0),
    )
    ppo_10x = PPOConfig(
        epochs=1, minibatch=512, micro_batch=128, lr=1e-4, bf16=False, kl_lr_target=0.01,
        gae=gae_cfg, plans=PlanConfig(file=str(plan_file), teach_bonus=0.25, plan_lr_mult=10.0),
    )
    lr1 = Learner(copy.deepcopy(net_base), tok, ppo_1x, device="cpu", fast=False, plan_k=2)
    lr10 = Learner(copy.deepcopy(net_base), tok, ppo_10x, device="cpu", fast=False, plan_k=2)
    assert len(lr1.opt.param_groups) == 2
    assert len(lr10.opt.param_groups) == 3 and lr10.opt.param_groups[2].get("plan") is True
    assert lr10.opt.param_groups[2]["lr_mult"] == pytest.approx(10.0)

    lr1.update(segs)
    lr10.update(segs)
    # On Adam step 1 from zero-init, plan_post_emb moves ~10x further with plan_lr_mult=10 vs 1x!
    d1 = lr1.model.plan_post_emb.weight.detach().abs().max().item()
    d10 = lr10.model.plan_post_emb.weight.detach().abs().max().item()
    assert d1 > 0.0 and d10 / d1 == pytest.approx(10.0, rel=0.15)

    # Save 2-group checkpoint (like live S35v3-silent-plan3/ckpt/latest.pt) and resume into 3-group 10x learner!
    ckpt_2g = tmp_path / "ckpt_2g.pt"
    lr1.save(ckpt_2g)
    old_moments = {
        nm: {k: v.clone() for k, v in lr1.opt.state[p].items()}
        for nm, p in lr1.model.named_parameters() if p in lr1.opt.state
    }
    lr_resumed = Learner(copy.deepcopy(net_base), tok, ppo_10x, device="cpu", fast=False, plan_k=2)
    lr_resumed.load(ckpt_2g, allow_config_change=True)
    assert len(lr_resumed.opt.param_groups) == 3
    assert lr_resumed.opt.param_groups[2].get("plan") is True
    assert lr_resumed.opt.param_groups[2]["lr_mult"] == pytest.approx(10.0)
    # Every single parameter (trunk AND plan) kept bit-identical AdamW moments!
    for nm, p in lr_resumed.model.named_parameters():
        if nm in old_moments:
            st = lr_resumed.opt.state[p]
            assert torch.equal(st["exp_avg"], old_moments[nm]["exp_avg"]), f"{nm} exp_avg mismatch"
            assert torch.equal(st["exp_avg_sq"], old_moments[nm]["exp_avg_sq"]), f"{nm} exp_avg_sq mismatch"
            assert torch.equal(st["step"], old_moments[nm]["step"]), f"{nm} step mismatch"

    # Also verify 3-group -> 2-group repartition back!
    ckpt_3g = tmp_path / "ckpt_3g.pt"
    lr_resumed.save(ckpt_3g)
    lr_back = Learner(copy.deepcopy(net_base), tok, ppo_1x, device="cpu", fast=False, plan_k=2)
    lr_back.load(ckpt_3g, allow_config_change=True)
    assert len(lr_back.opt.param_groups) == 2
    for nm, p in lr_back.model.named_parameters():
        if nm in old_moments:
            assert torch.equal(lr_back.opt.state[p]["exp_avg"], old_moments[nm]["exp_avg"])


def test_plan_teach_hold_until_follow_deconvolution_and_latch(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """Under commit_eps=0.8, hold gate deconvolves true base-policy follow rate (refuses release when acted=0.86
    but policy=0.30), latches release once ALL plans >= 0.80, fades linearly after release, and round-trips ckpt."""
    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "hold_plans.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [
            {"id": 1, "name": "alpha", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            {"id": 2, "name": "beta", "weight": 1.0, "mechanic_groups": [], "include_cards": [ce[c] for c in p2]},
        ],
    }), encoding="utf-8")

    tok = Tokenizer(vocab)
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=2)
    torch.manual_seed(3)
    net = SpireNet(tok.layout, mcfg, catalog)
    pcfg = PlanConfig(
        file=str(plan_file), teach_bonus=0.50, teach_fade_updates=4,
        teach_hold_until_follow=0.80, teach_follow_window=20, teach_follow_min_judged=20,
        commit_eps=0.80, plan_lr_mult=10.0,
    )
    ppo = PPOConfig(
        epochs=1, minibatch=128, micro_batch=64, lr=1e-4, bf16=False,
        gae=GAEConfig(gamma=0.999, lam=0.95), plans=pcfg,
    )
    learner = Learner(net, tok, ppo, device="cpu", fast=False, plan_k=2)

    f_cr = _mk_card_reward(vocab, [p1[0], p2[0], off], deck_count=12)
    s_cr = tok.encode(f_cr)

    def _mk_seg(rule_id: int, n_plus: int, n_minus: int, tk: float = 0.2, ver: int = 0) -> Segment:
        n = n_plus + n_minus
        signs = np.array([1] * n_plus + [-1] * n_minus, np.int8)
        t_keep = np.full(n, tk, np.float32)
        t_add = np.where(signs > 0, np.float32(1.0 - tk), np.float32(0.0)).astype(np.float32)
        # Stamp cond0 with plan_id = rule_id + 1
        s_copy = copy.deepcopy(s_cr)
        s_copy.cond = s_copy.cond.copy()
        s_copy.cond[0] = pack_plan_cond(int(s_copy.cond[0]), rule_id + 1)
        return Segment(
            meta=EpisodeMeta(rule_id, rule_id, (vocab.id("character", "SILENT"),), 10),
            start=0, samples=[s_copy] * n, actions=np.zeros(n, np.int64),
            logp=np.full(n, -0.5, np.float32), values=np.full(n, 0.5, np.float32),
            kinds=np.full(n, int(Kind.CARD_REWARD), np.int8), n_legal=np.full(n, 4, np.int16),
            policy_version=np.full(n, ver, np.int64), end=SegmentEnd.TERMINAL,
            rewards=np.zeros(n, np.float32), combat_id=np.full(n, -1, np.int32),
            win=np.ones(n, np.float32), win_mask=np.ones(n, bool),
            floors_left=np.ones(n, np.float32), hp_post=np.zeros(n, np.float32),
            hp_mask=np.zeros(n, bool),
            advice_rule=np.full(n, rule_id, np.int8), advice_sign=signs,
            t_keep=t_keep, t_add=t_add, beh_temp=np.ones(n, np.float32),
        )

    # Batch 0: plan 1 acted=96/100 (deconv policy=0.80), plan 2 acted=86/100 (deconv policy=0.30)!
    # Even though BOTH acted rates are >= 0.86, plan 2's deconvolved policy follow is 0.30 -> MUST HOLD!
    m0 = learner.update([_mk_seg(0, 96, 4, tk=0.2, ver=0), _mk_seg(1, 86, 14, tk=0.2, ver=0)])
    assert m0["plan_teach_bonus_cur"] == pytest.approx(0.50)
    assert m0["plan_follow_ema"]["1"] == pytest.approx(0.80, abs=0.01)
    assert m0["plan_follow_ema"]["2"] == pytest.approx(0.30, abs=0.01)
    assert m0["plan_teach_released_at"] is None

    # Batch 1..5: plan 2 rises to acted=98/100 (deconv policy=0.90) -> EMA crosses 0.80 and latches release!
    released_at = None
    for step in range(1, 6):
        ms = learner.update([_mk_seg(0, 98, 2, tk=0.2, ver=learner.version),
                             _mk_seg(1, 98, 2, tk=0.2, ver=learner.version)])
        if ms["plan_teach_released_at"] is not None:
            released_at = ms["plan_teach_released_at"]
            break
    assert released_at is not None

    # Next updates after release fade linearly over teach_fade_updates=4: 0.50 -> 0.375 -> 0.25 -> 0.125 -> 0.0!
    # Also test prepare() + update_prepared() pipeline path right across the fade!
    p_next = learner.prepare([_mk_seg(0, 98, 2, tk=0.2, ver=learner.version)], learner.version)
    m_rel0 = learner.update_prepared(p_next)
    assert m_rel0["plan_teach_bonus_cur"] == pytest.approx(0.50)  # update == released_at -> elapsed=0 -> 0.50
    m_rel1 = learner.update([_mk_seg(0, 98, 2, tk=0.2, ver=learner.version)])
    assert m_rel1["plan_teach_bonus_cur"] == pytest.approx(0.375)  # elapsed=1/4

    # Checkpoint round-trip preserves released_at & follow_ema!
    ck = tmp_path / "hold_ck.pt"
    learner.save(ck)
    learner2 = Learner(copy.deepcopy(net), tok, ppo, device="cpu", fast=False, plan_k=2)
    learner2.load(ck)
    assert learner2._plan_teach_released_at == released_at
    assert learner2._plan_follow_ema[2] >= 0.80
    m_rel2 = learner2.update([_mk_seg(0, 98, 2, tk=0.2, ver=learner2.version)])
    assert m_rel2["plan_teach_bonus_cur"] == pytest.approx(0.25)  # elapsed=2/4


def test_eval_plan_commit_override_and_v_margin_004_telemetry(synth_vc: tuple[Vocab, Catalog]) -> None:
    """_PlanCommitOverride commits to highest-logit offered plan card when cur_plan > 0 (respecting deck_cap & banned)
    and PlanSelectorController records exact share of CARD_REWARD screens where any plan beats free by >= 0.04."""
    from spire.habit import HabitOverride
    from spire.habit_eval import PlanSelectorController, _PlanCommitOverride

    vocab, catalog = synth_vc
    lib, p1, p2, off = _synth_plan_lib(vocab, catalog)
    tok = Tokenizer(vocab)

    class _FakeScoreNet:
        def __init__(self, seq: list[list[float]]) -> None:
            self._seq = list(seq)
            self._i = 0

        def __call__(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
            vals = self._seq[self._i]
            self._i += 1
            return {
                "value": torch.tensor(vals, dtype=torch.float32),
                "pwin_logit": torch.zeros(len(vals), dtype=torch.float32),
            }

    # Screen 0: free=0.50, p1=0.52 (+0.02 < 0.04), p2=0.51 -> stays free (0), beats_004=False
    # Screen 1: free=0.50, p1=0.56 (+0.06 >= 0.04), p2=0.55 (+0.05 >= 0.04) -> switches to p1 (1), beats_004=True (both 1 & 2)
    # Screen 2: free=0.50, p1=0.53 (+0.03), p2=0.52 -> stays p1 (1), beats_004=False
    fake_net = _FakeScoreNet([
        [0.50, 0.52, 0.51],
        [0.50, 0.56, 0.55],
        [0.50, 0.53, 0.52],
    ])
    ctl = PlanSelectorController(fake_net, tok, plan_select="value", plan_slots=2, hysteresis=0.04, device="cpu")
    advisor = PlanAdvisor(lib, vocab, teach_shop=False, deck_cap=26)
    base_ov = HabitOverride("baseline", vocab, catalog)
    commit_ov = _PlanCommitOverride(base_ov, ctl, advisor)

    job = EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, "SEED00000001", "0")
    ctl.on_job(0, job)
    commit_ov.on_job(0, job)

    # Frame with TWO plan-1 cards, one off-plan card, and SKIP (locate rows by card_id since FrameBuilder sorts rows)
    f_low = _mk_card_reward(vocab, [p1[0], p1[1], off], deck_count=15)
    acts_l, cards_l = f_low.actions, f_low.table(Table.CARDS)
    row_p1a = next(r for r in range(f_low.n_actions) if int(acts_l[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                   and int(cards_l[acts_l[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == p1[0])
    row_p1b = next(r for r in range(f_low.n_actions) if int(acts_l[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                   and int(cards_l[acts_l[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == p1[1])
    row_off = next(r for r in range(f_low.n_actions) if int(acts_l[r, ActionCol.VERB]) == int(Verb.PICK_OFFER_CARD)
                   and int(cards_l[acts_l[r, ActionCol.SRC_ROW], CardCol.CARD_ID]) == off)

    s_low = tok.encode(f_low)
    # Screen 0: stays free (cur_plan=0) -> commit_ov must return None even when policy prefers off-plan!
    ctl.prepare_frames_and_samples([f_low], [s_low], [0])
    assert ctl.get_episode_state(0).cur_plan == 0
    scores_off = np.full(f_low.n_actions + 2, -np.inf, dtype=np.float32)  # padded len > n_actions
    scores_off[:f_low.n_actions] = -1.0
    scores_off[row_p1a] = 0.1
    scores_off[row_p1b] = 0.5
    scores_off[row_off] = 2.0
    assert commit_ov(0, f_low, s_low, scores_off, ()) is None

    # Screen 1: switches to cur_plan=1 -> commit_ov MUST pick row_p1b (higher logit among plan-1 rows)!
    ctl.prepare_frames_and_samples([f_low], [s_low], [0])
    assert ctl.get_episode_state(0).cur_plan == 1
    chosen = commit_ov(0, f_low, s_low, scores_off, ())
    assert chosen == row_p1b
    assert commit_ov.eligible == 1 and commit_ov.overrides == 1

    # When policy already prefers a plan card (row_p1a), commit_ov returns row_p1a and does NOT count an override
    scores_on = np.full(f_low.n_actions, -1.0, dtype=np.float32)
    scores_on[row_p1a] = 3.0
    scores_on[row_p1b] = 0.5
    scores_on[row_off] = 1.0
    chosen2 = commit_ov(0, f_low, s_low, scores_on, ())
    assert chosen2 == row_p1a
    assert commit_ov.eligible == 2 and commit_ov.overrides == 1

    # Respects deck_cap (deck_count=26 -> returns None)
    f_cap = _mk_card_reward(vocab, [p1[0], p1[1], off], deck_count=26)
    assert commit_ov(0, f_cap, tok.encode(f_cap), scores_off, ()) is None

    # Respects banned rows (if row_p1b is banned, commits to row_p1a)
    assert commit_ov(0, f_low, s_low, scores_off, (row_p1b,)) == row_p1a

    # Screen 2: neither plan beats free by >= 0.04
    ctl.prepare_frames_and_samples([f_low], [s_low], [0])
    summ = ctl.summary_dict(commit_ov)
    assert summ["card_reward_screens"] == 3
    assert summ["card_reward_any_plan_beats_free_004"] == 1
    assert summ["card_reward_any_plan_beats_free_004_share"] == pytest.approx(1 / 3, abs=1e-4)
    assert summ["plan_beats_free_004_by_plan"] == {"1": 1, "2": 1}
    assert summ["plan_commit"] is True
    assert summ["plan_commit_deck_cap"] == 26
    assert summ["plan_commit_eligible"] == 3
    assert summ["plan_commit_overrides"] == 2


# =========================================================================== 7. §19 Ban-Conditioned Plans (mode="ban")


def _synth_ban_lib(vocab: Vocab, catalog: Catalog) -> tuple[PlanLibrary, list[int], list[int]]:
    from spire.mechanics import draftable_card_pools
    ch_id = vocab.id("character", "SILENT")
    pool = [int(x) for x in draftable_card_pools(vocab, catalog)[ch_id].tolist()]
    assert len(pool) >= 10
    ban_ids, safe_ids = pool[0:4], pool[4:8]
    ce = vocab["card"].entries
    lib = PlanLibrary.from_dict({
        "character": "SILENT",
        "plans": [
            {
                "id": 1,
                "name": "ban_set",
                "mode": "ban",
                "weight": 1.0,
                "mechanic_groups": [],
                "include_cards": [ce[c] for c in ban_ids],
            },
        ],
    }, vocab, catalog)
    return lib, ban_ids, safe_ids


def _mk_shop_full(
    vocab: Vocab,
    char_cids: list[int],
    colorless_cids: list[int] = (),
    *,
    character: str = "SILENT",
    floor: int = 6,
    step_id: int = 3,
    episode_id: int = 1,
    deck_count: int = 12,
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
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", character), hp=60, max_hp=70, alive=1,
           deck_count=deck_count, private_visible=1)
    pos = 0
    for cid in char_cids:
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=cid, upgrade_level=0)
        orow = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=pos,
                      key_id=vocab.id("shop_section", "CHARACTER_CARD"), ref_table=int(Table.CARDS), ref_row=crow)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1
    for cid in colorless_cids:
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=pos, count=1, card_id=cid, upgrade_level=0)
        orow = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=pos,
                      key_id=vocab.id("shop_section", "COLORLESS_CARD"), ref_table=int(Table.CARDS), ref_row=crow)
        fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
        pos += 1
    o_rel = fb.add(Table.OPTIONS, kind=int(OptionKind.SHOP_ENTRY), seat=0, pos=pos,
                   key_id=vocab.id("shop_section", "RELIC"))
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=o_rel)
    if include_proceed:
        fb.add(Table.ACTIONS, verb=int(Verb.PROCEED), seat=0, src_table=-1, src_row=-1)
    return parse_frame(fb.build(hashes=False))


def _card_action_rows(frame: Frame, target_cids: set[int]) -> set[int]:
    """Return all action rows in ``frame`` that pick (CARD_REWARD) or buy (SHOP) a card in ``target_cids``."""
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


def test_plan_library_ban_mode_and_live_v01140_silent_ban_poison(synth_vc: tuple[Vocab, Catalog]) -> None:
    """mode='ban' loads cleanly, defaults to 'prefer' for backward compatibility, rejects invalid modes,
    and resolves the exact 13 SILENT Poison cards against live v0.114.0 vocab/catalog."""
    vocab, catalog = synth_vc
    pref_lib, p1, _, _ = _synth_plan_lib(vocab, catalog)
    assert all(p.mode == "prefer" for p in pref_lib.plans)
    assert not pref_lib.has_ban_plans and pref_lib.has_prefer_plans
    assert not pref_lib.is_ban_plan(0) and not pref_lib.is_ban_plan(1)
    assert pref_lib.plan_modes_dict() == {"0": "free", "1": "prefer", "2": "prefer"}

    ban_lib, ban_ids, _ = _synth_ban_lib(vocab, catalog)
    assert ban_lib.k == 1
    assert ban_lib.has_ban_plans and not ban_lib.has_prefer_plans
    assert not ban_lib.is_ban_plan(0) and ban_lib.is_ban_plan(1)
    assert ban_lib.plans[0].mode == "ban"
    assert ban_lib.plans[0].card_ids == frozenset(ban_ids)
    assert ban_lib.plan_modes_dict() == {"0": "free", "1": "ban"}

    ce = vocab["card"].entries
    with pytest.raises(ValueError, match="mode"):
        PlanLibrary.from_dict({
            "character": "SILENT",
            "plans": [
                {"id": 1, "name": "bad", "mode": "forbid", "mechanic_groups": [], "include_cards": [ce[c] for c in p1]},
            ],
        }, vocab, catalog)

    vdir = _live_vocab_dir()
    if vdir is None:
        pytest.skip("live v0.114.0 vocab/catalog not present on disk")
    live_vocab = Vocab.load(vdir / "vocab.json")
    live_catalog = Catalog.load(vdir / "catalog.json", live_vocab)
    live_ban = PlanLibrary.load(CONFIGS / "silent_ban_poison_v01140.json", live_vocab, live_catalog)
    assert live_ban.character == "SILENT" and live_ban.k == 1
    spec = live_ban.plans[0]
    assert spec.id == 1 and spec.name == "no_poison" and spec.mode == "ban"
    resolved_names = {live_vocab["card"].entries[cid] for cid in spec.card_ids}
    expected_13 = {
        "ACCELERANT",
        "BOUNCING_FLASK",
        "BUBBLE_BUBBLE",
        "CONCOCT",
        "CORROSIVE_WAVE",
        "DEADLY_POISON",
        "ENVENOM",
        "HAZE",
        "MIRAGE",
        "NOXIOUS_FUMES",
        "OUTBREAK",
        "POISONED_STAB",
        "SNAKEBITE",
    }
    assert len(spec.card_ids) == 13
    assert resolved_names == expected_13


def test_ban_action_rows_card_reward_shop_safety_invariant_and_cycle_priority(
    synth_vc: tuple[Vocab, Catalog],
) -> None:
    """Verify PlanLibrary/PlanAdvisor.ban_action_rows on CARD_REWARD & SHOP (CHARACTER_CARD + COLORLESS_CARD),
    safety invariant (never leaves 0 legal actions), advisor judge/partition no-ops on ban plans, and CycleBan priority."""
    from spire.cycle import CycleBan
    from spire.tokenize import CYCLE_BAN_SLOTS

    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    pref_lib, p1, _, _ = _synth_plan_lib(vocab, catalog)
    adv = PlanAdvisor(ban_lib, vocab, teach_shop=True, deck_cap=25)

    # 1. CARD_REWARD: bans ONLY offered cards in plan.card_ids
    f_cr = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1], safe_ids[0]], include_skip=True, include_potion_discard=True)
    exp_cr = _card_action_rows(f_cr, set(ban_ids))
    assert len(exp_cr) == 2
    assert set(ban_lib.ban_action_rows(f_cr, (), 1)) == exp_cr
    assert set(adv.ban_action_rows(f_cr, (), 1)) == exp_cr
    assert ban_lib.ban_action_rows(f_cr, (), 0) == ()
    assert pref_lib.ban_action_rows(f_cr, (), 1) == ()
    assert ban_lib.ban_action_rows(_mk_card_reward(vocab, [ban_ids[0], safe_ids[0]], character="IRONCLAD"), (), 1) == ()
    assert ban_lib.ban_action_rows(_mk_combat(vocab), (), 1) == ()

    # Existing bans dedup cleanly
    one_ban = next(iter(exp_cr))
    assert set(ban_lib.ban_action_rows(f_cr, (one_ban,), 1)) == exp_cr - {one_ban}

    # PlanAdvisor never teaches or steers on mode="ban" plans
    assert adv.judge(f_cr, (), one_ban, 1) == 0
    rows_part, has_other = adv.card_reward_partition(f_cr, (), 1)
    assert len(rows_part) == 0 and not has_other

    # 2. SHOP: covers both CHARACTER_CARD and COLORLESS_CARD, ignores RELIC and PROCEED and safe cards
    f_shop = _mk_shop_full(vocab, [ban_ids[0], safe_ids[0]], [ban_ids[1], safe_ids[1]], include_proceed=True)
    exp_shop = _card_action_rows(f_shop, set(ban_ids))
    assert len(exp_shop) == 2
    assert set(ban_lib.ban_action_rows(f_shop, (), 1)) == exp_shop
    assert set(adv.ban_action_rows(f_shop, (), 1)) == exp_shop

    # 3. Safety invariant: NEVER leave 0 legal actions
    f_all_ban = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1]], include_skip=False)
    assert ban_lib.ban_action_rows(f_all_ban, (), 1) == ()

    f_pair = _mk_card_reward(vocab, [ban_ids[0], safe_ids[0]], include_skip=False)
    safe_row = next(iter(_card_action_rows(f_pair, {safe_ids[0]})))
    ban_row = next(iter(_card_action_rows(f_pair, {ban_ids[0]})))
    assert ban_lib.ban_action_rows(f_pair, (), 1) == (ban_row,)
    assert ban_lib.ban_action_rows(f_pair, (safe_row,), 1) == ()  # banning ban_row too would leave 0 legal!

    # 4. CycleBan.observe priority: core > plan extra_bans > dominated DISCARD_POTION, plus safety invariant & fork()
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_dominated_potion_discard=True))
    # Build a CARD_REWARD with 5 banned cards + SKIP + 2 dominated potion discards (total 8 actions; 5+2 = 7 > 6 slots)
    fb = FrameBuilder(MsgType.OBS)
    fb.episode_id = 1
    fb.step_id = 1
    fb.glob[G.KIND] = int(Kind.CARD_REWARD)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ASCENSION] = 10
    fb.glob[G.TOTAL_FLOOR] = 5
    fb.glob[G.IN_COMBAT] = 0
    fb.add(Table.SEATS, seat=0, character_id=vocab.id("character", "SILENT"), hp=60, max_hp=70, alive=1,
           deck_count=12, potion_slots=3, private_visible=1)
    for idx in range(5):
        crow = fb.add(Table.CARDS, zone=int(Zone.OFFER), seat=0, pos=idx, count=1, card_id=ban_ids[idx % 4], upgrade_level=0)
        fb.add(Table.ACTIONS, verb=int(Verb.PICK_OFFER_CARD), seat=0, src_table=int(Table.CARDS), src_row=crow)
    orow = fb.add(Table.OPTIONS, kind=int(OptionKind.CARD_REWARD_ALT), seat=0, pos=0,
                  key_id=vocab.id("card_reward_alt", "SKIP"))
    fb.add(Table.ACTIONS, verb=int(Verb.CHOOSE_OPTION), seat=0, src_table=int(Table.OPTIONS), src_row=orow)
    for slot in range(2):
        prow = fb.add(Table.POTIONS, seat=0, zone=1, slot=slot, potion_id=2)
        fb.add(Table.ACTIONS, verb=int(Verb.DISCARD_POTION), seat=0, src_table=int(Table.POTIONS), src_row=prow)
    f_crowded = parse_frame(fb.build(hashes=False))
    s_crowded = tok.encode(f_crowded)
    plan_bans_5 = ban_lib.ban_action_rows(f_crowded, (), 1)
    assert len(plan_bans_5) == 5

    cyc = CycleBan(vocab, mask_dominated_potion_discard=True)
    cyc.observe(f_crowded, s_crowded, extra_bans=plan_bans_5)
    assert cyc.extra_bans_applied == plan_bans_5
    assert cyc.extra_ban_capacity_hits == 0
    assert len(cyc.active_bans) == CYCLE_BAN_SLOTS  # all 5 plan bans + 1 of 2 dominated potion discards
    assert set(plan_bans_5) <= set(cyc.active_bans)
    assert s_crowded.history[-CYCLE_BAN_SLOTS:].tolist() == [a + 1 for a in cyc.active_bans]
    skip_row = next(r for r in range(f_crowded.n_actions) if int(f_crowded.actions[r, ActionCol.VERB]) == int(Verb.CHOOSE_OPTION))
    assert skip_row not in cyc.active_bans
    cyc.record(f_crowded, skip_row)
    cyc_fork = cyc.fork()
    assert cyc_fork.extra_bans_applied == cyc.extra_bans_applied

    # CycleBan safety invariant when extra_bans would leave 0 legal actions
    s_pair = tok.encode(f_pair)
    cyc2 = CycleBan(vocab)
    cyc2.observe(f_pair, s_pair, extra_bans=(ban_row, safe_row))
    assert cyc2.extra_bans_applied == ()
    assert cyc2.active_bans == ()
    assert s_pair.history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS


class _ScriptedBanHost(Host):
    """Deterministic host emitting COMBAT -> CARD_REWARD -> SHOP -> CARD_REWARD -> TERMINAL with banned & safe cards."""

    reader_threads = False

    def __init__(self, vocab: Vocab, ban_cids: list[int], safe_cids: list[int]) -> None:
        super().__init__(reset_timeout=5.0, step_timeout=5.0, expected_hashes=None)
        self.vocab = vocab
        self.ban_cids = ban_cids
        self.safe_cids = safe_cids
        self._ep = 0
        self._step = 0
        self._seq: list[Frame] = []
        self.history_frames: list[tuple[int, Frame, int]] = []

    def _emit(self, f: Frame) -> None:
        assert self._sink is not None
        self._sink(self.generation, bytearray(f.payload))

    def _send(self, message: bytes) -> None:
        body = message[4:]
        _, cmd_type = struct.unpack_from("<2i", body, 0)
        if cmd_type == 1:  # RESET
            self._ep += 1
            self._step = 0
            ep = self._ep
            self._seq = [
                _mk_combat(self.vocab, floor=1, step_id=0, episode_id=ep),
                _mk_card_reward(self.vocab, [self.ban_cids[0], self.ban_cids[1], self.safe_cids[0]],
                                floor=4, step_id=1, episode_id=ep, include_skip=True),
                _mk_shop_full(self.vocab, [self.ban_cids[0], self.safe_cids[0]], [self.ban_cids[2]],
                              floor=6, step_id=2, episode_id=ep, include_proceed=True),
                _mk_card_reward(self.vocab, [self.ban_cids[3], self.safe_cids[1]],
                                floor=8, step_id=3, episode_id=ep, include_skip=True),
                _mk_terminal(self.vocab, win=(ep % 2 == 1), floor=10, step_id=4, episode_id=ep),
            ]
            self._emit(self._seq[0])
        elif cmd_type == 2:  # STEP
            _, _, _, action = struct.unpack_from("<4i", body, 0)
            self.history_frames.append((self._ep, self._seq[self._step], action))
            self._step += 1
            self._emit(self._seq[self._step])

    def _recv(self, timeout: float) -> bytes | bytearray:
        raise NotImplementedError

    def close(self) -> None:
        pass


def test_ban_plan_actor_rollout_learner_e2e_exact_kl_and_k1_pivot(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """End-to-end Actor -> RolloutStore -> IPC -> Learner.update with mode='ban', K=1, p_free=0.5, p_pivot=0.5,
    exploration_by_kind, uniform_kl_by_kind, and combat_temperature=0.8:
    - Banned cards on CARD_REWARD and SHOP are NEVER chosen when plan_id == 1.
    - first_minibatch_kl < 1e-8 (exact PPO log-prob parity!).
    - K=1 free -> ban mid-run pivot works cleanly (pre-pivot bootstrap has plan=0 & no ban slots; post-pivot has plan=1 & ban slots).
    - K=1 ban games NEVER pivot.
    - check_plans refuses tokenizer.cycle_ban=False for ban plans."""
    from spire.tokenize import CYCLE_BAN_SLOTS

    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "ban_plans.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [{
            "id": 1,
            "name": "ban_set",
            "mode": "ban",
            "weight": 1.0,
            "mechanic_groups": [],
            "include_cards": [ce[c] for c in ban_ids],
        }],
    }), encoding="utf-8")

    # check_plans refuses cycle_ban=False for mode="ban"
    bad_cyc = build(TrainConfig, {
        "run_name": "bad-ban-cyc", "run_root": str(tmp_path),
        "tokenizer": {"cycle_ban": False},
        "model": {"override": {"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "d_id": 8, "d_cond": 8,
                               "d_static": 16}, "plan_slots": 1},
        "ppo": {"plans": {"file": str(plan_file)}},
    })
    with pytest.raises(AssertionError, match="cycle_ban"):
        check_plans(bad_cyc, vocab, catalog)

    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=1)
    torch.manual_seed(17)
    net = SpireNet(tok.layout, mcfg, catalog)
    expl = ((int(Kind.CARD_REWARD), 0.05), (int(Kind.SHOP), 0.05), (int(Kind.COMBAT), 0.02))
    ukl = ((int(Kind.CARD_REWARD), 0.02), (int(Kind.SHOP), 0.02))
    pol = TorchPolicy(
        net, tok, mode="sample", temperature=1.0, use_graphs=False, seed=101,
        exploration_by_kind=expl, combat_temperature=0.8,
    )

    segs: list[Segment] = []
    recs: list[EpisodeRecord] = []
    store = RolloutStore(
        segs.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=False, beh_temp=True,
    )
    pcfg = PlanConfig(
        file=str(plan_file), p_free=0.5, p_pivot=0.5, pivot_floor_min=4, pivot_floor_max=8,
        pivot_from_free=True, teach_bonus=0.0, commit_eps=0.0, seed=19,
    )
    n_eps = 48
    jobs = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"400000000{i:03d}") for i in range(n_eps)]
    host = _ScriptedBanHost(vocab, ban_ids, safe_ids)
    actor = Actor(
        [host], pol, tok, JobList(jobs), ActorConfig(mode="train", max_batch=8),
        store=store, on_episode=recs.append, catalog=catalog,
        plans=pcfg, plan_library=ban_lib, plan_seed=23,
    )
    actor.run()

    assert len(recs) == n_eps
    precs = [r for r in recs if isinstance(r, PlannedEpisodeRecord)]
    assert len(precs) == n_eps
    assert all(r.decisions == 4 for r in precs)

    # K=1 pivot verification: free -> ban pivots happen; ban games NEVER pivot!
    free_inits = [r for r in precs if r.plan_init == 0]
    ban_inits = [r for r in precs if r.plan_init == 1]
    assert free_inits and ban_inits
    assert any(r.pivoted and r.plan_final == 1 for r in free_inits)
    assert any(not r.pivoted and r.plan_final == 0 for r in free_inits)
    assert all(not r.pivoted and r.plan_final == 1 for r in ban_inits)

    # Verify every step in segments: under plan_id == 1, banned cards on CARD_REWARD & SHOP are masked & NEVER chosen!
    probe_cr1 = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1], safe_ids[0]], floor=4, step_id=1)
    probe_shop = _mk_shop_full(vocab, [ban_ids[0], safe_ids[0]], [ban_ids[2]], floor=6, step_id=2)
    probe_cr2 = _mk_card_reward(vocab, [ban_ids[3], safe_ids[1]], floor=8, step_id=3)
    ban_rows_cr1 = set(ban_lib.ban_action_rows(probe_cr1, (), 1))
    ban_rows_shop = set(ban_lib.ban_action_rows(probe_shop, (), 1))
    ban_rows_cr2 = set(ban_lib.ban_action_rows(probe_cr2, (), 1))
    assert len(ban_rows_cr1) == 2 and len(ban_rows_shop) == 2 and len(ban_rows_cr2) == 1

    checked_ban_cr = 0
    checked_ban_shop = 0
    checked_free_picked_ban = 0
    checked_pivot_trunc = 0
    for seg in segs:
        if seg.end == SegmentEnd.TRUNCATED:
            # Pre-pivot segment MUST be free (plan_id == 0) with NO ban slots in bootstrap_sample!
            assert seg.bootstrap_sample is not None
            assert unpack_plan_cond(int(seg.bootstrap_sample.cond[0])) == (10, 0)
            assert seg.bootstrap_sample.history[-CYCLE_BAN_SLOTS:].tolist() == [0] * CYCLE_BAN_SLOTS
            checked_pivot_trunc += 1
        for t, s in enumerate(seg.samples):
            _, pid = unpack_plan_cond(int(s.cond[0]))
            kind = int(seg.kinds[t])
            act = int(seg.actions[t])
            slots = [int(v) - 1 for v in s.history[-CYCLE_BAN_SLOTS:].tolist() if int(v) > 0]
            if pid == 1 and kind == int(Kind.CARD_REWARD):
                expected = ban_rows_cr1 if s.n_actions == probe_cr1.n_actions else ban_rows_cr2
                assert set(slots) == expected
                assert act not in expected
                assert int(seg.n_legal[t]) == s.n_actions - len(expected)
                checked_ban_cr += 1
            elif pid == 1 and kind == int(Kind.SHOP):
                assert set(slots) == ban_rows_shop
                assert act not in ban_rows_shop
                assert int(seg.n_legal[t]) == probe_shop.n_actions - len(ban_rows_shop)
                checked_ban_shop += 1
            elif pid == 0 and kind in (int(Kind.CARD_REWARD), int(Kind.SHOP)):
                assert slots == []
                expected = ban_rows_shop if kind == int(Kind.SHOP) else (
                    ban_rows_cr1 if s.n_actions == probe_cr1.n_actions else ban_rows_cr2
                )
                if act in expected:
                    checked_free_picked_ban += 1
    assert checked_ban_cr > 20
    assert checked_ban_shop > 10
    assert checked_pivot_trunc > 0
    assert checked_free_picked_ban > 0  # confirms free games CAN still pick banned cards

    # Verify PlanStats + merge_plan_reports telemetry
    rep = actor.take_report()
    p_rep = rep["plans"]
    assert p_rep["plan_ban_steps"]["1"] == checked_ban_cr + checked_ban_shop
    assert p_rep["plan_ban_actions_masked"]["1"] > checked_ban_cr + checked_ban_shop
    assert p_rep["plan_ban_capacity_hits"] == 0
    assert p_rep["plan_teach_judged"]["1"] == 0
    merged = merge_plan_reports([rep], {})
    assert merged["plan_ban_steps"]["1"] == checked_ban_cr + checked_ban_shop
    assert merged["plan_ban_actions_masked"]["1"] == p_rep["plan_ban_actions_masked"]["1"]
    assert "plan_nonpivoted_win_rate" in merged and "plan_pivoted_win_rate" in merged

    # IPC round-trip + Learner.update with exploration_by_kind + uniform_kl_by_kind + combat_temperature -> KL < 1e-8!
    dec_segs = [decode_segment(pack_segment(s)) for s in segs]
    gae_cfg = GAEConfig(gamma=0.999, lam=0.95, macro_micro=True, stitch_segments=True)
    ppo = PPOConfig(
        epochs=1, minibatch=512, micro_batch=128, lr=1e-4, bf16=False,
        exploration_by_kind=expl, uniform_kl_by_kind=ukl, combat_temperature=0.8,
        gae=gae_cfg, plans=pcfg,
    )
    learner = Learner(copy.deepcopy(net), tok, ppo, device="cpu", fast=False, plan_k=1)
    m = learner.update(dec_segs)
    assert m["first_minibatch_kl"] < 1e-8, f"expected exact PPO logp parity with ban mask, got KL={m['first_minibatch_kl']}"

    # Also verify that even if teach_bonus > 0 and commit_eps > 0 are configured (e.g. mixed prefer+ban library),
    # mode="ban" plans NEVER receive teach judgments or commit_eps steering!
    segs_tc: list[Segment] = []
    store_tc = RolloutStore(
        segs_tc.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=64, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999), judged=True, taste=True, beh_temp=True,
    )
    pcfg_tc = PlanConfig(
        file=str(plan_file), p_free=0.0, p_pivot=0.0, teach_bonus=0.2, commit_eps=0.5, seed=31,
    )
    actor_tc = Actor(
        [_ScriptedBanHost(vocab, ban_ids, safe_ids)], pol, tok,
        JobList([EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"500000000{i:03d}") for i in range(6)]),
        ActorConfig(mode="train", max_batch=6), store=store_tc, catalog=catalog,
        plans=pcfg_tc, plan_library=ban_lib, plan_seed=37,
    )
    actor_tc.run()
    rep_tc = actor_tc.take_report()["plans"]
    assert rep_tc["plan_teach_judged"]["1"] == 0
    assert "plan_commit_steps" not in rep_tc
    assert all((s.advice_rule == -1).all() and (s.t_keep == 1.0).all() and (s.t_add == 0.0).all() for s in segs_tc)


def test_habit_eval_ban_plan_value_select_and_fixed_masks_highest_logit_banned_card(
    synth_vc: tuple[Vocab, Catalog],
) -> None:
    """habit_eval.PlanSelectorController + _PlanPolicyWrapper + _PlanBanOverflowOverride with mode='ban':
    - Under both --plan-select value and --plan-fixed 1, banned cards on CARD_REWARD and SHOP are NEVER chosen
      even when their pre-mask raw logits are +100.0 (highest by far).
    - During V(s, free) vs V(s, ban) selection, ban slots are stamped on the ban candidate forward pass.
    - summary_dict() reports plan_ban_screens and plan_ban_actions_masked."""
    from spire.habit import HabitOverride
    from spire.habit_eval import (
        PlanSelectorController,
        _PlanBanOverflowOverride,
        _PlanPolicyWrapper,
        _PlanTokenizerProxy,
    )
    from spire.tokenize import CYCLE_BAN_SLOTS

    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True), native=False)
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=1)
    torch.manual_seed(29)
    net = SpireNet(tok.layout, mcfg, catalog)
    net.eval()

    f_cr = _mk_card_reward(vocab, [ban_ids[0], ban_ids[1], safe_ids[0]], floor=5, step_id=1, include_skip=True)
    f_shop = _mk_shop_full(vocab, [ban_ids[0], safe_ids[0]], [ban_ids[2]], floor=6, step_id=2, include_proceed=True)
    cr_ban_rows = sorted(ban_lib.ban_action_rows(f_cr, (), 1))
    shop_ban_rows = sorted(ban_lib.ban_action_rows(f_shop, (), 1))
    assert len(cr_ban_rows) == 2 and len(shop_ban_rows) == 2

    # Bias raw pre-mask action logits to +100.0 on the first banned card row via forward hook on net.act_score!
    target_bias_rows: list[int] = []

    def _bias_act_score(_mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if not target_bias_rows:
            return out
        biased = out.clone()
        # act_score output has shape (B * A, 1); in single-frame batch B=1 -> rows 0..A-1
        for r in target_bias_rows:
            if r < biased.shape[0]:
                biased[r] = biased[r] + 100.0
        return biased

    hook = net.act_score.register_forward_hook(_bias_act_score)
    try:
        base_pol = TorchPolicy(net, tok, mode="greedy", seed=0, use_graphs=False)

        # Sanity check: under FREE (plan_fixed=0), the +100.0 biased banned card IS chosen!
        ctl_free = PlanSelectorController(net, tok, plan_select="off", plan_slots=1, plan_fixed=0,
                                          plan_lib=ban_lib, device="cpu")
        tok_free = _PlanTokenizerProxy(tok, ctl_free)
        pol_free = _PlanPolicyWrapper(base_pol, ctl_free)
        ctl_free.on_job(0, EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, "SEEDFREE0000", "0"))
        target_bias_rows[:] = [cr_ban_rows[0]]
        ctl_free.tag_frame(f_cr, 0)
        enc_f = tok_free.encode_batch([f_cr], sort=True)
        out_f = pol_free.finish(pol_free.launch_encoded(enc_f, 0, 1, np.array([f_cr.n_actions], np.int64)))
        assert int(out_f.actions[0]) == cr_ban_rows[0]

        # 1. --plan-fixed 1: banned cards on BOTH CARD_REWARD and SHOP are strictly masked out!
        ctl_fix = PlanSelectorController(net, tok, plan_select="off", plan_slots=1, plan_fixed=1,
                                         plan_lib=ban_lib, device="cpu")
        tok_fix = _PlanTokenizerProxy(tok, ctl_fix)
        pol_fix = _PlanPolicyWrapper(base_pol, ctl_fix)
        ctl_fix.on_job(0, EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, "SEEDFIX00000", "0"))

        target_bias_rows[:] = list(cr_ban_rows)
        ctl_fix.tag_frame(f_cr, 0)
        enc_cr = tok_fix.encode_batch([f_cr], sort=True)
        out_cr = pol_fix.finish(pol_fix.launch_encoded(enc_cr, 0, 1, np.array([f_cr.n_actions], np.int64)))
        assert int(out_cr.actions[0]) not in cr_ban_rows
        assert all(not np.isfinite(out_cr.logits[0, r]) for r in cr_ban_rows)
        assert set(int(v) - 1 for v in enc_cr.history[0, -CYCLE_BAN_SLOTS:].tolist() if int(v) > 0) == set(cr_ban_rows)

        target_bias_rows[:] = list(shop_ban_rows)
        ctl_fix.tag_frame(f_shop, 0)
        enc_sh = tok_fix.encode_batch([f_shop], sort=True)
        out_sh = pol_fix.finish(pol_fix.launch_encoded(enc_sh, 0, 1, np.array([f_shop.n_actions], np.int64)))
        assert int(out_sh.actions[0]) not in shop_ban_rows
        assert all(not np.isfinite(out_sh.logits[0, r]) for r in shop_ban_rows)
        assert set(int(v) - 1 for v in enc_sh.history[0, -CYCLE_BAN_SLOTS:].tolist() if int(v) > 0) == set(shop_ban_rows)

        summ_fix = ctl_fix.summary_dict()
        assert summ_fix["eval_forward_calls"] == 0
        assert summ_fix["plan_ban_screens"] == 2
        assert summ_fix["plan_ban_actions_masked"] == len(cr_ban_rows) + len(shop_ban_rows)
        rows_fix = [{"seed": "SEEDFIX00000", "seed_id": 0, "lineup": "SILENT", "ascension": 10, "win": True}]
        ctl_fix.attach_to_rows(rows_fix)
        assert rows_fix[0]["plan_ban_screens"] == 2
        assert rows_fix[0]["plan_ban_actions_masked"] == len(cr_ban_rows) + len(shop_ban_rows)

        # 2. --plan-select value: verify ban slots stamped on V(s, ban) candidate AND greedy action masks banned cards!
        seen_eval_batches: list[tuple[list[int], list[list[int]]]] = []

        class _RecordingValueNet:
            """Records (plan_ids, ban_slots) seen during _eval_plan_scores and prefers plan=1 by +0.20."""

            def __call__(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                pids = [(int(v) >> PLAN_ID_SHIFT) & PLAN_ASC_MASK for v in batch["cond"][:, 0].cpu().tolist()]
                hslots = batch["history"][:, -CYCLE_BAN_SLOTS:].cpu().tolist()
                seen_eval_batches.append((pids, hslots))
                vals = [0.70 if p == 1 else 0.50 for p in pids]
                return {
                    "value": torch.tensor(vals, dtype=torch.float32),
                    "pwin_logit": torch.zeros(len(pids), dtype=torch.float32),
                }

        ctl_val = PlanSelectorController(
            _RecordingValueNet(), tok, plan_select="value", plan_slots=1, hysteresis=0.04,
            eval_shop=True, plan_lib=ban_lib, device="cpu",
        )
        tok_val = _PlanTokenizerProxy(tok, ctl_val)
        pol_val = _PlanPolicyWrapper(base_pol, ctl_val)
        ctl_val.on_job(0, EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, "SEEDVAL00000", "0"))

        target_bias_rows[:] = list(cr_ban_rows)
        ctl_val.tag_frame(f_cr, 0)
        enc_vcr = tok_val.encode_batch([f_cr], sort=True)
        out_vcr = pol_val.finish(pol_val.launch_encoded(enc_vcr, 0, 1, np.array([f_cr.n_actions], np.int64)))
        assert ctl_val.get_episode_state(0).cur_plan == 1
        assert int(out_vcr.actions[0]) not in cr_ban_rows
        assert len(seen_eval_batches) == 1
        eval_pids, eval_hslots = seen_eval_batches[0]
        assert eval_pids == [0, 1]
        assert eval_hslots[0] == [0] * CYCLE_BAN_SLOTS
        assert set(v - 1 for v in eval_hslots[1] if v > 0) == set(cr_ban_rows)

        target_bias_rows[:] = list(shop_ban_rows)
        ctl_val.tag_frame(f_shop, 0)
        enc_vsh = tok_val.encode_batch([f_shop], sort=True)
        out_vsh = pol_val.finish(pol_val.launch_encoded(enc_vsh, 0, 1, np.array([f_shop.n_actions], np.int64)))
        assert int(out_vsh.actions[0]) not in shop_ban_rows
        assert ctl_val.summary_dict()["plan_ban_screens"] == 2
        assert ctl_val.summary_dict()["plan_ban_actions_masked"] == len(cr_ban_rows) + len(shop_ban_rows)

        # 3. _PlanBanOverflowOverride safety backstop when CYCLE_BAN_SLOTS overflows
        base_ov = HabitOverride("baseline", vocab, catalog)
        ov = _PlanBanOverflowOverride(base_ov, ctl_fix, ban_lib)
        scores_overflow = np.full(f_cr.n_actions, -1.0, dtype=np.float32)
        scores_overflow[cr_ban_rows[0]] = 50.0  # unmasked overflow banned card has highest logit
        safe_cr_row = next(iter(_card_action_rows(f_cr, {safe_ids[0]})))
        scores_overflow[safe_cr_row] = 5.0
        picked = ov(0, f_cr, tok.encode(f_cr), scores_overflow, ())
        assert picked == safe_cr_row
    finally:
        hook.remove()


def test_analyze_plan_eval_ban_world_wilson_catalog_groups_and_hard_subset(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """Verify updated scripts/analyze_plan_eval.py reports:
    (1) standalone ban-world win rate & Wilson CI,
    (2) Act-3 door deck composition broken down by catalog discover_mechanic_groups (+ 'other'),
    (3) paired diff vs baseline on full dev AND --hard-seeds subset including exogenous ACCELERANT NOT offered."""
    import sys
    tools_dir = PY / "scripts"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import analyze_plan_eval as ape  # noqa: E402

    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "ban.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [{
            "id": 1, "name": "ban_set", "mode": "ban", "weight": 1.0,
            "mechanic_groups": [], "include_cards": [ce[c] for c in ban_ids],
        }],
    }), encoding="utf-8")

    groups = ape.load_catalog_mechanic_groups("SILENT", vocab=vocab, catalog=catalog)
    sample_group_cards = [next(iter(cards)) for _, cards in sorted(groups.items())]
    door_deck = [*sample_group_cards, ce[safe_ids[0]].upper(), "STRIKE_SILENT"]

    def _mk_row(idx: int, win: bool, *, offers: list[dict[str, Any]], plan: int | None = None) -> dict[str, Any]:
        r: dict[str, Any] = {
            "seed": f"S{idx:04d}",
            "seed_id": idx,
            "lineup": "SILENT",
            "ascension": 10,
            "win": win,
            "result": "win" if win else "loss",
            "card_reward_offers": offers,
            "act3_door_reached": True,
            "act3_door_deck": list(door_deck),
            "act3_door_deck_size": len(door_deck),
            "act3_door_plan": plan if plan is not None else 0,
            "act3_door_hp_frac": 0.75,
        }
        if plan is not None:
            r["final_plan"] = plan
            r["plan_switches"] = 0
            r["plan_history"] = []
            r["plan_ban_screens"] = 3
            r["plan_ban_actions_masked"] = 5
        return r

    cand_rows = [
        _mk_row(0, True, offers=[{"floor": 3, "act": 1, "cards": ["BLADE_DANCE"]}], plan=1),
        _mk_row(1, True, offers=[{"floor": 4, "act": 1, "cards": ["ACROBATICS"]}], plan=1),
        _mk_row(2, False, offers=[{"floor": 5, "act": 2, "cards": ["ACCELERANT"]}], plan=1),
        _mk_row(3, True, offers=[{"floor": 5, "act": 2, "cards": ["ACCELERANT"]}], plan=1),
    ]
    base_rows = [
        _mk_row(0, False, offers=[{"floor": 3, "act": 1, "cards": ["BLADE_DANCE", "ACCURACY"]}]),
        _mk_row(1, False, offers=[{"floor": 4, "act": 1, "cards": ["NOXIOUS_FUMES"]}]),
        _mk_row(2, True, offers=[{"floor": 5, "act": 2, "cards": ["ACCELERANT"]}]),
        _mk_row(3, True, offers=[{"floor": 5, "act": 2, "cards": ["ACCELERANT"]}]),
    ]

    # 1. Standalone ban-world report (base_rows=None) with Wilson CI + catalog mechanic groups
    rep_sa = ape.analyze_plan_eval(
        cand_rows, None, character="SILENT", plans_json=plan_file, vocab=vocab, catalog=catalog,
        hard_seeds=["S0000", "S0001"], hard_label="hard609",
    )
    assert rep_sa["standalone"] is True
    assert rep_sa["cand_summary"]["wins"] == 3 and rep_sa["cand_summary"]["games"] == 4
    assert 0.0 < rep_sa["cand_summary"]["wilson_lo_pct"] < rep_sa["cand_summary"]["win_rate_pct"] < rep_sa["cand_summary"]["wilson_hi_pct"] < 100.0
    assert rep_sa["plan_diagnostics"]["plan_ban_screens"] == 12
    assert rep_sa["plan_diagnostics"]["plan_ban_actions_masked"] == 20
    assert rep_sa["plan_diagnostics"]["final_plan_distribution"]["1"]["plan_mode"] == "ban"
    assert rep_sa["hard_subset"]["cand_summary"]["wins"] == 2 and rep_sa["hard_subset"]["cand_summary"]["games"] == 2
    if groups:
        mc = rep_sa["act3_door"]["cand_overall"]["mechanic_group_composition"]
        assert "other" in mc
        assert all(g in mc for g in groups)
    md_sa = ape.format_report_markdown(rep_sa, cand_label="no_poison")
    assert "95% Wilson CI" in md_sa
    assert "[ban]" in md_sa
    assert "Ban mask activity" in md_sa
    if groups:
        assert "Act-3 Door Deck Composition (Catalog Mechanic Groups)" in md_sa

    # 2. Paired report with --hard-seeds + exogenous ACCELERANT NOT offered slice
    rep_pair = ape.analyze_plan_eval(
        cand_rows, base_rows, character="SILENT", plans_json=plan_file, vocab=vocab, catalog=catalog,
        hard_seeds=["S0000", "S0001", "S0002"], hard_label="hard609",
    )
    assert rep_pair["standalone"] is False
    assert rep_pair["overall"]["pairs"] == 4
    assert rep_pair["overall"]["gained"] == 2 and rep_pair["overall"]["lost"] == 1
    assert rep_pair["accelerant_slice"]["missing"]["pairs"] == 2
    assert rep_pair["accelerant_slice"]["missing"]["gained"] == 2
    hs = rep_pair["hard_subset"]
    assert hs["label"] == "hard609"
    assert hs["overall"]["pairs"] == 3 and hs["overall"]["gained"] == 2 and hs["overall"]["lost"] == 1
    assert hs["accelerant_slice"]["missing"]["pairs"] == 2 and hs["accelerant_slice"]["missing"]["gained"] == 2
    md_pair = ape.format_report_markdown(rep_pair, cand_label="no_poison", base_label="baseline")
    assert "Hard-Seed Subset (`hard609`" in md_pair
    assert "hard609 `ACCELERANT` NOT offered" in md_pair


def test_learner_load_aligns_optimizer_fused_flag_to_target_device(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """Loading a checkpoint whose optimizer param_groups were saved with a mismatched fused flag
    (e.g. CPU-migrated fused=False loaded onto CUDA, or fused=True loaded onto CPU) must realign
    every param_group['fused'] to (device.type == 'cuda') before load_state_dict."""
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=1)
    ppo = PPOConfig(epochs=1, minibatch=32, micro_batch=16, bf16=False)

    net0 = SpireNet(tok.layout, mcfg, catalog)
    lr0 = Learner(net0, tok, ppo, device="cpu", fast=False)
    ckpt_path = tmp_path / "mismatched_fused.pt"
    lr0.save(ckpt_path)

    # Flip saved fused flag to simulate a cross-device checkpoint (CUDA-saved loaded on CPU).
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    for g in raw["optimizer"]["param_groups"]:
        g["fused"] = True
    torch.save(raw, ckpt_path)

    net1 = SpireNet(tok.layout, mcfg, catalog)
    lr1 = Learner(net1, tok, ppo, device="cpu", fast=False)
    lr1.load(ckpt_path)
    assert all(g.get("fused") is False for g in lr1.opt.param_groups)
    # Optimizer step must succeed cleanly on CPU without fused-kernel mismatch.
    for p in lr1.model.parameters():
        p.grad = torch.zeros_like(p)
    lr1.opt.step()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_migrated_plan1_3group_checkpoint_full_update_on_cuda(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    """Regression test (§20 ③): a CPU-migrated plan_slots=1 checkpoint with 3 optimizer param groups
    (plan_lr_mult=10, saved fused=False) must load onto a real CUDA Learner (fast=True) with all
    groups realigned to fused=True and complete a full learner.update() through _minibatch_fast
    (opt.found_inf + fused AdamW step) without error."""
    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    ce = vocab["card"].entries
    plan_file = tmp_path / "ban1.json"
    plan_file.write_text(json.dumps({
        "character": "SILENT",
        "plans": [{
            "id": 1, "name": "ban_set", "mode": "ban", "weight": 1.0,
            "mechanic_groups": [], "include_cards": [ce[c] for c in ban_ids],
        }],
    }), encoding="utf-8")

    tok = Tokenizer(vocab, TokenizerConfig(public_history=False, cycle_ban=True))
    mcfg0 = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=0)
    net0 = SpireNet(tok.layout, mcfg0, catalog)
    ppo0 = PPOConfig(epochs=1, minibatch=32, micro_batch=16, lr=1e-4, bf16=False)
    lr0 = Learner(net0, tok, ppo0, device="cpu", fast=False)

    # Generate 1 real rollout segment on plan_slots=0 to populate non-empty AdamW state (step/exp_avg/exp_avg_sq)
    offer_cids = [ban_ids[0], safe_ids[0], safe_ids[1]]
    segs0: list[Segment] = []
    store0 = RolloutStore(
        segs0.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=32, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999),
    )
    pol0 = TorchPolicy(net0, tok, mode="sample", temperature=1.0, use_graphs=False, seed=3)
    jobs0 = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"300000000{i:03d}") for i in range(8)]
    Actor([_ScriptedPlanHost(vocab, offer_cids, n_episodes=8)], pol0, tok, JobList(jobs0),
          ActorConfig(mode="train", max_batch=8), store=store0, catalog=catalog).run()
    assert segs0
    lr0.update(segs0)
    src_ckpt = tmp_path / "src_plan0.pt"
    lr0.save(src_ckpt)

    # CPU-migrate to plan_slots=1 with 3 optimizer param groups (plan_lr_mult=10.0) -> saved fused=False!
    pcfg = PlanConfig(file=str(plan_file), p_free=0.25, p_pivot=0.35, teach_bonus=0.0, commit_eps=0.0, plan_lr_mult=10.0)
    mcfg1 = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=1)
    net_cpu = SpireNet(tok.layout, mcfg1, catalog)
    ppo1 = PPOConfig(epochs=1, minibatch=32, micro_batch=16, lr=1e-4, bf16=True, plans=pcfg)
    lr_cpu = Learner(net_cpu, tok, ppo1, device="cpu", fast=False, plan_k=1)
    lr_cpu.load(src_ckpt, allow_config_change=True, migrate_plan=True)
    mig_ckpt = tmp_path / "migrated_plan1_cpu.pt"
    lr_cpu.save(mig_ckpt)

    raw_mig = torch.load(mig_ckpt, map_location="cpu", weights_only=True)
    assert len(raw_mig["optimizer"]["param_groups"]) == 3
    assert all(g.get("fused") is False for g in raw_mig["optimizer"]["param_groups"])

    # Collect ban-conditioned SampleBlock segments so CUDA fast path (_minibatch_fast) executes!
    segs1: list[Segment] = []
    store1 = RolloutStore(
        segs1.append, RoomIds.from_vocab(vocab),
        config=RolloutConfig(segment_len=32, keep_bootstrap_sample=True),
        rewards=RewardConfig(gamma=0.999),
    )
    pol1 = TorchPolicy(net_cpu, tok, mode="sample", temperature=1.0, use_graphs=False, seed=19)
    jobs1 = [EpisodeJob((vocab.id("character", "SILENT"),), "SILENT", 10, f"310000000{i:03d}") for i in range(12)]
    Actor([_ScriptedPlanHost(vocab, offer_cids, n_episodes=12)], pol1, tok, JobList(jobs1),
          ActorConfig(mode="train", max_batch=8), store=store1, catalog=catalog,
          plans=pcfg, plan_library=ban_lib, plan_seed=19).run()
    from spire.tokenize import SampleBlock
    blk_segs = [decode_segment(pack_segment(s)) for s in segs1]
    assert blk_segs and all(isinstance(s.samples, SampleBlock) for s in blk_segs)

    # Load into real CUDA Learner(fast=True) and run a full update through _minibatch_fast!
    net_gpu = SpireNet(tok.layout, mcfg1, catalog)
    lr_gpu = Learner(net_gpu, tok, ppo1, device="cuda:0", fast=True, graphs=False, compile_model=False, plan_k=1)
    lr_gpu.load(mig_ckpt, allow_config_change=True)
    assert len(lr_gpu.opt.param_groups) == 3
    assert all(g.get("fused") is True for g in lr_gpu.opt.param_groups)
    assert lr_gpu.opt.param_groups[2].get("plan") is True
    assert lr_gpu.opt.param_groups[2].get("lr_mult") == pytest.approx(10.0)

    before_plan_w = lr_gpu.model.plan_cond_emb.weight.detach().clone()
    m = lr_gpu.update(blk_segs)
    assert m["fast_path"] is True
    assert m["updates"] == 2 and m["version"] == 2
    assert m["nonfinite_skipped"] == 0
    assert m["plan_lr"] == pytest.approx(1e-3)
    assert not torch.equal(lr_gpu.model.plan_cond_emb.weight.detach(), before_plan_w)


def test_plan_ban_overflow_override_updates_habit_override_last(
    synth_vc: tuple[Vocab, Catalog],
) -> None:
    """When _PlanBanOverflowOverride redirects an overflowed ban-card pick, it must update
    HabitOverride.last[env_id] so HabitRecorder.observe never raises 'override memory out of step'."""
    from spire.habit import HabitOverride, HabitRecorder
    from spire.habit_eval import PlanSelectorController, _PlanBanOverflowOverride

    vocab, catalog = synth_vc
    ban_lib, ban_ids, safe_ids = _synth_ban_lib(vocab, catalog)
    tok = Tokenizer(vocab, TokenizerConfig(public_history=False, cycle_ban=True))
    mcfg = ModelConfig(d_model=32, n_heads=2, n_layers=1, d_ff=64, d_id=8, d_cond=8, d_static=16, plan_slots=1)
    net = SpireNet(tok.layout, mcfg, catalog)
    ctl = PlanSelectorController(net, tok, plan_fixed=1, plan_slots=1, plan_lib=ban_lib, device="cpu")
    ov = HabitOverride("baseline", vocab, catalog)
    rec = HabitRecorder(ov)
    ban_ov = _PlanBanOverflowOverride(ov, ctl, ban_lib)

    # Construct a CARD_REWARD frame offering a banned card and safe cards.
    f = _mk_card_reward(vocab, [ban_ids[0], safe_ids[0], safe_ids[1]], deck_count=15, include_skip=True)
    ban_rows = ban_lib.ban_action_rows(f, (), 1)
    assert len(ban_rows) == 1
    ban_row = ban_rows[0]
    safe_row = next(r for r in range(f.n_actions) if r != ban_row)
    sample = tok.encode(f)
    # Simulate slot overflow: scores[ban_row] is still highest (not masked to -inf).
    scores = np.full(f.n_actions, -1.0, dtype=np.float32)
    scores[ban_row] = 5.0
    scores[safe_row] = 2.0
    picked = ban_ov(0, f, sample, scores, ())
    assert picked == safe_row
    assert ov.last[0][3] == safe_row and ov.last[0][4] == "plan_ban"
    # HabitRecorder.observe must accept the redirected action without assertion error.
    rec.observe(0, f, picked)
