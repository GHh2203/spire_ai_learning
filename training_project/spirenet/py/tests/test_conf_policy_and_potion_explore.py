"""Tests for learner.confident_policy_only and ppo.potion_exploration / potion_exploration_rooms."""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, TorchPolicy
from spire.distributions import (
    DEFAULT_POTION_EXPLORATION_ROOMS,
    batch_potion_mask,
    choice_uniform_probs_numpy,
    exploration_table,
    potion_mix_log_probs,
    resolve_room_ids,
)
from spire.learner import Learner, PPOConfig, _Accum
from spire.metrics import read_jsonl
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, parse_frame
from spire.rewards import Facts, RoomIds
from spire.rollout import EpisodeMeta, GAEConfig, RolloutConfig, RolloutStore, Segment, SegmentEnd, build_batch
from spire.schema import (
    ActionCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    ItemZone,
    Kind,
    MsgType,
    PotionCol,
    Result,
    SeatCol,
    Table,
    Verb,
    Zone,
)
from spire.synth import DEFAULT_ROWS, FakeHost, FakeHostConfig, FrameBuilder
from spire.tokenize import CYCLE_BAN_SLOTS, BatchShape, Ent, Sample, SampleBlock, Tokenizer, TokenizerConfig
from spire.train import (
    Supervisor,
    TrainConfig,
    build,
    check_confident,
    check_potion_exploration,
    config_dict,
    load_config,
)
from spire.trainstep import C_BTEMP, C_COMBAT, C_POL, C_POTEPS, C_VALID, DEN_COLS, NF, PF_COLS, MicroStepper, _Res
from spire.vocab import Vocab, make_synthetic_vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32)
TINY_HLG = ModelConfig(
    d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32,
    value_bins=16, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.1,
)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def vocab() -> Vocab:
    return Vocab(make_synthetic_vocab())


@pytest.fixture(scope="module")
def tok(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))


def _make_frame(
    vocab: Vocab,
    *,
    kind: Kind,
    in_combat: bool,
    room_name: str,
    n_use_potions: int = 0,
    include_discard_potion: bool = False,
    n_play_cards: int = 2,
    seed: int = 0,
) -> Frame:
    """Build a minimal valid v1 OBS frame with controlled room type, combat flag, and action verbs."""
    fb = FrameBuilder(MsgType.OBS)
    fb.vocab_hash = vocab.hash
    fb.catalog_hash = 0
    fb.episode_id = 1
    fb.step_id = seed
    fb.glob[G.KIND] = int(kind)
    fb.glob[G.N_SEATS] = 1
    fb.glob[G.ACTING_SEAT] = 0
    fb.glob[G.ACT_INDEX] = 0
    fb.glob[G.ACT_ID] = 2
    fb.glob[G.ACT_FLOOR] = 5
    fb.glob[G.TOTAL_FLOOR] = 5
    fb.glob[G.ROOM_TYPE] = vocab.id("enum:RoomType", room_name)
    fb.glob[G.IN_COMBAT] = 1 if in_combat else 0
    fb.glob[G.PLAYERS_ALIVE] = 1

    def add_row(t: Table, row: np.ndarray) -> int:
        return fb.extend(t, row[None, :]).start

    # Seat 0 + Player creature + Enemy creature (if in combat)
    cre_p = DEFAULT_ROWS[Table.CREATURES].copy()
    cre_p[CreatureCol.KIND] = int(CreatureKind.PLAYER)
    cre_p[CreatureCol.SEAT] = 0
    cre_p[CreatureCol.MODEL_ID] = 2
    cre_p[CreatureCol.HP] = 60
    cre_p[CreatureCol.MAX_HP] = 80
    cre_p[CreatureCol.ALIVE] = 1
    p_row = add_row(Table.CREATURES, cre_p)

    e_row = -1
    if in_combat:
        cre_e = DEFAULT_ROWS[Table.CREATURES].copy()
        cre_e[CreatureCol.KIND] = int(CreatureKind.ENEMY)
        cre_e[CreatureCol.SEAT] = -1
        cre_e[CreatureCol.POS] = 0
        cre_e[CreatureCol.MODEL_ID] = 3
        cre_e[CreatureCol.HP] = 45
        cre_e[CreatureCol.MAX_HP] = 45
        cre_e[CreatureCol.ALIVE] = 1
        cre_e[CreatureCol.HITTABLE] = 1
        e_row = add_row(Table.CREATURES, cre_e)

    seat = DEFAULT_ROWS[Table.SEATS].copy()
    seat[SeatCol.SEAT] = 0
    seat[SeatCol.CHARACTER_ID] = 2
    seat[SeatCol.CREATURE_ROW] = p_row
    seat[SeatCol.PRIVATE_VISIBLE] = 1
    seat[SeatCol.ALIVE] = 1
    seat[SeatCol.HP] = 60
    seat[SeatCol.MAX_HP] = 80
    seat[SeatCol.ENERGY] = 3
    seat[SeatCol.MAX_ENERGY] = 3
    seat[SeatCol.POTION_SLOTS] = 3
    add_row(Table.SEATS, seat)

    if kind == Kind.COMBAT:
        for i in range(n_play_cards):
            c = DEFAULT_ROWS[Table.CARDS].copy()
            c[CardCol.ZONE] = int(Zone.HAND)
            c[CardCol.SEAT] = 0
            c[CardCol.POS] = i
            c[CardCol.CARD_ID] = 2 + i + (seed % 5)
            c[CardCol.COUNT] = 1
            c[CardCol.ENERGY_COST] = 1
            c_row = add_row(Table.CARDS, c)
            act = DEFAULT_ROWS[Table.ACTIONS].copy()
            act[ActionCol.VERB] = int(Verb.PLAY_CARD)
            act[ActionCol.SEAT] = 0
            act[ActionCol.SRC_TABLE] = int(Table.CARDS)
            act[ActionCol.SRC_ROW] = c_row
            act[ActionCol.TGT_ROW] = e_row
            add_row(Table.ACTIONS, act)

        n_pots_needed = max(n_use_potions, 1 if include_discard_potion else 0)
        pot_rows = []
        for i in range(n_pots_needed):
            pot = DEFAULT_ROWS[Table.POTIONS].copy()
            pot[PotionCol.SEAT] = 0
            pot[PotionCol.ZONE] = int(ItemZone.OWNED)
            pot[PotionCol.SLOT] = i
            pot[PotionCol.POTION_ID] = 2 + i
            pot_rows.append(add_row(Table.POTIONS, pot))

        for i in range(n_use_potions):
            act = DEFAULT_ROWS[Table.ACTIONS].copy()
            act[ActionCol.VERB] = int(Verb.USE_POTION)
            act[ActionCol.SEAT] = 0
            act[ActionCol.SRC_TABLE] = int(Table.POTIONS)
            act[ActionCol.SRC_ROW] = pot_rows[i]
            act[ActionCol.TGT_ROW] = e_row if i % 2 == 0 else -1
            add_row(Table.ACTIONS, act)

        if include_discard_potion:
            act = DEFAULT_ROWS[Table.ACTIONS].copy()
            act[ActionCol.VERB] = int(Verb.DISCARD_POTION)
            act[ActionCol.SEAT] = 0
            act[ActionCol.SRC_TABLE] = int(Table.POTIONS)
            act[ActionCol.SRC_ROW] = pot_rows[0]
            add_row(Table.ACTIONS, act)

        end_act = DEFAULT_ROWS[Table.ACTIONS].copy()
        end_act[ActionCol.VERB] = int(Verb.END_TURN)
        end_act[ActionCol.SEAT] = 0
        add_row(Table.ACTIONS, end_act)
    elif kind == Kind.CARD_SELECT:
        for i in range(3):
            c = DEFAULT_ROWS[Table.CARDS].copy()
            c[CardCol.ZONE] = int(Zone.CHOICE)
            c[CardCol.SEAT] = 0
            c[CardCol.POS] = i
            c[CardCol.CARD_ID] = 2 + i
            c[CardCol.COUNT] = 1
            c_row = add_row(Table.CARDS, c)
            act = DEFAULT_ROWS[Table.ACTIONS].copy()
            act[ActionCol.VERB] = int(Verb.SELECT_CARD)
            act[ActionCol.SEAT] = 0
            act[ActionCol.SRC_TABLE] = int(Table.CARDS)
            act[ActionCol.SRC_ROW] = c_row
            add_row(Table.ACTIONS, act)
    else:
        for i in range(2):
            act = DEFAULT_ROWS[Table.ACTIONS].copy()
            act[ActionCol.VERB] = int(Verb.SKIP if i == 0 else Verb.PROCEED)
            act[ActionCol.SEAT] = 0
            act[ActionCol.AUX] = i
            add_row(Table.ACTIONS, act)

    return parse_frame(fb.build(hashes=False))


def _collect_segments(vocab: Vocab, tok: Tokenizer, seed: int = 0, n_decisions: int = 1200) -> list[Segment]:
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64), beh_temp=True)
    hosts = [FakeHost(vocab, seed=seed + i, config=FakeHostConfig(mean_decisions=40, hashes=False, abort_prob=0.0))
             for i in range(6)]
    torch.manual_seed(seed)
    pol = TorchPolicy(SpireNet(tok.layout, TINY), tok, seed=seed)
    Actor(hosts, pol, tok, EpisodeSampler(EpisodeDist(), vocab, seed), ActorConfig(max_batch=32), store=store).run(
        max_decisions=n_decisions
    )
    assert sum(len(s) for s in segs) >= 250
    return segs


# =========================================================================== 1. Feature 1: confident_policy_only


def test_confident_policy_only_false_bit_identical_and_config_roundtrip(
    vocab: Vocab, tok: Tokenizer, tmp_path: Path
) -> None:
    # Config omission when default False, roundtrip when True
    off = build(TrainConfig, {"run_name": "x"})
    assert off.learner.confident_policy_only is False
    assert "confident_policy_only" not in config_dict(off)["learner"]

    on = build(TrainConfig, {"run_name": "x", "learner": {
        "confident_keep": 0.25, "confident_tau": 0.9, "confident_policy_only": True,
    }})
    check_confident(on)
    d = config_dict(on)
    assert d["learner"]["confident_policy_only"] is True
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(d), encoding="utf-8")
    loaded = load_config(p)
    assert loaded.learner.confident_policy_only is True
    assert loaded.learner.confident_keep == 0.25

    # Harmless no-op when confident_keep == 1.0 and confident_policy_only == True
    noop = build(TrainConfig, {"run_name": "x", "learner": {"confident_keep": 1.0, "confident_policy_only": True}})
    check_confident(noop)

    # Reject non-bool
    with pytest.raises(AssertionError, match="confident_policy_only"):
        check_confident(build(TrainConfig, {"run_name": "x", "learner": {"confident_policy_only": 1}}))  # type: ignore[arg-type]

    # Bit-identity: keep=1.0 with confident_policy_only=True vs False, and keep=0.3 with confident_policy_only=False
    segs = _collect_segments(vocab, tok, seed=11, n_decisions=700)
    for s in segs:
        s.logp = np.where(np.arange(len(s)) % 2 == 0, np.float32(math.log(0.98)), np.float32(math.log(0.4)))

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(0)
        base_net = SpireNet(tok.layout, TINY)
        ppo = PPOConfig(epochs=1, minibatch=256, micro_batch=128, seed=7, bf16=False)

        lr_base = Learner(copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False,
                          confident_keep=1.0, confident_policy_only=False)
        lr_noop = Learner(copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False,
                          confident_keep=1.0, confident_policy_only=True)
        m_base = lr_base.update(segs)
        m_noop = lr_noop.update(segs)
        for k in ("time_prep", "time_train", "samples_per_s", "lag_s"):
            m_base.pop(k, None)
            m_noop.pop(k, None)
        assert m_base == m_noop
        assert "conf_policy_only" not in m_noop and "conf_pol_kept" not in m_noop
        for pa, pb in zip(lr_base.model.state_dict().values(), lr_noop.model.state_dict().values()):
            assert torch.equal(pa, pb)

        # confident_policy_only=False with keep < 1 does not emit conf_policy_only / conf_pol_kept
        lr_drop = Learner(copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False,
                          confident_keep=0.3, confident_tau=0.95, confident_seed=5, confident_policy_only=False)
        m_drop = lr_drop.update(segs)
        assert "conf_policy_only" not in m_drop and "conf_pol_kept" not in m_drop
        assert m_drop["kept"] + m_drop["conf_dropped"] == m_drop["samples"]
        assert m_drop["conf_dropped"] > 0
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("value_bins", [0, 16])
def test_confident_policy_only_gradients_exact_scalar_and_hlgauss(
    vocab: Vocab, tok: Tokenizer, value_bins: int
) -> None:
    """With confident_policy_only=True:
    - Value head (both scalar and HL-Gauss) and aux heads (pwin, floors, hp) receive gradients matching
      confident_keep=1.0 within < 1e-6;
    - Policy head and ALL parameters receive gradients matching manually zeroing pol_mask on ~pol_keep rows
      within < 1e-6;
    - Metrics report conf_policy_only=True, kept=n, conf_dropped=count(~pol_keep), conf_pol_kept=count(pol & pol_keep).
    """
    mcfg = TINY_HLG if value_bins else TINY
    segs = _collect_segments(vocab, tok, seed=21, n_decisions=700)
    # Mark ~60% of rows confident (>= 0.9) and ~40% non-confident, keeping some single-action rows too
    for si, s in enumerate(segs):
        rng = np.random.default_rng(100 + si)
        hi = rng.random(len(s)) < 0.6
        s.logp = np.where(hi, np.log(rng.uniform(0.95, 0.999, len(s))),
                          np.log(rng.uniform(0.1, 0.6, len(s)))).astype(np.float32)

    rb = build_batch(segs, GAEConfig(), 0, with_samples=True)
    n = len(rb)
    exempt = (int(Kind.MAP),)
    ppo = PPOConfig(
        epochs=1, minibatch=n * 2, micro_batch=128, seed=13, bf16=False, grad_clip=1e9,
        ent_coef=0.02, vf_coef=0.5, aux_win=0.1, aux_floors=0.1, aux_hp=0.1,
        uniform_kl_by_kind=((int(Kind.COMBAT), 0.05),),
    )

    def run_and_capture_grads(lr: Learner, manual_pol_keep: np.ndarray | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        captured: dict[str, torch.Tensor] = {}
        orig_step = lr.opt.step

        def capture_step(*args: Any, **kwargs: Any) -> Any:
            for name, p in lr.model.named_parameters():
                if p.requires_grad:
                    captured[name] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
            return orig_step(*args, **kwargs)

        lr.opt.step = capture_step  # type: ignore[method-assign]
        if manual_pol_keep is not None:
            orig_tensors = lr._tensors

            def masked_tensors(*args: Any, **kwargs: Any) -> Any:
                tens = orig_tensors(*args, **kwargs)
                tens.pol_mask = tens.pol_mask & torch.as_tensor(manual_pol_keep, device=lr.device, dtype=torch.bool)
                return tens

            lr._tensors = masked_tensors  # type: ignore[method-assign]
        metrics = lr.update(segs)
        return captured, metrics

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(42)
        base_net = SpireNet(tok.layout, mcfg)

        lr_full = Learner(copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False, confident_keep=1.0)
        lr_pol_only = Learner(
            copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False,
            confident_keep=0.25, confident_tau=0.9, confident_seed=99,
            confident_exempt_kinds=exempt, confident_policy_only=True,
        )
        kept_rows, conf = lr_pol_only._kept_rows(rb)
        assert conf is not None and 0 < len(kept_rows) < n
        pol_keep = np.zeros(n, bool)
        pol_keep[kept_rows] = True
        assert int(((rb.n_legal > 1) & ~pol_keep).sum()) > 0, "need dropped policy rows"

        lr_manual = Learner(copy.deepcopy(base_net), tok, ppo, device="cpu", fast=False, confident_keep=1.0)

        g_full, m_full = run_and_capture_grads(lr_full)
        g_po, m_po = run_and_capture_grads(lr_pol_only)
        g_man, m_man = run_and_capture_grads(lr_manual, manual_pol_keep=pol_keep)

        # 1. Value head (scalar or HL-Gauss) and aux head (pwin/floors/hp) match confident_keep=1.0 to < 1e-6!
        val_aux_prefixes = ("value_head.", "val_dist.", "aux_head.")
        checked_val_aux = 0
        for name in g_full:
            if name.startswith(val_aux_prefixes):
                diff = float((g_po[name] - g_full[name]).abs().max())
                assert diff < 1e-6, (name, diff)
                checked_val_aux += 1
        assert checked_val_aux == 8

        # 2. EVERY parameter gradient (policy head + trunk + value/aux heads) matches manual pol_mask zeroing!
        policy_diff_vs_full = 0.0
        for name in g_po:
            diff_man = float((g_po[name] - g_man[name]).abs().max())
            assert diff_man < 1e-6, (name, diff_man)
            if name.startswith("act_score."):
                policy_diff_vs_full = max(policy_diff_vs_full, float((g_po[name] - g_full[name]).abs().max()))
        assert policy_diff_vs_full > 1e-5, "policy gradients must actually differ when confident rows are dropped"

        # 3. Value/aux losses & EV match full; policy losses & PPO stats match manual pol_mask zeroing
        for k in ("loss_v", "loss_win", "loss_floors", "loss_hp", "explained_variance"):
            assert m_po[k] == pytest.approx(m_full[k], rel=0.0, abs=1e-6), (k, m_po[k], m_full[k])
        for k in ("loss_pi", "loss_ent_bonus", "loss_uniform_ce", "approx_kl", "clipfrac", "ratio_dev",
                  "first_minibatch_kl"):
            assert m_po[k] == pytest.approx(m_man[k], rel=0.0, abs=1e-6), (k, m_po[k], m_man[k])

        # 4. Exact telemetry fields
        assert m_po["conf_policy_only"] is True
        assert m_po["kept"] == n
        assert m_po["conf_dropped"] == n - len(kept_rows) > 0
        assert m_po["conf_pol_kept"] == int(((rb.n_legal > 1) & pol_keep).sum())
        assert m_po["conf_taken"] == int(conf.sum())
        assert m_po["conf_exempt_kept"] == int((conf & np.isin(rb.kinds, exempt)).sum())
    finally:
        torch.set_num_threads(threads)


@pytest.mark.parametrize("hl_gauss", [False, True])
def test_confident_policy_only_trainstep_microbody_cpu(hl_gauss: bool) -> None:
    """Direct MicroStepper._body check on CPU: C_POL=0 with C_VALID=1 zeroes policy terms/stats while keeping
    value (scalar and HL-Gauss) and aux gradients identical to C_POL=1."""
    class _StaticHeads(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor(
                [[1.5, -0.5, 0.2], [-0.3, 1.1, 0.4], [0.8, -1.2, 0.5], [-torch.inf, -torch.inf, -torch.inf]]
            ))
            self.value = torch.nn.Parameter(torch.tensor([0.2, 0.5, -0.1, 0.0]))
            self.value_logits = torch.nn.Parameter(torch.randn(4, 8))
            self.pwin = torch.nn.Parameter(torch.tensor([0.1, -0.2, 0.3, 0.0]))
            self.floors = torch.nn.Parameter(torch.tensor([0.4, 0.3, 0.2, 0.0]))
            self.hp = torch.nn.Parameter(torch.tensor([0.9, 0.7, 0.5, 0.0]))
            self.register_buffer("val_edges", torch.linspace(-0.5, 2.5, 9))

        def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            out = {
                "logits": self.logits,
                "value": self.value,
                "pwin_logit": self.pwin,
                "floors_pred": self.floors,
                "hp_pred": self.hp,
            }
            if hl_gauss:
                out["value_logits"] = self.value_logits
            return out

    torch.manual_seed(0)
    base_model = _StaticHeads()

    def run_body(pol_vec: list[float]) -> tuple[dict[str, torch.Tensor], _Accum, torch.Tensor]:
        m = copy.deepcopy(base_model)
        cfg = PPOConfig(ent_coef=0.02, vf_coef=0.5, aux_win=0.1, aux_floors=0.1, aux_hp=0.1,
                        uniform_kl_by_kind=((int(Kind.COMBAT), 0.05),))
        st = MicroStepper.__new__(MicroStepper)
        st.model, st.fwd, st.cfg, st.autocast, st.tempered = m, m, cfg, False, False
        st._choice_verb_slot = 0
        st._exploration = None
        st._uniform_kl = torch.from_numpy(exploration_table(cfg.uniform_kl_by_kind))
        st._hl_gauss = hl_gauss
        if hl_gauss:
            st._val_edges = m.val_edges
            st._val_vmin, st._val_vmax, st._val_sigma = -0.5, 2.5, 0.2
        st.acc = _Accum(torch.device("cpu"))
        st.den = torch.tensor([max(1.0, sum(pol_vec)), 3.0, 3.0, 3.0, 3.0, 1.0, 1.0], dtype=torch.float32)
        st.mb_kl = torch.zeros(())
        pf = torch.zeros(4, NF)
        pf[:, PF_COLS.index("logp_b")] = torch.tensor([-0.6, -0.4, -0.9, 0.0])
        pf[:, PF_COLS.index("logp_ref")] = pf[:, PF_COLS.index("logp_b")]
        pf[:, PF_COLS.index("adv")] = torch.tensor([1.0, -0.7, 0.5, 0.0])
        pf[:, PF_COLS.index("ret")] = torch.tensor([0.8, 0.1, 0.4, 0.0])
        pf[:, PF_COLS.index("v_old")] = torch.tensor([0.2, 0.5, -0.1, 0.0])
        pf[:, C_POL] = torch.tensor(pol_vec)
        pf[:, PF_COLS.index("ent_coef")] = 0.02
        pf[:, PF_COLS.index("log_legal")] = math.log(3.0)
        pf[:3, PF_COLS.index("win")] = torch.tensor([1.0, 0.0, 1.0])
        pf[:3, PF_COLS.index("win_mask")] = 1.0
        pf[:3, PF_COLS.index("floors")] = torch.tensor([0.3, 0.2, 0.1])
        pf[:3, PF_COLS.index("hp")] = torch.tensor([0.8, 0.6, 0.4])
        pf[:3, PF_COLS.index("hp_mask")] = 1.0
        pf[:3, C_VALID] = 1.0
        pf[:, PF_COLS.index("t_keep")] = 1.0
        pf[:, C_BTEMP] = 1.0
        pf[:3, C_COMBAT] = 1.0
        pi = torch.tensor([[0, int(Kind.COMBAT)], [1, int(Kind.COMBAT)], [2, int(Kind.COMBAT)], [0, 0]])
        views = {
            "raw": torch.zeros(12, 1, dtype=torch.int16),
            "rel": torch.zeros(12, 3, dtype=torch.int64),
            "dest": torch.arange(4, 16),
            "act_mask": torch.isfinite(m.logits),
            "tok_mask": torch.ones(4, 1, dtype=torch.bool),
            "kid_mask": torch.empty(0, dtype=torch.bool),
            "var_mask": torch.empty(0, dtype=torch.bool),
        }
        st._body(_Res(BatchShape(4, 1, 3, 0, 0, 0, 12), torch.empty(0), views, pf, pi))
        grads = {k: torch.zeros_like(p) if p.grad is None else p.grad.clone() for k, p in m.named_parameters()}
        return grads, st.acc, st.mb_kl.clone()

    g_all, acc_all, _ = run_body([1.0, 1.0, 1.0, 0.0])
    g_sub, acc_sub, kl_sub = run_body([1.0, 0.0, 1.0, 0.0])  # row 1 dropped from policy only

    # Row 1 has ZERO logit gradient (excluded from loss_pi, bonus, uniform_ce), rows 0 & 2 non-zero
    assert torch.equal(g_sub["logits"][1], torch.zeros(3))
    assert float(g_sub["logits"][0].abs().sum()) > 0 and float(g_sub["logits"][2].abs().sum()) > 0
    # Value (scalar or HL-Gauss) and all aux head grads are IDENTICAL on all 3 rows!
    for k in ("value", "value_logits", "pwin", "floors", "hp"):
        torch.testing.assert_close(g_sub[k], g_all[k], rtol=0.0, atol=1e-6)
    # n_pol counts only rows 0 and 2 (2 instead of 3), and combat policy samples = 2
    assert float(acc_all.n_pol) == 3.0 and float(acc_sub.n_pol) == 2.0
    assert float(acc_sub.n_c) == 2.0 and float(kl_sub) >= 0.0


def test_confident_policy_only_threads_end_to_end(tmp_path: Path) -> None:
    from test_train import small_config

    d = config_dict(small_config(tmp_path, "conf-po-thr", topology="threads", max_updates=2))
    d["learner"]["confident_keep"] = 0.2
    d["learner"]["confident_tau"] = 0.4
    d["learner"]["confident_policy_only"] = True
    cfg = build(TrainConfig, d)
    assert Supervisor(cfg).run() == 0
    rows = [r for r in read_jsonl(cfg.run_dir / "metrics.jsonl") if r["kind"] == "learner"]
    assert [r["version"] for r in rows] == [1, 2]
    for r in rows:
        assert r["conf_policy_only"] is True
        assert r["kept"] == r["samples"]
        assert 0 <= r["conf_dropped"] <= r["conf_taken"] <= r["samples"]
        assert 0 <= r["conf_pol_kept"] <= r["samples"]
    assert sum(r["conf_dropped"] for r in rows) > 0
    on_disk = json.loads((cfg.run_dir / "config.json").read_text(encoding="utf-8"))["learner"]
    assert on_disk["confident_policy_only"] is True


# =========================================================================== 2. Feature 2: potion_exploration


def test_potion_exploration_off_bit_identical_and_config_roundtrip(
    vocab: Vocab, tok: Tokenizer, tmp_path: Path
) -> None:
    # Default OFF omitted from PPOConfig.to_dict() and config_dict(cfg)
    ppo_off = PPOConfig()
    assert ppo_off.potion_exploration == 0.0
    assert ppo_off.potion_exploration_rooms == DEFAULT_POTION_EXPLORATION_ROOMS == ("Elite", "Boss")
    assert "potion_exploration" not in ppo_off.to_dict()
    assert "potion_exploration_rooms" not in ppo_off.to_dict()

    cfg_off = build(TrainConfig, {"run_name": "x"})
    d_off = config_dict(cfg_off)
    assert "potion_exploration" not in d_off["ppo"]
    assert "potion_exploration_rooms" not in d_off["ppo"]

    # Non-default roundtrip through config.json and checkpoint save/load
    cfg_on = build(TrainConfig, {
        "run_name": "x",
        "ppo": {"potion_exploration": 0.15, "potion_exploration_rooms": ["Boss"]},
    })
    assert check_potion_exploration(cfg_on, vocab) == (vocab.id("enum:RoomType", "Boss"),)
    d_on = config_dict(cfg_on)
    assert d_on["ppo"]["potion_exploration"] == 0.15
    assert d_on["ppo"]["potion_exploration_rooms"] == ["Boss"]
    p = tmp_path / "cfg.json"
    p.write_text(json.dumps(d_on), encoding="utf-8")
    loaded = load_config(p)
    assert loaded.ppo.potion_exploration == 0.15
    assert loaded.ppo.potion_exploration_rooms == ("Boss",)

    # Default rooms omitted even when potion_exploration > 0, and round-trips cleanly
    cfg_def_rooms = build(TrainConfig, {"run_name": "x", "ppo": {"potion_exploration": 0.1}})
    d_dr = config_dict(cfg_def_rooms)
    assert d_dr["ppo"]["potion_exploration"] == 0.1
    assert "potion_exploration_rooms" not in d_dr["ppo"]
    assert build(TrainConfig, d_dr).ppo.potion_exploration_rooms == ("Elite", "Boss")

    # Checkpoint save/load roundtrip with potion_exploration > 0
    torch.manual_seed(0)
    lr1 = Learner(SpireNet(tok.layout, TINY), tok, cfg_on.ppo, device="cpu", fast=False)
    ck = tmp_path / "ckpt.pt"
    lr1.save(ck)
    lr2 = Learner(SpireNet(tok.layout, TINY), tok, cfg_on.ppo, device="cpu", fast=False)
    lr2.load(ck)

    # Validation errors
    for bad_eps in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(AssertionError, match="potion_exploration"):
            PPOConfig(potion_exploration=bad_eps)
    with pytest.raises(AssertionError, match="non-empty"):
        PPOConfig(potion_exploration=0.1, potion_exploration_rooms=())
    with pytest.raises(AssertionError, match="duplicate"):
        PPOConfig(potion_exploration=0.1, potion_exploration_rooms=("Elite", "Elite"))
    with pytest.raises(ValueError, match="unknown enum:RoomType"):
        resolve_room_ids(vocab, ("Elite", "NotARoom"))
    with pytest.raises(ValueError, match="unknown enum:RoomType"):
        check_potion_exploration(build(TrainConfig, {
            "run_name": "x", "ppo": {"potion_exploration": 0.1, "potion_exploration_rooms": ["BogusRoom"]},
        }), vocab)
    with pytest.raises(AssertionError, match="actor.temperature"):
        check_potion_exploration(build(TrainConfig, {
            "run_name": "x", "actor": {"temperature": 0.5}, "ppo": {"potion_exploration": 0.1},
        }), vocab)
    with pytest.raises(AssertionError, match="potion_exploration"):
        TorchPolicy(SpireNet(tok.layout, TINY), tok, mode="greedy", potion_exploration=0.1)

    # Bit-identity when potion_exploration == 0.0
    frames = [
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Elite", n_use_potions=2, seed=1),
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=1, seed=2),
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Monster", n_use_potions=2, seed=3),
    ]
    samples = [tok.encode(f) for f in frames]
    n_act = np.array([f.n_actions for f in frames], np.int64)
    torch.manual_seed(0)
    net = SpireNet(tok.layout, TINY)
    p0 = TorchPolicy(copy.deepcopy(net), tok, seed=7)
    p1 = TorchPolicy(copy.deepcopy(net), tok, seed=7, potion_exploration=0.0)
    o0 = p0.finish(p0.launch(samples, n_act))
    o1 = p1.finish(p1.launch(samples, n_act))
    assert np.array_equal(o0.actions, o1.actions)
    assert np.array_equal(o0.logp, o1.logp)
    assert np.array_equal(o0.value, o1.value)
    assert o0.pot_active is None and o1.pot_active is None


@pytest.mark.parametrize("combat_temp", [1.0, 0.5])
@pytest.mark.parametrize("expl_by_kind", [(), ((int(Kind.COMBAT), 0.1),)])
def test_potion_exploration_scope_exact_formula_and_sampling(
    vocab: Vocab, tok: Tokenizer, combat_temp: float, expl_by_kind: tuple[tuple[int, float], ...]
) -> None:
    """Verify potion exploration boosts ONLY legal Verb.USE_POTION rows in Elite/Boss COMBAT frames,
    leaves Monster rooms, non-combat, CARD_SELECT, DISCARD_POTION-only, and zero-potion frames untouched,
    works alongside combat_temperature != 1.0 and exploration_by_kind, and matches hand-computed log q(a)."""
    eps_pot = 0.25
    frames = [
        # 0: Elite COMBAT, 2 legal USE_POTION -> ACTIVE (u_potion = 1/2 each)
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Elite", n_use_potions=2, seed=10),
        # 1: Boss COMBAT, 1 legal USE_POTION + 1 DISCARD_POTION -> ACTIVE (u_potion = 1 on USE_POTION only)
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=1,
                    include_discard_potion=True, seed=11),
        # 2: Boss COMBAT, 0 USE_POTION (DISCARD_POTION only) -> INACTIVE
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=0,
                    include_discard_potion=True, seed=12),
        # 3: Monster COMBAT, 2 legal USE_POTION -> INACTIVE (wrong room)
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Monster", n_use_potions=2, seed=13),
        # 4: Elite CARD_SELECT (in_combat=True) -> INACTIVE (not Kind.COMBAT)
        _make_frame(vocab, kind=Kind.CARD_SELECT, in_combat=True, room_name="Elite", seed=14),
        # 5: Boss MAP (in_combat=False) -> INACTIVE (non-combat)
        _make_frame(vocab, kind=Kind.MAP, in_combat=False, room_name="Boss", seed=15),
    ]
    want_active = np.array([True, True, False, False, False, False])
    samples = [tok.encode(f) for f in frames]
    enc = tok.encode_batch(frames, sort=False)
    n_act = np.array([f.n_actions for f in frames], np.int64)

    torch.manual_seed(5)
    net = SpireNet(tok.layout, TINY)
    pol_base = TorchPolicy(
        copy.deepcopy(net), tok, seed=9,
        combat_temperature=combat_temp, exploration_by_kind=expl_by_kind, potion_exploration=0.0,
    )
    pol_pot = TorchPolicy(
        copy.deepcopy(net), tok, seed=9,
        combat_temperature=combat_temp, exploration_by_kind=expl_by_kind, potion_exploration=eps_pot,
    )
    pol_pot_enc = TorchPolicy(
        copy.deepcopy(net), tok, seed=9,
        combat_temperature=combat_temp, exploration_by_kind=expl_by_kind, potion_exploration=eps_pot,
    )

    out_base = pol_base.finish(pol_base.launch(samples, n_act))
    out_pot = pol_pot.finish(pol_pot.launch(samples, n_act))
    out_enc = pol_pot_enc.finish(pol_pot_enc.launch_encoded(enc, 0, len(frames), n_act))

    # launch and launch_encoded must agree bit-for-bit
    assert np.array_equal(out_pot.actions, out_enc.actions)
    assert np.array_equal(out_pot.logp, out_enc.logp)
    assert out_pot.pot_active is not None and out_enc.pot_active is not None
    assert np.array_equal(out_pot.pot_active, want_active)
    assert np.array_equal(out_enc.pot_active, want_active)

    assert out_base.logp_all is not None and out_pot.logp_all is not None and out_base.logits is not None
    verb_slot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)

    for i, (f, s) in enumerate(zip(frames, samples)):
        na = f.n_actions
        p_base = np.exp(out_base.logp_all[i, :na].astype(np.float64))
        p_pot = np.exp(out_pot.logp_all[i, :na].astype(np.float64))
        assert p_pot.sum() == pytest.approx(1.0, abs=1e-6)
        verbs = s.raw[sum(s.counts[:3]):, verb_slot]
        is_use = verbs == int(Verb.USE_POTION)
        if not want_active[i]:
            np.testing.assert_allclose(out_pot.logp_all[i, :na], out_base.logp_all[i, :na], atol=1e-6)
        else:
            u_pot = is_use.astype(np.float64) / float(is_use.sum())
            want_q = (1.0 - eps_pot) * p_base + eps_pot * u_pot
            np.testing.assert_allclose(out_pot.logp_all[i, :na], np.log(want_q), rtol=0.0, atol=1e-5)
            # USE_POTION actions strictly boosted when their base prob < 1/n_pot
            assert p_pot[is_use].sum() == pytest.approx((1.0 - eps_pot) * p_base[is_use].sum() + eps_pot, abs=1e-5)
            # DISCARD_POTION (if present in row 1) gets scaled down by (1 - eps_pot), never boosted!
            is_disc = verbs == int(Verb.DISCARD_POTION)
            if is_disc.any():
                np.testing.assert_allclose(p_pot[is_disc], (1.0 - eps_pot) * p_base[is_disc], atol=1e-5)

    # Monte Carlo sampling check (combat_temp=1.0, no expl_by_kind): base puts ~0 mass on potion,
    # Elite row samples USE_POTION at rate ~= eps_pot, Monster row samples USE_POTION at rate ~= 0.
    if combat_temp == 1.0 and not expl_by_kind:
        n_draws = 50_000
        z = np.tile(np.array([10.0, 10.0, -20.0, -20.0, 0.0], np.float32), (n_draws, 1))
        pot_mask = np.zeros_like(z, dtype=bool)
        pot_mask[:, 2:4] = True  # two legal USE_POTION rows with ~0 base prob

        # Elite: eps = 0.25 -> each potion should be chosen ~0.125 of the time (total ~0.25)
        a_e, lp_e, _, _ = pol_pot._sample_all(
            z, pot_eps=np.full(n_draws, eps_pot, np.float32), pot_mask=pot_mask,
        )
        rate_p2 = float((a_e == 2).mean())
        rate_p3 = float((a_e == 3).mean())
        se = math.sqrt(0.125 * 0.875 / n_draws)
        assert abs(rate_p2 - 0.125) < 5 * se, rate_p2
        assert abs(rate_p3 - 0.125) < 5 * se, rate_p3
        # Recorded logp on potion draws matches log(eps_pot / 2)
        np.testing.assert_allclose(lp_e[a_e == 2], math.log(eps_pot / 2.0), atol=1e-5)

        # Monster: eps = 0.0 -> 0 potion draws
        a_m, _, _, _ = pol_pot._sample_all(
            z, pot_eps=np.zeros(n_draws, np.float32), pot_mask=pot_mask,
        )
        assert int(((a_m == 2) | (a_m == 3)).sum()) == 0


def _build_segments_from_frames(
    vocab: Vocab,
    tok: Tokenizer,
    net: SpireNet,
    frames: list[Frame],
    *,
    combat_temp: float,
    expl_by_kind: tuple[tuple[int, float], ...],
    choice_uniform: bool,
    potion_eps: float,
    potion_rooms: tuple[str, ...] = DEFAULT_POTION_EXPLORATION_ROOMS,
    use_encoded: bool = True,
    ban_action_on: dict[int, int] | None = None,
) -> list[Segment]:
    """Run TorchPolicy on ``frames`` (repeated for rich stats) and wrap into valid Segments."""
    pol = TorchPolicy(
        copy.deepcopy(net), tok, seed=123,
        combat_temperature=combat_temp,
        exploration_by_kind=expl_by_kind,
        exploration_choice_uniform=choice_uniform,
        potion_exploration=potion_eps,
        potion_exploration_rooms=potion_rooms,
    )
    samples = [tok.encode(f) for f in frames]
    if ban_action_on:
        for idx, act_row in ban_action_on.items():
            samples[idx].history[-CYCLE_BAN_SLOTS] = act_row + 1
    n_act = np.array([f.n_actions for f in frames], np.int64)
    if use_encoded and not ban_action_on:
        enc = tok.encode_batch(frames, sort=False)
        out = pol.finish(pol.launch_encoded(enc, 0, len(frames), n_act))
        samples = enc.samples()
    else:
        out = pol.finish(pol.launch(samples, n_act))

    n = len(frames)
    assert out.beh_temp is not None
    kinds = np.array([int(f.gvals[G.KIND]) for f in frames], np.int8)
    n_legal = np.array([f.n_actions - (1 if ban_action_on and i in ban_action_on else 0)
                        for i, f in enumerate(frames)], np.int16)
    combat_id = np.array([0 if f.gvals[G.IN_COMBAT] else -1 for f in frames], np.int32)
    seg = Segment(
        meta=EpisodeMeta(0, 1, (2,), 0),
        start=0,
        samples=SampleBlock.from_samples(samples),
        actions=out.actions.copy(),
        logp=out.logp.copy(),
        values=out.value.copy(),
        kinds=kinds,
        n_legal=n_legal,
        policy_version=np.zeros(n, np.int64),
        end=SegmentEnd.TERMINAL,
        rewards=np.linspace(-0.05, 0.2, n, dtype=np.float32),
        combat_id=combat_id,
        win=np.ones(n, np.float32),
        win_mask=np.ones(n, bool),
        floors_left=np.full(n, 10.0, np.float32),
        hp_post=np.full(n, 0.8, np.float32),
        hp_mask=(combat_id >= 0),
        beh_temp=out.beh_temp.copy(),
    )
    return [seg]


@pytest.mark.parametrize("combat_temp", [1.0, 0.5])
@pytest.mark.parametrize("choice_uniform", [False, True])
def test_potion_exploration_actor_learner_consistency_and_trainstep(
    vocab: Vocab, tok: Tokenizer, combat_temp: float, choice_uniform: bool
) -> None:
    """Actor (TorchPolicy) and Learner (eager _minibatch + trainstep MicroStepper._body) compute exact same log q(a)
    (diff < 1e-5, first_minibatch_kl < 1e-10, ratio_dev < 1e-5) with and without combat_temperature & choice_uniform."""
    eps_pot = 0.30
    expl = ((int(Kind.COMBAT), 0.1),) if choice_uniform else ()
    base_frames = [
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Elite", n_use_potions=2, seed=1),
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=1,
                    include_discard_potion=True, seed=2),
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=0,
                    include_discard_potion=True, seed=3),
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Monster", n_use_potions=2, seed=4),
        _make_frame(vocab, kind=Kind.CARD_SELECT, in_combat=True, room_name="Elite", seed=5),
        _make_frame(vocab, kind=Kind.MAP, in_combat=False, room_name="Boss", seed=6),
    ] * 8  # 48 frames so potions are sampled multiple times

    torch.manual_seed(77)
    net = SpireNet(tok.layout, TINY)
    segs = _build_segments_from_frames(
        vocab, tok, net, base_frames,
        combat_temp=combat_temp, expl_by_kind=expl, choice_uniform=choice_uniform, potion_eps=eps_pot,
    )
    n = len(segs[0])

    cfg = PPOConfig(
        epochs=1, minibatch=n * 2, micro_batch=n * 2, lr=1e-4, seed=3, bf16=False, grad_clip=1e9,
        combat_temperature=combat_temp, exploration_by_kind=expl,
        exploration_choice_uniform=choice_uniform, potion_exploration=eps_pot,
    )

    # 1. Eager Learner consistency check (single minibatch -> forward runs at theta == theta_old!)
    lr_eager = Learner(copy.deepcopy(net), tok, cfg, device="cpu", fast=False)
    m_on = lr_eager.update(segs)
    assert m_on["first_minibatch_kl"] < 1e-10, m_on["first_minibatch_kl"]
    assert m_on["ratio_dev"] < 1e-5, m_on["ratio_dev"]
    assert m_on["clipfrac"] == 0.0
    # 2 out of every 6 frames (16 total) are Elite/Boss COMBAT with legal USE_POTION
    assert m_on["potion_explore_frames"] == 16
    assert m_on["potion_explore_share"] == pytest.approx(16 / n)
    assert 0 <= m_on["potion_explore_uses"] <= 16

    # Negative control: learner with potion_exploration=0.0 sees large KL mismatch on the same segments!
    cfg_wrong = replace(cfg, potion_exploration=0.0)
    lr_wrong = Learner(copy.deepcopy(net), tok, cfg_wrong, device="cpu", fast=False)
    m_wrong = lr_wrong.update(segs)
    assert m_wrong["first_minibatch_kl"] > 1e-3, m_wrong["first_minibatch_kl"]
    assert "potion_explore_frames" not in m_wrong

    # 2. Direct trainstep MicroStepper._body consistency & exact gradient parity vs eager Learner!
    rb = build_batch(segs, cfg.gae, 0, with_samples=True)
    blk = SampleBlock.concat([segs[0].samples])  # type: ignore[list-item]
    lr_col = Learner(copy.deepcopy(net), tok, cfg, device="cpu", fast=False)
    pf_np, pi_np, masks = lr_col._columns(rb, blk=blk)

    # Verify C_POTEPS is eps_pot on Elite/Boss COMBAT (indices 0,1,2 mod 6) and 0 elsewhere (3,4,5 mod 6)
    expected_elig = np.tile(np.array([True, True, True, False, False, False]), 8)
    np.testing.assert_allclose(pf_np[:, C_POTEPS], np.where(expected_elig, eps_pot, 0.0), atol=1e-7)

    # Pad micro-batch by 4 empty rows to also verify CUDA-graph padding safety (no NaN grads!)
    nat = tok.shape_of(rb.samples)
    padded_shape = BatchShape(nat.batch + 4, nat.tokens, nat.actions + 2, nat.kids + 4, nat.vars + 4,
                              nat.edges + 4, nat.rows + 16)
    views = tok.collate(rb.samples, shape=padded_shape)
    pf_t = torch.zeros(padded_shape.batch, NF, dtype=torch.float32)
    pf_t[:n] = torch.from_numpy(pf_np)
    pi_t = torch.zeros(padded_shape.batch, 2, dtype=torch.int64)
    pi_t[:n] = torch.from_numpy(pi_np)

    m_fast = copy.deepcopy(net).train()
    st = MicroStepper.__new__(MicroStepper)
    st.model, st.fwd, st.cfg, st.autocast = m_fast, m_fast, cfg, False
    st.tempered = combat_temp != 1.0
    st._choice_verb_slot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)
    st._exploration = torch.from_numpy(exploration_table(cfg.exploration_by_kind)) if cfg.exploration_by_kind else None
    st._uniform_kl = None
    st.acc = _Accum(torch.device("cpu"))
    n_pol = float(max(1, int(masks["pol"].sum())))
    n_win = float(max(1, int(masks["win"].sum())))
    n_hp = float(max(1, int(masks["hp"].sum())))
    st.den = torch.tensor([n_pol, n_win, n_win, n_hp, float(n), 1.0, 1.0], dtype=torch.float32)
    st.mb_kl = torch.zeros(())
    st._body(_Res(padded_shape, torch.empty(0), views, pf_t, pi_t))

    # MicroStepper._body achieves identical ratio == 1.0 (mb_kl < 1e-10) and finite grads everywhere
    assert float(st.mb_kl) / n_pol < 1e-10, float(st.mb_kl) / n_pol
    assert float(st.acc.ratio_dev) / n_pol < 1e-5
    assert float(st.acc.clipfrac) == 0.0

    # Compare exact parameter gradients of MicroStepper._body vs eager Learner._minibatch!
    lr_grad_ref = Learner(copy.deepcopy(net), tok, cfg, device="cpu", fast=False)
    eager_grads: dict[str, torch.Tensor] = {}
    orig_step = lr_grad_ref.opt.step

    def grab_step(*a: Any, **kw: Any) -> Any:
        for nm, p in lr_grad_ref.model.named_parameters():
            if p.requires_grad:
                eager_grads[nm] = torch.zeros_like(p) if p.grad is None else p.grad.detach().clone()
        return orig_step(*a, **kw)

    lr_grad_ref.opt.step = grab_step  # type: ignore[method-assign]
    lr_grad_ref.update(segs)

    for nm, p in m_fast.named_parameters():
        if p.requires_grad:
            g_fast = torch.zeros_like(p) if p.grad is None else p.grad.detach()
            assert torch.isfinite(g_fast).all(), nm
            diff = float((g_fast - eager_grads[nm]).abs().max())
            assert diff < 1e-5, (nm, diff)


def test_potion_exploration_cycle_banned_potion_excluded(vocab: Vocab) -> None:
    """If a Verb.USE_POTION row is cycle-banned (-inf logit), both actor and learner exclude it from u_potion."""
    tok_cb = Tokenizer(vocab, TokenizerConfig(cycle_ban=True))
    # Frame 0: Elite combat with 2 USE_POTION rows; ban the first USE_POTION row -> only 1 legal potion remains
    # Frame 1: Boss combat with 1 USE_POTION row; ban that sole USE_POTION row -> 0 legal potions -> inactive!
    f0 = _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Elite", n_use_potions=2, seed=30)
    f1 = _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Boss", n_use_potions=1, seed=31)
    pot_idx_0 = int(np.flatnonzero(f0.actions[:, ActionCol.VERB] == int(Verb.USE_POTION))[0])
    pot_idx_1 = int(np.flatnonzero(f1.actions[:, ActionCol.VERB] == int(Verb.USE_POTION))[0])

    torch.manual_seed(11)
    net = SpireNet(tok_cb.layout, TINY)
    segs = _build_segments_from_frames(
        vocab, tok_cb, net, [f0, f1],
        combat_temp=1.0, expl_by_kind=(), choice_uniform=False, potion_eps=0.3,
        use_encoded=False, ban_action_on={0: pot_idx_0, 1: pot_idx_1},
    )
    cfg = PPOConfig(epochs=1, minibatch=16, micro_batch=16, lr=1e-4, bf16=False, potion_exploration=0.3)
    lr = Learner(copy.deepcopy(net), tok_cb, cfg, device="cpu", fast=False)
    m = lr.update(segs)
    assert m["first_minibatch_kl"] < 1e-10, m["first_minibatch_kl"]
    assert m["ratio_dev"] < 1e-5
    # Only frame 0 had a remaining legal USE_POTION; frame 1's sole potion was banned!
    assert m["potion_explore_frames"] == 1


def test_potion_exploration_threads_end_to_end(tmp_path: Path) -> None:
    """End-to-end Supervisor (threads) run wires potion_exploration through acting_policy, Actor, Aggregator, Learner."""
    from test_train import small_config

    d = config_dict(small_config(tmp_path, "pot-exp-thr", topology="threads", max_updates=2))
    d["ppo"]["potion_exploration"] = 0.2
    cfg = build(TrainConfig, d)
    assert Supervisor(cfg).run() == 0
    rows = list(read_jsonl(cfg.run_dir / "metrics.jsonl"))
    lrows = [r for r in rows if r["kind"] == "learner"]
    trows = [r for r in rows if r["kind"] == "train"]
    assert [r["version"] for r in lrows] == [1, 2]
    for r in lrows:
        assert "potion_explore_frames" in r and "potion_explore_uses" in r and "potion_explore_share" in r
        assert r["first_minibatch_kl"] < 1e-4
    assert trows and all("potion_explore_frames" in r and "potion_explore_uses" in r for r in trows)
    on_disk = json.loads((cfg.run_dir / "config.json").read_text(encoding="utf-8"))["ppo"]
    assert on_disk["potion_exploration"] == 0.2
    assert "potion_exploration_rooms" not in on_disk


@cuda
def test_potion_exploration_cuda_fast_and_graphs_match_eager(vocab: Vocab, tok: Tokenizer) -> None:
    """On CUDA: eager, fast, and CUDA-graph paths all maintain exact ratio==1 and agree on parameter deltas."""
    eps_pot = 0.25
    frames = [
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Elite", n_use_potions=2, seed=i)
        for i in range(16)
    ] + [
        _make_frame(vocab, kind=Kind.COMBAT, in_combat=True, room_name="Monster", n_use_potions=1, seed=100 + i)
        for i in range(16)
    ]
    torch.manual_seed(0)
    net = SpireNet(tok.layout, TINY).cuda()
    segs = _build_segments_from_frames(
        vocab, tok, net, frames, combat_temp=0.5, expl_by_kind=(), choice_uniform=False, potion_eps=eps_pot,
    )
    cfg = PPOConfig(epochs=1, minibatch=64, micro_batch=32, lr=1e-4, seed=1,
                    combat_temperature=0.5, potion_exploration=eps_pot)
    for fast, graphs in ((False, False), (True, False), (True, True)):
        lr = Learner(copy.deepcopy(net), tok, cfg, device="cuda", fast=fast, graphs=graphs)
        m = lr.update(segs)
        assert m["first_minibatch_kl"] < 1e-8, (fast, graphs, m["first_minibatch_kl"])
        assert m["potion_explore_frames"] == 16
