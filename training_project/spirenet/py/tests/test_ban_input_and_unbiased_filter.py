"""Comprehensive verification suite for:
  1. Per-episode random-ban card-set zero-init model input (model.random_ban_input, spire.random_ban_migration)
  2. Unbiased confident-sample filter switch (learner.confident_unbiased_mode: "off" | "ipw_value" | "state_only")
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeJob, EpisodeSampler, TorchPolicy
from spire.cycle import CycleBan
from spire.mechanics import draftable_card_pools
from spire.habit_eval import PlanSelectorController, _PlanPolicyWrapper, _PlanTokenizerProxy
from spire.ipc import decode_segment, pack_segment
from spire.learner import Learner, PPOConfig
from spire.metrics import read_jsonl
from spire.model import (
    MAX_RANDOM_BAN_CARDS,
    OUTPUT_KEYS,
    ModelConfig,
    SpireNet,
    model_config_dict,
)
from spire.proto import parse_frame
from spire.random_ban import RandomBanConfig, RandomBanSampler, pack_ban_cards
from spire.random_ban_migration import (
    RANDOM_BAN_PARAM_KEYS,
    migrate_random_ban_checkpoint,
    migrate_random_ban_optimizer,
    migrate_random_ban_weights,
)
from spire.rewards import RoomIds
from spire.rollout import GAEConfig, RolloutConfig, RolloutStore, Segment, build_batch
from spire.schema import G, Kind, RESET_FLAGS_DEFAULT, reset_flags_for
from spire.synth import FakeHost, FakeHostConfig, FrameGen
from spire.tokenize import Sample, SampleBlock, Tokenizer, TokenizerConfig, batch_to
from spire.train import (
    Supervisor,
    TrainConfig,
    build,
    check_confident,
    check_random_ban,
    config_dict,
    load_config,
)
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

TINY = ModelConfig(d_model=48, n_layers=2, n_heads=4, d_ff=96, d_id=16, d_cond=16, d_static=32)
TINY_HLG = replace(TINY, value_bins=16, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.1)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=3), v)
    return v, c


def _make_samples(tok: Tokenizer, gen: FrameGen, seed: int = 77) -> list[Sample]:
    rng = np.random.default_rng(seed)
    out: list[Sample] = []
    for k in (Kind.COMBAT, Kind.MAP, Kind.SHOP, Kind.EVENT, Kind.REST, Kind.CARD_REWARD):
        ctx = gen.random_ctx(rng, 1, size="typical")
        out.append(tok.encode(parse_frame(gen.frame(rng, int(k), ctx, size="typical"))))
    return out


# =========================================================================== PART 1: random_ban_input


def test_random_ban_input_config_zero_init_and_free_parity(synth_vc: tuple[Vocab, Catalog]) -> None:
    vocab, catalog = synth_vc
    gen = FrameGen(vocab)
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True), native=False)
    samples = _make_samples(tok, gen)

    # 1. Config default OFF omitted from serialization
    assert TINY.random_ban_input is False
    assert "random_ban_input" not in model_config_dict(TINY)
    tc_off = build(TrainConfig, {"run_name": "x"})
    assert tc_off.model.random_ban_input is False
    assert "random_ban_input" not in config_dict(tc_off)["model"]
    assert "migrate_random_ban_input" not in config_dict(tc_off)

    cfg_on = replace(TINY, random_ban_input=True)
    assert model_config_dict(cfg_on)["random_ban_input"] is True
    assert ModelConfig(**model_config_dict(cfg_on)) == cfg_on

    with pytest.raises(AssertionError, match="random_ban_input"):
        replace(TINY, random_ban_input=1)  # type: ignore[arg-type]

    # 2. Constructing random_ban_input=True preserves RNG stream & all shared weights bit-for-bit
    torch.manual_seed(42)
    net0 = SpireNet(tok.layout, TINY, catalog).eval()
    rng0 = torch.get_rng_state()
    assert net0.ban_cond_proj is None
    for k in RANDOM_BAN_PARAM_KEYS:
        assert k not in net0.state_dict()

    torch.manual_seed(42)
    net1 = SpireNet(tok.layout, cfg_on, catalog).eval()
    rng1 = torch.get_rng_state()
    assert torch.equal(rng0, rng1)
    assert set(net1.state_dict()) == set(net0.state_dict()) | set(RANDOM_BAN_PARAM_KEYS)
    for k, v in net0.state_dict().items():
        assert torch.equal(net1.state_dict()[k], v), k
    for k in RANDOM_BAN_PARAM_KEYS:
        assert torch.count_nonzero(net1.state_dict()[k]) == 0, k

    # 3. Step 0 zero-init parity: even on a 26-card banned batch, output max_diff == 0.0!
    ban_ids_a = pack_ban_cards(list(range(2, 28)))
    ban_ids_b = pack_ban_cards(list(range(10, 36)))
    assert int((ban_ids_a > 0).sum()) == 26
    assert ban_ids_a.shape == (MAX_RANDOM_BAN_CARDS,)

    b_plain = tok.collate(samples)
    assert "ban_card_ids" not in b_plain

    s_free = [Sample(s.types, s.raw, s.rel, s.edges, s.cond, s.counts, s.history,
                     np.zeros(MAX_RANDOM_BAN_CARDS, np.int16)) for s in samples]
    s_ban_a = [Sample(s.types, s.raw, s.rel, s.edges, s.cond, s.counts, s.history, ban_ids_a.copy())
               for s in samples]
    s_ban_b = [Sample(s.types, s.raw, s.rel, s.edges, s.cond, s.counts, s.history, ban_ids_b.copy())
               for s in samples]
    b_free = tok.collate(s_free)
    b_ban_a = tok.collate(s_ban_a)
    b_ban_b = tok.collate(s_ban_b)
    assert b_ban_a["ban_card_ids"].shape == (len(samples), MAX_RANDOM_BAN_CARDS)
    assert b_ban_a["ban_card_ids"].dtype == torch.int16

    with torch.no_grad():
        ref = net0(b_plain)
        for b_test in (b_plain, b_free, b_ban_a, b_ban_b):
            got = net1(b_test)
            for k in OUTPUT_KEYS:
                fin = torch.isfinite(ref[k])
                assert torch.equal(fin, torch.isfinite(got[k]))
                assert float((got[k][fin] - ref[k][fin]).abs().max()) == 0.0, k

    # 4. AFTER non-zero weights (including non-zero bias!):
    #    - Free episodes (all-zero OR omitted ban_card_ids) remain 100% BIT-FOR-BIT IDENTICAL (max_diff == 0.0)!
    #    - Free vs Banned A AND Banned A vs Banned B produce distinct c, logits, and values!
    assert net1.ban_cond_proj is not None
    with torch.no_grad():
        g = torch.Generator().manual_seed(123)
        net1.ban_cond_proj.weight.normal_(0.0, 0.35, generator=g)
        net1.ban_cond_proj.bias.normal_(0.0, 0.35, generator=g)

    with torch.no_grad():
        for b_test in (b_plain, b_free):
            got = net1(b_test)
            for k in OUTPUT_KEYS:
                fin = torch.isfinite(ref[k])
                assert float((got[k][fin] - ref[k][fin]).abs().max()) == 0.0, f"free episode perturbed: {k}"

        out_a, _, c_a = net1._forward(b_ban_a)
        out_b, _, c_b = net1._forward(b_ban_b)
        out_f, _, c_f = net1._forward(b_free)

        assert float((c_a - c_f).abs().max()) > 0.5
        assert float((c_a - c_b).abs().max()) > 0.5
        fin = torch.isfinite(out_f["logits"])
        assert float((out_a["logits"][fin] - out_f["logits"][fin]).abs().max()) > 1e-6
        assert float((out_a["logits"][fin] - out_b["logits"][fin]).abs().max()) > 1e-6
        assert float((out_a["value"] - out_f["value"]).abs().max()) > 1e-6
        assert float((out_a["value"] - out_b["value"]).abs().max()) > 1e-6

    # 5. Gradient flows cleanly into ban_cond_proj.weight and .bias even from EXACT zero init
    net_z = SpireNet(tok.layout, cfg_on, catalog).train()
    out_z = net_z(b_ban_a)
    (out_z["value"].pow(2).mean() + out_z["pwin_logit"].pow(2).mean()).backward()
    assert net_z.ban_cond_proj is not None
    for nm in ("weight", "bias"):
        p = getattr(net_z.ban_cond_proj, nm)
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.abs().sum()) > 0.0, nm


def test_random_ban_migration_weights_optimizer_learner_and_cli(
    synth_vc: tuple[Vocab, Catalog], tmp_path: Path
) -> None:
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True), native=False)
    gen = FrameGen(vocab)
    samples = _make_samples(tok, gen)

    # 1. Train a baseline Learner for 1 step so AdamW has non-trivial exp_avg / exp_avg_sq / step buffers
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32), beh_temp=True)
    hosts = [FakeHost(vocab, seed=i, config=FakeHostConfig(mean_decisions=30, hashes=False, abort_prob=0.0))
             for i in range(4)]
    torch.manual_seed(7)
    base_net = SpireNet(tok.layout, TINY, catalog)
    pol = TorchPolicy(copy.deepcopy(base_net), tok, seed=7, use_graphs=False)
    Actor(hosts, pol, tok, EpisodeSampler(EpisodeDist(), vocab, 7), ActorConfig(max_batch=16), store=store).run(
        max_decisions=300
    )
    ppo = PPOConfig(epochs=1, minibatch=128, micro_batch=64, seed=5, bf16=False, weight_decay=0.01)
    lr0 = Learner(base_net, tok, ppo, device="cpu", fast=False)
    lr0.update(segs)
    src_pt = tmp_path / "base.pt"
    lr0.save(src_pt, extra={"model_config": model_config_dict(TINY)})

    # 2. Migrate via Learner.load(..., migrate_random_ban_input=True)
    cfg_on = replace(TINY, random_ban_input=True)
    net_mig = SpireNet(tok.layout, cfg_on, catalog)
    lr1 = Learner(net_mig, tok, ppo, device="cpu", fast=False)
    lr1.load(src_pt, migrate_random_ban_input=True)

    # Verify exact 0.0 forward diff on banned batch
    ban_vec = pack_ban_cards(list(range(2, 20)))
    s_ban = [Sample(s.types, s.raw, s.rel, s.edges, s.cond, s.counts, s.history, ban_vec.copy()) for s in samples]
    b_ban = tok.collate(s_ban)
    lr0.model.eval()
    lr1.model.eval()
    with torch.no_grad():
        ref = lr0.model(tok.collate(samples))
        got = lr1.model(b_ban)
        for k in OUTPUT_KEYS:
            fin = torch.isfinite(ref[k])
            assert float((got[k][fin] - ref[k][fin]).abs().max()) == 0.0, k

    # Verify AdamW state preserved bit-for-bit for every original parameter
    old_by_name = {
        n: lr0.opt.state[p] for n, p in lr0.model.named_parameters() if p in lr0.opt.state
    }
    new_by_name = {
        n: lr1.opt.state[p] for n, p in lr1.model.named_parameters() if p in lr1.opt.state
    }
    assert set(old_by_name) == set(new_by_name)
    for n in old_by_name:
        for bk in ("step", "exp_avg", "exp_avg_sq"):
            assert torch.equal(old_by_name[n][bk], new_by_name[n][bk]), (n, bk)
    # New parameters start with fresh empty AdamW state
    for nm in RANDOM_BAN_PARAM_KEYS:
        p = dict(lr1.model.named_parameters())[nm]
        assert p not in lr1.opt.state

    # 3. Verify offline CLI migration too
    dst_pt = tmp_path / "migrated.pt"
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "spire.random_ban_migration", "--in", str(src_pt), "--out", str(dst_pt)],
        cwd=str(Path(__file__).resolve().parents[1]),
        check=True,
        capture_output=True,
        text=True,
    )
    info = json.loads(proc.stdout)
    assert info["random_ban_input"] is True
    assert info["random_ban_params"] == TINY.d_cond * (TINY.d_id + 2) + TINY.d_cond

    # Load offline-migrated checkpoint strictly without migrate flag
    lr2 = Learner(SpireNet(tok.layout, cfg_on, catalog), tok, ppo, device="cpu", fast=False)
    lr2.load(dst_pt)
    for k, v in lr1.model.state_dict().items():
        assert torch.equal(lr2.model.state_dict()[k], v), k

    # 4. Check 4-group critic optimizer remapping unit test
    old_opt = {
        "state": {
            0: {"step": torch.tensor(3.0), "exp_avg": torch.ones(4, 4), "exp_avg_sq": torch.full((4, 4), 2.0)},
            1: {"step": torch.tensor(3.0), "exp_avg": torch.full((4,), 3.0), "exp_avg_sq": torch.full((4,), 4.0)},
            2: {"step": torch.tensor(3.0), "exp_avg": torch.full((2, 4), 5.0), "exp_avg_sq": torch.full((2, 4), 6.0)},
            3: {"step": torch.tensor(3.0), "exp_avg": torch.full((2,), 7.0), "exp_avg_sq": torch.full((2,), 8.0)},
        },
        "param_groups": [
            {"lr": 1e-4, "weight_decay": 0.01, "params": [0]},
            {"lr": 1e-4, "weight_decay": 0.0, "params": [1]},
            {"lr": 5e-4, "weight_decay": 0.01, "critic": True, "params": [2]},
            {"lr": 5e-4, "weight_decay": 0.0, "critic": True, "params": [3]},
        ],
    }
    mig_opt = migrate_random_ban_optimizer(
        old_opt,
        ["w_trunk", "b_trunk", "critic.w", "critic.b"],
        ["w_trunk", "ban_cond_proj.weight", "b_trunk", "ban_cond_proj.bias", "critic.w", "critic.b"],
    )
    assert [len(g["params"]) for g in mig_opt["param_groups"]] == [2, 2, 1, 1]
    assert set(mig_opt["state"]) == {0, 2, 4, 5}
    assert torch.equal(mig_opt["state"][4]["exp_avg"], old_opt["state"][2]["exp_avg"])
    assert torch.equal(mig_opt["state"][5]["exp_avg"], old_opt["state"][3]["exp_avg"])


@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=cuda)])
def test_random_ban_input_end_to_end_actor_ipc_learner_and_eval(
    synth_vc: tuple[Vocab, Catalog], use_cuda: bool
) -> None:
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True), native=False)
    dev = torch.device("cuda" if use_cuda else "cpu")
    mcfg = replace(TINY, random_ban_input=True)

    torch.manual_seed(17)
    net = SpireNet(tok.layout, mcfg, catalog).to(dev)
    assert net.ban_cond_proj is not None
    with torch.no_grad():
        net.ban_cond_proj.weight.normal_(0.0, 0.1)
        net.ban_cond_proj.bias.normal_(0.0, 0.1)

    pol = TorchPolicy(copy.deepcopy(net), tok, seed=17, use_graphs=use_cuda)
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32), beh_temp=True)
    hosts = [FakeHost(vocab, seed=10 + i, config=FakeHostConfig(mean_decisions=40, hashes=False, abort_prob=0.0))
             for i in range(6)]
    rb_cfg = RandomBanConfig(p_episode=0.5, ban_frac=0.30, seed=42)
    Actor(
        hosts, pol, tok, EpisodeSampler(EpisodeDist(), vocab, 11),
        ActorConfig(max_batch=16), store=store, catalog=catalog,
        random_ban=rb_cfg, random_ban_seed=123,
    ).run(max_decisions=600)

    assert len(segs) >= 4
    # IPC roundtrip preserves ban_cards on banned segments and omits it on free segments
    has_banned_seg = False
    has_free_seg = False
    decoded: list[Segment] = []
    for s in segs:
        d = decode_segment(pack_segment(s))
        decoded.append(d)
        assert isinstance(s.samples, SampleBlock) and isinstance(d.samples, SampleBlock)
        if s.samples.ban_cards is not None:
            has_banned_seg = True
            assert d.samples.ban_cards is not None
            assert np.array_equal(s.samples.ban_cards, d.samples.ban_cards)
            assert int((d.samples.ban_cards > 0).sum()) > 0
        else:
            has_free_seg = True
            assert d.samples.ban_cards is None
    assert has_banned_seg and has_free_seg

    # Full Learner update (CPU eager OR CUDA fast + CUDA graphs!)
    ppo = PPOConfig(epochs=1, minibatch=128, micro_batch=64, seed=9, bf16=use_cuda)
    lr = Learner(net, tok, ppo, device=dev, fast=use_cuda, graphs=use_cuda)
    m = lr.update(decoded)
    assert np.isfinite([m["loss_pi"], m["loss_v"], m["approx_kl"], m["entropy"]]).all()
    if use_cuda:
        assert m["fast_path"] is True and m["stepper"]["graphs"] is True

    # habit_eval integration: stamps banned_vec into enc.ban_cards on fixed-ban eval
    net_eval = copy.deepcopy(net).eval()
    assert net_eval.ban_cond_proj is not None
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(99)
        net_eval.ban_cond_proj.weight.normal_(0.0, 1.0, generator=g)
        net_eval.ban_cond_proj.bias.normal_(0.0, 1.0, generator=g)
        for blk in net_eval.blocks:
            blk.film.weight.normal_(0.0, 0.5, generator=g)
    eval_pol = TorchPolicy(net_eval, tok, mode="greedy", seed=0, use_graphs=use_cuda)
    sampler = RandomBanSampler(RandomBanConfig(p_episode=0.0, ban_frac=0.30, seed=20261127), vocab, catalog)
    ch_id = vocab.id("character", "SILENT")
    job = EpisodeJob((ch_id,), "SILENT", 10, "SEEDRB000001", "0")
    gen = FrameGen(vocab)
    f_map = parse_frame(gen.frame(np.random.default_rng(5), int(Kind.MAP), gen.random_ctx(np.random.default_rng(5), 1)))

    ctl_off = PlanSelectorController(net_eval, tok, plan_select="off", plan_slots=0, random_ban_frac=0.0, device=dev)
    ctl_on = PlanSelectorController(
        net_eval, tok, plan_select="off", plan_slots=0, random_ban_sampler=sampler,
        random_ban_frac=0.30, random_ban_seed=20261127, device=dev,
    )
    ctl_off.on_job(0, job)
    ctl_on.on_job(0, job)
    ctl_off.tag_frame(f_map, 0)
    enc_off = _PlanTokenizerProxy(tok, ctl_off).encode_batch([f_map], sort=True)
    out_off = _PlanPolicyWrapper(eval_pol, ctl_off).finish(
        _PlanPolicyWrapper(eval_pol, ctl_off).launch_encoded(enc_off, 0, 1, np.array([f_map.n_actions], np.int64))
    )
    ctl_on.tag_frame(f_map, 0)
    enc_on = _PlanTokenizerProxy(tok, ctl_on).encode_batch([f_map], sort=True)
    out_on = _PlanPolicyWrapper(eval_pol, ctl_on).finish(
        _PlanPolicyWrapper(eval_pol, ctl_on).launch_encoded(enc_on, 0, 1, np.array([f_map.n_actions], np.int64))
    )
    assert enc_off.ban_cards is None and enc_on.ban_cards is not None
    assert abs(float(out_on.value[0]) - float(out_off.value[0])) > 1e-6


# =========================================================================== PART 2: confident_unbiased_mode


def test_verify_filter_3_action_counterexample_all_modes(synth_vc: tuple[Vocab, Catalog]) -> None:
    """Exact reproduction of verify_filter.py 3-action counterexample:
    q = [0.92, 0.06, 0.02], rewards = [0.81, 0.79, 0.0], V = 0.7926, tau = 0.90, keep = 0.20, N = 100,000.
      1. "off": biased value mean 0.74395 & flipped 2nd-action logit grad +0.02053
      2. "ipw_value": unbiased weighted value mean 0.79260 (< 0.001 MC error)
      3. "state_only": BOTH unbiased value mean 0.79260 AND negative 2nd-action logit grad -0.00138!
    """
    vocab, _ = synth_vc
    tok = Tokenizer(vocab)

    q = np.array([0.92, 0.06, 0.02], dtype=np.float64)
    rewards = np.array([0.81, 0.79, 0.0], dtype=np.float64)
    v_true = float(q @ rewards)  # 0.7926
    adv = rewards - v_true
    idx = np.repeat(np.arange(3), [92_000, 6_000, 2_000])
    z = adv[idx]
    znorm = (z - z.mean()) / (z.std() + 1e-8)

    class _SynthBatch:
        def __init__(self) -> None:
            self.logp = np.log(q[idx]).astype(np.float32)
            self.beh_max_prob = np.full(len(idx), float(q.max()), dtype=np.float32)
            self.kinds = np.zeros(len(idx), dtype=np.int16)

        def __len__(self) -> int:
            return len(self.logp)

    rb = _SynthBatch()

    def _logit_grad(selected: np.ndarray) -> list[float]:
        acts = torch.tensor(idx[selected], dtype=torch.long)
        logits = torch.tensor(np.log(q), dtype=torch.float64, requires_grad=True)
        lp = torch.log_softmax(logits, -1)[acts]
        old = torch.tensor(np.log(q[idx[selected]]), dtype=torch.float64)
        factors = torch.tensor(znorm[selected], dtype=torch.float64)
        (torch.exp(lp - old) * factors).mean().backward()
        assert logits.grad is not None
        return logits.grad.tolist()

    unfiltered_grad = _logit_grad(np.arange(len(idx)))
    assert abs(unfiltered_grad[1] - (-0.00138)) < 5e-5

    def _mk_learner(mode: str) -> Learner:
        lr = Learner(
            SpireNet(tok.layout, TINY), tok, PPOConfig(bf16=False), device="cpu", fast=False,
            confident_keep=0.20, confident_tau=0.90, confident_seed=2026,
            confident_unbiased_mode=mode,  # type: ignore[arg-type]
        )
        lr.updates = 1  # matches verify_filter.py (updates=1)
        return lr

    # Mode 0: "off" — exact match with verify_filter.py
    lr_off = _mk_learner("off")
    rows_off, conf_off = lr_off._kept_rows(rb)  # type: ignore[arg-type]
    assert conf_off is not None
    v_off = float(rewards[idx[rows_off]].mean())
    g_off = _logit_grad(rows_off)
    assert abs(v_off - 0.74395) < 0.002, v_off
    assert g_off[1] > 0.015, g_off  # flipped sign (+0.02053)

    # Mode 1: "ipw_value" — exact same rows as "off", IPW value target mean restored to 0.79260!
    lr_ipw = _mk_learner("ipw_value")
    rows_ipw, conf_ipw = lr_ipw._kept_rows(rb)  # type: ignore[arg-type]
    assert conf_ipw is not None and np.array_equal(rows_ipw, rows_off)
    w_all = lr_ipw._confident_val_weights(rb, conf_ipw)  # type: ignore[arg-type]
    w_kept = w_all[rows_ipw].astype(np.float64)
    v_ipw = float((w_kept * rewards[idx[rows_ipw]]).sum() / w_kept.sum())
    assert abs(v_ipw - v_true) < 0.001, (v_ipw, v_true)

    # Mode 2: "state_only" — restores BOTH unbiased value mean 0.79260 AND negative 2nd-action logit grad -0.00138!
    lr_st = _mk_learner("state_only")
    rows_st, conf_st = lr_st._kept_rows(rb)  # type: ignore[arg-type]
    assert conf_st is not None and bool(conf_st.all())
    v_st = float(rewards[idx[rows_st]].mean())
    g_st = _logit_grad(rows_st)
    assert abs(v_st - v_true) < 0.002, (v_st, v_true)
    assert g_st[1] < 0.0 and abs(g_st[1] - unfiltered_grad[1]) < 0.003, (g_st[1], unfiltered_grad[1])


@pytest.mark.parametrize("value_bins", [0, 16])
@pytest.mark.parametrize("use_cuda", [False, pytest.param(True, marks=cuda)])
def test_ipw_value_exact_gradient_and_fast_eager_parity(
    synth_vc: tuple[Vocab, Catalog], value_bins: int, use_cuda: bool
) -> None:
    vocab, catalog = synth_vc
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=(20, 28, 40, 64, 80, 96, 128, 192, 256, 384)))
    mcfg = TINY_HLG if value_bins else TINY
    dev = torch.device("cuda" if use_cuda else "cpu")

    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64),
                         beh_temp=True, beh_max_prob=True)
    hosts = [FakeHost(vocab, seed=30 + i, config=FakeHostConfig(mean_decisions=35, hashes=False, abort_prob=0.0))
             for i in range(6)]
    torch.manual_seed(19)
    net = SpireNet(tok.layout, mcfg, catalog)
    pol = TorchPolicy(copy.deepcopy(net), tok, seed=19, use_graphs=False)
    Actor(hosts, pol, tok, EpisodeSampler(EpisodeDist(), vocab, 19), ActorConfig(max_batch=32), store=store).run(
        max_decisions=700
    )
    # Mix confident (>= 0.9) and non-confident rows so IPW weights genuinely differ (5.0 vs 1.0)
    for si, s in enumerate(segs):
        rng = np.random.default_rng(200 + si)
        hi = rng.random(len(s)) < 0.55
        s.logp = np.where(hi, np.log(rng.uniform(0.92, 0.99, len(s))),
                          np.log(rng.uniform(0.15, 0.6, len(s)))).astype(np.float32)

    ppo = PPOConfig(
        epochs=1, minibatch=10_000, micro_batch=128, seed=7, bf16=False, grad_clip=1e9,
        vf_coef=0.5, aux_win=0.1, aux_floors=0.1, aux_hp=0.1,
    )
    exempt = (int(Kind.MAP),)

    def _run_grads(fast: bool, graphs: bool, mode: str) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        lr = Learner(
            copy.deepcopy(net), tok, ppo, device=dev, fast=fast, graphs=graphs,
            confident_keep=0.25, confident_tau=0.90, confident_seed=11,
            confident_exempt_kinds=exempt,
            confident_unbiased_mode=mode,  # type: ignore[arg-type]
        )
        grads: dict[str, torch.Tensor] = {}
        orig_step = lr.opt.step

        def cap(*a: Any, **k: Any) -> Any:
            for nm, p in lr.model.named_parameters():
                if p.requires_grad:
                    grads[nm] = torch.zeros_like(p).cpu() if p.grad is None else p.grad.detach().cpu().clone()
            return orig_step(*a, **k)

        lr.opt.step = cap  # type: ignore[method-assign]
        m = lr.update(segs)
        return grads, m

    g_off, m_off = _run_grads(False, False, "off")
    g_ipw_eager, m_ipw_eager = _run_grads(False, False, "ipw_value")
    assert "conf_unbiased_mode" not in m_off
    assert m_ipw_eager["conf_unbiased_mode"] == "ipw_value"
    assert m_ipw_eager["conf_ipw_weight_mean"] > 1.0
    # Policy loss is IDENTICAL between "off" and "ipw_value"; value loss differs!
    assert m_ipw_eager["loss_pi"] == pytest.approx(m_off["loss_pi"], abs=1e-6)
    val_head_prefix = "val_dist." if value_bins else "value_head."
    v_diff = max(float((g_ipw_eager[k] - g_off[k]).abs().max()) for k in g_off if k.startswith(val_head_prefix))
    assert v_diff > 1e-5

    if use_cuda:
        g_ipw_fast, m_ipw_fast = _run_grads(True, True, "ipw_value")
        assert m_ipw_fast["fast_path"] is True and m_ipw_fast["stepper"]["graphs"] is True
        for k in ("loss_pi", "loss_v", "loss_win", "loss_floors", "loss_hp"):
            assert m_ipw_fast[k] == pytest.approx(m_ipw_eager[k], rel=1e-4, abs=1e-5), (k, m_ipw_fast[k], m_ipw_eager[k])
        for nm in g_ipw_eager:
            diff = float((g_ipw_fast[nm] - g_ipw_eager[nm]).abs().max())
            assert diff < 1e-4, (nm, diff)


def test_confident_unbiased_mode_config_validation_and_end_to_end(tmp_path: Path) -> None:
    from test_train import small_config

    # Default omitted from config_dict
    off = build(TrainConfig, {"run_name": "x"})
    assert off.learner.confident_unbiased_mode == "off"
    assert "confident_unbiased_mode" not in config_dict(off)["learner"]

    # Roundtrip both modes
    for mode in ("ipw_value", "state_only"):
        cfg = build(TrainConfig, {"run_name": "x", "learner": {
            "confident_keep": 0.2, "confident_tau": 0.9, "confident_unbiased_mode": mode,
        }})
        check_confident(cfg)
        d = config_dict(cfg)
        assert d["learner"]["confident_unbiased_mode"] == mode
        p = tmp_path / f"cfg_{mode}.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        assert load_config(p).learner.confident_unbiased_mode == mode

    # Refusals
    with pytest.raises(AssertionError, match="confident_unbiased_mode"):
        check_confident(build(TrainConfig, {"run_name": "x", "learner": {"confident_unbiased_mode": "bogus"}}))  # type: ignore[arg-type]
    with pytest.raises(AssertionError, match="incompatible"):
        check_confident(build(TrainConfig, {"run_name": "x", "learner": {
            "confident_keep": 0.2, "confident_policy_only": True, "confident_unbiased_mode": "ipw_value",
        }}))

    # End-to-end Supervisor run (threads) for BOTH ipw_value and state_only
    for mode in ("ipw_value", "state_only"):
        d = config_dict(small_config(tmp_path, f"unb-{mode}", topology="threads", max_updates=2))
        d["learner"]["confident_keep"] = 0.2
        d["learner"]["confident_tau"] = 0.35
        d["learner"]["confident_unbiased_mode"] = mode
        cfg = build(TrainConfig, d)
        assert Supervisor(cfg).run() == 0
        rows = [r for r in read_jsonl(cfg.run_dir / "metrics.jsonl") if r["kind"] == "learner"]
        assert [r["version"] for r in rows] == [1, 2]
        for r in rows:
            assert r["conf_unbiased_mode"] == mode
            assert np.isfinite([r["loss_pi"], r["loss_v"], r["approx_kl"], r["entropy"]]).all()


@cuda
def test_confident_unbiased_modes_cuda_pipeline_prepare_processes(tmp_path: Path) -> None:
    """Verify BOTH ipw_value and state_only run cleanly with CUDA graphs + pipeline_prepare=True."""
    from test_train import small_config

    for mode in ("ipw_value", "state_only"):
        d = config_dict(small_config(tmp_path, f"pipe-{mode}", topology="processes", max_updates=2))
        d["actor"]["device"] = "cuda"
        d["actor"]["use_graphs"] = True
        d["learner"]["device"] = "cuda"
        d["learner"]["fast"] = True
        d["learner"]["cuda_graphs"] = True
        d["learner"]["pipeline_prepare"] = True
        d["learner"]["confident_keep"] = 0.2
        d["learner"]["confident_tau"] = 0.35
        d["learner"]["confident_unbiased_mode"] = mode
        cfg = build(TrainConfig, d)
        assert Supervisor(cfg).run() == 0
        rows = [r for r in read_jsonl(cfg.run_dir / "metrics.jsonl") if r["kind"] == "learner"]
        assert [r["version"] for r in rows] == [1, 2]
        for r in rows:
            assert r["fast_path"] is True
            assert r["conf_unbiased_mode"] == mode
            assert np.isfinite([r["loss_pi"], r["loss_v"], r["approx_kl"], r["entropy"]]).all()
