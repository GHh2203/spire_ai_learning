"""Verification suite for Module 1 of §10b: Plan Token input in SpireNet + zero-perturbation checkpoint migration."""
from __future__ import annotations

import copy
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, TorchPolicy, UniformPolicy
from spire.learner import Learner, PPOConfig, _param_groups
from spire.model import (
    MAX_PLAN_SLOTS,
    OUTPUT_KEYS,
    PLAN_ASC_MASK,
    PLAN_ID_SHIFT,
    PRESETS,
    ModelConfig,
    SpireNet,
    model_config_dict,
)
from spire.plan_migration import (
    PLAN_PARAM_KEYS,
    migrate_plan_checkpoint,
    migrate_plan_optimizer,
    migrate_plan_weights,
)
from spire.proto import parse_frame
from spire.rewards import RoomIds
from spire.rollout import GAEConfig, RolloutConfig, RolloutStore, Segment
from spire.schema import DECISION_KINDS, RESET_FLAGS_DEFAULT, Kind, reset_flags_for
from spire.synth import FakeHost, FakeHostConfig, FrameGen
from spire.tokenize import Sample, SampleBlock, Tokenizer, TokenizerConfig, batch_to
from spire.train import TrainConfig, build, checkpoint_extra
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _make_samples(tok: Tokenizer, gen: FrameGen, *, seed: int = 123, calc: bool = False) -> list[Sample]:
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    for k in (Kind.COMBAT, Kind.MAP, Kind.SHOP, Kind.EVENT, Kind.REST, Kind.CARD_REWARD):
        for _ in range(2):
            ctx = gen.random_ctx(rng, 1, size="typical")
            if calc:
                ctx.reset_flags = reset_flags_for(True, ctx.reset_flags, calc=True)
            samples.append(tok.encode(parse_frame(gen.frame(rng, int(k), ctx, size="typical"))))
    return samples


def _pack_cond_plan(batch: dict[str, torch.Tensor], plan_ids: int | list[int]) -> dict[str, torch.Tensor]:
    out = dict(batch)
    cond = batch["cond"].clone()
    asc = cond[:, 0] & PLAN_ASC_MASK
    if isinstance(plan_ids, int):
        p = torch.full_like(asc, plan_ids)
    else:
        p = torch.tensor(plan_ids, dtype=cond.dtype, device=cond.device)
    cond[:, 0] = asc | (p << PLAN_ID_SHIFT)
    out["cond"] = cond
    return out


def _make_segments(vocab: Vocab, tok: Tokenizer, *, n_hosts: int = 4, max_decisions: int = 320,
                   plan_slots: int = 0) -> list[Segment]:
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=32))
    hosts = [FakeHost(vocab, seed=i, config=FakeHostConfig(mean_decisions=40, hashes=False)) for i in range(n_hosts)]
    flags = reset_flags_for(tok.config.forecast, int(RESET_FLAGS_DEFAULT), calc=tok.config.calc)
    Actor(hosts, UniformPolicy(0), tok, EpisodeSampler(EpisodeDist(), vocab, 0),
          ActorConfig(max_batch=16, reset_flags=flags), store=store).run(max_decisions=max_decisions)
    assert sum(len(s) for s in segs) >= 128
    if plan_slots > 0:
        for idx, s in enumerate(segs):
            pid = idx % (plan_slots + 1)
            if isinstance(s.samples, SampleBlock):
                cond = s.samples.cond.copy()
                cond[:, 0] = (cond[:, 0] & np.int16(PLAN_ASC_MASK)) | np.int16(pid << PLAN_ID_SHIFT)
                s.samples.cond = cond
            else:
                for smp in s.samples:
                    if smp is not None:
                        smp.cond[0] = (smp.cond[0] & np.int16(PLAN_ASC_MASK)) | np.int16(pid << PLAN_ID_SHIFT)
    return segs


# --------------------------------------------------------------------------- 1. Config & plan_slots=0 parity


def test_plan_config_validation_and_zero_parity(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    assert (PLAN_ASC_MASK, PLAN_ID_SHIFT, MAX_PLAN_SLOTS) == (0xFF, 8, 15)
    assert TINY.plan_slots == 0
    assert "plan_slots" not in model_config_dict(ModelConfig())
    assert "plan_slots" not in model_config_dict(TINY)
    assert "plan_slots" not in model_config_dict(PRESETS["4m"])

    cfg4 = replace(TINY, plan_slots=4)
    assert model_config_dict(cfg4)["plan_slots"] == 4
    assert ModelConfig(**model_config_dict(cfg4)) == cfg4

    for bad in (-1, MAX_PLAN_SLOTS + 1, True, False, 1.5, "4"):
        with pytest.raises(AssertionError, match="plan_slots"):
            replace(TINY, plan_slots=bad)  # type: ignore[arg-type]

    tok = Tokenizer(vocab)
    samples = _make_samples(tok, gen)
    batch = tok.collate(samples)

    # plan_slots=0 instantiates no plan modules, leaves exact parameter set and RNG stream untouched
    torch.manual_seed(42)
    net0 = SpireNet(tok.layout, TINY, catalog).eval()
    rng_after_0 = torch.get_rng_state()
    assert net0.plan_cond_emb is None and net0.plan_global_emb is None and net0.plan_post_emb is None
    for k in PLAN_PARAM_KEYS:
        assert k not in net0.state_dict()

    # Constructing plan_slots=4 also leaves every shared weight and RNG stream identical (fork_rng)
    torch.manual_seed(42)
    net4 = SpireNet(tok.layout, cfg4, catalog).eval()
    rng_after_4 = torch.get_rng_state()
    assert torch.equal(rng_after_0, rng_after_4)
    assert set(net4.state_dict()) == set(net0.state_dict()) | set(PLAN_PARAM_KEYS)
    for k, v in net0.state_dict().items():
        assert torch.equal(net4.state_dict()[k], v), k
    for k in PLAN_PARAM_KEYS:
        assert torch.count_nonzero(net4.state_dict()[k]) == 0, k

    # reset_parameters() keeps plan tables zeroed
    net4_reset = copy.deepcopy(net4)
    with torch.no_grad():
        net4_reset.plan_cond_emb.weight.fill_(1.0)  # type: ignore[union-attr]
        net4_reset.plan_global_emb.weight.fill_(1.0)  # type: ignore[union-attr]
        net4_reset.plan_post_emb.weight.fill_(1.0)  # type: ignore[union-attr]
    net4_reset.reset_parameters()
    for k in PLAN_PARAM_KEYS:
        assert torch.count_nonzero(net4_reset.state_dict()[k]) == 0, k

    with torch.no_grad():
        out0 = net0(batch)
    for k in OUTPUT_KEYS:
        assert torch.isfinite(out0[k][torch.isfinite(out0[k])]).all()


# --------------------------------------------------------------------------- 2. Exact 0.0 zero-init diff for all plans


@pytest.mark.parametrize("with_full_stack", [False, True])
def test_plan_zero_init_exact_zero_diff_all_plans(
    vocab: Vocab, catalog: Catalog, gen: FrameGen, with_full_stack: bool
) -> None:
    tok_cfg = TokenizerConfig(public_history=True, cycle_ban=True, forecast=with_full_stack, calc=with_full_stack)
    tok = Tokenizer(vocab, tok_cfg)
    samples = _make_samples(tok, gen, calc=with_full_stack)
    batch = tok.collate(samples)
    # Test ascensions including A0, A10, and A20 (clamped to 15) packed into low byte
    batch["cond"] = batch["cond"].clone()
    batch["cond"][:, 0] = torch.tensor([i % 21 for i in range(len(samples))], dtype=torch.int64)

    base_cfg = (
        replace(TINY, value_bins=51, seat_symmetry=True, relic_mech=True, class_mech=True, tactical_mech=True)
        if with_full_stack
        else TINY
    )
    plan_cfg = replace(base_cfg, plan_slots=4)

    torch.manual_seed(7)
    net0 = SpireNet(tok.layout, base_cfg, catalog).eval()
    net4 = SpireNet(tok.layout, plan_cfg, catalog).eval()
    sd4 = migrate_plan_weights(net0.state_dict(), 4, d_model=base_cfg.d_model, d_cond=base_cfg.d_cond)
    net4.load_state_dict(sd4, strict=True)

    with torch.no_grad():
        ref = net0(batch)
        for pid in (0, 1, 2, 3, 4):
            b_plan = _pack_cond_plan(batch, pid)
            got = net4(b_plan)
            for k in OUTPUT_KEYS:
                fin = torch.isfinite(ref[k])
                assert torch.equal(fin, torch.isfinite(got[k])), (pid, k)
                max_diff = float((got[k][fin] - ref[k][fin]).abs().max())
                assert max_diff == 0.0, f"non-zero diff for plan_id={pid} key={k}: {max_diff}"
            if with_full_stack:
                assert float((got["value_logits"] - ref["value_logits"]).abs().max()) == 0.0


# --------------------------------------------------------------------------- 3. Distinct plan outputs + PPO gradients


def test_plan_nonzero_distinct_outputs_and_ppo_gradients(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    tok = Tokenizer(vocab)
    samples = _make_samples(tok, gen)
    batch = tok.collate(samples)
    cfg4 = replace(TINY, plan_slots=4)

    torch.manual_seed(11)
    net = SpireNet(tok.layout, cfg4, catalog).eval()
    assert net.plan_cond_emb is not None and net.plan_global_emb is not None and net.plan_post_emb is not None
    with torch.no_grad():
        g = torch.Generator().manual_seed(99)
        net.plan_cond_emb.weight.normal_(0.0, 0.25, generator=g)
        net.plan_global_emb.weight.normal_(0.0, 0.25, generator=g)
        net.plan_post_emb.weight.normal_(0.0, 0.25, generator=g)

    outs: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for pid in (0, 1, 2, 3, 4):
            outs.append(net(_pack_cond_plan(batch, pid)))

    # Every pair of distinct plan_ids produces finite, distinct logits and values on the exact same state
    for i in range(5):
        assert torch.isfinite(outs[i]["value"]).all(), f"non-finite value for plan {i}"
        assert torch.isfinite(outs[i]["pwin_logit"]).all(), f"non-finite pwin_logit for plan {i}"
        for j in range(i + 1, 5):
            fin = torch.isfinite(outs[i]["logits"])
            assert torch.equal(fin, torch.isfinite(outs[j]["logits"])), f"legal mask mismatch for plans {i} and {j}"
            logit_diff = float((outs[i]["logits"][fin] - outs[j]["logits"][fin]).abs().max())
            val_diff = float((outs[i]["value"] - outs[j]["value"]).abs().max())
            assert logit_diff > 1e-4, f"plans {i} and {j} produced identical logits: {logit_diff}"
            assert val_diff > 1e-4, f"plans {i} and {j} produced identical values: {val_diff}"

    # Verify gradients under the intentional plan_is_free (plan_id == 0) detach contract:
    # row 0 (free/unconditioned plan) receives exact zero gradient, while non-free plan rows
    # 1..plan_slots receive non-zero gradient during PPO backward (even from exact zero init).
    torch.manual_seed(13)
    net_zero = SpireNet(tok.layout, cfg4, catalog).train()
    plan_ids = [i % 5 for i in range(len(samples))]
    b_mix = _pack_cond_plan(batch, plan_ids)
    out = net_zero(b_mix)
    logits = out["logits"]
    legal = torch.isfinite(logits)
    # Clipped PPO surrogate + value + aux loss on valid actions
    logp = torch.log_softmax(logits.masked_fill(~legal, -1e9), dim=-1)
    act = legal.float().argmax(dim=-1)
    chosen_logp = logp.gather(1, act[:, None]).squeeze(1)
    adv = torch.linspace(-1.0, 1.0, len(samples))
    ratio = (chosen_logp - chosen_logp.detach()).exp()
    loss_pi = -(torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)).mean()
    loss_v = (out["value"] - torch.linspace(0.0, 1.0, len(samples))).pow(2).mean()
    loss_aux = out["pwin_logit"].pow(2).mean()
    (loss_pi + 0.5 * loss_v + 0.1 * loss_aux).backward()

    for name in PLAN_PARAM_KEYS:
        param = dict(net_zero.named_parameters())[name]
        assert param.grad is not None, f"{name} got None grad"
        assert torch.isfinite(param.grad).all(), f"{name} got non-finite grad"
        assert float(param.grad.abs().sum()) > 0.0, f"{name} got zero grad"
        # Row 0 (free/unconditioned plan) is detached during forward -> exact zero gradient
        assert float(param.grad[0].abs().max()) == 0.0, (name, 0)
        # Every visited non-free plan_id row 1..4 received non-zero gradient
        for pid in range(1, 5):
            assert float(param.grad[pid].abs().sum()) > 0.0, (name, pid)


# --------------------------------------------------------------------------- 4. Hot-migration, optimizer & full stack


def test_plan_migration_unit_weights_optimizer_and_config_variants() -> None:
    # Weight migration: 0 -> 4 and expansion 4 -> 6, never mutating caller's dict
    src = {
        "cond_asc.weight": torch.randn(16, 16),
        "out_norm.weight": torch.randn(64),
        "in_proj.weight": torch.randn(64, 32),
    }
    src_snap = {k: v.clone() for k, v in src.items()}
    sd4 = migrate_plan_weights(src, 4, d_model=64, d_cond=16)
    assert set(src) == set(src_snap)
    for k in src_snap:
        assert torch.equal(src[k], src_snap[k])
    assert sd4["plan_cond_emb.weight"].shape == (5, 16)
    assert sd4["plan_global_emb.weight"].shape == (5, 64)
    assert sd4["plan_post_emb.weight"].shape == (5, 64)
    assert all(torch.count_nonzero(sd4[k]) == 0 for k in PLAN_PARAM_KEYS)

    # Expanding 4 -> 6 preserves rows 0..4 and zero-initializes rows 5..6
    sd4["plan_cond_emb.weight"][2].fill_(3.5)
    sd6 = migrate_plan_weights(sd4, 6, d_model=64, d_cond=16)
    assert sd6["plan_cond_emb.weight"].shape == (7, 16)
    assert torch.equal(sd6["plan_cond_emb.weight"][:5], sd4["plan_cond_emb.weight"])
    assert torch.count_nonzero(sd6["plan_cond_emb.weight"][5:]) == 0

    with pytest.raises(ValueError, match="cannot shrink"):
        migrate_plan_weights(sd6, 4, d_model=64, d_cond=16)

    # Optimizer name-based remapping (including 4-group critic index shift!)
    old_opt = {
        "state": {
            0: {"step": torch.tensor(5.0), "exp_avg": torch.full((4, 4), 1.0), "exp_avg_sq": torch.full((4, 4), 2.0)},
            1: {"step": torch.tensor(5.0), "exp_avg": torch.full((4,), 3.0), "exp_avg_sq": torch.full((4,), 4.0)},
            2: {"step": torch.tensor(5.0), "exp_avg": torch.full((2, 4), 5.0), "exp_avg_sq": torch.full((2, 4), 6.0)},
            3: {"step": torch.tensor(5.0), "exp_avg": torch.full((2,), 7.0), "exp_avg_sq": torch.full((2,), 8.0)},
        },
        "param_groups": [
            {"lr": 1e-4, "weight_decay": 0.01, "params": [0]},
            {"lr": 1e-4, "weight_decay": 0.0, "params": [1]},
            {"lr": 5e-4, "weight_decay": 0.01, "critic": True, "params": [2]},
            {"lr": 5e-4, "weight_decay": 0.0, "critic": True, "params": [3]},
        ],
    }
    old_names = ["w_trunk", "b_trunk", "critic.w", "critic.b"]
    new_names = ["w_trunk", "b_trunk", *PLAN_PARAM_KEYS, "critic.w", "critic.b"]
    new_opt = migrate_plan_optimizer(old_opt, old_names, new_names)
    # Old groups untouched
    assert old_opt["param_groups"][1]["params"] == [1]
    assert [g["params"] for g in new_opt["param_groups"]] == [[0], [1, 2, 3, 4], [5], [6]]
    assert torch.equal(new_opt["state"][0]["exp_avg"], old_opt["state"][0]["exp_avg"])
    assert torch.equal(new_opt["state"][1]["exp_avg"], old_opt["state"][1]["exp_avg"])
    # New plan params start with fresh AdamW state (absent from state dict)
    assert all(pid not in new_opt["state"] for pid in (2, 3, 4))
    # Critic params remapped from (2, 3) -> (5, 6) cleanly!
    assert torch.equal(new_opt["state"][5]["exp_avg"], old_opt["state"][2]["exp_avg"])
    assert torch.equal(new_opt["state"][6]["exp_avg_sq"], old_opt["state"][3]["exp_avg_sq"])

    # Checkpoint config support for both model.preset and model.override
    ck_preset = {
        "model": copy.deepcopy(src),
        "config": {"model": {"preset": "2.5m"}},
    }
    ck_preset["model"]["cond_asc.weight"] = torch.randn(16, PRESETS["2.5m"].d_cond)
    ck_preset["model"]["out_norm.weight"] = torch.randn(PRESETS["2.5m"].d_model)
    mig_preset = migrate_plan_checkpoint(ck_preset, 3)
    assert mig_preset["config"]["model"]["preset"] == "2.5m"
    assert mig_preset["config"]["model"]["plan_slots"] == 3
    assert "plan_slots" not in ck_preset["config"]["model"]  # caller dict not mutated

    ck_override = {
        "model": copy.deepcopy(src),
        "config": {"model": {"override": model_config_dict(TINY)}},
    }
    mig_override = migrate_plan_checkpoint(ck_override, 5)
    assert mig_override["config"]["model"]["override"]["plan_slots"] == 5
    assert "plan_slots" not in mig_override["config"]["model"]
    assert "plan_slots" not in ck_override["config"]["model"]["override"]


def test_plan_checkpoint_hot_migration_full_stack_and_cli(
    vocab: Vocab, catalog: Catalog, gen: FrameGen, tmp_path: Path
) -> None:
    """Hot-migrate a real saved Learner checkpoint (bf16 + HL-Gauss + RelicMech + ClassMech + TacticalMech):
    1) preserves 100% of existing AdamW exp_avg/exp_avg_sq/step tensors,
    2) exact 0.0 output diff at Step 0 across all plans 0..4,
    3) runs 2 clean Learner.update steps on the migrated checkpoint (CUDA bf16 if available, else CPU),
    4) verifies CLI `python -m spire.plan_migration --in ... --out ... --plan-slots 4`!
    """
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, forecast=True, calc=True))
    cfg_old = replace(
        TINY,
        value_bins=51,
        value_vmin=-0.5,
        value_vmax=2.5,
        value_sigma=0.05,
        seat_symmetry=True,
        relic_mech=True,
        class_mech=True,
        tactical_mech=True,
    )
    cfg_new = replace(cfg_old, plan_slots=4)

    segs_old = _make_segments(vocab, tok, n_hosts=4, max_decisions=256, plan_slots=0)
    ppo_cfg = PPOConfig(
        epochs=1,
        minibatch=128,
        micro_batch=64,
        lr=1e-4,
        weight_decay=0.01,
        bf16=True,
        seed=5,
        gae=GAEConfig(gamma=0.99, lam=0.95),
    )

    torch.manual_seed(0)
    net_old = SpireNet(tok.layout, cfg_old, catalog)
    lr_old = Learner(net_old, tok, ppo_cfg, device=dev, fast=False)
    m0 = lr_old.update(segs_old)
    assert m0["nonfinite_skipped"] == 0 and np.isfinite(m0["loss_v"])

    src_pt = tmp_path / "src.pt"
    dst_pt = tmp_path / "dst.pt"
    tc_old = build(TrainConfig, {"run_name": "plan-mig", "model": {"override": cfg_old}})
    lr_old.save(src_pt, extra=checkpoint_extra(tc_old, vocab, catalog))

    # Exercise CLI entrypoint end-to-end
    py_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-B", "-m", "spire.plan_migration",
         "--in", str(src_pt), "--out", str(dst_pt), "--plan-slots", "4"],
        cwd=str(py_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, f"CLI failed:\nstdout={res.stdout}\nstderr={res.stderr}"
    assert dst_pt.exists()

    ck_old = torch.load(src_pt, map_location="cpu", weights_only=True)
    ck_new = torch.load(dst_pt, map_location="cpu", weights_only=True)
    assert ck_new["extra"]["model_config"]["plan_slots"] == 4
    assert set(ck_new["model"]) == set(ck_old["model"]) | set(PLAN_PARAM_KEYS)
    assert set(ck_new["ema"]) == set(ck_old["ema"]) | set(PLAN_PARAM_KEYS)
    for k in PLAN_PARAM_KEYS:
        assert torch.count_nonzero(ck_new["model"][k]) == 0
        assert torch.count_nonzero(ck_new["ema"][k]) == 0

    # Load migrated checkpoint into a fresh plan_slots=4 Learner (fast + CUDA graphs when CUDA is present)
    net_new = SpireNet(tok.layout, cfg_new, catalog)
    use_cuda = dev == "cuda"
    lr_new = Learner(
        net_new, tok, ppo_cfg, device=dev,
        size_fn=lambda s: tok.config.bucket(s.n_tokens),
        fast=use_cuda, graphs=use_cuda,
    )
    extra_loaded = lr_new.load(dst_pt)
    assert extra_loaded["model_config"]["plan_slots"] == 4
    assert lr_new.updates == lr_old.updates and lr_new.version == lr_old.version

    # Verify 100% of existing AdamW exp_avg / exp_avg_sq / step tensors survived bit-for-bit!
    old_names_by_id = {id(p): n for n, p in lr_old.model.named_parameters()}
    new_names_by_id = {id(p): n for n, p in lr_new.model.named_parameters()}
    old_state_by_name = {
        old_names_by_id[id(p)]: {k: v.detach().cpu() for k, v in st.items()}
        for p, st in lr_old.opt.state.items()
    }
    new_state_by_name = {
        new_names_by_id[id(p)]: {k: v.detach().cpu() for k, v in st.items()}
        for p, st in lr_new.opt.state.items()
    }
    assert len(old_state_by_name) == len(list(lr_old.model.parameters()))
    for nm, old_st in old_state_by_name.items():
        assert nm in new_state_by_name, f"missing AdamW state for {nm}"
        new_st = new_state_by_name[nm]
        assert torch.equal(new_st["step"], old_st["step"]), nm
        assert torch.equal(new_st["exp_avg"], old_st["exp_avg"]), nm
        assert torch.equal(new_st["exp_avg_sq"], old_st["exp_avg_sq"]), nm
    for nm in PLAN_PARAM_KEYS:
        assert nm not in new_state_by_name, f"new plan param {nm} should start with fresh AdamW state"

    # Verify exact 0.0 output diff at Step 0 across ALL plans 0..4 (CPU deterministic, online & EMA!)
    samples = _make_samples(tok, gen, calc=True)
    batch_cpu = tok.collate(samples)
    old_on_cpu = copy.deepcopy(lr_old.model).cpu().eval()
    new_on_cpu = copy.deepcopy(lr_new.model).cpu().eval()
    old_ema_cpu = copy.deepcopy(lr_old.ema).cpu().eval()
    new_ema_cpu = copy.deepcopy(lr_new.ema).cpu().eval()
    with torch.no_grad():
        ref_on = old_on_cpu(batch_cpu)
        ref_ema = old_ema_cpu(batch_cpu)
        for pid in (0, 1, 2, 3, 4):
            bp = _pack_cond_plan(batch_cpu, pid)
            got_on = new_on_cpu(bp)
            got_ema = new_ema_cpu(bp)
            for k in OUTPUT_KEYS:
                fin = torch.isfinite(ref_on[k])
                assert torch.equal(fin, torch.isfinite(got_on[k])), (pid, k)
                assert float((got_on[k][fin] - ref_on[k][fin]).abs().max()) == 0.0, ("online", pid, k)
                assert float((got_ema[k][fin] - ref_ema[k][fin]).abs().max()) == 0.0, ("ema", pid, k)

    # Also verify Learner.load(src_pt, migrate_plan=True) produces identical weights & AdamW state!
    lr_inline = Learner(SpireNet(tok.layout, cfg_new, catalog), tok, ppo_cfg, device="cpu", fast=False)
    lr_inline.load(src_pt, migrate_plan=True)
    for k, v in lr_new.model.state_dict().items():
        assert torch.equal(lr_inline.model.state_dict()[k], v.cpu()), k

    # Run 2 clean Learner.update steps with bf16 + HL-Gauss + RelicMech + ClassMech + TacticalMech!
    segs_plan = _make_segments(vocab, tok, n_hosts=4, max_decisions=256, plan_slots=4)
    for step_idx in range(2):
        # Match segment policy_version to learner version
        for s in segs_plan:
            s.policy_version = np.full(len(s), lr_new.version, np.int64)
        m = lr_new.update(segs_plan)
        assert m["nonfinite_skipped"] == 0, (step_idx, m)
        for mk in ("loss_pi", "loss_v", "entropy", "grad_norm"):
            assert np.isfinite(m[mk]), (step_idx, mk, m[mk])

    # Confirm all 3 plan embeddings actually updated and now have AdamW state!
    new_params = dict(lr_new.model.named_parameters())
    for nm in PLAN_PARAM_KEYS:
        p = new_params[nm]
        assert float(p.detach().abs().sum()) > 0.0, f"{nm} did not update after 2 PPO steps"
        st = lr_new.opt.state[p]
        assert float(st["step"]) > 0.0 and torch.isfinite(st["exp_avg"]).all() and torch.isfinite(st["exp_avg_sq"]).all()


# --------------------------------------------------------------------------- 5. CUDA graphs + torch.compile


@cuda
def test_plan_cuda_graphs_and_compile(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    import importlib.util

    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, forecast=True, calc=True))
    cfg = replace(
        TINY,
        value_bins=51,
        seat_symmetry=True,
        relic_mech=True,
        class_mech=True,
        tactical_mech=True,
        plan_slots=4,
    )
    segs = _make_segments(vocab, tok, n_hosts=4, max_decisions=384, plan_slots=4)

    torch.manual_seed(0)
    net = SpireNet(tok.layout, cfg, catalog)
    ppo = PPOConfig(epochs=1, minibatch=128, micro_batch=64, micro_tokens=4096, lr=1e-4, bf16=True, seed=3)
    lr_g = Learner(
        copy.deepcopy(net), tok, ppo, device="cuda",
        size_fn=lambda s: tok.config.bucket(s.n_tokens), fast=True, graphs=True,
    )
    m1 = lr_g.update(segs)
    assert m1["nonfinite_skipped"] == 0 and m1["stepper"]["captures"] > 0
    for s in segs:
        s.policy_version = np.full(len(s), lr_g.version, np.int64)
    m2 = lr_g.update(segs)
    assert m2["nonfinite_skipped"] == 0 and np.isfinite(m2["loss_v"])

    # Verify torch.compile(fullgraph=True, dynamic=True) has ZERO graph breaks on SpireNet with plan_slots=4
    samples = _make_samples(tok, gen, calc=True)
    batch = _pack_cond_plan(batch_to(tok.collate(samples), "cuda"), [i % 5 for i in range(len(samples))])
    net_c = copy.deepcopy(net).cuda().train()
    has_triton = importlib.util.find_spec("triton") is not None
    backend = "inductor" if has_triton else "aot_eager"
    compiled = torch.compile(lambda b: net_c(b), fullgraph=True, dynamic=True, backend=backend)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_c = compiled(batch)
    (out_c["value"].sum() + out_c["logits"][torch.isfinite(out_c["logits"])].sum()).backward()
    for nm in PLAN_PARAM_KEYS:
        g = dict(net_c.named_parameters())[nm].grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0.0, nm

    # Verify TorchPolicy + GraphRunner inference parity with non-zero plan embeddings
    net_eval = copy.deepcopy(lr_g.model).eval()
    pol_g = TorchPolicy(copy.deepcopy(net_eval), tok, mode="greedy", use_graphs=True)
    pol_e = TorchPolicy(copy.deepcopy(net_eval), tok, mode="greedy", use_graphs=False)
    for idx, smp in enumerate(samples):
        smp.cond[0] = (smp.cond[0] & np.int16(PLAN_ASC_MASK)) | np.int16((idx % 5) << PLAN_ID_SHIFT)
    n_act = np.array([s.n_actions for s in samples], np.int64)
    og = pol_g.finish(pol_g.launch(samples, n_act))
    oe = pol_e.finish(pol_e.launch(samples, n_act))
    assert np.allclose(og.value, oe.value, atol=5e-3)
    assert np.array_equal(og.actions, oe.actions)
