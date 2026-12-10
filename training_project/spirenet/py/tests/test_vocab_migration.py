"""Tests for same-layout append-only vocab/catalog checkpoint migration (full and slim EMA checkpoints)."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.evalpanel import load_policy_net
from spire.learner import Learner, PPOConfig
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import Kind, reset_flags_for
from spire.synth import FrameGen
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab
from spire.vocab_migration import (
    assert_append_only_vocab,
    assert_same_static_prior_dims,
    assert_same_token_layout,
    migrate_checkpoint_vocab,
)

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32, seat_symmetry=True)
TOK_CFG = TokenizerConfig(
    public_history=False,
    cycle_ban=True,
    commit_select=True,
    forecast=True,
    calc=True,
    map_tokens="no_combat",
    route_summary=True,
    second_boss_table=True,
)


def _sample_batch(vocab: Vocab, tok: Tokenizer, seed: int = 11) -> dict[str, torch.Tensor]:
    gen = FrameGen(vocab)
    rng = np.random.default_rng(seed)
    samples = []
    for k in (Kind.COMBAT, Kind.MAP, Kind.SHOP, Kind.EVENT):
        ctx = gen.random_ctx(rng, 1, size="small")
        ctx.reset_flags = reset_flags_for(
            tok.config.forecast, ctx.reset_flags, calc=tok.config.calc, map_in_combat=tok.config.route_summary
        )
        samples.append(tok.encode(parse_frame(gen.frame(rng, int(k), ctx, size="small"))))
    return tok.collate(samples)


def _write_vocab_pair(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    old_raw = make_synthetic_vocab(scale=0.5)
    old_raw["game_version"] = "v_old"
    old_raw["vocab_version"] = 3
    # Ensure card has headroom below the 64-row boundary, and relic sits 2 entries below a 64-row boundary.
    old_raw["categories"]["card"]["entries"] = ["<PAD>", "<UNK>"] + [f"CARD_{i:04d}" for i in range(300)]
    old_raw["categories"]["relic"]["entries"] = ["<PAD>", "<UNK>"] + [f"RELIC_{i:04d}" for i in range(316)]

    new_raw = copy.deepcopy(old_raw)
    new_raw["game_version"] = "v_new"
    new_raw["vocab_version"] = 4
    new_raw["categories"]["card"]["entries"].extend(["CARD_NEW_A", "CARD_NEW_B"])
    new_raw["categories"]["card"]["retired"] = ["CARD_0005"]
    new_raw["categories"]["prompt_key"]["entries"].append("PROMPT_NEW_A")

    ov_p = tmp_path / "old_vocab.json"
    oc_p = tmp_path / "old_catalog.json"
    nv_p = tmp_path / "new_vocab.json"
    nc_p = tmp_path / "new_catalog.json"

    ov_p.write_text(json.dumps(old_raw), encoding="utf-8")
    ov = Vocab(old_raw)
    oc_p.write_text(json.dumps(make_synthetic_catalog(ov, seed=1)), encoding="utf-8")

    nv_p.write_text(json.dumps(new_raw), encoding="utf-8")
    nv = Vocab(new_raw)
    nc_p.write_text(json.dumps(make_synthetic_catalog(nv, seed=2)), encoding="utf-8")
    return ov_p, oc_p, nv_p, nc_p


def _save_trained(path: Path, vp: Path, cp: Path, *, slim: bool = False) -> None:
    vocab = Vocab.load(vp)
    catalog = Catalog.load(cp, vocab)
    tok = Tokenizer(vocab, TOK_CFG, native=False)
    torch.manual_seed(42)
    net = SpireNet(tok.layout, TINY, catalog)
    ppo = PPOConfig(lr=3e-4, weight_decay=0.01, minibatch=8, micro_batch=4, epochs=1)
    learner = Learner(net, tok, ppo, device="cpu", fast=False)
    batch = _sample_batch(vocab, tok)
    out = learner.model(batch)
    loss = out["value"].pow(2).mean() + out["pwin_logit"].pow(2).mean()
    learner.opt.zero_grad()
    loss.backward()
    learner.opt.step()
    learner._ema_step()
    learner.version = 5
    learner.updates = 5
    learner.samples_seen = 1234
    extra: dict[str, Any] = {
        "model_config": model_config_dict(TINY),
        "tokenizer": json.loads(json.dumps(asdict(TOK_CFG))),
        "vocab": vp.name if slim else str(vp),
        "catalog": cp.name if slim else str(cp),
        "vocab_hash": vocab.hash,
        "catalog_hash": catalog.hash,
        "run": "test-vocab-mig",
    }
    full_path = path.with_name(path.name + ".full") if slim else path
    learner.save(full_path, extra=extra)
    if slim:
        ck = torch.load(full_path, map_location="cpu", weights_only=True)
        slim_ck = {k: ck[k] for k in ("format", "ema", "extra", "counters", "config")}
        torch.save(slim_ck, path)
        full_path.unlink()


@pytest.mark.parametrize("slim", (False, True))
def test_migrate_checkpoint_vocab_roundtrip(tmp_path: Path, slim: bool) -> None:
    ov_p, oc_p, nv_p, nc_p = _write_vocab_pair(tmp_path)
    src = tmp_path / ("slim_old.pt" if slim else "full_old.pt")
    dst = tmp_path / ("slim_new.pt" if slim else "full_new.pt")
    _save_trained(src, ov_p, oc_p, slim=slim)

    info = migrate_checkpoint_vocab(
        src,
        dst,
        old_vocab_path=ov_p,
        old_catalog_path=oc_p,
        new_vocab_path=nv_p,
        new_catalog_path=nc_p,
    )
    assert info["slim"] is slim
    assert info["weights_untouched"] is True
    assert info["added"]["card"] == ["CARD_NEW_A", "CARD_NEW_B"]
    assert info["newly_retired"]["card"] == ["CARD_0005"]

    ck_old = torch.load(src, map_location="cpu", weights_only=True)
    ck_new = torch.load(dst, map_location="cpu", weights_only=True)
    assert set(ck_old) == set(ck_new)
    for k in ck_old["ema"]:
        assert torch.equal(ck_old["ema"][k], ck_new["ema"][k]), k
    if not slim:
        for k in ck_old["model"]:
            assert torch.equal(ck_old["model"][k], ck_new["model"][k]), k

    nv = Vocab.load(nv_p)
    nc = Catalog.load(nc_p, nv)
    assert ck_new["extra"]["vocab_hash"] == nv.hash
    assert ck_new["extra"]["catalog_hash"] == nc.hash
    assert ck_new["extra"]["vocab_version"] == 4
    assert ck_new["extra"]["game_version"] == "v_new"
    if slim:
        assert ck_new["extra"]["vocab"] == nv_p.name
        assert ck_new["extra"]["catalog"] == nc_p.name

    net, tok, ver, _ = load_policy_net(dst, device="cpu", weights="ema", vocab_path=nv_p, catalog_path=nc_p)
    assert ver == 5
    with torch.no_grad():
        out = net(_sample_batch(nv, tok, seed=99))
    for k in OUTPUT_KEYS[1:]:
        assert torch.isfinite(out[k]).all(), k


def test_migrate_checkpoint_vocab_rejects_violations(tmp_path: Path) -> None:
    ov_p, oc_p, nv_p, nc_p = _write_vocab_pair(tmp_path)
    src = tmp_path / "src.pt"
    _save_trained(src, ov_p, oc_p, slim=True)
    ov = Vocab.load(ov_p)
    base_new_raw = json.loads(nv_p.read_text(encoding="utf-8"))

    # 1. Crossing 64-row padding boundary (+3 relics: 318 -> 321, embedding_rows 448 -> 512)
    cross_raw = copy.deepcopy(base_new_raw)
    cross_raw["categories"]["relic"]["entries"].extend(["R_A", "R_B", "R_C"])
    cross_p = tmp_path / "cross.json"
    cross_p.write_text(json.dumps(cross_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="64-row padding boundary"):
        migrate_checkpoint_vocab(src, tmp_path / "fail1.pt", old_vocab_path=ov_p, new_vocab_path=cross_p, new_catalog_path=nc_p)
    with pytest.raises(ValueError, match="TokenLayout.regions mismatch"):
        assert_same_token_layout(Tokenizer(ov, TOK_CFG, native=False).layout, Tokenizer(Vocab.load(cross_p), TOK_CFG, native=False).layout)

    # 2. Non-append-only mutation
    mut_raw = copy.deepcopy(base_new_raw)
    mut_raw["categories"]["card"]["entries"][10] = "MUTATED_ENTRY"
    mut_p = tmp_path / "mut.json"
    mut_p.write_text(json.dumps(mut_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="append-only violated"):
        assert_append_only_vocab(ov, Vocab.load(mut_p))

    # 3. StaticPrior width drift
    pool_raw = copy.deepcopy(base_new_raw)
    pool_raw["categories"]["card_pool"]["entries"].append("EXTRA_POOL")
    pool_p = tmp_path / "pool.json"
    pool_p.write_text(json.dumps(pool_raw), encoding="utf-8")
    with pytest.raises(ValueError, match="StaticPrior input width changed"):
        assert_same_static_prior_dims(ov, Vocab.load(pool_p))

    # 4. Existing destination refused
    existing = tmp_path / "exists.pt"
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="already exists"):
        migrate_checkpoint_vocab(src, existing, old_vocab_path=ov_p, new_vocab_path=nv_p, new_catalog_path=nc_p)
