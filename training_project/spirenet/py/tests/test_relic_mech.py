"""Unit tests for RelicMech (auto-parsed relic mechanism prior + zero-hop global trigger summary)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from spire.learner import _param_groups
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import ResetCmd
from spire.relic_mech import (
    M_CARD_LIMIT_LE,
    M_CNT_ATTACK_PERSIST,
    M_CNT_ATTACK_TURN,
    M_CONSERVE_ENERGY,
    M_DECK_ADD_ONGOING,
    M_END_BLOCK,
    M_NO_ATTACK,
    build_relic_mech_tables,
    parse_relic_entry,
)
from spire.relic_mech_migration import ADDED, migrate_relic_mech_optimizer, migrate_relic_mech_weights
from spire.schema import RESET_FLAGS_DEFAULT, reset_flags_for
from spire.synth import FakeHost
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, synthetic_vocab_catalog


def test_parse_real_catalog_if_present() -> None:
    scratch = Path(__file__).resolve().parents[2] / "host" / "vocab"
    if not (scratch / "catalog.json").exists():
        return
    vocab = Vocab.load(scratch / "vocab.json")
    catalog = Catalog.load(scratch / "catalog.json", vocab)
    mech, thresh = build_relic_mech_tables(catalog, vocab.embedding_rows("relic"))

    def check(name: str, col: int, exp_th: int) -> None:
        i = vocab.id("relic", name)
        assert mech[i, col] == 1.0, f"{name} missing col {col}"
        assert int(thresh[i]) == exp_th, f"{name} thresh {thresh[i]} != {exp_th}"

    check("BOOK_OF_FIVE_RINGS", M_DECK_ADD_ONGOING, 5)
    check("ICE_CREAM", M_CONSERVE_ENERGY, 0)
    check("PEN_NIB", M_CNT_ATTACK_PERSIST, 10)
    check("NUNCHAKU", M_CNT_ATTACK_PERSIST, 10)
    check("POCKETWATCH", M_CARD_LIMIT_LE, 3)
    check("SHURIKEN", M_CNT_ATTACK_TURN, 3)
    check("KUNAI", M_CNT_ATTACK_TURN, 3)
    check("ORNAMENTAL_FAN", M_CNT_ATTACK_TURN, 3)
    check("KUSARIGAMA", M_CNT_ATTACK_TURN, 3)
    check("ART_OF_WAR", M_NO_ATTACK, 0)
    check("PARRYING_SHIELD", M_END_BLOCK, 0)
    # One-shot upon pickup relics must NOT trigger ongoing DECK_ADD_ONGOING
    for oneshot in ("ARCANE_SCROLL", "DISTINGUISHED_CAPE", "HEFTY_TABLET"):
        i = vocab.id("relic", oneshot)
        assert mech[i, M_DECK_ADD_ONGOING] == 0.0, f"{oneshot} falsely tagged DECK_ADD_ONGOING"

    # Regression: newly added ShowCounter relic thresholds + countdown relic flags
    from spire.relic_mech import build_relic_countdown_table
    cd = build_relic_countdown_table(catalog, vocab.embedding_rows("relic"))
    for nm, exp_th in (
        ("PAELS_WING", 2),
        ("BRILLIANT_SCARF", 6),
        ("GALACTIC_DUST", 10),
        ("JOSS_PAPER", 5),
        ("METRONOME", 7),
        ("GIRYA", 3),
        ("LASTING_CANDY", 2),
        ("PAELS_TOOTH", 5),
    ):
        if nm in vocab["relic"].index:
            i = vocab.id("relic", nm)
            assert int(thresh[i]) == exp_th, f"{nm} thresh {thresh[i]} != {exp_th}"
    for nm in ("WONGOS_MYSTERY_TICKET", "WINGED_BOOTS", "EMBER_TEA", "BONE_TEA", "PAELS_LEGION"):
        if nm in vocab["relic"].index:
            assert bool(cd[vocab.id("relic", nm)]), f"{nm} must be marked countdown"
    assert not bool(cd[vocab.id("relic", "BOOK_OF_FIVE_RINGS")])


def test_model_config_dict_omits_when_false() -> None:
    c0 = ModelConfig()
    assert "relic_mech" not in model_config_dict(c0)
    c1 = ModelConfig(relic_mech=True)
    assert model_config_dict(c1)["relic_mech"] is True


def test_bit_exact_migration_and_gradients() -> None:
    vocab, catalog = synthetic_vocab_catalog(seed=7, scale=0.25)
    # Inject a known counter relic entry into synthetic catalog
    catalog.entries["relic"][2]["text"] = "Every [blue]{Cards}[/blue] cards you add to your Deck, heal 20 HP."
    catalog.entries["relic"][2]["vars"] = {"Cards": {"base": 5}}
    catalog.entries["relic"][3]["text"] = "Energy is now conserved between turns."
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, calc=True,
                                           map_tokens="no_combat", route_summary=True, second_boss_table=True))
    host = FakeHost(vocab, seed=11)
    cmd = ResetCmd((vocab.id("character", "DEFECT"),), ascension=10,
                   flags=reset_flags_for(False, RESET_FLAGS_DEFAULT, calc=True, map_in_combat=True))
    samples = []
    f = host.reset_with(cmd)
    for _ in range(8):
        samples.append(tok.encode(f))
        if f.n_actions == 0:
            f = host.reset_with(cmd)
        else:
            f = host.step(0)
            if f.result != 0:
                f = host.reset_with(cmd)
    batch = tok.collate(samples)

    torch.manual_seed(42)
    cfg0 = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
    net0 = SpireNet(tok.layout, cfg0, catalog).eval()
    opt0 = torch.optim.AdamW(_param_groups(net0, 1e-4), lr=1e-3)
    # Take 2 steps on net0 so Adam state is populated
    net0.train()
    for _ in range(2):
        out = net0(batch)
        loss = out["value"].pow(2).mean() + out["pwin_logit"].pow(2).mean()
        opt0.zero_grad()
        loss.backward()
        opt0.step()
    net0.eval()
    with torch.no_grad():
        ref = net0(batch)

    # Migrate to relic_mech=True
    cfg1 = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32, relic_mech=True)
    net1 = SpireNet(tok.layout, cfg1, catalog).eval()
    w1 = migrate_relic_mech_weights(net0.state_dict(), net1)
    net1.load_state_dict(w1)
    opt1 = torch.optim.AdamW(_param_groups(net1, 1e-4), lr=1e-3)
    opt1_sd = migrate_relic_mech_optimizer(opt0.state_dict(), net1, opt1)
    opt1.load_state_dict(opt1_sd)

    with torch.no_grad():
        got = net1(batch)
    for k in ("logits", "value", "pwin_logit", "floors_pred", "hp_pred"):
        assert torch.equal(ref[k], got[k]), f"migration broke bit-exactness on {k}: max diff={(ref[k]-got[k]).abs().max()}"

    # Verify Step-1 full-strength finite gradients flow directly into projections (no zero-gate saddle!)
    net1.train()
    out1 = net1(batch)
    loss1 = out1["value"].pow(2).mean()
    opt1.zero_grad()
    loss1.backward()
    assert net1.relic_mech is not None
    for pname in ("relic_in", "global_in", "global_post"):
        g = getattr(net1.relic_mech, pname).weight.grad
        assert g is not None and torch.isfinite(g).all(), pname
    assert float(net1.relic_mech.relic_in.weight.grad.abs().max()) > 0.0
    opt1.step()
    # Second step: now relic_in is non-zero -> finite grads on all 5 ADDED params including embeddings
    out2 = net1(batch)
    loss2 = out2["value"].pow(2).mean()
    opt1.zero_grad()
    loss2.backward()
    for nm in ADDED:
        p = dict(net1.named_parameters())[nm]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad grad for {nm}"
    assert float(net1.relic_mech.cnt_emb.weight.grad.abs().max()) > 0.0
    opt1.step()
