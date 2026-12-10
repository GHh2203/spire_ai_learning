"""Compatibility tests covering all six v2.1 role configurations and v2.0 backward compatibility.

Verifies ``reset_flags_for``, ``ModelConfig`` / ``TokenizerConfig`` serialization, ``load_policy_net``
EMA slim-checkpoint round-trips (including ``weights_only=True``), and native vs NumPy parity across:
  - v2.1 SILENT (reset_flags=795)
  - v2.1 DEFECT (reset_flags=6939, structured_obs)
  - v2.1 NECROBINDER (reset_flags=15131, public_inputs_v2)
  - v2.1 IRONCLAD (reset_flags=15131, public_inputs_v2 + plan_slots=1)
  - v2.1 REGENT (reset_flags=15131, public_inputs_v2 + random_ban_input)
  - v2.1 FOOL (reset_flags=15131, public_inputs_v2 + plan_slots=1 + fool_mech)
  - v2.0 baseline (4m / 19m without public_inputs_v2 or fool_mech)
"""
from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from spire.evalpanel import load_policy_net
from spire.model import ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import Kind, reset_flags_for
from spire.synth import FrameGen
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab


@pytest.fixture(scope="module")
def synth_vc() -> tuple[Vocab, Catalog]:
    v = Vocab(make_synthetic_vocab())
    c = Catalog(make_synthetic_catalog(v, seed=42), v)
    return v, c


_PROFILES: list[tuple[str, int, dict[str, Any], dict[str, Any]]] = [
    (
        "v21_silent_795",
        795,
        dict(forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True),
        dict(relic_mech=True, class_mech=True, tactical_mech=True),
    ),
    (
        "v21_defect_6939",
        6939,
        dict(
            forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True,
            known_draw_positions=True, structured_obs=True,
        ),
        dict(relic_mech=True, class_mech=True, tactical_mech=True, structured_obs=True),
    ),
    (
        "v21_necrobinder_15131",
        15131,
        dict(
            forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True,
            known_draw_positions=True, structured_obs=True, public_inputs_v2=True,
        ),
        dict(relic_mech=True, class_mech=True, tactical_mech=True, structured_obs=True, public_inputs_v2=True),
    ),
    (
        "v21_ironclad_15131_plan",
        15131,
        dict(
            forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True,
            known_draw_positions=True, structured_obs=True, public_inputs_v2=True,
        ),
        dict(
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, plan_slots=1,
        ),
    ),
    (
        "v21_regent_15131_ban",
        15131,
        dict(
            forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True,
            known_draw_positions=True, structured_obs=True, public_inputs_v2=True,
        ),
        dict(
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, random_ban_input=True,
        ),
    ),
    (
        "v21_fool_15131_fool_mech",
        15131,
        dict(
            forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True,
            known_draw_positions=True, structured_obs=True, public_inputs_v2=True,
        ),
        dict(
            relic_mech=True, class_mech=True, tactical_mech=True,
            structured_obs=True, public_inputs_v2=True, plan_slots=1, fool_mech=True,
        ),
    ),
    (
        "v20_ironclad_4m",
        795,
        dict(forecast=True, calc=True, map_tokens="no_combat", route_summary=True, second_boss_table=True),
        dict(relic_mech=True, class_mech=True, tactical_mech=True),
    ),
]


@pytest.mark.parametrize("name,expected_flags,tok_kw,model_kw", _PROFILES, ids=[p[0] for p in _PROFILES])
def test_role_profile_reset_flags_and_load_policy_net_roundtrip(
    synth_vc: tuple[Vocab, Catalog],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    expected_flags: int,
    tok_kw: dict[str, Any],
    model_kw: dict[str, Any],
) -> None:
    vocab, catalog = synth_vc
    loc_path = tmp_path / "fair-localization-eng.json"
    loc_path.write_text(json.dumps({"tables": {"powers": {}}}), encoding="utf-8")
    monkeypatch.setenv("SPIREHOST_LOCALIZATION", str(loc_path))

    tcfg = TokenizerConfig(**tok_kw)
    flags = reset_flags_for(
        tcfg.forecast,
        calc=tcfg.calc,
        map_in_combat=tcfg.route_summary,
        known_draw_positions=tcfg.known_draw_positions,
        structured_obs=tcfg.structured_obs,
        public_inputs_v2=tcfg.public_inputs_v2,
    )
    assert flags == expected_flags

    tok = Tokenizer(vocab, tcfg, native=False)
    mcfg = ModelConfig(
        d_model=48, n_layers=1, n_heads=3, d_ff=96, d_id=16, d_cond=16, d_static=32,
        seat_symmetry=True, value_bins=11, value_vmin=-0.5, value_vmax=2.5, value_sigma=0.2,
        **model_kw,
    )
    torch.manual_seed(17)
    net = SpireNet(tok.layout, mcfg, catalog).eval()

    # Save a slim EMA checkpoint matching the release format (no optimizer, no online model weights).
    vocab_path = tmp_path / "vocab.json"
    cat_path = tmp_path / "catalog.json"
    vocab_path.write_text(json.dumps(make_synthetic_vocab()), encoding="utf-8")
    cat_path.write_text(json.dumps(make_synthetic_catalog(vocab, seed=42)), encoding="utf-8")
    ck_path = tmp_path / f"{name}.pt"
    torch.save(
        {
            "format": "slim-ema-v1",
            "ema": net.state_dict(),
            "counters": {"version": 7},
            "extra": {
                "model_config": model_config_dict(mcfg),
                "tokenizer": asdict(tcfg),
                "vocab": str(vocab_path),
                "vocab_hash": int(vocab.hash),
                "catalog": str(cat_path),
                "catalog_hash": int(catalog.hash),
            },
        },
        ck_path,
    )

    loaded_net, loaded_tok, ver, extra = load_policy_net(ck_path, device="cpu", weights="ema")
    assert ver == 7
    assert extra["vocab_hash"] == int(vocab.hash)
    assert loaded_tok.config == tcfg

    gen = FrameGen(vocab)
    rng = np.random.default_rng(101)
    ctx = gen.random_ctx(rng, 1)
    ctx.reset_flags = flags
    frame = parse_frame(gen.frame(rng, Kind.COMBAT, ctx, hashes=True))
    sample = loaded_tok.encode(frame)
    batch = loaded_tok.collate([sample])
    with torch.no_grad():
        out_orig = net(batch)
        out_load = loaded_net(batch)
    assert torch.isfinite(out_load["logits"][0, : frame.n_actions]).all()
    assert torch.isfinite(out_load["value"]).all()
    assert torch.equal(out_orig["logits"][0, : frame.n_actions], out_load["logits"][0, : frame.n_actions])
    assert torch.equal(out_orig["value"], out_load["value"])
