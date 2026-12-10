"""The release boundary: practice features whose implementation is not published (``spire.unreleased``).

Their configuration schema parses (``spire.practice_config``), every released run configuration leaves them off, and
each place that reaches a placeholder is behind one of the three switches checked here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from spire import unreleased
from spire.practice_config import ConstructedConfig, ExplorerConfig
from spire.train import TrainConfig, actor_layout, build, config_dict

RUNS = sorted((Path(__file__).resolve().parents[1] / "configs" / "runs").glob("*.json"))


def test_run_configs_are_present() -> None:
    assert RUNS


@pytest.mark.parametrize("path", RUNS, ids=lambda p: p.stem)
def test_released_run_config_reaches_no_placeholder(path: Path) -> None:
    cfg = build(TrainConfig, json.loads(path.read_text(encoding="utf-8")))
    # actor.py: RandomCardExplorer is built iff practice.explorer.on
    assert not cfg.practice.explorer.on
    # actor.py: is_neighbour_candidate / select_neighbour_alternatives are called iff practice.neighbour_prob > 0
    assert cfg.practice.neighbour_prob == 0.0
    # train.py: ConstructedActor is built iff an actor slot's layout carries the constructed config;
    #           load_seed_decks_file is called iff constructed.enabled and constructed.seed_decks_file
    assert not cfg.constructed.enabled
    assert all(actor_layout(cfg, slot).constructed is None for slot in range(cfg.actor.actors))
    assert "constructed" not in config_dict(cfg)


def test_placeholders_refuse() -> None:
    for make in (unreleased.RandomCardExplorer, unreleased.ConstructedActor, unreleased.is_neighbour_candidate,
                 unreleased.select_neighbour_alternatives, unreleased.load_seed_decks_file):
        with pytest.raises(NotImplementedError, match="not part of the public release"):
            make()


def test_schema_of_the_unreleased_features_parses() -> None:
    assert not ExplorerConfig().on and not ConstructedConfig().enabled
    cfg = build(TrainConfig, {"run_name": "t",
                              "practice": {"scouts": True, "explorer": {"p_episode": 0.25, "p_group": 0.5}},
                              "constructed": {"harvester_envs": 8}})
    assert cfg.practice.explorer.on and cfg.practice.explorer.p_group == 0.5
    assert cfg.constructed.harvester_envs == 8 and not cfg.constructed.enabled
