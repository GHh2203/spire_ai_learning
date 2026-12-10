"""Configuration schema of two practice features whose implementation is not part of the public release.

The dataclasses are published unchanged so that every run configuration parses; both features are off by default
(``ExplorerConfig.p_episode = 0``, ``ConstructedConfig.actors = 0``) and are off in every released run
configuration. Switching one on reaches :mod:`spire.unreleased`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ExplorerConfig:
    """Scout-only draft explorer (zero hardcoded card/mechanic/family lists).

    Active scout seat-episodes (drawn with probability ``p_episode``) select one of three modes:
    * ``group`` (probability ``p_group``, when catalog mechanic groups exist for the character): draws one
      auto-discovered mechanic group from ``catalog.json`` (or a pair of 2 distinct groups with probability
      ``p_group_pair``) plus ``[group_extra_min, group_extra_max]`` random cards, with per-card copy caps
      in ``[group_cap_min, group_cap_max]``;
    * ``concentrated`` (probability ``p_concentrated``): draws ``[conc_min, conc_max]`` random cards with
      per-card copy caps in ``[conc_cap_min, conc_cap_max]``;
    * ``broad`` (remaining probability ``1 - p_group - p_concentrated``): draws a fraction
      ``[prefer_min, prefer_max]`` of draftable cards with copy caps in ``[cap_min, cap_max]``.

    All active modes also draw a disjoint random avoid subset (fraction in ``[avoid_min, avoid_max]``), a
    steering probability ``eps`` in ``[eps_min, eps_max]``, and thin-deck Skip with probability ``p_thin``.
    """

    p_episode: float = 0.0
    prefer_min: float = 0.12
    prefer_max: float = 0.28
    avoid_min: float = 0.0
    avoid_max: float = 0.50
    eps_min: float = 0.65
    eps_max: float = 0.90
    cap_min: int = 1
    cap_max: int = 3
    p_thin: float = 0.50
    thin_deck: int = 24
    start_floor: int = 0
    seed: int = 0
    # Explorer v2 (§6.3): auto-discovered catalog mechanic groups + concentrated high-cap subsets
    p_group: float = 0.0
    p_group_pair: float = 0.35
    group_extra_min: int = 0
    group_extra_max: int = 3
    group_cap_min: int = 3
    group_cap_max: int = 5
    p_concentrated: float = 0.0
    conc_min: int = 4
    conc_max: int = 8
    conc_cap_min: int = 3
    conc_cap_max: int = 5
    # Explorer v3 (§6.4): full-deck scout control (hard deck cap, shop, removal/transform, upgrade)
    deck_cap: int = 0
    steer_shop: bool = False
    steer_removal: bool = False
    steer_upgrade: bool = False

    def __post_init__(self) -> None:
        assert math.isfinite(self.p_episode) and 0.0 <= self.p_episode <= 1.0, self.p_episode
        assert math.isfinite(self.prefer_min) and math.isfinite(self.prefer_max)
        assert 0.0 < self.prefer_min <= self.prefer_max <= 1.0, (self.prefer_min, self.prefer_max)
        assert math.isfinite(self.avoid_min) and math.isfinite(self.avoid_max)
        assert 0.0 <= self.avoid_min <= self.avoid_max <= 1.0, (self.avoid_min, self.avoid_max)
        assert math.isfinite(self.eps_min) and math.isfinite(self.eps_max)
        assert 0.0 <= self.eps_min <= self.eps_max <= 1.0, (self.eps_min, self.eps_max)
        assert 1 <= self.cap_min <= self.cap_max, (self.cap_min, self.cap_max)
        assert math.isfinite(self.p_thin) and 0.0 <= self.p_thin <= 1.0, self.p_thin
        assert self.thin_deck >= 0 and self.start_floor >= 0, (self.thin_deck, self.start_floor)
        assert self.deck_cap >= 0, self.deck_cap
        assert math.isfinite(self.p_group) and 0.0 <= self.p_group <= 1.0, self.p_group
        assert math.isfinite(self.p_group_pair) and 0.0 <= self.p_group_pair <= 1.0, self.p_group_pair
        assert math.isfinite(self.p_concentrated) and 0.0 <= self.p_concentrated <= 1.0, self.p_concentrated
        assert self.p_group + self.p_concentrated <= 1.0 + 1e-9, (self.p_group, self.p_concentrated)
        assert 0 <= self.group_extra_min <= self.group_extra_max, (self.group_extra_min, self.group_extra_max)
        assert 1 <= self.group_cap_min <= self.group_cap_max, (self.group_cap_min, self.group_cap_max)
        assert 1 <= self.conc_min <= self.conc_max, (self.conc_min, self.conc_max)
        assert 1 <= self.conc_cap_min <= self.conc_cap_max, (self.conc_cap_min, self.conc_cap_max)
        assert not self.on or self.eps_max > 0.0, "explorer.p_episode > 0 requires explorer.eps_max > 0"

    @property
    def on(self) -> bool:
        return self.p_episode > 0.0


@dataclass(frozen=True)
class ConstructedConfig:
    """Configuration for constructed door-fight practice actors (§6.5 / §6.6 / §10).

    Supports either the in-process Rust Cut #51 backend (``native_so``) or the Linux C# Host
    ``--serve --search`` backend (``host_config``, ``CmdFork`` + ``CmdForkDeck``).
    """

    actors: int = 0
    native_so: str = ""
    host_config: str = ""
    socket_dir: str = "/tmp/spire-cdeck"
    threads: int = 4
    harvester_envs: int = 16
    active_fights: int = 48
    k_siblings: int = 4
    rloo_alpha: float = 0.5
    max_door_bank: int = 32
    min_door_bank: int = 4
    door_min_act: int = 1  # 0-indexed: 1 = Act 2 & Act 3
    door_include_act1_boss: bool = False
    door_room_types: tuple[str, ...] = ("Elite", "Boss")
    door_boss_slot: str = "any"  # "any" | "first" (Boss A only) | "second" (Boss B only)
    door_filter: str = "all"  # "all" | "lost" (only lost runs) | "lost_or_close" (lost or post-door HP <= close_hp_frac)
    door_close_hp_frac: float = 0.60
    door_reuse_limit: int = 16
    continue_to_terminal: bool = False  # True: play A->B through Boss B to true TERMINAL (unmasked win/floors)
    rloo_sibling_barrier: bool = False  # True: buffer sibling segments until all K resolve, then flush contiguously
    rloo_barrier_timeout_s: float = 30.0
    max_fight_steps: int = 2000
    harvester_max_steps: int = 6000
    seed_decks_file: str = ""
    p_group: float = 0.45
    p_seed: float = 0.35
    p_archive: float = 0.20
    p_own_deck: float = 0.0  # >0: play model's own unsteered deck via MODE_RESAMPLE (p_own_deck=1.0 -> 0% deck swaps)
    p_neighbour: float = 0.55
    archive_min_fights: int = 200
    archive_max_size: int = 32
    archive_save_interval_s: float = 300.0
    # §6.7: same-door, same-seed paired duel promotion thresholds (no unpaired 12-fight noise!)
    archive_promote_pairs: int = 200
    archive_promote_z: float = 2.5
    archive_futility_pairs: int = 60
    archive_futility_z: float = -2.0

    def __post_init__(self) -> None:
        assert self.actors >= 0, self.actors
        assert not (self.enabled and self.native_so and self.host_config), \
            "constructed: set either native_so or host_config, not both"
        assert self.threads >= 1, self.threads
        assert self.harvester_envs >= 1, self.harvester_envs
        assert self.active_fights >= 1, self.active_fights
        assert self.k_siblings >= 1, self.k_siblings
        assert math.isfinite(self.rloo_alpha) and 0.0 <= self.rloo_alpha <= 1.0, self.rloo_alpha
        assert 1 <= self.min_door_bank <= self.max_door_bank, (self.min_door_bank, self.max_door_bank)
        assert 0 <= self.door_min_act <= 2, self.door_min_act
        assert len(self.door_room_types) >= 1, self.door_room_types
        assert self.door_boss_slot in ("any", "first", "second"), self.door_boss_slot
        assert self.door_filter in ("all", "lost", "lost_or_close"), self.door_filter
        assert math.isfinite(self.door_close_hp_frac) and 0.0 <= self.door_close_hp_frac <= 1.0, self.door_close_hp_frac
        assert self.door_reuse_limit >= 1, self.door_reuse_limit
        assert not self.rloo_sibling_barrier or self.rloo_alpha > 0.0, \
            "constructed.rloo_sibling_barrier requires constructed.rloo_alpha > 0"
        assert math.isfinite(self.rloo_barrier_timeout_s) and self.rloo_barrier_timeout_s > 0.0, \
            self.rloo_barrier_timeout_s
        assert self.max_fight_steps >= 1 and self.harvester_max_steps >= 1
        for name, p in (("p_group", self.p_group), ("p_seed", self.p_seed),
                        ("p_archive", self.p_archive), ("p_own_deck", self.p_own_deck),
                        ("p_neighbour", self.p_neighbour)):
            assert math.isfinite(p) and 0.0 <= p <= 1.0, (name, p)
        assert not self.enabled or (self.p_group + self.p_seed + self.p_archive + self.p_own_deck) > 0.0, \
            "constructed: at least one of p_group, p_seed, p_archive, p_own_deck must be positive"
        assert self.archive_min_fights >= 1 and self.archive_max_size >= 1
        assert math.isfinite(self.archive_save_interval_s) and self.archive_save_interval_s > 0.0
        assert self.archive_promote_pairs >= 1, self.archive_promote_pairs
        assert math.isfinite(self.archive_promote_z) and self.archive_promote_z > 0.0, self.archive_promote_z
        assert self.archive_futility_pairs >= 0, self.archive_futility_pairs
        assert math.isfinite(self.archive_futility_z) and self.archive_futility_z <= 0.0, self.archive_futility_z

    @property
    def enabled(self) -> bool:
        return self.actors > 0
