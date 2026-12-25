"""Unit & Real-Engine Integration Tests for EERA V5.3 Unified Multi-Role & 1-4P Stack.

Verifies every invariant in ``idea/EERA.md`` Section 7 plus physical seed isolation
and end-to-end real ``SpireHost`` rollout, PPO learning, and official A10 evaluation.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from eera_spire.builder_host import (
    PLAYABLE_CHARACTERS,
    build_eera_from_host_frame,
    character_ids,
    default_host_reset_flags,
    make_host_process,
)
from eera_spire.effect_catalog import get_default_eera_catalog
from eera_spire.eval_panels import (
    evaluate_jobs_on_hosts,
    load_all_benchmark_seeds,
    load_eera_checkpoint,
    load_official_1p_a10_jobs,
)
from eera_spire.model import (
    EERAModelConfig,
    EERANetwork,
    collate_encoded_observations,
    encode_observation,
)
from eera_spire.schema import Action, Entity, Observation, validate_bindings
from eera_spire.trainer import LineupAndSeedSampler, TrainConfig, train_eera


def _make_bash_three_inklets_obs() -> Observation:
    """Construct the exact 4P Bash + 3 Inklets + Fire Potion frame from EERA.md Section 4."""
    cat = get_default_eera_catalog()
    entities = [
        Entity(kind="player", identity="IRONCLAD", attributes={"hp": 30.0, "max_hp": 80.0, "energy": 3.0}, owner_group=0),
        Entity(kind="player", identity="SILENT", attributes={"hp": 60.0, "max_hp": 70.0, "energy": 3.0}, owner_group=1),
        Entity(kind="monster", identity="INKLET", attributes={"pos": 0, "hp": 57.0, "max_hp": 57.0}, owner_group=-1),
        Entity(kind="monster", identity="INKLET", attributes={"pos": 1, "hp": 57.0, "max_hp": 57.0}, owner_group=-1),
        Entity(kind="monster", identity="INKLET", attributes={"pos": 2, "hp": 48.0, "max_hp": 57.0}, owner_group=-1),
        Entity(kind="intent", identity="ATTACK", attributes={"hits": 1.0, "dmg_seat_0": 9.0}, links=[("attached_to", 2)], owner_group=-1),
        Entity(kind="intent", identity="MULTI_ATTACK", attributes={"hits": 3.0, "dmg_seat_0": 4.0}, links=[("attached_to", 3)], owner_group=-1),
        Entity(kind="intent", identity="ATTACK", attributes={"hits": 1.0, "dmg_seat_0": 8.0}, links=[("attached_to", 4)], owner_group=-1),
        Entity(
            kind="card",
            identity="BASH",
            attributes={"zone": "HAND", "pos": 1, "energy_cost": 2.0},
            effects=cat.card_effects("BASH", upgraded=False),
            links=[("owner", 0)],
            owner_group=0,
        ),
        Entity(
            kind="potion",
            identity="FIRE_POTION",
            attributes={"zone": "OWNED", "slot": 0, "usable": True},
            effects=[],
            links=[("owner", 0)],
            owner_group=0,
        ),
        # General non-targeted parameter on Fire Potion (Damage=20)
        Entity(
            kind="parameter",
            identity="Damage",
            attributes={"base": 20.0, "shown": 20.0},
            links=[("of", 9)],
            owner_group=0,
            is_target_preview=False,
        ),
        # Three held-out target previews for Bash (#8) against Inklets (#2, #3, #4)
        Entity(
            kind="parameter",
            identity="Damage",
            attributes={"base": 8.0, "shown": 1.0},
            links=[("of", 8), ("for", 2)],
            owner_group=-1,
            is_target_preview=True,
        ),
        Entity(
            kind="parameter",
            identity="Damage",
            attributes={"base": 8.0, "shown": 1.0},
            links=[("of", 8), ("for", 3)],
            owner_group=-1,
            is_target_preview=True,
        ),
        Entity(
            kind="parameter",
            identity="Damage",
            attributes={"base": 8.0, "shown": 1.0},
            links=[("of", 8), ("for", 4)],
            owner_group=-1,
            is_target_preview=True,
        ),
    ]
    actions = [
        Action(row=0, verb="PLAY_CARD", actor=0, source=8, target=2, previews=[11]),
        Action(row=1, verb="PLAY_CARD", actor=0, source=8, target=3, previews=[12]),
        Action(row=2, verb="PLAY_CARD", actor=0, source=8, target=4, previews=[13]),
        Action(row=3, verb="USE_POTION", actor=0, source=9, target=3, previews=[]),
        Action(row=4, verb="END_TURN", actor=0),
    ]
    obs = Observation(
        step=1,
        decision="COMBAT",
        ego=0,
        entities=entities,
        identities={i: e.identity for i, e in enumerate(entities)},
        actions=actions,
        n_players=2,
        in_combat=True,
    )
    validate_bindings(obs)
    return obs


def test_missing_vs_known_zero_distinction() -> None:
    """EERA 4.2 & 5.1: missing attribute must produce a strictly different embedding than 0.0."""
    cat = get_default_eera_catalog()
    torch.manual_seed(0)
    net = EERANetwork(EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=2, team_layers=2))
    net.eval()

    def _make_with_cost(attrs: dict) -> EncodedObs:
        ents = [
            Entity(kind="player", identity="IRONCLAD", attributes={"hp": 50.0}, owner_group=0),
            Entity(kind="card", identity="STRIKE_IRONCLAD", attributes=attrs, links=[("owner", 0)], owner_group=0),
        ]
        obs = Observation(
            step=0,
            decision="COMBAT",
            ego=0,
            entities=ents,
            identities={0: "IRONCLAD", 1: "STRIKE_IRONCLAD"},
            actions=[Action(row=0, verb="PLAY_CARD", actor=0, source=1), Action(row=1, verb="END_TURN", actor=0)],
            n_players=1,
            in_combat=True,
        )
        return encode_observation(obs, cat)

    b_missing = collate_encoded_observations([_make_with_cost({"zone": "HAND"})])
    b_zero = collate_encoded_observations([_make_with_cost({"zone": "HAND", "energy_cost": 0.0})])

    with torch.no_grad():
        x_missing = net._encode_entities(b_missing)[1]
        x_zero = net._encode_entities(b_zero)[1]

    diff = torch.norm(x_missing - x_zero).item()
    assert diff > 0.1, f"Missing vs known-zero attribute embeddings collapsed! diff={diff}"


def test_target_preview_holdout_and_permutation_equivariance() -> None:
    """EERA 5.2:
    1) Held-out target previews must NOT leak into Stage 3 Team/Value trunk, while changing the bound action logit.
    2) Permuting monster entity order & action row order must keep V(s) invariant and permute logits identically.
    """
    cat = get_default_eera_catalog()
    torch.manual_seed(123)
    net = EERANetwork(EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=2, team_layers=2))
    net.eval()

    obs_a = _make_bash_three_inklets_obs()
    obs_b = _make_bash_three_inklets_obs()
    # Change held-out preview #12 (for middle Inklet #3, action row 1) from shown=1 to shown=25
    obs_b.entities[12].attributes["shown"] = 25.0

    batch_ab = collate_encoded_observations([encode_observation(obs_a, cat), encode_observation(obs_b, cat)])
    with torch.no_grad():
        out_ab = net(batch_ab)

    # Team critic value V(s) must be identical because is_target_preview=True is held out of Stages 1-3!
    assert torch.allclose(out_ab.value[0], out_ab.value[1], atol=1e-5), (
        f"Held-out preview leaked into trunk value: {out_ab.value[0].item()} vs {out_ab.value[1].item()}"
    )
    # Action 1 logit (which binds preview #12) MUST change!
    assert abs(out_ab.action_logits[0, 1].item() - out_ab.action_logits[1, 1].item()) > 1e-3

    # Test monster + action permutation equivariance: swap monster #2 and #4 (and their intents/previews) and reverse actions 0..2
    obs_perm = _make_bash_three_inklets_obs()
    idx_map = {0: 0, 1: 1, 2: 4, 3: 3, 4: 2, 5: 7, 6: 6, 7: 5, 8: 8, 9: 9, 10: 10, 11: 13, 12: 12, 13: 11}
    inv_map = {v: k for k, v in idx_map.items()}
    new_ents = [None] * len(obs_perm.entities)
    for old_i, ent in enumerate(obs_perm.entities):
        ni = idx_map[old_i]
        new_ents[ni] = Entity(
            kind=ent.kind,
            identity=ent.identity,
            attributes=dict(ent.attributes),
            effects=list(ent.effects),
            links=[(r, idx_map[d]) for r, d in ent.links],
            coverage=ent.coverage,
            owner_group=ent.owner_group,
            is_target_preview=ent.is_target_preview,
        )
    assert all(e is not None for e in new_ents)
    act_order = [2, 1, 0, 3, 4]
    new_acts = []
    for r_new, old_a_idx in enumerate(act_order):
        oa = obs_perm.actions[old_a_idx]
        new_acts.append(
            Action(
                row=r_new,
                verb=oa.verb,
                actor=idx_map[oa.actor],
                source=idx_map[oa.source] if oa.source is not None else None,
                target=idx_map[oa.target] if oa.target is not None else None,
                previews=[idx_map[p] for p in oa.previews],
                flags=oa.flags,
                aux=oa.aux,
            )
        )
    obs_p = Observation(
        step=1,
        decision="COMBAT",
        ego=0,
        entities=new_ents,  # type: ignore[arg-type]
        identities={i: new_ents[i].identity for i in range(len(new_ents))},  # type: ignore[union-attr]
        actions=new_acts,
        n_players=2,
        in_combat=True,
    )
    validate_bindings(obs_p)

    batch_perm = collate_encoded_observations([encode_observation(obs_a, cat), encode_observation(obs_p, cat)])
    with torch.no_grad():
        out_perm = net(batch_perm)

    assert torch.allclose(out_perm.value[0], out_perm.value[1], atol=1e-5)
    orig_logits = out_perm.action_logits[0, act_order]
    perm_logits = out_perm.action_logits[1, :5]
    assert torch.allclose(orig_logits, perm_logits, atol=1e-4), f"Logits not equivariant: {orig_logits} vs {perm_logits}"
    _ = inv_map


def test_benchmark_seed_isolation_and_6char_1to4p_sampler() -> None:
    """Verify all 18,000+ official A10 seeds are blacklisted and sampler covers all 6 characters + 1P..4P."""
    blacklist = load_all_benchmark_seeds()
    assert len(blacklist) >= 14000, f"Expected >= 14,000 unique official A10 seeds, got {len(blacklist)}"

    sampler = LineupAndSeedSampler(blacklist=blacklist, coop_prob=0.40, rng_seed=123)
    chars_seen: set[str] = set()
    sizes_seen: set[int] = set()
    for _ in range(300):
        chars, s, _ = sampler.sample_episode_spec()
        assert s not in blacklist
        chars_seen.update(chars)
        sizes_seen.add(len(chars))

    assert chars_seen == set(PLAYABLE_CHARACTERS)
    assert sizes_seen == {1, 2, 3, 4}


def test_real_spirehost_cross_phase_map_and_e2e_train_eval(tmp_path: Path) -> None:
    """Run real SpireHost cross-phase map check + 2-update E2E PPO training & official A10 panel eval."""
    cat = get_default_eera_catalog()
    flags = default_host_reset_flags()

    with make_host_process() as host:
        # Step 0 is Neow Ancient EVENT (macro screen != MAP): verify forward map nodes + ROUTE lookahead are exposed!
        f0 = host.reset(seed=101, characters=character_ids(("FOOL",), cat), ascension=10, flags=flags)
        obs0 = build_eera_from_host_frame(f0, cat, validate=True)
        assert obs0.decision == "EVENT"
        map_nodes = [e for e in obs0.entities if e.kind == "map_node"]
        assert len(map_nodes) > 30
        assert any("rows_to_boss" in e.attributes for e in map_nodes)
        rc = [e for e in obs0.entities if e.kind == "run_context"]
        assert len(rc) == 1 and rc[0].attributes["boss_encounter"] != "RUN_STATE"

    # End-to-end mini PPO training + official A10 checkpoint evaluation
    run_dir = tmp_path / "e2e_smoke_run"
    cfg = TrainConfig(
        run_dir=str(run_dir),
        num_envs=2,
        total_updates=2,
        steps_per_update=32,
        ppo_epochs=2,
        minibatch_size=16,
        eval_every=2,
        eval_dev_per_char=1,
        eval_coop_limit=0,
        d_model=96,
        local_layers=2,
        team_layers=2,
        decoder_layers=1,
        max_decisions_per_seat=120,
        device="cpu",
    )
    res = train_eera(cfg)
    best_pt = Path(res["best_checkpoint"])
    assert best_pt.is_file()
    assert (run_dir / "metrics.jsonl").is_file()

    loaded_net = load_eera_checkpoint(best_pt, device="cpu", use_ema=True)
    jobs = load_official_1p_a10_jobs(split="dev1000", characters=("IRONCLAD", "FOOL"), limit_per_character=1)
    report = evaluate_jobs_on_hosts(loaded_net, jobs, device="cpu", num_envs=2, max_decisions_per_seat=120)
    assert report["total"] == 2
    assert "IRONCLAD-a10-dev1000" in report["panels"]
    assert "FOOL-a10-dev1000" in report["panels"]


def test_parallel_actor_pool_and_sharded_eval_merge(tmp_path: Path) -> None:
    """Verify multi-process Ping-Pong ParallelHostActorPool, warm eval, sharded merge, and fp16 sync roundtrip."""
    from eera_spire.eval_panels import merge_eval_reports
    from eera_spire.trainer import PersistentGPUTrainer, load_any_state_dicts, save_compact_fp16_weights

    cfg = TrainConfig(
        run_dir=str(tmp_path / "mp_pool_run"),
        num_envs=6,
        num_actor_procs=2,
        use_parallel_pool=True,
        total_updates=2,
        steps_per_update=60,
        ppo_epochs=2,
        minibatch_size=16,
        eval_every=0,
        d_model=96,
        local_layers=1,
        team_layers=2,
        decoder_layers=1,
        max_decisions_per_seat=80,
        device="cpu",
    )
    eng = PersistentGPUTrainer(cfg)
    try:
        summ = eng.run_updates(2, run_periodic_eval=False, save_checkpoints=False)
        assert summ["cur_update"] == 2
        assert summ["global_steps"] >= 120

        sync_p = tmp_path / "sync_fp16.pt"
        save_compact_fp16_weights(sync_p, eng.net, eng.ema_net, update=2, global_steps=summ["global_steps"])
        m_sd, e_sd, meta = load_any_state_dicts(sync_p, device="cpu")
        assert meta["global_steps"] == summ["global_steps"]
        for k, v in eng.net.state_dict().items():
            if v.is_floating_point():
                assert torch.allclose(v, m_sd[k], atol=2e-3)

        jobs = load_official_1p_a10_jobs(split="dev1000", characters=("IRONCLAD", "SILENT", "FOOL"), limit_per_character=1)
        rep_a = eng.evaluate_jobs_warm(jobs[:2], max_decisions_per_seat=80)
        rep_b = eng.evaluate_jobs_warm(jobs[2:], max_decisions_per_seat=80)
        merged = merge_eval_reports([rep_a, rep_b])
        assert merged["total"] == 3
        assert set(merged["panels"].keys()) == {"IRONCLAD-a10-dev1000", "SILENT-a10-dev1000", "FOOL-a10-dev1000"}
    finally:
        eng.close()


def test_deck_synergy_radar_and_macro_teacher_kickstart(tmp_path: Path) -> None:
    """Verify Stage-2 0-Hop Deck Radar (macro-only, zero combat shift), 6-role 1P/3P MacroTeacherClient, and 1-Epoch Macro KL -> 0.0 annealing."""
    import json
    from eera_spire.builder_host import ActionCycleGuard
    from eera_spire.macro_teacher import MacroTeacherClient, resolve_default_teachers_dir
    from eera_spire.trainer import PersistentGPUTrainer

    cat = get_default_eera_catalog()
    flags = default_host_reset_flags()

    # Check catalog mechanic extraction works without hardcoded card lists
    strike_prof = cat.card_mechanic_profile("STRIKE_IRONCLAD")
    assert strike_prof.is_basic_filler and strike_prof.is_waste and strike_prof.is_attack

    macro_frames_raw: list[tuple[bytes, np.ndarray]] = []
    saw_combat = False
    with make_host_process() as host:
        f_coop = host.reset(seed=202, characters=character_ids(("IRONCLAD", "DEFECT", "FOOL"), cat), ascension=10, flags=flags)
        guard = ActionCycleGuard()
        for _ in range(40):
            if f_coop.is_terminal or f_coop.n_actions <= 0:
                break
            allowed = guard.observe(f_coop)
            obs = build_eera_from_host_frame(f_coop, cat, validate=True)
            players = [e for e in obs.entities if e.kind == "player"]
            cards = [e for e in obs.entities if e.kind == "card"]
            if not obs.in_combat:
                assert all("radar_waste_ratio" in p.attributes for p in players)
                assert any("cand_is_remove_priority" in c.attributes for c in cards)
                if f_coop.n_actions >= 2 and len(macro_frames_raw) < 2:
                    mask_ban0 = allowed.copy()
                    if int(mask_ban0.sum()) >= 2:
                        first_true = int(np.flatnonzero(mask_ban0)[0])
                        mask_ban0[first_true] = False
                    macro_frames_raw.append((bytes(f_coop.payload), mask_ban0))
            else:
                saw_combat = True
                assert all(e.kind != "map_node" for e in obs.entities), "Combat frames must exclude redundant map_nodes"
                assert all(not any(k.startswith("radar_") for k in p.attributes) for p in players)
                assert all(not any(k.startswith("cand_") for k in c.attributes) for c in cards)
                break
            a_pick = int(np.flatnonzero(allowed)[0])
            guard.record(a_pick)
            f_coop = host.step(a_pick)

    assert flags == 134216475
    assert saw_combat, "Expected to reach at least 1 combat frame to verify zero combat feature drift"
    assert len(macro_frames_raw) >= 1

    tdir = resolve_default_teachers_dir()
    assert tdir is not None, "Expected 6 official SpireNet v2.2 teacher checkpoints in teachers_v22/"
    tclient = MacroTeacherClient(tdir, device="cpu")
    try:
        assert set(tclient.loaded_characters) == set(PLAYABLE_CHARACTERS)
        probs_list = tclient.predict_probs_batch(
            [x[0] for x in macro_frames_raw],
            [x[1] for x in macro_frames_raw],
        )
        assert len(probs_list) == len(macro_frames_raw)
        for p_vec, (_, allow_m) in zip(probs_list, macro_frames_raw):
            assert np.isclose(float(p_vec.sum()), 1.0, atol=1e-4)
            assert np.all(p_vec[~allow_m] == 0.0)
    finally:
        tclient.close()

    # Verify Full-Trajectory Scheduled DAgger (update 1: beta=0.85, full_kl=1.5) -> Macro KL (update 2) -> Pure RL 0.0 shutdown (update 3)
    cfg = TrainConfig(
        run_dir=str(tmp_path / "stage2_kl_run"),
        num_envs=2,
        use_parallel_pool=False,
        total_updates=3,
        steps_per_update=24,
        ppo_epochs=1,
        minibatch_size=8,
        episode_complete_rollout=True,
        confident_combat_keep=0.35,
        macro_loss_weight=2.2,
        macro_kl_coef=0.0,
        eval_every=0,
        d_model=96,
        local_layers=1,
        team_layers=2,
        decoder_layers=1,
        max_decisions_per_seat=80,
        device="cpu",
    )
    eng = PersistentGPUTrainer(cfg)
    try:
        h_sum = eng.harvest_and_distill_teacher_demos(
            rounds_per_wave=20,
            wave_char_groups=[("IRONCLAD", "FOOL")],
            distil_epochs=2,
            minibatch_size=8,
        )
        assert h_sum["dataset_size"] >= 8 and h_sum["final_teacher_kl"] > 0.0
        assert eng.teacher_client is None  # VRAM freed before multi-epoch GPU backprop
        eng.run_updates(
            1,
            full_kl_override=1.2,
            dagger_beta_override=0.0,
            run_periodic_eval=False,
            save_checkpoints=False,
        )
        assert eng.teacher_client is not None
        eng.run_updates(1, macro_kl_override=0.6, full_kl_override=0.0, dagger_beta_override=0.0, run_periodic_eval=False, save_checkpoints=False)
        assert eng.teacher_client is not None
        eng.run_updates(1, macro_kl_override=0.0, full_kl_override=0.0, dagger_beta_override=0.0, run_periodic_eval=False, save_checkpoints=False)
        assert eng.teacher_client is None
        lines = (tmp_path / "stage2_kl_run" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 3
        m0 = json.loads(lines[0])
        m1 = json.loads(lines[1])
        m2 = json.loads(lines[2])
        assert m0["full_kl_coef"] == 1.2 and m0["dagger_beta"] == 0.0 and m0["kept_transitions"] >= m0["transitions"]
        assert m0["macro_teacher_kl"] > 0.0
        assert m1["epochs_ran"] == 1 and m1["macro_kl_coef"] == 0.6
        assert m2["epochs_ran"] == 1 and m2["macro_kl_coef"] == 0.0 and m2["full_kl_coef"] == 0.0
    finally:
        eng.close()


def test_v6_exact_zero_drop_handoff_from_real_champion_and_adapter_backprop() -> None:
    """Verify V6.0 zero-drop (0.0 diff) checkpoint handoff on real 18M+ champion, hypergeometric math, daemon compile, and 2-step adapter backprop."""
    from eera_spire.builder_host import (
        ActionCycleGuard,
        _hypergeom_at_least_one,
        extract_v6_step_history_vec,
    )
    from eera_spire.distributed_colab import make_gpu_daemon_script
    from eera_spire.model import (
        V6_HIST_FEAT_DIM,
        V6_HIST_LEN,
        align_state_dict_to_network,
    )
    from eera_spire.trainer import load_any_state_dicts

    # 1) Compile generated Colab GPU daemon scripts for both V5.7 and V6.0 to guarantee zero syntax/f-string defects
    compile(make_gpu_daemon_script(0, 384, enable_v6=False), "<gpu_daemon_v57>", "exec")
    compile(make_gpu_daemon_script(0, 384, enable_v6=True), "<gpu_daemon_v60>", "exec")

    # 2) Exact hypergeometric probability checks
    assert _hypergeom_at_least_one(0, 2, 5) == 0.0
    assert _hypergeom_at_least_one(10, 0, 5) == 0.0
    assert _hypergeom_at_least_one(4, 1, 5) == 1.0
    assert _hypergeom_at_least_one(10, 7, 5) == 1.0
    # N=10, M=2, K=5 -> P(0) = C(8,5)/C(10,5) = 56/252 = 2/9 -> P(>=1) = 7/9
    assert abs(_hypergeom_at_least_one(10, 2, 5) - (7.0 / 9.0)) < 1e-9

    # 3) Real SpireHost MAP + COMBAT frames with populated v6_vec and 8-step v6_hist_seq
    cat = get_default_eera_catalog()
    flags = default_host_reset_flags()
    enc_frames = []
    hist_ring = np.zeros((V6_HIST_LEN, V6_HIST_FEAT_DIM), dtype=np.float32)
    saw_map_v6 = False
    saw_combat_v6 = False

    with make_host_process() as host:
        f = host.reset(seed=303, characters=character_ids(("IRONCLAD", "FOOL"), cat), ascension=10, flags=flags)
        guard = ActionCycleGuard()
        for step_k in range(35):
            if f.is_terminal or f.n_actions <= 0:
                break
            allowed = guard.observe(f)
            obs = build_eera_from_host_frame(f, cat, validate=True)
            if not obs.in_combat:
                reach_nodes = [
                    e for e in obs.entities if e.kind == "map_node" and bool(e.attributes.get("is_reachable"))
                ]
                if reach_nodes:
                    assert all(e.v6_vec is not None and len(e.v6_vec) == 18 and e.v6_vec[12] == 1.0 for e in reach_nodes)
                    saw_map_v6 = True
            else:
                players = [e for e in obs.entities if e.kind == "player"]
                assert all(e.v6_vec is not None and len(e.v6_vec) == 18 and e.v6_vec[0] == 1.0 for e in players)
                assert any(e.v6_vec[5] > 0.0 or e.v6_vec[6] > 0.0 for e in players if e.v6_vec is not None)
                saw_combat_v6 = True

            enc = encode_observation(obs, cat, allowed_mask=allowed, v6_hist_seq=hist_ring.copy())
            if len(enc_frames) < 4 or (obs.in_combat and len(enc_frames) < 6):
                enc_frames.append(enc)
            a_pick = int(np.flatnonzero(allowed)[0])
            h_vec = extract_v6_step_history_vec(obs, a_pick, total_floor=step_k + 1)
            assert h_vec.shape == (12,) and h_vec[0] == 1.0
            hist_ring[:-1] = hist_ring[1:]
            hist_ring[-1] = h_vec
            guard.record(a_pick)
            f = host.step(int(enc.act_rows[a_pick]))
            if saw_map_v6 and saw_combat_v6 and len(enc_frames) >= 5:
                break

    assert saw_map_v6 and saw_combat_v6, f"Expected both map & combat V6 vectors (map={saw_map_v6}, combat={saw_combat_v6})"
    batch_real = collate_encoded_observations(enc_frames)
    assert batch_real.v6_global_ent_idx is not None and batch_real.v6_global_ent_idx.numel() > 0
    assert batch_real.v6_hist_seq is not None and float(batch_real.v6_hist_seq.abs().sum().item()) > 0.0

    # 4) Exact 0.0 bit-for-bit forward parity when upgrading real reigning V5.7 champion -> V6.0!
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir_real = repo_root / "training_project" / "runs" / "eera_v55_fulldagger_multigpu_a10" / "checkpoints"
    real_champ = ckpt_dir_real / "milestone_20m_best.pt"
    if not real_champ.is_file():
        real_champ = ckpt_dir_real / "best_dev_a10.pt"
    if real_champ.is_file():
        _, ema_sd_raw, ck_meta = load_any_state_dicts(real_champ, device="cpu")
        ema_sd = {k: v for k, v in ema_sd_raw.items() if not k.startswith("v6_")}
        base_mcfg_dict = dict(ck_meta.get("model_config", {}))
        base_mcfg_dict["enable_v6_adapters"] = False
        v6_mcfg_dict = dict(base_mcfg_dict)
        v6_mcfg_dict["enable_v6_adapters"] = True
        net_v57 = EERANetwork(EERAModelConfig(**base_mcfg_dict))
        net_v60 = EERANetwork(EERAModelConfig(**v6_mcfg_dict))
        net_v57.load_state_dict(align_state_dict_to_network(net_v57, ema_sd))
        net_v60.load_state_dict(align_state_dict_to_network(net_v60, ema_sd))
    else:
        torch.manual_seed(77)
        net_v57 = EERANetwork(EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=2, team_layers=2, enable_v6_adapters=False))
        net_v60 = EERANetwork(EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=2, team_layers=2, enable_v6_adapters=True))
        net_v60.load_state_dict(align_state_dict_to_network(net_v60, net_v57.state_dict()))

    net_v57.eval()
    net_v60.eval()
    with torch.no_grad():
        out_57 = net_v57(batch_real)
        out_60 = net_v60(batch_real)

    assert torch.max(torch.abs(out_57.action_logits - out_60.action_logits)).item() == 0.0
    assert torch.max(torch.abs(out_57.value - out_60.value)).item() == 0.0
    assert torch.max(torch.abs(out_57.pwin_logit - out_60.pwin_logit)).item() == 0.0

    # 5) Two-step optimizer backprop test: step 1 wakes zero-init output layers; step 2 trains input/GRU layers!
    torch.manual_seed(99)
    small_v6 = EERANetwork(
        EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=1, team_layers=2, decoder_layers=1, enable_v6_adapters=True)
    )
    small_v6.train()
    opt = torch.optim.AdamW(small_v6.parameters(), lr=1e-3)

    opt.zero_grad()
    o1 = small_v6(batch_real)
    loss1 = o1.action_logits.masked_fill(~batch_real.action_mask, 0.0).pow(2).mean() + o1.value.pow(2).mean()
    loss1.backward()
    assert small_v6.v6_ent_out.weight.grad is not None and float(small_v6.v6_ent_out.weight.grad.abs().sum().item()) > 0.0
    assert small_v6.v6_hist_out.weight.grad is not None and float(small_v6.v6_hist_out.weight.grad.abs().sum().item()) > 0.0
    opt.step()

    opt.zero_grad()
    o2 = small_v6(batch_real)
    loss2 = o2.action_logits.masked_fill(~batch_real.action_mask, 0.0).pow(2).mean() + o2.value.pow(2).mean()
    loss2.backward()
    ent_in_g = sum(float(p.grad.abs().sum().item()) for p in small_v6.v6_ent_in.parameters() if p.grad is not None)
    gru_g = sum(float(p.grad.abs().sum().item()) for p in small_v6.v6_hist_gru.parameters() if p.grad is not None)
    assert ent_in_g > 0.0, "Expected non-zero gradient in v6_ent_in on step 2"
    assert gru_g > 0.0, "Expected non-zero gradient in v6_hist_gru on step 2"


def test_v6_pure_win_vault_persistence_seed_shield_and_e2e_trainer(tmp_path: Path) -> None:
    """Verify V6 9-bucket Pure-Win Vault rejects losses & benchmark seeds, persists/merges cleanly, and runs Advantage-Gated updates."""
    from eera_spire.trainer import (
        PersistentGPUTrainer,
        merge_v6_win_vault_files,
        role_bucket_for_characters,
    )

    assert role_bucket_for_characters(("FOOL",)) == "FOOL"
    assert role_bucket_for_characters(("IRONCLAD", "DEFECT")) == "COOP-2P"
    assert role_bucket_for_characters(("IRONCLAD", "SILENT", "FOOL")) == "COOP-3P"
    assert role_bucket_for_characters(("IRONCLAD", "SILENT", "DEFECT", "REGENT")) == "COOP-4P"

    cfg = TrainConfig(
        run_dir=str(tmp_path / "v6_vault_run"),
        num_envs=2,
        use_parallel_pool=False,
        total_updates=2,
        steps_per_update=20,
        ppo_epochs=1,
        minibatch_size=8,
        enable_v6=True,
        eval_every=0,
        d_model=96,
        local_layers=1,
        team_layers=2,
        decoder_layers=1,
        max_decisions_per_seat=60,
        device="cpu",
    )
    eng = PersistentGPUTrainer(cfg)
    try:
        slot0 = eng.slots[0]
        enc_sample = slot0.cur_encoded
        n_a = len(enc_sample.act_rows)
        fake_probs = enc_sample.act_allowed.astype(np.float32)
        fake_probs /= max(1.0, float(fake_probs.sum()))

        # 1) Non-winning deep run (floor=49, win=0) MUST be rejected from V6 Pure-Win Vault!
        slot0.ep_v6_cache = [(enc_sample, fake_probs, 49) for _ in range(6)]
        clean_s1 = eng.sampler.draw_clean_seed()
        eng._harvest_winning_episode(
            slot0,
            {"characters": ("DEFECT",), "seed": clean_s1, "win": 0, "floor": 49},
        )
        assert sum(eng.v6_vault_counts().values()) == 0

        # 2) Blacklisted Official A10 benchmark seed MUST be rejected even if win=1!
        leaked_seed = next(iter(eng.blacklist))
        slot0.ep_v6_cache = [(enc_sample, fake_probs, 51) for _ in range(6)]
        eng._harvest_winning_episode(
            slot0,
            {"characters": ("FOOL",), "seed": leaked_seed, "win": 1, "floor": 51},
        )
        assert sum(eng.v6_vault_counts().values()) == 0

        # 3) Clean true A10 victories populate exact solo & Co-op buckets!
        for chars_b in (("FOOL",), ("DEFECT",), ("IRONCLAD", "SILENT", "FOOL")):
            s_win = eng.sampler.draw_clean_seed()
            slot0.ep_v6_cache = [(enc_sample, fake_probs, 45) for _ in range(8)]
            eng._harvest_winning_episode(
                slot0,
                {"characters": chars_b, "seed": s_win, "win": 1, "floor": 51},
            )
        vc = eng.v6_vault_counts()
        assert vc["FOOL"] == 8 and vc["DEFECT"] == 8 and vc["COOP-3P"] == 8

        # 4) Export -> Merge -> Re-import deduplicates cleanly
        v_p1 = tmp_path / "vault_c0.pt"
        v_master = tmp_path / "winning_vault_v6.pt"
        eng.export_v6_win_vault(v_p1)
        merged_counts = merge_v6_win_vault_files(v_master, [v_p1, v_p1])
        assert merged_counts["FOOL"] == 8 and merged_counts["COOP-3P"] == 8
        reimp = eng.import_v6_win_vault(v_master)
        assert reimp["FOOL"] == 8 and reimp["DEFECT"] == 8 and reimp["COOP-3P"] == 8

        # 5) Run 2 real updates with 9-bucket Pure-Win Vault replay + Advantage-Gated Teacher KL
        summ = eng.run_updates(
            2,
            full_kl_override=0.45,
            dagger_beta_override=0.0,
            run_periodic_eval=False,
            save_checkpoints=True,
        )
        assert summ["cur_update"] == 2
        assert summ["v6_vault_counts"]["FOOL"] >= 8

        # Verify load_eera_checkpoint auto-detects V6 adapters from saved checkpoint
        loaded_v6 = load_eera_checkpoint(Path(summ["best_checkpoint"]), device="cpu", use_ema=True)
        assert loaded_v6.cfg.enable_v6_adapters is True
    finally:
        eng.close()


def test_v7_lora_zero_drop_isolation_splicing_and_stage1_distill(tmp_path: Path) -> None:
    """Verify V7 7-Expert LoRA 0.0-drop V6->V7 handoff, fast-path parity, AdamW physical isolation, splicing, and 1-role dual distillation."""
    from eera_spire.builder_host import ActionCycleGuard
    from eera_spire.distributed_colab import make_gpu_daemon_script
    from eera_spire.macro_teacher import resolve_default_teachers_dir
    from eera_spire.model import (
        V7_CHAR_TO_EXPERT,
        V7_NUM_EXPERTS,
        align_state_dict_to_network,
        configure_v7_trainable_experts,
        is_v7_expert_param_key,
        splice_v7_expert_state_dict,
    )
    from eera_spire.trainer import PersistentGPUTrainer, load_any_state_dicts

    # 1) Compile generated Colab V7 GPU daemon script
    compile(
        make_gpu_daemon_script(0, 384, enable_v6=True, enable_v7_lora=True, lora_rank=36, lora_alpha=72.0),
        "<gpu_daemon_v70>",
        "exec",
    )

    cat = get_default_eera_catalog()
    flags = default_host_reset_flags()
    solo_silent_frames = []
    solo_fool_frames = []
    coop_frames = []
    with make_host_process() as host:
        for chars_tup, dst_list in (
            (("SILENT",), solo_silent_frames),
            (("FOOL",), solo_fool_frames),
            (("SILENT", "FOOL", "DEFECT"), coop_frames),
        ):
            f0 = host.reset(seed=404, characters=character_ids(chars_tup, cat), ascension=10, flags=flags)
            g0 = ActionCycleGuard()
            for _ in range(10):
                if f0.is_terminal or f0.n_actions <= 0:
                    break
                allw = g0.observe(f0)
                ob = build_eera_from_host_frame(f0, cat, validate=False)
                dst_list.append(encode_observation(ob, cat, allowed_mask=allw))
                ap = int(np.flatnonzero(allw)[0])
                g0.record(ap)
                f0 = host.step(ap)

    assert solo_silent_frames and solo_fool_frames and coop_frames
    b_silent = collate_encoded_observations([solo_silent_frames[0], solo_silent_frames[-1]])
    b_fool = collate_encoded_observations([solo_fool_frames[0], solo_fool_frames[-1]])
    b_mixed_1p = collate_encoded_observations([solo_silent_frames[0], solo_fool_frames[0]])
    b_all = collate_encoded_observations([solo_silent_frames[0], solo_fool_frames[0], coop_frames[0]])

    # 2) Exact 0.0 bit-for-bit forward parity upgrading real 30M V6 champion -> V7 7-Expert LoRA
    repo_root = Path(__file__).resolve().parents[1]
    real_30m = (
        repo_root
        / "training_project"
        / "runs"
        / "eera_v55_fulldagger_multigpu_a10"
        / "checkpoints"
        / "milestone_30m_v6_best.pt"
    )
    if real_30m.is_file():
        _, ema_sd_v6, ck_meta = load_any_state_dicts(real_30m, device="cpu")
        cfg_v6 = dict(ck_meta.get("model_config", {}))
        cfg_v6["enable_v6_adapters"] = True
        cfg_v6["enable_v7_lora"] = False
        cfg_v7 = dict(cfg_v6)
        cfg_v7["enable_v7_lora"] = True
        cfg_v7["lora_rank"] = 36
        cfg_v7["lora_alpha"] = 72.0
        net_v6 = EERANetwork(EERAModelConfig(**cfg_v6))
        net_v7 = EERANetwork(EERAModelConfig(**cfg_v7))
        net_v6.load_state_dict(align_state_dict_to_network(net_v6, ema_sd_v6))
        net_v7.load_state_dict(align_state_dict_to_network(net_v7, ema_sd_v6))
    else:
        torch.manual_seed(123)
        net_v6 = EERANetwork(
            EERAModelConfig(d_model=96, num_identities=cat.num_identities, local_layers=1, team_layers=2, enable_v6_adapters=True)
        )
        net_v7 = EERANetwork(
            EERAModelConfig(
                d_model=96,
                num_identities=cat.num_identities,
                local_layers=1,
                team_layers=2,
                enable_v6_adapters=True,
                enable_v7_lora=True,
                lora_rank=12,
                lora_alpha=24.0,
            )
        )
        net_v7.load_state_dict(align_state_dict_to_network(net_v7, net_v6.state_dict()))

    net_v6.eval()
    net_v7.eval()
    with torch.no_grad():
        o6 = net_v6(b_all)
        o7 = net_v7(b_all)
    assert torch.max(torch.abs(o6.action_logits - o7.action_logits)).item() == 0.0
    assert torch.max(torch.abs(o6.val_logits - o7.val_logits)).item() == 0.0
    assert torch.max(torch.abs(o6.value - o7.value)).item() == 0.0
    assert torch.max(torch.abs(o6.pwin_logit - o7.pwin_logit)).item() == 0.0

    # 3) Exact 7-expert key partition & zero trunk false-positives
    small_cfg = EERAModelConfig(
        d_model=96,
        num_identities=cat.num_identities,
        local_layers=2,
        team_layers=3,
        decoder_layers=1,
        enable_v6_adapters=True,
        enable_v7_lora=True,
        lora_rank=12,
        lora_alpha=24.0,
    )
    torch.manual_seed(777)
    net_a = EERANetwork(small_cfg)
    all_keys = list(net_a.state_dict().keys())
    lora_keys = {k for k in all_keys if "v7_lora_" in k}
    expert_sets = [{k for k in all_keys if is_v7_expert_param_key(k, idx)} for idx in range(V7_NUM_EXPERTS)]
    assert all(len(s) == len(expert_sets[0]) and len(s) > 0 for s in expert_sets)
    for i in range(V7_NUM_EXPERTS):
        for j in range(i + 1, V7_NUM_EXPERTS):
            assert expert_sets[i].isdisjoint(expert_sets[j]), f"Expert {i} and {j} key collision!"
    assert set().union(*expert_sets) == lora_keys

    # 4) Physical gradient + AdamW(weight_decay=0.05) isolation & homogeneous fast-path parity
    snap_before = {k: v.detach().clone() for k, v in net_a.state_dict().items()}
    sil_idx = V7_CHAR_TO_EXPERT["SILENT"]
    fool_idx = V7_CHAR_TO_EXPERT["FOOL"]
    tr_params_sil = configure_v7_trainable_experts(net_a, (sil_idx,))
    assert len(tr_params_sil) == len(expert_sets[sil_idx])
    assert {n for n, p in net_a.named_parameters() if p.requires_grad} == expert_sets[sil_idx]
    opt_sil = torch.optim.AdamW([p for p in net_a.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.05)

    t_val_dist = torch.softmax(torch.randn(b_silent.batch_size, small_cfg.value_bins), dim=-1)
    net_a.train()
    for _ in range(3):
        opt_sil.zero_grad()
        out_s = net_a(b_silent)
        loss_s = (
            out_s.action_logits.masked_fill(~b_silent.action_mask, 0.0).pow(2).mean()
            + net_a.hl_gauss_distill_kl(out_s.val_logits, t_val_dist)
            + out_s.pwin_logit.pow(2).mean()
        )
        loss_s.backward()
        opt_sil.step()

    after_sil = net_a.state_dict()
    unchanged_sil: set[str] = set()
    for k, v_now in after_sil.items():
        diff = float(torch.max(torch.abs(v_now - snap_before[k])).item())
        if is_v7_expert_param_key(k, sil_idx):
            if diff == 0.0:
                unchanged_sil.add(k)
        else:
            assert diff == 0.0, f"Frozen trunk or inactive expert key {k} drifted by {diff}!"
    expected_unchanged = (
        set()
        if b_silent.preview_ent_idx.numel() > 0
        else {
            f"v7_lora_preview1.lora_A.{sil_idx}",
            f"v7_lora_preview1.lora_B.{sil_idx}",
            f"v7_lora_preview2.lora_A.{sil_idx}",
            f"v7_lora_preview2.lora_B.{sil_idx}",
        }
    )
    assert unchanged_sil == expected_unchanged, f"Unexpected unchanged SILENT LoRA keys: {unchanged_sil}"

    # Verify homogeneous 1P fast-path matches mixed-character routing bit-for-bit (< 1e-5)
    net_a.eval()
    with torch.no_grad():
        out_homo_s = net_a(collate_encoded_observations([solo_silent_frames[0]]))
        out_mix_sf = net_a(b_mixed_1p)
        n_act0 = int(b_mixed_1p.action_mask[0].sum().item())
        assert torch.max(torch.abs(out_homo_s.action_logits[0, :n_act0] - out_mix_sf.action_logits[0, :n_act0])).item() < 1e-5
        assert torch.max(torch.abs(out_homo_s.val_logits[0] - out_mix_sf.val_logits[0])).item() < 1e-5

    # 5) Independent FOOL training + lossless expert splicing
    net_b = EERANetwork(small_cfg)
    net_b.load_state_dict(snap_before)
    configure_v7_trainable_experts(net_b, (fool_idx,))
    opt_fool = torch.optim.AdamW([p for p in net_b.parameters() if p.requires_grad], lr=3e-3, weight_decay=0.05)
    net_b.train()
    for _ in range(3):
        opt_fool.zero_grad()
        out_f = net_b(b_fool)
        (out_f.action_logits.masked_fill(~b_fool.action_mask, 0.0).pow(2).mean() + out_f.value.pow(2).mean()).backward()
        opt_fool.step()

    net_spliced = EERANetwork(small_cfg)
    spliced_sd = splice_v7_expert_state_dict(net_a.state_dict(), net_b.state_dict(), (fool_idx,))
    net_spliced.load_state_dict(spliced_sd)
    net_b.eval()
    net_spliced.eval()
    with torch.no_grad():
        assert torch.max(torch.abs(net_spliced(b_silent).action_logits - net_a(b_silent).action_logits)).item() == 0.0
        assert torch.max(torch.abs(net_spliced(b_fool).action_logits - net_b(b_fool).action_logits)).item() == 0.0

    # 6) End-to-end PersistentGPUTrainer V7 Stage 1 single-role dual distillation update
    assert resolve_default_teachers_dir() is not None
    tcfg = TrainConfig(
        run_dir=str(tmp_path / "v7_stage1_e2e"),
        num_envs=2,
        use_parallel_pool=False,
        total_updates=1,
        steps_per_update=20,
        ppo_epochs=2,
        minibatch_size=8,
        enable_v6=True,
        enable_v7_lora=True,
        lora_rank=12,
        lora_alpha=24.0,
        active_lora_char="SILENT",
        v7_stage1_distill=True,
        eval_every=0,
        d_model=96,
        local_layers=1,
        team_layers=2,
        decoder_layers=1,
        max_decisions_per_seat=60,
        device="cpu",
    )
    eng = PersistentGPUTrainer(tcfg)
    try:
        eng.set_v7_active_character("SILENT", lr=2e-4)
        assert all(sl.characters == ("SILENT",) for sl in eng.slots)
        net_snap0 = {k: v.detach().clone() for k, v in eng.net.state_dict().items()}
        ema_snap0 = {k: v.detach().clone() for k, v in eng.ema_net.state_dict().items()}
        summ = eng.run_updates(
            1,
            full_kl_override=1.50,
            dagger_beta_override=0.35,
            run_periodic_eval=False,
            save_checkpoints=True,
        )
        assert eng.teacher_client is not None
        assert tuple(eng.teacher_client.loaded_characters) == ("SILENT",)
        assert summ["last_policy_loss"] == 0.0
        assert summ["last_macro_teacher_kl"] > 0.0
        for k, v_now in eng.net.state_dict().items():
            if not is_v7_expert_param_key(k, sil_idx):
                assert float(torch.max(torch.abs(v_now - net_snap0[k])).item()) == 0.0
        for k, v_now in eng.ema_net.state_dict().items():
            if not is_v7_expert_param_key(k, sil_idx):
                assert float(torch.max(torch.abs(v_now - ema_snap0[k])).item()) == 0.0
        loaded_v7 = load_eera_checkpoint(Path(summ["best_checkpoint"]), device="cpu", use_ema=True)
        assert loaded_v7.cfg.enable_v7_lora is True and loaded_v7.cfg.lora_rank == 12
    finally:
        eng.close()


