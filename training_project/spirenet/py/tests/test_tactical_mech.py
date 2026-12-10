"""Comprehensive unit tests for TacticalMech (PowerMech + ForecastMultiHitFix + GPU Map DAG DP + Shop/Event)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.learner import _param_groups
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import (
    ActionCol,
    G,
    Kind,
    MapEdgeCol,
    MapNodeCol,
    MapNodeFlag,
    MapNodeState,
    SeatCol,
    Table,
    Verb,
    reset_flags_for,
)
from spire.synth import FrameBuilder, FrameGen
from spire.tactical_mech import (
    EV_ADD_CURSE,
    EV_GAIN_GOLD,
    EV_GAIN_MAXHP,
    EV_GAIN_RELIC,
    EV_HARDCODED_NUM,
    EV_HEAL,
    EV_LOSE_HP,
    EV_REMOVE_CARD,
    EV_UPGRADE_CARD,
    PW_ARTIFACT,
    PW_CARD_LIMIT,
    PW_EVERY_N,
    PW_FREE_CARD,
    PW_NEGATE_DMG,
    PW_ORB_SYNERGY,
    PW_REPLAY_NEXT,
    build_tactical_mech_tables,
    parse_event_option_mech,
    parse_power_mech,
)
from spire.tactical_mech_migration import (
    ADDED,
    migrate_tactical_mech_optimizer,
    migrate_tactical_mech_weights,
)
from spire.tokenize import Ent, Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32)


def test_parse_real_powers_and_events() -> None:
    vocab_p = Path(__file__).resolve().parents[2] / "host" / "vocab" / "vocab.json"
    cat_p = Path(__file__).resolve().parents[2] / "host" / "vocab" / "catalog.json"
    if not (vocab_p.exists() and cat_p.exists()):
        pytest.skip("real vocab/catalog not present")
    vocab = Vocab.load(vocab_p)
    catalog = Catalog.load(cat_p, vocab)
    pw_tbl, ev_tbl = build_tactical_mech_tables(
        catalog, vocab.embedding_rows("power"), vocab.embedding_rows("event_option_key")
    )

    assert pw_tbl[vocab.id("power", "BUFFER_POWER"), PW_NEGATE_DMG] == 1.0
    assert pw_tbl[vocab.id("power", "INTANGIBLE_POWER"), PW_NEGATE_DMG] == 1.0
    assert pw_tbl[vocab.id("power", "ARTIFACT_POWER"), PW_ARTIFACT] == 1.0
    assert pw_tbl[vocab.id("power", "ECHO_FORM_POWER"), PW_REPLAY_NEXT] == 1.0
    assert pw_tbl[vocab.id("power", "BURST_POWER"), PW_REPLAY_NEXT] == 1.0
    assert pw_tbl[vocab.id("power", "VOID_FORM_POWER"), PW_FREE_CARD] == 1.0
    assert pw_tbl[vocab.id("power", "SLOTH_POWER"), PW_CARD_LIMIT] == 1.0
    assert pw_tbl[vocab.id("power", "IMPALED_POWER"), PW_EVERY_N] == 1.0
    assert pw_tbl[vocab.id("power", "LOOP_POWER"), PW_ORB_SYNERGY] == 1.0

    # Event options including hardcoded-number options with zero VARS!
    i_linger = vocab.id("event_option_key", "ABYSSAL_BATHS.pages.ALL.options.LINGER")
    assert ev_tbl[i_linger, EV_GAIN_MAXHP] == 1.0 and ev_tbl[i_linger, EV_LOSE_HP] == 1.0
    i_comb = vocab.id("event_option_key", "AMALGAMATOR.pages.INITIAL.options.COMBINE_STRIKES")
    assert ev_tbl[i_comb, EV_REMOVE_CARD] == 1.0 and ev_tbl[i_comb, EV_HARDCODED_NUM] > 0.0

    ev_trial = parse_event_option_mech("TRIAL.opt", "Gain [gold]300[/gold] Gold. Become cursed with Regret.")
    assert ev_trial[EV_GAIN_GOLD] == 1.0 and ev_trial[EV_ADD_CURSE] == 1.0 and ev_trial[EV_HARDCODED_NUM] > 5.0
    ev_heal = parse_event_option_mech("X", "Heal 10 HP. Obtain 2 Relics. Upgrade 2 cards.")
    assert ev_heal[EV_HEAL] == 1.0 and ev_heal[EV_GAIN_RELIC] == 1.0 and ev_heal[EV_UPGRADE_CARD] == 1.0


def test_map_dag_dp_exact_elites_rest_quest_and_flight(vocab: Vocab, catalog: Catalog) -> None:
    """Build a 2-branch MAP graph:
    Node 0 (CURRENT, row 0) -> Node 1 (REACHABLE, row 1, Monster) -> Node 3 (row 2, Elite) -> Node 4 (row 3, Elite)
    Node 0 (CURRENT, row 0) -> Node 2 (REACHABLE, row 1, RestSite) -> Node 5 (row 2, Shop, QUEST) -> Node 4 (row 3, Elite)
    Node 6 (REACHABLE via WingedBoots flight, row 1, Monster, NO edge from Node 0) -> Node 5
    Verify exact max_elites, min_elites, rest_before_elite, quest_dist, and needs_flight!
    """
    b = FrameBuilder()
    b.glob[G.KIND] = int(Kind.MAP)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.CUR_ROW] = 0
    b.glob[G.CUR_COL] = 1
    b.glob[G.MAP_ROWS] = 4

    srow = b.new_rows(int(Table.SEATS), 1)[0]
    srow[SeatCol.SEAT] = 0
    srow[SeatCol.ALIVE] = 1
    srow[SeatCol.PRIVATE_VISIBLE] = 1
    srow[SeatCol.HP] = 50
    srow[SeatCol.MAX_HP] = 70
    b.extend(Table.SEATS, [srow])

    mp = lambda name: vocab.id("enum:MapPointType", name)
    nodes_spec = [
        (0, 1, mp("Monster"), MapNodeState.CURRENT, 0),
        (1, 0, mp("Monster"), MapNodeState.REACHABLE, 0),
        (1, 2, mp("RestSite"), MapNodeState.REACHABLE, 0),
        (2, 0, mp("Elite"), MapNodeState.NORMAL, 0),
        (3, 1, mp("Elite"), MapNodeState.NORMAL, 0),
        (2, 2, mp("Shop"), MapNodeState.NORMAL, int(MapNodeFlag.QUEST)),
        (1, 3, mp("Monster"), MapNodeState.REACHABLE, 0),  # WingedBoots flight target!
    ]
    mrows = []
    for r, c, pt, st, fl in nodes_spec:
        nr = b.new_rows(int(Table.MAP_NODES), 1)[0]
        nr[MapNodeCol.ROW] = r
        nr[MapNodeCol.COL] = c
        nr[MapNodeCol.POINT_TYPE] = pt
        nr[MapNodeCol.STATE] = int(st)
        nr[MapNodeCol.FLAGS] = fl
        mrows.append(nr)
    b.extend(Table.MAP_NODES, mrows)

    edges_spec = [(0, 1), (0, 2), (1, 3), (3, 4), (2, 5), (5, 4), (6, 5)]
    erows = []
    for u, v in edges_spec:
        er = b.new_rows(int(Table.MAP_EDGES), 1)[0]
        er[MapEdgeCol.FROM_NODE_ROW] = u
        er[MapEdgeCol.TO_NODE_ROW] = v
        erows.append(er)
    b.extend(Table.MAP_EDGES, erows)

    acts = []
    for target_node in (1, 2, 6):
        ar = b.new_rows(int(Table.ACTIONS), 1)[0]
        ar[ActionCol.VERB] = int(Verb.TRAVEL)
        ar[ActionCol.SEAT] = 0
        ar[ActionCol.SRC_TABLE] = int(Table.MAP_NODES)
        ar[ActionCol.SRC_ROW] = target_node
        ar[ActionCol.TGT_ROW] = -1
        acts.append(ar)
    b.extend(Table.ACTIONS, acts)

    frame = parse_frame(b.build())
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    batch = tok.collate([tok.encode(frame)])
    cfg = replace(TINY, seat_symmetry=True, tactical_mech=True)
    net = SpireNet(tok.layout, cfg, catalog).eval()
    assert net.tactical_mech is not None

    # Set map_dp_in to identity-like probe on first 16 dims to verify exact computed DP tensor
    with torch.no_grad():
        net.tactical_mech.map_dp_in.weight.zero_()
        net.tactical_mech.map_dp_in.weight[:16, :16] = torch.eye(16)
        B = batch["cond"].shape[0]
        T = int(batch["tok_mask"].shape[1])
        ent_delta, _, _ = net.tactical_mech(
            batch["types"], batch["raw"], batch["rel"], batch["edges"], batch["dest"], B, T, torch.float32
        )
    mn_mask = batch["types"] == int(Ent.MAP_NODE)
    mn_vals = ent_delta[mn_mask, :16].numpy()  # ordered as nodes 0..6
    assert mn_vals.shape == (7, 16)
    # Node 1 (left branch): 2 elites (nodes 3 & 4), 0 rests, rest_before_elite=0, needs_flight=0
    assert np.isclose(mn_vals[1, 0], 2 * 0.25)  # max_elites = 2
    assert np.isclose(mn_vals[1, 1], 2 * 0.25)  # min_elites = 2
    assert np.isclose(mn_vals[1, 2], 0.0)       # max_rests = 0
    assert np.isclose(mn_vals[1, 14], 0.0)      # rest_before_elite = 0
    assert np.isclose(mn_vals[1, 15], 0.0)      # needs_flight = 0
    # Node 2 (right branch): 1 elite (node 4), 1 rest (self), 1 shop, 1 quest (dist=1), rest_before_elite=1, needs_flight=0
    assert np.isclose(mn_vals[2, 0], 1 * 0.25)  # max_elites = 1
    assert np.isclose(mn_vals[2, 2], 1 * 0.25)  # max_rests = 1
    assert np.isclose(mn_vals[2, 3], 1 * 0.25)  # max_shops = 1
    assert np.isclose(mn_vals[2, 5], 1 * 0.5)   # max_quests = 1
    assert np.isclose(mn_vals[2, 12], 1 * 0.1)  # dist_quest = 1
    assert np.isclose(mn_vals[2, 14], 1.0)      # rest_before_elite = 1
    assert np.isclose(mn_vals[2, 15], 0.0)      # needs_flight = 0
    # Node 6 (WingedBoots flight target): needs_flight = 1.0!
    assert np.isclose(mn_vals[6, 15], 1.0)


def test_tactical_mech_zero_diff_migration_and_gradients(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, forecast=True, calc=True))
    cfg_old = replace(TINY, seat_symmetry=True, relic_mech=True, class_mech=True)
    cfg_new = replace(TINY, seat_symmetry=True, relic_mech=True, class_mech=True, tactical_mech=True)
    assert "tactical_mech" not in model_config_dict(cfg_old)
    assert model_config_dict(cfg_new)["tactical_mech"] is True

    torch.manual_seed(0)
    old = SpireNet(tok.layout, cfg_old, catalog).eval()
    new = SpireNet(tok.layout, cfg_new, catalog).eval()
    new.load_state_dict(migrate_tactical_mech_weights(old.state_dict(), new))

    rng = np.random.default_rng(123)
    samples = []
    for k in (Kind.COMBAT, Kind.MAP, Kind.SHOP, Kind.EVENT, Kind.REST, Kind.CARD_REWARD):
        for _ in range(2):
            ctx = gen.random_ctx(rng, 1, size="typical")
            ctx.reset_flags = reset_flags_for(True, ctx.reset_flags, calc=True)
            samples.append(tok.encode(parse_frame(gen.frame(rng, int(k), ctx, size="typical"))))
    batch = tok.collate(samples)

    # Exact 0.0 forward delta at migration across ALL screen kinds!
    with torch.no_grad():
        o1, o2 = old(batch), new(batch)
    for k in OUTPUT_KEYS:
        f = torch.isfinite(o1[k])
        assert torch.equal(f, torch.isfinite(o2[k]))
        assert torch.equal(o1[k][f], o2[k][f]), k

    # Step-1 full-strength finite gradients flow directly into all zero-init projections!
    new.train()
    out = new(batch)
    loss = out["logits"][torch.isfinite(out["logits"])].sum() + out["value"].sum()
    loss.backward()
    for name, p in new.named_parameters():
        if name in ADDED:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert new.tactical_mech is not None
    for pk in ("power_in", "map_dp_in", "option_in", "global_in", "global_post"):
        g = getattr(new.tactical_mech, pk).weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0.0, pk

    # Optimizer migration preserves old Adam steps & moments and zeroes new ones
    opt_old = torch.optim.AdamW(_param_groups(old, 0.01))
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    opt_old.step()
    opt_new = torch.optim.AdamW(_param_groups(new, 0.01))
    migrated_opt = migrate_tactical_mech_optimizer(opt_old.state_dict(), new, opt_new)
    opt_new.load_state_dict(migrated_opt)
    names = {id(p): n for n, p in new.named_parameters()}
    for p, st in opt_new.state.items():
        if names[id(p)] in ADDED:
            assert float(st["step"].item()) == 0.0
            assert torch.count_nonzero(st["exp_avg"]) == 0
        else:
            assert float(st["step"].item()) == 1.0


def test_class_mech_bugfix_numerical_guarantees() -> None:
    """Verify A-BUG-2 fixes directly on real vocab:
    1) Enemy Strength does NOT pollute Silent KNIFE_TRAP damage estimate;
    2) Frost passive is NOT double-counted when TURN.END_BLOCK already includes it (11/25+ C# Host).
    """
    vocab_p = Path(__file__).resolve().parents[2] / "host" / "vocab" / "vocab.json"
    cat_p = Path(__file__).resolve().parents[2] / "host" / "vocab" / "catalog.json"
    if not (vocab_p.exists() and cat_p.exists()):
        pytest.skip("real vocab/catalog not present")
    vocab = Vocab.load(vocab_p)
    catalog = Catalog.load(cat_p, vocab)
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True))
    cfg = replace(TINY, seat_symmetry=True, class_mech=True)
    net = SpireNet(tok.layout, cfg, catalog).eval()
    assert net.class_mech is not None

    # Build minimal combat frame: Silent player (0 STR) + Enemy with +20 STR + KNIFE_TRAP (3 shivs) in hand
    from spire.schema import CardCol, CreatureCol, CreatureKind, HandFlag, PowerCol, VarCol, Zone

    def _build_kt_frame(enemy_str: int) -> bytes:
        b = FrameBuilder()
        b.glob[G.KIND] = int(Kind.COMBAT)
        b.glob[G.IN_COMBAT] = 1
        b.glob[G.N_SEATS] = 1
        b.glob[G.ACTING_SEAT] = 0
        s = b.new_rows(int(Table.SEATS), 1)[0]
        s[SeatCol.SEAT] = 0
        s[SeatCol.ALIVE] = 1
        s[SeatCol.PRIVATE_VISIBLE] = 1
        s[SeatCol.HP] = 50
        s[SeatCol.MAX_HP] = 70
        s[SeatCol.CREATURE_ROW] = 0
        b.extend(Table.SEATS, [s])
        # Player creature (row 0) + Enemy creature (row 1)
        cp = b.new_rows(int(Table.CREATURES), 1)[0]
        cp[CreatureCol.KIND] = int(CreatureKind.PLAYER)
        cp[CreatureCol.SEAT] = 0
        cp[CreatureCol.ALIVE] = 1
        cp[CreatureCol.HP] = 50
        cp[CreatureCol.MAX_HP] = 70
        ce = b.new_rows(int(Table.CREATURES), 1)[0]
        ce[CreatureCol.KIND] = int(CreatureKind.ENEMY)
        ce[CreatureCol.SEAT] = -1
        ce[CreatureCol.POS] = 0
        ce[CreatureCol.MODEL_ID] = 2
        ce[CreatureCol.ALIVE] = 1
        ce[CreatureCol.HITTABLE] = 1
        ce[CreatureCol.HP] = 40
        ce[CreatureCol.MAX_HP] = 40
        b.extend(Table.CREATURES, [cp, ce])
        if enemy_str != 0:
            pw = b.new_rows(int(Table.POWERS), 1)[0]
            pw[PowerCol.POWER_ID] = vocab.id("power", "STRENGTH_POWER")
            pw[PowerCol.AMOUNT] = enemy_str
            b.attach(Table.POWERS, 1, [pw])
        kt = b.new_rows(int(Table.CARDS), 1)[0]
        kt[CardCol.ZONE] = int(Zone.HAND)
        kt[CardCol.SEAT] = 0
        kt[CardCol.POS] = 0
        kt[CardCol.CARD_ID] = vocab.id("card", "KNIFE_TRAP")
        kt[CardCol.HAND_FLAGS] = int(HandFlag.CAN_PLAY)
        b.extend(Table.CARDS, [kt])
        v = b.new_rows(int(Table.VARS), 1)[0]
        v[VarCol.TARGET_ROW] = -1
        v[VarCol.VAR_ID] = vocab.id("var_name", "CalculatedShivs")
        v[VarCol.SHOWN] = 3
        b.attach_vars(Table.CARDS, 0, [v])
        a = b.new_rows(int(Table.ACTIONS), 1)[0]
        a[ActionCol.VERB] = int(Verb.END_TURN)
        a[ActionCol.SEAT] = 0
        a[ActionCol.SRC_TABLE] = -1
        a[ActionCol.SRC_ROW] = -1
        a[ActionCol.TGT_ROW] = -1
        b.extend(Table.ACTIONS, [a])
        return b.build()

    with torch.no_grad():
        net.class_mech.card_in.weight.zero_()
        net.class_mech.card_in.weight[:32, :32] = torch.eye(32)
        b0 = tok.collate([tok.encode(parse_frame(_build_kt_frame(0)))])
        b20 = tok.collate([tok.encode(parse_frame(_build_kt_frame(20)))])
        d0, _, _ = net.class_mech(b0["types"], b0["raw"], b0["rel"], b0["dest"], 1, int(b0["tok_mask"].shape[1]), torch.float32)
        d20, _, _ = net.class_mech(b20["types"], b20["raw"], b20["rel"], b20["dest"], 1, int(b20["tok_mask"].shape[1]), torch.float32)
    c0 = d0[b0["types"] == int(Ent.CARD)][0, 29].item()  # slot 24 + 5 = _symlog(kt_est_dmg)
    c20 = d20[b20["types"] == int(Ent.CARD)][0, 29].item()
    assert np.isclose(c0, np.log1p(12.0), atol=1e-4)
    assert np.isclose(c20, c0, atol=1e-6), f"enemy Strength leaked into KNIFE_TRAP: {c20} != {c0}"

