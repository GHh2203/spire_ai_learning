"""Co-op Router MoE 架构、Step-0 零残差、座位置换对称性、1P 物理旁路、三大核心验收指标与联合 PPO 单元测试."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
for _p in (str(REPO_ROOT), str(ADVISOR_SERVER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import spire.schema as schema_mod
from spire.vocab import Vocab

from training_project.coop_trainer.build_coop_dataset_splits import (
    generate_coop_splits,
    load_all_existing_split_seeds,
)
from training_project.coop_trainer.coop_router_moe import (
    ACT_FEAT_DIM,
    SEAT_FEAT_DIM,
    TEAM_FEAT_DIM,
    CoopRewardConfig,
    CoopRouterMoE,
    EpisodeCoopTracker,
    compute_coop_ppo_loss_and_step,
    compute_team_state_potential,
    compute_win_small_deck_bonus,
    extract_coop_step_features,
    hl_gauss_target_probs,
)


class _DummyFrame:
    def __init__(self, gvals: np.ndarray, tables: list[np.ndarray | None]) -> None:
        self.gvals = gvals
        self.tables = tables
        self.n_actions = len(tables[int(schema_mod.Table.ACTIONS)]) if tables[int(schema_mod.Table.ACTIONS)] is not None else 0


class TestCoopRouterMoE(unittest.TestCase):
    def test_1_step0_exact_zero_residual_and_1p_physical_bypass(self) -> None:
        device = torch.device("cpu")
        net = CoopRouterMoE(d_model=384).to(device)
        hm, hc = net.init_memories(3, device)

        seat_g = torch.randn(3, 4, 384)
        seat_cids = torch.tensor([[0, 1, 2, 3], [1, 2, 0, 0], [0, 0, 0, 0]], dtype=torch.long)
        seat_feats = torch.randn(3, 4, SEAT_FEAT_DIM)
        seat_mask = torch.tensor(
            [[True, True, True, True], [True, True, False, False], [True, False, False, False]],
            dtype=torch.bool,
        )
        team_feats = torch.randn(3, TEAM_FEAT_DIM)
        act_feats = torch.randn(3, 8, ACT_FEAT_DIM)
        act_seats = torch.tensor(
            [[0, 0, 1, 1, 2, 2, 3, 3], [0, 0, 0, 1, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 0]],
            dtype=torch.long,
        )
        act_tgts = torch.tensor(
            [[-1, 1, -1, 2, -1, 3, -1, 0], [-1, 1, -1, 0, -1, -1, -1, -1], [-1] * 8],
            dtype=torch.long,
        )
        act_mask = torch.ones(3, 8, dtype=torch.bool)
        in_combat = torch.tensor([True, True, True], dtype=torch.bool)

        out = net(
            seat_g, seat_cids, seat_feats, seat_mask, team_feats,
            act_feats, act_seats, act_tgts, act_mask, hm, hc, in_combat,
        )
        # Step 0 必须严格 0.0
        self.assertEqual(float(out["delta_logits"].abs().max().item()), 0.0)

        # 扰动权重后, 1P (样本 2: seat_mask 仅 1 个 True) 依然必须严格物理旁路输出 0.0!
        with torch.no_grad():
            net.causal_coop_w.fill_(0.5)
            net.router_gate.fill_(0.8)
        out2 = net(
            seat_g, seat_cids, seat_feats, seat_mask, team_feats,
            act_feats, act_seats, act_tgts, act_mask, hm, hc, in_combat,
        )
        self.assertEqual(float(out2["delta_logits"][2].abs().max().item()), 0.0)
        self.assertGreater(float(out2["delta_logits"][0].abs().max().item()), 0.0)

    def test_2_seat_permutation_equivariance(self) -> None:
        torch.manual_seed(42)
        net = CoopRouterMoE(d_model=128, mem_dim=64, n_layers=2)
        with torch.no_grad():
            for p in net.parameters():
                if p.ndim >= 1:
                    p.add_(torch.randn_like(p) * 0.05)
        net.eval()

        hm, hc = net.init_memories(1, torch.device("cpu"))
        seat_g = torch.randn(1, 4, 128)
        seat_cids = torch.tensor([[0, 2, 4, 0]], dtype=torch.long)
        seat_feats = torch.randn(1, 4, SEAT_FEAT_DIM)
        seat_mask = torch.tensor([[True, True, True, False]], dtype=torch.bool)
        team_feats = torch.randn(1, TEAM_FEAT_DIM)
        act_feats = torch.randn(1, 4, ACT_FEAT_DIM)
        act_seats = torch.tensor([[0, 1, 2, 0]], dtype=torch.long)
        act_tgts = torch.tensor([[1, 2, 0, -1]], dtype=torch.long)
        act_mask = torch.ones(1, 4, dtype=torch.bool)
        inc = torch.tensor([True])

        out_a = net(seat_g, seat_cids, seat_feats, seat_mask, team_feats, act_feats, act_seats, act_tgts, act_mask, hm, hc, inc)

        # 交换座位 0 与座位 1
        perm_idx = [1, 0, 2, 3]
        remap = {0: 1, 1: 0, 2: 2, -1: -1}
        seat_g_p = seat_g[:, perm_idx]
        seat_cids_p = seat_cids[:, perm_idx]
        seat_feats_p = seat_feats[:, perm_idx]
        act_seats_p = torch.tensor([[remap[int(x)] for x in act_seats[0]]], dtype=torch.long)
        act_tgts_p = torch.tensor([[remap[int(x)] for x in act_tgts[0]]], dtype=torch.long)

        out_b = net(seat_g_p, seat_cids_p, seat_feats_p, seat_mask, team_feats, act_feats, act_seats_p, act_tgts_p, act_mask, hm, hc, inc)
        self.assertTrue(torch.allclose(out_a["delta_logits"], out_b["delta_logits"], atol=1e-5))
        self.assertTrue(torch.allclose(out_a["value"], out_b["value"], atol=1e-5))

    def test_3_treasure_collision_and_route_consensus_telemetry(self) -> None:
        tr = EpisodeCoopTracker(n_seats=3)
        G = schema_mod.G
        Kind = schema_mod.Kind
        Table = schema_mod.Table
        Verb = schema_mod.Verb
        ActionCol = schema_mod.ActionCol
        OptionCol = schema_mod.OptionCol

        g = np.zeros((64,), dtype=np.int32)
        g[G.N_SEATS] = 3
        g[G.TOTAL_FLOOR] = 9
        g[G.KIND] = int(Kind.TREASURE)
        seats = np.zeros((3, 32), dtype=np.int32)
        opts = np.zeros((3, 14), dtype=np.int32)
        acts = np.zeros((3, 7), dtype=np.int32)
        for i in range(3):
            acts[i, int(ActionCol.VERB)] = int(Verb.CHOOSE_OPTION)
            acts[i, int(ActionCol.SRC_ROW)] = i
        tables: list[np.ndarray | None] = [None] * 16
        tables[int(Table.SEATS)] = seats
        tables[int(Table.OPTIONS)] = opts
        tables[int(Table.ACTIONS)] = acts

        # 3 个座位分别选遗物 0, 2, 1 -> 零撞车!
        for s_i, pick in enumerate((0, 2, 1)):
            acts[:, int(ActionCol.SEAT)] = s_i
            col, _ = tr.record_decision_telemetry(_DummyFrame(g, tables), pick, schema_mod)
            self.assertFalse(col)
            opts[pick, int(OptionCol.FLAGS)] |= (1 << (7 + s_i))

        # 地图分岔: 3 个座位全部选节点 1 -> 100% 路线一致!
        g_map = np.zeros((64,), dtype=np.int32)
        g_map[G.N_SEATS] = 3
        g_map[G.KIND] = int(Kind.MAP)
        g_map[G.CUR_ROW] = 4
        g_map[G.CUR_COL] = 2
        acts_m = np.zeros((2, 7), dtype=np.int32)
        acts_m[0, int(ActionCol.VERB)] = int(Verb.TRAVEL)
        acts_m[0, int(ActionCol.SRC_ROW)] = 10
        acts_m[1, int(ActionCol.VERB)] = int(Verb.TRAVEL)
        acts_m[1, int(ActionCol.SRC_ROW)] = 11
        tables_m: list[np.ndarray | None] = [None] * 16
        tables_m[int(Table.SEATS)] = seats
        tables_m[int(Table.ACTIONS)] = acts_m
        for s_i in range(3):
            acts_m[:, int(ActionCol.SEAT)] = s_i
            tr.record_decision_telemetry(_DummyFrame(g_map, tables_m), 1, schema_mod)

        m = tr.summarize_episode_metrics()
        self.assertEqual(m["treasure_rounds"], 1)
        self.assertEqual(m["treasure_zero_collision_rounds"], 1)
        self.assertEqual(m["map_branch_rounds"], 1)
        self.assertEqual(m["map_consensus_rounds"], 1)

    def test_4_ppo_hlgauss_and_noisy_partner_gradient_mask(self) -> None:
        device = torch.device("cpu")
        net = CoopRouterMoE(d_model=64, mem_dim=32, n_layers=1).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
        cfg = CoopRewardConfig()

        # 验证 HL-Gauss 区间与精简牌组奖励上界
        b_small = compute_win_small_deck_bonus([25, 27], cfg)
        self.assertLess(1.0 + b_small, 2.5)
        probs = hl_gauss_target_probs(torch.tensor([-0.42, 0.5, 1.6]), net.val_edges, -0.5, 2.5, 0.05)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(3), atol=1e-4))

        trs = []
        for i in range(12):
            trs.append(
                {
                    "ep_uid": 1 + (i // 6),
                    "seat_g": np.random.randn(4, 64).astype(np.float32),
                    "seat_char_ids": np.array([0, 1, 2, 0], dtype=np.int64),
                    "seat_feats": np.random.randn(4, SEAT_FEAT_DIM).astype(np.float32),
                    "seat_mask": np.array([True, True, True, False]),
                    "team_feats": np.random.randn(TEAM_FEAT_DIM).astype(np.float32),
                    "act_feats": np.random.randn(4, ACT_FEAT_DIM).astype(np.float32),
                    "act_seats": np.array([0, 1, 2, 0], dtype=np.int64),
                    "act_tgts": np.array([-1, 0, -1, 1], dtype=np.int64),
                    "base_logits": np.array([0.2, -0.1, 0.5, 0.0], dtype=np.float32),
                    "h_macro": np.zeros((32,), dtype=np.float32),
                    "h_micro": np.zeros((32,), dtype=np.float32),
                    "in_combat": True,
                    "action": i % 4,
                    "old_logp": -1.38,
                    "old_value": 0.2,
                    "base_pwin": 0.6,
                    "is_noisy_partner": (i % 3 == 0),
                    "reward": 1.0 if (i % 6 == 5) else 0.01,
                    "done": (i % 6 == 5),
                    "ep_won": 1.0,
                }
            )
        m = compute_coop_ppo_loss_and_step(
            net, opt, trs, cfg, device, ppo_epochs=2, minibatch_size=6, fixed_minibatches_per_epoch=2
        )
        self.assertEqual(m["policy_steps"], 8.0)  # 12 步中 4 步被 is_noisy_partner 准确屏蔽
        self.assertTrue(np.isfinite(m["loss"]))

    def test_5_zero_leakage_coop_splits_disjoint(self) -> None:
        prior = load_all_existing_split_seeds()
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            payload = generate_coop_splits(Path(td) / "splits.json")
        val_s = {x["seed"] for x in payload["splits"]["val"]}
        tst_s = {x["seed"] for x in payload["splits"]["test"]}
        car_s = {x["seed"] for x in payload["splits"]["carry_test"]}
        self.assertEqual(len(val_s), 96)
        self.assertEqual(len(tst_s), 360)
        self.assertEqual(len(car_s), 96)
        self.assertTrue(val_s.isdisjoint(prior))
        self.assertTrue(tst_s.isdisjoint(prior))
        self.assertTrue(car_s.isdisjoint(prior))
        self.assertTrue(val_s.isdisjoint(tst_s))
        self.assertTrue(val_s.isdisjoint(car_s))
        self.assertTrue(tst_s.isdisjoint(car_s))

    def test_6_extract_coop_step_features_and_potential(self) -> None:
        vocab = Vocab.load(REPO_ROOT / "training_project" / "spirenet" / "host" / "vocab" / "vocab.json")
        tr = EpisodeCoopTracker(n_seats=2)
        g = np.zeros((64,), dtype=np.int32)
        g[schema_mod.G.N_SEATS] = 2
        g[schema_mod.G.KIND] = int(schema_mod.Kind.COMBAT)
        g[schema_mod.G.IN_COMBAT] = 1
        g[schema_mod.G.TOTAL_FLOOR] = 12
        seats = np.zeros((2, 32), dtype=np.int32)
        seats[0, int(schema_mod.SeatCol.CHARACTER_ID)] = vocab.id("character", "IRONCLAD")
        seats[1, int(schema_mod.SeatCol.CHARACTER_ID)] = vocab.id("character", "DEFECT")
        seats[:, int(schema_mod.SeatCol.ALIVE)] = 1
        seats[:, int(schema_mod.SeatCol.HP)] = [50, 20]
        seats[:, int(schema_mod.SeatCol.MAX_HP)] = [80, 75]
        seats[:, int(schema_mod.SeatCol.POTION_SLOTS)] = 3
        relics = np.zeros((1, 9), dtype=np.int32)
        relics[0, int(schema_mod.RelicCol.ZONE)] = int(schema_mod.ItemZone.OWNED)
        potions = np.zeros((1, 7), dtype=np.int32)
        potions[0, int(schema_mod.PotionCol.ZONE)] = int(schema_mod.ItemZone.OWNED)
        acts = np.zeros((2, 7), dtype=np.int32)
        acts[0, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.END_TURN)
        acts[0, int(schema_mod.ActionCol.SEAT)] = 0
        acts[1, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.END_TURN)
        acts[1, int(schema_mod.ActionCol.SEAT)] = 1
        tables: list[np.ndarray | None] = [None] * 16
        tables[int(schema_mod.Table.SEATS)] = seats
        tables[int(schema_mod.Table.RELICS)] = relics
        tables[int(schema_mod.Table.POTIONS)] = potions
        tables[int(schema_mod.Table.ACTIONS)] = acts
        fr = _DummyFrame(g, tables)
        phi, _ = compute_team_state_potential(fr, vocab, schema_mod, CoopRewardConfig())
        self.assertTrue(np.isfinite(phi))
        sf, sm, tf, af, a_s, a_t = extract_coop_step_features(fr, vocab, schema_mod, tr)
        self.assertEqual(sf.shape, (4, SEAT_FEAT_DIM))
        self.assertEqual(tf.shape, (TEAM_FEAT_DIM,))
        self.assertEqual(af.shape, (2, ACT_FEAT_DIM))
        self.assertEqual(list(sm), [True, True, False, False])

    def test_7_calibrate_multiseat_base_logits(self) -> None:
        from training_project.coop_trainer.run_coop_router_8gpu_marathon import calibrate_multiseat_base_logits

        # Case A: Seat 0 (DEFECT) raw [-19.5(card), -26.2(bad potion < END_TURN!), -25.0(END_TURN)]
        #         Seat 1 (NECROBINDER) raw [+8.5(END_TURN only)]
        # Anchor at END_TURN=0.0: good card (+5.5) > END_TURN (0.0) > bad potion (-1.2, NEVER inverted above END_TURN!)
        acts = np.zeros((4, 7), dtype=np.int32)
        acts[0, int(schema_mod.ActionCol.SEAT)] = 0
        acts[0, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.PLAY_CARD)
        acts[1, int(schema_mod.ActionCol.SEAT)] = 0
        acts[1, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.USE_POTION)
        acts[2, int(schema_mod.ActionCol.SEAT)] = 0
        acts[2, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.END_TURN)
        acts[3, int(schema_mod.ActionCol.SEAT)] = 1
        acts[3, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.END_TURN)
        raw = np.array([-19.5, -26.2, -25.0, +8.5], dtype=np.float32)
        cal = calibrate_multiseat_base_logits(raw, acts, n_seats=2, in_combat=True)
        self.assertAlmostEqual(float(cal[0]), 5.5, places=5)
        self.assertAlmostEqual(float(cal[1]), -1.2, places=5)
        self.assertAlmostEqual(float(cal[2]), 0.0, places=5)
        self.assertAlmostEqual(float(cal[3]), 0.0, places=5)
        self.assertGreater(float(cal[2]), float(cal[1]))
        self.assertEqual(int(np.argmax(cal)), 0)

        # Case B: Urgency preservation across 31-logit checkpoint offset!
        # Seat 0 (NECRO, +8.0 END_TURN) has marginal filler card (+8.2 -> +0.2 over END_TURN)
        # Seat 1 (DEFECT, -25.0 END_TURN) has slam-dunk opener (-16.5 -> +8.5 over END_TURN)
        acts_u = np.zeros((4, 7), dtype=np.int32)
        acts_u[0] = [int(schema_mod.Verb.PLAY_CARD), 0, 0, 0, 0, 0, 0]
        acts_u[1] = [int(schema_mod.Verb.END_TURN), 0, 0, 0, 0, 0, 0]
        acts_u[2] = [int(schema_mod.Verb.PLAY_CARD), 1, 0, 0, 0, 0, 0]
        acts_u[3] = [int(schema_mod.Verb.END_TURN), 1, 0, 0, 0, 0, 0]
        raw_u = np.array([+8.2, +8.0, -16.5, -25.0], dtype=np.float32)
        cal_u = calibrate_multiseat_base_logits(raw_u, acts_u, n_seats=2, in_combat=True)
        self.assertAlmostEqual(float(cal_u[0]), 0.2, places=5)
        self.assertAlmostEqual(float(cal_u[2]), 8.5, places=5)
        self.assertEqual(int(np.argmax(cal_u)), 2)

    def test_8_deck_cache_continuity_and_ego_canonicalize_binary_frame(self) -> None:
        from spire.proto import fnv1a32, parse_frame
        from training_project.coop_trainer.coop_router_moe import (
            ego_canonicalize_frame_for_seat,
            mask_non_ego_tokens_in_batch,
        )

        # 1. 验证 DeckInCombat=OFF 时 EpisodeCoopTracker 主牌组缓存在进入战斗前后势函数 Phi(s) 严格连续!
        vocab = Vocab.load(REPO_ROOT / "training_project" / "spirenet" / "host" / "vocab" / "vocab.json")
        cfg = CoopRewardConfig()
        tr = EpisodeCoopTracker(n_seats=2)

        gvals = np.zeros((64,), dtype=np.int32)
        gvals[int(schema_mod.G.N_SEATS)] = 2
        gvals[int(schema_mod.G.ACT_INDEX)] = 1
        gvals[int(schema_mod.G.ACT_FLOOR)] = 5
        gvals[int(schema_mod.G.TOTAL_FLOOR)] = 22

        seats = np.zeros((2, 32), dtype=np.int32)
        for s in range(2):
            seats[s, int(schema_mod.SeatCol.SEAT)] = s
            seats[s, int(schema_mod.SeatCol.ALIVE)] = 1
            seats[s, int(schema_mod.SeatCol.HP)] = 60
            seats[s, int(schema_mod.SeatCol.MAX_HP)] = 80
            seats[s, int(schema_mod.SeatCol.POTION_SLOTS)] = 2
            seats[s, int(schema_mod.SeatCol.DECK_COUNT)] = 34

        pain_id = int(vocab.id("card", "BAD_LUCK"))
        strike_id = int(vocab.id("card", "STRIKE_IRONCLAD"))
        noncombat_cards = np.zeros((2, 25), dtype=np.int32)
        noncombat_cards[0, int(schema_mod.CardCol.ZONE)] = int(schema_mod.Zone.DECK)
        noncombat_cards[0, int(schema_mod.CardCol.SEAT)] = 0
        noncombat_cards[0, int(schema_mod.CardCol.COUNT)] = 2
        noncombat_cards[0, int(schema_mod.CardCol.CARD_ID)] = pain_id
        noncombat_cards[1, int(schema_mod.CardCol.ZONE)] = int(schema_mod.Zone.DECK)
        noncombat_cards[1, int(schema_mod.CardCol.SEAT)] = 1
        noncombat_cards[1, int(schema_mod.CardCol.COUNT)] = 32
        noncombat_cards[1, int(schema_mod.CardCol.CARD_ID)] = strike_id

        tables_nc: list[np.ndarray | None] = [None] * 16
        tables_nc[int(schema_mod.Table.SEATS)] = seats
        tables_nc[int(schema_mod.Table.CARDS)] = noncombat_cards
        fr_nc = _DummyFrame(gvals.copy(), tables_nc)
        phi_nc, info_nc = compute_team_state_potential(fr_nc, vocab, schema_mod, cfg, tracker=tr)
        self.assertEqual(info_nc["severe_curses"], 2)

        # 进入战斗帧 (Zone.DECK 行全部隐去, 仅剩 Zone.HAND) -> Phi(s) 必须与战前完全相等, 零伪造跳变!
        gvals_c = gvals.copy()
        gvals_c[int(schema_mod.G.IN_COMBAT)] = 1
        hand_cards = np.zeros((1, 25), dtype=np.int32)
        hand_cards[0, int(schema_mod.CardCol.ZONE)] = int(schema_mod.Zone.HAND)
        hand_cards[0, int(schema_mod.CardCol.SEAT)] = 1
        hand_cards[0, int(schema_mod.CardCol.COUNT)] = 1
        hand_cards[0, int(schema_mod.CardCol.CARD_ID)] = strike_id
        tables_c: list[np.ndarray | None] = [None] * 16
        tables_c[int(schema_mod.Table.SEATS)] = seats
        tables_c[int(schema_mod.Table.CARDS)] = hand_cards
        fr_c = _DummyFrame(gvals_c, tables_c)
        phi_c, info_c = compute_team_state_potential(fr_c, vocab, schema_mod, cfg, tracker=tr)
        self.assertEqual(info_c["severe_curses"], 2)
        self.assertAlmostEqual(phi_nc, phi_c, places=6)

        # 2. 构造真实二进制 3P 战斗帧并验证 ego_canonicalize_frame_for_seat 对调 Seat 2 <-> 0, DMG_SEAT2 <-> DMG_SEAT0
        raw_tables: list[np.ndarray] = [
            np.zeros((0, int(schema_mod.N_COLS[t])), dtype="<i4") for t in range(int(schema_mod.N_TABLES))
        ]
        s_tbl = np.zeros((3, int(schema_mod.N_COLS[int(schema_mod.Table.SEATS)])), dtype="<i4")
        for s in range(3):
            s_tbl[s, int(schema_mod.SeatCol.SEAT)] = s
            s_tbl[s, int(schema_mod.SeatCol.CHARACTER_ID)] = s + 1
            s_tbl[s, int(schema_mod.SeatCol.CREATURE_ROW)] = s
            s_tbl[s, int(schema_mod.SeatCol.ALIVE)] = 1
            s_tbl[s, int(schema_mod.SeatCol.HP)] = 50 + 10 * s
        raw_tables[int(schema_mod.Table.SEATS)] = s_tbl

        cr_tbl = np.zeros((4, int(schema_mod.N_COLS[int(schema_mod.Table.CREATURES)])), dtype="<i4")
        for s in range(3):
            cr_tbl[s, int(schema_mod.CreatureCol.SEAT)] = s
        cr_tbl[3, int(schema_mod.CreatureCol.KIND)] = 2  # Enemy
        cr_tbl[3, int(schema_mod.CreatureCol.SEAT)] = -1
        raw_tables[int(schema_mod.Table.CREATURES)] = cr_tbl

        in_tbl = np.zeros((1, int(schema_mod.N_COLS[int(schema_mod.Table.INTENTS)])), dtype="<i4")
        in_tbl[0, int(schema_mod.IntentCol.OWNER_ROW)] = 3
        in_tbl[0, int(schema_mod.IntentCol.DMG_SEAT0)] = 5
        in_tbl[0, int(schema_mod.IntentCol.DMG_SEAT2)] = 27
        raw_tables[int(schema_mod.Table.INTENTS)] = in_tbl

        act_tbl = np.zeros((2, int(schema_mod.N_COLS[int(schema_mod.Table.ACTIONS)])), dtype="<i4")
        act_tbl[0, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.END_TURN)
        act_tbl[0, int(schema_mod.ActionCol.SEAT)] = 0
        act_tbl[1, int(schema_mod.ActionCol.VERB)] = int(schema_mod.Verb.PLAY_CARD)
        act_tbl[1, int(schema_mod.ActionCol.SEAT)] = 2
        raw_tables[int(schema_mod.Table.ACTIONS)] = act_tbl

        data_off = (int(schema_mod.HEADER_LEN) + int(schema_mod.GLOBAL_LEN) + int(schema_mod.N_TABLES) * int(schema_mod.DIR_STRIDE)) * 4
        dir_words = np.zeros((int(schema_mod.N_TABLES), int(schema_mod.DIR_STRIDE)), dtype="<i4")
        cur_byte = data_off
        table_blobs = []
        for t in range(int(schema_mod.N_TABLES)):
            tb = raw_tables[t].tobytes()
            dir_words[t] = [t, len(raw_tables[t]), int(schema_mod.N_COLS[t]), cur_byte, np.uint32(fnv1a32(tb)).astype("<i4")]
            table_blobs.append(tb)
            cur_byte += len(tb)

        hdr = np.zeros((int(schema_mod.HEADER_LEN),), dtype="<i4")
        hdr[int(schema_mod.H.MAGIC)] = int(schema_mod.FRAME_MAGIC)
        hdr[int(schema_mod.H.SCHEMA_VERSION)] = int(schema_mod.SCHEMA_VERSION)
        hdr[int(schema_mod.H.N_TABLES)] = int(schema_mod.N_TABLES)
        hdr[int(schema_mod.H.GLOBAL_LEN)] = int(schema_mod.GLOBAL_LEN)
        hdr[int(schema_mod.H.FRAME_BYTES)] = cur_byte
        hdr[int(schema_mod.H.MSG_TYPE)] = int(schema_mod.MsgType.OBS)
        hdr[int(schema_mod.H.N_ACTIONS)] = 2

        glb = np.zeros((int(schema_mod.GLOBAL_LEN),), dtype="<i4")
        glb[int(schema_mod.G.KIND)] = int(schema_mod.Kind.COMBAT)
        glb[int(schema_mod.G.N_SEATS)] = 3
        glb[int(schema_mod.G.ACTING_SEAT)] = -1
        glb[int(schema_mod.G.PLAYERS_ALIVE)] = 3

        payload = hdr.tobytes() + glb.tobytes() + dir_words.tobytes() + b"".join(table_blobs)
        fr_bin = parse_frame(payload)

        ego2 = ego_canonicalize_frame_for_seat(fr_bin, 2, -1, schema_mod)
        self.assertEqual(int(ego2.gvals[int(schema_mod.G.ACTING_SEAT)]), 0)
        self.assertEqual(int(ego2.gvals[int(schema_mod.G.N_SEATS)]), 1)
        self.assertEqual(int(ego2.gvals[int(schema_mod.G.PLAYERS_ALIVE)]), 1)
        # 原帧绝不可被污染
        self.assertEqual(int(fr_bin.gvals[int(schema_mod.G.N_SEATS)]), 3)
        self.assertEqual(int(fr_bin.gvals[int(schema_mod.G.ACTING_SEAT)]), -1)
        # Seat 2 (HP=70, CREATURE_ROW=2) 已成为 SEATS 第 0 行且 SEAT==0, 敌人 SEAT==-1 保持不变, DMG_SEAT0 变为 27!
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.SEATS)][0, int(schema_mod.SeatCol.HP)]), 70)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.SEATS)][0, int(schema_mod.SeatCol.SEAT)]), 0)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.SEATS)][0, int(schema_mod.SeatCol.CREATURE_ROW)]), 2)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.CREATURES)][2, int(schema_mod.CreatureCol.SEAT)]), 0)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.CREATURES)][3, int(schema_mod.CreatureCol.SEAT)]), -1)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.INTENTS)][0, int(schema_mod.IntentCol.DMG_SEAT0)]), 27)
        self.assertEqual(int(ego2.tables[int(schema_mod.Table.ACTIONS)][1, int(schema_mod.ActionCol.SEAT)]), 0)

        # 3. 验证 encode_batch + collate + mask_non_ego_tokens_in_batch 准确屏蔽非主视角队友 Token 且保留敌人与主视角!
        from spire.tokenize import Ent, Tokenizer, TokenizerConfig

        tok = Tokenizer(vocab, TokenizerConfig(forecast=False, calc=False))
        enc = tok.encode_batch([ego2], sort=False)
        enc.cond[0, 1] = 1
        enc.cond[0, 2] = 3
        enc.cond[0, 3:6] = 0
        batch = tok.collate(enc.samples())
        before_active = int(batch["tok_mask"].sum().item())
        mask_non_ego_tokens_in_batch(batch, tok.layout, Ent, schema_mod)
        after_active = int(batch["tok_mask"].sum().item())
        # 原有 3 个 SEAT + 3 个玩家 CREATURE; 因 act_tbl[1] 默认 TGT_ROW=0 指向队友生物 0 (模拟 AnyAlly 护盾目标),
        # 应精确屏蔽 2 个队友 SEAT + 1 个未被引用的队友 CREATURE = 3 个 Token, 同时自动保护被指向的队友生物 0!
        self.assertEqual(before_active - after_active, 3)
        self.assertEqual(list(batch["cond"][0].tolist()), [0, 1, 3, 0, 0, 0])

    def test_9_elastic_pool_leader_failover_and_chunk_drain(self) -> None:
        import tempfile
        from training_project.coop_trainer.elastic_coop_pool import ElasticPoolManager

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            m0 = ElasticPoolManager(out, "r0_j100", lease_ttl_s=0.05)
            m1 = ElasticPoolManager(out, "r1_j101", lease_ttl_s=0.05)
            m0.touch_heartbeat("coordinator")
            m1.touch_heartbeat("helper")
            self.assertEqual(m0.count_active_gpus(), 2)
            self.assertTrue(m0.try_acquire_or_renew_leader())
            self.assertFalse(m1.try_acquire_or_renew_leader())

            m1.write_rollout_chunk({"version": 3, "episodes": 8, "wins": 6, "transitions": [{"a": 1}]}, version=3)
            m1.write_rollout_chunk({"version": 0, "episodes": 8, "wins": 2, "transitions": [{"a": 0}]}, version=0)
            drained = m0.drain_rollout_chunks(min_version=2, max_episodes=64)
            self.assertEqual(len(drained), 1)
            self.assertEqual(drained[0]["wins"], 6)

            # 主卡释放租约后, Helper 立即 0 秒无缝接管为新 Coordinator!
            m0.release_leader()
            self.assertTrue(m1.try_acquire_or_renew_leader())

    def test_10_async_nonblocking_eval_worker_cap_and_poll(self) -> None:
        import json
        import tempfile
        from training_project.coop_trainer.elastic_coop_pool import (
            ElasticPoolManager,
            launch_async_elastic_eval,
            participate_in_elastic_eval,
            poll_async_elastic_eval,
        )
        from training_project.coop_trainer.run_coop_router_8gpu_marathon import summarize_panel_metrics

        class _MockPool:
            d_model = 64
            device = torch.device("cpu")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            coord = ElasticPoolManager(out, "r0_coord")
            h1 = ElasticPoolManager(out, "r1_helper")
            h2 = ElasticPoolManager(out, "r2_helper")

            net = CoopRouterMoE(d_model=64)
            panel = [
                {"id": "g0", "seed": "SEED0", "n_seats": 4, "characters": ["DEFECT", "SILENT", "REGENT", "IRONCLAD"]},
                {"id": "g1", "seed": "SEED1", "n_seats": 2, "characters": ["DEFECT", "SILENT"]},
            ]
            # 限制 max_eval_workers=1 -> 只有 h1 接单评测, h2 返回 0 保持 100% 继续训练!
            ok = launch_async_elastic_eval(
                coord,
                net.state_dict(),
                panel,
                alpha=1.0,
                hour_tag="Hour-9",
                global_episodes=3000,
                updates=12,
                elapsed_hr=9.0,
                max_eval_workers=1,
            )
            self.assertTrue(ok)
            self.assertIsNone(poll_async_elastic_eval(coord, summarize_panel_metrics, torch.device("cpu")))

            req = json.loads(coord.active_eval_file.read_text(encoding="utf-8"))

            def _fake_eval(_pool, _net, sub_p, **_kw):
                return {
                    "episodes": [
                        {"id": it["id"], "seed": it["seed"], "n_seats": it["n_seats"], "characters": it["characters"], "win": True, "floor": 46}
                        for it in sub_p
                    ]
                }

            # h1 抢到唯一异步评测槽位并完成 1 局 (故意先测 batch=1, 让 h2 在尚未跑完时尝试介入)
            eval_dir = Path(str(req["eval_dir"]))
            (eval_dir / "eval_workers" / "slot_0").mkdir(parents=True, exist_ok=True)
            (eval_dir / "eval_workers" / "slot_0" / "owner.txt").write_text("r1_helper", encoding="utf-8")

            n_h2 = participate_in_elastic_eval(
                h2, _MockPool(), req, envs=2, dotnet="", host_dll="", game_dir="", max_decisions=100, evaluate_local_fn=_fake_eval
            )
            self.assertEqual(n_h2, 0)  # h2 未被阻塞, 立即返回继续训练!

            n_h1 = participate_in_elastic_eval(
                h1, _MockPool(), req, envs=2, dotnet="", host_dll="", game_dir="", max_decisions=100, evaluate_local_fn=_fake_eval
            )
            self.assertEqual(n_h1, 2)

            polled = poll_async_elastic_eval(coord, summarize_panel_metrics, torch.device("cpu"))
            self.assertIsNotNone(polled)
            meta, val_m, _sd = polled  # type: ignore[misc]
            self.assertEqual(meta["hour_tag"], "Hour-9")
            self.assertEqual(val_m["team_win_rate"], 1.0)
            self.assertFalse(coord.active_eval_file.is_file())


if __name__ == "__main__":
    unittest.main()
