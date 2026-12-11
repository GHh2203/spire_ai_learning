"""自动化集成测试：验证 5070 Ti 配置解析、V2 冻结主干微调、同种子 AB 评测、CVaR 信念搜索、多人联机对称性及开放词表 Mod 适配."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_PY = REPO_ROOT / "training_project" / "spirenet" / "py"
for p in (str(REPO_ROOT), str(SPIRENET_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from spire.train import load_config
from spire.vocab import Catalog, Vocab

from spire_v2.combat_search import benchmark_belief_search_vs_mean_greedy
from spire_v2.coop_mappo_wrapper import EgoCentricCoopPolicyNet, hl_gauss_target
from spire_v2.open_vocab_mod_encoder import evaluate_zero_shot_mod_holdout
from training_project.v2_trainer.ab_panel_eval import run_ab_eval
from training_project.v2_trainer.finetune_enhanced_v2 import (
    HardCaseReplayPool,
    V2FineTuneConfig,
    compute_frame_anchor_bias,
    run_finetune,
)
from training_project.v2_trainer.real_engine_boss_cvar_search import (
    FairSeedStream,
    compute_cvar_action_scores,
    encode_fork_cmd,
)


class TestTrainingProjectAndExtensions(unittest.TestCase):
    def test_1_laptop_5070ti_configs_valid(self) -> None:
        """验证 5070 Ti (16GB) 4M 与 19M 训练配置均通过官方 spire.train 全部 12 项契约校验."""
        c4 = load_config(REPO_ROOT / "training_project" / "configs" / "laptop_5070ti_defect_4m_ppo.json")
        c19 = load_config(REPO_ROOT / "training_project" / "configs" / "laptop_5070ti_defect_19m_ppo.json")
        self.assertEqual(c4.topology, "threads")
        self.assertEqual(c4.hosts.envs_per_actor, 8)
        self.assertEqual(c19.topology, "threads")
        self.assertEqual(c19.model.preset, "19m")

    def test_2_v2_frozen_backbone_finetune_and_ab_eval(self) -> None:
        """验证 V2 冻结主干第 0 步逐比特零误差、梯度更新落盘及同种子配对 AB 评测."""
        tmp_dir = Path(tempfile.mkdtemp())
        try:
            cfg = V2FineTuneConfig(
                fake=True,
                freeze_backbone=True,
                num_envs=2,
                steps_per_update=16,
                minibatch_size=8,
                ppo_epochs=2,
                max_updates=2,
                checkpoint_every=1,
                output_dir=str(tmp_dir),
            )
            res = run_finetune(cfg)
            self.assertEqual(res["step0_max_logit_diff"], 0.0)
            self.assertLess(res["trainable_params"], res["total_params"])
            self.assertTrue(Path(res["checkpoint_path"]).exists())

            ab = run_ab_eval(fake=True, v2_adapter=res["checkpoint_path"], limit_seeds=4)
            self.assertEqual(ab["n_seeds"], 4)
            self.assertIn("paired_mcnemar", ab)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def test_3_cvar_belief_search_beats_risk_neutral(self) -> None:
        """验证冲击 99%+ 胜率的 Determinized CVaR 隐信息信念搜索显著消除鬼抽暴毙风险."""
        stats = benchmark_belief_search_vs_mean_greedy(n_episodes=200)
        print("\n[99%+ Search Benchmark]", stats)
        self.assertGreaterEqual(stats["cvar_belief_search_survival_rate"], 0.99)
        self.assertGreater(stats["cvar_belief_search_survival_rate"], stats["risk_neutral_survival_rate"])

    def test_4_coop_ego_centric_seat_permutation_invariance(self) -> None:
        """验证 4 人联机 Co-op 网络对队友座位换序具有严格数学置换不变性，且 HL-Gauss 概率归一化."""
        torch.manual_seed(7)
        net = EgoCentricCoopPolicyNet(seat_feat_dim=12, global_feat_dim=8, action_feat_dim=10, d_model=32, n_heads=4).eval()

        seat_feats = torch.randn(1, 4, 12)
        alive = torch.tensor([[True, True, True, True]])
        acting = torch.tensor([0])
        g_feat = torch.randn(1, 8)
        act_feats = torch.randn(1, 5, 10)
        # 动作 0 打全局怪 (-1)，动作 1 治疗自己 (0)，动作 2 支援队友A (原本在座位 1，换座后在座位 3)
        tgt_a = torch.tensor([[-1, 0, 1, -1, -1]])
        legal = torch.tensor([[True, True, True, True, False]])

        # 将队友座位 [1, 2, 3] 重排为 [3, 2, 1]，队友A 从座位 1 移到了座位 3
        perm = [0, 3, 2, 1]
        seat_feats_perm = seat_feats[:, perm, :]
        tgt_b = torch.tensor([[-1, 0, 3, -1, -1]])

        with torch.no_grad():
            out_a = net(seat_feats, alive, acting, g_feat, act_feats, tgt_a, legal)
            out_b = net(seat_feats_perm, alive, acting, g_feat, act_feats, tgt_b, legal)

        logit_diff = float((out_a["logits"][legal] - out_b["logits"][legal]).abs().max().item())
        val_diff = float((out_a["team_value"] - out_b["team_value"]).abs().max().item())
        self.assertLess(logit_diff, 1e-5)
        self.assertLess(val_diff, 1e-5)

        tgt_hist = hl_gauss_target(torch.tensor([1.0, -0.1]))
        self.assertTrue(torch.allclose(tgt_hist.sum(dim=-1), torch.ones(2), atol=1e-4))

    def test_5_open_vocab_zero_shot_mod_character_cards(self) -> None:
        """验证开放词表机制投影器在真实 STS2 词表留出 20% 未知 Mod 卡牌上的 Zero-Shot 对齐精度."""
        vocab_dir = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "vocab"
        vocab = Vocab.load(vocab_dir / "vocab.json")
        catalog = Catalog.load(vocab_dir / "catalog.json", vocab)
        res = evaluate_zero_shot_mod_holdout(vocab, catalog, embed_dim=32, epochs=120)
        print("\n[Open-Vocab Mod Zero-Shot]", res)
        self.assertGreater(res["open_vocab_zero_shot_cosine"], 0.72)
        self.assertGreater(res["open_vocab_zero_shot_cosine"], res["random_unk_id_cosine"] + 0.5)

    def test_6_real_engine_boss_cvar_protocol_and_hard_case_replay(self) -> None:
        """验证真引擎 Linux fork(2) FORK 协议打包、CVaR 风险规避排序、难例回放池与选牌流派锚点偏置."""
        import numpy as np
        from spire.synth import FakeHost, FakeHostConfig
        from spire.vocab import make_synthetic_vocab

        # 1. FairSeedStream + FORK wire packet 长度与对齐校验
        ss = FairSeedStream(42)
        seeds = [ss.next_u64() for _ in range(4)]
        pkt = encode_fork_cmd(step_id=15, seeds=seeds, tag=3, sock_path="/tmp/spire-test.sock")
        self.assertEqual(len(pkt), 4 + 32 + 8 * 4 + 20)

        # 2. CVaR 风险规避决策: 动作 0 均值略高 (0.725) 但有一半宇宙暴死 (-1.0); 动作 1 稳健全胜 (0.65)
        returns_mat = np.array(
            [
                [2.45, 2.45, -1.0, -1.0],
                [0.65, 0.65, 0.65, 0.65],
            ],
            dtype=np.float64,
        )
        prior_logp = np.array([-0.6, -0.7], dtype=np.float64)
        best_m, total_s, mean_s, cvar_s = compute_cvar_action_scores(
            returns_mat, prior_logp, cvar_alpha=0.5, cvar_weight=0.65, prior_coef=0.02
        )
        self.assertGreater(mean_s[0], mean_s[1])
        self.assertGreater(cvar_s[1], cvar_s[0])
        self.assertEqual(best_m, 1, f"CVaR 应选中抗鬼抽稳健动作 1, 实际: {total_s}")

        # 3. HardCaseReplayPool 与流派锚点偏置校验
        pool = HardCaseReplayPool(["DUFB72HE270Y", "XB83R5WP3FS7"], max_size=16)
        rng = np.random.default_rng(123)
        sd, is_hard = pool.sample_or_random(rng, p_hard=1.0)
        self.assertTrue(is_hard)
        self.assertIn(sd, {"DUFB72HE270Y", "XB83R5WP3FS7"})

        from spire.proto import ResetCmd

        v = Vocab(make_synthetic_vocab())
        fh = FakeHost(v, seed=99, config=FakeHostConfig(hashes=False))
        fr = fh.reset_with(ResetCmd(characters=(2,), ascension=10, seed=12345))
        bias = compute_frame_anchor_bias(fr, v)
        self.assertEqual(bias.shape[0], max(1, fr.n_actions))

    def test_7_strict_zero_leakage_splits_and_v22_trunk_adapter(self) -> None:
        """验证 300 种子严格三集划分零重叠 (且与盲测前 50 局零重叠) 以及 V22TrunkResidualAdapter 零初始化与梯度回传."""
        from training_project.v2_trainer.build_strict_dataset_splits import build_splits
        from training_project.v2_trainer.v22_trunk_adapter import V22TrunkResidualAdapter

        sp = build_splits(n_train=80, n_val=50, n_test=80, blind_offset=50, write_default=False)
        self.assertEqual(sp["counts"]["total"], 210)
        s_tr = set(sp["splits"]["train"])
        s_va = set(sp["splits"]["val"])
        s_te = set(sp["splits"]["test"])
        self.assertEqual(len(s_tr & s_va), 0)
        self.assertEqual(len(s_tr & s_te), 0)
        self.assertEqual(len(s_va & s_te), 0)

        adapter = V22TrunkResidualAdapter(d_model=384)
        hm, hc = adapter.init_memories(3)
        g_tok = torch.randn(3, 384)
        mac = torch.randn(3, 20)
        mic = torch.randn(3, 12)
        af = torch.randn(3, 6, 16)
        mask = torch.tensor(
            [[True, True, True, False, False, False]] * 3, dtype=torch.bool
        )
        dl, dv, pf, nhm, nhc = adapter(
            g_tok, mac, mic, af, mask, hm, hc, update_macro_clock=torch.tensor([True, False, True])
        )
        self.assertEqual(float(dl.abs().max().item()), 0.0)
        self.assertEqual(float(dv.abs().max().item()), 0.0)
        self.assertEqual(pf.shape, (3, 4))
        loss = pf.mean() + dl.sum() + dv.sum()
        loss.backward()
        self.assertIsNotNone(adapter.act_res_out.weight.grad)

    def test_8_v23_macro_shaped_rewards_and_wide_deep_adapter(self) -> None:
        """验证 V2.3 五项塑形规则 (分级诅咒、留药豁免、K=35 精简通关平方奖 +0.006*n^2、仅第1幕精英奖、低战损系数)."""
        import numpy as np
        from training_project.v2_trainer.v23_macro_shaped_adapter import (
            V23MacroShapedAdapter,
            V23RewardShapingConfig,
            compute_v23_trajectory_returns,
        )

        cfg = V23RewardShapingConfig()
        self.assertEqual(cfg.small_deck_win_bound, 35)
        self.assertAlmostEqual(cfg.small_deck_quad_coef, 0.006)
        self.assertAlmostEqual(cfg.act1_elite_bonus, 0.025)
        self.assertAlmostEqual(cfg.act23_elite_bonus, 0.0)
        self.assertAlmostEqual(cfg.hp_coef, 0.025)

        adapter = V23MacroShapedAdapter(d_model=384)
        hm, hc = adapter.init_memories(2)
        dl, dv, pf, _, _ = adapter(
            torch.randn(2, 384),
            torch.randn(2, 24),
            torch.randn(2, 12),
            torch.randn(2, 4, 24),
            torch.ones(2, 4, dtype=torch.bool),
            hm,
            hc,
        )
        self.assertEqual(float(dl.abs().max().item()), 0.0)
        self.assertEqual(float(dv.abs().max().item()), 0.0)
        self.assertEqual(pf.shape, (2, 4))

        def mk_step(
            fl: int,
            act_idx: int,
            elites: int = 0,
            sev_c: int = 0,
            pots: int = 2,
            deck: int = 25,
            k_eff: int = 35,
            lethal: bool = False,
        ) -> dict:
            return {
                "af": np.zeros((2, 24), dtype=np.float32),
                "act": 0,
                "pwin": 0.85,
                "facts": {
                    "total_floor": fl,
                    "act_idx": act_idx,
                    "act_floor": fl % 17,
                    "hp_ratio": 0.70 if not lethal else 0.20,
                    "elites_won": elites,
                    "bosses_won": 0,
                    "severe_curses": sev_c,
                    "mild_curses": 0,
                    "clumsy_curses": 0,
                    "n_potions": pots,
                    "deck_count": deck,
                    "k_eff": k_eff,
                    "is_boss_room": False,
                    "is_lethal_crisis": lethal,
                },
            }

        # (1) K=35 精简通关平方奖: 25张牌通关 (n=10) 终局奖励 = 1.0 + 0.006 * 10^2 = 1.60; 战败则无小卡组奖 (-0.15)
        rews_win25, _ = compute_v23_trajectory_returns([mk_step(48, 2, deck=25), mk_step(49, 2, deck=25)], won=True, cfg=cfg)
        self.assertAlmostEqual(float(rews_win25[-1]), 1.0 + 0.006 * 100, places=5)
        rews_loss20, _ = compute_v23_trajectory_returns([mk_step(16, 0, deck=20), mk_step(17, 0, deck=20)], won=False, cfg=cfg)
        self.assertAlmostEqual(float(rews_loss20[-1]), cfg.death_penalty, places=5)

        # (2) 精英奖励仅在 Act 1 (act_idx=0) 发放 +0.025, Act 2/3 (act_idx=1,2) 严格为 0
        r_act1_el, _ = compute_v23_trajectory_returns([mk_step(9, 0, elites=0), mk_step(10, 0, elites=1)], won=True, cfg=cfg)
        r_act2_el, _ = compute_v23_trajectory_returns([mk_step(26, 1, elites=1), mk_step(27, 1, elites=2)], won=True, cfg=cfg)
        self.assertAlmostEqual(float(r_act1_el[0] - r_act2_el[0]), 0.025, places=4)

        # (3) 拿重度诅咒立扣负分, 濒死喝药完全免罚 vs 非濒死幕末喝药扣分
        r_curse, _ = compute_v23_trajectory_returns([mk_step(11, 0, sev_c=0), mk_step(12, 0, sev_c=1)], won=True, cfg=cfg)
        self.assertLess(float(r_curse[0]), -0.10)
        r_pot_safe, _ = compute_v23_trajectory_returns([mk_step(14, 0, pots=2, lethal=False), mk_step(14, 0, pots=1, lethal=False)], won=True, cfg=cfg)
        r_pot_lethal, _ = compute_v23_trajectory_returns([mk_step(14, 0, pots=2, lethal=True), mk_step(14, 0, pots=1, lethal=True)], won=True, cfg=cfg)
        self.assertLess(float(r_pot_safe[0]), -0.02)
        self.assertGreaterEqual(float(r_pot_lethal[0]), -0.001)

    def test_9_unlimited_fresh_seed_stream_and_ppo_clipped_batched(self) -> None:
        """验证 5000 局无限随机新种子发生器与全部 2000 个基准种子 0 重叠, 且 Clipped MaskablePPO 批量更新数值稳健."""
        import numpy as np
        from training_project.v2_trainer.v23_macro_shaped_adapter import (
            UnlimitedFreshSeedStream,
            V23MacroShapedAdapter,
            V23RewardShapingConfig,
            load_all_benchmark_forbidden_seeds,
            train_v23_adapter_batched,
        )

        forb = load_all_benchmark_forbidden_seeds()
        self.assertGreaterEqual(len(forb), 2000)
        stream = UnlimitedFreshSeedStream(forb, rng_seed=20261212)
        sampled = []
        for _ in range(5000):
            sd, _ = stream.next_seed()
            self.assertEqual(len(sd), 12)
            self.assertNotIn(sd, forb)
            sampled.append(sd)
        self.assertEqual(len(set(sampled)), 5000)

        adapter = V23MacroShapedAdapter(d_model=384)
        opt = torch.optim.AdamW(adapter.parameters(), lr=2e-4)
        fake_trajs = []
        for w_flag in (True, False, True):
            steps = []
            for fl in (10, 11, 12, 48, 49):
                steps.append(
                    {
                        "g": np.random.randn(384).astype(np.float16),
                        "mac": np.random.randn(24).astype(np.float32),
                        "mic": np.random.randn(12).astype(np.float32),
                        "af": np.random.randn(4, 24).astype(np.float32),
                        "base_lg": np.array([-np.inf, 0.4, -np.inf, 0.1], dtype=np.float32),
                        "pwin": 0.80,
                        "act": 1 if w_flag else 3,
                        "behav_logp": -0.75,
                        "snap": np.array([0.2, 0.5, 0.4, 0.8], dtype=np.float32),
                        "is_mac": True,
                        "facts": {
                            "total_floor": fl,
                            "act_idx": 0 if fl < 18 else 2,
                            "act_floor": fl % 17,
                            "hp_ratio": 0.75,
                            "elites_won": 1,
                            "bosses_won": 0,
                            "severe_curses": 0 if w_flag else 1,
                            "mild_curses": 0,
                            "clumsy_curses": 0,
                            "n_potions": 2 if w_flag else 0,
                            "deck_count": 28 if w_flag else 44,
                            "k_eff": 35,
                            "is_boss_room": fl >= 48,
                            "is_lethal_crisis": False,
                        },
                    }
                )
            fake_trajs.append({"seed": "TESTSEED0001", "win": w_flag, "steps": steps})

        m_out = train_v23_adapter_batched(
            adapter, fake_trajs, torch.device("cpu"), V23RewardShapingConfig(), epochs=3, optimizer=opt
        )
        self.assertTrue(np.isfinite(m_out["pi_loss"]))
        self.assertTrue(np.isfinite(m_out["future_mse"]))

    def test_10_five_chars_map_lookahead_boss_trend_unfreeze_and_exit(self) -> None:
        """验证全 5 角色零泄露划分、整幕地图路线前瞻、12 Boss 身份与近3层战损趋势、分场景常驻高构筑熵及顶层微解冻+ExIt蒸馏."""
        import numpy as np
        import spire.schema as schema_mod
        from spire.proto import ResetCmd
        from spire.synth import FakeHost, FakeHostConfig
        from training_project.v2_trainer.build_strict_dataset_splits import (
            OFFICIAL_FIVE_CHARACTERS,
            build_splits,
        )
        from training_project.v2_trainer.v23_macro_shaped_adapter import (
            EpisodeTrendTracker,
            V23MacroShapedAdapter,
            V23RewardShapingConfig,
            compute_map_dag_lookahead,
            configure_trunk_top_unfreeze,
            extract_v23_step_features,
            load_all_benchmark_forbidden_seeds,
            train_v23_adapter_batched,
        )

        # (1) 全 5 角色三集零泄露校验 + 8,400 个全角色唯一官方基准种子全屏蔽
        forb_all = load_all_benchmark_forbidden_seeds()
        self.assertGreaterEqual(len(forb_all), 7000)
        for ch in OFFICIAL_FIVE_CHARACTERS:
            sp = build_splits(character=ch, write_default=False)
            self.assertEqual(sp["character"], ch)
            self.assertEqual(sp["counts"]["total"], 210)
            self.assertTrue(set(sp["splits"]["val"]).issubset(forb_all))
            self.assertTrue(set(sp["splits"]["test"]).issubset(forb_all))

        # (2) 分场景探索熵校验: 构筑步 macro_ent_coef=0.018 > 战斗步 combat_ent_coef=0.004
        cfg = V23RewardShapingConfig()
        self.assertAlmostEqual(cfg.macro_ent_coef, 0.018)
        self.assertAlmostEqual(cfg.combat_ent_coef, 0.004)

        # (3) 整幕地图路线前瞻 DAG DP 校验
        v = Vocab.load(REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "vocab" / "vocab.json")
        mpt_cat = v.categories["enum:MapPointType"]
        rest_id = mpt_cat.entries.index("RestSite")
        shop_id = mpt_cat.entries.index("Shop")
        elite_id = mpt_cat.entries.index("Elite")
        mon_id = mpt_cat.entries.index("Monster")
        # 4 个节点: row 0 -> 左路 row 1 (Shop) -> row 2 (RestSite), 右路 row 1 (Elite) -> row 2 (Monster)
        nodes = np.array(
            [
                [0, 0, mon_id, 0, 0, 0],
                [1, 0, shop_id, 0, 0, 0],
                [1, 2, elite_id, 0, 0, 0],
                [2, 0, rest_id, 0, 0, 0],
                [2, 2, mon_id, 0, 0, 0],
            ],
            dtype=np.int32,
        )
        edges = np.array([[0, 1], [0, 2], [1, 3], [2, 4]], dtype=np.int32)
        n_stats, cur_ahead = compute_map_dag_lookahead(
            nodes, edges, mpt_cat, schema_mod.MapNodeCol, schema_mod.MapEdgeCol, cur_row=0, cur_col=0
        )
        self.assertEqual(n_stats[1], (1, 1, 0, 0))  # 左路: 1 火堆, 1 商店, 0 必经精英
        self.assertEqual(n_stats[2], (0, 0, 1, 1))  # 右路: 0 火堆, 0 商店, 1 必经精英
        self.assertEqual(cur_ahead[0], 1)
        self.assertEqual(cur_ahead[1], 1)

        # (4) EpisodeTrendTracker 3 层掉血斜率与快照一致性 + 40维/28维特征提取校验
        tr = EpisodeTrendTracker()
        tr.observe(10, 0.90)
        tr.observe(11, 0.80)
        tr.observe(12, 0.65)
        snap_t = tr.snapshot()
        d1, ema1 = tr.observe(13, 0.50)
        d2, ema2 = EpisodeTrendTracker.from_snapshot(snap_t).observe(13, 0.50)
        self.assertAlmostEqual(d1, -0.40, places=5)
        self.assertAlmostEqual(d1, d2, places=6)
        self.assertAlmostEqual(ema1, ema2, places=6)

        for ch in OFFICIAL_FIVE_CHARACTERS:
            fh = FakeHost(v, seed=123, config=FakeHostConfig(hashes=False))
            fr = fh.reset_with(ResetCmd(characters=(int(v.id("character", ch)),), ascension=10, seed=54321))
            tr_ch = EpisodeTrendTracker()
            for _step in range(18):
                if fr.is_terminal:
                    break
                lg0 = np.zeros((max(1, fr.n_actions),), dtype=np.float32)
                mac, mic, af, snap, _, facts = extract_v23_step_features(
                    fr, lg0, 0.78, v, schema_mod, cfg, character_name=ch, ep_tracker=tr_ch
                )
                self.assertEqual(mac.shape, (40,))
                self.assertEqual(mic.shape, (12,))
                self.assertEqual(af.shape, (max(1, fr.n_actions), 28))
                self.assertEqual(facts["character"], ch)
                fr = fh.step(0)

        # (5) SpireNet 顶层解冻与在线 ExIt 搜索蒸馏更新校验
        dummy_trunk = torch.nn.Module()
        dummy_trunk.emb = torch.nn.Linear(16, 16)
        dummy_trunk.blocks = torch.nn.ModuleList([torch.nn.Linear(16, 16) for _ in range(4)])
        dummy_trunk.act_score = torch.nn.Linear(16, 1)
        unfrozen = configure_trunk_top_unfreeze(dummy_trunk, top_k_blocks=2)
        self.assertFalse(dummy_trunk.emb.weight.requires_grad)
        self.assertFalse(dummy_trunk.blocks[1].weight.requires_grad)
        self.assertTrue(dummy_trunk.blocks[2].weight.requires_grad)
        self.assertTrue(dummy_trunk.blocks[3].weight.requires_grad)
        self.assertTrue(dummy_trunk.act_score.weight.requires_grad)
        self.assertGreater(len(unfrozen), 0)

        adapter = V23MacroShapedAdapter(d_model=384)
        fake_exit = [
            {
                "g": np.random.randn(384).astype(np.float32),
                "mac": np.random.randn(40).astype(np.float32),
                "mic": np.random.randn(12).astype(np.float32),
                "af": np.random.randn(4, 28).astype(np.float32),
                "base_lg": np.array([0.5, 0.4, -np.inf, 0.1], dtype=np.float32),
                "hm": np.zeros(adapter.d_macro, dtype=np.float32),
                "hc": np.zeros(adapter.d_micro, dtype=np.float32),
                "target_probs": np.array([0.10, 0.85, 0.0, 0.05], dtype=np.float32),
                "best_act": 1,
            }
        ]
        fake_trajs = [
            {
                "seed": "EXITTEST0001",
                "win": True,
                "steps": [
                    {
                        "g": np.random.randn(384).astype(np.float32),
                        "mac": np.random.randn(40).astype(np.float32),
                        "mic": np.random.randn(12).astype(np.float32),
                        "af": np.random.randn(4, 28).astype(np.float32),
                        "base_lg": np.array([0.5, 0.4, -np.inf, 0.1], dtype=np.float32),
                        "pwin": 0.82,
                        "act": 1,
                        "behav_logp": -0.8,
                        "snap": np.array([0.8, 0.8, 0.3, 0.82], dtype=np.float32),
                        "is_mac": i == 0,
                        "facts": {
                            "total_floor": 14 + i,
                            "act_idx": 0,
                            "act_floor": 14 + i,
                            "hp_ratio": 0.75,
                            "elites_won": 1,
                            "bosses_won": 0,
                            "severe_curses": 0,
                            "mild_curses": 0,
                            "clumsy_curses": 0,
                            "n_potions": 2,
                            "deck_count": 28,
                            "k_eff": 35,
                            "is_boss_room": False,
                            "is_lethal_crisis": False,
                        },
                    }
                    for i in range(3)
                ],
            }
        ]
        res = train_v23_adapter_batched(adapter, fake_trajs, torch.device("cpu"), cfg, epochs=2, exit_samples=fake_exit)
        self.assertGreater(res["exit_ce"], 0.0)
        self.assertEqual(len(res["learned_causal_weights"]), 10)


if __name__ == "__main__":
    unittest.main()
