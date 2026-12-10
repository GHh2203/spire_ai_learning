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
from training_project.v2_trainer.finetune_enhanced_v2 import V2FineTuneConfig, run_finetune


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


if __name__ == "__main__":
    unittest.main()
