"""SpireAgent V2 模块化工程包端到端自动化单元测试."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
ADVISOR_DIR = ROOT_DIR / "learning" / "github_projects" / "spire-advisor"
V2_BUILD_DIR = ROOT_DIR / "v2_build"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ADVISOR_DIR / "server") not in sys.path:
    sys.path.insert(0, str(ADVISOR_DIR / "server"))

from spire import schema as S
from spire.proto import parse_frame
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.model import SpireNet, ModelConfig
from tests.test_server import _pack_obs_frame
from spire_v2 import SpireV2AdvisorAdapter, EnhancedSpireNetV2
import copy
import torch


class TestSpireV2EndToEnd(unittest.TestCase):
    def test_zero_gated_parity_on_real_spireadvisor_spirenet(self) -> None:
        """验证 EnhancedSpireNetV2 直接包在原版 SpireNet 上时，零门控初始化 max_logit_diff == 0.0."""
        adapter = SpireV2AdvisorAdapter(advisor_repo_dir=ADVISOR_DIR)
        v, c = adapter.vocab, adapter.catalog
        tok = Tokenizer(v, TokenizerConfig(forecast=False, calc=False))
        cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=256, d_id=32, d_cond=32, d_static=64, value_bins=51)
        vanilla = SpireNet(tok.layout, cfg, c).eval()
        enhanced = EnhancedSpireNetV2(copy.deepcopy(vanilla)).eval()

        fb = _pack_obs_frame(
            vocab_hash=v.hash, catalog_hash=c.hash, episode_id=1, step_id=0,
            kind=int(S.Kind.COMBAT), in_combat=True, floor=10,
            seats=[(0, v.id("character", "DEFECT"), 5)],
            creatures=[(0, 1, 50, 0), (-1, v.id("monster", "AXEBOT"), 100, 0)],
            cards=[(int(S.Zone.HAND), 0, 1, v.id("card", "TESLA_COIL"), 1)],
            relics=[(0, 0, v.id("relic", "ICE_CREAM"), 0)],
            actions=[(int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS)), (int(S.Verb.END_TURN), 0, 0)],
        )
        batch = tok.collate([tok.encode(parse_frame(fb))])
        with torch.no_grad():
            o_van = vanilla(batch)
            hm, hc = enhanced.init_memories(1)
            o_enh, _, _, _ = enhanced.forward_enhanced(batch, torch.zeros(1, 36), torch.zeros(1, 8), hm, hc)
            valid = batch["act_mask"]
            diff = (o_van["logits"][valid] - o_enh["logits"][valid]).abs().max().item()
            vdiff = (o_van["value"] - o_enh["value"]).abs().max().item()
        self.assertEqual(diff, 0.0)
        self.assertEqual(vdiff, 0.0)
    def test_real_obs_frame_through_v2_three_tier_adapter(self) -> None:
        adapter = SpireV2AdvisorAdapter(
            advisor_repo_dir=ADVISOR_DIR,
            anchor_ckpt_path=V2_BUILD_DIR / "defect_anchors_v2.pt",
            combat_ckpt_path=V2_BUILD_DIR / "defect_temporal_ppo_v2.pt",
        )
        v = adapter.vocab
        c = adapter.catalog

        # 构造一帧真实的《杀戮尖塔 2》故障机器人战斗二进制 OBS Frame（带冰淇淋 + 电圈 + 风暴 + 扩容）
        frame_bytes = _pack_obs_frame(
            vocab_hash=v.hash,
            catalog_hash=c.hash,
            episode_id=1,
            step_id=0,
            kind=int(S.Kind.COMBAT),
            in_combat=True,
            floor=14,
            seats=[(0, v.id("character", "DEFECT"), 5)],
            creatures=[(0, 1, 46, 0), (-1, v.id("monster", "AXEBOT"), 120, 0)],
            cards=[
                (int(S.Zone.HAND), 0, 1, v.id("card", "TESLA_COIL"), 1),
                (int(S.Zone.HAND), 1, 1, v.id("card", "TEMPEST"), 1),
                (int(S.Zone.HAND), 2, 1, v.id("card", "CAPACITOR"), 1),
            ],
            relics=[(0, 0, v.id("relic", "ICE_CREAM"), 0)],
            actions=[
                (int(S.Verb.PLAY_CARD), 0, int(S.Table.CARDS)),
                (int(S.Verb.PLAY_CARD), 1, int(S.Table.CARDS)),
                (int(S.Verb.PLAY_CARD), 2, int(S.Table.CARDS)),
                (int(S.Verb.END_TURN), 0, 0),
            ],
        )

        res = adapter.infer_from_obs_bytes(frame_bytes)
        self.assertEqual(res["floor"], 14)
        self.assertEqual(len(res["action_probs"]), 4)
        self.assertAlmostEqual(sum(res["action_probs"]), 1.0, places=3)
        self.assertIn("boss_big_hit_warning_prob", res["future_prediction"])
        print("\n✅ SpireV2AdvisorAdapter 真实二进制协议推理输出:\n", res)


if __name__ == "__main__":
    unittest.main()
