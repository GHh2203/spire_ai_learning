"""Unit & protocol integration tests for SpireMate (multi-seat RL + SillyTavern V2 + Battle Brief + Sequential Chat)."""
from __future__ import annotations

import base64
import json
import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

_SERVER_DIR = Path(__file__).resolve().parent.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

import spire.schema as S
from infer import AdvisorEngine
from spire.vocab import Vocab, make_synthetic_vocab
from spiremate import (
    BattleBriefBuilder,
    SpireMateCompanionEngine,
    TavernCardLibrary,
    parse_tavern_card_file,
)
from tests.test_server import _pack_obs_frame, _save_synthetic_ckpt


def _make_sillytavern_png(chara_json: dict) -> bytes:
    """Build a minimal valid 1x1 PNG containing a SillyTavern ``tEXt`` ``chara`` Base64 chunk."""
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I4s", len(data), ctype) + data + struct.pack(">I", crc)

    ihdr = chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    idat = chunk(b"IDAT", zlib.compress(b"\x00\x33\x66\x99"))
    b64 = base64.b64encode(json.dumps(chara_json, ensure_ascii=False).encode("utf-8"))
    text = chunk(b"tEXt", b"chara\x00" + b64)
    iend = chunk(b"IEND", b"")
    return sig + ihdr + text + idat + iend


class TestSpireMateServer(unittest.TestCase):
    def test_tavern_png_and_json_import_and_memory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lib = TavernCardLibrary(td)
            # 5 built-in starter cards available out of the box
            initial = lib.search(include_avatar=False)
            self.assertGreaterEqual(len(initial), 5)

            # Import a SillyTavern V2 PNG card with character_book lore
            png_bytes = _make_sillytavern_png({
                "spec": "chara_card_v2",
                "spec_version": "2.0",
                "data": {
                    "name": "芙莉莲",
                    "description": "活了上千年的精灵魔法使，喜欢收集奇奇怪怪的民间魔法和宝箱。",
                    "personality": "淡然、慢热、看见宝箱走不动道。",
                    "first_mes": "那个宝箱……里面只有1%的概率是宝箱怪吧？",
                    "tags": ["葬送的芙莉莲", "法师"],
                    "character_book": {
                        "entries": [
                            {"content": "看到宝箱房时总会忍不住想第一个冲过去开箱子。", "enabled": True}
                        ]
                    },
                },
            })
            png_path = Path(td) / "frieren.png"
            png_path.write_bytes(png_bytes)

            card = lib.import_card(png_path)
            self.assertEqual(card.name, "芙莉莲")
            self.assertTrue(card.avatar_png_b64)
            self.assertEqual(len(card.lorebook_entries), 1)

            # Search keyword filter
            hits = lib.search("精灵魔法使", include_avatar=False)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["name"], "芙莉莲")

            # Cross-run bond memory persistence & deterministic KV-cache prefix
            lib.save_memory(
                card.card_id,
                bond_summary="上把和房主在双Boss层靠冰川极限翻盘。",
                add_run=True,
                won_run=True,
                highlight="第49层丝血反杀",
            )
            mem = lib.load_memory(card.card_id)
            self.assertEqual(mem.runs_together, 1)
            self.assertEqual(mem.wins_together, 1)

            prefix1 = card.build_static_persona_prefix(
                inject_sts2_lore=True, cross_run_memory=mem.to_prompt_text()
            )
            prefix2 = card.build_static_persona_prefix(
                inject_sts2_lore=True, cross_run_memory=mem.to_prompt_text()
            )
            self.assertEqual(prefix1, prefix2)
            self.assertIn("杀戮尖塔2联机背景常识", prefix1)
            self.assertIn("丝血反杀", prefix1)

            lib.clear_memory(card.card_id)
            self.assertEqual(lib.load_memory(card.card_id).runs_together, 0)

    def test_zero_api_key_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            brief = BattleBriefBuilder()
            comp = SpireMateCompanionEngine(td, brief)
            self.assertFalse(comp.config.llm_enabled)

            out = comp.chat(
                session="run_nokey",
                target_mode="team",
                bots=[
                    {"seat": 1, "mode": 3, "card_id": "builtin_echo_defect"},
                    {"seat": 2, "mode": 1, "card_id": "builtin_kahn_ironclad"},  # mode 1 = silent!
                ],
                user_message="这步怎么走？",
                speaker_name="高寒",
                speaker_seat=0,
            )
            self.assertTrue(out["ok"])
            self.assertFalse(out["llm_used"])
            # Mode 1 silent bot stays silent; Mode 3 bot degrades cleanly to local signal
            self.assertEqual(len(out["replies"]), 1)
            self.assertEqual(out["replies"][0]["seat"], 1)
            self.assertTrue(out["replies"][0]["is_local_signal"])

    def test_targeted_single_and_team_sequential_one_sentence_chat_with_rl_brief(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            captured_calls: list[list[dict[str, str]]] = []

            def fake_llm(cfg, messages):
                captured_calls.append(messages)
                user_content = messages[-1]["content"]
                if "全队频道提问" in user_content:
                    return (
                        "[2P] 怪物下回合要重击36滴血，RL算出来打冰川胜率86%，先把盾架起来！这里如果再补第二句话应该被自动裁掉。\n"
                        "[3P] 难得赞同那台破机器一次，房主你可别贪输出暴毙了。多余的第二句也必须被裁掉！"
                    )
                return "笨蛋房主，怪物这回合要砸36点伤害！RL显示打[冰川+]胜率有86%，贪输出直接掉到三成啦！"

            brief = BattleBriefBuilder()
            comp = SpireMateCompanionEngine(td, brief, llm_transport=fake_llm)
            comp.update_config({"api_key": "sk-test-valid-key-123456", "model": "deepseek-chat"})
            self.assertTrue(comp.config.llm_enabled)

            team_snap = {
                "header": "第2幕 第28层 | 进阶10 | 精英战斗 第3回合",
                "players": [
                    {"seat": 0, "name": "高寒", "character": "铁甲战士", "hp_text": "HP 42/80", "hand_text": "重锤(2费), 防御(1费)"},
                    {"seat": 1, "name": "艾可", "character": "故障机器人", "hp_text": "HP 24/75 ⚡2/3", "hand_text": "冰川+(2费), 球状闪电(1费)"},
                    {"seat": 2, "name": "薇尔", "character": "静默猎手", "hp_text": "HP 50/70 ⚡1/3", "hand_text": "后空翻(1费)"},
                ],
                "enemies": ["地精首领(HP 95/140, 意图: 攻击 18x2)"],
            }

            # 1) Targeted 1-on-1 chat locked onto 2P (seat 1)
            r_single = comp.chat(
                session="run_coop",
                target_mode="single",
                target_seat=1,
                bots=[
                    {"seat": 2, "mode": 3, "card_id": "builtin_vale_silent"},
                    {"seat": 1, "mode": 3, "card_id": "builtin_echo_defect"},
                ],
                user_message="艾可，你手里有电球干嘛不打输出？",
                speaker_name="高寒",
                speaker_seat=0,
                client_team_snapshot=team_snap,
            )
            self.assertTrue(r_single["llm_used"])
            self.assertEqual(len(r_single["replies"]), 1)
            self.assertEqual(r_single["replies"][0]["seat"], 1)
            self.assertIn("86%", r_single["replies"][0]["text"])
            # Verify hand cards & enemy intent were injected into LLM prompt
            self.assertIn("地精首领", captured_calls[-1][-1]["content"])
            self.assertIn("冰川+(2费)", captured_calls[-1][-1]["content"])

            # 2) [全队] Team chat: bots passed out-of-order (seat 2, seat 1) MUST reply in seat order (1 -> 2, i.e. 2P -> 3P)
            # and each reply MUST be capped at 1 sentence!
            r_team = comp.chat(
                session="run_coop",
                target_mode="team",
                bots=[
                    {"seat": 2, "mode": 3, "card_id": "builtin_vale_silent"},
                    {"seat": 1, "mode": 3, "card_id": "builtin_echo_defect"},
                ],
                user_message="这回合大家觉得先防还是先集火？",
                speaker_name="高寒",
                speaker_seat=0,
                client_team_snapshot=team_snap,
            )
            self.assertTrue(r_team["llm_used"])
            self.assertEqual([x["seat"] for x in r_team["replies"]], [1, 2])
            for item in r_team["replies"]:
                self.assertNotIn("裁掉", item["text"])

    def test_multiseat_hot_model_cache_preserves_all_seat_trackers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            os_env_dir = d / "spmt_data"
            iron_p = d / "ironclad_v1.pt"
            sil_p = d / "silent_v1.pt"
            def_p = d / "defect_v1.pt"
            _save_synthetic_ckpt(iron_p, version=11)
            _save_synthetic_ckpt(sil_p, version=22)
            _save_synthetic_ckpt(def_p, version=33)

            vocab = Vocab(make_synthetic_vocab())
            iron_cid = vocab["character"].index["IRONCLAD"]
            sil_cid = vocab["character"].index["SILENT"]
            def_cid = vocab["character"].index["DEFECT"]

            engine = AdvisorEngine(
                iron_p,
                device="cpu",
                weights="ema",
                rules_mode="mask",
                models_dir=d,
                allow_auto_switch=True,
            )
            engine._init_spiremate(os_env_dir)
            vh = int(engine.model.vocab.hash)
            ch = int(engine.model.catalog.hash)

            def _set_frame_seat(fb: bytes, seat_idx: int) -> bytes:
                buf = bytearray(fb)
                struct.pack_into("<i", buf, S.GLOBAL_OFFSET + int(S.G.VIEW_MODE) * 4, int(S.ViewMode.SEAT))
                struct.pack_into("<i", buf, S.GLOBAL_OFFSET + int(S.G.VIEW_SEAT) * 4, seat_idx)
                struct.pack_into("<i", buf, S.GLOBAL_OFFSET + int(S.G.ACTING_SEAT) * 4, seat_idx)
                return bytes(buf)

            seats_3p = [(0, iron_cid, 0), (1, sil_cid, 0), (2, def_cid, 0)]
            f_s0 = _set_frame_seat(_pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=7, step_id=1, seats=seats_3p,
            ), 0)
            f_s1 = _set_frame_seat(_pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=7, step_id=2, seats=seats_3p,
            ), 1)
            f_s2 = _set_frame_seat(_pack_obs_frame(
                vocab_hash=vh, catalog_hash=ch, episode_id=7, step_id=3, seats=seats_3p,
            ), 2)

            r0 = engine.handle_request(
                {"op": "infer", "id": 1, "game": "mp_run", "seat": 0, "action_labels": ["打击", "防御"]},
                f_s0,
            )
            r1 = engine.handle_request(
                {"op": "infer", "id": 2, "game": "mp_run", "seat": 1, "action_labels": ["中和", "生存者"]},
                f_s1,
            )
            r2 = engine.handle_request(
                {"op": "infer", "id": 3, "game": "mp_run", "seat": 2, "action_labels": ["电击", "双发"]},
                f_s2,
            )
            self.assertTrue(r0["ok"] and r1["ok"] and r2["ok"])
            self.assertEqual(r0["model_file"], "ironclad_v1.pt")
            self.assertEqual(r1["model_file"], "silent_v1.pt")
            self.assertEqual(r2["model_file"], "defect_v1.pt")

            # CRITICAL: All 3 seats' independent trackers remain alive in engine.games simultaneously!
            self.assertIn("mp_run:s0", engine.games)
            self.assertIn("mp_run:s1", engine.games)
            self.assertIn("mp_run:s2", engine.games)
            self.assertEqual(len(engine._hot_models), 3)

            # And spmt_tactical_signal immediately knows each seat's localized Top-1 RL move!
            sig1 = engine.handle_request({"op": "spmt_tactical_signal", "id": 4, "game": "mp_run", "seat": 1}, b"")
            self.assertTrue(sig1["ok"])
            self.assertIn(sig1["best_action"], ("中和", "生存者"))

            # Resetting base game clears all seat trackers cleanly
            rst = engine.handle_request({"op": "reset", "game": "mp_run"}, b"")
            self.assertTrue(rst["cleared"])
            self.assertEqual(len(engine.games), 0)


if __name__ == "__main__":
    unittest.main()
