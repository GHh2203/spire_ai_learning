import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from advisor_server import AdvisorTCPServer
from companion_server import CompanionOnlyEngine
from protocol import AdvisorClient

ECHO = "builtin_echo_defect"
KAHN = "builtin_kahn_ironclad"


@pytest.fixture
def chat(tmp_path):
    engine = CompanionOnlyEngine(tmp_path)
    mate = engine.spiremate_companion
    prompts = []
    mate.update_config({"api_key": "local-test-only"})
    mate.library.save_memory(ECHO, bond_summary="private_bond")
    def respond(cfg, messages):
        prompts.append("\n".join(m["content"] for m in messages))
        return "[2P] 好呀。\n[3P] 出发！"
    mate._transport = respond
    return engine, mate, prompts


def test_private_wire_without_checkpoint(chat):
    engine, mate, prompts = chat
    assert not hasattr(engine, "model")
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            with AdvisorClient(*server.server_address, timeout=3) as client:
                assert client.call({"op": "infer"})["error"] == "companion_only"
                req = dict(op="spmt_private_chat", id=2, game="room", card_id=ECHO, message="private_hi")
                res = client.call(req)
                assert res["ok"] and res["id"] == 2 and res["card_id"] == ECHO
                assert "private_bond" in prompts[-1]
                assert not mate.get_chat_history("room")
                assert client.call(dict(req, card_id="missing"))["error"] == "unknown_card"
        finally:
            server.shutdown()
            worker.join(3)


def test_history_and_memory_scopes(chat):
    _, mate, prompts = chat
    def send(game, card, message, memory=False):
        assert mate.private_chat(session=game, card_id=card, message=message,
                                 memory_enabled=memory)["ok"]
    send("room", ECHO, "private_hi", True)
    send("room", ECHO, "again")
    assert "private_hi" in prompts[-1] and "private_bond" not in prompts[-1]
    send("room", KAHN, "other_card")
    assert "private_hi" not in prompts[-1]
    send("elsewhere", ECHO, "other_room")
    assert "private_hi" not in prompts[-1]
    mate.reset_session_chat("room")
    send("room", ECHO, "new_run")
    assert "private_hi" not in prompts[-1]


@pytest.mark.parametrize("mode", ["single", "team"])
def test_targeted_and_team_prompts_are_public(chat, mode):
    _, mate, prompts = chat
    card = mate.library.get(ECHO)
    card.system_prompt = card.mes_example = "card_secret"
    mate.private_chat(session="room", card_id=ECHO, message="private_hi")
    assert "card_secret" in prompts[-1]
    bots = [dict(seat=1, card_id=ECHO, mode=3), dict(seat=2, card_id=KAHN, mode=3)]
    mate.chat(session="room", target_mode=mode, target_seat=1, bots=bots, user_message="team_hi")
    assert "card_secret" not in prompts[-1]
    assert len(prompts) == 2 and "team_hi" in prompts[-1]
    assert "private_hi" not in prompts[-1] and "private_bond" not in prompts[-1]
    mate.private_chat(session="room", card_id=ECHO, message="again")
    assert "team_hi" not in prompts[-1]


def test_no_llm_no_implicit_fallback(tmp_path):
    mate = CompanionOnlyEngine(tmp_path).spiremate_companion
    mate.update_config({"api_base_url": "https://example.invalid", "api_key": ""})
    res = mate.private_chat(session="room", card_id=ECHO, message="hello")
    assert res["error"] == "companion_not_configured"

def test_one_team_reply_and_explicit_target(chat):
    _, mate, _ = chat
    bots = [dict(seat=1, card_id=ECHO, mode=3), dict(seat=2, card_id=KAHN, mode=3)]
    for mode, expected in (("team", 1), ("single", 2)):
        res = mate.chat(session="room", target_mode=mode, target_seat=2, bots=bots,
                        user_message="hello", one_reply=True)
        assert [r["seat"] for r in res["replies"]] == [expected]


def test_loopback_model_receives_snapshot(tmp_path, monkeypatch):
    import json
    from http.server import BaseHTTPRequestHandler, HTTPServer
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    seen = []

    class Model(BaseHTTPRequestHandler):
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, data["messages"][-1]["content"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "收到！"}}]}).encode())

    engine = CompanionOnlyEngine(tmp_path)
    with HTTPServer(("127.0.0.1", 0), Model) as model, AdvisorTCPServer(("127.0.0.1", 0), engine) as srv:
        engine.spiremate_companion.update_config({
            "api_base_url": f"http://127.0.0.1:{model.server_port}/v1", "api_key": ""})
        for server in (model, srv):
            threading.Thread(target=server.serve_forever, args=(.05,), daemon=True).start()
        try:
            with AdvisorClient(*srv.server_address, timeout=5) as client:
                cards = client.call({"op": "spmt_list_cards", "names_only": True})["cards"]
                assert cards and all(set(c) == {"card_id", "name"} for c in cards)
                result = client.call(dict(op="spmt_private_chat", game="solo", card_id=ECHO,
                    message="我该怎么办？", team_snapshot={
                        "header": "第 3 层", "players": [{"seat": 0, "name": "玩家",
                            "hp_text": "HP 7/68", "hand_text": "防御(1费)"}],
                        "enemies": ["敌人意图攻击12"]}))
                assert result["ok"] and result["text"] == "收到！"
                path, prompt = seen[0]
                assert path == "/v1/chat/completions"
                for sample in ("第 3 层", "HP 7/68", "防御(1费)", "敌人意图攻击12", "我该怎么办"):
                    assert sample in prompt
        finally:
            srv.shutdown()
            model.shutdown()
