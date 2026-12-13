"""Cross-character TCP checks for the selected exports, no game or GPU required."""
import gc
import math
import os
import struct
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

from h100 import AutoProfile, CHAR_TO_IDX, S, load_profile
from advisor_server import AdvisorTCPServer
from probe import make_frame
from protocol import AdvisorClient
from spire.proto import parse_frame


def observation(hello, vocab, party, seat, step=1):
    ids = [vocab.id("character", name) for name in party]
    creatures = [(i, 1, 40, 0) for i in range(len(ids))] + [(-1, 1, 12, 0)]
    raw = make_frame(hello, ids[seat], len(ids), seat, creatures=creatures)
    struct.pack_into("<i", raw, 4 * S.H.STEP_ID, step)
    fr = parse_frame(raw)
    def table(t):
        return np.ndarray(fr.table(t).shape, dtype="<i4", buffer=raw, offset=4 * fr.offsets[t])
    seats = table(S.Table.SEATS)
    seats[:, S.SeatCol.CHARACTER_ID] = ids
    seats[:, S.SeatCol.ALIVE] = 1
    seats[:, S.SeatCol.HP] = 40
    seats[:, S.SeatCol.MAX_HP] = 60
    seats[:, S.SeatCol.CREATURE_ROW] = np.arange(len(ids))
    actions = table(S.Table.ACTIONS)
    actions[:, S.ActionCol.SEAT] = seat
    if len(ids) > 1 and step == 1:
        actions[0, S.ActionCol.TGT_ROW] = (seat + 1) % len(ids)
    return raw


def check_auto(root):
    engine = AutoProfile(root)
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            with AdvisorClient(*server.server_address, timeout=60) as client:
                h = client.hello()
                assert h["h100_profile"] == "auto" and h["coop_router_available"]
                assert not client.call({"op": "select_model", "model": "other.pt"})["ok"]
                for i, party in enumerate([["SILENT"], ["REGENT", "SILENT"],
                                           ["DEFECT", "IRONCLAD", "SILENT", "REGENT"], ["DEFECT"]]):
                    seat = len(party) - 1
                    req = dict(op="infer", game="switch", seat=seat, id=i, reset_flags=h["reset_flags"])
                    raw = observation(h, engine.model.vocab, party, seat)
                    result = client.call(req, raw)
                    assert result["ok"], result
                    assert result["model_character"] == party[seat]
                    assert result["h100_profile"] == ("solo" if not seat else "coop")
                    assert ("coop_router" in result) == bool(seat)
                    assert ("distilled" in result["model_file"]) == (seat == 0)
                    if seat:
                        bad = client.call(dict(req, game="wrong-seat", seat=0), raw)
                        assert not bad["ok"] and "consistent seat" in bad["error"]
                    assert client.call({"op": "reset", "game": "switch"})["cleared"]
                print("AUTO_OK 1P -> 2P -> 4P -> 1P")
        finally:
            server.shutdown()
            worker.join(5)


def check_profile(root, profile):
    engine = load_profile(root, profile)
    chars = list(CHAR_TO_IDX)
    coop = profile == "coop"
    teams = ([chars[:2], chars[2:], chars[:4], [chars[4], chars[4]]]
             if coop else [[c] for c in chars])
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.05,), daemon=True)
        worker.start()
        try:
            with AdvisorClient(*server.server_address, timeout=60) as client:
                h = client.hello()
                assert h["ok"] and h["coop_router_available"] == coop
                assert set(h["available_character_models"]) == set(chars)
                assert len(h["available_models"]) == 5
                spans = []
                for team_id, party in enumerate(teams):
                    game = f"probe-{team_id}"
                    for seat, ch in enumerate(party):
                        req = dict(op="infer", game=game, seat=seat, id=1,
                                   reset_flags=h["reset_flags"], prev_action=-1)
                        raw = observation(h, engine.model.vocab, party, seat)
                        result = client.call(req, raw)
                        assert result["ok"], result
                        assert result["model_character"] == ch == result["frame_character"]
                        assert not result["character_mismatch"] and result["seat"] == seat
                        probs = [a["prob"] for a in result["actions"]]
                        assert len(probs) == 2 and all(0 <= p <= 1 for p in probs)
                        assert math.isclose(sum(probs), 1, abs_tol=1e-4)
                        assert ("coop_router" in result) == coop
                        if coop:
                            spans.append(result["coop_router"]["delta_span"])
                            assert result["coop_router"]["seat"] == seat
                            state = engine.games[f"{game}:s{seat}"]
                            before = state.coop_state
                            assert before is not None
                            duplicate = client.call(dict(req, id=2), raw)
                            assert duplicate["id"] == 2 and duplicate["actions"] == result["actions"]
                            next_raw = observation(h, engine.model.vocab, party, seat, 2)
                            assert client.call(dict(req, id=3, peek=True), next_raw)["ok"]
                            assert state.coop_state is before
                            step = client.call(dict(req, id=4, prev_action=result["actions"][0]["row"],
                                                    prev_step_id=1), next_raw)
                            assert step["ok"] and state.coop_state is not before, step
                            # The trained gate preserves ordinary, non-cooperative combat moves.
                            assert step["coop_router"]["delta_span"] == 0.0
                    print(f"{profile} OK {len(party)}P {'/'.join(party)}", flush=True)
                    engine.reset_game(game)
                    assert not engine.games
                if coop:
                    assert min(spans) > 0 and all(map(math.isfinite, spans))
                    print(f"COOP_ROUTER_OK actions changed in {len(spans)} seats, span={min(spans):.6f}..{max(spans):.6f}")
        finally:
            server.shutdown()
            worker.join(5)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["SPIREMATE_DATA_DIR"] = tmp
        for profile in sys.argv[2:] or ("solo", "coop", "auto"):
            if profile == "auto":
                check_auto(Path(sys.argv[1]))
            else:
                check_profile(Path(sys.argv[1]), profile)
            gc.collect()
    print("H100_PROBE_OK")
