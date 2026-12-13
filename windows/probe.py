"""Windows CPU integration probe for an explicitly chosen, trusted SpireNet export."""
import argparse
import math
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading

ADVISOR = Path(__file__).resolve().parents[1] / "learning/github_projects/spire-advisor"
sys.path.insert(0, str(ADVISOR / "server"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from advisor_server import AdvisorTCPServer
from infer import AdvisorEngine
from protocol import AdvisorClient
from spire import schema as S
from tests.test_server import _pack_obs_frame


def make_frame(hello, cid, count, seat, **extra):
    flags = S.ResetFlag(hello["reset_flags"])
    raw = bytearray(_pack_obs_frame(
        vocab_hash=hello["vocab_hash"], catalog_hash=hello["catalog_hash"],
        seats=[(i, cid, 0) for i in range(count)],
        episode_id=count, step_id=1, map_nodes=int(bool(flags & S.ResetFlag.MAP_IN_COMBAT)),
        include_forecast=bool(flags & S.ResetFlag.FORECAST),
        include_calc=bool(flags & S.ResetFlag.CALC),
        include_struct_ref=bool(flags & S.ResetFlag.STRUCTURED_REFS),
        include_public_v2=bool(flags & S.ResetFlag.PUBLIC_INPUTS_V2),
        include_calc5=bool(flags & S.ResetFlag.CALC5_TRUTH),
        include_calc6=bool(flags & S.ResetFlag.CALC6_TRUTH),
        **extra,
    ))
    if count > 1:
        for column, value in ((S.G.VIEW_MODE, S.ViewMode.SEAT), (S.G.VIEW_SEAT, seat),
                              (S.G.ACTING_SEAT, seat)):
            struct.pack_into("<i", raw, S.GLOBAL_OFFSET + int(column) * 4, int(value))
    return raw


def check(engine, ckpt):
    # Use the existing binary protocol, including its hello/reset flag handshake.
    # The repeated character deliberately isolates seat routing from model quality.
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        worker = threading.Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        worker.start()
        try:
            with AdvisorClient(*server.server_address, timeout=60.0) as client:
                hello = client.hello()
                if not hello.get("ok") or hello["model_file"] != ckpt.name or hello["device"] != "cpu":
                    raise RuntimeError("Unexpected model or device")
                character = hello["model_character"]
                cid = engine.model.vocab["character"].index[character]
                print(f"HELLO_OK {ckpt.name} {character} device=cpu flags={hello['reset_flags']}")
                for n, seat in ((1, 0), (2, 0), (2, 1)):
                    req = {"op": "infer", "id": n + seat, "game": f"probe-{n}",
                           "reset_flags": hello["reset_flags"], "prev_action": -1}
                    if n > 1:
                        req["seat"] = seat
                    result = client.call(req, make_frame(hello, cid, n, seat))
                    if not result.get("ok"):
                        raise RuntimeError(result.get("error", "No inference result"))
                    if (result.get("character_mismatch") or result["model_file"] != ckpt.name
                            or result["id"] != req["id"] or result.get("seat") != req.get("seat")
                            or result.get("model_character") != character):
                        raise RuntimeError("Unexpected model, seat or response ID")
                    probs = [action["prob"] for action in result["actions"]]
                    if (len(probs) != 2 or not all(0 <= p <= 1 for p in probs)
                            or not math.isclose(sum(probs), 1.0, abs_tol=1e-4)):
                        raise RuntimeError("Invalid action distribution")
                    print(f"INFER_OK players={n} seat={seat} actions={len(probs)}")
                if not {"probe-2:s0", "probe-2:s1"}.issubset(engine.games):
                    raise RuntimeError("Missing independent seat state")
        finally:
            server.shutdown()
            worker.join(timeout=5)
    print("CPU_PROBE_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    checkpoint = parser.parse_args().checkpoint.resolve(strict=True)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["SPIREMATE_DATA_DIR"] = tmp
        check(AdvisorEngine(checkpoint, device="cpu", vocab_dir=ADVISOR / "vocab",
                            models_dir=Path(tmp), allow_auto_switch=False), checkpoint)
