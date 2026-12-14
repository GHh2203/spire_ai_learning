"""Loopback-only chat endpoint. Uses the existing protocol without loading an RL model."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping

from advisor_server import AdvisorTCPServer
from infer import AdvisorEngine


class CompanionOnlyEngine(AdvisorEngine):
    def __init__(self, data_dir: Path) -> None:
        self._init_spiremate(data_dir)
        from spiremate.profiles import PrivateProfiles
        self.profiles = PrivateProfiles(self.spiremate_companion, data_dir)

    def handle_request(self, header: Mapping[str, Any], frame_bytes: bytes) -> dict[str, Any]:
        op = header.get("op")
        if op=="spmt_list_cards" and header.get("names_only") is True and header.get("include_greeting") is True:
            ai = self.spiremate_companion
            with ai._lock:
                cards = ai.library.identities()
                for row in cards:
                    line = " ".join(ai.library.get(row["card_id"]).first_mes.split())
                    row["greeting"] = line if len(line)<=60 else line[:59]+"…"
            return {"op": op, "id": header.get("id"), "ok": True, "cards": cards}
        if op in ("spmt_profile", "spmt_memory", "spmt_import_card"):
            try:
                payload = self.profiles.dispatch(header, frame_bytes)
                return {"op": op, "id": header.get("id"), "ok": True, **payload}
            except (KeyError, ValueError, OSError, TypeError, AttributeError, RecursionError):
                return {"op": op, "id": header.get("id"), "ok": False, "error": "invalid_profile"}
        if op not in ("spmt_private_chat", "spmt_list_cards", "spmt_status", "spmt_stt",
                      "spmt_config"):
            return {"ok": False, "id": header.get("id"), "error": "companion_only"}
        return self._handle_spiremate_op(op, header, frame_bytes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=47813)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    engine = CompanionOnlyEngine(args.data_dir)
    if not engine.spiremate_companion.config_path.exists():
        engine.spiremate_companion.update_config({})
    with AdvisorTCPServer(("127.0.0.1", args.port), engine) as srv:
        print(f"SpireMate chat on 127.0.0.1:{srv.server_address[1]} | {args.data_dir}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
