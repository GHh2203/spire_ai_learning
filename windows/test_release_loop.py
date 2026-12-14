"""Run the release Mod's Godot controls and both RPC clients on loopback."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from h100 import ADVISOR, AdvisorTCPServer, AutoProfile, ROOT
from companion_server import CompanionOnlyEngine


def check(lab, godot):
    qa = Path(os.environ.get("SPIREMATE_QA", lab / "qa"))
    with ExitStack() as stack:
        d = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        os.environ["SPIREMATE_DATA_DIR"] = str(d / "team")
        battle = AutoProfile(lab / "models")
        training = ADVISOR / "vocab"
        old, new = [json.loads((p / "vocab.json").read_bytes())["categories"] for p in (training, qa / "vocab")]
        for name, table in old.items():
            entries = table["entries"]
            if new[name]["entries"][:len(entries)] != entries:
                raise SystemExit(f"Changed training IDs in {name}")
        if not all(-846198051 in e.model.accepted_vocab_hashes for e in (battle.solo, battle.coop)):
            raise SystemExit("v0.115 OBS rejected by service")
        print("VOCAB_PREFIX_OK", sum(len(t["entries"]) for t in old.values()))
        private = CompanionOnlyEngine(d / "private")
        chat = private.spiremate_companion
        chat.update_config({"api_key": "test-only"})
        seen = []
        def respond(cfg, messages):
            seen.append(messages[-1]["content"])
            return "QA_REPLY"
        chat._transport = respond
        team = battle.solo.spiremate_companion
        prompts = []
        def public_reply(cfg, messages):
            prompts.append(str(messages))
            return "QA_TEAM_REPLY"
        team._transport = public_reply
        team.update_config({"api_key": "local-mock"})

        def serve(engine):
            server = stack.enter_context(AdvisorTCPServer(("127.0.0.1", 0), engine))
            threading.Thread(target=server.serve_forever, args=(.05,), daemon=True).start()
            stack.callback(server.shutdown)
            return str(server.server_address[1])
        env = dict(os.environ, SPIREMATE_QA=str(qa), SPIREMATE_TRAINING_VOCAB=str(training),
                   SPIREMATE_TEST_DLL=os.environ.get("SPIREMATE_WORKSHOP_DLL", str(lab / "output/SpireAdvisor/SpireAdvisor.dll")),
                   SPIREMATE_QA_BATTLE=serve(battle), SPIREMATE_QA_PRIVATE=serve(private))
        proc = subprocess.run([godot, "--headless", "--path", ROOT / "windows/preview", "--", "--release-loop"],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=55)
        log = proc.stdout.decode("utf8", errors="replace")
        (qa / "loop.log").write_text(log, encoding="utf8")
        if proc.returncode or "LOOP_PUBLIC_OK" not in log or log.count("PATCH_INSTALL_OK ") != 10 or "ERROR:" in log:
            print(log[:3600])
            raise SystemExit("Release Godot loop failed")
        if "LOOP_SETTINGS_OK" not in log or "LOOP_THREE_BOTS_OK" not in log or chat.config.model != "qa-local-private":
            raise SystemExit("private configuration or virtual roster failed")
        if len(seen) != 1 or "QA_PRIVATE" not in seen[0]:
            raise SystemExit("private message leakage or delivery failure")
        if len(prompts) != 1 or "QA_PUBLIC" not in prompts[0] or "QA_PRIVATE" in prompts[0] or "QA_REPLY" in prompts[0]:
            raise SystemExit("unexpected team chat prompt")
        print("PATCHES_OK 10 LOOP_CONNECTED_OK LOOP_PRIVATE_OK LOOP_PUBLIC_OK")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
