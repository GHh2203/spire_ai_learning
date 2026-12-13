"""Drive the staged C# AdvisorClient through the actual H100 TCP handshake and seat queues."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

from h100 import AutoProfile, AdvisorTCPServer
from probe_h100 import observation
from playtest import require, PARTIES, episode


class DllClient:
    def __init__(self, lab, qa, port):
        self.proc = subprocess.Popen(
            [lab / "dotnet/dotnet.exe", qa / "bridge/bin/Bridge/release/Bridge.dll", str(port)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8",
            creationflags=subprocess.CREATE_NO_WINDOW)
        self.greeting = json.loads(self.proc.stdout.readline())
        require(self.greeting.get("h100_profile") == "auto", "missing handshake")

    def hello(self):
        return self.greeting

    def batch(self, pairs):
        encoded = [dict(header=h, frame=base64.b64encode(frame).decode("ascii")) for h, frame in pairs]
        self.proc.stdin.write(json.dumps(dict(requests=encoded)) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def call(self, header, raw):
        return self.batch([(header, raw)])[str(header["seat"])]

    def close(self):
        self.proc.stdin.close()
        require(self.proc.wait(timeout=10) == 0, "bridge exit")


def main(lab):
    qa = Path(os.environ.get("SPIREMATE_QA", lab / "qa"))
    os.environ["SPIREMATE_DATA_DIR"] = str(qa / "bridge-data")
    candidate = Path(os.environ.get("SPIREMATE_WORKSHOP_DLL", lab / "output/SpireAdvisor/SpireAdvisor.dll"))
    dll = candidate.name
    sha = hashlib.sha256(candidate.read_bytes()).hexdigest()
    require(sha == hashlib.sha256((qa / "bridge/bin/Bridge/release" / dll).read_bytes()).hexdigest(),
            "staged DLL changed, rebuild Bridge first")
    engine = AutoProfile(lab / "models")
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        threading.Thread(target=server.serve_forever, args=(.05,), daemon=True).start()
        client = DllClient(lab, qa, server.server_address[1])
        try:
            party = PARTIES["quartet"]
            for step in range(1, 7):
                pairs = []
                for seat in range(4):
                    h = dict(op="infer", game="parallel", id=100*step+seat, seat=seat, peek=True,
                             reset_flags=client.hello()["reset_flags"])
                    pairs.append((h, observation(client.hello(), engine.model.vocab, party, seat, step)))
                replies = client.batch(pairs)
                for seat, name in enumerate(party):
                    r = replies[str(seat)]
                    require(r["ok"] and r["id"] == 100*step+seat and r["model_character"] == name,
                            f"wrong reply at {step}/{seat}")
            print("DLL_QUEUE_OK 24 requests, four seats")
            host_dll = qa / "seat-host/out/bin/SpireHost/release/SpireHost.dll"
            report = dict(dll_sha256=sha, queued_requests=24)
            with (qa / "bridge.host.log").open("w") as err:
                proc = subprocess.Popen([lab / "dotnet/dotnet.exe", host_dll, "--serve", "--game-dir",
                    qa / "game", "--vocab-dir", qa / "vocab"], cwd=qa, stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
                try:
                    episode(proc, client, engine, "quartet", 41103, report, 140)
                    from spire.proto import encode_quit, write_message
                    write_message(proc.stdin, encode_quit())
                    require(proc.wait(timeout=10) == 0, "bad host exit")
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            require(sum(report["decisions"]) == 140, "short trace")
            print("DLL_GAME_OK", json.dumps(report))
            (qa / "bridge-result.json").write_text(json.dumps(report, indent=2), encoding="utf8")
        finally:
            client.close()
            server.shutdown()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
