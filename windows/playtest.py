"""Real v0.115.0 game logic -> seat OBS -> Windows TCP -> legal action -> terminal."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import threading
import time
import traceback

import numpy as np
from h100 import AutoProfile, AdvisorTCPServer, S
from protocol import AdvisorClient
from spire.proto import (ResetCmd, encode_reset, encode_step, encode_quit,
                         parse_frame, read_message, write_message)

PARTIES = {
    "solo_defect": ["DEFECT"],
    "duo": ["DEFECT", "IRONCLAD"],
    "quartet": ["SILENT", "IRONCLAD", "NECROBINDER", "REGENT"],
    "trio": ["REGENT", "SILENT", "DEFECT"],
    "solo_ironclad": ["IRONCLAD"],
    "solo_silent": ["SILENT"],
    "solo_regent": ["REGENT"],
    "solo_necrobinder": ["NECROBINDER"],
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def episode(host, client, engine, case, seed, report, limit):
    party = PARTIES[case]
    n = len(party)
    hello = client.hello()
    flags = hello["reset_flags"]
    ids = tuple(engine.model.vocab.id("character", c) for c in party)
    cmd = encode_reset(ResetCmd(characters=ids, ascension=10, seed=seed,
                                flags=flags | (64 if n > 1 else 0), max_decisions=12000))
    prev = {}
    seats = [0] * n
    cards = [0] * n
    kinds = collections.Counter()
    latencies = []
    models = {}
    step = -1
    floor = -1
    changed = 0
    last_floor_time = start = time.monotonic()
    report.update(case=case, party=party, seed=seed, ascension=10, decisions=seats,
                  cards=cards, kinds=kinds, models=models)
    while True:
        write_message(host.stdin, cmd)
        raw = read_message(host.stdout)
        require(raw is not None, "host closed")
        f = parse_frame(raw)
        require(f.msg_type != S.MsgType.ERROR, f"host error {f.gvals[0]}")
        if f.gvals[S.G.TOTAL_FLOOR] > floor:
            floor = f.gvals[S.G.TOTAL_FLOOR]
            last_floor_time = time.monotonic()
        report.update(floor=floor, step=f.step_id, router_adjustments=changed)
        if f.is_terminal or (limit and len(latencies) >= limit):
            outcome = S.TerminalReason(f.gvals[S.G.TERMINAL_REASON]).name if f.is_terminal else "PARTIAL"
            report.update(outcome=outcome, seconds=round(time.monotonic()-start, 2),
                          p95_ms=round(float(np.percentile(latencies[10:] or latencies or [0], 95)), 2),
                          max_ms=round(max(latencies or [0]), 2))
            require(outcome in ("WIN", "DEATH", "PARTIAL"), f"unexpected terminal {outcome}, abort={f.gvals[S.G.ABORT_REASON]}")
            require(all(cards) and floor >= 3, "did not exercise every seat in combat and progress")
            return
        require(time.monotonic() - last_floor_time < 100, "floor stalled")
        require(f.step_id > step, "stale OBS")
        step = f.step_id
        seat = int(f.gvals[S.G.VIEW_SEAT]) if n > 1 else 0
        require(f.n_seats == n and 0 <= seat < n, "wrong seat count or view")
        kinds[S.Kind(f.kind).name] += 1
        action, last_step = prev.get(seat, (-1, None))
        t = time.perf_counter()
        res = client.call(dict(op="infer", game=case, id=step, seat=seat, prev_action=action,
                               prev_step_id=last_step, reset_flags=flags, peek=False), raw)
        latencies.append((time.perf_counter()-t)*1000)
        if not res.get("ok"):
            raise RuntimeError(res.get("error", "inference error"))
        require(res["id"] == step and res["seat"] == seat and not res["character_mismatch"]
                and party[seat] == res["model_character"] == res["frame_character"], "routing mismatch")
        require(res["h100_profile"] == ("solo" if n == 1 else "coop")
                and ("coop_router" in res) == (n > 1), "wrong profile")
        models[seat] = res["model_file"]
        require(not res["trackers_reset"], "unexpected history reset")
        if n > 1 and res["coop_router"]["delta_span"] > 0:
            changed += 1
        actions = res["actions"]
        require(len(actions) == f.n_actions and {a["row"] for a in actions} == set(range(f.n_actions)),
                "action rows do not match host")
        require(all(0 <= a["prob"] <= 1 for a in actions)
                and math.isclose(sum(a["prob"] for a in actions), 1, abs_tol=1e-4), "invalid distribution")
        require(not actions[0]["banned"], "banned recommendation")
        row = actions[0]["row"]
        require(f.actions[row, S.ActionCol.SEAT] == seat, "foreign action")
        seats[seat] += 1
        if f.actions[row, S.ActionCol.VERB] == S.Verb.PLAY_CARD:
            cards[seat] += 1
        prev[seat] = row, step
        cmd = encode_step(step, row)
        if sum(seats) % 300 == 0:
            print(case, step, "floor", floor, "elapsed", round(time.monotonic()-start, 1), flush=True)


def host_stats(qa, case, run):
    text = (qa / (case + ".host.log")).read_text(encoding="utf8", errors="replace")
    lines = [s for s in text.splitlines() if "[obs] serve done:" in s]
    require(len(lines) == 1 and "exit 0, 1 episodes" in lines[0], f"{case}: bad exit")
    line = lines[0]
    require("hash 0xCD900ADD, catalog hash 0x40C9ACB6" in text, f"{case}: wrong game data")
    counts = {}
    for name in ("win", "loss", "truncated", "aborted", "abandoned", "decisions", "errors"):
        match = re.search(r"(\d+) " + name + r"\b", line)
        require(match, f"{case}: missing {name}")
        counts[name] = int(match[1])
    for name in ("order violations", "choice order", "unmapped refs", "overflows", "UNK lookups"):
        match = re.search(name + r" (\d+)", line)
        require(match, f"{case}: missing {name}")
        counts[name] = int(match[1])
    expected = dict(win=int(run["outcome"] == "WIN"), loss=int(run["outcome"] == "DEATH"),
                    decisions=sum(run["decisions"]))
    for name, actual in counts.items():
        require(actual == expected.get(name, 0), f"{case}: unexpected {name}={actual}")
    return counts


def summarize(qa, cases):
    runs = []
    for case in cases:
        r = json.loads((qa / (case + ".json")).read_bytes())
        require(r["passed"] and r["outcome"] in ("WIN", "DEATH") and r["p95_ms"] <= 250
                and r["case"] == case and r["party"] == PARTIES[case] and r["ascension"] == 10
                and r["seed"] == 41001 + list(PARTIES).index(case)
                and r["step"] == sum(r["decisions"]) == sum(r["kinds"].values())
                and r["floor"] >= 3 and all(r["cards"])
                and (r["router_adjustments"] > 0) == (len(r["party"]) > 1), f"{case}: failed gate")
        r["host"] = host_stats(qa, case, r)
        runs.append(r)
    summary = dict(episodes=len(runs), wins=sum(r["outcome"] == "WIN" for r in runs),
                   decisions=sum(sum(r["decisions"]) for r in runs),
                   cards=sum(sum(r["cards"]) for r in runs),
                   slowest_p95_ms=max(r["p95_ms"] for r in runs),
                   max_ms=max(r["max_ms"] for r in runs))
    result = dict(game=json.loads((qa / "game/release_info.json").read_bytes())["version"],
                  sts2_sha256=hashlib.sha256((qa / "game/sts2.dll").read_bytes()).hexdigest(),
                  vocab_hash="0xCD900ADD", catalog_hash="0x40C9ACB6",
                  summary=summary, episodes=runs)
    (qa / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("PLAYTEST_OK", json.dumps(summary))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lab", type=Path)
    parser.add_argument("--cases", nargs="+", choices=list(PARTIES), default=list(PARTIES))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    lab = args.lab.resolve()
    qa = Path(os.environ.get("SPIREMATE_QA", lab / "qa"))
    if args.report_only:
        summarize(qa, args.cases)
        return
    os.environ["SPIREMATE_DATA_DIR"] = str(qa / "test-data")
    engine = AutoProfile(lab / "models")
    exe = qa / "seat-host/out/bin/SpireHost/release/SpireHost.dll"
    failed = []
    with AdvisorTCPServer(("127.0.0.1", 0), engine) as server:
        threading.Thread(target=server.serve_forever, args=(.05,), daemon=True).start()
        try:
            for case in args.cases:
                report = {"outcome": "ERROR"}
                seed = 41001 + list(PARTIES).index(case)
                print("START", case, "seed", seed, flush=True)
                with (qa / (case + ".host.log")).open("w") as err, AdvisorClient(*server.server_address, timeout=30) as client:
                    proc = subprocess.Popen([lab / "dotnet/dotnet.exe", exe, "--serve", "--game-dir",
                        qa / "game", "--vocab-dir", qa / "vocab"], cwd=qa, stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE, stderr=err, creationflags=subprocess.CREATE_NO_WINDOW)
                    watchdog = threading.Timer(600, proc.kill)
                    watchdog.start()
                    try:
                        episode(proc, client, engine, case, seed, report, 0)
                        write_message(proc.stdin, encode_quit())
                        require(proc.wait(timeout=12) == 0, "bad host exit")
                        report["passed"] = report["outcome"] in ("WIN", "DEATH") and report["p95_ms"] <= 250
                    except Exception as exc:
                        report.update(passed=False, error=str(exc))
                        traceback.print_exc()
                    finally:
                        watchdog.cancel()
                        if proc.poll() is None:
                            proc.kill()
                            proc.wait()
                        client.reset(case)
                        proc.stdin.close()
                        proc.stdout.close()
                if not report["passed"]:
                    failed.append(case)
                (qa / (case + ".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
                print("END", json.dumps(report), flush=True)
        finally:
            server.shutdown()
    if failed:
        raise SystemExit(f"Not passed: {failed}")
    summarize(qa, args.cases)


if __name__ == "__main__":
    main()
