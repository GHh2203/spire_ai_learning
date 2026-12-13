"""Build a seat-view test variant of the host outside the source tree."""
from pathlib import Path
import os
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
lab = Path(sys.argv[1]).resolve()
qa = Path(os.environ.get("SPIREMATE_QA", lab / "qa"))
host = qa / "seat-host"
src = ROOT / "training_project/spirenet/host"
vocab = ROOT / "learning/github_projects/spire-advisor/vocab"
qa.mkdir(parents=True, exist_ok=True)
dotnet = lab / "dotnet/dotnet.exe"
with (qa / "game-build.log").open("wb") as log:
    subprocess.run([sys.executable, src / "tools/prepare_game_dir.py", sys.argv[2], "--out", qa / "game"],
                   stdout=log, check=True)
if json.loads((qa / "game/release_info.json").read_bytes())["version"] != "v0.115.0":
    raise RuntimeError("This QA profile requires v0.115.0")
(qa / "publicized").mkdir(exist_ok=True)
shutil.copyfile(Path(sys.argv[3]) / "sts2.publicized.dll", qa / "publicized/sts2.dll")
for path in [vocab / "vocab.json", vocab / "catalog.json"]:
    if not path.is_file():
        raise FileNotFoundError(path)
shutil.copytree(src, host, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("out", "obj", "bin", "game", "publicized", "dist"))
# The stock wire protocol only accepts TEAM reset for 2-4 players. Keep the
# original game and legal action order, but ask one seat at a time as the Mod does.
protocol = host / "SpireHost.Obs/Protocol/ProtocolServer.cs"
code = protocol.read_text(encoding="utf-8")
patches = [
    ("        _enc.EncodeDecision(decision, _episodeId, _stepId, autoSteps);", """
        var wire = decision;
        var indices = new System.Collections.Generic.List<int>();
        if (_nSeats > 1)
        {
            int actor = decision.ActingSeat;
            if (actor < 0 || !decision.Actions.Exists(a => a.Seat == actor))
            {
                // Deterministic rotation among seats still able to act.
                for (int k = 0; k < _nSeats; k++)
                {
                    actor = (_stepId + k) % _nSeats;
                    if (decision.Actions.Exists(a => a.Seat == actor)) break;
                }
            }
            wire = new Decision(decision.Kind, decision.Source, actor, decision.SubKind, decision.Context)
            {
                Episode = decision.Episode, Sequence = decision.Sequence, Nested = decision.Nested
            };
            for (int i = 0; i < decision.Actions.Count; i++)
                if (decision.Actions[i].Seat == actor)
                {
                    wire.Add(decision.Actions[i]);
                    indices.Add(i);
                }
            if (indices.Count == 0) throw new InvalidOperationException("No eligible seat");
            wire.SealForTest();
            for (int i = 0; i < indices.Count; i++)
                if (!wire.Actions[i].Equals(decision.Actions[indices[i]]))
                    throw new InvalidOperationException("Seat projection reordered legal actions");
            _enc.Options.ViewMode = 1;
            _enc.Options.ViewSeat = actor;
        }
        _enc.EncodeDecision(wire, _episodeId, _stepId, autoSteps);
        if (_nSeats > 1) { _enc.Options.ViewMode = 0; _enc.Options.ViewSeat = -1; }"""),
    ("int n = decision.Actions.Count;", "int n = wire.Actions.Count;"),
    ("return cmd.ActionIndex;", "return _nSeats > 1 ? indices[cmd.ActionIndex] : cmd.ActionIndex;")
]
for before, after in patches:
    if code.count(before) != 1:
        raise RuntimeError(f"Review changed host source: {before}")
    code = code.replace(before, after)
protocol.write_text(code, encoding="utf-8")
with (qa / "seat-build.log").open("w") as log:
    subprocess.run([dotnet, "build", host / "SpireHost/SpireHost.csproj",
                    "-c", "Release", "-nodeReuse:false", "-p:UseSharedCompilation=false",
                    f"-p:SpireGameDir={(qa/'game').as_posix()}/",
                    f"-p:SpirePublicizedDir={(qa/'publicized').as_posix()}/",
                    "-p:NuGetAudit=false", "-v:q"], stdout=log, stderr=subprocess.STDOUT, check=True)
print("SEAT_HOST_BUILD_OK")

exe = host / "out/bin/SpireHost/release/SpireHost.dll"
with (qa / "export.log").open("wb") as log:
    subprocess.run([dotnet, exe, "--export-vocab", qa / "vocab", "--merge", vocab / "vocab.json",
                    "--game-dir", qa / "game"], stdout=log, stderr=subprocess.STDOUT, check=True)
log_text = (qa / "export.log").read_text(encoding="utf8")
export = json.loads(log_text[log_text.index("{"):])
if (export["vocab_hash_hex"], export["catalog_hash_hex"], export["catalog_problems"]) != (
        "0xCD900ADD", "0x40C9ACB6", []):
    raise RuntimeError("Game and H100 vocabulary/catalog are incompatible, see export.log")
shutil.copyfile(qa / "game/fair-localization-eng.json", qa / "vocab/fair-localization-eng.json")
print("V115_VOCAB_OK")
