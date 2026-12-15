"""Assemble the external CPU service without secrets, game binaries or models."""
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
AD = "learning/github_projects/spire-advisor"
SERVER = AD + "/server"
paths = [
    "windows/h100.py", "windows/h100.sha256", "windows/probe.py", "windows/probe_h100.py",
    "training_project/coop_trainer/coop_router_moe.py",
    "training_project/v2_trainer/v23_macro_shaped_adapter.py",
    *[SERVER + "/spiremate/examples/" + name + ".json" for name in ("aili", "feixia", "qingyou", "yuebai")],
    "workshop/service.py", "workshop/start.py", "workshop/TEST-0.2.5.md", AD + "/LICENSE",
    *[AD + "/vocab/" + name + ".json" for name in
      ("vocab", "catalog", "removal-ratings", "fair-localization-eng")],
    *[SERVER + "/" + name + ".py" for name in
      ("advisor_server", "companion_server", "infer", "protocol", "ux_guard", "v2_overlay", "tests/test_server")],
]
paths += subprocess.check_output(
    ["git", "ls-files", "--", SERVER + "/spire/*.py", SERVER + "/spiremate/*.py"],
    cwd=ROOT, text=True).splitlines()
if len(paths) < 60:
    raise RuntimeError("Missing tracked SpireNet source files")
with ZipFile(sys.argv[1], "w", ZIP_DEFLATED) as out:
    for rel in paths:
        out.write(ROOT / rel, "SpireMate/" + rel)
    for name in ("Start.cmd", "Start.command", "README.md"):
        out.write(ROOT / "workshop" / name, "SpireMate/" + name)
    out.writestr("SpireMate/" + SERVER + "/tests/__init__.py", "")
print("Packaged", len(paths) + 4, "files")
