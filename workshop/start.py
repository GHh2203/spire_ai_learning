"""User-launched setup for the external SpireMate service."""
from pathlib import Path
import os
import platform
import subprocess
import sys
import venv

if sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
    raise SystemExit("Install 64-bit Python 3.12 first.")
if platform.system() == "Darwin" and platform.machine() != "arm64":
    raise SystemExit("Use native arm64 Python 3.12 on Apple Silicon. Intel Mac not verified.")
env = Path.home() / ".spiremate" / ("cpu-0.1.0-" + platform.machine())
python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
marker = env / "installed"
if not python.is_file() or not marker.is_file():
    venv.create(env, with_pip=True)
    pip = [str(python), "-m", "pip", "install", "--only-binary=:all:"]
    subprocess.run(pip + ["numpy>=1.26,<3"], check=True)
    package = ["torch>=2.6,<3"]
    if platform.system() in ("Windows", "Linux"):
        package = ["--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.14.1+cpu"]
    subprocess.run(pip + package, check=True)
    marker.touch()
try:
    raise SystemExit(subprocess.call([str(python), "-B", "-X", "utf8", str(Path(__file__).with_name("service.py")), *sys.argv[1:]]))
except KeyboardInterrupt:
    pass
