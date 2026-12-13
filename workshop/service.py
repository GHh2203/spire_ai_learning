"""Run the two loopback services separately from the game. No GPU required."""
import argparse
from contextlib import ExitStack
import hashlib
import os
import json
import re
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "windows"))
ADDRESS = "127.0.0.1"
ARCHIVE = "SpireMate-Models-0.1.0.zip"


def steam_models():
    """Find our subscribed Workshop item without embedding a private item ID."""
    roots = [Path.home() / "Library/Application Support/Steam", Path.home() / ".local/share/Steam"]
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
                roots.insert(0, Path(winreg.QueryValueEx(key, "SteamPath")[0]))
        except OSError:
            pass
    if os.environ.get("STEAM_PATH"):
        roots.insert(0, Path(os.environ["STEAM_PATH"]))
    libraries = list(roots)
    for root in roots:
        file = root / "steamapps/libraryfolders.vdf"
        if file.is_file():
            paths = re.findall(r'"path"\s+"([^"]+)"', file.read_text(encoding="utf8", errors="replace"))
            libraries.extend(Path(p.replace("\\\\", "\\")) for p in paths)
    for library in dict.fromkeys(libraries):
        folder = library / "steamapps/workshop/content/2868840"
        for manifest in folder.glob("*/SpireMate.json"):
            try:
                if json.loads(manifest.read_bytes()).get("id") == "SpireMate":
                    yield manifest.parent / "models"
            except (OSError, ValueError, AttributeError):
                continue


def locate_models(home):
    candidates = (*steam_models(), ROOT / "models", ROOT.parent / "models", ROOT.parent / ARCHIVE[:-4] / "models",
                  home / "0.1.0/models")
    for d in candidates:
        if all((d / row.split()[1]).is_file() for row in (ROOT / "windows/h100.sha256").read_text().splitlines()):
            print("Using models:", d, flush=True)
            return d
    archive = next((p for p in (ROOT / ARCHIVE, ROOT.parent / ARCHIVE) if p.is_file()), None)
    if not archive:
        raise FileNotFoundError(f"Place {ARCHIVE} beside {ROOT.name} or use --models PATH")
    # Read exactly the named weights. Check every byte before installing the set.
    manifest = (ROOT / "windows/h100.sha256").read_text().splitlines()
    dest = candidates[-1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp, zipfile.ZipFile(archive) as source:
        stage = Path(tmp) / "models"
        for row in manifest:
            digest, rel = row.split()
            entry = source.getinfo("models/" + rel)
            if entry.file_size > 160_000_000:
                raise ValueError(rel)
            target = stage / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as inp, target.open("xb") as out:
                shutil.copyfileobj(inp, out)
            with target.open("rb") as file:
                if hashlib.file_digest(file, "sha256").hexdigest() != digest:
                    raise ValueError("Invalid checkpoint " + rel)
        stage.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path)
    parser.add_argument("--home", type=Path, default=Path.home() / ".spiremate")
    parser.add_argument("--chat-only", action="store_true")
    parser.add_argument("--check", action="store_true", help="Use temporary data and check both local ports")
    args = parser.parse_args()
    if os.name != "nt":
        os.umask(0o077)
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with ExitStack() as stack:
        home = Path(stack.enter_context(tempfile.TemporaryDirectory())) if args.check else args.home.resolve()
        os.environ["SPIREMATE_DATA_DIR"] = str(home / "team")
        from h100 import AdvisorTCPServer, AutoProfile
        from companion_server import CompanionOnlyEngine
        private = CompanionOnlyEngine(home / "private")
        services = [(47813, private)]
        if not args.chat_only:
            battle = AutoProfile(args.models or locate_models(home))
            services.append((47810, battle))
        for port, engine in services:
            chat = (engine.solo if port == 47810 else engine).spiremate_companion
            if not chat.config_path.exists():
                chat.update_config({})
            server = stack.enter_context(AdvisorTCPServer((ADDRESS, port), engine))
            threading.Thread(target=server.serve_forever, args=(.1,), daemon=True).start()
            stack.callback(server.shutdown)
            print(f"Ready {ADDRESS}:{port}  {chat.config_path}", flush=True)
        if args.check:
            from protocol import AdvisorClient
            with AdvisorClient(ADDRESS, 47813) as client:
                if not client.call({"op": "spmt_status", "id": 1})["ok"]:
                    raise RuntimeError("Chat handshake failed")
            if not args.chat_only:
                from probe_h100 import observation
                with AdvisorClient(ADDRESS, 47810, timeout=60) as client:
                    hello = client.hello()
                    for i, party in enumerate([["DEFECT"], ["REGENT", "SILENT"],
                                                ["DEFECT", "IRONCLAD", "SILENT", "NECROBINDER"]]):
                        seat = len(party) - 1
                        raw = observation(hello, battle.model.vocab, party, seat)
                        res = client.call(dict(op="infer", game=f"qa{i}", id=i, seat=seat,
                                               reset_flags=hello["reset_flags"]), raw)
                        if not res["ok"] or res["model_character"] != party[seat] or res["seat"] != seat:
                            raise RuntimeError("Battle check failed")
                        print("CPU_OK", len(party), res["h100_profile"])
            print("SERVICE_CHECK_OK")
            return
        print("SpireMate running. Keep this window open. Ctrl+C to stop.", flush=True)
        stop = threading.Event()
        try:
            while not stop.wait(1):
                pass
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
