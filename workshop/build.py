"""Build a private Workshop workspace. Never uploads or replaces an item ID."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AD = ROOT / "learning/github_projects/spire-advisor"
MOD = AD / "mod"
LAB = ROOT.parent


def weight_files():
    files = {}
    for row in (ROOT / "windows/h100.sha256").read_text().splitlines():
        digest, rel = row.split()
        path = Path(rel)
        if len(path.parts) != 2 or path.parts[0] not in ("solo", "coop", "router") or path.suffix != ".pt":
            raise ValueError(rel)
        source = LAB / "models" / path
        with source.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError("Weight mismatch " + rel)
        files["models/" + rel] = source
    if len(files) != 11:
        raise ValueError("Expected 11 private model files")
    return files


def build(qa, image, out, client_only=False):
    if out == ROOT or ROOT in out.parents:
        raise ValueError("Place the private workspace outside the source repository")
    metadata = json.loads((HERE / "workshop.json").read_bytes())
    if metadata["visibility"] != "private":
        raise ValueError("Only private Workshop items are supported")
    if not image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") or image.stat().st_size >= 1_000_000:
        raise ValueError("Expected a PNG smaller than 1 MB")
    tables = qa / "vocab"
    catalog = json.loads((tables / "catalog.json").read_bytes())
    info = json.loads((tables / "vocab.json").read_bytes())
    if catalog["vocab_hash"] != -846198051 or info["sts2_sha256"] != "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0":
        raise ValueError("Rebuild the v0.115.0 data with Playtest first")
    # No unreviewed content or stale previews from earlier uploads.
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "content"
    files = {name: tables / name for name in ("vocab.json", "catalog.json", "fair-localization-eng.json")}
    files = {"vocab/" + k: v for k, v in files.items()}
    files.update({"SpireMate.json": HERE / "SpireMate.json", "LICENSE.txt": AD / "LICENSE"})
    if (out / "description.txt").exists() or (out / "previews").exists():
        raise ValueError("Remove extra uploader metadata from workspace first")
    if not client_only:
        files.update(weight_files())
    for file in dest.rglob("*"):
        if file.is_symlink() or (file.is_file() and file.relative_to(dest).as_posix() not in {*files, "SpireMate.dll"}):
            raise ValueError(f"Unexpected file in Workshop content: {file}")

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        tmp = Path(tmp)
        # Use the game's existing method, without compiling a dynamic expression.
        source = MOD / "HostSrc/SpireHost.Driver/HookCache.Previews.cs"
        code = source.read_text(encoding="utf-8-sig")
        start = code.index("        ParameterExpression pRun =", code.index(" BuildDamageResultsPreviewFn()\n"))
        end = code.index("\n    }", start)
        preview = tmp / source.name
        preview.write_text(code[:start] + """        var args = mi.GetParameters();
        object? extra = args.Length == 8 ? Enum.ToObject(args[7].ParameterType, 0) : null;
        return (run, combat, target, damage, props, dealer, card) =>
            (List<DamageResult>)mi.Invoke(null, args.Length == 7
                ? new object?[] { run, combat, target, damage, props, dealer, card }
                : new object?[] { run, combat, target, damage, props, dealer, card, extra })!;""" + code[end:], encoding="utf8")
        subprocess.run([LAB / "dotnet/dotnet.exe", "build", MOD / "SpireAdvisor.csproj",
                        "-c", "Release", "-p:Workshop=true", "-p:NuGetAudit=false",
                        f"-p:Sts2RefsDir={LAB / 'refs'}", f"-p:WorkshopPreview={preview}",
                        f"-p:ArtifactsPath={tmp / 'artifacts'}", "-o", tmp / "bin", "-v:q"], check=True)
        files["SpireMate.dll"] = tmp / "bin/SpireMate.dll"
        dotnet = LAB / "dotnet/dotnet.exe"
        subprocess.run([dotnet, "build", HERE / "audit/Audit.csproj", "-o", tmp / "audit",
                        f"-p:ArtifactsPath={tmp / 'audit-build'}", "-p:NuGetAudit=false", "-v:q"], check=True)
        subprocess.run([dotnet, tmp / "audit/Audit.dll", files["SpireMate.dll"]], check=True)
        for name, source in files.items():
            (dest / name).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, dest / name)
    if client_only:
        metadata["description"] = "SpireMate · 个人测试版。安装游戏客户端，不含模型。AI 和私聊需要在游戏外启动本机服务。请勿与 SpireAdvisor 同时启用。"
    (out / "workshop.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf8")
    shutil.copyfile(image, out / "image.png")
    manifest = {k: hashlib.sha256((dest / k).read_bytes()).hexdigest() for k in sorted(files)}
    (out / "checksums.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print("Private workspace ready", out, manifest["SpireMate.dll"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("qa", "image", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--client-only", action="store_true")
    args = parser.parse_args()
    build(args.qa.resolve(), args.image.resolve(), args.out.resolve(), args.client_only)
