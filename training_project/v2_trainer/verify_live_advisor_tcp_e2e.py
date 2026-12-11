"""端到端实机联调校验: 启动真实 advisor_server.py TCP 守护进程, 用真实 v0.115.0 SpireHost 生成 32 表 Calc6 帧,
通过 AdvisorClient TCP Socket 发送 hello + infer 请求并校验推荐动作、胜率与 v2_insights 流派雷达响应!
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from protocol import AdvisorClient
from spire.proto import ResetCmd, encode_quit, encode_reset, read_message as pipe_read, write_message as pipe_write
from spire.vocab import Vocab


def main() -> None:
    ckpt_v22 = REPO_ROOT / "training_project" / "checkpoints" / "DEFECT-s48d12-h15-v104813-ema.pt"
    v2_adapter = REPO_ROOT / "training_project" / "runs" / "batched_v2_ft_5070ti" / "v2_adapter_latest.pt"
    steam_mod_dll = Path("/mnt/c/aba/steamapps/common/Slay the Spire 2/mods/SpireAdvisor/SpireAdvisor.dll")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])

    srv_cmd = [
        sys.executable,
        "-B",
        str(SERVER_DIR / "advisor_server.py"),
        "--ckpt",
        str(ckpt_v22),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--device",
        "cuda",
    ]
    if v2_adapter.is_file():
        srv_cmd.extend(["--v2-adapter", str(v2_adapter)])

    srv_proc = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    host_proc = None
    try:
        deadline = time.time() + 45.0
        hello_resp = None
        while time.time() < deadline:
            try:
                with AdvisorClient("127.0.0.1", port, timeout=2.0) as cli:
                    resp = cli.hello()
                    if resp.get("ok"):
                        hello_resp = resp
                        break
            except Exception:
                time.sleep(0.4)
        if hello_resp is None:
            err = srv_proc.stderr.read().decode("utf-8", errors="replace") if srv_proc.stderr else ""
            raise RuntimeError(f"advisor_server failed to become ready on 127.0.0.1:{port}:\n{err}")

        rf = int(hello_resp["reset_flags"])

        host_env = {
            **os.environ,
            "SPIREHOST_GAME_DIR": "/home/gaohan/spire_host_linux/game",
            "DOTNET_TC_QuickJit": "0",
            "DOTNET_GCConserveMemory": "9",
            "DOTNET_EnableDiagnostics": "0",
        }
        host_proc = subprocess.Popen(
            ["/home/gaohan/.dotnet9/dotnet", "/home/gaohan/spire_host_linux/release/SpireHost.dll", "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )
        assert host_proc.stdin and host_proc.stdout
        voc = Vocab.load(REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "vocab" / "vocab.json")
        defect_id = int(voc.id("character", "DEFECT"))
        pipe_write(host_proc.stdin, encode_reset(ResetCmd(characters=(defect_id,), ascension=10, seed=123456789, flags=rf)))
        obs_bytes = pipe_read(host_proc.stdout)
        assert obs_bytes is not None

        t0 = time.perf_counter()
        with AdvisorClient("127.0.0.1", port, timeout=10.0) as cli:
            infer_resp = cli.infer(
                req_id=1,
                game="steam-v01150-e2e-verify",
                frame_bytes=obs_bytes,
                reset_flags=rf,
            )
        rtt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        assert infer_resp.get("ok") is True, f"infer failed: {infer_resp}"
        assert "v2_insights" in infer_resp, "missing v2_insights in server response"

        report = {
            "tcp_e2e_verified": True,
            "mod_dll_installed": steam_mod_dll.is_file(),
            "mod_dll_bytes": steam_mod_dll.stat().st_size if steam_mod_dll.is_file() else 0,
            "server_model": infer_resp.get("model_file"),
            "server_reset_flags": infer_resp.get("reset_flags"),
            "obs_frame_bytes": len(obs_bytes),
            "tcp_roundtrip_ms": rtt_ms,
            "recommended_action": infer_resp.get("recommended_action"),
            "predicted_win_prob": round(float(infer_resp.get("pwin", 0.0)), 4),
            "v2_insights": infer_resp.get("v2_insights"),
        }
        out_p = REPO_ROOT / "training_project" / "results_5070ti" / "steam_mod_v01150_deploy_report.json"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        if host_proc is not None:
            try:
                if host_proc.stdin:
                    pipe_write(host_proc.stdin, encode_quit())
                host_proc.wait(timeout=2)
            except Exception:
                host_proc.kill()
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=3)
        except Exception:
            srv_proc.kill()


if __name__ == "__main__":
    main()
