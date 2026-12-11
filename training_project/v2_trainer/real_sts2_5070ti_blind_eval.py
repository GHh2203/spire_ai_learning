"""使用官方异步 Actor + C 原生批量 Tokenizer + 8 并发低内存 .NET 9 SpireHost (真实 sts2.dll)
在 RTX 5070 Ti GPU 上执行官方进阶 10 (含第三幕双 Boss) 盲测面板评估.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_PY = REPO_ROOT / "training_project" / "spirenet" / "py"
for p in (str(REPO_ROOT), str(SPIRENET_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from spire.actor import TorchPolicy
from spire.evalpanel import Panel, evaluate, load_panel, load_policy_net
from spire.host import real_host_spec
from spire.schema import ResetFlag
from spire.train import HostSection, make_hosts


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 5070 Ti + 真实 sts2.dll 官方 A10 盲测面板并行评估")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-S48-v31332-ema.pt")
    ap.add_argument("--panel", type=str, default="training_project/spirenet/eval/panels/DEFECT-a10-blind1000.json")
    ap.add_argument("--host-config", type=str, default="training_project/spirenet/py/configs/hosts/wsl2_5070ti_lowmem.toml")
    ap.add_argument("--limit-seeds", type=int, default=32)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default="training_project/results_5070ti/real_sts2_dll_a10_blind_eval.json")
    args = ap.parse_args()

    ckpt_path = (REPO_ROOT / args.checkpoint).resolve()
    panel_path = (REPO_ROOT / args.panel).resolve()
    host_cfg_path = (REPO_ROOT / args.host_config).resolve()
    spec = real_host_spec(host_cfg_path)

    full_panel = load_panel(panel_path)
    seeds_sub = full_panel.seeds[: args.limit_seeds]
    sub_panel = Panel(
        name=f"{full_panel.name}-top{len(seeds_sub)}",
        seeds=seeds_sub,
        lineups=full_panel.lineups,
        ascensions=full_panel.ascensions,
        created=full_panel.created,
        generator=full_panel.generator,
    )

    net, tok, version, extra = load_policy_net(
        ckpt_path,
        device=args.device,
        weights="ema",
        vocab_path=spec.vocab,
        catalog_path=spec.catalog,
    )
    ckpt_rf = extra.get("actor_reset_flags")
    eval_rf = (int(ckpt_rf) & ~int(ResetFlag.HIDDEN)) if ckpt_rf is not None else None

    # WSL2 CUDA 下关闭 CUDA Graph (use_graphs=False) 保持动态形状最高稳定性，保留原生 bf16 与 C 批量 Tokenizer
    policy = TorchPolicy(net, tok, mode="greedy", temperature=1.0, version=version, use_graphs=False)
    sec = HostSection(real=True, real_config=str(host_cfg_path), transport="stdio")
    log_dir = REPO_ROOT / "training_project" / "runs" / "host-logs" / "eval5070ti"
    out_eval_dir = REPO_ROOT / "training_project" / "runs" / "eval_results"

    t0 = time.time()
    hosts = make_hosts(sec, args.envs, seed=0, log_dir=log_dir, name="eval5070ti")
    try:
        res, _ = evaluate(
            sub_panel,
            policy,
            tok,
            hosts,
            tag=f"DEFECT-v{version}-5070ti-top{len(seeds_sub)}",
            policy_info={"checkpoint": ckpt_path.name, "version": version, "mode": "greedy"},
            out_dir=out_eval_dir,
            hosts_info=f"{args.envs}x SpireHost (.NET 9 lowmem) + RTX 5070 Ti",
            reset_flags=eval_rf,
        )
    finally:
        policy.close()
        for h in hosts:
            h.close()

    elapsed = round(time.time() - t0, 2)
    report = {
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if (args.device == "cuda" and torch.cuda.is_available()) else "CPU",
        "torch_version": torch.__version__,
        "native_c_tokenizer": hasattr(sys.modules.get("spire.tokenize"), "_native")
        and getattr(sys.modules["spire.tokenize"], "_native") is not None,
        "checkpoint": ckpt_path.name,
        "checkpoint_version": version,
        "panel": sub_panel.name,
        "num_parallel_hosts": args.envs,
        "completed_episodes": res.completed_episodes,
        "expected_episodes": res.expected_episodes,
        "total_decisions": res.decisions,
        "elapsed_s": elapsed,
        "decisions_per_sec": round(res.decisions / max(0.01, elapsed), 1),
        "summary": res.summary,
        "strata": res.strata,
    }
    out_file = (REPO_ROOT / args.out).resolve()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
