"""CLI helper reporting RMS of the 8 zero-init ``public_inputs_v2`` output projections for eval trackers.

Usage::

    python -B -m spire.pubv2_rms --checkpoint <ckpt.pt> [--weights online|ema]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor

PUBV2_OUT_PROJECTIONS: tuple[str, ...] = (
    "relic_armed_out",
    "prun_out",
    "pcm_owner_out",
    "pcm_global_out",
    "pfoe_out",
    "pcrex_out",
    "pmno_out",
    "ppm_out",
)


def compute_pubv2_rms(state: Mapping[str, Tensor]) -> dict[str, float]:
    """Return ``{projection_name: rms}`` for all 8 ``public_inputs_v2.<name>.weight`` tensors."""
    out: dict[str, float] = {}
    for name in PUBV2_OUT_PROJECTIONS:
        key = f"public_inputs_v2.{name}.weight"
        if key not in state:
            raise KeyError(f"missing {key} in checkpoint state_dict (not a public_inputs_v2 R2 checkpoint?)")
        w = state[key].detach().to(torch.float64)
        out[name] = math.sqrt(float((w * w).mean().item())) if w.numel() else 0.0
    return out


def inspect_checkpoint_rms(path: Path, *, weights: str = "online") -> dict[str, Any]:
    """Load ``path`` on CPU and compute RMS statistics for all 8 ``public_inputs_v2`` output projections."""
    assert weights in ("online", "ema"), f"weights must be 'online' or 'ema', got {weights!r}"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(ck, Mapping) and ("model" in ck or "ema" in ck):
        sd_key = "model" if weights == "online" else "ema"
        state = ck.get(sd_key)
        if state is None:
            raise KeyError(f"{path}: checkpoint has no {sd_key!r} weights")
        counters = ck.get("counters") or {}
        updates = int(counters.get("updates", 0))
        version = int(counters.get("version", 0))
    else:
        state = ck
        updates = 0
        version = 0
    rms = compute_pubv2_rms(state)
    vals = list(rms.values())
    return {
        "checkpoint": str(path),
        "weights": weights,
        "updates": updates,
        "version": version,
        "rms": rms,
        "mean_rms": sum(vals) / len(vals),
        "max_rms": max(vals),
    }


def format_rms_summary(report: Mapping[str, Any]) -> str:
    rms = report["rms"]
    parts = " ".join(f"{name.removesuffix('_out')}={rms[name]:.6f}" for name in PUBV2_OUT_PROJECTIONS)
    return (
        f"pubv2_rms[{report['weights']} u={report['updates']} v={report['version']}]: "
        f"{parts} | mean={report['mean_rms']:.6f} max={report['max_rms']:.6f}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Report RMS of the 8 zero-init public_inputs_v2 output projections.")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--weights", choices=("online", "ema"), default="online")
    args = ap.parse_args(argv)
    rep = inspect_checkpoint_rms(args.checkpoint, weights=args.weights)
    print(format_rms_summary(rep))
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
