"""Strip a full training checkpoint down to the inference-only EMA weights.

usage: python slim_checkpoint.py FULL.pt OUT.pt

Keeps ``format``, ``ema``, ``extra``, ``counters`` and ``config``; drops ``model``, ``optimizer``,
``ret_moments`` and ``rng``. Absolute file paths in ``extra`` and ``config`` are reduced to their file names.
The EMA tensors are copied unchanged and compared with the source after the save.
"""
import hashlib
import sys
from pathlib import PurePosixPath, PureWindowsPath

import torch


def base(p):
    return PureWindowsPath(p).name if "\\" in p else PurePosixPath(p).name


def is_abs(p):
    return p.startswith("/") or (len(p) > 2 and p[1] == ":" and p[2] in "\\/") or p.startswith("\\\\")


def strip_paths(x):
    """A copy of a configuration value with every absolute path string reduced to its file name."""
    if isinstance(x, dict):
        return {k: strip_paths(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(strip_paths(v) for v in x)
    if isinstance(x, str) and is_abs(x):
        return base(x)
    return x


def main(src, dst):
    full = torch.load(src, map_location="cpu", weights_only=False)
    extra = dict(full["extra"])
    for k in ("vocab", "catalog"):
        if isinstance(extra.get(k), str):
            extra[k] = base(extra[k])
    tok = dict(extra.get("tokenizer") or {})
    if isinstance(tok.get("removal_ratings"), str):
        tok["removal_ratings"] = base(tok["removal_ratings"])
    extra["tokenizer"] = tok
    slim = {"format": full.get("format", 1), "ema": full["ema"], "extra": extra,
            "counters": full["counters"], "config": strip_paths(full.get("config", {}))}
    torch.save(slim, dst)
    back = torch.load(dst, map_location="cpu", weights_only=False)
    assert list(back["ema"]) == list(full["ema"])
    for k, v in full["ema"].items():
        assert v.dtype == back["ema"][k].dtype and torch.equal(v, back["ema"][k]), k
    n = sum(v.numel() for v in full["ema"].values() if v.is_floating_point())
    h = hashlib.sha256(open(dst, "rb").read()).hexdigest()
    c = full["counters"]
    print(f"{dst} version={c['version']} samples={c['samples_seen']} params={n} tensors={len(full['ema'])} sha256={h}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
