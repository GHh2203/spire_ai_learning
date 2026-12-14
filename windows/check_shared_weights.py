"""Compare the published solo / co-op pair per hero. No models are saved or changed."""
import hashlib
import json
from pathlib import Path
import sys

import torch


def inspect(root):
    files = {}
    for row in Path(__file__).with_name("h100.sha256").read_text().splitlines():
        digest, rel = row.split()
        file = root / rel
        with file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint: {rel}")
        key = file.stem.split("-")[0]
        files.setdefault(file.parent.name, {})[key] = file
    if files["solo"].keys() != files["coop"].keys() or len(files["solo"]) != 5:
        raise ValueError("Need five paired specialists")
    rows = []
    for hero in sorted(files["solo"]):
        a, b = [torch.load(files[group][hero], map_location="cpu", weights_only=True)["ema"]
                for group in ("solo", "coop")]
        if a.keys() != b.keys():
            raise ValueError(f"State dict mismatch: {hero}")
        shared, branch = {}, {}
        for k, x in a.items():
            y = b[k]
            if x.shape != y.shape or x.dtype != y.dtype:
                raise ValueError(f"Shape or dtype mismatch: {hero}/{k}")
            # Compare the actual bits, including NaNs and signed zero.
            def raw(t):
                return t.detach().contiguous().reshape(-1).view(torch.uint8)
            if torch.equal(raw(x), raw(y)):
                shared[k] = x
            else:
                branch[k] = y
        reconstructed = {**shared, **branch}
        if not all(torch.equal(raw(reconstructed[k]), raw(v)) for k, v in b.items()):
            raise ValueError(f"Reconstruction mismatch: {hero}")
        rows.append(dict(hero=hero, tensors=len(a), different=len(branch),
                         one_policy_bytes=sum(t.nbytes for t in a.values()),
                         coop_extra_bytes=sum(t.nbytes for t in branch.values()),
                         exact_ema_reconstruction=True))
    router = next(iter(files["router"].values()))
    return {"roles": rows, "router_file_bytes": router.stat().st_size,
            "shared_ema_bytes": sum(r["one_policy_bytes"]-r["coop_extra_bytes"] for r in rows),
            "note": "EMA tensor storage only. No new checkpoints, speed or win-rate claims."}


if __name__ == "__main__":
    torch.set_num_threads(2)
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
