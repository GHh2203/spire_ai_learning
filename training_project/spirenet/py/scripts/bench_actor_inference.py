"""Non-leader RTX 5090 acting-side inference benchmark (notes/next/fool-80-1123.md §4).

Directly measures the 19M acting-side GPU bottleneck (~110 tokens/frame, bf16 + CUDA graphs):
  - Arm 0 (``baseline``): W=8 independent actor processes sharing 1 GPU via time-slicing
    (``worker_batch=57``, exact ``TorchPolicy.launch_encoded`` + ``finish`` hot path).
  - Arm 1 (``mps``): Exact same W=8 actor processes running under an isolated CUDA MPS daemon
    (launched via ``scripts/run_bench_actor_mps.sh`` on Linux).
  - Arm 2 (``owner``): 1 dedicated GPU Inference Owner process serving W=8 CPU-only worker
    processes over SharedMemory + pipes, aggregating unified large batches (256 / 512) with
    double-buffered CUDA graphs and zero CUDA contexts in workers.
  - Arm 3 (``ceiling``): Single-process in-process large-batch sweep (B=64/128/256/512) showing
    the hardware ceiling with zero IPC/pipes, plus optional live Rust Cut #42 ``NativeBatch``
    end-to-end throughput when ``--native-batch-so`` is supplied.

Usage (Linux / Windows):
    PYTHONPATH=/path/to/py python -B scripts/bench_actor_inference.py \\
        --preset 19m --device cuda:0 --workers 8 --worker-batch 57 \\
        --server-batches 256 512 --duration 15 --warmup 3 \\
        --arms baseline owner ceiling
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from collections import deque
from multiprocessing.connection import Connection, wait as mp_wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Any, Sequence

_PY_ROOT = str(Path(__file__).resolve().parents[1])
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

import numpy as np
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, TorchPolicy, UniformPolicy
from spire.exit_buffer import load_exit_shard
from spire.model import PRESETS, GraphRunner, ModelConfig, SpireNet, packed_layout, packed_views
from spire.proto import ResetCmd, parse_frame
from spire.rewards import RoomIds
from spire.rollout import RolloutConfig, RolloutStore
from spire.schema import reset_flags_for
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import BatchShape, EncodedBatch, Sample, SampleBlock, Tokenizer, TokenizerConfig, history_width
from spire.vocab import Vocab, make_synthetic_vocab

BUCKETS = (20, 28, 40, 64, 80, 96, 128, 192, 256, 384)
V2A_FLAGS: dict[str, Any] = dict(
    forecast=True,
    calc=True,
    cycle_ban=True,
    commit_select=True,
    map_tokens="no_combat",
    route_summary=True,
    second_boss_table=True,
)
TINY_CFG = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)


def get_model_config(preset: str) -> ModelConfig:
    if preset == "tiny":
        return TINY_CFG
    assert preset in PRESETS, f"unknown preset {preset!r}; choose 'tiny' or one of {sorted(PRESETS)}"
    return PRESETS[preset]


def make_tokenizer(vocab: Vocab) -> Tokenizer:
    return Tokenizer(vocab, TokenizerConfig(token_buckets=BUCKETS, **V2A_FLAGS))  # type: ignore[arg-type]


# =========================================================================== workload pool (~110 tokens/frame)


def build_workload_pool(
    vocab: Vocab,
    tok: Tokenizer,
    *,
    pool_size: int = 512,
    target_tokens: int = 110,
    exit_shard: str | Path | None = None,
    seed: int = 0,
) -> tuple[SampleBlock, dict[str, Any]]:
    """Build a schema-valid V2A ``SampleBlock`` of ``pool_size`` frames calibrated to ``~target_tokens`` mean
    tokens/frame (default ~110 tokens -> padded bucket 128, matching S35 19M production frames).

    If ``exit_shard`` is given, loads real recorded samples directly from that ExIt ``.pt`` shard.
    """
    rng = np.random.default_rng(seed)
    samples: list[Sample] = []
    source = "synthetic-v2a"

    if exit_shard is not None:
        source = f"exit-shard:{Path(exit_shard).name}"
        recs = load_exit_shard(Path(exit_shard))
        assert recs, f"empty ExIt shard {exit_shard}"
        samples = [r.sample for r in recs]
    else:
        # Generate large-size V2A FakeHost games and select frames around ~110 tokens (bucket 128 dominant)
        # so forward FLOPs match real 19M STS2 combat/macro frames accurately.
        lo_tok = max(20, target_tokens - 25)
        hi_tok = min(192, target_tokens + 22)
        collected: list[Sample] = []
        fallback: list[Sample] = []
        round_idx = 0
        while len(collected) < min(pool_size, 128) and round_idx < 8:
            segs = []
            store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64))
            hosts = [
                FakeHost(
                    vocab,
                    seed=seed * 100 + round_idx * 16 + i,
                    config=FakeHostConfig(mean_decisions=120, size="large", hashes=False, abort_prob=0.0),
                )
                for i in range(12)
            ]
            acfg = ActorConfig(max_batch=64, reset_flags=reset_flags_for(True, calc=True, map_in_combat=True))
            Actor(
                hosts,
                UniformPolicy(seed + round_idx),
                tok,
                EpisodeSampler(EpisodeDist(lineups=(("SILENT", 1.0),)), vocab, seed + round_idx),
                acfg,
                store=store,
            ).run(max_decisions=2400)
            for seg in segs:
                blk = seg.samples
                if not isinstance(blk, SampleBlock):
                    continue
                for i in range(len(blk)):
                    s = blk[i]
                    nt = int(s.counts[0])
                    if lo_tok <= nt <= hi_tok:
                        collected.append(s)
                    elif 65 <= nt <= 192:
                        fallback.append(s)
            round_idx += 1
        samples = collected if len(collected) >= 32 else (collected + fallback)
        assert samples, "failed to build synthetic frame pool"

    # Prefer samples whose bucket hits ~target_tokens (e.g. [97..128] for 110 -> mean ~108-115, bucket 128)
    nt_all = np.fromiter((int(s.counts[0]) for s in samples), np.int64, len(samples))
    if exit_shard is None and target_tokens >= 95:
        hi_band = [s for s, nt in zip(samples, nt_all) if 97 <= nt <= 128]
        mid_band = [s for s, nt in zip(samples, nt_all) if 81 <= nt <= 96]
        if hi_band:
            # Mix ~85% [97..128] + ~15% [81..96] -> mean ~108-112 tokens, all fitting bucket 128 cleanly
            chosen: list[Sample] = []
            for _ in range(pool_size):
                if mid_band and rng.random() < 0.15:
                    chosen.append(mid_band[int(rng.integers(0, len(mid_band)))])
                else:
                    chosen.append(hi_band[int(rng.integers(0, len(hi_band)))])
            samples = chosen
        else:
            idx = rng.integers(0, len(samples), size=pool_size)
            samples = [samples[int(i)] for i in idx]
    else:
        idx = rng.integers(0, len(samples), size=pool_size)
        samples = [samples[int(i)] for i in idx]

    blk = SampleBlock.from_samples(samples)
    nt = blk.counts[:, 0]
    bks, cnts = np.unique(tok.bucket_of(nt), return_counts=True)
    meta = {
        "source": source,
        "pool_size": len(blk),
        "mean_tokens": round(float(nt.mean()), 2),
        "p50_tokens": round(float(np.median(nt)), 1),
        "p90_tokens": round(float(np.percentile(nt, 90)), 1),
        "max_tokens": int(nt.max()),
        "mean_actions": round(float(blk.counts[:, 3].mean()), 2),
        "max_actions": int(blk.counts[:, 3].max()),
        "mean_rows": round(float(blk.counts.sum(1).mean()), 1),
        "mean_edges": round(float(np.diff(blk.edge0).mean()), 1),
        "buckets": {int(k): int(c) for k, c in zip(bks, cnts)},
    }
    return blk, meta


def save_pool(path: Path, blk: SampleBlock) -> None:
    np.savez(
        path,
        types=blk.types,
        raw=blk.raw,
        rel=blk.rel,
        edges=blk.edges,
        cond=blk.cond,
        counts=blk.counts,
        row0=blk.row0,
        edge0=blk.edge0,
        history=blk.history,
    )


def load_pool(path: Path) -> SampleBlock:
    with np.load(path) as d:
        blk = SampleBlock(
            d["types"].copy(),
            d["raw"].copy(),
            d["rel"].copy(),
            d["edges"].copy(),
            d["cond"].copy(),
            d["counts"].copy().astype(np.int64),
            d["history"].copy(),
        )
        blk.set_edge_counts(np.diff(d["edge0"]))
        return blk


def _block_to_encoded_batches(blk: SampleBlock, batch_size: int) -> list[EncodedBatch]:
    """Slice ``blk`` into ready-to-launch ``EncodedBatch`` chunks of size ``batch_size`` (exact actor input)."""
    n = len(blk)
    out: list[EncodedBatch] = []
    off = 0
    while off < n or not out:
        idx = np.arange(off, off + batch_size, dtype=np.int64) % n
        sub = SampleBlock.from_samples([blk[int(i)] for i in idx])
        enc = EncodedBatch(
            sub.types,
            sub.raw,
            sub.rel,
            sub.edges,
            sub.cond,
            sub.counts,
            sub.row0,
            sub.edge0,
            None,
            np.zeros(0, np.int32),
            np.zeros(len(sub), np.int64),
            np.zeros(len(sub), np.int32),
        )
        enc.history = sub.history
        out.append(enc)
        off += batch_size
    return out


def _wait_queue(q: Any, count: int, procs: Sequence[mp.Process], timeout: float) -> list[Any]:
    """Read ``count`` items from ``q`` while failing immediately if any child process dies."""
    import queue as _q

    out: list[Any] = []
    deadline = time.perf_counter() + timeout
    while len(out) < count:
        for p in procs:
            if not p.is_alive() and p.exitcode not in (0, None):
                raise RuntimeError(f"child process {p.name} died with exit code {p.exitcode}")
        rem = deadline - time.perf_counter()
        if rem <= 0.0:
            raise TimeoutError(f"timed out waiting for {count - len(out)} items from child processes")
        try:
            out.append(q.get(timeout=min(0.25, rem)))
        except _q.Empty:
            pass
    return out


def _busy_wait_ns(ns: int) -> None:
    if ns <= 0:
        return
    end = time.perf_counter_ns() + ns
    while time.perf_counter_ns() < end:
        pass


# =========================================================================== Arm 0 / Arm 1: W independent GPU actors


def _baseline_worker_main(
    worker_id: int,
    pool_path: str,
    vocab_path: str | None,
    preset: str,
    device_str: str,
    batch_size: int,
    max_inflight: int,
    compile_model: bool,
    warmup_s: float,
    duration_s: float,
    host_overhead_us: float,
    ready_q: Any,
    go_ev: Any,
    result_q: Any,
) -> None:
    """One independent actor process sharing the GPU via time-slicing (Arm 0) or CUDA MPS (Arm 1)."""
    torch.set_num_threads(1)
    device = torch.device(device_str)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if compile_model:
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)

    vocab = Vocab.load(vocab_path) if vocab_path else Vocab(make_synthetic_vocab())
    tok = make_tokenizer(vocab)
    blk = load_pool(Path(pool_path))
    batches = _block_to_encoded_batches(blk, batch_size)
    n_acts = [b.counts[:, 3].astype(np.int64) for b in batches]
    tok_per_batch = [int(b.counts[:, 0].sum()) for b in batches]

    torch.manual_seed(worker_id + 1)
    net = SpireNet(tok.layout, get_model_config(preset)).to(device).eval()
    policy = TorchPolicy(
        net,
        tok,
        mode="sample",
        temperature=1.0,
        use_graphs=(device.type == "cuda"),
        seed=worker_id + 100,
        compile_model=compile_model,
    )

    def run_window(seconds: float, record: bool) -> dict[str, Any]:
        inflight: deque[tuple[Any, int, int, int]] = deque()
        t_start = time.perf_counter()
        t_end = t_start + seconds
        k = worker_id % len(batches)
        decisions = 0
        total_tokens = 0
        n_batches = 0
        collate_ns = 0
        gpu_wait_ns = 0
        gpu_total_ns = 0
        lat_ms: list[float] = []
        overhead_ns = int(host_overhead_us * batch_size * 1e3)

        while time.perf_counter() < t_end:
            while len(inflight) < max_inflight:
                if overhead_ns > 0:
                    _busy_wait_ns(overhead_ns)
                b = batches[k]
                na = n_acts[k]
                tk = tok_per_batch[k]
                k = (k + 1) % len(batches)
                t0 = time.perf_counter_ns()
                h = policy.launch_encoded(b, 0, len(b), na)
                inflight.append((h, len(b), tk, t0))
            h, n_fr, tk, t0 = inflight.popleft()
            out = policy.finish(h)
            dt_ns = time.perf_counter_ns() - t0
            if record:
                decisions += n_fr
                total_tokens += tk
                n_batches += 1
                collate_ns += out.collate_ns
                gpu_wait_ns += out.wait_ns
                gpu_total_ns += out.gpu_ns
                lat_ms.append(dt_ns / 1e6)

        while inflight:
            h, n_fr, tk, t0 = inflight.popleft()
            out = policy.finish(h)
            dt_ns = time.perf_counter_ns() - t0
            if record:
                decisions += n_fr
                total_tokens += tk
                n_batches += 1
                collate_ns += out.collate_ns
                gpu_wait_ns += out.wait_ns
                gpu_total_ns += out.gpu_ns
                lat_ms.append(dt_ns / 1e6)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        return {
            "worker_id": worker_id,
            "decisions": decisions,
            "tokens": total_tokens,
            "batches": n_batches,
            "elapsed_s": elapsed,
            "dec_per_s": decisions / elapsed,
            "collate_us_per_dec": collate_ns / 1e3 / max(1, decisions),
            "gpu_wait_us_per_dec": gpu_wait_ns / 1e3 / max(1, decisions),
            "gpu_total_us_per_dec": gpu_total_ns / 1e3 / max(1, decisions),
            "batch_lat_ms_p50": float(np.percentile(lat_ms, 50)) if lat_ms else 0.0,
            "batch_lat_ms_p99": float(np.percentile(lat_ms, 99)) if lat_ms else 0.0,
            "captures": policy.runner.captures if policy.runner is not None else 0,
            "cuda_mem_mb": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.0,
        }

    # Warm-up (graph capture + compile)
    run_window(max(0.5, warmup_s), record=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ready_q.put(worker_id)
    go_ev.wait()
    stats = run_window(duration_s, record=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    policy.close()
    result_q.put(stats)


def run_multiprocess_gpu_arm(
    arm_name: str,
    pool_path: Path,
    vocab_path: str | None,
    *,
    preset: str,
    device: str,
    workers: int,
    worker_batch: int,
    max_inflight: int,
    compile_model: bool,
    warmup_s: float,
    duration_s: float,
    host_overhead_us: float,
) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    ready_q = ctx.Queue()
    go_ev = ctx.Event()
    result_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_baseline_worker_main,
            args=(
                w,
                str(pool_path),
                vocab_path,
                preset,
                device,
                worker_batch,
                max_inflight,
                compile_model,
                warmup_s,
                duration_s,
                host_overhead_us,
                ready_q,
                go_ev,
                result_q,
            ),
            name=f"{arm_name}-w{w}",
        )
        for w in range(workers)
    ]
    for p in procs:
        p.start()
    try:
        _wait_queue(ready_q, workers, procs, timeout=300.0)
        t0 = time.perf_counter()
        go_ev.set()
        rows = _wait_queue(result_q, workers, procs, timeout=max(120.0, duration_s * 5 + 60.0))
        wall_s = time.perf_counter() - t0
    finally:
        for p in procs:
            p.join(timeout=15)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
    for p in procs:
        assert p.exitcode == 0, f"{p.name} exited with {p.exitcode}"

    total_dec = sum(r["decisions"] for r in rows)
    total_tok = sum(r["tokens"] for r in rows)
    agg_dec_s = sum(r["dec_per_s"] for r in rows)
    agg_tok_s = sum(r["tokens"] / r["elapsed_s"] for r in rows)
    return {
        "arm": arm_name,
        "workers": workers,
        "worker_batch": worker_batch,
        "max_inflight": max_inflight,
        "compile": compile_model,
        "mps_pipe_dir": os.environ.get("CUDA_MPS_PIPE_DIRECTORY", ""),
        "wall_s": round(wall_s, 3),
        "total_decisions": total_dec,
        "decisions_per_s": round(agg_dec_s, 1),
        "m_tokens_per_s": round(agg_tok_s / 1e6, 3),
        "gpu_wait_us_per_dec": round(float(np.mean([r["gpu_wait_us_per_dec"] for r in rows])), 2),
        "gpu_total_us_per_dec": round(float(np.mean([r["gpu_total_us_per_dec"] for r in rows])), 2),
        "collate_us_per_dec": round(float(np.mean([r["collate_us_per_dec"] for r in rows])), 2),
        "batch_lat_ms_p50": round(float(np.mean([r["batch_lat_ms_p50"] for r in rows])), 3),
        "batch_lat_ms_p99": round(float(np.max([r["batch_lat_ms_p99"] for r in rows])), 3),
        "total_cuda_mem_mb": round(sum(r["cuda_mem_mb"] for r in rows), 1),
        "per_worker_cuda_mem_mb": round(float(np.mean([r["cuda_mem_mb"] for r in rows])), 1),
        "captures_sum": sum(r["captures"] for r in rows),
    }


# =========================================================================== Arm 2: Single Batched Inference Owner (SHM)


class _ShmSlotLayout:
    """Fixed flat binary layout for one worker<->owner inference slot in ``SharedMemory``."""

    def __init__(self, max_batch: int, max_rows: int, max_edges: int, width: int, hist_w: int, max_actions: int) -> None:
        self.max_batch = max_batch
        self.max_rows = max_rows
        self.max_edges = max_edges
        self.width = width
        self.hist_w = hist_w
        self.max_actions = max_actions
        off = 0

        def alloc(shape: tuple[int, ...], dtype: Any) -> tuple[int, tuple[int, ...], np.dtype[Any]]:
            nonlocal off
            dt = np.dtype(dtype)
            off = -(-off // 64) * 64
            start = off
            off += int(np.prod(shape)) * dt.itemsize
            return start, shape, dt

        self.fields: dict[str, tuple[int, tuple[int, ...], np.dtype[Any]]] = {
            "counts": alloc((max_batch, 4), np.int32),
            "row0": alloc((max_batch + 1,), np.int64),
            "edge0": alloc((max_batch + 1,), np.int64),
            "types": alloc((max_rows,), np.int8),
            "raw": alloc((max_rows, width), np.int16),
            "rel": alloc((max_rows, 3), np.int16),
            "edges": alloc((max_edges, 3), np.int16),
            "cond": alloc((max_batch, 6), np.int16),
            "history": alloc((max_batch, hist_w), np.int16),
            "lv": alloc((max_batch, max_actions + 1), np.float32),
        }
        self.nbytes = -(-off // 64) * 64

    def views(self, buf: memoryview) -> dict[str, np.ndarray]:
        return {
            name: np.ndarray(shape, dtype=dt, buffer=buf, offset=start)
            for name, (start, shape, dt) in self.fields.items()
        }

    def as_dict(self) -> dict[str, int]:
        return {
            "max_batch": self.max_batch,
            "max_rows": self.max_rows,
            "max_edges": self.max_edges,
            "width": self.width,
            "hist_w": self.hist_w,
            "max_actions": self.max_actions,
        }

    @classmethod
    def from_dict(cls, d: dict[str, int]) -> "_ShmSlotLayout":
        return cls(**d)


def _pack_encoded_into_slot(enc: EncodedBatch, slot: dict[str, np.ndarray]) -> tuple[int, int, int]:
    """Copy an ``EncodedBatch`` into a worker's SHM slot (pure numpy slice memcpy)."""
    n = len(enc)
    n_rows = int(enc.row0[n])
    n_edges = int(enc.edge0[n])
    slot["counts"][:n] = enc.counts
    slot["row0"][: n + 1] = enc.row0
    slot["edge0"][: n + 1] = enc.edge0
    slot["types"][:n_rows] = enc.types
    slot["raw"][:n_rows] = enc.raw
    slot["rel"][:n_rows] = enc.rel
    if n_edges:
        slot["edges"][:n_edges] = enc.edges
    slot["cond"][:n] = enc.cond
    slot["history"][:n] = enc.history
    return n, n_rows, n_edges


def _merge_slots_to_block(
    items: Sequence[tuple[dict[str, np.ndarray], int, int, int]],
) -> SampleBlock:
    """Concatenate ``k`` SHM slot views into one contiguous ``SampleBlock`` for C-level ``collate_block_into``."""
    counts = np.concatenate([s["counts"][:n] for s, n, _, _ in items], axis=0).astype(np.int64)
    types = np.concatenate([s["types"][:nr] for s, _, nr, _ in items], axis=0)
    raw = np.concatenate([s["raw"][:nr] for s, _, nr, _ in items], axis=0)
    rel = np.concatenate([s["rel"][:nr] for s, _, nr, _ in items], axis=0)
    edges_parts = [s["edges"][:ne] for s, _, _, ne in items if ne > 0]
    edges = np.concatenate(edges_parts, axis=0) if edges_parts else np.zeros((0, 3), np.int16)
    cond = np.concatenate([s["cond"][:n] for s, n, _, _ in items], axis=0)
    history = np.concatenate([s["history"][:n] for s, n, _, _ in items], axis=0)
    edges_n = np.concatenate([np.diff(s["edge0"][: n + 1]) for s, n, _, _ in items], axis=0)
    blk = SampleBlock(types, raw, rel, edges, cond, counts, history)
    blk.set_edge_counts(edges_n)
    return blk


class _BatchedGpuOwner:
    """Single GPU owner executing unified large-batch CUDA-graphed forwards with double-buffered staging."""

    def __init__(
        self,
        net: SpireNet,
        tok: Tokenizer,
        device: torch.device,
        *,
        compile_model: bool = False,
        max_graphs: int = 64,
    ) -> None:
        self.net = net.eval()
        self.tok = tok
        self.device = device
        self.cuda = device.type == "cuda"
        fwd = torch.compile(net, dynamic=True).eval() if compile_model and self.cuda else net
        self.runner = GraphRunner(fwd, tok, max_graphs=max_graphs) if self.cuda else None  # type: ignore[arg-type]
        self._caps: dict[tuple[int, int], BatchShape] = {}
        self._staging: dict[BatchShape, list[dict[str, Any]]] = {}

    def _grow_shape(self, need: BatchShape) -> BatchShape:
        assert self.runner is not None
        key = (need.batch, need.tokens)
        cap = self._caps.get(key)
        if cap is None or not cap.fits(need):
            if cap is not None:
                self.runner.graphs.pop(cap, None)
                self._staging.pop(cap, None)
            cap = need if cap is None else BatchShape(*(max(a, b) for a, b in zip(cap.astuple(), need.astuple())))
            self._caps[key] = cap
            self._staging.setdefault(cap, [])
        return cap

    def _new_stage(self, shape: BatchShape) -> dict[str, Any]:
        layout, size = packed_layout(shape, self.tok.width, 0)
        buf = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        views = packed_views(buf, layout)
        return {
            "_buf": buf,
            "_np": {k: v.numpy() for k, v in views.items()},
            "_out": torch.empty((shape.batch, shape.actions + 1), dtype=torch.float32, pin_memory=True),
        }

    def launch_block(self, blk: SampleBlock) -> tuple[Any, int, int]:
        """Collate ``blk`` into pinned staging via contiguous ``collate_encoded_into``, replay CUDA graph,
        enqueue async D2H copy. Returns ``(handle, collate_ns, launch_ns)``."""
        t0 = time.perf_counter_ns()
        n = len(blk)
        enc = EncodedBatch(
            blk.types,
            blk.raw,
            blk.rel,
            blk.edges,
            blk.cond,
            blk.counts,
            blk.row0,
            blk.edge0,
            None,
            np.zeros(0, np.int32),
            np.zeros(n, np.int64),
            np.zeros(n, np.int32),
        )
        enc.history = blk.history
        if self.runner is None:
            batch = self.tok.collate_encoded(enc, 0, n)
            t1 = time.perf_counter_ns()
            with torch.inference_mode():
                o = self.net(batch)
                lv = torch.cat([o["logits"].float(), o["value"].float()[:, None]], 1).numpy()
            return (lv, None, None, None), t1 - t0, time.perf_counter_ns() - t1

        nat = self.tok.shape_encoded(enc, 0, n)
        shape = self._grow_shape(self.runner.pad_shape(nat))
        free = self._staging.get(shape)
        stage = free.pop() if free else self._new_stage(shape)
        self.tok.collate_encoded_into(enc, 0, n, shape, stage["_np"], nat=nat)
        t1 = time.perf_counter_ns()
        dev = self.runner.run_packed(stage["_buf"], shape, n)
        host = stage["_out"][:n]
        host.copy_(dev, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record()
        return (host, ev, shape, stage), t1 - t0, time.perf_counter_ns() - t1

    def finish_block(self, handle: Any) -> tuple[np.ndarray, int]:
        host, ev, shape, stage = handle
        t0 = time.perf_counter_ns()
        if ev is not None:
            ev.synchronize()
        wait_ns = time.perf_counter_ns() - t0
        lv = host.numpy() if isinstance(host, torch.Tensor) else host
        arr = lv.copy() if stage is not None else lv
        if stage is not None and shape is not None:
            free = self._staging.get(shape)
            if free is not None:
                free.append(stage)
        return arr, wait_ns


def _owner_server_main(
    vocab_path: str | None,
    preset: str,
    device_str: str,
    compile_model: bool,
    server_batch: int,
    max_wait_us: float,
    server_inflight: int,
    layout_d: dict[str, int],
    shm_names: list[list[str]],
    req_conns: list[Connection],
    resp_conns: list[Connection],
    control_conn: Connection,
) -> None:
    """Dedicated GPU Inference Owner process serving W CPU workers over SHM."""
    torch.set_num_threads(2)
    device = torch.device(device_str)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if compile_model:
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)

    vocab = Vocab.load(vocab_path) if vocab_path else Vocab(make_synthetic_vocab())
    tok = make_tokenizer(vocab)
    torch.manual_seed(0)
    net = SpireNet(tok.layout, get_model_config(preset)).to(device).eval()
    owner = _BatchedGpuOwner(net, tok, device, compile_model=compile_model)

    layout = _ShmSlotLayout.from_dict(layout_d)
    shms: list[list[SharedMemory]] = []
    slots: list[list[dict[str, np.ndarray]]] = []
    for w_names in shm_names:
        w_shms: list[SharedMemory] = []
        w_slots: list[dict[str, np.ndarray]] = []
        for nm in w_names:
            sm = SharedMemory(name=nm, create=False)
            w_shms.append(sm)
            w_slots.append(layout.views(sm.buf))
        shms.append(w_shms)
        slots.append(w_slots)

    conn_to_w = {c: i for i, c in enumerate(req_conns)}
    control_conn.send("ready")

    # Stats accumulated only after "measure_start" message from parent
    measuring = False
    srv_batches = 0
    srv_frames = 0
    collect_ns = 0
    merge_ns = 0
    collate_ns = 0
    launch_ns = 0
    gpu_wait_ns = 0
    reply_ns = 0
    batch_sizes: list[int] = []
    inflight: deque[tuple[Any, list[tuple[int, int, int]]]] = deque()

    def flush_one() -> None:
        nonlocal gpu_wait_ns, reply_ns
        handle, meta_list = inflight.popleft()
        lv, w_ns = owner.finish_block(handle)
        t_rep0 = time.perf_counter_ns()
        n_cols = lv.shape[1]
        off = 0
        for wid, sid, n_fr in meta_list:
            slots[wid][sid]["lv"][:n_fr, :n_cols] = lv[off : off + n_fr]
            resp_conns[wid].send((sid, n_fr, n_cols - 1))
            off += n_fr
        t_rep1 = time.perf_counter_ns()
        if measuring:
            gpu_wait_ns += w_ns
            reply_ns += t_rep1 - t_rep0

    try:
        pending_reqs: list[tuple[int, int, int, int, int]] = []
        wait_s = max_wait_us / 1e6
        stop = False
        while not stop:
            # Check control channel non-blocking
            while control_conn.poll(0.0):
                cmd = control_conn.recv()
                if cmd == "measure_start":
                    while inflight:
                        flush_one()
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    measuring = True
                    srv_batches = srv_frames = 0
                    collect_ns = merge_ns = collate_ns = launch_ns = gpu_wait_ns = reply_ns = 0
                    batch_sizes.clear()
                elif cmd == "stop":
                    stop = True
                    break
            if stop:
                break

            # Collect worker submissions up to server_batch
            t_col0 = time.perf_counter_ns()
            total_fr = sum(r[2] for r in pending_reqs)
            if total_fr < server_batch:
                timeout = 0.002 if not pending_reqs else wait_s
                deadline = time.perf_counter() + timeout
                while total_fr < server_batch:
                    # First drain anything immediately readable
                    ready_conns = mp_wait(req_conns, timeout=0.0)
                    if not ready_conns:
                        if pending_reqs:
                            rem = deadline - time.perf_counter()
                            if rem <= 0.0:
                                break
                            ready_conns = mp_wait(req_conns, timeout=rem)
                            if not ready_conns:
                                break
                        else:
                            # If we have an inflight GPU batch finished, reply first!
                            if inflight:
                                h0 = inflight[0][0]
                                if h0[1] is None or h0[1].query():
                                    flush_one()
                                    continue
                            ready_conns = mp_wait([control_conn, *req_conns], timeout=0.002)
                            if control_conn in ready_conns or not ready_conns:
                                break
                    for c in ready_conns:
                        if c is control_conn:
                            continue
                        wid = conn_to_w[c]
                        while c.poll(0.0):
                            sid, n_fr, n_rows, n_edges = c.recv()
                            pending_reqs.append((wid, sid, n_fr, n_rows, n_edges))
                            total_fr += n_fr
            t_col1 = time.perf_counter_ns()

            if not pending_reqs:
                if inflight:
                    flush_one()
                continue

            # Split off up to server_batch frames cleanly along worker request boundaries
            take: list[tuple[int, int, int, int, int]] = []
            take_fr = 0
            rest: list[tuple[int, int, int, int, int]] = []
            for req in pending_reqs:
                if take and take_fr + req[2] > server_batch:
                    rest.append(req)
                else:
                    take.append(req)
                    take_fr += req[2]
            pending_reqs = rest

            # If server GPU queue is full, finish oldest batch before launching next
            if len(inflight) >= server_inflight:
                flush_one()

            t_m0 = time.perf_counter_ns()
            blk = _merge_slots_to_block([(slots[w][s], n, nr, ne) for w, s, n, nr, ne in take])
            t_m1 = time.perf_counter_ns()
            handle, c_ns, l_ns = owner.launch_block(blk)
            inflight.append((handle, [(w, s, n) for w, s, n, _, _ in take]))

            if measuring:
                srv_batches += 1
                srv_frames += take_fr
                batch_sizes.append(take_fr)
                collect_ns += t_col1 - t_col0
                merge_ns += t_m1 - t_m0
                collate_ns += c_ns
                launch_ns += l_ns

            # Proactively flush oldest if already complete
            if inflight and (inflight[0][0][1] is None or inflight[0][0][1].query()):
                flush_one()

        while inflight:
            flush_one()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        control_conn.send({
            "server_batches": srv_batches,
            "server_frames": srv_frames,
            "mean_server_batch": round(float(np.mean(batch_sizes)), 1) if batch_sizes else 0.0,
            "collect_us_per_dec": round(collect_ns / 1e3 / max(1, srv_frames), 2),
            "merge_us_per_dec": round(merge_ns / 1e3 / max(1, srv_frames), 2),
            "collate_us_per_dec": round(collate_ns / 1e3 / max(1, srv_frames), 2),
            "launch_us_per_dec": round(launch_ns / 1e3 / max(1, srv_frames), 2),
            "gpu_wait_us_per_dec": round(gpu_wait_ns / 1e3 / max(1, srv_frames), 2),
            "reply_us_per_dec": round(reply_ns / 1e3 / max(1, srv_frames), 2),
            "captures": owner.runner.captures if owner.runner is not None else 0,
            "server_cuda_mem_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else 0.0,
        })
    finally:
        for w_shms in shms:
            for sm in w_shms:
                sm.close()


def _sample_numpy_local(logits: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Host-side Gumbel-max sampling identical to ``TorchPolicy._sample_all`` (T=1.0, no exploration)."""
    legal = np.isfinite(logits)
    zm = np.where(legal, logits, -np.inf)
    mx = zm.max(1, keepdims=True)
    e = np.where(legal, np.exp(zm - mx), 0.0)
    logp_all = np.where(legal, zm - mx - np.log(e.sum(1, keepdims=True)), 0.0)
    g = -np.log(-np.log(rng.random(logits.shape).clip(1e-12, 1.0 - 1e-7)))
    a = np.where(legal, zm + g, -np.inf).argmax(1)
    return a, logp_all[np.arange(len(a)), a]


def _owner_worker_main(
    worker_id: int,
    pool_path: str,
    batch_size: int,
    worker_inflight: int,
    host_overhead_us: float,
    layout_d: dict[str, int],
    shm_names: list[str],
    req_conn: Connection,
    resp_conn: Connection,
    warmup_s: float,
    duration_s: float,
    ready_q: Any,
    go_ev: Any,
    result_q: Any,
) -> None:
    """CPU-only actor worker sending encoded batches to the GPU Inference Owner over SharedMemory."""
    torch.set_num_threads(1)
    blk = load_pool(Path(pool_path))
    batches = _block_to_encoded_batches(blk, batch_size)
    tok_per_batch = [int(b.counts[:, 0].sum()) for b in batches]
    layout = _ShmSlotLayout.from_dict(layout_d)
    shms = [SharedMemory(name=nm, create=False) for nm in shm_names]
    slots = [layout.views(sm.buf) for sm in shms]
    rng = np.random.default_rng(worker_id + 100)

    def run_window(seconds: float, record: bool) -> dict[str, Any]:
        free_slots: deque[int] = deque(range(worker_inflight))
        inflight_meta: dict[int, tuple[int, int, int]] = {}
        t_start = time.perf_counter()
        t_end = t_start + seconds
        k = worker_id % len(batches)
        decisions = 0
        total_tokens = 0
        n_batches = 0
        pack_ns = 0
        ipc_wait_ns = 0
        sample_ns = 0
        lat_ms: list[float] = []
        overhead_ns = int(host_overhead_us * batch_size * 1e3)

        while time.perf_counter() < t_end:
            while free_slots:
                if overhead_ns > 0:
                    _busy_wait_ns(overhead_ns)
                sid = free_slots.popleft()
                enc = batches[k]
                tk = tok_per_batch[k]
                k = (k + 1) % len(batches)
                t0 = time.perf_counter_ns()
                n_fr, n_rows, n_edges = _pack_encoded_into_slot(enc, slots[sid])
                req_conn.send((sid, n_fr, n_rows, n_edges))
                t1 = time.perf_counter_ns()
                if record:
                    pack_ns += t1 - t0
                inflight_meta[sid] = (n_fr, tk, t0)

            tw0 = time.perf_counter_ns()
            sid, n_fr, n_act = resp_conn.recv()
            tw1 = time.perf_counter_ns()
            lv = slots[sid]["lv"][:n_fr, : n_act + 1]
            _sample_numpy_local(lv[:, :n_act], rng)
            ts1 = time.perf_counter_ns()
            _, tk, t0 = inflight_meta.pop(sid)
            free_slots.append(sid)
            if record:
                decisions += n_fr
                total_tokens += tk
                n_batches += 1
                ipc_wait_ns += tw1 - tw0
                sample_ns += ts1 - tw1
                lat_ms.append((ts1 - t0) / 1e6)

        while inflight_meta:
            tw0 = time.perf_counter_ns()
            sid, n_fr, n_act = resp_conn.recv()
            tw1 = time.perf_counter_ns()
            lv = slots[sid]["lv"][:n_fr, : n_act + 1]
            _sample_numpy_local(lv[:, :n_act], rng)
            ts1 = time.perf_counter_ns()
            _, tk, t0 = inflight_meta.pop(sid)
            free_slots.append(sid)
            if record:
                decisions += n_fr
                total_tokens += tk
                n_batches += 1
                ipc_wait_ns += tw1 - tw0
                sample_ns += ts1 - tw1
                lat_ms.append((ts1 - t0) / 1e6)

        elapsed = max(1e-9, time.perf_counter() - t_start)
        return {
            "worker_id": worker_id,
            "decisions": decisions,
            "tokens": total_tokens,
            "batches": n_batches,
            "elapsed_s": elapsed,
            "dec_per_s": decisions / elapsed,
            "shm_pack_us_per_dec": pack_ns / 1e3 / max(1, decisions),
            "ipc_wait_us_per_dec": ipc_wait_ns / 1e3 / max(1, decisions),
            "sample_us_per_dec": sample_ns / 1e3 / max(1, decisions),
            "batch_lat_ms_p50": float(np.percentile(lat_ms, 50)) if lat_ms else 0.0,
            "batch_lat_ms_p99": float(np.percentile(lat_ms, 99)) if lat_ms else 0.0,
        }

    try:
        run_window(max(0.5, warmup_s), record=False)
        ready_q.put(worker_id)
        go_ev.wait()
        stats = run_window(duration_s, record=True)
        result_q.put(stats)
    finally:
        for sm in shms:
            sm.close()


def run_owner_arm(
    pool_path: Path,
    blk_ref: SampleBlock,
    tok: Tokenizer,
    vocab_path: str | None,
    *,
    preset: str,
    device: str,
    workers: int,
    worker_batch: int,
    server_batch: int,
    worker_inflight: int,
    server_inflight: int,
    max_wait_us: float,
    compile_model: bool,
    warmup_s: float,
    duration_s: float,
    host_overhead_us: float,
) -> dict[str, Any]:
    max_rows_per_frame = int(blk_ref.counts.sum(1).max())
    max_edges_per_frame = max(1, int(np.diff(blk_ref.edge0).max()))
    max_actions = max(64, int(blk_ref.counts[:, 3].max()))
    # Round max_actions up to next power-of-2 >= 64 (matches GraphRunner padding)
    p2a = 64
    while p2a < max_actions:
        p2a *= 2
    layout = _ShmSlotLayout(
        max_batch=worker_batch,
        max_rows=worker_batch * max_rows_per_frame + 64,
        max_edges=worker_batch * max_edges_per_frame + 64,
        width=tok.width,
        hist_w=history_width(tok.width),
        max_actions=p2a,
    )

    ctx = mp.get_context("spawn")
    all_shms: list[SharedMemory] = []
    shm_names: list[list[str]] = []
    req_srv: list[Connection] = []
    req_wrk: list[Connection] = []
    resp_srv: list[Connection] = []
    resp_wrk: list[Connection] = []
    ctrl_parent, ctrl_srv = ctx.Pipe(duplex=True)
    ready_q = ctx.Queue()
    go_ev = ctx.Event()
    result_q = ctx.Queue()

    try:
        for _ in range(workers):
            w_names: list[str] = []
            for _ in range(worker_inflight):
                sm = SharedMemory(create=True, size=layout.nbytes)
                all_shms.append(sm)
                w_names.append(sm.name)
            shm_names.append(w_names)
            r_rx, r_tx = ctx.Pipe(duplex=False)
            p_rx, p_tx = ctx.Pipe(duplex=False)
            req_srv.append(r_rx)
            req_wrk.append(r_tx)
            resp_wrk.append(p_rx)
            resp_srv.append(p_tx)

        srv = ctx.Process(
            target=_owner_server_main,
            args=(
                vocab_path,
                preset,
                device,
                compile_model,
                server_batch,
                max_wait_us,
                server_inflight,
                layout.as_dict(),
                shm_names,
                req_srv,
                resp_srv,
                ctrl_srv,
            ),
            name=f"owner-srv-b{server_batch}",
        )
        srv.start()
        assert ctrl_parent.recv() == "ready"

        w_procs = [
            ctx.Process(
                target=_owner_worker_main,
                args=(
                    w,
                    str(pool_path),
                    worker_batch,
                    worker_inflight,
                    host_overhead_us,
                    layout.as_dict(),
                    shm_names[w],
                    req_wrk[w],
                    resp_wrk[w],
                    warmup_s,
                    duration_s,
                    ready_q,
                    go_ev,
                    result_q,
                ),
                name=f"owner-w{w}",
            )
            for w in range(workers)
        ]
        for p in w_procs:
            p.start()

        try:
            _wait_queue(ready_q, workers, [srv, *w_procs], timeout=300.0)
            ctrl_parent.send("measure_start")
            t0 = time.perf_counter()
            go_ev.set()
            rows = _wait_queue(result_q, workers, [srv, *w_procs], timeout=max(120.0, duration_s * 5 + 60.0))
            wall_s = time.perf_counter() - t0
        finally:
            for p in w_procs:
                p.join(timeout=15)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=5)
            ctrl_parent.send("stop")
            srv_stats = ctrl_parent.recv() if ctrl_parent.poll(30.0) else {}
            srv.join(timeout=15)
            if srv.is_alive():
                srv.terminate()
                srv.join(timeout=5)

        assert srv.exitcode == 0, f"owner server exited with {srv.exitcode}"
        for p in w_procs:
            assert p.exitcode == 0, f"{p.name} exited with {p.exitcode}"

        total_dec = sum(r["decisions"] for r in rows)
        agg_dec_s = sum(r["dec_per_s"] for r in rows)
        agg_tok_s = sum(r["tokens"] / r["elapsed_s"] for r in rows)
        return {
            "arm": f"owner-b{server_batch}",
            "workers": workers,
            "worker_batch": worker_batch,
            "server_batch": server_batch,
            "worker_inflight": worker_inflight,
            "server_inflight": server_inflight,
            "compile": compile_model,
            "wall_s": round(wall_s, 3),
            "total_decisions": total_dec,
            "decisions_per_s": round(agg_dec_s, 1),
            "m_tokens_per_s": round(agg_tok_s / 1e6, 3),
            "shm_pack_us_per_dec": round(float(np.mean([r["shm_pack_us_per_dec"] for r in rows])), 2),
            "ipc_wait_us_per_dec": round(float(np.mean([r["ipc_wait_us_per_dec"] for r in rows])), 2),
            "sample_us_per_dec": round(float(np.mean([r["sample_us_per_dec"] for r in rows])), 2),
            "batch_lat_ms_p50": round(float(np.mean([r["batch_lat_ms_p50"] for r in rows])), 3),
            "batch_lat_ms_p99": round(float(np.max([r["batch_lat_ms_p99"] for r in rows])), 3),
            "total_cuda_mem_mb": srv_stats.get("server_cuda_mem_mb", 0.0),
            "server": srv_stats,
        }
    finally:
        for sm in all_shms:
            try:
                sm.close()
            finally:
                try:
                    sm.unlink()
                except FileNotFoundError:
                    pass


# =========================================================================== Arm 3: Single-process ceiling + optional Rust NativeBatch


def run_ceiling_arm(
    blk: SampleBlock,
    tok: Tokenizer,
    *,
    preset: str,
    device_str: str,
    batch_sizes: Sequence[int],
    max_inflight: int,
    compile_model: bool,
    warmup_s: float,
    duration_s: float,
) -> dict[str, Any]:
    """Single-process zero-IPC large-batch GPU throughput sweep (hardware ceiling for in-process Rust NativeBatch)."""
    device = torch.device(device_str)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    if compile_model:
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)

    torch.manual_seed(0)
    net = SpireNet(tok.layout, get_model_config(preset)).to(device).eval()
    policy = TorchPolicy(
        net,
        tok,
        mode="sample",
        temperature=1.0,
        use_graphs=(device.type == "cuda"),
        seed=0,
        compile_model=compile_model,
    )
    sweep: dict[str, Any] = {}
    try:
        for bs in batch_sizes:
            batches = _block_to_encoded_batches(blk, bs)
            n_acts = [b.counts[:, 3].astype(np.int64) for b in batches]
            toks = [int(b.counts[:, 0].sum()) for b in batches]

            def _run(secs: float, rec: bool) -> dict[str, Any]:
                inf: deque[tuple[Any, int, int, int]] = deque()
                t0 = time.perf_counter()
                tend = t0 + secs
                k = 0
                dec = tot_tok = nb = c_ns = w_ns = 0
                lats: list[float] = []
                while time.perf_counter() < tend:
                    while len(inf) < max_inflight:
                        b, na, tk = batches[k], n_acts[k], toks[k]
                        k = (k + 1) % len(batches)
                        ts = time.perf_counter_ns()
                        inf.append((policy.launch_encoded(b, 0, len(b), na), len(b), tk, ts))
                    h, n_fr, tk, ts = inf.popleft()
                    out = policy.finish(h)
                    dt = time.perf_counter_ns() - ts
                    if rec:
                        dec += n_fr
                        tot_tok += tk
                        nb += 1
                        c_ns += out.collate_ns
                        w_ns += out.wait_ns
                        lats.append(dt / 1e6)
                while inf:
                    h, n_fr, tk, ts = inf.popleft()
                    out = policy.finish(h)
                    dt = time.perf_counter_ns() - ts
                    if rec:
                        dec += n_fr
                        tot_tok += tk
                        nb += 1
                        c_ns += out.collate_ns
                        w_ns += out.wait_ns
                        lats.append(dt / 1e6)
                el = max(1e-9, time.perf_counter() - t0)
                return {
                    "batch_size": bs,
                    "decisions": dec,
                    "decisions_per_s": round(dec / el, 1),
                    "m_tokens_per_s": round(tot_tok / el / 1e6, 3),
                    "collate_us_per_dec": round(c_ns / 1e3 / max(1, dec), 2),
                    "gpu_wait_us_per_dec": round(w_ns / 1e3 / max(1, dec), 2),
                    "batch_lat_ms_p50": round(float(np.percentile(lats, 50)), 3) if lats else 0.0,
                    "batch_lat_ms_p99": round(float(np.percentile(lats, 99)), 3) if lats else 0.0,
                }

            _run(max(0.4, min(warmup_s, 1.5)), False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            sweep[f"b{bs}"] = _run(max(1.0, min(duration_s, 8.0)), True)
    finally:
        mem_mb = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else 0.0
        caps = policy.runner.captures if policy.runner is not None else 0
        policy.close()
        del net, policy
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return {
        "arm": "ceiling",
        "compile": compile_model,
        "max_inflight": max_inflight,
        "cuda_mem_mb": mem_mb,
        "captures": caps,
        "sweep": sweep,
    }


def run_rust_native_arm(
    so_path: Path,
    vocab: Vocab,
    tok: Tokenizer,
    *,
    preset: str,
    device_str: str,
    n_envs: int,
    threads: int,
    character: str,
    ascension: int,
    compile_model: bool,
    warmup_s: float,
    duration_s: float,
) -> dict[str, Any]:
    """Optional live end-to-end Arm 3: Cut #42 Rust ``NativeBatch`` in-process + 19M GPU inference (zero pipes)."""
    from spire.native_batch import RESET, STEP, NativeBatch, Request
    from spire.proto import encode_reset

    device = torch.device(device_str)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    torch.manual_seed(0)
    net = SpireNet(tok.layout, get_model_config(preset)).to(device).eval()
    policy = TorchPolicy(
        net,
        tok,
        mode="sample",
        temperature=1.0,
        use_graphs=(device.type == "cuda"),
        seed=0,
        compile_model=compile_model,
    )
    char_id = vocab.id("character", character)
    flags = reset_flags_for(True, calc=True, map_in_combat=True)

    def _reset_payload(seed_int: int) -> bytes:
        wire = encode_reset(ResetCmd((char_id,), ascension, seed_int, flags=flags))
        return wire[4:] if len(wire) == 68 else wire

    nb = NativeBatch(so_path, threads=threads)
    handles: list[int] = []
    step_ids: list[int] = []
    frames: list[Any] = []
    seed_counter = 1000
    try:
        res0 = nb.execute(Request(RESET, data=_reset_payload(seed_counter + i)) for i in range(n_envs))
        seed_counter += n_envs
        for r in res0:
            r.checked()
            fr = parse_frame(r.frames[-1])
            handles.append(r.handle)
            step_ids.append(fr.step_id)
            frames.append(fr)

        def _loop(secs: float, record: bool) -> dict[str, Any]:
            t0 = time.perf_counter()
            tend = t0 + secs
            nonlocal seed_counter
            dec = tot_tok = 0
            rust_ns = parse_ns = enc_ns = gpu_ns = 0
            while time.perf_counter() < tend:
                te0 = time.perf_counter_ns()
                enc = tok.encode_batch(frames, sort=True)
                te1 = time.perf_counter_ns()
                order = enc.order.tolist() if enc.order is not None else list(range(len(frames)))
                n_act = enc.counts[:, 3].astype(np.int64)
                tg0 = time.perf_counter_ns()
                h = policy.launch_encoded(enc, 0, len(enc), n_act)
                out = policy.finish(h)
                tg1 = time.perf_counter_ns()
                # Map actions back to env order
                actions = np.empty(len(frames), np.int64)
                actions[order] = out.actions
                tr0 = time.perf_counter_ns()
                results = nb.step_batch([(handles[i], int(actions[i]), step_ids[i]) for i in range(n_envs)])
                tr1 = time.perf_counter_ns()
                tp0 = time.perf_counter_ns()
                to_reset: list[int] = []
                for i, r in enumerate(results):
                    if r.status < 0 or not r.frames:
                        to_reset.append(i)
                        continue
                    fr = parse_frame(r.frames[-1])
                    if fr.is_terminal or fr.is_error or fr.overflow:
                        to_reset.append(i)
                    else:
                        step_ids[i] = fr.step_id
                        frames[i] = fr
                if to_reset:
                    nb.release_batch([handles[i] for i in to_reset])
                    rr = nb.execute(Request(RESET, data=_reset_payload(seed_counter + k)) for k in range(len(to_reset)))
                    seed_counter += len(to_reset)
                    for i, r in zip(to_reset, rr):
                        r.checked()
                        fr = parse_frame(r.frames[-1])
                        handles[i] = r.handle
                        step_ids[i] = fr.step_id
                        frames[i] = fr
                tp1 = time.perf_counter_ns()
                if record:
                    dec += n_envs
                    tot_tok += int(enc.counts[:, 0].sum())
                    enc_ns += te1 - te0
                    gpu_ns += tg1 - tg0
                    rust_ns += tr1 - tr0
                    parse_ns += tp1 - tp0
            el = max(1e-9, time.perf_counter() - t0)
            return {
                "arm": "rust-native-inproc",
                "n_envs": n_envs,
                "threads": threads,
                "decisions": dec,
                "decisions_per_s": round(dec / el, 1),
                "m_tokens_per_s": round(tot_tok / el / 1e6, 3),
                "rust_step_us_per_dec": round(rust_ns / 1e3 / max(1, dec), 2),
                "parse_reset_us_per_dec": round(parse_ns / 1e3 / max(1, dec), 2),
                "encode_us_per_dec": round(enc_ns / 1e3 / max(1, dec), 2),
                "gpu_total_us_per_dec": round(gpu_ns / 1e3 / max(1, dec), 2),
            }

        _loop(max(1.0, warmup_s), False)
        return _loop(duration_s, True)
    finally:
        nb.release_batch(handles)
        nb.close()
        policy.close()


# =========================================================================== CLI & summary


def _print_summary(report: dict[str, Any]) -> None:
    arms = report["results"]
    base_dps = arms.get("baseline", {}).get("decisions_per_s")
    print("\n=== ACTOR INFERENCE BENCHMARK SUMMARY ===", flush=True)
    print(f"Model: {report['preset']} ({report['n_params']:,} params) | Device: {report['device']} | "
          f"Pool mean tokens: {report['pool']['mean_tokens']} (buckets: {report['pool']['buckets']})", flush=True)
    print(f"{'Arm':<20} {'Dec/s':>10} {'Mtok/s':>8} {'vs Base':>8} {'p50 ms':>8} {'p99 ms':>8} {'VRAM MB':>9}", flush=True)
    print("-" * 78, flush=True)
    for name, r in arms.items():
        if name == "ceiling":
            for bkey, sr in r["sweep"].items():
                ratio = f"{sr['decisions_per_s'] / base_dps:.2f}x" if base_dps else "-"
                print(
                    f"{'ceiling-' + bkey:<20} {sr['decisions_per_s']:>10.1f} {sr['m_tokens_per_s']:>8.3f} "
                    f"{ratio:>8} {sr['batch_lat_ms_p50']:>8.3f} {sr['batch_lat_ms_p99']:>8.3f} {r['cuda_mem_mb']:>9.1f}",
                    flush=True,
                )
        else:
            dps = r["decisions_per_s"]
            ratio = f"{dps / base_dps:.2f}x" if base_dps else "-"
            vram = r.get("total_cuda_mem_mb", r.get("cuda_mem_mb", 0.0))
            print(
                f"{name:<20} {dps:>10.1f} {r['m_tokens_per_s']:>8.3f} {ratio:>8} "
                f"{r.get('batch_lat_ms_p50', 0.0):>8.3f} {r.get('batch_lat_ms_p99', 0.0):>8.3f} {vram:>9.1f}",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-leader RTX 5090 acting-side inference benchmark (fool-80-1123 §4).")
    ap.add_argument("--preset", default="19m", help="Model preset: tiny, 2.5m, 4m, 19m (default: 19m)")
    ap.add_argument("--device", default="cuda:0", help="Target GPU device (default: cuda:0)")
    ap.add_argument("--workers", type=int, default=8, help="Actor worker processes (default: 8)")
    ap.add_argument("--worker-batch", type=int, default=57, help="Frames per worker submission (default: 57)")
    ap.add_argument("--worker-inflight", type=int, default=2, help="In-flight batches per worker (default: 2)")
    ap.add_argument("--server-batches", type=int, nargs="+", default=[128, 256, 512], help="Arm 2 owner target batches")
    ap.add_argument("--server-inflight", type=int, default=2, help="Arm 2 owner double-buffered GPU batches")
    ap.add_argument("--server-wait-us", type=float, default=250.0, help="Arm 2 max micro-batch aggregation wait (us)")
    ap.add_argument("--ceiling-batches", type=int, nargs="+", default=[64, 128, 256, 512], help="Arm 3 batch sweep")
    ap.add_argument("--duration", type=float, default=15.0, help="Measurement window per arm in seconds (default: 15)")
    ap.add_argument("--warmup", type=float, default=3.0, help="Warm-up window per arm in seconds (default: 3)")
    ap.add_argument("--host-overhead-us", type=float, default=0.0,
                    help="Optional simulated CPU/pipe overhead per decision (us) in workers (default: 0)")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on inference forward")
    ap.add_argument("--target-tokens", type=int, default=110, help="Target mean tokens/frame for synthetic pool")
    ap.add_argument("--vocab", default=None, help="Optional real vocab.json path (for real ExIt shards / Rust .so)")
    ap.add_argument("--exit-shard", default=None, help="Optional real ExIt .pt shard for real STS2 frame workload")
    ap.add_argument("--native-batch-so", default=None, help="Optional Cut #42 libfast_native_runtime.so for live Arm 3")
    ap.add_argument("--native-envs", type=int, default=512, help="In-process Rust envs for live Arm 3 (default: 512)")
    ap.add_argument("--native-batch-threads", type=int, default=16, help="Rust BatchPool threads (default: 16)")
    ap.add_argument("--character", default="SILENT", help="Character for live Rust Arm 3")
    ap.add_argument("--ascension", type=int, default=10, help="Ascension for live Rust Arm 3")
    ap.add_argument("--arms", nargs="+", default=["baseline", "owner", "ceiling"],
                    choices=["baseline", "mps", "owner", "ceiling", "rust"])
    ap.add_argument("--json-out", default=None, help="Optional path to write full JSON report")
    args = ap.parse_args()

    dev = torch.device(args.device)
    if dev.type == "cuda":
        assert torch.cuda.is_available(), "CUDA requested but unavailable"
        gpu_name = torch.cuda.get_device_name(dev)
    else:
        gpu_name = "cpu"

    vocab = Vocab.load(args.vocab) if args.vocab else Vocab(make_synthetic_vocab())
    tok = make_tokenizer(vocab)
    mcfg = get_model_config(args.preset)
    n_params = SpireNet(tok.layout, mcfg).n_params
    blk, pool_meta = build_workload_pool(
        vocab,
        tok,
        pool_size=max(512, max(args.ceiling_batches) * 2),
        target_tokens=args.target_tokens,
        exit_shard=args.exit_shard,
    )

    report: dict[str, Any] = {
        "preset": args.preset,
        "n_params": n_params,
        "device": args.device,
        "gpu_name": gpu_name,
        "compile": args.compile,
        "host_overhead_us": args.host_overhead_us,
        "pool": pool_meta,
        "results": {},
    }

    with tempfile.TemporaryDirectory(prefix="bench-actor-") as td:
        pool_path = Path(td) / "pool.npz"
        save_pool(pool_path, blk)

        for arm in args.arms:
            if arm in ("baseline", "mps"):
                res = run_multiprocess_gpu_arm(
                    arm,
                    pool_path,
                    args.vocab,
                    preset=args.preset,
                    device=args.device,
                    workers=args.workers,
                    worker_batch=args.worker_batch,
                    max_inflight=args.worker_inflight,
                    compile_model=args.compile,
                    warmup_s=args.warmup,
                    duration_s=args.duration,
                    host_overhead_us=args.host_overhead_us,
                )
                report["results"][arm] = res
            elif arm == "owner":
                for sb in args.server_batches:
                    res = run_owner_arm(
                        pool_path,
                        blk,
                        tok,
                        args.vocab,
                        preset=args.preset,
                        device=args.device,
                        workers=args.workers,
                        worker_batch=args.worker_batch,
                        server_batch=sb,
                        worker_inflight=args.worker_inflight,
                        server_inflight=args.server_inflight,
                        max_wait_us=args.server_wait_us,
                        compile_model=args.compile,
                        warmup_s=args.warmup,
                        duration_s=args.duration,
                        host_overhead_us=args.host_overhead_us,
                    )
                    report["results"][res["arm"]] = res
            elif arm == "ceiling":
                res = run_ceiling_arm(
                    blk,
                    tok,
                    preset=args.preset,
                    device_str=args.device,
                    batch_sizes=args.ceiling_batches,
                    max_inflight=args.worker_inflight,
                    compile_model=args.compile,
                    warmup_s=args.warmup,
                    duration_s=args.duration,
                )
                report["results"]["ceiling"] = res
            elif arm == "rust":
                assert args.native_batch_so, "--arms rust requires --native-batch-so /path/to/libfast_native_runtime.so"
                res = run_rust_native_arm(
                    Path(args.native_batch_so),
                    vocab,
                    tok,
                    preset=args.preset,
                    device_str=args.device,
                    n_envs=args.native_envs,
                    threads=args.native_batch_threads,
                    character=args.character,
                    ascension=args.ascension,
                    compile_model=args.compile,
                    warmup_s=args.warmup,
                    duration_s=args.duration,
                )
                report["results"]["rust"] = res

    _print_summary(report)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
