"""Smoke and correctness tests for ``scripts/bench_actor_inference.py`` and ``scripts/run_bench_actor_mps.sh``."""
from __future__ import annotations

import gc
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

PY_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = PY_ROOT / "scripts"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_actor_inference as bench  # noqa: E402
from spire.actor import TorchPolicy  # noqa: E402
from spire.model import SpireNet  # noqa: E402
from spire.vocab import Vocab, make_synthetic_vocab  # noqa: E402

need_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _cleanup() -> Any:
    yield
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def test_workload_pool_calibration_and_shm_roundtrip(tmp_path: Path) -> None:
    vocab = Vocab(make_synthetic_vocab())
    tok = bench.make_tokenizer(vocab)
    blk, meta = bench.build_workload_pool(vocab, tok, pool_size=64, target_tokens=110, seed=0)
    assert len(blk) == 64
    assert 80.0 <= meta["mean_tokens"] <= 135.0, meta
    p = tmp_path / "pool.npz"
    bench.save_pool(p, blk)
    blk2 = bench.load_pool(p)
    assert len(blk2) == len(blk)
    assert np.array_equal(blk.counts, blk2.counts)
    assert np.array_equal(blk.raw, blk2.raw)

    # Verify SHM pack + merge round-trips identically to original SampleBlock
    enc_batches = bench._block_to_encoded_batches(blk, 16)
    e0, e1 = enc_batches[0], enc_batches[1]
    layout = bench._ShmSlotLayout(
        max_batch=16,
        max_rows=16 * int(blk.counts.sum(1).max()) + 64,
        max_edges=16 * max(1, int(np.diff(blk.edge0).max())) + 64,
        width=tok.width,
        hist_w=blk.history.shape[1],
        max_actions=128,
    )
    buf0 = bytearray(layout.nbytes)
    buf1 = bytearray(layout.nbytes)
    v0, v1 = layout.views(memoryview(buf0)), layout.views(memoryview(buf1))
    n0, nr0, ne0 = bench._pack_encoded_into_slot(e0, v0)
    n1, nr1, ne1 = bench._pack_encoded_into_slot(e1, v1)
    merged = bench._merge_slots_to_block([(v0, n0, nr0, ne0), (v1, n1, nr1, ne1)])
    assert len(merged) == 32
    assert np.array_equal(merged.counts[:16], e0.counts)
    assert np.array_equal(merged.counts[16:], e1.counts)
    assert np.array_equal(merged.raw[:nr0], e0.raw)
    assert np.array_equal(merged.raw[nr0:], e1.raw)


@need_cuda
def test_owner_forward_matches_torch_policy_logits() -> None:
    """Verify Arm 2's ``_BatchedGpuOwner`` produces numerically identical logits/values to ``TorchPolicy``."""
    vocab = Vocab(make_synthetic_vocab())
    tok = bench.make_tokenizer(vocab)
    blk, _ = bench.build_workload_pool(vocab, tok, pool_size=32, target_tokens=110, seed=1)
    enc = bench._block_to_encoded_batches(blk, 32)[0]
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    net = SpireNet(tok.layout, bench.TINY_CFG).to(dev).eval()
    policy = TorchPolicy(net, tok, mode="greedy", use_graphs=True)
    owner = bench._BatchedGpuOwner(net, tok, dev)
    try:
        h_ref = policy.launch_encoded(enc, 0, 32, enc.counts[:, 3].astype(np.int64))
        out_ref = policy.finish(h_ref)
        h_own, _, _ = owner.launch_block(blk)
        lv_own, _ = owner.finish_block(h_own)
        assert out_ref.logits is not None
        n_act = out_ref.logits.shape[1]
        assert lv_own.shape[0] == 32 and lv_own.shape[1] == n_act + 1
        finite = np.isfinite(out_ref.logits)
        assert np.array_equal(finite, np.isfinite(lv_own[:, :n_act]))
        assert np.allclose(out_ref.logits[finite], lv_own[:, :n_act][finite], atol=1e-4, rtol=1e-4)
        assert np.allclose(out_ref.value, lv_own[:, n_act], atol=1e-4, rtol=1e-4)
    finally:
        policy.close()


@need_cuda
def test_arms_baseline_owner_and_ceiling_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test of Arms 0, 2, and 3 on RTX 5090 with tiny model and 2 workers."""
    vocab = Vocab(make_synthetic_vocab())
    tok = bench.make_tokenizer(vocab)
    blk, _ = bench.build_workload_pool(vocab, tok, pool_size=128, target_tokens=110, seed=2)
    pool_path = tmp_path / "pool.npz"
    bench.save_pool(pool_path, blk)

    r0 = bench.run_multiprocess_gpu_arm(
        "baseline",
        pool_path,
        None,
        preset="tiny",
        device="cuda:0",
        workers=2,
        worker_batch=16,
        max_inflight=2,
        compile_model=False,
        warmup_s=0.5,
        duration_s=1.5,
        host_overhead_us=0.0,
    )
    assert r0["decisions_per_s"] > 0 and r0["total_decisions"] > 0 and r0["total_cuda_mem_mb"] > 0

    r2 = bench.run_owner_arm(
        pool_path,
        blk,
        tok,
        None,
        preset="tiny",
        device="cuda:0",
        workers=2,
        worker_batch=16,
        server_batch=32,
        worker_inflight=2,
        server_inflight=2,
        max_wait_us=250.0,
        compile_model=False,
        warmup_s=0.5,
        duration_s=1.5,
        host_overhead_us=0.0,
    )
    assert r2["decisions_per_s"] > 0 and r2["total_decisions"] > 0
    assert r2["server"]["server_batches"] > 0 and r2["server"]["mean_server_batch"] >= 16.0

    r3 = bench.run_ceiling_arm(
        blk,
        tok,
        preset="tiny",
        device_str="cuda:0",
        batch_sizes=[32, 64],
        max_inflight=2,
        compile_model=False,
        warmup_s=0.4,
        duration_s=1.0,
    )
    assert r3["sweep"]["b32"]["decisions_per_s"] > 0 and r3["sweep"]["b64"]["decisions_per_s"] > 0


def test_mps_wrapper_script_safety_invariants() -> None:
    sh = (TOOLS_DIR / "run_bench_actor_mps.sh").read_text(encoding="utf-8")
    assert "CUDA_VISIBLE_DEVICES=" in sh
    assert "CUDA_MPS_PIPE_DIRECTORY=" in sh
    assert "nvidia-cuda-mps-control -d" in sh
    assert "echo quit" in sh
    assert "trap cleanup EXIT" in sh
