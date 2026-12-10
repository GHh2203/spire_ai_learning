"""Standalone 4-GPU multi-replica parity & 19M throughput verification script for 8xRTX 5090.

Usage (on 8xRTX 5090 Linux box):
    PYTHONPATH=/path/to/py python -B scripts/verify_4gpu_replica_parity.py
    PYTHONPATH=/path/to/py python -B scripts/verify_4gpu_replica_parity.py --bench-19m
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, UniformPolicy
from spire.exit_buffer import ExitRecord, save_exit_shard
from spire.learner import Learner, PPOConfig
from spire.model import PRESETS, ModelConfig, SpireNet
from spire.rewards import RoomIds
from spire.rollout import RolloutConfig, RolloutStore, Segment
from spire.schema import reset_flags_for
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Vocab, make_synthetic_vocab

BUCKETS = (20, 28, 40, 64, 80, 96, 128, 192, 256, 384)
TINY = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=16, d_cond=16, d_static=32)
V2A = dict(forecast=True, calc=True, cycle_ban=True, commit_select=True, map_tokens="no_combat", route_summary=True,
           second_boss_table=True)


def _flat(lr: Learner) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1).cpu() for p in lr.model.parameters()])


def _check_all_replicas_equal_a(lr: Learner) -> None:
    rep = lr.replica
    assert rep is not None
    for idx, w in enumerate(rep.workers):
        for (na, pa), (nb, pb) in zip(lr.model.named_parameters(), w.model.named_parameters()):
            assert na == nb and torch.equal(pa.detach().cpu(), pb.detach().cpu()), (idx, na)
        for (na, ba), (nb, bb) in zip(lr.model.named_buffers(), w.model.named_buffers()):
            assert na == nb and torch.equal(ba.cpu(), bb.cpu()), (idx, na)
        assert float(w.gflat.abs().sum()) == 0.0, f"worker {idx} non-zero grad after sync"
    assert all(p.grad is not None and float(p.grad.abs().sum()) == 0.0 for p in rep.params_a)


def _make_segments(vocab: Vocab, tok: Tokenizer, n_decisions: int = 3500) -> list[Segment]:
    segs: list[Segment] = []
    store = RolloutStore(segs.append, RoomIds.from_vocab(vocab), config=RolloutConfig(segment_len=64))
    hosts = [FakeHost(vocab, seed=i, config=FakeHostConfig(mean_decisions=60, hashes=False, abort_prob=0.0))
             for i in range(16)]
    acfg = ActorConfig(max_batch=32, reset_flags=reset_flags_for(True, calc=True, map_in_combat=True))
    Actor(hosts, UniformPolicy(0), tok, EpisodeSampler(EpisodeDist(lineups=(("SILENT", 1.0),)), vocab, 0), acfg,
          store=store).run(max_decisions=n_decisions)
    return segs


def _cleanup() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def run_parity_suite(replicas: list[str]) -> dict[str, Any]:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    report: dict[str, Any] = {"replicas": replicas, "gates": {}}
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=BUCKETS, **V2A))  # type: ignore[arg-type]
    segs = _make_segments(vocab, tok, n_decisions=3500)
    torch.manual_seed(0)
    base = SpireNet(tok.layout, TINY)

    try:
        # Gate 1: D2 (split="a" bit-identical to single; split=1,2,3 each within 1e-6)
        cfg_fp32 = PPOConfig(epochs=2, minibatch=512, micro_batch=128, micro_tokens=2048, lr=1e-4, seed=3,
                             kl_lr_target=0.01, weight_decay=0.01, bf16=False)
        single = Learner(copy.deepcopy(base), tok, cfg_fp32, device="cuda:0", fast=True, graphs=True)
        quad_a = Learner(copy.deepcopy(base), tok, cfg_fp32, device="cuda:0", fast=True, graphs=True,
                         replica_device=replicas)
        assert quad_a.replica is not None
        quad_a.replica.split = "a"
        for _ in range(2):
            single.update(segs)
            ma = quad_a.update(segs)
            assert ma["dual"]["micro_b"] == 0 and ma["dual"]["share_a"] == 1.0
            _check_all_replicas_equal_a(quad_a)
        assert torch.equal(_flat(single), _flat(quad_a)), "D2 split='a' was not bit-identical to single"
        per_card_rel: dict[str, float] = {}
        p0 = _flat(Learner(copy.deepcopy(base), tok, cfg_fp32, device="cuda:0", fast=True, graphs=True))
        ref_delta = _flat(single) - p0
        for card_idx in range(1, 1 + len(replicas)):
            qc = Learner(copy.deepcopy(base), tok, cfg_fp32, device="cuda:0", fast=True, graphs=True,
                         replica_device=replicas)
            assert qc.replica is not None
            qc.replica.split = card_idx
            for _ in range(2):
                mc = qc.update(segs)
                assert mc["dual"]["micros"][card_idx] == mc["micro_batches"]
                _check_all_replicas_equal_a(qc)
            rel = float(((_flat(qc) - p0) - ref_delta).norm() / ref_delta.norm())
            assert rel <= 1e-6, (card_idx, rel)
            per_card_rel[f"card_{card_idx}"] = rel
            qc.replica.close()
        quad_a.replica.close()
        report["gates"]["D2"] = {"split_a_bit_equal": True, "per_card_rel": per_card_rel}
        del single, quad_a
        _cleanup()

        # Gate 2: D3 (fp32 + bf16 parity + determinism across two independent 4-GPU learners)
        d3_res: dict[str, Any] = {}
        for bf16 in (False, True):
            cfg = PPOConfig(epochs=2, minibatch=512, micro_batch=128, micro_tokens=2048, lr=1e-4, seed=3,
                            kl_lr_target=0.01, weight_decay=0.01, bf16=bf16)
            s_lr = Learner(copy.deepcopy(base), tok, cfg, device="cuda:0", fast=True, graphs=True)
            q1 = Learner(copy.deepcopy(base), tok, cfg, device="cuda:0", fast=True, graphs=True,
                         replica_device=replicas)
            q2 = Learner(copy.deepcopy(base), tok, cfg, device="cuda:0", fast=True, graphs=True,
                         replica_device=replicas)
            p_init = _flat(s_lr)
            last_dual: dict[str, Any] = {}
            for _ in range(3):
                ms, m1, m2 = s_lr.update(segs), q1.update(segs), q2.update(segs)
                assert m1["micro_batches"] == ms["micro_batches"]
                assert all(c > 0 for c in m1["dual"]["micros"]), m1["dual"]["micros"]
                _check_all_replicas_equal_a(q1)
                last_dual = m1["dual"]
            assert torch.equal(_flat(q1), _flat(q2)), f"4-GPU not deterministic (bf16={bf16})"
            ds = _flat(s_lr) - p_init
            p_rel = float((_flat(q1) - _flat(s_lr)).norm() / ds.norm())
            if not bf16:
                assert p_rel <= 1e-5, p_rel
            else:
                assert p_rel <= 5e-3, p_rel
            d3_res["bf16" if bf16 else "fp32"] = {
                "deterministic_bit_equal": True,
                "param_rel_vs_1gpu": p_rel,
                "shares": [round(x, 4) for x in last_dual["shares"]],
                "micros": last_dual["micros"],
            }
            assert q1.replica is not None and q2.replica is not None
            q1.replica.close()
            q2.replica.close()
            del s_lr, q1, q2
            _cleanup()
        report["gates"]["D3"] = d3_res

        # Gate 3: D4 (2-GPU checkpoint -> resume directly on 4-GPU learner + ExIt v2 sync)
        with tempfile.TemporaryDirectory() as td:
            exit_dir = Path(td) / "exit"
            exit_dir.mkdir()
            rows: list[ExitRecord] = []
            for seg in segs:
                blk = seg.samples
                for i in range(len(blk)):
                    s = blk[i]
                    n_act = s.n_actions
                    if n_act < 2:
                        continue
                    rows.append(ExitRecord(
                        sample=s, target_action=1, legal_mask=np.ones(n_act, dtype=np.bool_),
                        cand_rows=(0, 1), greedy_action=0, gain=0.15, gain_s2=0.15, t_stat=2.5,
                        dv_after=0.10, p_old=0.1, p_group_old=0.1, teacher_version=0, stage="A3-BB",
                        verb="PLAY", cand_scores=(0.55, 0.70), cand_p_old=(0.9, 0.1),
                    ))
                    if len(rows) >= 32:
                        break
                if len(rows) >= 32:
                    break
            assert len(rows) >= 16
            save_exit_shard(exit_dir, "s35w0", 1, rows, vocab_hash=int(tok.vocab.hash))
            cfg_exit = PPOConfig(
                epochs=2, minibatch=512, micro_batch=128, micro_tokens=2048, lr=1e-4, seed=3,
                kl_lr_target=0.01, weight_decay=0.01, bf16=True,
                exit_coef=0.06, exit_dir=str(exit_dir), exit_batch_size=16, exit_min_samples=16,
                exit_precond=True, exit_soft_beta=8.0, exit_apply_legal_mask=True,
            )
            dual2 = Learner(copy.deepcopy(base), tok, cfg_exit, device="cuda:0", fast=True, graphs=True,
                            replica_device=replicas[0])
            m2 = dual2.update(segs)
            assert m2["exit_loss"] is not None
            ckpt = Path(td) / "from-2gpu.pt"
            dual2.save(ckpt)
            dual2_flat = _flat(dual2)
            assert dual2.replica is not None
            dual2.replica.close()
            del dual2
            _cleanup()

            quad4 = Learner(copy.deepcopy(base), tok, cfg_exit, device="cuda:0", fast=True, graphs=True,
                            replica_device=replicas)
            quad4.load(ckpt)
            assert torch.equal(_flat(quad4), dual2_flat)
            _check_all_replicas_equal_a(quad4)
            m4 = quad4.update(segs)
            assert m4["exit_loss"] is not None and np.isfinite(m4["exit_loss"])
            _check_all_replicas_equal_a(quad4)
            assert quad4.replica is not None
            quad4.replica.close()
            del quad4
            _cleanup()
        report["gates"]["D4_and_ExIt_v2"] = {"resume_2gpu_to_4gpu_bit_equal": True, "exit_v2_synced": True}

        # Gate 4: D6 (non-finite gradient on last replica card skips cleanly & keeps all cards synced)
        q6 = Learner(copy.deepcopy(base), tok, cfg_fp32, device="cuda:0", fast=True, graphs=True,
                     replica_device=replicas)
        assert q6.replica is not None
        orig_combine = q6.replica.combine
        cnt = [-1]

        def poison_last(grads_a: list[torch.Tensor], kl: torch.Tensor) -> torch.Tensor:
            cnt[0] += 1
            if cnt[0] == 1:
                q6.replica.workers[-1].gflat[0] = float("nan")  # type: ignore[union-attr]
            return orig_combine(grads_a, kl)

        q6.replica.combine = poison_last  # type: ignore[method-assign]
        m6 = q6.update(segs)
        assert m6["nonfinite_skipped"] == 1
        _check_all_replicas_equal_a(q6)
        m6_ok = q6.update(segs)
        assert m6_ok["nonfinite_skipped"] == 0
        _check_all_replicas_equal_a(q6)
        q6.replica.close()
        del q6
        _cleanup()
        report["gates"]["D6"] = {"nonfinite_last_card_skipped": True, "recovered_next_update": True}
    finally:
        torch.use_deterministic_algorithms(False)
    return report


def run_19m_benchmark(replicas: list[str], *, minibatch: int, micro_tokens: int, n_samples: int,
                      compile_model: bool) -> dict[str, Any]:
    vocab = Vocab(make_synthetic_vocab())
    tok = Tokenizer(vocab, TokenizerConfig(token_buckets=BUCKETS, **V2A))  # type: ignore[arg-type]
    segs = _make_segments(vocab, tok, n_decisions=n_samples)
    actual_n = sum(len(s) for s in segs)
    mcfg = PRESETS["19m"]
    torch.manual_seed(0)
    base = SpireNet(tok.layout, mcfg)
    cfg = PPOConfig(epochs=2, minibatch=minibatch, micro_batch=512, micro_tokens=micro_tokens,
                    lr=2.5e-5, kl_lr_target=0.004, bf16=True, seed=0)
    if compile_model:
        import torch._dynamo as dynamo
        dynamo.config.recompile_limit = max(dynamo.config.recompile_limit, 64)

    results: dict[str, Any] = {"n_params": base.n_params, "samples": actual_n, "minibatch": minibatch,
                               "micro_tokens": micro_tokens, "compile": compile_model, "configs": {}}
    configs: list[tuple[str, Any]] = [
        ("1gpu", None),
        ("2gpu", replicas[0]),
        (f"{1 + len(replicas)}gpu", replicas),
    ]
    for label, rdev in configs:
        lr = Learner(copy.deepcopy(base), tok, cfg, device="cuda:0", fast=True, graphs=True,
                     compile_model=compile_model, replica_device=rdev)
        # Warm-up (captures CUDA graphs & compiles)
        for _ in range(2):
            lr.update(segs)
        torch.cuda.synchronize()
        times: list[float] = []
        last_m: dict[str, Any] = {}
        for _ in range(5):
            t0 = time.perf_counter()
            last_m = lr.update(segs)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        med = float(np.median(times))
        entry: dict[str, Any] = {
            "median_update_s": round(med, 4),
            "time_train_s": round(float(last_m["time_train"]), 4),
            "effective_samples_per_s": round(actual_n / med, 1),
            "micro_batches": int(last_m["micro_batches"]),
        }
        if "dual" in last_m:
            entry["dual"] = {k: v for k, v in last_m["dual"].items() if k not in ("stepper", "steppers")}
        results["configs"][label] = entry
        if lr.replica is not None:
            lr.replica.close()
        del lr
        _cleanup()
    t1 = results["configs"]["1gpu"]["median_update_s"]
    t2 = results["configs"]["2gpu"]["median_update_s"]
    tk = results["configs"][f"{1 + len(replicas)}gpu"]["median_update_s"]
    results["speedup_vs_1gpu"] = round(t1 / tk, 3)
    results["speedup_vs_2gpu"] = round(t2 / tk, 3)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify 4-GPU multi-replica parity and 19M scaling.")
    ap.add_argument("--replicas", nargs="+", default=["cuda:1", "cuda:2", "cuda:3"],
                    help="Replica devices (default: cuda:1 cuda:2 cuda:3)")
    ap.add_argument("--bench-19m", action="store_true", help="Also benchmark 19M scaling (1 vs 2 vs K GPUs)")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile during 19M benchmark")
    ap.add_argument("--minibatch", type=int, default=8192)
    ap.add_argument("--micro-tokens", type=int, default=32768)
    ap.add_argument("--bench-samples", type=int, default=24000,
                    help="Kept samples per update in benchmark (~24k matches 77.8k taken @ confident_keep=0.2)")
    args = ap.parse_args()

    n_gpu = torch.cuda.device_count()
    need = 1 + len(args.replicas)
    assert n_gpu >= need, f"Need at least {need} CUDA GPUs, found {n_gpu}"
    gpus = [f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in range(n_gpu)]
    print("GPUS", json.dumps(gpus), flush=True)

    parity = run_parity_suite(args.replicas)
    print("PARITY_PASS", json.dumps(parity, indent=2), flush=True)

    if args.bench_19m:
        bench = run_19m_benchmark(args.replicas, minibatch=args.minibatch, micro_tokens=args.micro_tokens,
                                  n_samples=args.bench_samples, compile_model=not args.no_compile)
        print("BENCH_19M", json.dumps(bench, indent=2), flush=True)


if __name__ == "__main__":
    main()
