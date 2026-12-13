"""弹性 1~8 卡 H100 共享队列协同训练与动态分片验收池 (Elastic Multi-GPU Shared-Pool Coordinator & Helper).

设计目的:
  在多用户高负载 Slurm 集群 (NV_H100) 上, 8 个单卡作业往往分批陆续启动 (或包含短时 Backfill 补位卡):
  - 消除固定 WORLD_SIZE=8 的 NCCL Rendezvous 阻塞与超时风险: 第 1 张启动的 H100 0 秒等待立即开跑;
  - 动态租约选主 (leader_lease.json): 任意先启动的卡自动担任 Coordinator, 后续陆续启动的 1~7 张卡热加入成为 Helper,
    若短时 Backfill 主卡到期退出, 存活卡在租约到期后自动无缝接管 Coordinator 继续训练直到 30,000 局;
  - 原子目录锁抢单评测 (os.mkdir work-stealing): Val-96 / Blind-360 / Carry-96 由当前所有在线 H100 按 4 局粒度动态抢单并行评测,
    自动消除长局拖尾且绝不因未启动卡而挂起;
  - 近同策略共享轨迹池 (version >= cur_ver - 1): Helper 卡实时热加载最新 policy_latest.pt 并回传完整回合轨迹分块,
    Coordinator 按当前在线卡数自适应聚合 (64~256 局/轮) 执行 51-Bin HL-Gauss PPO 更新.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

import spire.schema as schema_mod
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import G, MsgType, Result

from training_project.coop_trainer.coop_router_moe import (
    CHAR_TO_IDX,
    CoopRewardConfig,
    CoopRouterMoE,
    EpisodeCoopTracker,
    compute_team_state_potential,
    compute_win_small_deck_bonus,
    extract_coop_step_features,
)
from training_project.v2_trainer.real_engine_boss_cvar_search import seed_to_wire
from training_project.v2_trainer.v23_macro_shaped_adapter import UnlimitedFreshSeedStream


class ElasticPoolManager:
    """基于共享文件系统 (Lustre/NFS) 原子操作的多卡弹性协调器."""

    def __init__(self, out_dir: Path, worker_id: str, lease_ttl_s: float = 900.0) -> None:
        self.out_dir = out_dir
        self.root = out_dir / "elastic_pool"
        self.hb_dir = self.root / "heartbeats"
        self.chunks_dir = self.root / "chunks"
        self.lock_dir = self.root / "leader.lock"
        self.lease_file = self.root / "leader_lease.json"
        self.policy_file = self.root / "policy_latest.pt"
        self.active_eval_file = self.root / "active_eval.json"
        self.worker_id = worker_id
        self.lease_ttl_s = float(lease_ttl_s)
        self._is_leader = False
        self._role_label = "init"
        self._keepalive_started = False
        for d in (self.root, self.hb_dir, self.chunks_dir):
            d.mkdir(parents=True, exist_ok=True)

    def start_background_keepalive(self) -> None:
        """启动后台守护线程每 20s 自动续期心跳与 Leader 租约, 彻底防止 25 分钟 4P Boss 长局评测期间发生双主脑裂!"""
        if self._keepalive_started:
            return
        self._keepalive_started = True

        def _loop() -> None:
            while True:
                time.sleep(20.0)
                try:
                    self.touch_heartbeat(self._role_label)
                    if self._is_leader:
                        try:
                            cur_d = json.loads(self.lease_file.read_text(encoding="utf-8")) if self.lease_file.is_file() else {}
                            if not cur_d or str(cur_d.get("worker_id", "")) == self.worker_id:
                                self._write_lease(time.time())
                        except Exception:
                            self._write_lease(time.time())
                except Exception:
                    pass

        t = threading.Thread(target=_loop, name=f"elastic-keepalive-{self.worker_id}", daemon=True)
        t.start()

    def touch_heartbeat(self, role: str, extra: Mapping[str, Any] | None = None) -> None:
        self._role_label = role
        payload = {"worker_id": self.worker_id, "role": role, "ts": time.time()}
        if extra:
            payload.update(extra)
        tmp = self.hb_dir / f".{self.worker_id}.tmp.{os.getpid()}"
        dst = self.hb_dir / f"{self.worker_id}.json"
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, dst)
        except OSError:
            pass

    def count_active_gpus(self, max_age_s: float = 180.0) -> int:
        now = time.time()
        cnt = 0
        for p in self.hb_dir.glob("*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if now - float(d.get("ts", 0.0)) <= max_age_s:
                    cnt += 1
            except Exception:
                pass
        return max(1, cnt)

    def try_acquire_or_renew_leader(self) -> bool:
        now = time.time()
        try:
            os.mkdir(self.lock_dir)
            self._is_leader = True
            self._write_lease(now)
            self.start_background_keepalive()
            return True
        except FileExistsError:
            pass

        try:
            info = json.loads(self.lease_file.read_text(encoding="utf-8"))
            cur_owner = str(info.get("worker_id", ""))
            cur_ts = float(info.get("ts", 0.0))
        except Exception:
            cur_owner = ""
            cur_ts = 0.0

        if cur_owner == self.worker_id:
            self._is_leader = True
            self._write_lease(now)
            self.start_background_keepalive()
            return True

        # 若旧主卡已超时退出 (例如短时 Backfill 作业正常到期), 原子抢占接管租约
        if cur_ts > 0.0 and (now - cur_ts) > self.lease_ttl_s:
            stale_dir = self.root / f"leader.stale.{self.worker_id}.{int(now)}"
            try:
                os.rename(self.lock_dir, stale_dir)
                shutil.rmtree(stale_dir, ignore_errors=True)
                os.mkdir(self.lock_dir)
                self._is_leader = True
                self._write_lease(now)
                self.start_background_keepalive()
                return True
            except OSError:
                self._is_leader = False
                return False
        self._is_leader = False
        self.start_background_keepalive()
        return False

    def release_leader(self) -> None:
        self._is_leader = False
        try:
            if self.lease_file.is_file():
                info = json.loads(self.lease_file.read_text(encoding="utf-8"))
                if str(info.get("worker_id", "")) == self.worker_id:
                    self.lease_file.unlink(missing_ok=True)
                    shutil.rmtree(self.lock_dir, ignore_errors=True)
        except Exception:
            pass

    def _write_lease(self, ts: float) -> None:
        tmp = self.root / f".lease.tmp.{self.worker_id}.{os.getpid()}"
        tmp.write_text(json.dumps({"worker_id": self.worker_id, "ts": ts}), encoding="utf-8")
        os.replace(tmp, self.lease_file)

    def publish_policy(
        self,
        version: int,
        router_state: Mapping[str, Any],
        ema_state: Mapping[str, Any],
        *,
        stop: bool = False,
        global_episodes: int = 0,
        hot_cfg: Mapping[str, Any] | None = None,
    ) -> None:
        tmp = self.root / f".policy.tmp.{self.worker_id}.{os.getpid()}"
        cpu_r = {k: v.detach().cpu() for k, v in router_state.items()}
        cpu_e = {k: v.detach().cpu() for k, v in ema_state.items()}
        torch.save(
            {
                "version": int(version),
                "router_state": cpu_r,
                "ema_state": cpu_e,
                "stop": bool(stop),
                "global_episodes": int(global_episodes),
                "hot_cfg": dict(hot_cfg) if hot_cfg else {},
                "ts": time.time(),
            },
            tmp,
        )
        os.replace(tmp, self.policy_file)

    def load_latest_policy(self) -> dict[str, Any] | None:
        if not self.policy_file.is_file():
            return None
        try:
            return torch.load(self.policy_file, map_location="cpu", weights_only=False)
        except Exception:
            return None

    def write_rollout_chunk(self, payload: dict[str, Any], version: int) -> None:
        ts_ms = int(time.time() * 1000)
        tmp = self.chunks_dir / f".chunk_v{version:05d}_{self.worker_id}_{ts_ms}.tmp"
        dst = self.chunks_dir / f"chunk_v{version:05d}_{self.worker_id}_{ts_ms}.pt"
        torch.save(payload, tmp)
        os.replace(tmp, dst)

    def count_worker_pending_chunks(self) -> int:
        return len(list(self.chunks_dir.glob(f"chunk_*_{self.worker_id}_*.pt")))

    def drain_rollout_chunks(self, min_version: int, max_episodes: int = 256) -> list[dict[str, Any]]:
        drained: list[dict[str, Any]] = []
        eps_acc = 0
        for p in sorted(self.chunks_dir.glob("chunk_*.pt")):
            if eps_acc >= max_episodes:
                break
            claimed = p.with_suffix(f".claimed.{self.worker_id}")
            try:
                os.rename(p, claimed)
            except OSError:
                continue
            try:
                ck = torch.load(claimed, map_location="cpu", weights_only=False)
                ver = int(ck.get("version", -999))
                if ver >= min_version:
                    drained.append(ck)
                    eps_acc += int(ck.get("episodes", 0))
            except Exception:
                pass
            finally:
                claimed.unlink(missing_ok=True)
        return drained


def participate_in_elastic_eval(
    mgr: ElasticPoolManager,
    pool: Any,
    req: Mapping[str, Any],
    *,
    envs: int,
    dotnet: str,
    host_dll: str,
    game_dir: str,
    max_decisions: int,
    evaluate_local_fn: Callable[..., dict[str, Any]],
    claim_batch_size: int = 6,
    force_claim_stragglers: bool = False,
) -> int:
    """从共享评测目录原子抢单评测未完成局, 返回本卡本次完成的局数."""
    eval_dir = Path(str(req["eval_dir"]))
    claims_dir = eval_dir / "claims"
    results_dir = eval_dir / "results"
    weights_path = eval_dir / "eval_weights.pt"
    if not eval_dir.is_dir() or not weights_path.is_file():
        return 0

    panel: list[dict[str, Any]] = list(req["panel"])
    alpha = float(req["alpha"])
    label = str(req.get("label", "ElasticVal"))
    n_total = len(panel)

    # 若启用了异步不阻塞限流 (max_eval_workers > 0), 仅允许指定数量的 Helper 认领评测槽位, 其余卡 100% 继续训练不中断!
    max_eval_w = int(req.get("max_eval_workers", 0))
    if max_eval_w > 0 and not force_claim_stragglers:
        workers_dir = eval_dir / "eval_workers"
        workers_dir.mkdir(parents=True, exist_ok=True)
        got_slot = False
        for s_idx in range(max_eval_w):
            sl_d = workers_dir / f"slot_{s_idx}"
            owner_f = sl_d / "owner.txt"
            try:
                os.mkdir(sl_d)
                owner_f.write_text(mgr.worker_id, encoding="utf-8")
                got_slot = True
                break
            except FileExistsError:
                try:
                    if owner_f.is_file() and owner_f.read_text(encoding="utf-8").strip() == mgr.worker_id:
                        got_slot = True
                        break
                except OSError:
                    pass
        if not got_slot:
            # 兜底: 若已有槽位的评测卡意外失联 (>480s 无新结果产出且仍有未认领局), 允许额外救援卡介入
            done_files = list(results_dir.glob("*.json"))
            if len(done_files) < n_total:
                latest_ts = max((p.stat().st_mtime for p in done_files), default=float(req.get("ts", time.time())))
                if (time.time() - latest_ts) > 480.0 and len(list(claims_dir.iterdir())) < n_total:
                    got_slot = True
        if not got_slot:
            return 0

    eval_net = CoopRouterMoE(d_model=pool.d_model).to(pool.device)
    sd = torch.load(weights_path, map_location=pool.device, weights_only=False)
    eval_net.load_state_dict(sd)
    eval_net.eval()

    completed_here = 0
    while eval_dir.is_dir():
        mgr.touch_heartbeat("eval_worker", {"eval_id": eval_dir.name})
        claimed_indices: list[int] = []
        for idx in range(n_total):
            res_f = results_dir / f"{idx:04d}.json"
            if res_f.is_file():
                continue
            cl_d = claims_dir / f"{idx:04d}"
            try:
                os.mkdir(cl_d)
                (cl_d / "owner.txt").write_text(f"{mgr.worker_id}:{time.time()}", encoding="utf-8")
                claimed_indices.append(idx)
            except FileExistsError:
                if force_claim_stragglers and not res_f.is_file():
                    claimed_indices.append(idx)
            if len(claimed_indices) >= claim_batch_size:
                break

        if not claimed_indices:
            break

        sub_panel = [panel[i] for i in claimed_indices]
        sub_res = evaluate_local_fn(
            pool,
            eval_net,
            sub_panel,
            alpha=alpha,
            envs=min(envs, len(sub_panel)),
            dotnet=dotnet,
            host_dll=host_dll,
            game_dir=game_dir,
            rank=0,
            world_size=1,
            is_ddp=False,
            label=f"{label}-{mgr.worker_id}",
        )
        ep_list = list(sub_res["episodes"])
        for idx, ep_rec in zip(claimed_indices, ep_list):
            tmp = results_dir / f".{idx:04d}.tmp.{mgr.worker_id}.{os.getpid()}"
            dst = results_dir / f"{idx:04d}.json"
            tmp.write_text(json.dumps(ep_rec, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, dst)
            completed_here += 1

    return completed_here


def run_coordinator_elastic_eval(
    mgr: ElasticPoolManager,
    pool: Any,
    router_model: CoopRouterMoE,
    panel: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    envs: int,
    dotnet: str,
    host_dll: str,
    game_dir: str,
    max_decisions: int,
    evaluate_local_fn: Callable[..., dict[str, Any]],
    summarize_fn: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]],
    label: str = "Val",
) -> dict[str, Any]:
    """主卡发布共享评测任务, 协同所有在线 Helper H100 动态抢单跑完整个面板并汇总指标."""
    # 按 (4P, 3P, 2P) 轮转交错排列, 确保每张 H100 单次认领 12 局时均衡包含 4P/3P/2P, 单波次 (~22min) 跑完全部 96 局!
    by_ns: dict[int, list[dict[str, Any]]] = {4: [], 3: [], 2: [], 1: []}
    for x in panel:
        ns_k = int(x.get("n_seats", 2))
        by_ns.setdefault(ns_k, []).append(dict(x))
    for k in by_ns:
        by_ns[k].sort(key=lambda it: (tuple(sorted(str(c) for c in it.get("characters", []))), str(it.get("seed", ""))))
    sorted_panel: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_ns.values()), default=0)
    for i in range(max_len):
        for ns_k in (4, 3, 2, 1):
            if i < len(by_ns.get(ns_k, [])):
                sorted_panel.append(by_ns[ns_k][i])

    active_g = max(1, mgr.count_active_gpus())
    opt_claim = min(32, max(12, math.ceil(len(sorted_panel) / float(active_g))))
    eval_id = f"{label}_{int(time.time()*1000)}"
    eval_dir = mgr.root / eval_id
    claims_dir = eval_dir / "claims"
    results_dir = eval_dir / "results"
    claims_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    cpu_sd = {k: v.detach().cpu() for k, v in router_model.state_dict().items()}
    torch.save(cpu_sd, eval_dir / "eval_weights.pt")

    req = {
        "eval_id": eval_id,
        "eval_dir": str(eval_dir),
        "alpha": float(alpha),
        "label": label,
        "panel": sorted_panel,
        "ts": time.time(),
    }
    tmp_req = mgr.root / f".active_eval.tmp.{os.getpid()}"
    tmp_req.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_req, mgr.active_eval_file)

    try:
        # 主卡自身也立即参与动态抢单
        participate_in_elastic_eval(
            mgr,
            pool,
            req,
            envs=envs,
            dotnet=dotnet,
            host_dll=host_dll,
            game_dir=game_dir,
            max_decisions=max_decisions,
            evaluate_local_fn=evaluate_local_fn,
            claim_batch_size=opt_claim,
            force_claim_stragglers=False,
        )

        # 等待在线 Helper 完成已认领的尾单; 若超过 240s 无新进展则由主卡兜底补跑尾单, 100% 杜绝死等!
        n_total = len(sorted_panel)
        last_cnt = -1
        last_prog_ts = time.time()
        while True:
            mgr.try_acquire_or_renew_leader()
            mgr.touch_heartbeat("coordinator_eval_wait", {"eval_id": eval_id})
            done_files = list(results_dir.glob("*.json"))
            if len(done_files) >= n_total:
                break
            if len(done_files) != last_cnt:
                last_cnt = len(done_files)
                last_prog_ts = time.time()
            elif time.time() - last_prog_ts > 240.0:
                participate_in_elastic_eval(
                    mgr,
                    pool,
                    req,
                    envs=envs,
                    dotnet=dotnet,
                    host_dll=host_dll,
                    game_dir=game_dir,
                    max_decisions=max_decisions,
                    evaluate_local_fn=evaluate_local_fn,
                    claim_batch_size=8,
                    force_claim_stragglers=True,
                )
                last_prog_ts = time.time()
            time.sleep(1.5)

        all_eps: list[dict[str, Any]] = []
        for idx in range(n_total):
            p = results_dir / f"{idx:04d}.json"
            all_eps.append(json.loads(p.read_text(encoding="utf-8")))

        order_map = {str(it.get("id", it["seed"])): idx for idx, it in enumerate(panel)}
        all_eps.sort(key=lambda x: order_map.get(str(x.get("id", x["seed"])), 999999))
        return summarize_fn(all_eps)
    finally:
        mgr.active_eval_file.unlink(missing_ok=True)
        shutil.rmtree(eval_dir, ignore_errors=True)


def _interleave_eval_panel(panel: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_ns: dict[int, list[dict[str, Any]]] = {4: [], 3: [], 2: [], 1: []}
    for x in panel:
        ns_k = int(x.get("n_seats", 2))
        by_ns.setdefault(ns_k, []).append(dict(x))
    for k in by_ns:
        by_ns[k].sort(key=lambda it: (tuple(sorted(str(c) for c in it.get("characters", []))), str(it.get("seed", ""))))
    sorted_panel: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_ns.values()), default=0)
    for i in range(max_len):
        for ns_k in (4, 3, 2, 1):
            if i < len(by_ns.get(ns_k, [])):
                sorted_panel.append(by_ns[ns_k][i])
    return sorted_panel


def launch_async_elastic_eval(
    mgr: ElasticPoolManager,
    ema_state: Mapping[str, torch.Tensor],
    panel: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    hour_tag: str,
    global_episodes: int,
    updates: int,
    elapsed_hr: float,
    max_eval_workers: int = 2,
) -> bool:
    """异步非阻塞发布 Val/Test 快照评测任务 (耗时 <0.05s, 主卡与其余训练卡 0 秒停顿继续 PPO 训练!)."""
    if mgr.active_eval_file.is_file():
        return False

    sorted_panel = _interleave_eval_panel(panel)
    eval_id = f"Async-{hour_tag}_{int(time.time()*1000)}"
    eval_dir = mgr.root / eval_id
    (eval_dir / "claims").mkdir(parents=True, exist_ok=True)
    (eval_dir / "results").mkdir(parents=True, exist_ok=True)
    (eval_dir / "eval_workers").mkdir(parents=True, exist_ok=True)

    cpu_sd = {k: v.detach().cpu() for k, v in ema_state.items()}
    torch.save(cpu_sd, eval_dir / "eval_weights.pt")

    req = {
        "eval_id": eval_id,
        "eval_dir": str(eval_dir),
        "alpha": float(alpha),
        "label": f"Val-{hour_tag}",
        "hour_tag": hour_tag,
        "global_episodes": int(global_episodes),
        "updates": int(updates),
        "elapsed_hr": float(elapsed_hr),
        "async_only": True,
        "max_eval_workers": max(1, int(max_eval_workers)),
        "orig_order": [str(it.get("id", it["seed"])) for it in panel],
        "panel": sorted_panel,
        "ts": time.time(),
    }
    tmp_req = mgr.root / f".active_eval.tmp.{os.getpid()}"
    tmp_req.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_req, mgr.active_eval_file)
    print(
        f"  [Async-Eval Launched] Tag={hour_tag} @ Ep {global_episodes} (max_eval_gpus={max_eval_workers}; training continues with ZERO pause!)",
        flush=True,
    )
    return True


def poll_async_elastic_eval(
    mgr: ElasticPoolManager,
    summarize_fn: Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]],
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, torch.Tensor]] | None:
    """主卡非阻塞轮询后台异步评测是否已集齐全部结果; 若未完成立即返回 None, 绝不阻塞训练循环."""
    if not mgr.active_eval_file.is_file():
        return None
    try:
        req = json.loads(mgr.active_eval_file.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not bool(req.get("async_only", False)):
        return None

    eval_dir = Path(str(req["eval_dir"]))
    results_dir = eval_dir / "results"
    n_total = len(req.get("panel", []))
    if not results_dir.is_dir() or n_total <= 0:
        return None

    done_files = list(results_dir.glob("*.json"))
    if len(done_files) < n_total:
        return None

    try:
        all_eps: list[dict[str, Any]] = []
        for idx in range(n_total):
            p = results_dir / f"{idx:04d}.json"
            if not p.is_file():
                return None
            all_eps.append(json.loads(p.read_text(encoding="utf-8")))

        orig_order = list(req.get("orig_order", []))
        order_map = {oid: idx for idx, oid in enumerate(orig_order)}
        all_eps.sort(key=lambda x: order_map.get(str(x.get("id", x["seed"])), 999999))
        val_m = summarize_fn(all_eps)
        eval_sd = torch.load(eval_dir / "eval_weights.pt", map_location=device, weights_only=False)
        meta = {
            "hour_tag": str(req.get("hour_tag", "AsyncVal")),
            "global_episodes": int(req.get("global_episodes", 0)),
            "updates": int(req.get("updates", 0)),
            "elapsed_hr": float(req.get("elapsed_hr", 0.0)),
            "eval_seconds": round(max(0.1, time.time() - float(req.get("ts", time.time()))), 1),
        }
        return meta, val_m, eval_sd
    finally:
        mgr.active_eval_file.unlink(missing_ok=True)
        shutil.rmtree(eval_dir, ignore_errors=True)


def run_elastic_helper_loop(
    mgr: ElasticPoolManager,
    pool: Any,
    *,
    args: Any,
    forbidden_seeds: set[str],
    sample_spec_fn: Callable[[np.random.Generator, UnlimitedFreshSeedStream], dict[str, Any]],
    evaluate_local_fn: Callable[..., dict[str, Any]],
    max_decisions: int,
) -> str:
    """Helper H100 循环: 实时协助 Val/Blind 抢单评测 + 高并发采集主视角 1P 对齐轨迹分块; 若主卡租约失效则返回 'PROMOTE_TO_LEADER'."""
    device = pool.device
    router_raw = CoopRouterMoE(d_model=pool.d_model).to(device)
    router_raw.eval()
    reward_cfg = CoopRewardConfig()

    local_ver = -1
    pol = mgr.load_latest_policy()
    if pol is not None:
        if bool(pol.get("stop", False)):
            return "STOPPED"
        router_raw.load_state_dict(pol["router_state"])
        local_ver = int(pol.get("version", 0))

    print(f"=== [Elastic Helper {mgr.worker_id}] Online on {device} | Envs={args.envs} | Synced Policy v{local_ver} ===", flush=True)

    rng = np.random.default_rng(20261800 + abs(hash(mgr.worker_id)) % 900_000)
    seed_stream = UnlimitedFreshSeedStream(forbidden_seeds, rng_seed=20261900 + abs(hash(mgr.worker_id)) % 900_000)

    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": args.game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "2",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "1",
    }

    def spawn_host() -> subprocess.Popen:
        return subprocess.Popen(
            [args.dotnet, args.host_dll, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )

    n_envs = int(args.envs)
    procs = [spawn_host() for _ in range(n_envs)]
    host_ep_age = [0] * n_envs

    def send_and_recv_env(env_i: int, msg: bytes) -> Any:
        p = procs[env_i]
        assert p.stdin is not None and p.stdout is not None
        write_message(p.stdin, msg)
        raw = read_message(p.stdout)
        if raw is None:
            raise EOFError(f"Helper {mgr.worker_id} env {env_i} SpireHost EOF")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            raise RuntimeError(f"Helper {mgr.worker_id} env {env_i} SpireHost ERROR={int(fr.gvals[0])}")
        return fr

    def reset_env_slot(spec: dict[str, Any]) -> bytes:
        cids = tuple(pool.char_vocab_ids[c] for c in spec["characters"])
        return encode_reset(
            ResetCmd(
                characters=cids,
                ascension=10,
                view_mode=0,
                view_seat=-1,
                seed=seed_to_wire(spec["seed"]),
                flags=pool.coop_reset_flags,
                max_decisions=max_decisions,
            )
        )

    env_specs = [sample_spec_fn(rng, seed_stream) for _ in range(n_envs)]
    env_frames: list[Any] = [None] * n_envs
    env_trackers = [pool.make_trackers() for _ in range(n_envs)]
    env_coop_tr = [EpisodeCoopTracker(s["n_seats"]) for s in env_specs]
    env_seat_g = np.zeros((n_envs, 4, pool.d_model), dtype=np.float32)
    env_seat_cids = np.zeros((n_envs, 4), dtype=np.int64)
    env_prev_phi = [0.0] * n_envs
    env_prev_floor = [0] * n_envs
    env_prev_elites = [0] * n_envs
    env_prev_bosses = [0] * n_envs
    env_ep_buf: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    ep_uid_base = (abs(hash(mgr.worker_id)) % 800 + 100) * 1_000_000
    env_ep_uid = [0] * n_envs
    h_mac, h_mic = router_raw.init_memories(n_envs, device)

    for e_i in range(n_envs):
        ep_uid_base += 1
        env_ep_uid[e_i] = ep_uid_base
        for s_i, ch in enumerate(env_specs[e_i]["characters"]):
            env_seat_cids[e_i, s_i] = CHAR_TO_IDX[ch]

    chunk_transitions: list[dict[str, Any]] = []
    c_eps, c_wins, c_tr_r, c_tr_z, c_mp_r, c_mp_c = 0, 0, 0, 0, 0, 0
    last_sync_check = 0.0

    try:
        with ThreadPoolExecutor(max_workers=n_envs) as io_pool:
            futs = [(e_i, io_pool.submit(send_and_recv_env, e_i, reset_env_slot(env_specs[e_i]))) for e_i in range(n_envs)]
            for e_i, f in futs:
                fr0 = f.result()
                env_frames[e_i] = fr0
                phi0, _ = compute_team_state_potential(fr0, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])
                env_prev_phi[e_i] = phi0
                env_prev_floor[e_i] = int(fr0.gvals[G.TOTAL_FLOOR]) if len(fr0.gvals) > int(G.TOTAL_FLOOR) else 0
                env_prev_elites[e_i] = int(fr0.gvals[G.ELITES_WON]) if len(fr0.gvals) > int(G.ELITES_WON) else 0
                env_prev_bosses[e_i] = int(fr0.gvals[G.BOSSES_WON]) if len(fr0.gvals) > int(G.BOSSES_WON) else 0

            while True:
                now = time.time()
                if now - last_sync_check >= 3.0:
                    last_sync_check = now
                    mgr.touch_heartbeat("helper", {"policy_ver": local_ver})
                    if mgr.try_acquire_or_renew_leader():
                        print(f"=== [Elastic Helper {mgr.worker_id}] Promoted to Coordinator! ===", flush=True)
                        return "PROMOTE_TO_LEADER"

                    if mgr.active_eval_file.is_file():
                        try:
                            req = json.loads(mgr.active_eval_file.read_text(encoding="utf-8"))
                            n_helped = participate_in_elastic_eval(
                                mgr,
                                pool,
                                req,
                                envs=min(n_envs, 16),
                                dotnet=args.dotnet,
                                host_dll=args.host_dll,
                                game_dir=args.game_dir,
                                max_decisions=max_decisions,
                                evaluate_local_fn=evaluate_local_fn,
                                claim_batch_size=min(32, max(12, math.ceil(len(req.get("panel", [])) / float(max(1, mgr.count_active_gpus()))))),
                            )
                            if n_helped > 0:
                                print(f"  [Elastic Helper {mgr.worker_id}] Completed {n_helped} eval games for {req.get('eval_id')}", flush=True)
                        except Exception:
                            pass

                    pol = mgr.load_latest_policy()
                    if pol is not None:
                        if bool(pol.get("stop", False)):
                            print(f"=== [Elastic Helper {mgr.worker_id}] Received STOP signal. Exiting cleanly. ===", flush=True)
                            return "STOPPED"
                        h_cfg = pol.get("hot_cfg") or {}
                        for hk in ("combat_temp", "macro_temp", "action_alpha"):
                            if hk in h_cfg:
                                setattr(args, hk, float(h_cfg[hk]))
                        for rk, rv in h_cfg.get("reward_cfg", {}).items():
                            if hasattr(reward_cfg, rk):
                                setattr(reward_cfg, rk, float(rv))
                        p_ver = int(pol.get("version", 0))
                        if p_ver != local_ver:
                            router_raw.load_state_dict(pol["router_state"])
                            router_raw.eval()
                            local_ver = p_ver
                            # 丢弃跨版本未满块的旧半成品并清空当前缓冲区以保证严格近同策略
                            chunk_transitions.clear()
                            c_eps = c_wins = c_tr_r = c_tr_z = c_mp_r = c_mp_c = 0

                    while mgr.count_worker_pending_chunks() >= 6:
                        mgr.touch_heartbeat("helper_throttled", {"policy_ver": local_ver})
                        if mgr.try_acquire_or_renew_leader():
                            return "PROMOTE_TO_LEADER"
                        if mgr.active_eval_file.is_file():
                            break
                        pol2 = mgr.load_latest_policy()
                        if pol2 is not None and bool(pol2.get("stop", False)):
                            return "STOPPED"
                        time.sleep(2.0)

                slots: list[int] = []
                obs_f: list[Any] = []
                obs_tr: list[Any] = []
                reset_jobs: list[tuple[int, Any]] = []

                for e_i in range(n_envs):
                    fr = env_frames[e_i]
                    if fr.is_terminal:
                        won = int(fr.result) == int(Result.WIN)
                        phi_end, end_info = compute_team_state_potential(fr, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])
                        term_r = reward_cfg.win_reward if won else reward_cfg.wipe_penalty
                        if won:
                            term_r += compute_win_small_deck_bonus(end_info["deck_sizes"], reward_cfg)
                        term_r += float(phi_end - env_prev_phi[e_i])

                        if env_ep_buf[e_i]:
                            env_ep_buf[e_i][-1]["reward"] += float(term_r)
                            env_ep_buf[e_i][-1]["done"] = True
                            for st_rec in env_ep_buf[e_i]:
                                st_rec["ep_won"] = 1.0 if won else 0.0
                            chunk_transitions.extend(env_ep_buf[e_i])
                            env_ep_buf[e_i] = []

                        cm = env_coop_tr[e_i].summarize_episode_metrics()
                        c_eps += 1
                        c_wins += int(won)
                        c_tr_r += cm["treasure_rounds"]
                        c_tr_z += cm["treasure_zero_collision_rounds"]
                        c_mp_r += cm["map_branch_rounds"]
                        c_mp_c += cm["map_consensus_rounds"]

                        if not env_specs[e_i]["is_hard_replay"]:
                            seed_stream.record_outcome(env_specs[e_i]["seed"], won)

                        host_ep_age[e_i] += 1
                        if host_ep_age[e_i] >= args.recycle_host_every:
                            try:
                                if procs[e_i].stdin:
                                    write_message(procs[e_i].stdin, encode_quit())
                                procs[e_i].wait(timeout=2)
                            except Exception:
                                procs[e_i].kill()
                            procs[e_i] = spawn_host()
                            host_ep_age[e_i] = 0

                        new_spec = sample_spec_fn(rng, seed_stream)
                        env_specs[e_i] = new_spec
                        env_trackers[e_i] = pool.make_trackers()
                        env_coop_tr[e_i].reset(new_spec["n_seats"])
                        env_seat_g[e_i] = 0.0
                        env_seat_cids[e_i] = 0
                        for s_i, ch in enumerate(new_spec["characters"]):
                            env_seat_cids[e_i, s_i] = CHAR_TO_IDX[ch]
                        h_mac[e_i].zero_()
                        h_mic[e_i].zero_()
                        ep_uid_base += 1
                        env_ep_uid[e_i] = ep_uid_base
                        reset_jobs.append((e_i, io_pool.submit(send_and_recv_env, e_i, reset_env_slot(new_spec))))
                    else:
                        cur_fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else env_prev_floor[e_i]
                        cur_el = int(fr.gvals[G.ELITES_WON]) if len(fr.gvals) > int(G.ELITES_WON) else env_prev_elites[e_i]
                        cur_bs = int(fr.gvals[G.BOSSES_WON]) if len(fr.gvals) > int(G.BOSSES_WON) else env_prev_bosses[e_i]
                        act_idx = int(fr.gvals[G.ACT_INDEX]) if len(fr.gvals) > int(G.ACT_INDEX) else 0
                        phi_cur, _ = compute_team_state_potential(fr, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])

                        step_r = float(phi_cur - env_prev_phi[e_i])
                        if cur_fl > env_prev_floor[e_i]:
                            step_r += reward_cfg.floor_step * float(cur_fl - env_prev_floor[e_i])
                        if cur_el > env_prev_elites[e_i]:
                            el_bonus = reward_cfg.act1_elite_bonus if act_idx == 0 else reward_cfg.act23_elite_bonus
                            step_r += el_bonus * float(cur_el - env_prev_elites[e_i])
                        if cur_bs > env_prev_bosses[e_i]:
                            step_r += reward_cfg.boss_kill_bonus * float(cur_bs - env_prev_bosses[e_i])

                        if env_ep_buf[e_i]:
                            env_ep_buf[e_i][-1]["reward"] += float(step_r)

                        env_prev_phi[e_i] = phi_cur
                        env_prev_floor[e_i] = cur_fl
                        env_prev_elites[e_i] = cur_el
                        env_prev_bosses[e_i] = cur_bs

                        slots.append(e_i)
                        obs_f.append(fr)
                        obs_tr.append(env_trackers[e_i])

                for e_i, fut in reset_jobs:
                    fr_new = fut.result()
                    env_frames[e_i] = fr_new
                    phi0, _ = compute_team_state_potential(fr_new, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])
                    env_prev_phi[e_i] = phi0
                    env_prev_floor[e_i] = int(fr_new.gvals[G.TOTAL_FLOOR]) if len(fr_new.gvals) > int(G.TOTAL_FLOOR) else 0
                    env_prev_elites[e_i] = int(fr_new.gvals[G.ELITES_WON]) if len(fr_new.gvals) > int(G.ELITES_WON) else 0
                    env_prev_bosses[e_i] = int(fr_new.gvals[G.BOSSES_WON]) if len(fr_new.gvals) > int(G.BOSSES_WON) else 0

                if c_eps >= 8 and local_ver >= 0:
                    mgr.write_rollout_chunk(
                        {
                            "version": local_ver,
                            "worker_id": mgr.worker_id,
                            "episodes": c_eps,
                            "wins": c_wins,
                            "tr_r": c_tr_r,
                            "tr_z": c_tr_z,
                            "mp_r": c_mp_r,
                            "mp_c": c_mp_c,
                            "transitions": chunk_transitions,
                        },
                        version=local_ver,
                    )
                    print(
                        f"  [Elastic Helper {mgr.worker_id}] Flushed 8 eps (wins={c_wins}/8, steps={len(chunk_transitions)}) @ v{local_ver}",
                        flush=True,
                    )
                    chunk_transitions = []
                    c_eps = c_wins = c_tr_r = c_tr_z = c_mp_r = c_mp_c = 0

                if not slots:
                    continue

                sub_g_cache = env_seat_g[slots].copy()
                base_lgs, upd_seat_g, base_pwins, samps = pool.route_and_forward_batch(obs_f, obs_tr, sub_g_cache)
                env_seat_g[slots] = upd_seat_g

                m_b = len(slots)
                max_a = max(len(x) for x in base_lgs)
                sf_b = np.zeros((m_b, 4, 48), dtype=np.float32)
                sm_b = np.zeros((m_b, 4), dtype=bool)
                tf_b = np.zeros((m_b, 56), dtype=np.float32)
                af_b = np.zeros((m_b, max_a, 40), dtype=np.float32)
                as_b = np.zeros((m_b, max_a), dtype=np.int64)
                at_b = np.full((m_b, max_a), -1, dtype=np.int64)
                am_b = np.zeros((m_b, max_a), dtype=bool)
                ic_b = np.zeros((m_b,), dtype=bool)

                for j, e_i in enumerate(slots):
                    fr = obs_f[j]
                    sf, sm, tf, af, a_s, a_t = extract_coop_step_features(fr, pool.vocab, schema_mod, env_coop_tr[e_i])
                    na = len(base_lgs[j])
                    sf_b[j] = sf
                    sm_b[j] = sm
                    tf_b[j] = tf
                    af_b[j, :na] = af[:na]
                    as_b[j, :na] = a_s[:na]
                    at_b[j, :na] = a_t[:na]
                    am_b[j, :na] = np.isfinite(base_lgs[j])
                    ic_b[j] = bool(fr.gvals[G.IN_COMBAT]) if len(fr.gvals) > int(G.IN_COMBAT) else False

                pre_hmac = h_mac[slots].detach().cpu().numpy().copy()
                pre_hmic = h_mic[slots].detach().cpu().numpy().copy()

                with torch.inference_mode():
                    out = router_raw(
                        torch.from_numpy(upd_seat_g).to(device),
                        torch.from_numpy(env_seat_cids[slots]).to(device),
                        torch.from_numpy(sf_b).to(device),
                        torch.from_numpy(sm_b).to(device),
                        torch.from_numpy(tf_b).to(device),
                        torch.from_numpy(af_b).to(device),
                        torch.from_numpy(as_b).to(device),
                        torch.from_numpy(at_b).to(device),
                        torch.from_numpy(am_b).to(device),
                        h_mac[slots],
                        h_mic[slots],
                        torch.from_numpy(ic_b).to(device),
                    )
                    delta_np = out["delta_logits"].cpu().numpy()
                    val_np = out["value"].cpu().numpy()
                    h_mac[slots] = out["next_h_macro"]
                    h_mic[slots] = out["next_h_micro"]

                step_jobs = []
                for j, e_i in enumerate(slots):
                    fr = obs_f[j]
                    na = len(base_lgs[j])
                    blg = base_lgs[j]
                    fin = np.isfinite(blg)
                    tau_step = max(0.05, float(args.combat_temp) if bool(ic_b[j]) else float(args.macro_temp))
                    comb_raw = np.where(fin, blg + args.action_alpha * delta_np[j, :na], -1e9)
                    joint_lg = np.where(fin, comb_raw / tau_step, -1e9)
                    max_lg = float(np.max(joint_lg))
                    exp_lg = np.exp(np.clip(joint_lg - max_lg, -30.0, 0.0)) * fin.astype(np.float64)
                    probs = exp_lg / max(1e-12, float(exp_lg.sum()))

                    chosen = int(rng.choice(na, p=probs)) if bool(fin.any()) else 0

                    is_noisy_step = False
                    noisy_s = int(env_specs[e_i]["noisy_seat"])
                    if noisy_s >= 0 and bool(fin.any()) and int(as_b[j, chosen]) == noisy_s:
                        noisy_mask = fin & (as_b[j, :na] == noisy_s)
                        if bool(noisy_mask.any()):
                            l_sub = np.where(noisy_mask, blg / 1.15, -1e9)
                            l_sub -= float(np.max(l_sub))
                            p_sub = np.exp(np.clip(l_sub, -30.0, 0.0)) * noisy_mask.astype(np.float64)
                            p_sub /= max(1e-12, float(p_sub.sum()))
                            chosen = int(rng.choice(na, p=p_sub))
                            is_noisy_step = True

                    old_logp = float(np.log(max(1e-12, float(probs[chosen]))))
                    env_coop_tr[e_i].record_decision_telemetry(fr, chosen, schema_mod)
                    env_ep_buf[e_i].append(
                        {
                            "ep_uid": env_ep_uid[e_i],
                            "seat_g": upd_seat_g[j].copy(),
                            "seat_char_ids": env_seat_cids[e_i].copy(),
                            "seat_feats": sf_b[j].copy(),
                            "seat_mask": sm_b[j].copy(),
                            "team_feats": tf_b[j].copy(),
                            "act_feats": af_b[j, :na].copy(),
                            "act_seats": as_b[j, :na].copy(),
                            "act_tgts": at_b[j, :na].copy(),
                            "base_logits": blg.copy(),
                            "tau": tau_step,
                            "h_macro": pre_hmac[j],
                            "h_micro": pre_hmic[j],
                            "in_combat": bool(ic_b[j]),
                            "action": chosen,
                            "old_logp": old_logp,
                            "old_value": float(val_np[j]),
                            "base_pwin": float(base_pwins[j]),
                            "is_noisy_partner": is_noisy_step,
                            "reward": 0.0,
                            "done": False,
                            "ep_won": 0.5,
                        }
                    )
                    st = obs_tr[j]
                    if st.cycle is not None and samps[j] is not None:
                        st.cycle.record(fr, chosen)
                    step_jobs.append((e_i, io_pool.submit(send_and_recv_env, e_i, encode_step(fr.step_id, chosen))))

                for e_i, fut in step_jobs:
                    env_frames[e_i] = fut.result()
    finally:
        q_msg = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q_msg)
                p.wait(timeout=2)
            except Exception:
                p.kill()
