"""Multi-GPU Persistent Colab Fleet & DiLoCo + Model-Soup Iterative RL Coordinator.

Scales unified 6-character & 1-4P Co-op EERA V5.3 training across multiple concurrent
Google Colab GPU VMs, each running a high-density persistent ``ParallelHostActorPool``
(e.g. 48 parallel ``SpireHost`` envs on High-RAM GPU + 16 parallel ``SpireHost`` envs
on Standard GPU = 64+ real headless STS2 environments running simultaneously):

  1. Persistent GPU Daemons (``/content/fleet/gpu_daemon.py``): boot ``.NET 10`` and
     warm ``SpireHost`` pools ONCE and stay alive across generations without restarting.
  2. Complementary Multi-Card Specialization:
       - Card 0 (High-RAM, 48 envs): full 6-character + 1-4P Co-op spectrum with adaptive
         inverse-floor character reweighting.
       - Card 1+ (Standard/Extra GPUs, 16-48 envs): hard-loss replay & tactical Boss-pushing
         specialist with tighter combat entropy.
  3. DiLoCo Outer-Momentum + Model-Soup Tournament: combines pseudo-gradients across all
     GPU cards with Nesterov outer momentum, evaluates sharded across all 64+ warm hosts
     on 252 unseen official A10 ``dev1000`` + Co-op ``val`` episodes in ~25-35s, and
     enforces a strict zero-regression gate with automatic LR/curriculum self-tuning.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import subprocess
import tarfile
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from eera_spire.builder_host import PLAYABLE_CHARACTERS
from eera_spire.colab_runner import COLAB_BIN, DEFAULT_HOST_TAR, REPO_ROOT, build_code_bundle
from eera_spire.effect_catalog import get_default_eera_catalog
from eera_spire.eval_panels import (
    EvalJob,
    load_official_1p_a10_jobs,
    load_official_coop_a10_jobs,
    merge_eval_reports,
)
from eera_spire.macro_teacher import resolve_default_teachers_dir
from eera_spire.model import (
    V7_CHAR_TO_EXPERT,
    EERAModelConfig,
    EERANetwork,
    align_state_dict_to_network,
    is_v7_expert_param_key,
    splice_v7_expert_state_dict,
)
from eera_spire.trainer import (
    TrainConfig,
    load_any_state_dicts,
    merge_v6_win_vault_files,
    save_compact_fp16_weights,
    save_eera_checkpoint,
    save_ema_only_fp16,
)


@dataclass
class CardSpec:
    card_id: int
    session: str
    config_path: str
    preferred_flags: tuple[tuple[str, ...], ...]


_PREMIUM_GPU_FLAGS: tuple[tuple[str, ...], ...] = (
    ("--gpu", "H100"),
    ("--gpu", "A100", "--high-mem"),
    ("--gpu", "A100"),
    ("--gpu", "L4"),
    ("--gpu", "G4"),
    ("--gpu", "T4", "--high-mem"),
    ("--gpu", "T4"),
)

DEFAULT_FLEET_SPECS: tuple[CardSpec, ...] = (
    CardSpec(
        card_id=0,
        session="eera-gpu-1",
        config_path="/tmp/eera_fleet_card0.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
    CardSpec(
        card_id=1,
        session="eera-card-22",
        config_path="/tmp/eera_fleet_card1.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
    CardSpec(
        card_id=2,
        session="eera-card-3",
        config_path="/tmp/eera_fleet_card2.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
    CardSpec(
        card_id=3,
        session="eera-card-4",
        config_path="/tmp/eera_fleet_card3.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
    CardSpec(
        card_id=4,
        session="eera-card-5",
        config_path="/tmp/eera_fleet_card4.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
    CardSpec(
        card_id=5,
        session="eera-card-6",
        config_path="/tmp/eera_fleet_card5.json",
        preferred_flags=_PREMIUM_GPU_FLAGS,
    ),
)


def composite_a10_score(report: dict[str, Any]) -> float:
    """Smooth monotone A10 progress metric combining Win Rate, Bosses, Elites, and Floor."""
    wr = float(report.get("win_rate", 0.0))
    bo = float(report.get("mean_bosses_won", 0.0))
    el = float(report.get("mean_elites_won", 0.0))
    fl = float(report.get("mean_floor", 0.0))
    return wr * 100.0 + bo * 4.0 + el * 0.30 + fl * 0.10


CHUNK_BYTES = 28 * 1024 * 1024  # 28 MiB per HTTPS Contents API call (avoids HTTP 413 & 65s region timeouts)


def _colab_cmd(
    card: CardSpec,
    sub_args: list[str],
    *,
    timeout: int = 90,
    check: bool = True,
    retries_env: str = "1",
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "75"
    env["COLAB_CLI_ASSIGN_RETRIES"] = retries_env
    full = [str(COLAB_BIN), "--config", card.config_path, *sub_args]
    try:
        return subprocess.run(full, text=True, capture_output=True, timeout=timeout, check=check, env=env)
    except subprocess.TimeoutExpired:
        if check:
            raise
        return subprocess.CompletedProcess(full, returncode=124, stdout="", stderr="TimeoutExpired")


def _upload_reliable(card: CardSpec, local_path: Path, remote_path: str, tmp_dir: Path) -> None:
    """Upload arbitrary-size file reliably via streaming 28 MiB stateless HTTPS chunks + manifest."""
    fsize = local_path.stat().st_size
    if fsize <= CHUNK_BYTES:
        for att in range(1, 4):
            r = _colab_cmd(card, ["upload", "-s", card.session, str(local_path), remote_path], timeout=150, check=False)
            if r.returncode == 0:
                return
            if att == 3:
                raise RuntimeError(f"Card {card.card_id} upload {remote_path} failed: {r.stderr or r.stdout}")
            time.sleep(2 * att)
        return

    n_parts = (fsize + CHUNK_BYTES - 1) // CHUNK_BYTES
    with local_path.open("rb") as rf:
        for p_i in range(n_parts):
            chunk = rf.read(CHUNK_BYTES)
            part_local = tmp_dir / f"up_c{card.card_id}_{local_path.name}.part_{p_i:02d}"
            part_local.write_bytes(chunk)
            part_remote = f"{remote_path}.part_{p_i:02d}"
            try:
                for att in range(1, 4):
                    r = _colab_cmd(card, ["upload", "-s", card.session, str(part_local), part_remote], timeout=150, check=False)
                    if r.returncode == 0:
                        break
                    if att == 3:
                        raise RuntimeError(f"Card {card.card_id} chunk {p_i}/{n_parts} upload failed: {r.stderr or r.stdout}")
                    time.sleep(2 * att)
            finally:
                if part_local.exists():
                    part_local.unlink()

    man_local = tmp_dir / f"up_c{card.card_id}_{local_path.name}.manifest.json"
    man_local.write_text(json.dumps({"num_parts": n_parts, "total_bytes": fsize}), encoding="utf-8")
    try:
        for att in range(1, 4):
            r = _colab_cmd(
                card,
                ["upload", "-s", card.session, str(man_local), f"{remote_path}.manifest.json"],
                timeout=60,
                check=False,
            )
            if r.returncode == 0:
                return
            if att == 3:
                raise RuntimeError(f"Card {card.card_id} manifest upload failed: {r.stderr or r.stdout}")
            time.sleep(2)
    finally:
        if man_local.exists():
            man_local.unlink()


def build_teachers_tar(teachers_dir: Path | None) -> Path | None:
    """Pack the 6 SpireNet v2.2 EMA checkpoints into a cached uncompressed tar for one-time Colab upload."""
    if teachers_dir is None or not teachers_dir.is_dir():
        return None
    pts = sorted(teachers_dir.glob("*.pt"))
    if len(pts) < 6:
        return None
    cache_tar = Path("/tmp/eera_teachers_v22_bundle.tar")
    expected_bytes = sum(p.stat().st_size for p in pts)
    if cache_tar.is_file() and cache_tar.stat().st_size >= expected_bytes:
        return cache_tar
    tmp_tar = cache_tar.with_suffix(".tmp.tar")
    with tarfile.open(tmp_tar, "w") as tf:
        for p in pts:
            tf.add(p, arcname=p.name)
    os.replace(tmp_tar, cache_tar)
    return cache_tar


def _download_reliable(card: CardSpec, remote_path: str, local_path: Path, tmp_dir: Path) -> None:
    """Download chunked (if ``<remote_path>.manifest.json`` exists) or single file reliably."""
    man_local = tmp_dir / f"dl_c{card.card_id}_{local_path.name}.manifest.json"
    if man_local.exists():
        man_local.unlink()
    r_man = _colab_cmd(
        card,
        ["download", "-s", card.session, f"{remote_path}.manifest.json", str(man_local)],
        timeout=45,
        check=False,
    )
    if r_man.returncode == 0 and man_local.is_file():
        man = json.loads(man_local.read_text(encoding="utf-8"))
        n_parts = int(man["num_parts"])
        out_chunks: list[bytes] = []
        for p_i in range(n_parts):
            part_local = tmp_dir / f"dl_c{card.card_id}_{local_path.name}.part_{p_i:02d}"
            part_remote = f"{remote_path}.part_{p_i:02d}"
            for att in range(1, 4):
                if part_local.exists():
                    part_local.unlink()
                r = _colab_cmd(
                    card,
                    ["download", "-s", card.session, part_remote, str(part_local)],
                    timeout=150,
                    check=False,
                )
                if r.returncode == 0 and part_local.is_file():
                    out_chunks.append(part_local.read_bytes())
                    part_local.unlink()
                    break
                if att == 3:
                    raise RuntimeError(f"Card {card.card_id} chunk {p_i}/{n_parts} download failed: {r.stderr or r.stdout}")
                time.sleep(2 * att)
        full_bytes = b"".join(out_chunks)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(full_bytes)
        return

    for att in range(1, 4):
        if local_path.exists():
            local_path.unlink()
        r = _colab_cmd(card, ["download", "-s", card.session, remote_path, str(local_path)], timeout=180, check=False)
        if r.returncode == 0 and local_path.is_file():
            return
        if att == 3:
            raise RuntimeError(f"Card {card.card_id} download {remote_path} failed: {r.stderr or r.stdout}")
        time.sleep(2 * att)


def make_gpu_daemon_script(
    card_id: int,
    d_model: int = 384,
    enable_v6: bool = False,
    enable_v7_lora: bool = False,
    lora_rank: int = 36,
    lora_alpha: float = 72.0,
) -> str:
    """Generate persistent ``/content/fleet/gpu_daemon.py`` script executed on each Colab GPU VM."""
    v6_lit = "True" if enable_v6 else "False"
    v7_lit = "True" if enable_v7_lora else "False"
    return f"""import json, os, shutil, subprocess, sys, tarfile, time, traceback
from pathlib import Path

FLEET_DIR = Path("/content/fleet")
CHUNK_BYTES = {CHUNK_BYTES}
ENABLE_V6 = {v6_lit}
ENABLE_V7_LORA = {v7_lit}
LORA_RANK = {int(lora_rank)}
LORA_ALPHA = {float(lora_alpha)}


def _materialize_chunked(target: Path) -> Path:
    man_p = Path(str(target) + ".manifest.json")
    if man_p.is_file():
        man = json.loads(man_p.read_text(encoding="utf-8"))
        n_parts = int(man["num_parts"])
        tmp_p = target.with_suffix(".reasm.tmp")
        with tmp_p.open("wb") as wf:
            for i in range(n_parts):
                pp = Path(f"{{target}}.part_{{i:02d}}")
                wf.write(pp.read_bytes())
                pp.unlink()
        os.replace(tmp_p, target)
        man_p.unlink()
    return target


def _write_outgoing_chunks(target: Path) -> None:
    man_old = Path(str(target) + ".manifest.json")
    if man_old.is_file():
        man_old.unlink()
    fsize = target.stat().st_size
    if fsize <= CHUNK_BYTES:
        return
    n_parts = max(1, (fsize + CHUNK_BYTES - 1) // CHUNK_BYTES)
    with target.open("rb") as rf:
        for i in range(n_parts):
            pp = Path(f"{{target}}.part_{{i:02d}}")
            pp.write_bytes(rf.read(CHUNK_BYTES))
    man_tmp = Path(str(target) + ".manifest.json.tmp")
    man_tmp.write_text(json.dumps({{"num_parts": n_parts, "total_bytes": fsize}}), encoding="utf-8")
    os.replace(man_tmp, Path(str(target) + ".manifest.json"))


def _daemon_main() -> None:
    try:
        booted_ts = time.time() - float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    except Exception:
        booted_ts = time.time()
    FLEET_DIR.mkdir(parents=True, exist_ok=True)
    (FLEET_DIR / "daemon.pid").write_text(str(os.getpid()) + "\\n", encoding="utf-8")
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    try:
        import torch

        ram_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
        cores = max(2, os.cpu_count() or 2)
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0
        default_mb = 256 if vram_gib >= 21.5 else 128
        if ram_gib >= 75.0:
            num_envs = 72
            num_actor_procs = min(12, max(4, cores - 2))
            steps_per_upd = 7200
            mb_size = default_mb
        elif ram_gib >= 40.0:
            num_envs = 48
            num_actor_procs = min(7, max(4, cores - 1))
            steps_per_upd = 4800
            mb_size = default_mb
        elif ram_gib >= 20.0:
            num_envs = 24
            num_actor_procs = min(4, max(2, cores))
            steps_per_upd = 2400
            mb_size = default_mb
        else:
            num_envs = 12
            num_actor_procs = 2
            steps_per_upd = 1200
            mb_size = default_mb

        print(f"[Card {card_id} Daemon] Booting on {{gpu_name}} ({{vram_gib}} GiB VRAM, {{ram_gib:.1f}} GiB RAM, {{cores}} vCPUs, V6={{ENABLE_V6}}, V7={{ENABLE_V7_LORA}}) -> num_envs={{num_envs}}, actor_procs={{num_actor_procs}}, steps_per_upd={{steps_per_upd}}, mb={{mb_size}}", flush=True)

        work = Path("/content/eera_work")
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)

        if not Path("/content/spire_host_linux/release/SpireHost.dll").is_file():
            with tarfile.open("/content/spire_host_linux.tar.gz", "r:gz") as tf:
                tf.extractall("/content")
        with tarfile.open("/content/eera_code_bundle.tar.gz", "r:gz") as tf:
            tf.extractall(work)

        t_dir = Path("/content/teachers_v22")
        t_tar = Path("/content/teachers_v22.tar")
        if not (t_dir / ".ready_v22").is_file():
            if t_tar.is_file() or Path("/content/teachers_v22.tar.manifest.json").is_file():
                _materialize_chunked(t_tar)
                if t_tar.is_file():
                    t_dir.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(t_tar, "r") as tf:
                        tf.extractall(t_dir)
                    t_tar.unlink()
                    (t_dir / ".ready_v22").write_text("ok\\n", encoding="utf-8")
                    print(f"[Card {card_id} Daemon] Extracted 6 SpireNet v2.2 macro teachers into {{t_dir}}", flush=True)
            else:
                import concurrent.futures, urllib.request
                t_dir.mkdir(parents=True, exist_ok=True)
                v22_files = (
                    "DEFECT-s48d12-h15-v104813-ema.pt",
                    "FOOL-s44fr4-h15-v255133-ema.pt",
                    "IRONCLAD-s49r4-h18-v97070-ema.pt",
                    "NECROBINDER-s50r4-h12-v107696-ema.pt",
                    "REGENT-s58r4-h15-v64618-ema.pt",
                    "SILENT-s59r4-h18-v244774-ema.pt",
                )
                def _dl_t(fname: str) -> None:
                    dst = t_dir / fname
                    if dst.is_file() and dst.stat().st_size > 50_000_000:
                        return
                    tmp_dst = dst.with_suffix(".dl.tmp")
                    urllib.request.urlretrieve(f"https://github.com/YuuLuo/spirenet/releases/download/v2.2/{{fname}}", tmp_dst)
                    os.replace(tmp_dst, dst)
                print(f"[Card {card_id} Daemon] Downloading 6 SpireNet v2.2 macro teachers directly via Colab 10Gbps ...", flush=True)
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as tex:
                    list(tex.map(_dl_t, v22_files))
                (t_dir / ".ready_v22").write_text("ok\\n", encoding="utf-8")
                print(f"[Card {card_id} Daemon] All 6 SpireNet v2.2 macro teachers ready in {{t_dir}}!", flush=True)

        import urllib.request, zipfile
        nupkg = Path("/content/harmony243.nupkg")
        if not nupkg.is_file():
            urllib.request.urlretrieve(
                "https://api.nuget.org/v3-flatcontainer/lib.harmony/2.4.3/lib.harmony.2.4.3.nupkg",
                nupkg,
            )
        with zipfile.ZipFile(nupkg) as zf:
            Path("/content/spire_host_linux/game/0Harmony.dll").write_bytes(zf.read("lib/net10.0/0Harmony.dll"))

        dotnet_bin = Path("/content/.dotnet10/dotnet")
        if not dotnet_bin.is_file():
            subprocess.run(
                "curl -sSL https://dot.net/v1/dotnet-install.sh | bash -s -- --channel 10.0 --runtime dotnet --install-dir /content/.dotnet10",
                shell=True,
                check=True,
            )

        os.environ.pop("LD_PRELOAD", None)
        os.environ["DOTNET_ROLL_FORWARD"] = "Major"
        os.environ["SPIREHOST_ROOT"] = "/content/spire_host_linux"
        os.environ["SPIREHOST_VOCAB_DIR"] = "/content/spire_host_linux/release/vocab"
        os.environ["DOTNET9_BIN"] = str(dotnet_bin)
        py_paths = f"{{work}}:{{work / 'training_project' / 'spirenet' / 'py'}}"
        os.environ["PYTHONPATH"] = py_paths + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
        sys.path.insert(0, str(work))
        sys.path.insert(0, str(work / "training_project" / "spirenet" / "py"))
        os.chdir(work)

        from eera_spire.eval_panels import EvalJob
        from eera_spire.model import (
            V7_CHAR_TO_EXPERT,
            align_state_dict_to_network,
            is_v7_expert_param_key,
            splice_v7_expert_state_dict,
        )
        from eera_spire.trainer import PersistentGPUTrainer, TrainConfig, load_any_state_dicts, save_compact_fp16_weights

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        init_w = _materialize_chunked(FLEET_DIR / "init_weights.pt")
        tcfg = TrainConfig(
            run_dir=str(FLEET_DIR / "local_run"),
            num_envs=num_envs,
            num_actor_procs=num_actor_procs,
            use_parallel_pool=True,
            total_updates=2000,
            steps_per_update=steps_per_upd,
            ppo_epochs=1,
            minibatch_size=mb_size,
            lr=1.4e-4,
            min_lr=3.0e-5,
            episode_complete_rollout=True,
            confident_combat_prob_thresh=0.92,
            confident_combat_keep=0.30,
            macro_loss_weight=2.50,
            macro_kl_coef=0.0,
            teachers_dir=str(t_dir) if t_dir.is_dir() else None,
            value_coef=0.65,
            ema_decay=0.990,
            macro_ent_coef=0.0075,
            combat_ent_coef=0.0018,
            target_kl=0.030,
            eval_every=0,
            d_model={d_model},
            enable_v6=ENABLE_V6,
            enable_v7_lora=ENABLE_V7_LORA,
            lora_rank=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            seed=20261217 + {card_id} * 10007,
            device=dev,
            host_dir="/content/spire_host_linux",
            dotnet_bin=str(dotnet_bin),
            resume=str(init_w) if init_w.is_file() else None,
        )
        engine = PersistentGPUTrainer(tcfg)
        if ENABLE_V6 and (not ENABLE_V7_LORA):
            init_vault = _materialize_chunked(FLEET_DIR / "winning_vault_v6.pt")
            if init_vault.is_file():
                vc = engine.import_v6_win_vault(init_vault)
                print(f"[Card {card_id} Daemon] Loaded persisted V6 9-Bucket Pure-Win Vault: {{vc}}", flush=True)

        ready_info = {{
            "card_id": {card_id},
            "pid": os.getpid(),
            "booted_at": booted_ts,
            "enable_v6": ENABLE_V6,
            "enable_v7_lora": ENABLE_V7_LORA,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "ram_gib": round(ram_gib, 1),
            "cpu_cores": cores,
            "num_envs": num_envs,
            "num_actor_procs": num_actor_procs,
            "steps_per_update": steps_per_upd,
        }}
        (FLEET_DIR / "ready.json.tmp").write_text(json.dumps(ready_info, indent=2), encoding="utf-8")
        os.replace(FLEET_DIR / "ready.json.tmp", FLEET_DIR / "ready.json")
        print(f"[Card {card_id} Daemon] READY with {{num_envs}} warm SpireHost environments!", flush=True)

        last_cmd_id = 0
        cmd_path = FLEET_DIR / "cmd.json"

        while True:
            if cmd_path.is_file():
                try:
                    cmd = json.loads(cmd_path.read_text(encoding="utf-8"))
                except Exception:
                    time.sleep(0.5)
                    continue
                cid = int(cmd.get("cmd_id", 0))
                if cid > last_cmd_id:
                    last_cmd_id = cid
                    action = cmd.get("action")
                    t_c0 = time.time()
                    print(f"[Card {card_id} Daemon] Executing cmd_id={{cid}} action={{action}}", flush=True)

                    if action == "SHUTDOWN":
                        engine.close()
                        done_p = FLEET_DIR / f"done_{{cid}}.json"
                        done_p.write_text(json.dumps({{"cmd_id": cid, "status": "OK"}}), encoding="utf-8")
                        print(f"[Card {card_id} Daemon] Clean shutdown complete.", flush=True)
                        break

                    elif action == "TRAIN":
                        w_in = _materialize_chunked(FLEET_DIR / "weights_in.pt")
                        if cmd.get("sync_weights", False) and w_in.is_file():
                            m_in, e_in, ck_in = load_any_state_dicts(w_in, device=dev)
                            if "v7_partial_expert" in ck_in:
                                exp_in = int(ck_in["v7_partial_expert"])
                                engine.net.load_state_dict(splice_v7_expert_state_dict(engine.net.state_dict(), m_in, (exp_in,)))
                                engine.ema_net.load_state_dict(splice_v7_expert_state_dict(engine.ema_net.state_dict(), e_in, (exp_in,)))
                                for tr in engine.slots:
                                    tr.clear_accumulated()
                            else:
                                engine.sync_weights_from_file(w_in)
                        if ENABLE_V6 and cmd.get("sync_vault", False):
                            v_in = _materialize_chunked(FLEET_DIR / "winning_vault_in.pt")
                            if v_in.is_file():
                                engine.import_v6_win_vault(v_in)
                        if "coop_prob" in cmd:
                            engine.sampler.coop_prob = float(cmd["coop_prob"])
                        if "hard_replay_prob" in cmd:
                            engine.sampler.hard_replay_prob = float(cmd["hard_replay_prob"])
                        if "character_weights" in cmd:
                            engine.sampler.set_character_weights(cmd["character_weights"])
                        if "macro_ent_coef" in cmd:
                            engine.cfg.macro_ent_coef = float(cmd["macro_ent_coef"])
                        if "combat_ent_coef" in cmd:
                            engine.cfg.combat_ent_coef = float(cmd["combat_ent_coef"])
                        if "target_kl" in cmd:
                            engine.cfg.target_kl = float(cmd["target_kl"])
                        if "ppo_epochs" in cmd:
                            engine.cfg.ppo_epochs = int(cmd["ppo_epochs"])
                        if "minibatch_size" in cmd:
                            engine.cfg.minibatch_size = int(cmd["minibatch_size"])
                        if "macro_loss_weight" in cmd:
                            engine.cfg.macro_loss_weight = float(cmd["macro_loss_weight"])
                        if "confident_combat_keep" in cmd:
                            engine.cfg.confident_combat_keep = float(cmd["confident_combat_keep"])
                        if "teacher_temp" in cmd:
                            engine.cfg.teacher_temp = float(cmd["teacher_temp"])
                        if "dagger_act_temp" in cmd:
                            engine.cfg.dagger_act_temp = float(cmd["dagger_act_temp"])
                        if "ema_decay" in cmd:
                            engine.cfg.ema_decay = float(cmd["ema_decay"])
                        if "v7_stage1_distill" in cmd:
                            engine.cfg.v7_stage1_distill = bool(cmd["v7_stage1_distill"])
                        if "v7_macro_kl_temp" in cmd:
                            engine.cfg.v7_macro_kl_temp = float(cmd["v7_macro_kl_temp"])
                        if "v7_combat_kl_temp" in cmd:
                            engine.cfg.v7_combat_kl_temp = float(cmd["v7_combat_kl_temp"])
                        if "v7_val_distill_coef" in cmd:
                            engine.cfg.v7_val_distill_coef = float(cmd["v7_val_distill_coef"])
                        if "v7_pwin_distill_blend" in cmd:
                            engine.cfg.v7_pwin_distill_blend = float(cmd["v7_pwin_distill_blend"])

                        lr_ov = float(cmd["lr"]) if "lr" in cmd and cmd["lr"] is not None else None
                        if ENABLE_V7_LORA and "active_lora_char" in cmd:
                            engine.set_v7_active_character(
                                cmd["active_lora_char"],
                                unfreeze_top_team_layers=int(cmd.get("unfreeze_top_team_layers", 0)),
                                reset_envs=bool(cmd.get("reset_envs_on_switch", True)),
                                lr=lr_ov,
                            )

                        steps_before = engine.global_steps
                        n_upds = int(cmd.get("num_updates", 10))
                        hp_ov = float(cmd["hp_coef"]) if "hp_coef" in cmd and cmd["hp_coef"] is not None else None
                        mkl_ov = float(cmd["macro_kl_coef"]) if "macro_kl_coef" in cmd and cmd["macro_kl_coef"] is not None else 0.0
                        fkl_ov = float(cmd["full_kl_coef"]) if "full_kl_coef" in cmd and cmd["full_kl_coef"] is not None else 0.0
                        dbeta_ov = float(cmd["dagger_beta"]) if "dagger_beta" in cmd and cmd["dagger_beta"] is not None else 0.0

                        summary = engine.run_updates(
                            n_upds,
                            lr_override=lr_ov,
                            hp_coef_override=hp_ov,
                            macro_kl_override=mkl_ov,
                            full_kl_override=fkl_ov,
                            dagger_beta_override=dbeta_ov,
                            run_periodic_eval=False,
                            save_checkpoints=False,
                        )
                        steps_delta = engine.global_steps - steps_before
                        w_out = FLEET_DIR / "weights_out.pt"
                        if (
                            ENABLE_V7_LORA
                            and cmd.get("export_active_expert_only", False)
                            and engine.active_lora_char in V7_CHAR_TO_EXPERT
                        ):
                            exp_out = V7_CHAR_TO_EXPERT[engine.active_lora_char]
                            part_payload = {{
                                "format_version": 1,
                                "v7_partial_expert": exp_out,
                                "active_lora_char": engine.active_lora_char,
                                "update": engine.cur_update,
                                "global_steps": engine.global_steps,
                                "meta": {{"steps_delta": steps_delta, "card_id": {card_id}}},
                                "model_fp16": {{
                                    k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                                    for k, v in engine.net.state_dict().items()
                                    if is_v7_expert_param_key(k, exp_out)
                                }},
                                "ema_fp16": {{
                                    k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                                    for k, v in engine.ema_net.state_dict().items()
                                    if is_v7_expert_param_key(k, exp_out)
                                }},
                            }}
                            tmp_wo = w_out.with_suffix(".tmp.pt")
                            torch.save(part_payload, tmp_wo)
                            os.replace(tmp_wo, w_out)
                        else:
                            save_compact_fp16_weights(
                                w_out,
                                engine.net,
                                engine.ema_net,
                                update=engine.cur_update,
                                global_steps=engine.global_steps,
                                meta={{"steps_delta": steps_delta, "card_id": {card_id}}},
                            )
                        _write_outgoing_chunks(w_out)

                        inline_eval_meta = None
                        if cmd.get("inline_eval_jobs"):
                            ev_jobs = [EvalJob(**jd) for jd in cmd["inline_eval_jobs"]]
                            rep_in = engine.evaluate_jobs_warm(
                                ev_jobs,
                                use_ema=True,
                                temperature=float(cmd.get("eval_temperature", 0.0)),
                                max_decisions_per_seat=int(cmd.get("max_decisions_per_seat", 2200)),
                            )
                            eval_p = FLEET_DIR / f"eval_out_{{cid}}.json"
                            tmp_e = FLEET_DIR / f"eval_out_{{cid}}.json.tmp"
                            tmp_e.write_text(json.dumps(rep_in), encoding="utf-8")
                            os.replace(tmp_e, eval_p)
                            inline_eval_meta = {{
                                "total": rep_in["total"],
                                "wins": rep_in["wins"],
                                "win_rate": rep_in["win_rate"],
                                "mean_floor": rep_in["mean_floor"],
                                "mean_bosses_won": rep_in["mean_bosses_won"],
                            }}

                        vault_saved = False
                        if ENABLE_V6 and (not engine.cfg.v7_stage1_distill):
                            vc_now = engine.v6_vault_counts()
                            if sum(vc_now.values()) > 0:
                                v_out = FLEET_DIR / "winning_vault_out.pt"
                                engine.export_v6_win_vault(v_out)
                                _write_outgoing_chunks(v_out)
                                vault_saved = True
                        res_payload = {{
                            "cmd_id": cid,
                            "status": "OK",
                            "card_id": {card_id},
                            "steps_delta": steps_delta,
                            "vault_saved": vault_saved,
                            "inline_eval": inline_eval_meta,
                            "elapsed_sec": round(time.time() - t_c0, 2),
                            "summary": summary,
                        }}
                        tmp_d = FLEET_DIR / f"done_{{cid}}.json.tmp"
                        tmp_d.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
                        os.replace(tmp_d, FLEET_DIR / f"done_{{cid}}.json")

                    elif action == "DISTILL_HARVEST":
                        w_in = _materialize_chunked(FLEET_DIR / "weights_in.pt")
                        if cmd.get("sync_weights", False) and w_in.is_file():
                            engine.sync_weights_from_file(w_in)
                        steps_before = engine.global_steps
                        max_ds = int(cmd.get("max_dataset_size", 92000 if ram_gib >= 30.0 else 36000))
                        summary = engine.harvest_and_distill_teacher_demos(
                            rounds_per_wave=int(cmd.get("rounds_per_wave", 1500)),
                            wave_char_groups=cmd.get("wave_char_groups"),
                            coop_prob=float(cmd.get("coop_prob", 0.35)),
                            distil_epochs=int(cmd.get("distil_epochs", 6)),
                            minibatch_size=int(cmd.get("minibatch_size", mb_size)),
                            lr_start=float(cmd.get("lr_start", 2.6e-4)),
                            lr_end=float(cmd.get("lr_end", 8.0e-5)),
                            kl_weight=float(cmd.get("kl_weight", 2.0)),
                            act_temp=float(cmd.get("act_temp", 0.14)),
                            kl_temp=float(cmd.get("kl_temp", 1.0)),
                            max_dataset_size=max_ds,
                            student_slot_frac=float(cmd.get("student_slot_frac", 0.34)),
                        )
                        steps_delta = engine.global_steps - steps_before
                        w_out = FLEET_DIR / "weights_out.pt"
                        save_compact_fp16_weights(
                            w_out,
                            engine.net,
                            engine.ema_net,
                            update=engine.cur_update,
                            global_steps=engine.global_steps,
                            meta={{"steps_delta": steps_delta, "card_id": {card_id}, "mode": "DISTILL_HARVEST"}},
                        )
                        _write_outgoing_chunks(w_out)
                        res_payload = {{
                            "cmd_id": cid,
                            "status": "OK",
                            "card_id": {card_id},
                            "steps_delta": steps_delta,
                            "elapsed_sec": round(time.time() - t_c0, 2),
                            "summary": summary,
                        }}
                        tmp_d = FLEET_DIR / f"done_{{cid}}.json.tmp"
                        tmp_d.write_text(json.dumps(res_payload, indent=2), encoding="utf-8")
                        os.replace(tmp_d, FLEET_DIR / f"done_{{cid}}.json")

                    elif action == "EVAL":
                        orig_ema = {{k: v.detach().clone() for k, v in engine.ema_net.state_dict().items()}}
                        try:
                            ev_w = _materialize_chunked(FLEET_DIR / "eval_weights.pt")
                            if cmd.get("use_eval_weights", True) and ev_w.is_file():
                                _, e_sd, _ = load_any_state_dicts(ev_w, device=dev)
                                engine.ema_net.load_state_dict(align_state_dict_to_network(engine.ema_net, e_sd))
                            jobs = [EvalJob(**jd) for jd in cmd["jobs"]]
                            rep = engine.evaluate_jobs_warm(
                                jobs,
                                use_ema=True,
                                temperature=float(cmd.get("temperature", 0.0)),
                                max_decisions_per_seat=int(cmd.get("max_decisions_per_seat", 2200)),
                            )
                        finally:
                            engine.ema_net.load_state_dict(orig_ema)

                        eval_p = FLEET_DIR / f"eval_out_{{cid}}.json"
                        tmp_e = FLEET_DIR / f"eval_out_{{cid}}.json.tmp"
                        tmp_e.write_text(json.dumps(rep), encoding="utf-8")
                        os.replace(tmp_e, eval_p)

                        tmp_d = FLEET_DIR / f"done_{{cid}}.json.tmp"
                        tmp_d.write_text(
                            json.dumps({{
                                "cmd_id": cid,
                                "status": "OK",
                                "card_id": {card_id},
                                "episodes": rep["total"],
                                "mean_floor": rep["mean_floor"],
                                "win_rate": rep["win_rate"],
                                "elapsed_sec": round(time.time() - t_c0, 2),
                            }}),
                            encoding="utf-8",
                        )
                        os.replace(tmp_d, FLEET_DIR / f"done_{{cid}}.json")
            time.sleep(1.0)
    except Exception:
        traceback.print_exc()
        (FLEET_DIR / "daemon_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        sys.exit(1)


if __name__ == "__main__":
    _daemon_main()
"""


@dataclass
class LiveCardState:
    spec: CardSpec
    ready_info: dict[str, Any]
    printed_log_chars: int = 0
    next_cmd_id: int = 1


class MultiGPUColabCoordinator:
    """Orchestrates persistent multi-GPU Colab training, DiLoCo merging, and sharded A10 gating."""

    def __init__(
        self,
        out_dir: Path,
        init_ckpt: Path | None = None,
        max_cards: int = 6,
        d_model: int = 384,
        *,
        enable_v6: bool = False,
        enable_v7_lora: bool = False,
        lora_rank: int = 36,
        lora_alpha: float = 72.0,
        max_card_hours: float = 19.5,
        eval_every_gens: int = 1,
        eval_anchor_gen: int = 120,
        init_lr: float = 2.0e-4,
        init_full_kl: float = 1.60,
        full_kl_decay: float = 0.88,
        init_dagger_beta: float = 0.85,
        dagger_beta_decay: float = 0.80,
        dagger_act_temp: float = 0.18,
        full_kl_override: float | None = None,
        dagger_beta_override: float | None = None,
        init_macro_kl: float = 0.0,
        macro_kl_decay: float = 0.62,
        pure_rl_after_gen: int = 16,
        macro_kl_override: float | None = None,
        teachers_dir: Path | None = None,
    ) -> None:
        self.out_dir = out_dir
        self.ckpt_dir = out_dir / "checkpoints"
        self.eval_dir = out_dir / "eval"
        self.sync_dir = out_dir / "sync"
        for d in (self.out_dir, self.ckpt_dir, self.eval_dir, self.sync_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.enable_v6 = bool(enable_v6)
        self.enable_v7_lora = bool(enable_v7_lora)
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.max_card_hours = float(max_card_hours)
        self.eval_every_gens = max(1, int(eval_every_gens))
        self.eval_anchor_gen = int(eval_anchor_gen)
        self.state_path = self.out_dir / "fleet_state.json"
        self.gen_log_path = self.out_dir / "generations.jsonl"
        self.master_cur_fp16 = self.sync_dir / "master_current_fp16.pt"
        self.master_best_fp16 = self.sync_dir / "master_best_fp16.pt"
        self.master_v6_anchor_fp16 = self.sync_dir / "master_v6_anchor_fp16.pt"
        self.velocity_path = self.sync_dir / "outer_velocity.pt"
        self.vault_path = self.sync_dir / "winning_vault_v6.pt"
        self.top_champions_dir = self.sync_dir / ("top_champions_v6" if self.enable_v6 else "top_champions")
        self.champion_full_ckpt = self.ckpt_dir / "best_dev_a10.pt"
        self.latest_full_ckpt = self.ckpt_dir / "latest.pt"

        self.init_ckpt = init_ckpt
        self.max_cards = max(1, min(max_cards, len(DEFAULT_FLEET_SPECS)))
        self.d_model = d_model
        self.full_kl_decay = float(full_kl_decay)
        self.dagger_beta_decay = float(dagger_beta_decay)
        self.dagger_act_temp = float(dagger_act_temp)
        self.full_kl_override = float(full_kl_override) if full_kl_override is not None else None
        self.dagger_beta_override = float(dagger_beta_override) if dagger_beta_override is not None else None
        self.macro_kl_decay = float(macro_kl_decay)
        self.pure_rl_after_gen = int(pure_rl_after_gen)
        self.macro_kl_override = float(macro_kl_override) if macro_kl_override is not None else None
        self.teachers_dir = resolve_default_teachers_dir(teachers_dir)
        self.cat = get_default_eera_catalog()
        self.mcfg = EERAModelConfig(
            d_model=d_model,
            num_identities=self.cat.num_identities,
            enable_v6_adapters=self.enable_v6,
            enable_v7_lora=self.enable_v7_lora,
            lora_rank=self.lora_rank,
            lora_alpha=self.lora_alpha,
        )
        self.live_cards: dict[int, LiveCardState] = {}
        self._probed_max_concurrent: int | None = None
        self.v6_gens_completed: int = 0
        self.v6_best_comp_score: float = -1.0

        # Load or initialize persistent coordinator state
        if self.state_path.is_file() and self.master_cur_fp16.is_file():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.generation: int = int(st.get("generation", 0))
            self.total_fleet_steps: int = int(st.get("total_fleet_steps", 0))
            self.best_comp_score: float = float(st.get("best_comp_score", -1.0))
            self.v6_best_comp_score = float(st.get("v6_best_comp_score", -1.0))
            bds = st.get("best_dev_tuple", [0.0, 0.0, 0.0])
            self.best_dev_tuple: tuple[float, float, float] = (float(bds[0]), float(bds[1]), float(bds[2]))
            self.master_lr: float = float(st.get("master_lr", init_lr))
            self.hp_coef: float = float(st.get("hp_coef", 0.045))
            self.macro_ent_coef: float = min(0.0055, float(st.get("macro_ent_coef", 0.0045)))
            self.combat_ent_coef: float = min(0.0015, float(st.get("combat_ent_coef", 0.0012)))
            self.macro_kl_coef: float = float(st.get("macro_kl_coef", init_macro_kl))
            self.full_kl_coef: float = float(st.get("full_kl_coef", init_full_kl))
            self.dagger_beta: float = float(st.get("dagger_beta", init_dagger_beta))
            self.character_weights: list[float] = list(
                st.get("character_weights", [1.0] * len(PLAYABLE_CHARACTERS))
            )
            self.next_cmd_seq: int = int(st.get("next_cmd_seq", 100))
            self.stagnant_gens: int = int(st.get("stagnant_gens", 0))
            self.v6_gens_completed = int(st.get("v6_gens_completed", 0))
            if self.macro_kl_override is not None:
                self.macro_kl_coef = self.macro_kl_override
            if self.full_kl_override is not None:
                self.full_kl_coef = self.full_kl_override
            if self.dagger_beta_override is not None:
                self.dagger_beta = self.dagger_beta_override

            # Seamless Zero-Drop V5.7 -> V6.0 / V6.0 -> V7.0 Handoff Upgrade on Champion Weights!
            if (self.enable_v6 or self.enable_v7_lora) and self.master_best_fp16.is_file():
                m_b_chk, e_b_chk, ck_b_chk = load_any_state_dicts(self.master_best_fp16, device="cpu")
                need_v6_upg = self.enable_v6 and not any(k.startswith("v6_") for k in m_b_chk)
                need_v7_upg = self.enable_v7_lora and not any("v7_lora_" in k for k in m_b_chk)
                if need_v6_upg or need_v7_upg:
                    net_upg = EERANetwork(self.mcfg)
                    ema_upg = EERANetwork(self.mcfg)
                    src_m_upg = e_b_chk if need_v7_upg else m_b_chk
                    net_upg.load_state_dict(align_state_dict_to_network(net_upg, src_m_upg))
                    ema_upg.load_state_dict(align_state_dict_to_network(ema_upg, e_b_chk))
                    g_b_chk = int(ck_b_chk.get("update", self.generation))
                    save_compact_fp16_weights(
                        self.master_best_fp16,
                        net_upg,
                        ema_upg,
                        update=g_b_chk,
                        global_steps=self.total_fleet_steps,
                    )
                    save_compact_fp16_weights(
                        self.master_cur_fp16,
                        net_upg,
                        ema_upg,
                        update=g_b_chk,
                        global_steps=self.total_fleet_steps,
                    )
                    if self.velocity_path.is_file():
                        self.velocity_path.unlink()
                    self.master_lr = float(init_lr)
                    self.stagnant_gens = 0
                    self._save_state()
                    print(
                        f"[Coordinator Upgrade] Upgraded champion (Gen {g_b_chk}, comp={self.best_comp_score:.3f}) "
                        f"-> V6={self.enable_v6}, V7_LoRA={self.enable_v7_lora} with 0.0 step-0 output perturbation!",
                        flush=True,
                    )

            print(
                f"[Coordinator] Loaded existing fleet state (V6={self.enable_v6}, V7={self.enable_v7_lora}): gen={self.generation}, "
                f"fleet_steps={self.total_fleet_steps:,}, best_comp={self.best_comp_score:.3f}, "
                f"v6_anchor={self.v6_best_comp_score:.3f}, best_dev={self.best_dev_tuple}, lr={self.master_lr:.2e}, "
                f"full_kl={self.full_kl_coef:.3f}, dagger_beta={self.dagger_beta:.3f}",
                flush=True,
            )
            if self.master_best_fp16.is_file() and self.best_comp_score > 0.0 and not any(self.top_champions_dir.glob("champ_g*.pt")):
                m_b0, e_b0, ck_b0 = load_any_state_dicts(self.master_best_fp16, device="cpu")
                g_b0 = int(ck_b0.get("update", self.generation))
                self._archive_top_champion(g_b0, self.best_comp_score, m_b0, e_b0)
        else:
            self.generation = 0
            self.total_fleet_steps = 0
            self.best_comp_score = -1.0
            self.v6_best_comp_score = -1.0
            self.best_dev_tuple = (0.0, 0.0, 0.0)
            self.master_lr = float(init_lr)
            self.hp_coef = 0.045
            self.macro_ent_coef = 0.0045
            self.combat_ent_coef = 0.0012
            self.macro_kl_coef = float(self.macro_kl_override if self.macro_kl_override is not None else init_macro_kl)
            self.full_kl_coef = float(self.full_kl_override if self.full_kl_override is not None else init_full_kl)
            self.dagger_beta = float(self.dagger_beta_override if self.dagger_beta_override is not None else init_dagger_beta)
            self.character_weights = [1.0] * len(PLAYABLE_CHARACTERS)
            self.next_cmd_seq = 10
            self.stagnant_gens = 0
            self.v6_gens_completed = 0
            self._init_master_weights()

    def _init_master_weights(self) -> None:
        net = EERANetwork(self.mcfg)
        ema_net = EERANetwork(self.mcfg)
        if self.init_ckpt is not None and self.init_ckpt.is_file():
            m_sd, e_sd, ck = load_any_state_dicts(self.init_ckpt, device="cpu")
            # Anchor BOTH net and ema_net trunks identically to champion e_sd when upgrading to V7 frozen-trunk LoRA!
            src_net_sd = e_sd if (self.enable_v7_lora and not any("v7_lora_" in k for k in m_sd)) else m_sd
            net.load_state_dict(align_state_dict_to_network(net, src_net_sd))
            ema_net.load_state_dict(align_state_dict_to_network(ema_net, e_sd))
            self.total_fleet_steps = int(ck.get("global_steps", 0))
            print(
                f"[Coordinator] Initialized master weights from {self.init_ckpt} "
                f"(prior steps={self.total_fleet_steps:,}, V6={self.enable_v6}, V7_LoRA={self.enable_v7_lora})",
                flush=True,
            )
        else:
            ema_net.load_state_dict(net.state_dict())
            print("[Coordinator] Initialized fresh master weights from scratch.", flush=True)

        save_compact_fp16_weights(self.master_cur_fp16, net, ema_net, global_steps=self.total_fleet_steps)
        save_compact_fp16_weights(self.master_best_fp16, net, ema_net, global_steps=self.total_fleet_steps)
        save_eera_checkpoint(
            self.champion_full_ckpt,
            net,
            ema_net,
            None,
            0,
            self.total_fleet_steps,
            self.best_dev_tuple,
            TrainConfig(
                run_dir=str(self.out_dir),
                enable_v6=self.enable_v6,
                enable_v7_lora=self.enable_v7_lora,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            ),
        )
        self._save_state()

    def _save_state(self) -> None:
        payload = {
            "generation": self.generation,
            "total_fleet_steps": self.total_fleet_steps,
            "best_comp_score": self.best_comp_score,
            "v6_best_comp_score": self.v6_best_comp_score,
            "best_dev_tuple": list(self.best_dev_tuple),
            "master_lr": self.master_lr,
            "hp_coef": self.hp_coef,
            "macro_ent_coef": self.macro_ent_coef,
            "combat_ent_coef": self.combat_ent_coef,
            "macro_kl_coef": self.macro_kl_coef,
            "full_kl_coef": self.full_kl_coef,
            "dagger_beta": self.dagger_beta,
            "character_weights": self.character_weights,
            "next_cmd_seq": self.next_cmd_seq,
            "stagnant_gens": self.stagnant_gens,
            "enable_v6": self.enable_v6,
            "enable_v7_lora": self.enable_v7_lora,
            "v6_gens_completed": self.v6_gens_completed,
        }
        tmp = self.state_path.with_suffix(".tmp.json")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.state_path)

    def _alloc_cmd_id(self) -> int:
        self.next_cmd_seq += 1
        self._save_state()
        return self.next_cmd_seq

    def _ensure_single_card_vm(self, spec: CardSpec, allow_fail: bool = False) -> bool:
        """Check if ``spec`` is already alive on Colab, otherwise allocate sequentially."""
        try:
            chk = _colab_cmd(spec, ["ls", "-s", spec.session, "/content"], timeout=45, check=False)
            if chk.returncode == 0:
                print(f"[Fleet] Card {spec.card_id} ({spec.session!r}) VM is alive!", flush=True)
                return True
        except subprocess.TimeoutExpired:
            pass

        _colab_cmd(spec, ["stop", "-s", spec.session], timeout=35, check=False)
        if not allow_fail:
            time.sleep(15.0)
        high_tier_flags = [fl for fl in spec.preferred_flags if tuple(fl) != ("--gpu", "T4")]
        fallback_flags = [fl for fl in spec.preferred_flags if tuple(fl) == ("--gpu", "T4")]
        flag_passes = (
            [high_tier_flags, high_tier_flags, fallback_flags]
            if (not allow_fail and high_tier_flags)
            else [list(spec.preferred_flags)]
        )
        for pass_idx, flag_list in enumerate(flag_passes):
            if pass_idx == 1:
                time.sleep(15.0)
            for flags in flag_list:
                label = " ".join(flags)
                retries = "1" if ("T4" in flags and not allow_fail) else "0"
                print(f"[Fleet] Requesting Card {spec.card_id} ({spec.session!r}) with {label} ...", flush=True)
                try:
                    res = _colab_cmd(
                        spec,
                        ["new", "-s", spec.session, *flags],
                        timeout=140 if retries != "0" else 75,
                        check=False,
                        retries_env=retries,
                    )
                    if res.returncode == 0:
                        print(f"[Fleet] Provisioned Card {spec.card_id} ({label})!", flush=True)
                        return True
                except subprocess.TimeoutExpired:
                    _colab_cmd(spec, ["stop", "-s", spec.session], timeout=35, check=False)
        print(f"[Fleet] Card {spec.card_id} could not allocate (account concurrency cap or region quota).", flush=True)
        return False

    def _bootstrap_card_daemon(
        self,
        spec: CardSpec,
        code_tar: Path,
        teachers_tar: Path | None,
        tmp_dir: Path,
        *,
        redeploy: bool = False,
    ) -> LiveCardState | None:
        """Reuse warm ``gpu_daemon.py`` if already running on ``spec`` (unless ``redeploy``), else upload & start it."""
        ready_local = tmp_dir / f"ready_c{spec.card_id}.json"
        if not redeploy:
            dl_r = _colab_cmd(
                spec,
                ["download", "-s", spec.session, "/content/fleet/ready.json", str(ready_local)],
                timeout=35,
                check=False,
            )
            if dl_r.returncode == 0 and ready_local.is_file():
                rinfo = json.loads(ready_local.read_text(encoding="utf-8"))
                # Enforce exact V5.7 vs V6.0 vs V7.0 daemon architecture parity!
                if (
                    bool(rinfo.get("enable_v6", False)) == self.enable_v6
                    and bool(rinfo.get("enable_v7_lora", False)) == self.enable_v7_lora
                ):
                    chk_py = tmp_dir / f"chk_pid_{spec.card_id}.py"
                    chk_py.write_text(
                        "import json, os\n"
                        "from pathlib import Path\n"
                        "if Path('/content/fleet/daemon_error.txt').is_file():\n"
                        "    raise SystemExit('DAEMON_ERROR_PRESENT')\n"
                        "pid = int(Path('/content/fleet/daemon.pid').read_text().strip())\n"
                        "os.kill(pid, 0)\n"
                        "st_txt = Path(f'/proc/{pid}/stat').read_text()\n"
                        "if ') Z ' in st_txt:\n"
                        "    raise SystemExit('DAEMON_ZOMBIE')\n"
                        "print('DAEMON_ALIVE', pid)\n",
                        encoding="utf-8",
                    )
                    alive = _colab_cmd(
                        spec,
                        ["exec", "-s", spec.session, "--timeout", "20", "-f", str(chk_py)],
                        timeout=30,
                        check=False,
                    )
                    if alive.returncode == 0 and "DAEMON_ALIVE" in alive.stdout:
                        if "booted_at" not in rinfo:
                            rinfo["booted_at"] = time.time()
                        log_local = tmp_dir / f"init_log_c{spec.card_id}.log"
                        dl_l = _colab_cmd(
                            spec,
                            ["download", "-s", spec.session, "/content/fleet/daemon.log", str(log_local)],
                            timeout=35,
                            check=False,
                        )
                        cur_chars = (
                            len(log_local.read_text(encoding="utf-8", errors="replace"))
                            if (dl_l.returncode == 0 and log_local.is_file())
                            else 0
                        )
                        print(
                            f"[Fleet] Reconnected to WARM daemon on Card {spec.card_id} ({rinfo['gpu_name']}, "
                            f"{rinfo['num_envs']} warm SpireHosts, {rinfo['ram_gib']} GiB RAM, V6={self.enable_v6}, V7={self.enable_v7_lora})!",
                            flush=True,
                        )
                        return LiveCardState(spec=spec, ready_info=rinfo, printed_log_chars=cur_chars)
                else:
                    print(
                        f"[Fleet] Card {spec.card_id} daemon flags (v6={rinfo.get('enable_v6')}, v7={rinfo.get('enable_v7_lora')}) "
                        f"!= ({self.enable_v6}, {self.enable_v7_lora}); redeploying updated daemon cleanly ...",
                        flush=True,
                    )

        print(
            f"[Fleet] Bootstrapping persistent daemon on Card {spec.card_id} "
            f"({spec.session!r}, V6={self.enable_v6}, V7={self.enable_v7_lora}) ...",
            flush=True,
        )
        mk_py = tmp_dir / f"mkdir_{spec.card_id}.py"
        mk_py.write_text(
            "import glob, os, shutil, subprocess\nfrom pathlib import Path\n"
            "subprocess.run(['pkill', '-9', '-f', 'gpu_daemon.py'], check=False)\n"
            "subprocess.run(['pkill', '-9', '-f', 'macro_teacher_worker.py'], check=False)\n"
            "subprocess.run(['pkill', '-9', '-f', 'SpireHost.dll'], check=False)\n"
            "for fp in glob.glob('/content/teachers_v22.tar*'):\n"
            "    try: os.remove(fp)\n"
            "    except OSError: pass\n"
            "p = Path('/content/fleet')\n"
            "if p.exists(): shutil.rmtree(p)\n"
            "p.mkdir(parents=True, exist_ok=True)\n"
            "print('FLEET_DIR_OK')\n",
            encoding="utf-8",
        )
        for _att_mk in range(1, 4):
            mk_r = _colab_cmd(spec, ["exec", "-s", spec.session, "--timeout", "25", "-f", str(mk_py)], timeout=40, check=False)
            if mk_r.returncode == 0 and "FLEET_DIR_OK" in mk_r.stdout:
                break
            _colab_cmd(spec, ["restart-kernel", "-s", spec.session], timeout=35, check=False)
            time.sleep(2)

        # Upload SpireHost archive only if not already present on VM
        has_host = _colab_cmd(spec, ["ls", "-s", spec.session, "/content/spire_host_linux.tar.gz"], timeout=25, check=False)
        if has_host.returncode != 0:
            _upload_reliable(spec, DEFAULT_HOST_TAR, "/content/spire_host_linux.tar.gz", tmp_dir)

        _ = teachers_tar  # gpu_daemon.py downloads v2.2 teachers directly at 10Gbps in ~3s
        _upload_reliable(spec, code_tar, "/content/eera_code_bundle.tar.gz", tmp_dir)
        _upload_reliable(spec, self.master_cur_fp16, "/content/fleet/init_weights.pt", tmp_dir)
        if self.enable_v6 and (not self.enable_v7_lora) and self.vault_path.is_file():
            _upload_reliable(spec, self.vault_path, "/content/fleet/winning_vault_v6.pt", tmp_dir)

        daemon_py = tmp_dir / f"gpu_daemon_c{spec.card_id}.py"
        daemon_py.write_text(
            make_gpu_daemon_script(
                spec.card_id,
                self.d_model,
                enable_v6=self.enable_v6,
                enable_v7_lora=self.enable_v7_lora,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
            ),
            encoding="utf-8",
        )
        _colab_cmd(
            spec,
            ["upload", "-s", spec.session, str(daemon_py), "/content/fleet/gpu_daemon.py"],
            timeout=60,
        )

        launch_py = tmp_dir / f"launch_c{spec.card_id}.py"
        launch_py.write_text(
            "import subprocess, sys\n"
            "logf = open('/content/fleet/daemon.log', 'w', encoding='utf-8')\n"
            "p = subprocess.Popen([sys.executable, '-u', '/content/fleet/gpu_daemon.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "print(f'DAEMON_STARTED={p.pid}', flush=True)\n",
            encoding="utf-8",
        )
        l_res = None
        for _att_l in range(1, 5):
            l_res = _colab_cmd(spec, ["exec", "-s", spec.session, "--timeout", "25", "-f", str(launch_py)], timeout=45, check=False)
            if l_res.returncode == 0 and "DAEMON_STARTED=" in l_res.stdout:
                break
            _colab_cmd(spec, ["restart-kernel", "-s", spec.session], timeout=35, check=False)
            time.sleep(3)
        if l_res is None or "DAEMON_STARTED=" not in l_res.stdout:
            raise RuntimeError(f"Card {spec.card_id} failed to launch daemon: {None if l_res is None else (l_res.stderr or l_res.stdout)}")
        print(f"[Fleet] Card {spec.card_id} daemon process launched: {l_res.stdout.strip()}", flush=True)

        # Wait up to 360s for .NET 10 + SpireHost workers to report ready.json
        t_b0 = time.time()
        printed = 0
        log_local = tmp_dir / f"boot_log_c{spec.card_id}.log"
        err_local = tmp_dir / f"err_c{spec.card_id}.txt"
        while time.time() - t_b0 < 360:
            if ready_local.exists():
                ready_local.unlink()
            dl_l = _colab_cmd(
                spec,
                ["download", "-s", spec.session, "/content/fleet/daemon.log", str(log_local)],
                timeout=35,
                check=False,
            )
            if dl_l.returncode == 0 and log_local.is_file():
                txt = log_local.read_text(encoding="utf-8", errors="replace")
                if len(txt) > printed:
                    for line in txt[printed:].splitlines():
                        print(f"  [Card{spec.card_id}] {line}", flush=True)
                    printed = len(txt)

            dl_e = _colab_cmd(
                spec,
                ["download", "-s", spec.session, "/content/fleet/daemon_error.txt", str(err_local)],
                timeout=25,
                check=False,
            )
            if dl_e.returncode == 0 and err_local.is_file():
                print(f"[Fleet] Card {spec.card_id} daemon boot error:\n{err_local.read_text()}", flush=True)
                return None

            dl_r = _colab_cmd(
                spec,
                ["download", "-s", spec.session, "/content/fleet/ready.json", str(ready_local)],
                timeout=30,
                check=False,
            )
            if dl_r.returncode == 0 and ready_local.is_file():
                rinfo = json.loads(ready_local.read_text(encoding="utf-8"))
                return LiveCardState(spec=spec, ready_info=rinfo, printed_log_chars=printed)
            time.sleep(6)

        print(f"[Fleet] Card {spec.card_id} timed out waiting for ready.json.", flush=True)
        return None

    def _rotate_expiring_cards(self, tmp_dir: Path) -> None:
        """Proactively rotate any Colab GPU VM older than ``max_card_hours`` (19.5h) between generations."""
        if self.max_card_hours <= 0.0 or not self.live_cards:
            return
        if (self.out_dir / "inflight_gen.json").is_file():
            return
        now_ts = time.time()
        limit_sec = self.max_card_hours * 3600.0
        for cid_card, cst in list(self.live_cards.items()):
            boot_ts = float(cst.ready_info.get("booted_at", 0.0))
            if boot_ts <= 0.0 or (now_ts - boot_ts) < limit_sec:
                continue
            age_h = (now_ts - boot_ts) / 3600.0
            print(
                f"[Fleet Proactive Rotation] Card {cid_card} ({cst.spec.session!r}) has run for {age_h:.2f}h "
                f"(>= {self.max_card_hours:.1f}h threshold); rotating VM cleanly before Colab 24h limit ...",
                flush=True,
            )
            if self.enable_v6:
                v_rot = tmp_dir / f"vault_rot_c{cid_card}.pt"
                try:
                    _download_reliable(cst.spec, "/content/fleet/winning_vault_out.pt", v_rot, tmp_dir)
                    merge_v6_win_vault_files(self.vault_path, [v_rot])
                except Exception:
                    pass
            _colab_cmd(cst.spec, ["stop", "-s", cst.spec.session], timeout=60, check=False)
            self.live_cards.pop(cid_card, None)
            self._probed_max_concurrent = None

    def ensure_fleet_ready(self, tmp_dir: Path, *, redeploy_daemons: bool = False) -> None:
        """Ensure up to ``max_cards`` Colab GPUs are provisioned and running warm SpireHost daemons."""
        if redeploy_daemons:
            self.live_cards.clear()
            self._probed_max_concurrent = None
        else:
            self._rotate_expiring_cards(tmp_dir)
        if (
            self._probed_max_concurrent is not None
            and self._probed_max_concurrent < self.max_cards
            and (self.generation % 4 == 0)
        ):
            self._probed_max_concurrent = None
        if self._probed_max_concurrent is not None and len(self.live_cards) >= self._probed_max_concurrent:
            return

        code_tar = build_code_bundle(tmp_dir / "eera_code_bundle.tar.gz")
        active_specs: list[CardSpec] = []
        target_cap = self._probed_max_concurrent if self._probed_max_concurrent is not None else self.max_cards

        # Allocate VMs sequentially (Colab rejects simultaneous /assign calls on the same account)
        for idx, spec in enumerate(DEFAULT_FLEET_SPECS[:target_cap]):
            if spec.card_id in self.live_cards:
                active_specs.append(spec)
                continue
            ok = self._ensure_single_card_vm(spec, allow_fail=(idx >= 1))
            if ok:
                active_specs.append(spec)
            elif idx >= 1 and len(active_specs) >= 1:
                # Hit Google Colab account concurrent-VM ceiling -> stop probing higher slots immediately!
                self._probed_max_concurrent = len(active_specs)
                print(
                    f"[Fleet] Reached Colab account concurrency ceiling at {len(active_specs)} concurrent GPU VMs.",
                    flush=True,
                )
                break

        if not active_specs:
            raise RuntimeError("No Colab GPU cards could be allocated!")

        # Bootstrap daemons in parallel across all allocated cards!
        to_boot = [sp for sp in active_specs if sp.card_id not in self.live_cards]
        if to_boot:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_boot)) as ex:
                futs = {
                    ex.submit(self._bootstrap_card_daemon, sp, code_tar, None, tmp_dir, redeploy=redeploy_daemons): sp
                    for sp in to_boot
                }
                for fut in concurrent.futures.as_completed(futs):
                    sp = futs[fut]
                    st = fut.result()
                    if st is not None:
                        self.live_cards[sp.card_id] = st

        if not self.live_cards:
            raise RuntimeError("All Colab GPU daemons failed to initialize.")

        if self._probed_max_concurrent is None:
            self._probed_max_concurrent = len(self.live_cards)

        tot_envs = sum(int(c.ready_info["num_envs"]) for c in self.live_cards.values())
        print(
            f"[Fleet Ready] {len(self.live_cards)} GPU Cards active | "
            f"Total Parallel Real SpireHost Envs = {tot_envs}",
            flush=True,
        )

    def _run_fleet_commands(
        self,
        per_card_cmds: dict[int, dict[str, Any]],
        tmp_dir: Path,
        *,
        upload_files: dict[int, tuple[Path, str]] | None = None,
        timeout_sec: int = 1800,
        send_commands: bool = True,
    ) -> dict[int, dict[str, Any]]:
        """Dispatch ``cmd.json`` to multiple cards in parallel, stream live logs, keep kernels warm, and collect replies."""
        hb_py = tmp_dir / "hb.py"
        hb_py.write_text(
            "import os\nfrom pathlib import Path\n"
            "pf = Path('/content/fleet/daemon.pid')\n"
            "try:\n"
            "    os.kill(int(pf.read_text().strip()), 0)\n"
            "    print('DAEMON_OK')\n"
            "except Exception:\n"
            "    print('DAEMON_DEAD')\n",
            encoding="utf-8",
        )

        def _send_one(cid_card: int) -> bool:
            cstate = self.live_cards[cid_card]
            try:
                if upload_files and cid_card in upload_files:
                    uf_entry = upload_files[cid_card]
                    if (
                        isinstance(uf_entry, tuple)
                        and len(uf_entry) == 2
                        and isinstance(uf_entry[1], str)
                    ):
                        pairs = [uf_entry]
                    else:
                        pairs = list(uf_entry)  # type: ignore[arg-type]
                    for src_p, dst_remote in pairs:
                        _upload_reliable(cstate.spec, src_p, dst_remote, tmp_dir)
                cmd_file = tmp_dir / f"cmd_c{cid_card}.json"
                cmd_file.write_text(json.dumps(per_card_cmds[cid_card]), encoding="utf-8")
                _colab_cmd(
                    cstate.spec,
                    ["upload", "-s", cstate.spec.session, str(cmd_file), "/content/fleet/cmd.json"],
                    timeout=60,
                )
                return True
            except Exception as exc:
                print(f"[Fleet Warning] Card {cid_card} failed command dispatch ({exc}); marking offline.", flush=True)
                return False

        pending_cards: set[int] = set()
        if send_commands:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(per_card_cmds))) as ex:
                fmap = {ex.submit(_send_one, k): k for k in per_card_cmds}
                for fut in concurrent.futures.as_completed(fmap):
                    k = fmap[fut]
                    if fut.result():
                        pending_cards.add(k)
                    else:
                        self.live_cards.pop(k, None)
        else:
            for k in per_card_cmds:
                if k in self.live_cards:
                    pending_cards.add(k)

        done_results: dict[int, dict[str, Any]] = {}
        hb_fail_counts: dict[int, int] = {}
        t0 = time.time()
        poll_n = 0

        while pending_cards and (time.time() - t0 < timeout_sec):
            poll_n += 1
            for k in list(pending_cards):
                cstate = self.live_cards.get(k)
                if cstate is None:
                    pending_cards.discard(k)
                    continue
                cmd_id = int(per_card_cmds[k]["cmd_id"])

                # Stream new daemon.log lines
                log_p = tmp_dir / f"live_log_c{k}.log"
                if log_p.exists():
                    log_p.unlink()
                dl_l = _colab_cmd(
                    cstate.spec,
                    ["download", "-s", cstate.spec.session, "/content/fleet/daemon.log", str(log_p)],
                    timeout=45,
                    check=False,
                )
                if dl_l.returncode == 0 and log_p.is_file():
                    hb_fail_counts[k] = 0
                    txt = log_p.read_text(encoding="utf-8", errors="replace")
                    if len(txt) > cstate.printed_log_chars:
                        tag = f"Card{k}:{cstate.ready_info['num_envs']}env"
                        for line in txt[cstate.printed_log_chars :].splitlines():
                            print(f"  [{tag}] {line}", flush=True)
                        cstate.printed_log_chars = len(txt)

                # Check done_{cmd_id}.json
                done_p = tmp_dir / f"done_c{k}_{cmd_id}.json"
                if done_p.exists():
                    done_p.unlink()
                dl_d = _colab_cmd(
                    cstate.spec,
                    ["download", "-s", cstate.spec.session, f"/content/fleet/done_{cmd_id}.json", str(done_p)],
                    timeout=35,
                    check=False,
                )
                if dl_d.returncode == 0 and done_p.is_file():
                    done_results[k] = json.loads(done_p.read_text(encoding="utf-8"))
                    pending_cards.discard(k)
                    continue

                # Check daemon crash
                err_p = tmp_dir / f"err_check_c{k}.txt"
                if err_p.exists():
                    err_p.unlink()
                dl_e = _colab_cmd(
                    cstate.spec,
                    ["download", "-s", cstate.spec.session, "/content/fleet/daemon_error.txt", str(err_p)],
                    timeout=25,
                    check=False,
                )
                if dl_e.returncode == 0 and err_p.is_file():
                    print(f"[Fleet Error] Card {k} daemon crashed:\n{err_p.read_text()}", flush=True)
                    self.live_cards.pop(k, None)
                    pending_cards.discard(k)

            # Jupyter kernel keepalive + daemon PID + Colab 24h VM rotation check every ~40s across all live cards
            if pending_cards and (poll_n % 4 == 0):
                for k_live, cst in list(self.live_cards.items()):
                    try:
                        hb_r = _colab_cmd(
                            cst.spec,
                            ["exec", "-s", cst.spec.session, "--timeout", "15", "-f", str(hb_py)],
                            timeout=22,
                            check=False,
                        )
                        if hb_r.returncode == 0:
                            hb_fail_counts[k_live] = 0
                            if "DAEMON_DEAD" in hb_r.stdout and k_live in pending_cards:
                                cid_chk = int(per_card_cmds[k_live]["cmd_id"])
                                done_chk = tmp_dir / f"done_deadchk_c{k_live}_{cid_chk}.json"
                                dl_dc = _colab_cmd(
                                    cst.spec,
                                    ["download", "-s", cst.spec.session, f"/content/fleet/done_{cid_chk}.json", str(done_chk)],
                                    timeout=25,
                                    check=False,
                                )
                                if dl_dc.returncode == 0 and done_chk.is_file():
                                    done_results[k_live] = json.loads(done_chk.read_text(encoding="utf-8"))
                                else:
                                    print(f"[Fleet Warning] Card {k_live} daemon exited unexpectedly (OOM/SIGKILL); continuing with surviving fleet.", flush=True)
                                self.live_cards.pop(k_live, None)
                                pending_cards.discard(k_live)
                        else:
                            hb_fail_counts[k_live] = hb_fail_counts.get(k_live, 0) + 1
                            sess_r = _colab_cmd(cst.spec, ["sessions"], timeout=20, check=False)
                            sess_out = (sess_r.stdout or "") + (sess_r.stderr or "")
                            session_gone = (
                                sess_r.returncode == 0
                                and ("No active sessions" in sess_out or cst.spec.session not in sess_out)
                            )
                            if session_gone or hb_fail_counts[k_live] >= 3:
                                print(
                                    f"[Fleet Warning] Card {k_live} Colab VM session '{cst.spec.session}' disconnected/rotated "
                                    f"(24h limit or preemption, hb_fails={hb_fail_counts[k_live]}); triggering instant Auto-Heal.",
                                    flush=True,
                                )
                                self.live_cards.pop(k_live, None)
                                pending_cards.discard(k_live)
                    except Exception:
                        pass

            if pending_cards:
                time.sleep(10)

        return done_results

    def evaluate_sharded_on_fleet(
        self,
        weights_fp16_path: Path,
        jobs: Sequence[EvalJob],
        tmp_dir: Path,
        *,
        max_decisions_per_seat: int = 2200,
    ) -> dict[str, Any]:
        """Shard ``jobs`` proportionally to each card's ``num_envs`` across all warm GPUs in parallel."""
        t0 = time.time()
        cards_sorted = sorted(self.live_cards.values(), key=lambda c: c.spec.card_id)
        if not cards_sorted:
            raise RuntimeError("No live cards available for evaluation.")

        env_counts = [max(1, int(c.ready_info["num_envs"])) for c in cards_sorted]
        tot_envs = sum(env_counts)
        N = len(jobs)

        # Interleave/stride or proportional slice across panels so both 1P and 4P Co-op balance evenly!
        # Round-robin weighted assignment ensures 4P jobs don't clump on a single card!
        buckets: list[list[dict[str, Any]]] = [[] for _ in cards_sorted]
        cum_targets = np.array(env_counts, dtype=np.float64) / float(tot_envs)
        assigned_counts = np.zeros(len(cards_sorted), dtype=np.float64)

        for idx_j, jb in enumerate(jobs):
            ratios = assigned_counts / np.maximum(1e-6, cum_targets * max(1, idx_j + 1))
            pick = int(np.argmin(ratios))
            buckets[pick].append(asdict(jb))
            assigned_counts[pick] += 1.0

        # Convert dual (153 MiB) checkpoint to EMA-only (76.5 MiB) for 2x faster sharded upload
        _, e_sd_eval, _ = load_any_state_dicts(weights_fp16_path, device="cpu")
        ema_tmp_net = EERANetwork(self.mcfg)
        ema_tmp_net.load_state_dict(align_state_dict_to_network(ema_tmp_net, e_sd_eval))
        slim_eval_p = tmp_dir / f"slim_ema_{int(time.time()*1000)}.pt"
        save_ema_only_fp16(slim_eval_p, ema_tmp_net)

        per_card_cmds: dict[int, dict[str, Any]] = {}
        uploads: dict[int, Any] = {}
        cmd_ids: dict[int, int] = {}
        for idx_c, cst in enumerate(cards_sorted):
            if not buckets[idx_c]:
                continue
            cid = self._alloc_cmd_id()
            cmd_ids[cst.spec.card_id] = cid
            per_card_cmds[cst.spec.card_id] = {
                "cmd_id": cid,
                "action": "EVAL",
                "use_eval_weights": True,
                "temperature": 0.0,
                "max_decisions_per_seat": max_decisions_per_seat,
                "jobs": buckets[idx_c],
            }
            uploads[cst.spec.card_id] = (slim_eval_p, "/content/fleet/eval_weights.pt")

        done_map = self._run_fleet_commands(per_card_cmds, tmp_dir, upload_files=uploads, timeout_sec=4200)

        shard_reports: list[dict[str, Any]] = []
        for card_id, cid in cmd_ids.items():
            if card_id not in done_map or card_id not in self.live_cards:
                continue
            cst = self.live_cards[card_id]
            local_ev = tmp_dir / f"eval_out_c{card_id}_{cid}.json"
            _colab_cmd(
                cst.spec,
                ["download", "-s", cst.spec.session, f"/content/fleet/eval_out_{cid}.json", str(local_ev)],
                timeout=120,
            )
            shard_reports.append(json.loads(local_ev.read_text(encoding="utf-8")))

        # If any card dropped mid-eval, evaluate any missing jobs on a surviving card
        done_job_ids = {ep["job_id"] for rep in shard_reports for ep in rep.get("episodes", ())}
        missing_jobs = [jb for jb in jobs if jb.job_id not in done_job_ids]
        if missing_jobs and self.live_cards:
            surv = next(iter(self.live_cards.values()))
            cid_fb = self._alloc_cmd_id()
            fb_cmd = {
                surv.spec.card_id: {
                    "cmd_id": cid_fb,
                    "action": "EVAL",
                    "use_eval_weights": True,
                    "temperature": 0.0,
                    "max_decisions_per_seat": max_decisions_per_seat,
                    "jobs": [asdict(jb) for jb in missing_jobs],
                }
            }
            self._run_fleet_commands(fb_cmd, tmp_dir, timeout_sec=4200)
            local_fb = tmp_dir / f"eval_fb_{cid_fb}.json"
            _colab_cmd(
                surv.spec,
                ["download", "-s", surv.spec.session, f"/content/fleet/eval_out_{cid_fb}.json", str(local_fb)],
                timeout=120,
            )
            shard_reports.append(json.loads(local_fb.read_text(encoding="utf-8")))

        return merge_eval_reports(shard_reports, elapsed_sec=round(time.time() - t0, 2))

    def _diloco_merge_workers(
        self,
        worker_files: list[tuple[Path, int]],
        out_soup_fp16: Path,
        *,
        nesterov_mu: float = 0.25,
        outer_lr: float = 0.80,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Combine worker checkpoints via step-weighted DiLoCo Outer-Nesterov + EMA Model Soup."""
        net_ref = EERANetwork(self.mcfg)
        ema_ref = EERANetwork(self.mcfg)
        raw_bm, raw_be, _ = load_any_state_dicts(self.master_cur_fp16, device="cpu")
        base_m = align_state_dict_to_network(net_ref, raw_bm)
        base_e = align_state_dict_to_network(ema_ref, raw_be)
        tot_steps = max(1, sum(st for _, st in worker_files))

        # Load or initialize outer momentum buffer
        if nesterov_mu > 0.0 and self.velocity_path.is_file():
            vel: dict[str, torch.Tensor] = torch.load(self.velocity_path, map_location="cpu", weights_only=False)
        else:
            vel = {k: torch.zeros_like(v) for k, v in base_m.items() if v.is_floating_point()}

        worker_sds = []
        for p, st in worker_files:
            wm_r, we_r, ck_r = load_any_state_dicts(p, device="cpu")
            worker_sds.append(((align_state_dict_to_network(net_ref, wm_r), align_state_dict_to_network(ema_ref, we_r), ck_r), st))

        new_m: dict[str, torch.Tensor] = {}
        new_e: dict[str, torch.Tensor] = {}

        for k, v0 in base_m.items():
            if not v0.is_floating_point():
                new_m[k] = v0.clone()
                new_e[k] = base_e[k].clone()
                continue

            # Step-weighted pseudo-gradient delta_m = sum_i w_i * (theta_0 - theta_i)
            delta_m = torch.zeros_like(v0)
            soup_m = torch.zeros_like(v0)
            soup_e = torch.zeros_like(v0)
            for (m_i, e_i, _), st_i in worker_sds:
                w_i = float(st_i) / float(tot_steps)
                delta_m.add_(v0 - m_i[k], alpha=w_i)
                soup_m.add_(m_i[k], alpha=w_i)
                soup_e.add_(e_i[k], alpha=w_i)

            if len(worker_files) >= 2 and nesterov_mu > 0.0:
                v_prev = vel.get(k, torch.zeros_like(v0))
                v_new = nesterov_mu * v_prev + delta_m
                vel[k] = v_new
                upd_step = outer_lr * (nesterov_mu * v_new + delta_m)
                merged_m = v0 - upd_step
                # Blend DiLoCo outer-momentum trajectory with EMA soup for rock-solid critic/policy stability
                new_m[k] = 0.70 * merged_m + 0.30 * soup_e
                new_e[k] = 0.65 * soup_e + 0.35 * merged_m
            elif len(worker_files) >= 2:
                new_m[k] = soup_m
                new_e[k] = soup_e
            else:
                new_m[k] = worker_sds[0][0][0][k]
                new_e[k] = soup_e

        if nesterov_mu > 0.0:
            torch.save(vel, self.velocity_path)
        elif self.velocity_path.is_file():
            self.velocity_path.unlink()

        net_ref.load_state_dict(new_m)
        ema_ref.load_state_dict(new_e)
        save_compact_fp16_weights(out_soup_fp16, net_ref, ema_ref, update=self.generation, global_steps=self.total_fleet_steps)
        return new_m, new_e

    def _update_adaptive_curriculum(self, dev_rep: dict[str, Any]) -> None:
        """Boost sampling weight of any character lagging in A10 win rate OR mean floor on dev panels."""
        panels = dev_rep.get("panels", {})
        char_fls: list[float] = []
        char_wrs: list[float] = []
        for ch in PLAYABLE_CHARACTERS:
            pkey = f"{ch}-a10-dev1000"
            pdict = panels.get(pkey, {})
            fl = float(pdict.get("mean_floor", 10.0))
            wr = float(pdict.get("win_rate", 0.0))
            char_fls.append(max(3.0, fl))
            char_wrs.append(max(0.0, wr))
        max_fl = max(char_fls)
        max_wr = max(char_wrs)
        raw_w: list[float] = []
        for fl, wr in zip(char_fls, char_wrs):
            fl_term = (max_fl / fl) ** 0.55
            wr_term = ((max_wr + 0.045) / (wr + 0.035)) ** 0.50 if max_wr > 0.0 else 1.0
            if self.enable_v6:
                raw_w.append(min(1.22, max(0.84, (fl_term * wr_term) ** 0.55)))
            else:
                raw_w.append(min(1.75, max(0.65, fl_term * wr_term)))
        mean_w = float(np.mean(raw_w))
        self.character_weights = [round(w / mean_w, 3) for w in raw_w]
        paired = ", ".join(f"{c}:{w:.2f}" for c, w in zip(PLAYABLE_CHARACTERS, self.character_weights))
        print(f"[Curriculum] Next-gen character weights -> {paired}", flush=True)

    def _archive_top_champion(
        self,
        gen: int,
        comp_score: float,
        net_or_sd: EERANetwork | dict[str, torch.Tensor],
        ema_or_sd: EERANetwork | dict[str, torch.Tensor],
    ) -> None:
        """Keep top-5 highest-scoring generation FP16 checkpoints on disk for final SWA Model-Soup tournament."""
        top_dir = self.top_champions_dir
        top_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(
            top_dir.glob("champ_g*.pt"),
            key=lambda p: float(p.stem.split("_c")[-1]) if "_c" in p.stem else 0.0,
            reverse=True,
        )
        if len(existing) >= 5:
            min_sc = float(existing[4].stem.split("_c")[-1]) if "_c" in existing[4].stem else 0.0
            if comp_score <= min_sc:
                return
        if isinstance(net_or_sd, EERANetwork):
            net = net_or_sd
        else:
            net = EERANetwork(self.mcfg)
            net.load_state_dict(align_state_dict_to_network(net, net_or_sd))
        if isinstance(ema_or_sd, EERANetwork):
            ema_net = ema_or_sd
        else:
            ema_net = EERANetwork(self.mcfg)
            ema_net.load_state_dict(align_state_dict_to_network(ema_net, ema_or_sd))
        for dup_p in top_dir.glob(f"champ_g{gen:03d}_c*.pt"):
            dup_p.unlink(missing_ok=True)
        dst = top_dir / f"champ_g{gen:03d}_c{comp_score:07.3f}.pt"
        save_compact_fp16_weights(dst, net, ema_net, update=gen, global_steps=self.total_fleet_steps)
        existing = sorted(
            top_dir.glob("champ_g*.pt"),
            key=lambda p: float(p.stem.split("_c")[-1]) if "_c" in p.stem else 0.0,
            reverse=True,
        )
        for old_p in existing[5:]:
            try:
                old_p.unlink()
            except Exception:
                pass

    def run_bulk_predistill_generation(
        self,
        *,
        rounds_per_wave: int = 1500,
        epochs_high_mem: int = 6,
        epochs_standard: int = 8,
        lr_start: float = 2.6e-4,
        lr_end: float = 8.0e-5,
        student_slot_frac: float = 0.34,
        reset_best_anchor: bool = False,
        dev_per_char: int = 30,
        dev_coop_limit: int = 36,
        redeploy_daemons: bool = False,
    ) -> dict[str, Any]:
        """Phase-A Accelerator: Parallel 2-GPU 51-floor Teacher Harvest + Multi-Epoch Pure GPU Pre-Distillation."""
        dev_jobs = load_official_1p_a10_jobs(split="dev1000", limit_per_character=dev_per_char)
        if dev_coop_limit > 0:
            dev_jobs.extend(load_official_coop_a10_jobs(split="val", limit=dev_coop_limit))

        with tempfile.TemporaryDirectory(prefix="eera_predistill_") as tmpd:
            tmp_dir = Path(tmpd)
            self.ensure_fleet_ready(tmp_dir, redeploy_daemons=redeploy_daemons)

            if self.best_comp_score < 0.0:
                print(
                    f"\n=== [Gen 0 Anchor] Sharded Official A10 Dev Eval ({len(dev_jobs)} episodes across {len(self.live_cards)} GPUs) ===",
                    flush=True,
                )
                rep0 = self.evaluate_sharded_on_fleet(self.master_cur_fp16, dev_jobs, tmp_dir)
                self.best_comp_score = composite_a10_score(rep0)
                self.best_dev_tuple = (
                    float(rep0["win_rate"]),
                    float(rep0["mean_floor"]),
                    float(rep0["mean_bosses_won"]),
                )
                (self.eval_dir / "dev_a10_gen_000.json").write_text(json.dumps(rep0, indent=2), encoding="utf-8")
                self._update_adaptive_curriculum(rep0)
                self._save_state()

            self.generation += 1
            gen = self.generation
            t_g0 = time.time()
            print(
                f"\n====================================================================\n"
                f"=== [Generation {gen:02d} | PHASE-A BULK 51-FLOOR HARVEST & MULTI-EPOCH GPU PRE-DISTILLATION] ===\n"
                f"=== Cards={len(self.live_cards)} | Rounds/Wave={rounds_per_wave} | Epochs={epochs_high_mem}/{epochs_standard} | LR={lr_start:.2e}->{lr_end:.2e} | StuSlots={student_slot_frac:.2f} ===\n"
                f"====================================================================",
                flush=True,
            )

            # Rank characters from highest curriculum need (weakest win-rate/floor) to strongest
            ranked_chars = [
                ch for ch, _w in sorted(
                    zip(PLAYABLE_CHARACTERS, self.character_weights),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
            ]

            per_card_cmds: dict[int, dict[str, Any]] = {}
            uploads: dict[int, tuple[Path, str]] = {}
            for cid_card, cst in sorted(self.live_cards.items()):
                is_hm = float(cst.ready_info.get("ram_gib", 0.0)) >= 30.0
                vram_g = float(cst.ready_info.get("vram_gib", 15.0))
                card_mb = 192 if vram_g >= 21.5 else 128
                cmd_id = self._alloc_cmd_id()
                if cid_card % 2 == 0:
                    # Weakest character (ranked_chars[0]) appears in BOTH waves while covering all 6 characters!
                    w_groups = [
                        [ranked_chars[0], ranked_chars[1], ranked_chars[4]],
                        [ranked_chars[0], ranked_chars[2], ranked_chars[3], ranked_chars[5]],
                    ]
                    n_ep = epochs_high_mem if is_hm else epochs_standard
                else:
                    w_groups = [
                        [ranked_chars[0], ranked_chars[1], ranked_chars[3]],
                        [ranked_chars[1], ranked_chars[2], ranked_chars[4], ranked_chars[5]],
                    ]
                    n_ep = epochs_standard if not is_hm else epochs_high_mem
                per_card_cmds[cid_card] = {
                    "cmd_id": cmd_id,
                    "action": "DISTILL_HARVEST",
                    "sync_weights": True,
                    "rounds_per_wave": rounds_per_wave,
                    "wave_char_groups": w_groups,
                    "coop_prob": 0.35,
                    "distil_epochs": n_ep,
                    "minibatch_size": card_mb,
                    "lr_start": lr_start,
                    "lr_end": lr_end,
                    "kl_weight": 2.0,
                    "act_temp": 0.14,
                    "kl_temp": 1.0,
                    "max_dataset_size": 92000 if is_hm else 36000,
                    "student_slot_frac": student_slot_frac,
                }
                uploads[cid_card] = (self.master_cur_fp16, "/content/fleet/weights_in.pt")

            done_train = self._run_fleet_commands(
                per_card_cmds,
                tmp_dir,
                upload_files=uploads,
                send_commands=True,
                timeout_sec=7200,
            )
            if not done_train:
                raise RuntimeError(f"Generation {gen} DISTILL_HARVEST failed on all cards.")

            worker_files: list[tuple[Path, int]] = []
            best_worker_card = -1
            best_worker_ds = -1
            gen_steps = 0
            for cid_card, d_info in sorted(done_train.items()):
                spec_dl = (
                    self.live_cards[cid_card].spec
                    if cid_card in self.live_cards
                    else DEFAULT_FLEET_SPECS[cid_card]
                )
                w_local = tmp_dir / f"weights_out_c{cid_card}_g{gen}.pt"
                try:
                    _download_reliable(spec_dl, "/content/fleet/weights_out.pt", w_local, tmp_dir)
                except Exception as exc:
                    print(f"[Fleet Warning] Card {cid_card} weight download failed ({exc}); skipping card.", flush=True)
                    continue
                st_delta = int(d_info.get("steps_delta", 1))
                gen_steps += st_delta
                summ = d_info.get("summary", {})
                ds_sz = int(summ.get("dataset_size", st_delta))
                worker_files.append((w_local, max(1, ds_sz)))
                if ds_sz > best_worker_ds:
                    best_worker_ds = ds_sz
                    best_worker_card = cid_card

            if not worker_files:
                raise RuntimeError(f"Generation {gen}: failed to retrieve pre-distilled worker weights.")

            self.ensure_fleet_ready(tmp_dir)
            self.total_fleet_steps += gen_steps
            t_train_wall = max(1e-3, time.time() - t_g0)
            agg_sps = gen_steps / t_train_wall
            print(
                f"[Gen {gen:02d} Pre-Distill Done] Harvested {gen_steps:,} 51-floor Teacher A10 steps + Multi-Epoch GPU Distill "
                f"in {t_train_wall:.1f}s (Total Steps = {self.total_fleet_steps:,})",
                flush=True,
            )

            # Pure convex step-weighted EMA Soup (nesterov_mu=0.0 -> zero 1.35x extrapolation overshoot!)
            cand_soup_p = tmp_dir / f"cand_predistill_soup_g{gen}.pt"
            soup_m, soup_e = self._diloco_merge_workers(
                worker_files,
                cand_soup_p,
                nesterov_mu=0.0,
                outer_lr=1.0,
            )
            print(f"[Gen {gen:02d} Eval] Evaluating standalone Pre-Distilled Model Soup across warm GPU fleet ...", flush=True)
            soup_rep = self.evaluate_sharded_on_fleet(cand_soup_p, dev_jobs, tmp_dir)
            soup_comp = composite_a10_score(soup_rep)
            chosen_label = "Distill-Soup"
            chosen_rep = soup_rep
            chosen_comp = soup_comp
            chosen_m, chosen_e = soup_m, soup_e

            # Always tournament-test the highest-dataset High-Mem Card Specialist after multi-epoch pre-distillation!
            if len(worker_files) >= 2 and best_worker_card >= 0:
                best_w_path = tmp_dir / f"weights_out_c{best_worker_card}_g{gen}.pt"
                if best_w_path.is_file():
                    print(
                        f"[Gen {gen:02d} Tournament] Also evaluating Card {best_worker_card} High-Mem Pre-Distilled EMA ...",
                        flush=True,
                    )
                    ind_rep = self.evaluate_sharded_on_fleet(best_w_path, dev_jobs, tmp_dir)
                    ind_comp = composite_a10_score(ind_rep)
                    if ind_comp > chosen_comp:
                        chosen_label = f"Card{best_worker_card}-PreDistill"
                        chosen_rep = ind_rep
                        chosen_comp = ind_comp
                        chosen_m, chosen_e, _ = load_any_state_dicts(best_w_path, device="cpu")

            (self.eval_dir / f"dev_a10_gen_{gen:03d}.json").write_text(
                json.dumps(chosen_rep, indent=2),
                encoding="utf-8",
            )

            net_save = EERANetwork(self.mcfg)
            ema_save = EERANetwork(self.mcfg)
            net_save.load_state_dict(chosen_m)
            ema_save.load_state_dict(chosen_e)
            # Always advance master_cur_fp16 to the pre-distilled model so Phase B starts from low-KL policy!
            save_compact_fp16_weights(
                self.master_cur_fp16,
                net_save,
                ema_save,
                update=gen,
                global_steps=self.total_fleet_steps,
            )
            save_eera_checkpoint(
                self.latest_full_ckpt,
                net_save,
                ema_save,
                None,
                gen,
                self.total_fleet_steps,
                (
                    float(chosen_rep["win_rate"]),
                    float(chosen_rep["mean_floor"]),
                    float(chosen_rep["mean_bosses_won"]),
                ),
                TrainConfig(run_dir=str(self.out_dir)),
            )

            if chosen_comp >= self.best_comp_score or reset_best_anchor:
                if reset_best_anchor and chosen_comp < self.best_comp_score and self.champion_full_ckpt.is_file():
                    bak_p = self.ckpt_dir / f"best_dev_a10_pre_schema_g{gen - 1:02d}.pt"
                    bak_p.write_bytes(self.champion_full_ckpt.read_bytes())
                if self.velocity_path.is_file():
                    self.velocity_path.unlink()
                self.best_comp_score = chosen_comp
                self.best_dev_tuple = (
                    float(chosen_rep["win_rate"]),
                    float(chosen_rep["mean_floor"]),
                    float(chosen_rep["mean_bosses_won"]),
                )
                self.stagnant_gens = 0
                save_compact_fp16_weights(
                    self.master_best_fp16,
                    net_save,
                    ema_save,
                    update=gen,
                    global_steps=self.total_fleet_steps,
                )
                save_eera_checkpoint(
                    self.champion_full_ckpt,
                    net_save,
                    ema_save,
                    None,
                    gen,
                    self.total_fleet_steps,
                    self.best_dev_tuple,
                    TrainConfig(run_dir=str(self.out_dir)),
                    extra_metrics={"composite_score": chosen_comp, "winner": chosen_label},
                )
                gate_note = "NEW CHAMPION (PRE-DISTILL)" if not reset_best_anchor else "SCHEMA-UPGRADE ANCHOR (PRE-DISTILL)"
            else:
                gate_note = "PRE-DISTILL ADVANCE (champion preserved)"

            self._archive_top_champion(gen, chosen_comp, net_save, ema_save)
            self._update_adaptive_curriculum(chosen_rep)
            self._save_state()

            gen_rec = {
                "generation": gen,
                "mode": "PHASE_A_BULK_PREDISTILL",
                "gen_steps": gen_steps,
                "total_fleet_steps": self.total_fleet_steps,
                "fleet_sps": round(agg_sps, 1),
                "num_cards": len(worker_files),
                "winner": chosen_label,
                "gate": gate_note,
                "dev_win_rate": chosen_rep["win_rate"],
                "dev_wins": chosen_rep["wins"],
                "dev_mean_floor": chosen_rep["mean_floor"],
                "dev_max_floor": chosen_rep["max_floor"],
                "dev_mean_combats": chosen_rep["mean_combats_won"],
                "dev_mean_elites": chosen_rep["mean_elites_won"],
                "dev_mean_bosses": chosen_rep["mean_bosses_won"],
                "comp_score": round(chosen_comp, 4),
                "best_comp_score": round(self.best_comp_score, 4),
                "next_lr": self.master_lr,
                "gen_wall_sec": round(time.time() - t_g0, 1),
            }
            with self.gen_log_path.open("a", encoding="utf-8") as gf:
                gf.write(json.dumps(gen_rec, ensure_ascii=False) + "\n")

            print(
                f">>> [Gen {gen:02d} Pre-Distill Summary | {gate_note}] {chosen_label}: "
                f"win={chosen_rep['win_rate']*100:.2f}% ({chosen_rep['wins']}/{chosen_rep['total']}) | "
                f"floor={chosen_rep['mean_floor']:.2f} (max {chosen_rep['max_floor']}) | "
                f"combats={chosen_rep['mean_combats_won']:.2f} | elites={chosen_rep['mean_elites_won']:.2f} | "
                f"bosses={chosen_rep['mean_bosses_won']:.3f} | comp={chosen_comp:.3f} (best {self.best_comp_score:.3f})",
                flush=True,
            )
            return chosen_rep

    def run_generations(
        self,
        num_generations: int = 2,
        *,
        updates_high_mem: int = 16,
        updates_standard: int = 14,
        dev_per_char: int = 30,
        dev_coop_limit: int = 36,
        redeploy_daemons: bool = False,
        stop_at_total_steps: int = 0,
    ) -> None:
        """Execute ``num_generations`` multi-GPU DiLoCo generations with sharded A10 Dev gating."""
        dev_jobs = load_official_1p_a10_jobs(split="dev1000", limit_per_character=dev_per_char)
        if dev_coop_limit > 0:
            dev_jobs.extend(load_official_coop_a10_jobs(split="val", limit=dev_coop_limit))

        with tempfile.TemporaryDirectory(prefix="eera_fleet_") as tmpd:
            tmp_dir = Path(tmpd)
            self.ensure_fleet_ready(tmp_dir, redeploy_daemons=redeploy_daemons)

            # Establish exact 252-episode Official A10 Dev anchor at Gen 0 if not yet scored
            if self.best_comp_score < 0.0:
                print(
                    f"\n=== [Gen 0 Anchor] Sharded Official A10 Dev Eval ({len(dev_jobs)} episodes across {len(self.live_cards)} GPUs) ===",
                    flush=True,
                )
                rep0 = self.evaluate_sharded_on_fleet(self.master_cur_fp16, dev_jobs, tmp_dir)
                self.best_comp_score = composite_a10_score(rep0)
                self.best_dev_tuple = (
                    float(rep0["win_rate"]),
                    float(rep0["mean_floor"]),
                    float(rep0["mean_bosses_won"]),
                )
                (self.eval_dir / "dev_a10_gen_000.json").write_text(json.dumps(rep0, indent=2), encoding="utf-8")
                self._update_adaptive_curriculum(rep0)
                self._save_state()
                print(
                    f"[Gen 0 Anchor] episodes={rep0['total']} win={rep0['win_rate']*100:.2f}% "
                    f"mean_floor={rep0['mean_floor']:.2f} max_floor={rep0['max_floor']} "
                    f"elites={rep0['mean_elites_won']:.2f} bosses={rep0['mean_bosses_won']:.3f} "
                    f"comp_score={self.best_comp_score:.3f} ({rep0['elapsed_sec']:.1f}s)",
                    flush=True,
                )

            inflight_path = self.out_dir / "inflight_gen.json"
            for _g_iter in range(num_generations):
                if stop_at_total_steps > 0 and self.total_fleet_steps >= stop_at_total_steps and not inflight_path.is_file():
                    break
                self.ensure_fleet_ready(tmp_dir)
                if inflight_path.is_file():
                    inf = json.loads(inflight_path.read_text(encoding="utf-8"))
                    gen = int(inf["generation"])
                    self.generation = gen
                    if "steps_before_gen" in inf:
                        self.total_fleet_steps = int(inf["steps_before_gen"])
                    t_g0 = float(inf.get("t_g0", time.time()))
                    cur_gen_macro_kl = float(inf.get("gen_macro_kl", self.macro_kl_coef))
                    cur_gen_full_kl = float(inf.get("gen_full_kl", self.full_kl_coef))
                    cur_gen_dagger_beta = float(inf.get("gen_dagger_beta", self.dagger_beta))
                    already_sent_cmds: dict[int, dict[str, Any]] = {}
                    need_send_cmds: dict[int, dict[str, Any]] = {}
                    need_send_uploads: dict[int, tuple[Path, str]] = {}
                    for k_str, v in inf["per_card_cmds"].items():
                        k_int = int(k_str)
                        if k_int not in self.live_cards:
                            continue
                        rcmd_p = tmp_dir / f"rcmd_chk_c{k_int}.json"
                        sent_ok = False
                        for _att_rc in range(3):
                            if rcmd_p.exists():
                                rcmd_p.unlink()
                            dl_rc = _colab_cmd(
                                self.live_cards[k_int].spec,
                                ["download", "-s", self.live_cards[k_int].spec.session, "/content/fleet/cmd.json", str(rcmd_p)],
                                timeout=50,
                                check=False,
                            )
                            if dl_rc.returncode == 0 and rcmd_p.is_file():
                                try:
                                    if int(json.loads(rcmd_p.read_text(encoding="utf-8")).get("cmd_id", -1)) >= int(v["cmd_id"]):
                                        sent_ok = True
                                    break
                                except Exception:
                                    pass
                            time.sleep(2)
                        if sent_ok:
                            already_sent_cmds[k_int] = v
                        else:
                            need_send_cmds[k_int] = v
                            need_send_uploads[k_int] = (self.master_cur_fp16, "/content/fleet/weights_in.pt")
                    print(
                        f"\n====================================================================\n"
                        f"=== [Generation {gen:02d}] Resuming In-Flight Parallel Multi-GPU Round "
                        f"(running={len(already_sent_cmds)}, dispatching={len(need_send_cmds)}, "
                        f"full_kl={cur_gen_full_kl:.3f}, beta={cur_gen_dagger_beta:.3f}) ===\n"
                        f"====================================================================",
                        flush=True,
                    )
                    done_train = {}
                    if need_send_cmds:
                        done_train.update(
                            self._run_fleet_commands(
                                need_send_cmds,
                                tmp_dir,
                                upload_files=need_send_uploads,
                                send_commands=True,
                                timeout_sec=7200,
                            )
                        )
                    if already_sent_cmds:
                        done_train.update(
                            self._run_fleet_commands(
                                already_sent_cmds,
                                tmp_dir,
                                send_commands=False,
                                timeout_sec=7200,
                            )
                        )
                else:
                    self.generation += 1
                    gen = self.generation
                    steps_before_gen = self.total_fleet_steps
                    t_g0 = time.time()

                    if self.full_kl_override is not None:
                        cur_gen_full_kl = self.full_kl_override
                    elif gen > self.pure_rl_after_gen or self.full_kl_coef < 0.05:
                        cur_gen_full_kl = 0.0
                        self.full_kl_coef = 0.0
                    else:
                        cur_gen_full_kl = round(self.full_kl_coef, 4)

                    if self.dagger_beta_override is not None:
                        cur_gen_dagger_beta = self.dagger_beta_override
                    elif gen > self.pure_rl_after_gen or self.dagger_beta < 0.04:
                        cur_gen_dagger_beta = 0.0
                        self.dagger_beta = 0.0
                    else:
                        cur_gen_dagger_beta = round(self.dagger_beta, 4)

                    if self.macro_kl_override is not None:
                        cur_gen_macro_kl = self.macro_kl_override
                    elif cur_gen_full_kl > 0.0 or gen > self.pure_rl_after_gen or self.macro_kl_coef < 0.04:
                        cur_gen_macro_kl = 0.0
                    else:
                        cur_gen_macro_kl = round(self.macro_kl_coef, 4)

                    if cur_gen_full_kl > 0.0 or cur_gen_dagger_beta > 0.0:
                        mode_str = (
                            f"FULL-TRAJECTORY SCHEDULED DAGGER + V-TRACE PPO "
                            f"(beta={cur_gen_dagger_beta:.2f}, full_kl={cur_gen_full_kl:.2f})"
                        )
                    elif cur_gen_macro_kl > 0.0:
                        mode_str = f"MACRO-TEACHER KICKSTART (kl_w={cur_gen_macro_kl:.3f})"
                    else:
                        mode_str = "PURE RL SELF-PLAY (standalone on-policy)"

                    print(
                        f"\n====================================================================\n"
                        f"=== [Generation {gen:02d}] Launching {len(self.live_cards)}-GPU Round | {mode_str} ===\n"
                        f"====================================================================",
                        flush=True,
                    )

                    per_card_cmds = {}
                    uploads: dict[int, Any] = {}
                    want_sync_vault = (
                        self.enable_v6
                        and self.vault_path.is_file()
                        and len(self.live_cards) >= 2
                    )
                    eff_gen_lr = self.master_lr
                    if self.enable_v6 and self.v6_gens_completed == 0:
                        eff_gen_lr = min(eff_gen_lr, 1.15e-5)
                    elif self.enable_v6 and self.v6_gens_completed == 1:
                        eff_gen_lr = min(eff_gen_lr, 1.45e-5)

                    for cid_card, cst in sorted(self.live_cards.items()):
                        is_hm = float(cst.ready_info.get("ram_gib", 0.0)) >= 30.0
                        vram_g = float(cst.ready_info.get("vram_gib", 15.0))
                        n_upd = updates_high_mem if is_hm else updates_standard
                        card_mb = 256 if vram_g >= 21.5 else 128
                        card_epochs = 1
                        cmd_id = self._alloc_cmd_id()

                        # Complementary specialization across multi-GPU fleet:
                        # Zero per-step teacher IPC stalls once beta <= 0.15 (pure student rollout + fast end-of-update chunked Teacher KL!)
                        eff_beta = 0.0 if cur_gen_dagger_beta <= 0.15 else cur_gen_dagger_beta
                        if cid_card % 2 == 0:
                            card_lr = eff_gen_lr
                            coop_p = 0.24
                            hard_p = 0.20 if self.enable_v6 else 0.16
                            c_ent = self.combat_ent_coef
                            card_beta = eff_beta
                        else:
                            card_lr = eff_gen_lr * 0.92
                            coop_p = 0.22
                            hard_p = 0.28 if self.enable_v6 else 0.24
                            c_ent = max(0.0008, self.combat_ent_coef * 0.85)
                            card_beta = 0.0 if eff_beta <= 0.25 else round(eff_beta * 0.80, 4)

                        per_card_cmds[cid_card] = {
                            "cmd_id": cmd_id,
                            "action": "TRAIN",
                            "sync_weights": True,
                            "sync_vault": want_sync_vault,
                            "num_updates": n_upd,
                            "ppo_epochs": card_epochs,
                            "minibatch_size": card_mb,
                            "lr": card_lr,
                            "hp_coef": self.hp_coef,
                            "coop_prob": coop_p,
                            "hard_replay_prob": hard_p,
                            "character_weights": self.character_weights,
                            "macro_ent_coef": self.macro_ent_coef,
                            "combat_ent_coef": c_ent,
                            "macro_loss_weight": 2.20,
                            "confident_combat_keep": 0.45 if cur_gen_full_kl > 0.0 else 0.35,
                            "macro_kl_coef": cur_gen_macro_kl,
                            "full_kl_coef": cur_gen_full_kl,
                            "dagger_beta": card_beta,
                            "dagger_act_temp": self.dagger_act_temp,
                            "teacher_temp": 1.0,
                            "target_kl": 0.045 if cur_gen_full_kl > 0.0 else 0.030,
                        }
                        if want_sync_vault:
                            uploads[cid_card] = [
                                (self.master_cur_fp16, "/content/fleet/weights_in.pt"),
                                (self.vault_path, "/content/fleet/winning_vault_in.pt"),
                            ]
                        else:
                            uploads[cid_card] = (self.master_cur_fp16, "/content/fleet/weights_in.pt")

                    inflight_path.write_text(
                        json.dumps(
                            {
                                "generation": gen,
                                "steps_before_gen": steps_before_gen,
                                "t_g0": t_g0,
                                "gen_macro_kl": cur_gen_macro_kl,
                                "gen_full_kl": cur_gen_full_kl,
                                "gen_dagger_beta": cur_gen_dagger_beta,
                                "per_card_cmds": {str(k): v for k, v in per_card_cmds.items()},
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    done_train = self._run_fleet_commands(
                        per_card_cmds,
                        tmp_dir,
                        upload_files=uploads,
                        send_commands=True,
                        timeout_sec=7200,
                    )

                if not done_train:
                    if inflight_path.exists():
                        inflight_path.unlink()
                    raise RuntimeError(f"Generation {gen}: no GPU cards completed training.")

                # Download compact fp16 weights (+ V6 9-Bucket Pure-Win Vaults) from all completed workers
                worker_files: list[tuple[Path, int]] = []
                vault_dl_files: list[Path] = []
                best_worker_card = -1
                best_worker_train_score = (-1.0, -1.0, -1.0)
                gen_steps = 0
                online_win_sum = 0.0
                online_fl_sum = 0.0
                online_boss_sum = 0.0
                online_st_sum = 0

                for cid_card, d_info in sorted(done_train.items()):
                    spec_dl = (
                        self.live_cards[cid_card].spec
                        if cid_card in self.live_cards
                        else DEFAULT_FLEET_SPECS[cid_card]
                    )
                    w_local = tmp_dir / f"weights_out_c{cid_card}_g{gen}.pt"
                    try:
                        _download_reliable(spec_dl, "/content/fleet/weights_out.pt", w_local, tmp_dir)
                    except Exception as exc:
                        print(f"[Fleet Warning] Card {cid_card} weight download failed ({exc}); skipping card.", flush=True)
                        continue
                    st_delta = int(d_info.get("steps_delta", 1))
                    gen_steps += st_delta
                    worker_files.append((w_local, st_delta))

                    if self.enable_v6 and bool(d_info.get("vault_saved", False)):
                        v_local = tmp_dir / f"vault_out_c{cid_card}_g{gen}.pt"
                        try:
                            _download_reliable(spec_dl, "/content/fleet/winning_vault_out.pt", v_local, tmp_dir)
                            vault_dl_files.append(v_local)
                        except Exception as v_exc:
                            print(f"[Fleet Warning] Card {cid_card} V6 vault download skipped ({v_exc}).", flush=True)

                    summ = d_info.get("summary", {})
                    w_win = float(summ.get("train_win_rate", 0.0))
                    w_boss = float(summ.get("train_mean_bosses", 0.0))
                    w_fl = float(summ.get("train_mean_floor", 0.0))
                    if w_fl > 0.0:
                        online_win_sum += w_win * st_delta
                        online_fl_sum += w_fl * st_delta
                        online_boss_sum += w_boss * st_delta
                        online_st_sum += st_delta
                    w_sc = (w_win, w_boss, w_fl)
                    if w_sc > best_worker_train_score:
                        best_worker_train_score = w_sc
                        best_worker_card = cid_card

                if self.enable_v6 and vault_dl_files:
                    merged_vc = merge_v6_win_vault_files(self.vault_path, vault_dl_files)
                    vc_str = ", ".join(f"{k}:{v}" for k, v in merged_vc.items())
                    print(f"[Gen {gen:02d} V6 Pure-Win Vault Persisted] {sum(merged_vc.values()):,} frames -> ({vc_str})", flush=True)

                if not worker_files:
                    if inflight_path.exists():
                        inflight_path.unlink()
                    raise RuntimeError(f"Generation {gen}: failed to retrieve worker weights.")

                self.ensure_fleet_ready(tmp_dir)

                self.total_fleet_steps += gen_steps
                if self.enable_v6:
                    self.v6_gens_completed += 1
                t_train_wall = max(1e-3, time.time() - t_g0)
                agg_sps = gen_steps / t_train_wall
                online_win_rate = (online_win_sum / online_st_sum) if online_st_sum > 0 else 0.20
                online_mean_floor = (online_fl_sum / online_st_sum) if online_st_sum > 0 else 33.5
                online_mean_bosses = (online_boss_sum / online_st_sum) if online_st_sum > 0 else 1.70
                print(
                    f"[Gen {gen:02d} Train Done] Collected {gen_steps:,} real A10 steps across {len(worker_files)} GPUs "
                    f"in {t_train_wall:.1f}s (Fleet Throughput = {agg_sps:.0f} steps/sec | Total = {self.total_fleet_steps:,} | "
                    f"Online win={online_win_rate*100:.1f}% fl={online_mean_floor:.2f} boss={online_mean_bosses:.3f})",
                    flush=True,
                )

                # Merge via DiLoCo Outer-Nesterov + EMA Soup
                cand_soup_p = tmp_dir / f"cand_soup_g{gen}.pt"
                soup_m, soup_e = self._diloco_merge_workers(worker_files, cand_soup_p)

                is_final_target = bool(stop_at_total_steps > 0 and self.total_fleet_steps >= stop_at_total_steps)
                is_scheduled_dev = (self.eval_every_gens <= 1) or (
                    (gen - self.eval_anchor_gen) % self.eval_every_gens == 0
                )
                is_online_meltdown = (
                    (not is_scheduled_dev)
                    and (not is_final_target)
                    and online_st_sum > 0
                    and (
                        online_mean_floor < 31.20
                        or online_win_rate < 0.145
                        or online_mean_bosses < 1.45
                    )
                )
                should_run_dev = is_scheduled_dev or is_final_target or is_online_meltdown
                if is_final_target and not is_scheduled_dev:
                    eval_reason = "FINAL-TARGET-STEPS"
                elif is_online_meltdown:
                    eval_reason = (
                        f"ONLINE-SAFETY-GUARD(win={online_win_rate*100:.1f}%,"
                        f"fl={online_mean_floor:.2f},boss={online_mean_bosses:.3f})"
                    )
                elif self.eval_every_gens > 1:
                    eval_reason = f"SCHEDULED-{self.eval_every_gens}GEN"
                else:
                    eval_reason = "EVERY-GEN"

                if not should_run_dev:
                    # Fast-forward intermediate generation: Polyak-lookahead dampener keeps 10-gen RL drift rock-stable
                    net_ff = EERANetwork(self.mcfg)
                    ema_ff = EERANetwork(self.mcfg)
                    sm_al = align_state_dict_to_network(net_ff, soup_m)
                    se_al = align_state_dict_to_network(ema_ff, soup_e)
                    ff_m = {
                        k: (0.84 * sm_al[k] + 0.16 * se_al[k]) if sm_al[k].is_floating_point() else sm_al[k]
                        for k in sm_al
                    }
                    net_ff.load_state_dict(ff_m)
                    ema_ff.load_state_dict(se_al)
                    save_compact_fp16_weights(
                        self.master_cur_fp16,
                        net_ff,
                        ema_ff,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    save_eera_checkpoint(
                        self.latest_full_ckpt,
                        net_ff,
                        ema_ff,
                        None,
                        gen,
                        self.total_fleet_steps,
                        self.best_dev_tuple,
                        TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                    )
                    # Keep top-3 high-online-score intermediate snapshots on disk (0.0s GPU time)
                    if online_st_sum > 0 and online_win_rate >= 0.215:
                        snap_dir = self.sync_dir / ("fast_snapshots_v6" if self.enable_v6 else "fast_snapshots")
                        snap_dir.mkdir(parents=True, exist_ok=True)
                        onl_sc = 100.0 * online_win_rate + 0.35 * online_mean_floor + 2.0 * online_mean_bosses
                        for dup_s in snap_dir.glob(f"snap_g{gen:03d}_s*.pt"):
                            dup_s.unlink(missing_ok=True)
                        snap_p = snap_dir / f"snap_g{gen:03d}_s{onl_sc:07.3f}.pt"
                        save_compact_fp16_weights(
                            snap_p,
                            net_ff,
                            ema_ff,
                            update=gen,
                            global_steps=self.total_fleet_steps,
                        )
                        snaps = sorted(
                            snap_dir.glob("snap_g*.pt"),
                            key=lambda p: float(p.stem.split("_s")[-1]) if "_s" in p.stem else 0.0,
                            reverse=True,
                        )
                        for old_s in snaps[3:]:
                            old_s.unlink(missing_ok=True)

                    if self.full_kl_override is not None:
                        self.full_kl_coef = self.full_kl_override
                    elif gen >= self.pure_rl_after_gen:
                        self.full_kl_coef = 0.0
                    else:
                        nxt_fkl = round(cur_gen_full_kl * self.full_kl_decay, 4)
                        min_fkl = 0.55 if cur_gen_full_kl >= 0.40 else 0.0
                        self.full_kl_coef = 0.0 if nxt_fkl < 0.05 else max(min_fkl, nxt_fkl)

                    if self.dagger_beta_override is not None:
                        self.dagger_beta = self.dagger_beta_override
                    elif gen >= self.pure_rl_after_gen:
                        self.dagger_beta = 0.0
                    else:
                        nxt_beta = round(cur_gen_dagger_beta * self.dagger_beta_decay, 4)
                        self.dagger_beta = 0.0 if nxt_beta < 0.04 else nxt_beta

                    if self.macro_kl_override is not None:
                        self.macro_kl_coef = self.macro_kl_override
                    elif self.full_kl_coef > 0.0 or gen >= self.pure_rl_after_gen:
                        self.macro_kl_coef = 0.0
                    else:
                        nxt_kl = round(cur_gen_macro_kl * self.macro_kl_decay, 4)
                        self.macro_kl_coef = 0.0 if nxt_kl < 0.04 else nxt_kl

                    self._save_state()
                    rem_to_next = (self.eval_anchor_gen - gen) % self.eval_every_gens
                    if rem_to_next == 0:
                        rem_to_next = self.eval_every_gens
                    next_dev_gen = gen + rem_to_next
                    gate_ff = f"FAST-FORWARD (Dev skipped; next Dev @ Gen {next_dev_gen})"
                    gen_rec = {
                        "generation": gen,
                        "mode": "V6_STAGE67_COMBINED" if self.enable_v6 else "V5_PHASE_B",
                        "eval_skipped": True,
                        "gen_steps": gen_steps,
                        "total_fleet_steps": self.total_fleet_steps,
                        "fleet_sps": round(agg_sps, 1),
                        "num_cards": len(worker_files),
                        "full_kl_coef": cur_gen_full_kl,
                        "next_full_kl": self.full_kl_coef,
                        "dagger_beta": cur_gen_dagger_beta,
                        "next_dagger_beta": self.dagger_beta,
                        "macro_kl_coef": cur_gen_macro_kl,
                        "winner": "DiLoCo-FastForward",
                        "gate": gate_ff,
                        "online_win_rate": round(online_win_rate, 4),
                        "online_mean_floor": round(online_mean_floor, 2),
                        "online_mean_bosses": round(online_mean_bosses, 3),
                        "best_comp_score": round(self.best_comp_score, 4),
                        "next_lr": self.master_lr,
                        "gen_wall_sec": round(time.time() - t_g0, 1),
                    }
                    with self.gen_log_path.open("a", encoding="utf-8") as gf:
                        gf.write(json.dumps(gen_rec, ensure_ascii=False) + "\n")
                    if inflight_path.exists():
                        inflight_path.unlink()
                    print(
                        f">>> [Gen {gen:02d} Summary | {gate_ff}] Online: "
                        f"win={online_win_rate*100:.2f}% | floor={online_mean_floor:.2f} | "
                        f"bosses={online_mean_bosses:.3f} | champion_comp={self.best_comp_score:.3f} | "
                        f"full_kl={cur_gen_full_kl:.2f}->{self.full_kl_coef:.2f} | next_lr={self.master_lr:.2e}",
                        flush=True,
                    )
                    continue

                # Sharded Official A10 Dev Evaluation (100% standalone EERANetwork, zero teacher!)
                print(
                    f"[Gen {gen:02d} Eval | {eval_reason}] Evaluating standalone DiLoCo-Soup candidate across warm GPU fleet ...",
                    flush=True,
                )
                soup_rep = self.evaluate_sharded_on_fleet(cand_soup_p, dev_jobs, tmp_dir)
                soup_comp = composite_a10_score(soup_rep)
                chosen_label = "DiLoCo-Soup"
                chosen_rep = soup_rep
                chosen_comp = soup_comp
                chosen_m, chosen_e = soup_m, soup_e

                # If DiLoCo-Soup slipped noticeably vs best_comp_score and we have >=2 cards, also test Best Individual Card
                if len(worker_files) >= 2 and soup_comp < self.best_comp_score - 0.05 and best_worker_card >= 0:
                    best_w_path = tmp_dir / f"weights_out_c{best_worker_card}_g{gen}.pt"
                    if best_w_path.is_file():
                        print(
                            f"[Gen {gen:02d} Tournament] Also evaluating Card {best_worker_card} specialist EMA ...",
                            flush=True,
                        )
                        ind_rep = self.evaluate_sharded_on_fleet(best_w_path, dev_jobs, tmp_dir)
                        ind_comp = composite_a10_score(ind_rep)
                        if ind_comp > chosen_comp:
                            chosen_label = f"Card{best_worker_card}-Specialist"
                            chosen_rep = ind_rep
                            chosen_comp = ind_comp
                            raw_im, raw_ie, _ = load_any_state_dicts(best_w_path, device="cpu")
                            tmp_n = EERANetwork(self.mcfg)
                            chosen_m = align_state_dict_to_network(tmp_n, raw_im)
                            chosen_e = align_state_dict_to_network(tmp_n, raw_ie)
                            if self.velocity_path.is_file():
                                self.velocity_path.unlink()

                (self.eval_dir / f"dev_a10_gen_{gen:03d}.json").write_text(
                    json.dumps(chosen_rep, indent=2),
                    encoding="utf-8",
                )

                # Archive into Top-5 SWA candidate pool whenever evaluated on Official A10 Dev
                self._archive_top_champion(gen, chosen_comp, chosen_m, chosen_e)

                # Zero-regression safety gate & V6.2 Dual-Anchor Ratchet
                if self.enable_v6:
                    lr_floor = 9.0e-6
                elif self.total_fleet_steps < 7_000_000:
                    lr_floor = 3.8e-5 if cur_gen_full_kl >= 0.40 else 3.0e-5
                elif self.total_fleet_steps < 13_000_000:
                    lr_floor = 2.5e-5 if cur_gen_full_kl >= 0.40 else 2.0e-5
                else:
                    lr_floor = 1.6e-5
                use_v6_anchor = (
                    self.enable_v6
                    and self.v6_best_comp_score > 0.0
                    and self.master_v6_anchor_fp16.is_file()
                )
                active_anchor_score = self.v6_best_comp_score if use_v6_anchor else self.best_comp_score
                active_anchor_path = self.master_v6_anchor_fp16 if use_v6_anchor else self.master_best_fp16
                noise_band = 1.15 if self.enable_v6 else (0.25 if cur_gen_full_kl >= 0.40 else 0.08)
                is_new_best = chosen_comp >= self.best_comp_score
                if is_new_best:
                    self.best_comp_score = chosen_comp
                    if self.enable_v6:
                        self.v6_best_comp_score = max(self.v6_best_comp_score, chosen_comp)
                    self.best_dev_tuple = (
                        float(chosen_rep["win_rate"]),
                        float(chosen_rep["mean_floor"]),
                        float(chosen_rep["mean_bosses_won"]),
                    )
                    self.stagnant_gens = 0
                    net_save = EERANetwork(self.mcfg)
                    ema_save = EERANetwork(self.mcfg)
                    net_save.load_state_dict(align_state_dict_to_network(net_save, chosen_m))
                    ema_save.load_state_dict(align_state_dict_to_network(ema_save, chosen_e))
                    save_compact_fp16_weights(
                        self.master_cur_fp16,
                        net_save,
                        ema_save,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    save_compact_fp16_weights(
                        self.master_best_fp16,
                        net_save,
                        ema_save,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    if self.enable_v6:
                        save_compact_fp16_weights(
                            self.master_v6_anchor_fp16,
                            net_save,
                            ema_save,
                            update=gen,
                            global_steps=self.total_fleet_steps,
                        )
                    save_eera_checkpoint(
                        self.champion_full_ckpt,
                        net_save,
                        ema_save,
                        None,
                        gen,
                        self.total_fleet_steps,
                        self.best_dev_tuple,
                        TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                        extra_metrics={"composite_score": chosen_comp, "winner": chosen_label},
                    )
                    save_eera_checkpoint(
                        self.latest_full_ckpt,
                        net_save,
                        ema_save,
                        None,
                        gen,
                        self.total_fleet_steps,
                        self.best_dev_tuple,
                        TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                    )
                    self.master_lr = max(lr_floor, self.master_lr * 0.965)
                    self.hp_coef = max(0.025, self.hp_coef * 0.94)
                    gate_note = "NEW CHAMPION"
                elif self.enable_v6 and chosen_comp >= self.v6_best_comp_score:
                    self.v6_best_comp_score = chosen_comp
                    self.stagnant_gens = 0
                    net_save = EERANetwork(self.mcfg)
                    ema_save = EERANetwork(self.mcfg)
                    net_save.load_state_dict(align_state_dict_to_network(net_save, chosen_m))
                    ema_save.load_state_dict(align_state_dict_to_network(ema_save, chosen_e))
                    save_compact_fp16_weights(
                        self.master_cur_fp16,
                        net_save,
                        ema_save,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    save_compact_fp16_weights(
                        self.master_v6_anchor_fp16,
                        net_save,
                        ema_save,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    save_eera_checkpoint(
                        self.latest_full_ckpt,
                        net_save,
                        ema_save,
                        None,
                        gen,
                        self.total_fleet_steps,
                        self.best_dev_tuple,
                        TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                    )
                    self.master_lr = max(lr_floor, self.master_lr * 0.98)
                    gate_note = f"NEW V6 ANCHOR ({chosen_comp:.3f}; global best {self.best_comp_score:.3f} preserved)"
                elif chosen_comp >= active_anchor_score - noise_band:
                    self.stagnant_gens += 1
                    net_save = EERANetwork(self.mcfg)
                    ema_save = EERANetwork(self.mcfg)
                    net_save.load_state_dict(align_state_dict_to_network(net_save, chosen_m))
                    ema_save.load_state_dict(align_state_dict_to_network(ema_save, chosen_e))
                    save_compact_fp16_weights(
                        self.master_cur_fp16,
                        net_save,
                        ema_save,
                        update=gen,
                        global_steps=self.total_fleet_steps,
                    )
                    save_eera_checkpoint(
                        self.latest_full_ckpt,
                        net_save,
                        ema_save,
                        None,
                        gen,
                        self.total_fleet_steps,
                        self.best_dev_tuple,
                        TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                    )
                    if self.stagnant_gens >= 3:
                        self.master_lr = max(lr_floor, self.master_lr * 0.92)
                    gate_note = "ACCEPTED (within noise band; champion preserved)"
                else:
                    self.stagnant_gens += 1
                    if cur_gen_full_kl > 0.0 and float(self.best_dev_tuple[0]) <= 0.0:
                        # Never yank distilling weights back toward a 0%-win pre-distillation RL anchor!
                        net_save = EERANetwork(self.mcfg)
                        ema_save = EERANetwork(self.mcfg)
                        net_save.load_state_dict(align_state_dict_to_network(net_save, chosen_m))
                        ema_save.load_state_dict(align_state_dict_to_network(ema_save, chosen_e))
                        save_compact_fp16_weights(
                            self.master_cur_fp16,
                            net_save,
                            ema_save,
                            update=gen,
                            global_steps=self.total_fleet_steps,
                        )
                        save_eera_checkpoint(
                            self.latest_full_ckpt,
                            net_save,
                            ema_save,
                            None,
                            gen,
                            self.total_fleet_steps,
                            self.best_dev_tuple,
                            TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                        )
                        gate_note = "DISTILL-ADVANCE (champion preserved; no rollback to 0%-win anchor)"
                    else:
                        net_save = EERANetwork(self.mcfg)
                        ema_save = EERANetwork(self.mcfg)
                        raw_bm, raw_be, _ = load_any_state_dicts(active_anchor_path, device="cpu")
                        best_m = align_state_dict_to_network(net_save, raw_bm)
                        best_e = align_state_dict_to_network(ema_save, raw_be)
                        ch_m_al = align_state_dict_to_network(net_save, chosen_m)
                        ch_e_al = align_state_dict_to_network(ema_save, chosen_e)
                        w_best = (
                            0.72
                            if (active_anchor_score - chosen_comp) > 3.0
                            else (0.58 if cur_gen_full_kl > 0.0 else 0.65)
                        )
                        v6_or_critic_prefixes = ("v6_", "critic_fuse", "val_dist", "pwin_head", "aux_head")
                        blend_m = {}
                        blend_e = {}
                        for k in best_m:
                            if best_m[k].is_floating_point():
                                wk = min(w_best, 0.50) if (self.enable_v6 and k.startswith(v6_or_critic_prefixes)) else w_best
                                blend_m[k] = wk * best_m[k] + (1.0 - wk) * ch_m_al[k]
                                blend_e[k] = wk * best_e[k] + (1.0 - wk) * ch_e_al[k]
                            else:
                                blend_m[k] = best_m[k]
                                blend_e[k] = best_e[k]
                        if self.velocity_path.is_file():
                            self.velocity_path.unlink()
                        net_save.load_state_dict(blend_m)
                        ema_save.load_state_dict(blend_e)
                        save_compact_fp16_weights(
                            self.master_cur_fp16,
                            net_save,
                            ema_save,
                            update=gen,
                            global_steps=self.total_fleet_steps,
                        )
                        self.master_lr = max(lr_floor, self.master_lr * 0.90)
                        gate_note = "SOFT-ROLLBACK TO V6 ANCHOR + LR DECAY" if use_v6_anchor else "SOFT-ROLLBACK TO CHAMPION + LR DECAY"

                # Anneal Scheduled DAgger beta and Full-Trajectory KL smoothly
                if self.full_kl_override is not None:
                    self.full_kl_coef = self.full_kl_override
                elif gen >= self.pure_rl_after_gen:
                    self.full_kl_coef = 0.0
                else:
                    nxt_fkl = round(cur_gen_full_kl * self.full_kl_decay, 4)
                    min_fkl = 0.55 if cur_gen_full_kl >= 0.40 else 0.0
                    self.full_kl_coef = 0.0 if nxt_fkl < 0.05 else max(min_fkl, nxt_fkl)

                if self.dagger_beta_override is not None:
                    self.dagger_beta = self.dagger_beta_override
                elif gen >= self.pure_rl_after_gen:
                    self.dagger_beta = 0.0
                else:
                    nxt_beta = round(cur_gen_dagger_beta * self.dagger_beta_decay, 4)
                    self.dagger_beta = 0.0 if nxt_beta < 0.04 else nxt_beta

                if self.macro_kl_override is not None:
                    self.macro_kl_coef = self.macro_kl_override
                elif self.full_kl_coef > 0.0 or gen >= self.pure_rl_after_gen:
                    self.macro_kl_coef = 0.0
                else:
                    nxt_kl = round(cur_gen_macro_kl * self.macro_kl_decay, 4)
                    self.macro_kl_coef = 0.0 if nxt_kl < 0.04 else nxt_kl

                self._update_adaptive_curriculum(chosen_rep)
                self._save_state()

                gen_rec = {
                    "generation": gen,
                    "mode": "V6_STAGE67_COMBINED" if self.enable_v6 else "V5_PHASE_B",
                    "gen_steps": gen_steps,
                    "total_fleet_steps": self.total_fleet_steps,
                    "fleet_sps": round(agg_sps, 1),
                    "num_cards": len(worker_files),
                    "full_kl_coef": cur_gen_full_kl,
                    "next_full_kl": self.full_kl_coef,
                    "dagger_beta": cur_gen_dagger_beta,
                    "next_dagger_beta": self.dagger_beta,
                    "macro_kl_coef": cur_gen_macro_kl,
                    "winner": chosen_label,
                    "gate": gate_note,
                    "dev_win_rate": chosen_rep["win_rate"],
                    "dev_wins": chosen_rep["wins"],
                    "dev_mean_floor": chosen_rep["mean_floor"],
                    "dev_max_floor": chosen_rep["max_floor"],
                    "dev_mean_combats": chosen_rep["mean_combats_won"],
                    "dev_mean_elites": chosen_rep["mean_elites_won"],
                    "dev_mean_bosses": chosen_rep["mean_bosses_won"],
                    "comp_score": round(chosen_comp, 4),
                    "best_comp_score": round(self.best_comp_score, 4),
                    "next_lr": self.master_lr,
                    "gen_wall_sec": round(time.time() - t_g0, 1),
                }
                with self.gen_log_path.open("a", encoding="utf-8") as gf:
                    gf.write(json.dumps(gen_rec, ensure_ascii=False) + "\n")
                if inflight_path.exists():
                    inflight_path.unlink()

                print(
                    f">>> [Gen {gen:02d} Summary | {gate_note}] {chosen_label}: "
                    f"win={chosen_rep['win_rate']*100:.2f}% ({chosen_rep['wins']}/{chosen_rep['total']}) | "
                    f"floor={chosen_rep['mean_floor']:.2f} (max {chosen_rep['max_floor']}) | "
                    f"combats={chosen_rep['mean_combats_won']:.2f} | elites={chosen_rep['mean_elites_won']:.2f} | "
                    f"bosses={chosen_rep['mean_bosses_won']:.3f} | comp={chosen_comp:.3f} (best {self.best_comp_score:.3f}) | "
                    f"beta={cur_gen_dagger_beta:.2f}->{self.dagger_beta:.2f} full_kl={cur_gen_full_kl:.2f}->{self.full_kl_coef:.2f} | "
                    f"next_lr={self.master_lr:.2e}",
                    flush=True,
                )

    def evaluate_top_champion_swa_soup(
        self,
        *,
        dev_per_char: int = 30,
        dev_coop_limit: int = 36,
    ) -> dict[str, Any] | None:
        """Build a score-weighted SWA Model-Soup from the Top-3 closest archived Dev champions and promote if >= best."""
        top_dir = self.top_champions_dir
        if not top_dir.is_dir():
            return None
        scored: list[tuple[float, Path]] = []
        for p in top_dir.glob("champ_g*.pt"):
            if "_c" in p.stem:
                try:
                    sc = float(p.stem.split("_c")[-1])
                    scored.append((sc, p))
                except ValueError:
                    pass
        scored.sort(key=lambda x: x[0], reverse=True)
        if len(scored) < 2:
            print("[SWA Soup] Fewer than 2 archived top checkpoints; skipping SWA tournament.", flush=True)
            return None
        top1_sc = scored[0][0]
        selected = [(sc, p) for sc, p in scored[:3] if sc >= top1_sc - 2.25]
        if len(selected) < 2:
            selected = scored[:2]

        raw_ws = [math.exp(0.65 * (sc - top1_sc)) for sc, _ in selected]
        w_sum = sum(raw_ws)
        norm_ws = [w / w_sum for w in raw_ws]
        net_swa = EERANetwork(self.mcfg)
        ema_swa = EERANetwork(self.mcfg)
        loaded = []
        for _, p in selected:
            rm_i, re_i, ck_i = load_any_state_dicts(p, device="cpu")
            loaded.append((align_state_dict_to_network(net_swa, rm_i), align_state_dict_to_network(ema_swa, re_i), ck_i))

        swa_m: dict[str, torch.Tensor] = {}
        swa_e: dict[str, torch.Tensor] = {}
        ref_m, ref_e, _ = loaded[0]
        for k, v0 in ref_m.items():
            if not v0.is_floating_point():
                swa_m[k] = v0.clone()
                swa_e[k] = ref_e[k].clone()
                continue
            acc_m = torch.zeros_like(v0, dtype=torch.float32)
            acc_e = torch.zeros_like(ref_e[k], dtype=torch.float32)
            for w_i, (m_i, e_i, _) in zip(norm_ws, loaded):
                acc_m.add_(m_i[k].float(), alpha=w_i)
                acc_e.add_(e_i[k].float(), alpha=w_i)
            swa_m[k] = acc_m.to(v0.dtype)
            swa_e[k] = acc_e.to(ref_e[k].dtype)

        dev_jobs = load_official_1p_a10_jobs(split="dev1000", limit_per_character=dev_per_char)
        if dev_coop_limit > 0:
            dev_jobs.extend(load_official_coop_a10_jobs(split="val", limit=dev_coop_limit))

        with tempfile.TemporaryDirectory(prefix="eera_swa_") as tmpd:
            tmp_dir = Path(tmpd)
            self.ensure_fleet_ready(tmp_dir)
            net_swa.load_state_dict(swa_m)
            ema_swa.load_state_dict(swa_e)
            cand_p = tmp_dir / "swa_top_soup_fp16.pt"
            save_compact_fp16_weights(cand_p, net_swa, ema_swa, update=self.generation, global_steps=self.total_fleet_steps)
            names_str = ", ".join(f"{p.name}({w:.2f})" for w, (_, p) in zip(norm_ws, selected))
            print(f"\n=== [SWA Model-Soup Tournament] Evaluating [{names_str}] on {len(dev_jobs)} Official A10 Dev episodes ===", flush=True)
            rep = self.evaluate_sharded_on_fleet(cand_p, dev_jobs, tmp_dir)
            comp = composite_a10_score(rep)
            out_json = self.eval_dir / f"dev_a10_swa_soup_g{self.generation:03d}.json"
            out_json.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            if comp >= self.best_comp_score:
                self.best_comp_score = comp
                self.best_dev_tuple = (
                    float(rep["win_rate"]),
                    float(rep["mean_floor"]),
                    float(rep["mean_bosses_won"]),
                )
                save_compact_fp16_weights(
                    self.master_best_fp16,
                    net_swa,
                    ema_swa,
                    update=self.generation,
                    global_steps=self.total_fleet_steps,
                )
                save_compact_fp16_weights(
                    self.master_cur_fp16,
                    net_swa,
                    ema_swa,
                    update=self.generation,
                    global_steps=self.total_fleet_steps,
                )
                save_eera_checkpoint(
                    self.champion_full_ckpt,
                    net_swa,
                    ema_swa,
                    None,
                    self.generation,
                    self.total_fleet_steps,
                    self.best_dev_tuple,
                    TrainConfig(run_dir=str(self.out_dir), enable_v6=self.enable_v6),
                    extra_metrics={"composite_score": comp, "winner": "SWA-Top3-Soup"},
                )
                self._save_state()
                gate = "NEW CHAMPION (SWA-TOP-SOUP)"
            else:
                gate = "REIGNING SINGLE-GEN CHAMPION PRESERVED"
            print(
                f">>> [SWA Soup Result | {gate}] win={rep['win_rate']*100:.2f}% ({rep['wins']}/{rep['total']}) | "
                f"floor={rep['mean_floor']:.2f} | bosses={rep['mean_bosses_won']:.3f} | "
                f"comp={comp:.3f} (best {self.best_comp_score:.3f})",
                flush=True,
            )
            return rep

    def run_blind_acceptance(
        self,
        *,
        blind_per_char: int = 30,
        coop_blind_limit: int = 36,
        tag: str = "trained_fleet_best_a10_blind",
    ) -> dict[str, Any]:
        """Run official A10 blind1000 + Co-op test benchmark sharded across all warm GPUs (100% standalone)."""
        blind_jobs = load_official_1p_a10_jobs(split="blind1000", limit_per_character=blind_per_char)
        if coop_blind_limit > 0:
            blind_jobs.extend(load_official_coop_a10_jobs(split="test", limit=coop_blind_limit))

        with tempfile.TemporaryDirectory(prefix="eera_blind_") as tmpd:
            tmp_dir = Path(tmpd)
            self.ensure_fleet_ready(tmp_dir)
            print(
                f"\n=== [Official A10 Blind Acceptance: {tag}] Evaluating {len(blind_jobs)} unseen episodes across {len(self.live_cards)} GPUs ===",
                flush=True,
            )
            rep = self.evaluate_sharded_on_fleet(
                self.master_best_fp16,
                blind_jobs,
                tmp_dir,
                max_decisions_per_seat=2200,
            )
            out_p = self.eval_dir / f"{tag}.json"
            out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
            print(
                f"[{tag}] episodes={rep['total']} wins={rep['wins']} win_rate={rep['win_rate']*100:.2f}% "
                f"mean_floor={rep['mean_floor']:.2f} max_floor={rep['max_floor']} "
                f"combats={rep['mean_combats_won']:.2f} elites={rep['mean_elites_won']:.2f} "
                f"bosses={rep['mean_bosses_won']:.3f} ({rep['elapsed_sec']:.1f}s) -> {out_p}",
                flush=True,
            )
            for pname, ps in sorted(rep["panels"].items()):
                print(
                    f"  {pname:<28} | win={ps['win_rate']*100:5.2f}% ({ps['wins']}/{ps['episodes']}) "
                    f"| floor={ps['mean_floor']:5.2f} (max {ps['max_floor']:2d}) "
                    f"| combats={ps['mean_combats_won']:.2f} | elites={ps['mean_elites_won']:.2f} | bosses={ps['mean_bosses_won']:.3f}",
                    flush=True,
                )
            return rep

    def _splice_partial_expert_into_master(
        self,
        target_master_fp16: Path,
        donor_m: dict[str, torch.Tensor],
        donor_e: dict[str, torch.Tensor],
        expert_idx: int,
        *,
        global_steps: int,
        also_save_full_champion: bool = False,
    ) -> None:
        """Atomically splice ONLY ``expert_idx``'s LoRA tensors into ``target_master_fp16`` (0.0 touch on trunk & other 6 experts)."""
        base_m, base_e, ck_b = load_any_state_dicts(target_master_fp16, device="cpu")
        spliced_m = splice_v7_expert_state_dict(base_m, donor_m, (expert_idx,))
        spliced_e = splice_v7_expert_state_dict(base_e, donor_e, (expert_idx,))
        net_s = EERANetwork(self.mcfg)
        ema_s = EERANetwork(self.mcfg)
        net_s.load_state_dict(align_state_dict_to_network(net_s, spliced_m))
        ema_s.load_state_dict(align_state_dict_to_network(ema_s, spliced_e))
        upd_n = int(ck_b.get("update", self.generation)) + 1
        save_compact_fp16_weights(
            target_master_fp16,
            net_s,
            ema_s,
            update=upd_n,
            global_steps=global_steps,
        )
        if also_save_full_champion:
            save_eera_checkpoint(
                self.champion_full_ckpt,
                net_s,
                ema_s,
                None,
                upd_n,
                global_steps,
                self.best_dev_tuple,
                TrainConfig(
                    run_dir=str(self.out_dir),
                    enable_v6=self.enable_v6,
                    enable_v7_lora=self.enable_v7_lora,
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                ),
            )

    @staticmethod
    def _save_partial_expert_file(
        dst: Path,
        m_sd: dict[str, torch.Tensor],
        e_sd: dict[str, torch.Tensor],
        expert_idx: int,
        char_name: str,
        *,
        steps_done: int = 0,
    ) -> None:
        payload = {
            "format_version": 1,
            "v7_partial_expert": int(expert_idx),
            "active_lora_char": char_name,
            "global_steps": int(steps_done),
            "model_fp16": {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in m_sd.items()
                if is_v7_expert_param_key(k, expert_idx)
            },
            "ema_fp16": {
                k: (v.detach().half().cpu() if v.is_floating_point() else v.detach().cpu())
                for k, v in e_sd.items()
                if is_v7_expert_param_key(k, expert_idx)
            },
        }
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        os.replace(tmp, dst)

    def run_v7_stage1(
        self,
        *,
        steps_per_char: int = 3_000_000,
        chunk_steps: int = 600_000,
        max_bonus_chunks: int = 2,
        dev_episodes_per_char: int = 100,
        redeploy_daemons: bool = False,
    ) -> dict[str, Any]:
        """Run V7 Stage 1 Pure Dual Action + 51-Bin Value Distillation across all 6 Character LoRAs on all available Colab GPUs."""
        if not self.enable_v7_lora:
            raise RuntimeError("run_v7_stage1 requires --enable-v7-lora!")

        stage1_queue: tuple[str, ...] = ("SILENT", "FOOL", "DEFECT", "IRONCLAD", "REGENT", "NECROBINDER")
        stage1_targets: dict[str, float] = {
            "SILENT": 0.72,
            "DEFECT": 0.72,
            "IRONCLAD": 0.72,
            "REGENT": 0.72,
            "NECROBINDER": 0.66,
            "FOOL": 0.58,
        }
        chunk_betas: tuple[float, ...] = (0.35, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0)
        chunk_lrs: tuple[float, ...] = (1.6e-4, 1.3e-4, 1.0e-4, 6.5e-5, 4.0e-5, 3.2e-5, 2.5e-5)
        base_chunks = max(1, int(round(float(steps_per_char) / float(chunk_steps))))
        max_total_chunks = base_chunks + max(0, int(max_bonus_chunks))

        s1_state_path = self.out_dir / "v7_stage1_state.json"
        s1_log_path = self.out_dir / "v7_stage1_chunks.jsonl"
        all_solo_dev = load_official_1p_a10_jobs(split="dev1000", limit_per_character=dev_episodes_per_char)
        char_dev_jobs: dict[str, list[EvalJob]] = {
            ch: [jb for jb in all_solo_dev if jb.characters == (ch,)]
            for ch in stage1_queue
        }

        def _save_s1_state(st_obj: dict[str, Any]) -> None:
            tmp_s = s1_state_path.with_suffix(".tmp.json")
            tmp_s.write_text(json.dumps(st_obj, indent=2), encoding="utf-8")
            os.replace(tmp_s, s1_state_path)

        with tempfile.TemporaryDirectory(prefix="eera_v7_stage1_") as tmpd:
            tmp_dir = Path(tmpd)
            self.ensure_fleet_ready(tmp_dir, redeploy_daemons=redeploy_daemons)

            # 1. Load or initialize V7 Stage 1 per-character state + Step-0 600-ep Official A10 Solo Baseline
            step0_json = self.eval_dir / "v7_stage1_step0_solo_600_dev.json"
            if s1_state_path.is_file():
                s1_state = json.loads(s1_state_path.read_text(encoding="utf-8"))
                print(
                    f"[V7 Stage 1] Resumed existing state: stage1_steps={s1_state.get('stage1_total_steps', 0):,}",
                    flush=True,
                )
            else:
                rep_s0: dict[str, Any] | None = None
                if step0_json.is_file():
                    cand_s0 = json.loads(step0_json.read_text(encoding="utf-8"))
                    if int(cand_s0.get("total", 0)) >= len(all_solo_dev):
                        rep_s0 = cand_s0
                if rep_s0 is None:
                    print(
                        f"\n=== [V7 Stage 1 Step-0 Anchor] Evaluating 30M V6 Frozen Trunk (0-Init LoRA) on {len(all_solo_dev)} Official A10 Solo Dev games ===",
                        flush=True,
                    )
                    rep_s0 = self.evaluate_sharded_on_fleet(
                        self.master_best_fp16,
                        all_solo_dev,
                        tmp_dir,
                        max_decisions_per_seat=2200,
                    )
                    if int(rep_s0.get("total", 0)) < len(all_solo_dev):
                        raise RuntimeError(
                            f"Step-0 evaluation incomplete: got {rep_s0.get('total', 0)}/{len(all_solo_dev)} episodes"
                        )
                    step0_json.write_text(json.dumps(rep_s0, indent=2), encoding="utf-8")

                chars_dict: dict[str, Any] = {}
                base_m0, base_e0, _ = load_any_state_dicts(self.master_best_fp16, device="cpu")
                for ch in stage1_queue:
                    exp_idx = V7_CHAR_TO_EXPERT[ch]
                    pkey = char_dev_jobs[ch][0].panel_name
                    ps = rep_s0["panels"][pkey]
                    c0 = round(composite_a10_score(ps), 4)
                    wr0 = float(ps["win_rate"])
                    fl0 = float(ps["mean_floor"])
                    bo0 = float(ps["mean_bosses_won"])
                    chars_dict[ch] = {
                        "expert_idx": exp_idx,
                        "steps_done": 0,
                        "chunks_done": 0,
                        "step0_win_rate": wr0,
                        "step0_floor": fl0,
                        "step0_bosses": bo0,
                        "step0_comp": c0,
                        "best_win_rate": wr0,
                        "best_floor": fl0,
                        "best_bosses": bo0,
                        "best_comp": c0,
                        "best_chunk": 0,
                        "graduated": False,
                        "history": [],
                    }
                    self._save_partial_expert_file(
                        self.sync_dir / f"v7_stage1_{ch}_cur_part.pt",
                        base_m0,
                        base_e0,
                        exp_idx,
                        ch,
                        steps_done=0,
                    )
                    self._save_partial_expert_file(
                        self.sync_dir / f"v7_stage1_{ch}_best_part.pt",
                        base_m0,
                        base_e0,
                        exp_idx,
                        ch,
                        steps_done=0,
                    )
                    print(
                        f"  [Step-0 {ch:<12}] win={wr0*100:5.2f}% | floor={fl0:5.2f} | bosses={bo0:.3f} | comp={c0:.3f}",
                        flush=True,
                    )
                s1_state = {
                    "queue": list(stage1_queue),
                    "steps_per_char": int(steps_per_char),
                    "chunk_steps": int(chunk_steps),
                    "max_bonus_chunks": int(max_bonus_chunks),
                    "stage1_total_steps": 0,
                    "characters": chars_dict,
                }
                _save_s1_state(s1_state)

            card_active_char: dict[int, str] = {}
            card_needs_sync: set[int] = set()
            inflight: dict[int, dict[str, Any]] = {}
            hb_fail_counts: dict[int, int] = {}
            chunks_completed_session = 0
            poll_n = 0

            hb_py = tmp_dir / "hb_s1.py"
            hb_py.write_text(
                "import os\nfrom pathlib import Path\n"
                "pf = Path('/content/fleet/daemon.pid')\n"
                "try:\n"
                "    os.kill(int(pf.read_text().strip()), 0)\n"
                "    print('DAEMON_OK')\n"
                "except Exception:\n"
                "    print('DAEMON_DEAD')\n",
                encoding="utf-8",
            )

            def _finalize_chunk(
                ch: str,
                chunk_idx_zero: int,
                steps_delta: int,
                train_summary: dict[str, Any],
                m_part: dict[str, torch.Tensor],
                e_part: dict[str, torch.Tensor],
                rep_dev: dict[str, Any],
                elapsed_sec: float,
                source_cards: list[int],
            ) -> bool:
                """Update per-character metrics, apply Zero-Regression splicing or soft-blend, and check graduation.
                Returns True if ``cur_part`` was soft-blended (requiring card weight sync before next chunk).
                """
                nonlocal chunks_completed_session
                chunks_completed_session += 1
                ch_st = s1_state["characters"][ch]
                exp_idx = int(ch_st["expert_idx"])
                c_num = chunk_idx_zero + 1
                ch_st["steps_done"] = int(ch_st["steps_done"]) + int(steps_delta)
                ch_st["chunks_done"] = c_num
                s1_state["stage1_total_steps"] = int(s1_state.get("stage1_total_steps", 0)) + int(steps_delta)
                self.total_fleet_steps += int(steps_delta)
                self.generation += 1
                self._save_state()

                eval_out_p = self.eval_dir / f"v7_stage1_{ch}_chunk{c_num:02d}.json"
                eval_out_p.write_text(json.dumps(rep_dev, indent=2), encoding="utf-8")

                wr = float(rep_dev["win_rate"])
                fl = float(rep_dev["mean_floor"])
                bo = float(rep_dev["mean_bosses_won"])
                comp = round(composite_a10_score(rep_dev), 4)
                tkl = float(train_summary.get("last_macro_teacher_kl", train_summary.get("macro_teacher_kl", 0.0)))
                vloss = float(train_summary.get("last_value_loss", train_summary.get("value_loss", 0.0)))

                cur_part_p = self.sync_dir / f"v7_stage1_{ch}_cur_part.pt"
                best_part_p = self.sync_dir / f"v7_stage1_{ch}_best_part.pt"

                improved = (comp >= float(ch_st["best_comp"])) or (wr > float(ch_st["best_win_rate"]))
                did_soft_blend = False
                gate_tag = "HOLD"

                if improved:
                    gate_tag = "NEW_BEST"
                    ch_st["best_win_rate"] = wr
                    ch_st["best_floor"] = fl
                    ch_st["best_bosses"] = bo
                    ch_st["best_comp"] = comp
                    ch_st["best_chunk"] = c_num
                    self._save_partial_expert_file(best_part_p, m_part, e_part, exp_idx, ch, steps_done=ch_st["steps_done"])
                    self._save_partial_expert_file(cur_part_p, m_part, e_part, exp_idx, ch, steps_done=ch_st["steps_done"])
                    self._splice_partial_expert_into_master(
                        self.master_best_fp16,
                        m_part,
                        e_part,
                        exp_idx,
                        global_steps=self.total_fleet_steps,
                        also_save_full_champion=True,
                    )
                    self._splice_partial_expert_into_master(
                        self.master_cur_fp16,
                        m_part,
                        e_part,
                        exp_idx,
                        global_steps=self.total_fleet_steps,
                        also_save_full_champion=False,
                    )
                elif wr < float(ch_st["best_win_rate"]) - 0.05 and best_part_p.is_file():
                    gate_tag = "SOFT_BLEND_0.5"
                    did_soft_blend = True
                    bm_sd, be_sd, _ = load_any_state_dicts(best_part_p, device="cpu")
                    blend_m = {
                        k: (0.5 * m_part[k].float() + 0.5 * bm_sd[k].float()) if m_part[k].is_floating_point() else m_part[k]
                        for k in m_part
                    }
                    blend_e = {
                        k: (0.5 * e_part[k].float() + 0.5 * be_sd[k].float()) if e_part[k].is_floating_point() else e_part[k]
                        for k in e_part
                    }
                    self._save_partial_expert_file(cur_part_p, blend_m, blend_e, exp_idx, ch, steps_done=ch_st["steps_done"])
                    self._splice_partial_expert_into_master(
                        self.master_cur_fp16,
                        blend_m,
                        blend_e,
                        exp_idx,
                        global_steps=self.total_fleet_steps,
                        also_save_full_champion=False,
                    )
                else:
                    self._save_partial_expert_file(cur_part_p, m_part, e_part, exp_idx, ch, steps_done=ch_st["steps_done"])
                    self._splice_partial_expert_into_master(
                        self.master_cur_fp16,
                        m_part,
                        e_part,
                        exp_idx,
                        global_steps=self.total_fleet_steps,
                        also_save_full_champion=False,
                    )

                rec = {
                    "ts": round(time.time(), 2),
                    "character": ch,
                    "expert_idx": exp_idx,
                    "chunk": c_num,
                    "steps_delta": int(steps_delta),
                    "char_steps_done": int(ch_st["steps_done"]),
                    "stage1_total_steps": int(s1_state["stage1_total_steps"]),
                    "win_rate": wr,
                    "wins": int(rep_dev["wins"]),
                    "episodes": int(rep_dev["total"]),
                    "mean_floor": fl,
                    "mean_bosses_won": bo,
                    "comp": comp,
                    "best_win_rate": float(ch_st["best_win_rate"]),
                    "best_comp": float(ch_st["best_comp"]),
                    "teacher_kl": round(tkl, 4),
                    "value_loss": round(vloss, 4),
                    "gate": gate_tag,
                    "cards": source_cards,
                    "elapsed_sec": round(elapsed_sec, 1),
                }
                ch_st["history"].append(rec)
                with s1_log_path.open("a", encoding="utf-8") as lf:
                    lf.write(json.dumps(rec) + "\n")

                # Graduation & Adaptive +600k..+1.2M Bonus Distillation Check
                targ_wr = stage1_targets[ch]
                if c_num >= base_chunks:
                    if float(ch_st["best_win_rate"]) >= targ_wr or c_num >= max_total_chunks:
                        ch_st["graduated"] = True
                    else:
                        hist = ch_st["history"]
                        still_climbing = False
                        if len(hist) >= 3:
                            recent2 = hist[-2:]
                            older = hist[:-2]
                            prev_max_wr = max([float( ch_st["step0_win_rate"] ), *[float(h["win_rate"]) for h in older]])
                            prev_max_fl = max([float( ch_st["step0_floor"] ), *[float(h["mean_floor"]) for h in older]])
                            prev_min_kl = min([float(h["teacher_kl"]) for h in older if float(h["teacher_kl"]) > 0.0] or [9.9])
                            rec_max_wr = max(float(h["win_rate"]) for h in recent2)
                            rec_max_fl = max(float(h["mean_floor"]) for h in recent2)
                            rec_min_kl = min([float(h["teacher_kl"]) for h in recent2 if float(h["teacher_kl"]) > 0.0] or [9.9])
                            if (
                                (rec_max_wr - prev_max_wr >= 0.02)
                                or (rec_max_fl - prev_max_fl >= 0.60)
                                or (prev_min_kl - rec_min_kl >= 0.015)
                                or (float(ch_st["best_win_rate"]) < 0.50 and tkl > 0.16)
                            ):
                                still_climbing = True
                        if still_climbing:
                            print(
                                f"[V7 Stage 1 Adaptive Bonus] {ch} at {ch_st['steps_done']:,} steps "
                                f"(best_win={ch_st['best_win_rate']*100:.1f}% < target {targ_wr*100:.0f}%, still climbing) "
                                f"-> granting Bonus Chunk {c_num + 1}/{max_total_chunks} (+{chunk_steps:,} steps)!",
                                flush=True,
                            )
                        else:
                            ch_st["graduated"] = True

                _save_s1_state(s1_state)
                grad_str = "GRADUATED" if ch_st["graduated"] else f"ACTIVE (chunk {c_num}/{base_chunks}+)"
                print(
                    f"\n>>> [V7 Stage 1 | {ch} Chunk {c_num} | {gate_tag} | {grad_str}] "
                    f"steps={ch_st['steps_done']:,} | win={wr*100:.2f}% ({rep_dev['wins']}/{rep_dev['total']}) "
                    f"[step0={ch_st['step0_win_rate']*100:.1f}% -> best={ch_st['best_win_rate']*100:.2f}%] | "
                    f"floor={fl:.2f} (best={ch_st['best_floor']:.2f}) | bosses={bo:.3f} | tkl={tkl:.4f} | {elapsed_sec:.0f}s <<<\n",
                    flush=True,
                )
                return did_soft_blend

            # 2. Main Event-Driven Multi-GPU Stage 1 Loop
            while any(not s1_state["characters"][ch]["graduated"] for ch in stage1_queue):
                # Rotate >=19.5h cards or probe extra Colab GPU slots whenever cards free up
                if not inflight:
                    self._rotate_expiring_cards(tmp_dir)
                    for k_rot in list(card_active_char.keys()):
                        if k_rot not in self.live_cards:
                            card_active_char.pop(k_rot, None)
                            card_needs_sync.discard(k_rot)
                if not self.live_cards or (
                    not inflight
                    and len(self.live_cards) < self.max_cards
                    and (chunks_completed_session % 3 == 0)
                ):
                    if chunks_completed_session > 0 and (chunks_completed_session % 3 == 0):
                        self._probed_max_concurrent = None
                    self.ensure_fleet_ready(tmp_dir)

                # Rotate any individual idle card that crossed max_card_hours even while sibling cards are inflight
                now_ts = time.time()
                for cid_idle in [k for k in list(self.live_cards.keys()) if k not in inflight]:
                    boot_ts = float(self.live_cards[cid_idle].ready_info.get("booted_at", 0.0))
                    if self.max_card_hours > 0.0 and boot_ts > 0.0 and (now_ts - boot_ts) >= self.max_card_hours * 3600.0:
                        age_h = (now_ts - boot_ts) / 3600.0
                        cst_old = self.live_cards.pop(cid_idle)
                        print(
                            f"[V7 Proactive Rotation] Idle Card {cid_idle} ({cst_old.spec.session!r}) reached {age_h:.2f}h "
                            f"(>= {self.max_card_hours:.1f}h); rotating VM cleanly ...",
                            flush=True,
                        )
                        _colab_cmd(cst_old.spec, ["stop", "-s", cst_old.spec.session], timeout=60, check=False)
                        card_active_char.pop(cid_idle, None)
                        card_needs_sync.discard(cid_idle)
                        self._probed_max_concurrent = None
                        self.ensure_fleet_ready(tmp_dir)

                idle_cards = sorted(k for k in self.live_cards if k not in inflight)
                busy_chars = {info["char"] for info in inflight.values()}
                unassigned_chars = [
                    ch
                    for ch in stage1_queue
                    if (not s1_state["characters"][ch]["graduated"]) and (ch not in busy_chars)
                ]

                # Tail Cooperative Multi-GPU Mode: 1 character left, 0 inflight cards, >= 2 idle GPUs!
                if len(unassigned_chars) == 1 and (not inflight) and len(idle_cards) >= 2:
                    ch_coop = unassigned_chars[0]
                    ch_st = s1_state["characters"][ch_coop]
                    exp_idx = int(ch_st["expert_idx"])
                    c_idx = int(ch_st["chunks_done"])
                    lr_c = chunk_lrs[min(c_idx, len(chunk_lrs) - 1)]
                    beta_c = chunk_betas[min(c_idx, len(chunk_betas) - 1)]
                    cur_part_p = self.sync_dir / f"v7_stage1_{ch_coop}_cur_part.pt"

                    tot_spu = sum(max(1200, int(self.live_cards[k].ready_info["steps_per_update"])) for k in idle_cards)
                    n_upds_coop = max(8, int(round(float(chunk_steps) / float(max(1200, tot_spu)))))

                    print(
                        f"[V7 Stage 1 Tail-Cooperative] Pooling {len(idle_cards)} GPUs onto final character {ch_coop} "
                        f"Chunk {c_idx + 1} (n_updates={n_upds_coop}/card, lr={lr_c:.2e}, beta={beta_c:.2f}) ...",
                        flush=True,
                    )
                    t_coop0 = time.time()
                    coop_cmds: dict[int, dict[str, Any]] = {}
                    coop_uploads: dict[int, Any] = {}
                    for k in idle_cards:
                        cid_cmd = self._alloc_cmd_id()
                        coop_cmds[k] = {
                            "cmd_id": cid_cmd,
                            "action": "TRAIN",
                            "sync_weights": cur_part_p.is_file(),
                            "export_active_expert_only": True,
                            "active_lora_char": ch_coop,
                            "reset_envs_on_switch": (card_active_char.get(k) != ch_coop),
                            "v7_stage1_distill": True,
                            "v7_macro_kl_temp": 1.15,
                            "v7_combat_kl_temp": 1.0,
                            "v7_val_distill_coef": 0.82,
                            "v7_pwin_distill_blend": 0.75,
                            "num_updates": n_upds_coop,
                            "ppo_epochs": 3,
                            "lr": lr_c,
                            "full_kl_coef": 1.50,
                            "dagger_beta": beta_c,
                            "dagger_act_temp": 0.20,
                            "ema_decay": 0.996,
                            "macro_loss_weight": 2.50,
                            "coop_prob": 0.0,
                            "hard_replay_prob": 0.12,
                        }
                        if cur_part_p.is_file():
                            coop_uploads[k] = (cur_part_p, "/content/fleet/weights_in.pt")
                        card_active_char[k] = ch_coop

                    done_coop = self._run_fleet_commands(coop_cmds, tmp_dir, upload_files=coop_uploads, timeout_sec=3600)
                    if not done_coop:
                        self.live_cards.clear()
                        self._probed_max_concurrent = None
                        continue

                    part_list: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], int]] = []
                    summaries_c: list[dict[str, Any]] = []
                    for k, dres in done_coop.items():
                        if k not in self.live_cards:
                            continue
                        p_dl = tmp_dir / f"coop_part_c{k}.pt"
                        _download_reliable(self.live_cards[k].spec, "/content/fleet/weights_out.pt", p_dl, tmp_dir)
                        mk_sd, ek_sd, _ = load_any_state_dicts(p_dl, device="cpu")
                        st_k = max(1, int(dres.get("steps_delta", 1)))
                        part_list.append((mk_sd, ek_sd, st_k))
                        if isinstance(dres.get("summary"), dict):
                            summaries_c.append(dres["summary"])

                    tot_st_c = sum(x[2] for x in part_list)
                    avg_m: dict[str, torch.Tensor] = {}
                    avg_e: dict[str, torch.Tensor] = {}
                    ref_m0, ref_e0, _ = part_list[0]
                    for key_p in ref_m0:
                        if ref_m0[key_p].is_floating_point():
                            avg_m[key_p] = sum(( m_i[key_p].float() * (float(w_i) / float(tot_st_c)) for m_i, _, w_i in part_list ))
                            avg_e[key_p] = sum(( e_i[key_p].float() * (float(w_i) / float(tot_st_c)) for _, e_i, w_i in part_list ))
                        else:
                            avg_m[key_p] = ref_m0[key_p]
                            avg_e[key_p] = ref_e0[key_p]

                    # Splice averaged expert into temporary eval checkpoint and run sharded 100-ep Dev across all warm GPUs
                    tmp_coop_master = tmp_dir / f"coop_eval_master_{c_idx + 1}.pt"
                    tmp_coop_master.write_bytes(self.master_cur_fp16.read_bytes())
                    self._splice_partial_expert_into_master(
                        tmp_coop_master,
                        avg_m,
                        avg_e,
                        exp_idx,
                        global_steps=self.total_fleet_steps + tot_st_c,
                        also_save_full_champion=False,
                    )
                    rep_coop = self.evaluate_sharded_on_fleet(
                        tmp_coop_master,
                        char_dev_jobs[ch_coop],
                        tmp_dir,
                        max_decisions_per_seat=2200,
                    )
                    merged_sum = summaries_c[-1] if summaries_c else {}
                    _finalize_chunk(
                        ch_coop,
                        c_idx,
                        tot_st_c,
                        merged_sum,
                        avg_m,
                        avg_e,
                        rep_coop,
                        time.time() - t_coop0,
                        sorted(done_coop.keys()),
                    )
                    card_needs_sync.update(self.live_cards.keys())
                    continue

                # Dispatch each idle card onto its own dedicated character (prefer keeping a card on its warm character!)
                while idle_cards and unassigned_chars:
                    matched_pair: tuple[int, str] | None = None
                    for k_try in idle_cards:
                        prev_c = card_active_char.get(k_try)
                        if prev_c in unassigned_chars:
                            matched_pair = (k_try, prev_c)
                            break
                    if matched_pair is not None:
                        cid_card, ch = matched_pair
                        idle_cards.remove(cid_card)
                        unassigned_chars.remove(ch)
                    else:
                        cid_card = idle_cards.pop(0)
                        ch = unassigned_chars.pop(0)

                    cstate = self.live_cards[cid_card]
                    ch_st = s1_state["characters"][ch]
                    c_idx = int(ch_st["chunks_done"])
                    lr_c = chunk_lrs[min(c_idx, len(chunk_lrs) - 1)]
                    beta_c = chunk_betas[min(c_idx, len(chunk_betas) - 1)]
                    spu = max(1200, int(cstate.ready_info["steps_per_update"]))
                    n_upds = max(10, int(round(float(chunk_steps) / float(spu))))

                    cur_part_p = self.sync_dir / f"v7_stage1_{ch}_cur_part.pt"
                    switching_char = card_active_char.get(cid_card) != ch
                    need_sync = (switching_char or (cid_card in card_needs_sync)) and cur_part_p.is_file()
                    cid_cmd = self._alloc_cmd_id()

                    cmd_payload = {
                        "cmd_id": cid_cmd,
                        "action": "TRAIN",
                        "sync_weights": bool(need_sync),
                        "export_active_expert_only": True,
                        "active_lora_char": ch,
                        "reset_envs_on_switch": bool(switching_char),
                        "v7_stage1_distill": True,
                        "v7_macro_kl_temp": 1.15,
                        "v7_combat_kl_temp": 1.0,
                        "v7_val_distill_coef": 0.82,
                        "v7_pwin_distill_blend": 0.75,
                        "num_updates": n_upds,
                        "ppo_epochs": 3,
                        "lr": lr_c,
                        "full_kl_coef": 1.50,
                        "dagger_beta": beta_c,
                        "dagger_act_temp": 0.20,
                        "ema_decay": 0.996,
                        "macro_loss_weight": 2.50,
                        "coop_prob": 0.0,
                        "hard_replay_prob": 0.12,
                        "inline_eval_jobs": [asdict(jb) for jb in char_dev_jobs[ch]],
                    }

                    try:
                        if need_sync:
                            _upload_reliable(cstate.spec, cur_part_p, "/content/fleet/weights_in.pt", tmp_dir)
                        cmd_f = tmp_dir / f"s1_cmd_c{cid_card}.json"
                        cmd_f.write_text(json.dumps(cmd_payload), encoding="utf-8")
                        _colab_cmd(
                            cstate.spec,
                            ["upload", "-s", cstate.spec.session, str(cmd_f), "/content/fleet/cmd.json"],
                            timeout=60,
                        )
                        card_active_char[cid_card] = ch
                        card_needs_sync.discard(cid_card)
                        inflight[cid_card] = {
                            "char": ch,
                            "chunk_idx": c_idx,
                            "cmd_id": cid_cmd,
                            "t0": time.time(),
                        }
                        print(
                            f"[V7 Dispatch] Card {cid_card} ({cstate.ready_info['gpu_name']}, {cstate.ready_info['num_envs']} envs) "
                            f"-> {ch} Chunk {c_idx + 1} ({n_upds} updates ~{n_upds * spu:,} steps | lr={lr_c:.2e} | beta={beta_c:.2f} | sync={need_sync})",
                            flush=True,
                        )
                    except Exception as exc:
                        print(f"[V7 Dispatch Warning] Card {cid_card} failed dispatch ({exc}); marking offline.", flush=True)
                        self.live_cards.pop(cid_card, None)
                        card_active_char.pop(cid_card, None)
                        unassigned_chars.insert(0, ch)

                if not inflight:
                    time.sleep(3)
                    continue

                # Poll all inflight cards (non-blocking across cards -> zero idle waiting between fast & standard GPUs!)
                poll_n += 1
                completed_now = False
                for k in list(inflight.keys()):
                    cstate = self.live_cards.get(k)
                    info = inflight[k]
                    if cstate is None:
                        inflight.pop(k, None)
                        continue
                    ch_k = str(info["char"])
                    cid_k = int(info["cmd_id"])
                    c_idx_k = int(info["chunk_idx"])

                    # Stream live daemon log
                    log_p = tmp_dir / f"s1_live_log_c{k}.log"
                    if log_p.exists():
                        log_p.unlink()
                    dl_l = _colab_cmd(
                        cstate.spec,
                        ["download", "-s", cstate.spec.session, "/content/fleet/daemon.log", str(log_p)],
                        timeout=45,
                        check=False,
                    )
                    if dl_l.returncode == 0 and log_p.is_file():
                        hb_fail_counts[k] = 0
                        txt = log_p.read_text(encoding="utf-8", errors="replace")
                        if len(txt) > cstate.printed_log_chars:
                            tag = f"Card{k}:{cstate.ready_info['num_envs']}env|{ch_k}"
                            for line in txt[cstate.printed_log_chars :].splitlines():
                                print(f"  [{tag}] {line}", flush=True)
                            cstate.printed_log_chars = len(txt)

                    # Check done_{cid_k}.json
                    done_p = tmp_dir / f"s1_done_c{k}_{cid_k}.json"
                    if done_p.exists():
                        done_p.unlink()
                    dl_d = _colab_cmd(
                        cstate.spec,
                        ["download", "-s", cstate.spec.session, f"/content/fleet/done_{cid_k}.json", str(done_p)],
                        timeout=35,
                        check=False,
                    )
                    if dl_d.returncode == 0 and done_p.is_file():
                        dres = json.loads(done_p.read_text(encoding="utf-8"))
                        try:
                            part_dl = tmp_dir / f"s1_part_c{k}_{cid_k}.pt"
                            ev_dl = tmp_dir / f"s1_eval_c{k}_{cid_k}.json"
                            _download_reliable(cstate.spec, "/content/fleet/weights_out.pt", part_dl, tmp_dir)
                            _colab_cmd(
                                cstate.spec,
                                ["download", "-s", cstate.spec.session, f"/content/fleet/eval_out_{cid_k}.json", str(ev_dl)],
                                timeout=120,
                            )
                            m_p, e_p, _ = load_any_state_dicts(part_dl, device="cpu")
                            rep_k = json.loads(ev_dl.read_text(encoding="utf-8"))
                            inflight.pop(k, None)
                            did_blend = _finalize_chunk(
                                ch_k,
                                c_idx_k,
                                int(dres.get("steps_delta", 0)),
                                dres.get("summary", {}) if isinstance(dres.get("summary"), dict) else {},
                                m_p,
                                e_p,
                                rep_k,
                                float(dres.get("elapsed_sec", time.time() - float(info["t0"]))),
                                [k],
                            )
                            if did_blend:
                                card_needs_sync.add(k)
                            completed_now = True
                            continue
                        except Exception as dl_exc:
                            print(f"[V7 Warning] Card {k} result download failed ({dl_exc}); dropping card for clean retry.", flush=True)
                            inflight.pop(k, None)
                            self.live_cards.pop(k, None)
                            card_active_char.pop(k, None)
                            continue

                    # Check daemon crash
                    err_p = tmp_dir / f"s1_err_c{k}.txt"
                    if err_p.exists():
                        err_p.unlink()
                    dl_e = _colab_cmd(
                        cstate.spec,
                        ["download", "-s", cstate.spec.session, "/content/fleet/daemon_error.txt", str(err_p)],
                        timeout=25,
                        check=False,
                    )
                    if dl_e.returncode == 0 and err_p.is_file():
                        print(f"[V7 Error] Card {k} daemon crashed:\n{err_p.read_text()}", flush=True)
                        inflight.pop(k, None)
                        self.live_cards.pop(k, None)
                        card_active_char.pop(k, None)

                # Heartbeat keepalive across live cards every ~40s
                if inflight and (poll_n % 4 == 0):
                    for k_live, cst in list(self.live_cards.items()):
                        try:
                            hb_r = _colab_cmd(
                                cst.spec,
                                ["exec", "-s", cst.spec.session, "--timeout", "15", "-f", str(hb_py)],
                                timeout=22,
                                check=False,
                            )
                            if hb_r.returncode == 0:
                                hb_fail_counts[k_live] = 0
                                if "DAEMON_DEAD" in hb_r.stdout:
                                    print(f"[V7 Warning] Card {k_live} daemon died; auto-healing on next loop.", flush=True)
                                    inflight.pop(k_live, None)
                                    self.live_cards.pop(k_live, None)
                                    card_active_char.pop(k_live, None)
                            else:
                                hb_fail_counts[k_live] = hb_fail_counts.get(k_live, 0) + 1
                                sess_r = _colab_cmd(cst.spec, ["sessions"], timeout=20, check=False)
                                sess_out = (sess_r.stdout or "") + (sess_r.stderr or "")
                                session_gone = (
                                    sess_r.returncode == 0
                                    and ("No active sessions" in sess_out or cst.spec.session not in sess_out)
                                )
                                if session_gone or hb_fail_counts[k_live] >= 3:
                                    print(
                                        f"[V7 Auto-Heal] Card {k_live} VM disconnected (hb_fails={hb_fail_counts[k_live]}); "
                                        f"re-queuing {inflight.get(k_live, {}).get('char')} from saved chunk!",
                                        flush=True,
                                    )
                                    inflight.pop(k_live, None)
                                    self.live_cards.pop(k_live, None)
                                    card_active_char.pop(k_live, None)
                        except Exception:
                            pass

                if not completed_now:
                    time.sleep(10)

            # 3. End-of-Stage-1 Unified Master Verification (0% Teacher, 100% Standalone EMA, T=0.0)
            self.ensure_fleet_ready(tmp_dir)
            print(
                f"\n================================================================================\n"
                f"[V7 Stage 1 Complete!] All 6 Character LoRAs graduated ({s1_state['stage1_total_steps']:,} Stage 1 steps).\n"
                f"Running Unified Single-Checkpoint Standalone Verification (0% teacher, 0 search, T=0.0) ...\n"
                f"================================================================================",
                flush=True,
            )

            # 3A. 600-episode Official A10 Solo Dev
            rep_dev600 = self.evaluate_sharded_on_fleet(
                self.master_best_fp16,
                all_solo_dev,
                tmp_dir,
                max_decisions_per_seat=2200,
            )
            (self.eval_dir / "v7_stage1_solo_600_a10_dev.json").write_text(json.dumps(rep_dev600, indent=2), encoding="utf-8")
            print(
                f"[V7 Stage 1 Unified 600 Solo Dev] win_rate={rep_dev600['win_rate']*100:.2f}% "
                f"({rep_dev600['wins']}/{rep_dev600['total']}) | mean_floor={rep_dev600['mean_floor']:.2f} | "
                f"bosses={rep_dev600['mean_bosses_won']:.3f}",
                flush=True,
            )

            # 3B. 480-episode Unseen Official A10 Solo Blind (80/char x 6 — exact paired seeds with 30M V6!)
            solo_blind_480 = load_official_1p_a10_jobs(split="blind1000", limit_per_character=80)
            rep_blind480 = self.evaluate_sharded_on_fleet(
                self.master_best_fp16,
                solo_blind_480,
                tmp_dir,
                max_decisions_per_seat=2200,
            )
            (self.eval_dir / "v7_stage1_solo_480_a10_blind.json").write_text(json.dumps(rep_blind480, indent=2), encoding="utf-8")
            print(
                f"[V7 Stage 1 Unified 480 Unseen Solo Blind] win_rate={rep_blind480['win_rate']*100:.2f}% "
                f"({rep_blind480['wins']}/{rep_blind480['total']}) | mean_floor={rep_blind480['mean_floor']:.2f} | "
                f"bosses={rep_blind480['mean_bosses_won']:.3f}",
                flush=True,
            )
            for pname, ps in sorted(rep_blind480["panels"].items()):
                print(
                    f"  {pname:<28} | win={ps['win_rate']*100:5.2f}% ({ps['wins']}/{ps['episodes']}) "
                    f"| floor={ps['mean_floor']:5.2f} | elites={ps['mean_elites_won']:.2f} | bosses={ps['mean_bosses_won']:.3f}",
                    flush=True,
                )

            # 3C. 72-episode Official A10 Co-op Free-Transfer Dev (2P/3P/4P val via 2A seat Character_LoRA routing!)
            coop_dev_72 = load_official_coop_a10_jobs(split="val", limit=36)
            rep_coop72 = self.evaluate_sharded_on_fleet(
                self.master_best_fp16,
                coop_dev_72,
                tmp_dir,
                max_decisions_per_seat=2200,
            )
            (self.eval_dir / "v7_stage1_coop_72_free_transfer_dev.json").write_text(json.dumps(rep_coop72, indent=2), encoding="utf-8")
            print(
                f"[V7 Stage 1 Co-op 72 Free-Transfer Dev] win_rate={rep_coop72['win_rate']*100:.2f}% "
                f"({rep_coop72['wins']}/{rep_coop72['total']}) | mean_floor={rep_coop72['mean_floor']:.2f} | "
                f"bosses={rep_coop72['mean_bosses_won']:.3f}",
                flush=True,
            )

            # 3D. Archive Milestone Checkpoints
            (self.sync_dir / "milestone_v7_stage1_best_fp16.pt").write_bytes(self.master_best_fp16.read_bytes())
            if self.champion_full_ckpt.is_file():
                (self.ckpt_dir / "milestone_v7_stage1_best.pt").write_bytes(self.champion_full_ckpt.read_bytes())

            s1_state["final_solo_600_dev"] = {
                "win_rate": rep_dev600["win_rate"],
                "wins": rep_dev600["wins"],
                "total": rep_dev600["total"],
                "mean_floor": rep_dev600["mean_floor"],
                "mean_bosses_won": rep_dev600["mean_bosses_won"],
            }
            s1_state["final_solo_480_blind"] = {
                "win_rate": rep_blind480["win_rate"],
                "wins": rep_blind480["wins"],
                "total": rep_blind480["total"],
                "mean_floor": rep_blind480["mean_floor"],
                "mean_bosses_won": rep_blind480["mean_bosses_won"],
            }
            s1_state["final_coop_72_dev"] = {
                "win_rate": rep_coop72["win_rate"],
                "wins": rep_coop72["wins"],
                "total": rep_coop72["total"],
                "mean_floor": rep_coop72["mean_floor"],
                "mean_bosses_won": rep_coop72["mean_bosses_won"],
            }
            _save_s1_state(s1_state)
            return s1_state

    @staticmethod
    def shutdown_all_colab() -> None:
        """Stop all fleet sessions across all per-card configs + global ``colab stop --all``."""
        print("[Fleet Shutdown] Stopping all Colab GPU sessions ...", flush=True)
        for spec in DEFAULT_FLEET_SPECS:
            _colab_cmd(spec, ["stop", "-s", spec.session], timeout=60, check=False)
        subprocess.run([str(COLAB_BIN), "stop", "--all"], text=True, capture_output=True, timeout=90, check=False)
        sess = subprocess.run([str(COLAB_BIN), "sessions"], text=True, capture_output=True, timeout=45, check=False)
        usg = subprocess.run([str(COLAB_BIN), "usage"], text=True, capture_output=True, timeout=45, check=False)
        print(sess.stdout.strip() or sess.stderr.strip(), flush=True)
        print(usg.stdout.strip() or usg.stderr.strip(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-GPU Colab Persistent Fleet & Full-Trajectory DAgger + DiLoCo RL Trainer.")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "training_project" / "runs" / "eera_v55_fulldagger_multigpu_a10"),
    )
    ap.add_argument(
        "--init-ckpt",
        type=str,
        default=str(REPO_ROOT / "training_project" / "runs" / "eera_v54_deckradar_kickstart_a10" / "checkpoints" / "best_dev_a10.pt"),
    )
    ap.add_argument("--enable-v6", action="store_true", help="Enable V6.0 (Stage 6 + Stage 7 Combined) Zero-Init Side-Adapters & 9-Bucket Pure-Win Vault")
    ap.add_argument("--enable-v7-lora", action="store_true", help="Enable V7 7-Expert (6 Character + 1 Co-op Synergy) Zero-Init LoRA Plugin Architecture")
    ap.add_argument("--lora-rank", type=int, default=36)
    ap.add_argument("--lora-alpha", type=float, default=72.0)
    ap.add_argument("--v7-stage1", action="store_true", help="Run V7 Stage 1 Pure Dual Action + 51-Bin Value Distillation across all 6 solo Character LoRAs")
    ap.add_argument("--stage1-steps-per-char", type=int, default=3_000_000)
    ap.add_argument("--stage1-chunk-steps", type=int, default=600_000)
    ap.add_argument("--stage1-max-bonus-chunks", type=int, default=2)
    ap.add_argument("--stage1-dev-episodes", type=int, default=100)
    ap.add_argument("--max-card-hours", type=float, default=19.5, help="Proactive inter-generation Colab GPU VM rotation threshold before 24h wall")
    ap.add_argument("--max-cards", type=int, default=6)
    ap.add_argument("--pre-distill-rounds", type=int, default=0)
    ap.add_argument("--pre-distill-epochs-hm", type=int, default=6)
    ap.add_argument("--pre-distill-epochs-std", type=int, default=8)
    ap.add_argument("--pre-distill-lr-start", type=float, default=2.6e-4)
    ap.add_argument("--pre-distill-lr-end", type=float, default=8.0e-5)
    ap.add_argument("--pre-distill-stu-frac", type=float, default=0.34)
    ap.add_argument("--reset-best-on-predistill", action="store_true")
    ap.add_argument("--cycles", type=int, default=1)
    ap.add_argument("--target-steps", type=int, default=0)
    ap.add_argument("--generations", type=int, default=2)
    ap.add_argument("--updates-high-mem", type=int, default=12)
    ap.add_argument("--updates-standard", type=int, default=10)
    ap.add_argument("--init-lr", type=float, default=2.0e-4)
    ap.add_argument("--init-full-kl", type=float, default=1.60)
    ap.add_argument("--full-kl-decay", type=float, default=0.88)
    ap.add_argument("--init-dagger-beta", type=float, default=0.85)
    ap.add_argument("--dagger-beta-decay", type=float, default=0.80)
    ap.add_argument("--dagger-act-temp", type=float, default=0.18)
    ap.add_argument("--full-kl-override", type=float, default=None)
    ap.add_argument("--dagger-beta-override", type=float, default=None)
    ap.add_argument("--init-macro-kl", type=float, default=0.0)
    ap.add_argument("--macro-kl-decay", type=float, default=0.62)
    ap.add_argument("--pure-rl-after-gen", type=int, default=16)
    ap.add_argument("--macro-kl-override", type=float, default=None)
    ap.add_argument("--teachers-dir", type=str, default=None)
    ap.add_argument("--dev-per-char", type=int, default=30)
    ap.add_argument("--dev-coop-limit", type=int, default=36)
    ap.add_argument("--eval-every-gens", type=int, default=1, help="Run Official A10 Dev every N generations anchored at --eval-anchor-gen")
    ap.add_argument("--eval-anchor-gen", type=int, default=120, help="Generation anchor for --eval-every-gens schedule (e.g. 120 -> 120, 130, 140, ...)")
    ap.add_argument("--swa-final", action="store_true")
    ap.add_argument("--run-dual-blind", action="store_true")
    ap.add_argument("--dual-blind-prefix", type=str, default="stage5_20m")
    ap.add_argument("--run-blind", action="store_true")
    ap.add_argument("--blind-per-char", type=int, default=30)
    ap.add_argument("--coop-blind-limit", type=int, default=36)
    ap.add_argument("--blind-tag", type=str, default="trained_fleet_best_a10_blind")
    ap.add_argument("--redeploy-daemons", action="store_true")
    ap.add_argument("--shutdown", action="store_true")
    args = ap.parse_args()

    if (
        args.shutdown
        and not args.v7_stage1
        and args.pre_distill_rounds <= 0
        and args.generations <= 0
        and args.target_steps <= 0
        and not args.swa_final
        and not args.run_dual_blind
        and not args.run_blind
        and not args.redeploy_daemons
    ):
        MultiGPUColabCoordinator.shutdown_all_colab()
        return

    coord = MultiGPUColabCoordinator(
        out_dir=Path(args.out_dir),
        init_ckpt=Path(args.init_ckpt) if args.init_ckpt else None,
        max_cards=args.max_cards,
        enable_v6=args.enable_v6,
        enable_v7_lora=(args.enable_v7_lora or args.v7_stage1),
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        max_card_hours=args.max_card_hours,
        eval_every_gens=args.eval_every_gens,
        eval_anchor_gen=args.eval_anchor_gen,
        init_lr=args.init_lr,
        init_full_kl=args.init_full_kl,
        full_kl_decay=args.full_kl_decay,
        init_dagger_beta=args.init_dagger_beta,
        dagger_beta_decay=args.dagger_beta_decay,
        dagger_act_temp=args.dagger_act_temp,
        full_kl_override=args.full_kl_override,
        dagger_beta_override=args.dagger_beta_override,
        init_macro_kl=args.init_macro_kl,
        macro_kl_decay=args.macro_kl_decay,
        pure_rl_after_gen=args.pure_rl_after_gen,
        macro_kl_override=args.macro_kl_override,
        teachers_dir=Path(args.teachers_dir) if args.teachers_dir else None,
    )
    try:
        did_redeploy = False
        if args.v7_stage1:
            consec_s1_errs = 0
            while True:
                try:
                    coord.run_v7_stage1(
                        steps_per_char=args.stage1_steps_per_char,
                        chunk_steps=args.stage1_chunk_steps,
                        max_bonus_chunks=args.stage1_max_bonus_chunks,
                        dev_episodes_per_char=args.stage1_dev_episodes,
                        redeploy_daemons=(args.redeploy_daemons and not did_redeploy),
                    )
                    if args.redeploy_daemons:
                        did_redeploy = True
                    break
                except Exception as s1_exc:
                    consec_s1_errs += 1
                    print(
                        f"[V7 Stage 1 Auto-Heal #{consec_s1_errs}/8] Transient fleet/VM interruption ({s1_exc!r}); "
                        f"re-provisioning Colab fleet in 15s ...",
                        flush=True,
                    )
                    if consec_s1_errs >= 8:
                        raise
                    coord.live_cards.clear()
                    coord._probed_max_concurrent = None
                    time.sleep(15)
        elif args.target_steps > 0:
            # Refresh curriculum immediately from latest Dev JSON using hybrid win-rate x floor formula
            dev_jsons = sorted(coord.eval_dir.glob("dev_a10_gen_*.json"))
            if dev_jsons:
                try:
                    coord._update_adaptive_curriculum(json.loads(dev_jsons[-1].read_text(encoding="utf-8")))
                    coord._save_state()
                except Exception:
                    pass

            start_anchor_steps = (
                min(20_000_000, coord.total_fleet_steps)
                if args.enable_v6
                else min(3_974_416, coord.total_fleet_steps)
            )
            cyc_i = 0
            consec_errs = 0
            while coord.total_fleet_steps < args.target_steps:
                prog = min(
                    1.0,
                    max(
                        0.0,
                        float(coord.total_fleet_steps - start_anchor_steps)
                        / max(1.0, float(args.target_steps - start_anchor_steps)),
                    ),
                )
                eff_lr_start = max(2.8e-5, args.pre_distill_lr_start * (1.0 - 0.48 * prog))
                eff_lr_end = max(9.0e-6, args.pre_distill_lr_end * (1.0 - 0.48 * prog))
                eff_stu_frac = min(0.72, args.pre_distill_stu_frac + 0.18 * prog)
                min_lr_cap = 1.0e-5 if args.enable_v6 else 1.8e-5
                lr_cap = max(min_lr_cap, args.init_lr * (1.0 - 0.45 * prog))
                coord.master_lr = min(coord.master_lr, lr_cap)
                coord._save_state()

                last_mode = ""
                if coord.gen_log_path.is_file():
                    try:
                        lines_gl = [ln for ln in coord.gen_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                        if lines_gl:
                            last_rec = json.loads(lines_gl[-1])
                            last_mode = str(last_rec.get("mode", ""))
                            # Align generation counter with last completed generation if no inflight round exists
                            if not (coord.out_dir / "inflight_gen.json").is_file():
                                coord.generation = int(last_rec.get("generation", coord.generation))
                                coord._save_state()
                    except Exception:
                        pass

                print(
                    f"\n================================================================================\n"
                    f"[Target-Steps Marathon | Cycle {cyc_i + 1} | V6={args.enable_v6}] steps={coord.total_fleet_steps:,}/{args.target_steps:,} "
                    f"({prog*100:.1f}%) | best_comp={coord.best_comp_score:.3f} | "
                    f"Phase-A lr={eff_lr_start:.2e}->{eff_lr_end:.2e} stu_frac={eff_stu_frac:.2f} | "
                    f"Phase-B lr={coord.master_lr:.2e}\n"
                    f"================================================================================",
                    flush=True,
                )

                try:
                    has_inflight = (coord.out_dir / "inflight_gen.json").is_file()
                    skip_pa = has_inflight or (last_mode == "PHASE_A_BULK_PREDISTILL") or args.enable_v6
                    if args.pre_distill_rounds > 0 and not skip_pa and coord.total_fleet_steps < args.target_steps:
                        if coord.master_best_fp16.is_file() and coord.best_comp_score > 0.0:
                            coord.master_cur_fp16.write_bytes(coord.master_best_fp16.read_bytes())
                            if coord.velocity_path.is_file():
                                coord.velocity_path.unlink()
                        coord.run_bulk_predistill_generation(
                            rounds_per_wave=args.pre_distill_rounds,
                            epochs_high_mem=args.pre_distill_epochs_hm,
                            epochs_standard=args.pre_distill_epochs_std,
                            lr_start=eff_lr_start,
                            lr_end=eff_lr_end,
                            student_slot_frac=eff_stu_frac,
                            reset_best_anchor=(args.reset_best_on_predistill and cyc_i == 0),
                            dev_per_char=args.dev_per_char,
                            dev_coop_limit=args.dev_coop_limit,
                            redeploy_daemons=(args.redeploy_daemons and not did_redeploy),
                        )
                        if args.redeploy_daemons:
                            did_redeploy = True
                        consec_errs = 0

                    if args.generations > 0 and (coord.total_fleet_steps < args.target_steps or has_inflight):
                        coord.master_lr = min(coord.master_lr, lr_cap)
                        coord._save_state()
                        coord.run_generations(
                            num_generations=args.generations,
                            updates_high_mem=args.updates_high_mem,
                            updates_standard=args.updates_standard,
                            dev_per_char=args.dev_per_char,
                            dev_coop_limit=args.dev_coop_limit,
                            redeploy_daemons=(args.redeploy_daemons and not did_redeploy),
                            stop_at_total_steps=args.target_steps,
                        )
                        if args.redeploy_daemons:
                            did_redeploy = True
                        consec_errs = 0
                except Exception as cyc_exc:
                    consec_errs += 1
                    print(
                        f"[Auto-Heal Warning #{consec_errs}/8] Transient fleet/VM interruption ({cyc_exc!r}); "
                        f"re-provisioning Colab fleet in 15s ...",
                        flush=True,
                    )
                    if consec_errs >= 8:
                        raise
                    coord.live_cards.clear()
                    coord._probed_max_concurrent = None
                    time.sleep(15)
                    continue

                cyc_i += 1
                if args.pre_distill_rounds <= 0 and args.generations <= 0:
                    break
        else:
            n_cycles = max(1, int(args.cycles))
            for cyc_i in range(n_cycles):
                if args.pre_distill_rounds > 0 and not args.enable_v6:
                    if coord.master_best_fp16.is_file() and coord.best_comp_score > 0.0:
                        coord.master_cur_fp16.write_bytes(coord.master_best_fp16.read_bytes())
                        if coord.velocity_path.is_file():
                            coord.velocity_path.unlink()
                    coord.run_bulk_predistill_generation(
                        rounds_per_wave=args.pre_distill_rounds,
                        epochs_high_mem=args.pre_distill_epochs_hm,
                        epochs_standard=args.pre_distill_epochs_std,
                        lr_start=args.pre_distill_lr_start,
                        lr_end=args.pre_distill_lr_end,
                        student_slot_frac=args.pre_distill_stu_frac,
                        reset_best_anchor=(args.reset_best_on_predistill and cyc_i == 0),
                        dev_per_char=args.dev_per_char,
                        dev_coop_limit=args.dev_coop_limit,
                        redeploy_daemons=(args.redeploy_daemons and not did_redeploy),
                    )
                    if args.redeploy_daemons:
                        did_redeploy = True
                if args.generations > 0:
                    coord.run_generations(
                        num_generations=args.generations,
                        updates_high_mem=args.updates_high_mem,
                        updates_standard=args.updates_standard,
                        dev_per_char=args.dev_per_char,
                        dev_coop_limit=args.dev_coop_limit,
                        redeploy_daemons=(args.redeploy_daemons and not did_redeploy),
                    )
                    if args.redeploy_daemons:
                        did_redeploy = True
        if args.redeploy_daemons and not did_redeploy:
            with tempfile.TemporaryDirectory(prefix="eera_redeploy_") as tmpd:
                coord.ensure_fleet_ready(Path(tmpd), redeploy_daemons=True)
        if args.swa_final:
            coord.evaluate_top_champion_swa_soup(
                dev_per_char=args.dev_per_char,
                dev_coop_limit=args.dev_coop_limit,
            )
        if args.run_dual_blind:
            pfx = str(args.dual_blind_prefix).strip() or "stage5_20m"
            coord.run_blind_acceptance(
                blind_per_char=30,
                coop_blind_limit=36,
                tag=f"{pfx}_paired_252_a10_blind",
            )
            coord.run_blind_acceptance(
                blind_per_char=80,
                coop_blind_limit=60,
                tag=f"{pfx}_final_600_a10_blind",
            )
        elif args.run_blind:
            coord.run_blind_acceptance(
                blind_per_char=args.blind_per_char,
                coop_blind_limit=args.coop_blind_limit,
                tag=args.blind_tag,
            )
    finally:
        if args.shutdown:
            MultiGPUColabCoordinator.shutdown_all_colab()


if __name__ == "__main__":
    main()
