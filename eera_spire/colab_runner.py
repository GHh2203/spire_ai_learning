"""Automated Google Colab GPU Provisioner, EERA V5.3 Trainer & Official A10 Evaluator.

Uses a websocket-drop-proof detached remote execution design:
  1. Reuses an already-active GPU session if available, else provisions in fallback order
     (H100 -> A100 --high-mem -> A100 -> L4 -> G4 -> T4 --high-mem).
  2. Uploads ``spire_host_linux.tar.gz``, ``eera_code_bundle.tar.gz``, and ``remote_job.py``
     via the stateless HTTPS Contents API (``colab upload``).
  3. Spawns ``remote_job.py`` detached (``start_new_session=True``) on the Colab VM so
     transient Jupyter websocket disconnects can never interrupt GPU training.
  4. Streams ``/content/job.log`` and monitors ``/content/job.status`` via stateless
     HTTPS ``colab download`` every 20s until ``DONE`` or ``FAILED``.
  5. Downloads ``/content/eera_results.tar.gz`` (checkpoint + metrics + official A10 reports)
     and unconditionally runs ``colab stop`` in ``finally`` so zero compute units leak.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_BIN = Path("/home/antigravity/.local/bin/colab")
DEFAULT_HOST_TAR = Path("/home/antigravity/spire_host_linux.tar.gz")

GPU_FALLBACK_ORDER: tuple[tuple[str, ...], ...] = (
    ("--gpu", "A100"),
    ("--gpu", "L4"),
    ("--gpu", "G4"),
    ("--gpu", "T4", "--high-mem"),
    ("--gpu", "T4"),
)


def _run_cmd(
    args: list[str],
    *,
    timeout: int = 120,
    check: bool = True,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = "75"
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        args,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=check,
        env=env,
    )


def build_code_bundle(out_tar: Path) -> Path:
    """Create a compact tarball of ``eera_spire``, ``spire`` wire client, ``spire-advisor`` macro teacher engine, and A10 panels."""
    include_paths = [
        "eera_spire",
        "training_project/spirenet/py/spire/__init__.py",
        "training_project/spirenet/py/spire/proto.py",
        "training_project/spirenet/py/spire/schema.py",
        "training_project/spirenet/py/spire/host.py",
        "training_project/spirenet/py/spire/pipes.py",
        "training_project/spirenet/py/spire/sysutil.py",
        "training_project/spirenet/py/spire/vocab.py",
        "training_project/spirenet/py/spire/rewards.py",
        "training_project/spirenet/eval/panels",
        "training_project/configs/coop_234p_a10_splits.json",
        "learning/github_projects/spire-advisor/server",
        "learning/github_projects/spire-advisor/vocab",
    ]
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in include_paths:
            full = REPO_ROOT / rel
            if not full.exists():
                raise FileNotFoundError(f"Missing required bundle path: {full}")
            tf.add(
                full,
                arcname=rel,
                filter=lambda ti: None
                if (
                    "__pycache__" in ti.name
                    or ti.name.endswith(".pyc")
                    or "/server/tests/" in f"/{ti.name}/"
                    or ti.name.endswith("/server/tests")
                )
                else ti,
            )
    return out_tar


def ensure_colab_gpu(session_name: str, *, attach_only: bool = False) -> str:
    """Reuse ``session_name`` if already alive, otherwise provision the strongest available GPU."""
    max_checks = 5 if attach_only else 2
    for attempt in range(1, max_checks + 1):
        try:
            chk = _run_cmd([str(COLAB_BIN), "ls", "-s", session_name, "/content"], timeout=60, check=False)
            if chk.returncode == 0:
                print(f"[Colab] Reusing active GPU session {session_name!r}!", flush=True)
                return "existing-gpu"
        except subprocess.TimeoutExpired:
            pass
        if attach_only and attempt < max_checks:
            print(f"[Colab] Waiting for active session {session_name!r} ({attempt}/{max_checks}) ...", flush=True)
            time.sleep(5)

    if attach_only:
        raise RuntimeError(
            f"Colab session {session_name!r} is no longer active on server; cannot --attach-only."
        )

    _run_cmd([str(COLAB_BIN), "stop", "-s", session_name], timeout=45, check=False)

    for flags in GPU_FALLBACK_ORDER:
        label = " ".join(flags)
        retries = "2" if "T4" in flags else "0"
        print(f"[Colab] Requesting GPU runtime ({label}) for session {session_name!r} ...", flush=True)
        try:
            res = _run_cmd(
                [str(COLAB_BIN), "new", "-s", session_name, *flags],
                timeout=180 if retries != "0" else 90,
                check=False,
                env_extra={"COLAB_CLI_ASSIGN_RETRIES": retries, "COLAB_CLI_REQUEST_TIMEOUT": "75"},
            )
        except subprocess.TimeoutExpired:
            print(f"[Colab] {label} timed out; cleaning up and trying next tier ...", flush=True)
            _run_cmd([str(COLAB_BIN), "stop", "-s", session_name], timeout=45, check=False)
            continue

        if res.returncode == 0:
            print(f"[Colab] Provisioned {label}!\n{res.stdout.strip()}", flush=True)
            return label
        err_line = (res.stderr.strip() or res.stdout.strip()).splitlines()[-1:]
        print(f"[Colab] {label} unavailable ({err_line}); trying next tier ...", flush=True)

    raise RuntimeError("All Colab GPU tiers failed to allocate.")


def launch_detached_remote_job(session_name: str, launcher_py: Path) -> None:
    """Launch ``/content/remote_job.py`` in the background via a short bounded ``colab exec``."""
    for attempt in range(1, 5):
        try:
            res = _run_cmd(
                [str(COLAB_BIN), "exec", "-s", session_name, "--timeout", "25", "-f", str(launcher_py)],
                timeout=45,
                check=False,
            )
            if res.returncode == 0 and "LAUNCHED_PID=" in res.stdout:
                print(f"[Colab] Detached remote GPU job started: {res.stdout.strip()}", flush=True)
                return
            print(f"[Colab] Launch attempt {attempt} rc={res.returncode}: {res.stderr.strip() or res.stdout.strip()}", flush=True)
        except subprocess.TimeoutExpired:
            print(f"[Colab] Launch attempt {attempt} websocket timed out; restarting kernel & retrying ...", flush=True)
        _run_cmd([str(COLAB_BIN), "restart-kernel", "-s", session_name], timeout=45, check=False)
        time.sleep(3)
    raise RuntimeError("Failed to start detached remote GPU job after 4 attempts.")


def make_remote_job_script(
    *,
    total_updates: int,
    steps_per_update: int,
    num_envs: int,
    eval_every: int,
    dev_per_char: int,
    blind_per_char: int,
    coop_blind_limit: int,
    d_model: int,
    has_resume: bool = False,
) -> str:
    resume_expr = "'/content/resume_ckpt.pt'" if has_resume else "None"
    return f"""import json, os, shutil, subprocess, sys, tarfile, traceback
from pathlib import Path

STATUS_FILE = Path("/content/job.status")
STATUS_FILE.write_text("RUNNING\\n", encoding="utf-8")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

try:
    import torch

    ram_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
    eff_envs = {num_envs} if ram_gib >= 20.0 else min({num_envs}, 5)
    print("=== [1/5] Bootstrapping Colab GPU & .NET 10 Headless SpireHost ===", flush=True)
    print("PyTorch:", torch.__version__, "CUDA:", torch.cuda.is_available(), "RAM GiB:", round(ram_gib, 1), "EffectiveEnvs:", eff_envs, flush=True)
    if torch.cuda.is_available():
        cap = torch.cuda.get_device_capability(0)
        print(
            "GPU:", torch.cuda.get_device_name(0),
            "VRAM GiB:", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "ComputeCapability:", cap,
            flush=True,
        )
    print("CPU cores:", os.cpu_count(), flush=True)

    work = Path("/content/eera_work")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    with tarfile.open("/content/spire_host_linux.tar.gz", "r:gz") as tf:
        tf.extractall("/content")
    with tarfile.open("/content/eera_code_bundle.tar.gz", "r:gz") as tf:
        tf.extractall(work)

    # Use .NET 10.0 runtime (fixes .NET 9 cgroup.cpp /memory.max buffer bug in Colab containers)
    # paired with official NuGet Lib.Harmony 2.4.3 (net10.0 CoreCLR support).
    import urllib.request, zipfile
    nupkg = Path("/content/harmony243.nupkg")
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
    print(".NET 10 ready:", subprocess.check_output([str(dotnet_bin), "--list-runtimes"], text=True).strip(), flush=True)

    os.environ.pop("LD_PRELOAD", None)
    os.environ["DOTNET_ROLL_FORWARD"] = "Major"
    os.environ["SPIREHOST_ROOT"] = "/content/spire_host_linux"
    os.environ["SPIREHOST_VOCAB_DIR"] = "/content/spire_host_linux/release/vocab"
    os.environ["DOTNET9_BIN"] = str(dotnet_bin)
    sys.path.insert(0, str(work))
    sys.path.insert(0, str(work / "training_project" / "spirenet" / "py"))

    from eera_spire.builder_host import character_ids, default_host_reset_flags, make_host_process
    from eera_spire.effect_catalog import get_default_eera_catalog
    from eera_spire.eval_panels import (
        evaluate_jobs_on_hosts,
        load_eera_checkpoint,
        load_official_1p_a10_jobs,
        load_official_coop_a10_jobs,
    )
    from eera_spire.model import EERAModelConfig, EERANetwork
    from eera_spire.trainer import TrainConfig, train_eera

    cat = get_default_eera_catalog()
    with make_host_process(host_dir="/content/spire_host_linux", dotnet_bin=str(dotnet_bin), name="sanity") as _h:
        _f0 = _h.reset(seed=42, characters=character_ids(("FOOL",), cat), ascension=10, flags=default_host_reset_flags())
        print("Colab SpireHost sanity boot OK! step=0 n_actions=", _f0.n_actions, flush=True)

    run_dir = Path("/content/eera_runs/eera_v53_unified_a10")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    print("=== [2/5] Evaluating Step-0 Untrained Baseline on Official A10 Blind Panels ===", flush=True)
    blind_jobs = load_official_1p_a10_jobs(
        split="blind1000",
        limit_per_character={blind_per_char},
        panels_dir=work / "training_project" / "spirenet" / "eval" / "panels",
    )
    if {coop_blind_limit} > 0:
        blind_jobs.extend(
            load_official_coop_a10_jobs(
                split="test",
                limit={coop_blind_limit},
                coop_splits_path=work / "training_project" / "configs" / "coop_234p_a10_splits.json",
                panels_dir=work / "training_project" / "spirenet" / "eval" / "panels",
            )
        )

    torch.manual_seed(20261216)
    init_net = EERANetwork(EERAModelConfig(d_model={d_model}, num_identities=cat.num_identities)).to(dev)
    base_rep = evaluate_jobs_on_hosts(
        init_net,
        blind_jobs,
        device=dev,
        num_envs=min(eff_envs, 8),
        temperature=0.0,
        max_decisions_per_seat=1200,
        host_dir="/content/spire_host_linux",
        dotnet_bin=str(dotnet_bin),
        catalog=cat,
    )
    (run_dir / "eval").mkdir(parents=True, exist_ok=True)
    (run_dir / "eval" / "step0_baseline_a10_blind.json").write_text(json.dumps(base_rep, indent=2), encoding="utf-8")
    print(
        f"[Step-0 Baseline A10 Blind] episodes={{base_rep['total']}} wins={{base_rep['wins']}} "
        f"win_rate={{base_rep['win_rate']*100:.2f}}% mean_floor={{base_rep['mean_floor']:.2f}} "
        f"max_floor={{base_rep['max_floor']}} mean_combats={{base_rep['mean_combats_won']:.2f}} "
        f"mean_elites={{base_rep['mean_elites_won']:.2f}} mean_bosses={{base_rep['mean_bosses_won']:.3f}}",
        flush=True,
    )
    del init_net
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("=== [3/5] Training Unified 6-Character & 1-4P EERA V5.3 Model on Real SpireHost ===", flush=True)
    os.chdir(work)
    tcfg = TrainConfig(
        run_dir=str(run_dir),
        num_envs=eff_envs,
        total_updates={total_updates},
        steps_per_update={steps_per_update},
        ppo_epochs=3,
        minibatch_size=64,
        lr=2.5e-4,
        min_lr=5.0e-5,
        coop_prob=0.40,
        eval_every={eval_every},
        eval_dev_per_char={dev_per_char},
        eval_coop_limit=18,
        d_model={d_model},
        device=dev,
        host_dir="/content/spire_host_linux",
        dotnet_bin=str(dotnet_bin),
        resume={resume_expr},
    )
    train_summary = train_eera(tcfg)
    best_ckpt = Path(train_summary["best_checkpoint"])

    with tarfile.open("/content/eera_results_partial.tar.gz.tmp", "w:gz") as p_tf:
        p_tf.add(run_dir / "metrics.jsonl", arcname="metrics.jsonl")
        p_tf.add(run_dir / "eval", arcname="eval")
        p_tf.add(best_ckpt, arcname="checkpoints/best_dev_a10.pt")
    os.replace("/content/eera_results_partial.tar.gz.tmp", "/content/eera_results_partial.tar.gz")

    print("=== [4/5] Evaluating Best Trained EMA Checkpoint on Official A10 Blind Panels ===", flush=True)
    best_net = load_eera_checkpoint(best_ckpt, device=dev, use_ema=True)
    blind_rep = evaluate_jobs_on_hosts(
        best_net,
        blind_jobs,
        device=dev,
        num_envs=min(eff_envs, 8),
        temperature=0.0,
        max_decisions_per_seat=1500,
        host_dir="/content/spire_host_linux",
        dotnet_bin=str(dotnet_bin),
        catalog=cat,
    )
    (run_dir / "eval" / "trained_best_a10_blind.json").write_text(json.dumps(blind_rep, indent=2), encoding="utf-8")
    print(
        f"[Trained EMA A10 Blind] episodes={{blind_rep['total']}} wins={{blind_rep['wins']}} "
        f"win_rate={{blind_rep['win_rate']*100:.2f}}% mean_floor={{blind_rep['mean_floor']:.2f}} "
        f"max_floor={{blind_rep['max_floor']}} mean_combats={{blind_rep['mean_combats_won']:.2f}} "
        f"mean_elites={{blind_rep['mean_elites_won']:.2f}} mean_bosses={{blind_rep['mean_bosses_won']:.3f}}",
        flush=True,
    )
    for pname, ps in blind_rep["panels"].items():
        bs = base_rep["panels"].get(pname, {{}})
        b_fl = bs.get("mean_floor", 0.0)
        b_wr = bs.get("win_rate", 0.0) * 100.0
        print(
            f"  {{pname:<28}} | win: {{b_wr:5.2f}}% -> {{ps['win_rate']*100:5.2f}}% "
            f"| floor: {{b_fl:5.2f}} -> {{ps['mean_floor']:5.2f}} (max {{ps['max_floor']:2d}}) "
            f"| combats: {{bs.get('mean_combats_won',0):.2f}} -> {{ps['mean_combats_won']:.2f}} "
            f"| bosses: {{bs.get('mean_bosses_won',0):.2f}} -> {{ps['mean_bosses_won']:.2f}}",
            flush=True,
        )

    print("=== [5/5] Packaging Results Archive ===", flush=True)
    with tarfile.open("/content/eera_results.tar.gz.tmp", "w:gz") as out_tf:
        out_tf.add(run_dir / "metrics.jsonl", arcname="metrics.jsonl")
        out_tf.add(run_dir / "eval", arcname="eval")
        out_tf.add(best_ckpt, arcname="checkpoints/best_dev_a10.pt")
    os.replace("/content/eera_results.tar.gz.tmp", "/content/eera_results.tar.gz")
    print("Packaged /content/eera_results.tar.gz:", round(Path("/content/eera_results.tar.gz").stat().st_size / (1024*1024), 2), "MiB", flush=True)
    STATUS_FILE.write_text("DONE\\n", encoding="utf-8")
except Exception:
    traceback.print_exc()
    STATUS_FILE.write_text("FAILED\\n", encoding="utf-8")
    sys.exit(1)
"""


def run_colab_pipeline(
    *,
    session_name: str = "eera-v53-a10",
    total_updates: int = 60,
    steps_per_update: int = 1024,
    num_envs: int = 8,
    eval_every: int = 20,
    dev_per_char: int = 15,
    blind_per_char: int = 30,
    coop_blind_limit: int = 36,
    d_model: int = 384,
    attach_only: bool = False,
    resume_ckpt: Path | None = None,
    local_out_dir: Path = REPO_ROOT / "training_project" / "runs" / "eera_v53_unified_a10",
) -> None:
    if not DEFAULT_HOST_TAR.is_file():
        raise FileNotFoundError(f"Missing {DEFAULT_HOST_TAR}")
    if resume_ckpt is not None and not resume_ckpt.is_file():
        raise FileNotFoundError(f"Missing resume checkpoint: {resume_ckpt}")

    with tempfile.TemporaryDirectory(prefix="eera_colab_") as tmpd:
        tmp_dir = Path(tmpd)
        t_start = time.time()
        gpu_label = ensure_colab_gpu(session_name, attach_only=attach_only)
        job_finished = False

        heartbeat_py = tmp_dir / "heartbeat.py"
        heartbeat_py.write_text("_ = 1 + 1\n", encoding="utf-8")

        try:
            if not attach_only:
                code_tar = build_code_bundle(tmp_dir / "eera_code_bundle.tar.gz")
                remote_job_py = tmp_dir / "remote_job.py"
                remote_job_py.write_text(
                    make_remote_job_script(
                        total_updates=total_updates,
                        steps_per_update=steps_per_update,
                        num_envs=num_envs,
                        eval_every=eval_every,
                        dev_per_char=dev_per_char,
                        blind_per_char=blind_per_char,
                        coop_blind_limit=coop_blind_limit,
                        d_model=d_model,
                        has_resume=resume_ckpt is not None,
                    ),
                    encoding="utf-8",
                )
                launcher_py = tmp_dir / "launcher.py"
                launcher_py.write_text(
                    "import subprocess, sys\n"
                    "from pathlib import Path\n"
                    "Path('/content/job.status').write_text('STARTING\\n')\n"
                    "logf = open('/content/job.log', 'w', encoding='utf-8')\n"
                    "p = subprocess.Popen([sys.executable, '-u', '/content/remote_job.py'], stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)\n"
                    "print(f'LAUNCHED_PID={p.pid}', flush=True)\n",
                    encoding="utf-8",
                )
                print(f"[Colab] Built code bundle: {code_tar} ({code_tar.stat().st_size / 1024:.1f} KiB)", flush=True)
                print("[Colab] Uploading spire_host_linux.tar.gz, eera_code_bundle.tar.gz, and remote_job.py ...", flush=True)
                _run_cmd(
                    [str(COLAB_BIN), "upload", "-s", session_name, str(DEFAULT_HOST_TAR), "/content/spire_host_linux.tar.gz"],
                    timeout=180,
                )
                _run_cmd(
                    [str(COLAB_BIN), "upload", "-s", session_name, str(code_tar), "/content/eera_code_bundle.tar.gz"],
                    timeout=120,
                )
                if resume_ckpt is not None:
                    print(f"[Colab] Uploading resume checkpoint {resume_ckpt} ...", flush=True)
                    _run_cmd(
                        [str(COLAB_BIN), "upload", "-s", session_name, str(resume_ckpt), "/content/resume_ckpt.pt"],
                        timeout=300,
                    )
                _run_cmd(
                    [str(COLAB_BIN), "upload", "-s", session_name, str(remote_job_py), "/content/remote_job.py"],
                    timeout=60,
                )
                launch_detached_remote_job(session_name, launcher_py)
            else:
                print(f"[Colab] Re-attaching to running detached job on {session_name!r} ...", flush=True)

            # Monitor /content/job.log and /content/job.status via stateless HTTPS Contents API,
            # while sending a lightweight Jupyter kernel heartbeat every ~45s so Colab never idle-reclaims the VM.
            printed_chars = 0
            poll_idx = 0
            synced_partial = False
            local_log = tmp_dir / "job.log"
            local_status = tmp_dir / "job.status"
            partial_tar = tmp_dir / "eera_results_partial.tar.gz"

            while True:
                poll_idx += 1
                dl_log = _run_cmd(
                    [str(COLAB_BIN), "download", "-s", session_name, "/content/job.log", str(local_log)],
                    timeout=60,
                    check=False,
                )
                if dl_log.returncode == 0 and local_log.is_file():
                    txt = local_log.read_text(encoding="utf-8", errors="replace")
                    if len(txt) > printed_chars:
                        print(txt[printed_chars:], end="", flush=True)
                        printed_chars = len(txt)
                    local_out_dir.mkdir(parents=True, exist_ok=True)
                    (local_out_dir / "colab_train.log").write_text(txt, encoding="utf-8")

                if not synced_partial and printed_chars > 0 and "=== [4/5]" in (local_log.read_text(encoding="utf-8", errors="replace") if local_log.is_file() else ""):
                    dl_part = _run_cmd(
                        [str(COLAB_BIN), "download", "-s", session_name, "/content/eera_results_partial.tar.gz", str(partial_tar)],
                        timeout=240,
                        check=False,
                    )
                    if dl_part.returncode == 0 and partial_tar.is_file():
                        local_out_dir.mkdir(parents=True, exist_ok=True)
                        with tarfile.open(partial_tar, "r:gz") as ptf:
                            ptf.extractall(local_out_dir)
                        synced_partial = True

                dl_st = _run_cmd(
                    [str(COLAB_BIN), "download", "-s", session_name, "/content/job.status", str(local_status)],
                    timeout=45,
                    check=False,
                )
                if dl_st.returncode == 0 and local_status.is_file():
                    st = local_status.read_text(encoding="utf-8", errors="replace").strip()
                    if st == "DONE":
                        job_finished = True
                        break
                    if st == "FAILED":
                        job_finished = True
                        raise RuntimeError("Remote Colab GPU job reported FAILED; see log output above.")

                if poll_idx % 3 == 0:
                    try:
                        _run_cmd(
                            [str(COLAB_BIN), "exec", "-s", session_name, "--timeout", "15", "-f", str(heartbeat_py)],
                            timeout=25,
                            check=False,
                        )
                    except subprocess.TimeoutExpired:
                        pass

                time.sleep(15)

            local_out_dir.mkdir(parents=True, exist_ok=True)
            results_tar = tmp_dir / "eera_results.tar.gz"
            print(f"\n[Colab] Downloading /content/eera_results.tar.gz -> {local_out_dir} ...", flush=True)
            _run_cmd(
                [str(COLAB_BIN), "download", "-s", session_name, "/content/eera_results.tar.gz", str(results_tar)],
                timeout=300,
            )
            with tarfile.open(results_tar, "r:gz") as rtf:
                rtf.extractall(local_out_dir)
            if local_log.is_file():
                (local_out_dir / "colab_train.log").write_text(
                    local_log.read_text(encoding="utf-8", errors="replace"),
                    encoding="utf-8",
                )
            print(
                f"[Colab] Completed full GPU training + A10 evaluation ({gpu_label}) in "
                f"{(time.time() - t_start)/60.0:.1f} min! Artifacts saved to {local_out_dir}",
                flush=True,
            )
        finally:
            if job_finished:
                print(f"[Colab] Stopping session {session_name!r} so zero compute units leak ...", flush=True)
                stop_res = _run_cmd([str(COLAB_BIN), "stop", "-s", session_name], timeout=90, check=False)
                print(stop_res.stdout.strip() or stop_res.stderr.strip(), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Provision Colab GPU, train unified EERA V5.3, evaluate A10, and stop VM.")
    ap.add_argument("--session", type=str, default="eera-v53-a10")
    ap.add_argument("--total-updates", type=int, default=60)
    ap.add_argument("--steps-per-update", type=int, default=1024)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--dev-per-char", type=int, default=15)
    ap.add_argument("--blind-per-char", type=int, default=30)
    ap.add_argument("--coop-blind-limit", type=int, default=36)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--attach-only", action="store_true", help="Re-attach to an in-progress detached Colab job")
    ap.add_argument("--resume", type=str, default=None, help="Optional local .pt checkpoint to upload and resume from")
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(REPO_ROOT / "training_project" / "runs" / "eera_v53_unified_a10"),
    )
    args = ap.parse_args()

    run_colab_pipeline(
        session_name=args.session,
        total_updates=args.total_updates,
        steps_per_update=args.steps_per_update,
        num_envs=args.num_envs,
        eval_every=args.eval_every,
        dev_per_char=args.dev_per_char,
        blind_per_char=args.blind_per_char,
        coop_blind_limit=args.coop_blind_limit,
        d_model=args.d_model,
        attach_only=args.attach_only,
        resume_ckpt=Path(args.resume) if args.resume else None,
        local_out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
