"""Permanent CPU-only fp32 cross-PyTorch & localization parity gate for SpireAdvisor.

Guards against silent policy divergence between training/reference PyTorch environments
(e.g. WSL torch 2.15) and the Mod's Windows/Mac inference PyTorch environment (e.g. torch 2.11),
and guards against silent missing ``fair-localization-eng.json`` in ``macro_obs_v1``.

Pass bar (strict fp32 CPU, split into in-combat / out-of-combat / event-first-page):
  - ``macro_obs_v1`` max abs diff <= 1e-3
  - Final legal action logit max abs diff <= 1e-3
  - 0 non-tie argmax flips (excluding near-ties where top1 - top2 < 0.05)
  - 0 frames with legal action logit max abs diff > 0.5
"""
from __future__ import annotations

import ctypes as C
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pytest
import torch

_TESTS_DIR = Path(__file__).resolve().parent
_SERVER_DIR = _TESTS_DIR.parent
_REPO_DIR = _SERVER_DIR.parent
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

import infer
from spire.macro_obs_v1 import build_event_opt_v2_table
from spire.proto import Frame, ResetCmd, encode_reset, parse_frame
from spire.schema import G, Kind
from spire.tactical_mech import load_localization_tables
from spire.tokenize import batch_to

CKPT_V292982 = Path(r"C:\Users\yl\cc\sts2\local_fool\PICK\nb3\t2_latest.pt")
CKPT_V271266 = Path(r"C:\Users\yl\cc\sts2\local_fool\dl\post_dense_latest.pt")
NATIVE_DLL = Path(r"L:\sts2-rust114\dist\v0.114.0-rc12b-calc6r6-ccperf\windows\fast_native_runtime.dll")
NATIVE_VOCAB_DIR = Path(r"L:\sts2-rust114\dist\v0.114.0-rc12b-calc6r6-ccperf\windows\vocab")
WSL_PYTHON = "/workspace/sts2/venv/bin/python"

MAX_DIFF_TOL = 1e-3
NEAR_TIE_GAP = 0.05

_REQ_DT = np.dtype([
    ("operation", "<i4"), ("_pad", "<i4"), ("handle", "<u8"),
    ("step_id", "<i4"), ("action_index", "<i4"), ("data", "<u8"), ("data_len", "<u8"),
])
_SUMMARY_DT = np.dtype([
    ("handle", "<u8"), ("status", "<i4"), ("step_id", "<i4"),
    ("decision_kind", "<u4"), ("sub_kind", "<u4"), ("acting_seat", "<i4"),
    ("n_actions", "<u4"), ("wire_result", "<i4"), ("outcome_reason", "<i4"),
    ("round", "<i4"), ("floor", "<i4"), ("player_hp", "<i4"), ("player_max_hp", "<i4"),
    ("player_block", "<i4"), ("total_enemy_hp", "<i4"), ("potions_used", "<i4"), ("gold", "<i4"),
])


class _FtBatchView(C.Structure):
    _fields_ = [
        ("summaries_ptr", C.c_void_p), ("n_summaries", C.c_size_t),
        ("obs_ptr", C.c_void_p), ("obs_len", C.c_size_t),
        ("offsets_ptr", C.c_void_p), ("status", C.c_int32),
        ("error_ptr", C.POINTER(C.c_uint8)), ("error_len", C.c_size_t),
    ]


class _NativeCaptureBatch:
    """Minimal self-contained ctypes wrapper around fast_native_runtime ABI v2 for CPU parity capture."""

    def __init__(self, library_path: Path, *, threads: int = 2, vocab_dir: Path | None = None) -> None:
        if vocab_dir is not None and vocab_dir.is_dir():
            os.environ["FAST_NATIVE_VOCAB_DIR"] = str(vocab_dir.resolve())
        os.environ.setdefault("FAST_NATIVE_ALLOC", "system")
        lib = C.CDLL(str(library_path.resolve()))
        lib.ft_abi_version_v2.argtypes = []
        lib.ft_abi_version_v2.restype = C.c_uint32
        lib.ft_create_v2.argtypes = [C.c_size_t, C.c_int32]
        lib.ft_create_v2.restype = C.c_void_p
        lib.ft_destroy_v2.argtypes = [C.c_void_p]
        lib.ft_destroy_v2.restype = None
        lib.ft_batch_run_v2.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(_FtBatchView)]
        lib.ft_batch_run_v2.restype = C.c_int32
        lib.ft_free_buf_v2.argtypes = [C.POINTER(C.c_uint8), C.c_size_t]
        lib.ft_free_buf_v2.restype = None
        assert int(lib.ft_abi_version_v2()) == 2
        ctx = lib.ft_create_v2(max(1, int(threads)), 0)
        assert ctx, "ft_create_v2 returned NULL"
        self.lib = lib
        self._ctx: int | None = int(ctx)
        self._view = _FtBatchView()

    def __enter__(self) -> "_NativeCaptureBatch":
        return self

    def __exit__(self, *exc: object) -> None:
        if self._ctx is not None:
            self.lib.ft_destroy_v2(self._ctx)
            self._ctx = None

    def _run(self, reqs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self._ctx is not None
        n = len(reqs)
        rc = int(self.lib.ft_batch_run_v2(self._ctx, int(reqs.ctypes.data), n, C.byref(self._view)))
        if rc != 0:
            msg = ""
            if int(self._view.error_len) > 0 and bool(self._view.error_ptr):
                msg = C.string_at(self._view.error_ptr, int(self._view.error_len)).decode("utf-8", "replace")
                self.lib.ft_free_buf_v2(self._view.error_ptr, self._view.error_len)
            raise RuntimeError(f"ft_batch_run_v2 failed rc={rc}: {msg}")
        summ = np.empty(n, dtype=_SUMMARY_DT)
        C.memmove(int(summ.ctypes.data), self._view.summaries_ptr, n * 72)
        offs = np.empty(n + 1, dtype=np.int64)
        C.memmove(int(offs.ctypes.data), self._view.offsets_ptr, (n + 1) * 8)
        alen = int(self._view.obs_len)
        arena = np.empty(alen, dtype=np.uint8) if alen > 0 else np.zeros(0, np.uint8)
        if alen > 0:
            C.memmove(int(arena.ctypes.data), self._view.obs_ptr, alen)
        return summ, offs, arena

    def reset_real(self, cmd: ResetCmd) -> tuple[int, Frame]:
        wire = encode_reset(cmd)
        buf = np.frombuffer(wire[4:] if len(wire) == 68 else wire, dtype=np.uint8).copy()
        reqs = np.zeros(1, dtype=_REQ_DT)
        reqs[0]["operation"] = 1  # FT_OP_RESET
        reqs[0]["data"] = int(buf.ctypes.data)
        reqs[0]["data_len"] = len(buf)
        summ, offs, arena = self._run(reqs)
        assert int(summ[0]["status"]) == 0, f"reset failed status={int(summ[0]['status'])}"
        return int(summ[0]["handle"]), parse_frame(bytes(arena[int(offs[0]) : int(offs[1])]))

    def step_real(self, handle: int, action: int, step_id: int) -> Frame | None:
        reqs = np.zeros(1, dtype=_REQ_DT)
        reqs[0]["operation"] = 3  # FT_OP_STEP
        reqs[0]["handle"] = int(handle)
        reqs[0]["step_id"] = int(step_id)
        reqs[0]["action_index"] = int(action)
        summ, offs, arena = self._run(reqs)
        if int(summ[0]["status"]) != 0 or int(offs[1]) <= int(offs[0]):
            return None
        fr = parse_frame(bytes(arena[int(offs[0]) : int(offs[1])]))
        return fr if fr.is_obs else None

    def release(self, handles: Iterable[int]) -> None:
        hs = [int(h) for h in handles if h]
        if not hs or self._ctx is None:
            return
        reqs = np.zeros(len(hs), dtype=_REQ_DT)
        reqs["operation"] = 5  # FT_OP_RELEASE
        reqs["handle"] = hs
        self._run(reqs)


def _to_wsl_path(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:]}"
    return s


def _require_wsl_python() -> None:
    if shutil.which("wsl") is None:
        pytest.skip("WSL not available for cross-torch comparison")
    probe = subprocess.run(
        ["wsl", "-e", "test", "-x", WSL_PYTHON],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"WSL reference Python not found: {WSL_PYTHON}")


def _collect_diverse_frames_cpu(
    ckpt: Path,
    char_name: str,
    seeds: tuple[int, ...],
    *,
    min_combat: int = 16,
    min_event_fp: int = 4,
    max_steps_per_seed: int = 140,
) -> tuple[infer.LoadedModel, list[dict[str, Any]]]:
    """Capture real frames covering in-combat, out-of-combat, and Event first-page on CPU fp32."""
    if not ckpt.is_file():
        pytest.skip(f"checkpoint not found: {ckpt}")
    if not NATIVE_DLL.is_file():
        pytest.skip(f"native runtime dll not found: {NATIVE_DLL}")

    m = infer.load_model(ckpt, device=torch.device("cpu"))
    cid = int(m.vocab["character"].index[char_name])
    rf = int(m.reset_flags)
    ep_entries = m.vocab["event_page"].entries

    recs: list[dict[str, Any]] = []
    n_combat = 0
    n_event_fp = 0

    with _NativeCaptureBatch(NATIVE_DLL, threads=2, vocab_dir=NATIVE_VOCAB_DIR) as batch:
        for seed in seeds:
            if n_combat >= min_combat and n_event_fp >= min_event_fp:
                break
            h, fr = batch.reset_real(ResetCmd((cid,), 10, seed, flags=rf, max_decisions=30000))
            pl = m.make_trackers()
            seen_ev_rooms: set[tuple[int, ...]] = set()
            try:
                for _ in range(max_steps_per_seed):
                    if not fr.is_obs or fr.n_actions <= 0:
                        break
                    acts, _lgs, _pws, _g, samps = m.forward_batch_with_trunk(
                        [fr], [pl], want_g=False, use_bf16=False, mutate_states=True, return_samples=True
                    )
                    act = int(acts[0])
                    gv = fr.gvals
                    kind = int(gv[G.KIND])
                    in_combat = int(gv[G.IN_COMBAT]) != 0
                    ep_id = int(gv[G.EVENT_PAGE_KEY])
                    ep_name = ep_entries[ep_id] if 0 <= ep_id < len(ep_entries) else ""
                    room_sig = (
                        int(gv[G.ACT_INDEX]),
                        int(gv[G.TOTAL_FLOOR]),
                        int(gv[G.CUR_ROW]),
                        int(gv[G.CUR_COL]),
                        int(gv[G.ROOM_TYPE]),
                    )
                    is_ev_fp = False
                    if kind == int(Kind.EVENT) and not in_combat:
                        if (".INITIAL." in ep_name) or (room_sig not in seen_ev_rooms):
                            is_ev_fp = True
                        seen_ev_rooms.add(room_sig)

                    keep = is_ev_fp or (not in_combat and len(recs) < 40) or (in_combat and n_combat < min_combat)
                    if keep:
                        recs.append({
                            "seed": seed,
                            "step_id": int(fr.step_id),
                            "floor": int(gv[G.TOTAL_FLOOR]),
                            "kind": kind,
                            "in_combat": in_combat,
                            "event_page": ep_name,
                            "is_event_first_page": is_ev_fp,
                            "n_actions": int(fr.n_actions),
                            "payload": bytes(fr.payload),
                            "history": samps[0].history.copy(),
                        })
                        if in_combat:
                            n_combat += 1
                        if is_ev_fp:
                            n_event_fp += 1

                    if pl.history is not None:
                        pl.history.record(fr, samps[0], act)
                    if pl.cycle is not None:
                        pl.cycle.record(fr, act)
                    nxt = batch.step_real(h, act, int(fr.step_id))
                    if nxt is None:
                        break
                    fr = nxt
                    if n_combat >= min_combat and n_event_fp >= min_event_fp:
                        break
            finally:
                batch.release([h])

    assert n_combat >= min_combat, f"expected >= {min_combat} combat frames, got {n_combat}"
    assert n_event_fp >= min_event_fp, f"expected >= {min_event_fp} event-first-page frames, got {n_event_fp}"
    return m, recs


def _eval_fp32_cpu_with_mo1(m: infer.LoadedModel, recs: list[dict[str, Any]]) -> dict[str, Any]:
    """Run strict fp32 CPU forward capturing exact macro_obs_v1 outputs and final legal logits."""
    net = m.net
    tok = m.tok
    frames = [parse_frame(r["payload"]) for r in recs]
    enc = tok.encode_batch(frames, sort=False)
    for j, r in enumerate(recs):
        enc.history[j] = r["history"]
    batch = tok.collate_encoded(enc, 0, len(recs))

    cap: list[Any] = [None]
    h_mo1 = (
        net.macro_obs_v1.register_forward_hook(lambda _mod, _inp, out: cap.__setitem__(0, out))
        if net.macro_obs_v1 is not None
        else None
    )
    m.raw_score_box[0] = None
    try:
        with torch.inference_mode():
            out = net(batch_to(batch, torch.device("cpu"), non_blocking=False))
    finally:
        if h_mo1 is not None:
            h_mo1.remove()
        m.raw_score_box[0] = None

    lg_np = out["logits"].detach().float().numpy()
    logits = [np.ascontiguousarray(lg_np[j, : int(r["n_actions"])], dtype=np.float32) for j, r in enumerate(recs)]
    ent_d, gp, gpo = cap[0]
    ent_np = ent_d.detach().float().numpy()
    r0s = enc.row0.tolist()
    ent_per_frame = [ent_np[r0s[j] : r0s[j + 1]].copy() for j in range(len(recs))]
    return {
        "torch_version": torch.__version__,
        "logits": logits,
        "mo1_ent": ent_per_frame,
        "mo1_g_pre": gp.detach().float().numpy(),
        "mo1_g_post": gpo.detach().float().numpy(),
    }


def _eval_wsl_fp32_cpu_with_mo1(ckpt: Path, recs: list[dict[str, Any]]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        in_pkl = Path(td) / "recs.pkl"
        out_pkl = Path(td) / "out.pkl"
        with in_pkl.open("wb") as f:
            pickle.dump(recs, f)
        wsl_code = f"""
import os, pickle, sys, numpy as np, torch
os.environ['CUDA_VISIBLE_DEVICES'] = ''
torch.set_num_threads(2)
sys.path.insert(0, {_to_wsl_path(_SERVER_DIR)!r})
from pathlib import Path
import infer
from spire.proto import parse_frame
from spire.tokenize import batch_to

with open({_to_wsl_path(in_pkl)!r}, 'rb') as f:
    recs = pickle.load(f)
m = infer.load_model(Path({_to_wsl_path(ckpt)!r}), device=torch.device('cpu'))
net, tok = m.net, m.tok
frames = [parse_frame(r['payload']) for r in recs]
enc = tok.encode_batch(frames, sort=False)
for j, r in enumerate(recs):
    enc.history[j] = r['history']
batch = tok.collate_encoded(enc, 0, len(recs))
cap = [None]
h = net.macro_obs_v1.register_forward_hook(lambda _m, _i, o: cap.__setitem__(0, o))
m.raw_score_box[0] = None
try:
    with torch.inference_mode():
        out = net(batch_to(batch, torch.device('cpu'), non_blocking=False))
finally:
    h.remove()
    m.raw_score_box[0] = None
lg_np = out['logits'].detach().float().numpy()
logits = [np.ascontiguousarray(lg_np[j, :int(r['n_actions'])], dtype=np.float32) for j, r in enumerate(recs)]
ent_d, gp, gpo = cap[0]
ent_np = ent_d.detach().float().numpy()
r0s = enc.row0.tolist()
ent_per_frame = [ent_np[r0s[j]:r0s[j+1]].copy() for j in range(len(recs))]
with open({_to_wsl_path(out_pkl)!r}, 'wb') as f:
    pickle.dump({{
        'torch_version': torch.__version__,
        'logits': logits,
        'mo1_ent': ent_per_frame,
        'mo1_g_pre': gp.detach().float().numpy(),
        'mo1_g_post': gpo.detach().float().numpy(),
    }}, f)
"""
        proc = subprocess.run(
            ["wsl", "-e", "env", "CUDA_VISIBLE_DEVICES=", "OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", WSL_PYTHON, "-c", wsl_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"WSL fp32 CPU eval failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        with out_pkl.open("rb") as f:
            return pickle.load(f)


def _assert_bucket_parity(
    recs: list[dict[str, Any]], win: dict[str, Any], ref: dict[str, Any], *, label: str
) -> None:
    buckets = {
        "in_combat": [i for i, r in enumerate(recs) if r["in_combat"]],
        "out_of_combat": [i for i, r in enumerate(recs) if not r["in_combat"]],
        "event_first_page": [i for i, r in enumerate(recs) if r["is_event_first_page"]],
    }
    for bname, idxs in buckets.items():
        assert idxs, f"{label}: empty bucket {bname}"
        max_mo1 = 0.0
        max_lg = 0.0
        non_tie_flips = 0
        gt_05 = 0
        for i in idxs:
            # 1) macro_obs_v1 exact elementwise max abs diff (ent_delta, g_pre_delta, g_post_delta)
            d_ent = float(np.max(np.abs(win["mo1_ent"][i] - ref["mo1_ent"][i]))) if win["mo1_ent"][i].size else 0.0
            d_gp = float(np.max(np.abs(win["mo1_g_pre"][i] - ref["mo1_g_pre"][i])))
            d_gpo = float(np.max(np.abs(win["mo1_g_post"][i] - ref["mo1_g_post"][i])))
            max_mo1 = max(max_mo1, d_ent, d_gp, d_gpo)

            # 2) Final legal action logits
            lw = win["logits"][i]
            lr = ref["logits"][i]
            fin_w, fin_r = np.isfinite(lw), np.isfinite(lr)
            assert np.array_equal(fin_w, fin_r), f"{label}/{bname}[{i}]: legal mask mismatch"
            d_lg = float(np.max(np.abs(lw[fin_w] - lr[fin_r]))) if fin_w.any() else 0.0
            max_lg = max(max_lg, d_lg)
            if d_lg > 0.5:
                gt_05 += 1
            aw = int(np.argmax(np.where(fin_w, lw, -np.inf)))
            ar = int(np.argmax(np.where(fin_r, lr, -np.inf)))
            if aw != ar:
                ref_sorted = np.sort(lr[fin_r])[::-1]
                gap = float(ref_sorted[0] - ref_sorted[1]) if len(ref_sorted) >= 2 else float("inf")
                if gap >= NEAR_TIE_GAP:
                    non_tie_flips += 1

        assert max_mo1 <= MAX_DIFF_TOL, (
            f"{label}/{bname}: macro_obs_v1 max abs diff {max_mo1:.4e} > {MAX_DIFF_TOL} "
            f"(win={win['torch_version']} vs ref={ref['torch_version']})"
        )
        assert max_lg <= MAX_DIFF_TOL, (
            f"{label}/{bname}: legal logit max abs diff {max_lg:.4e} > {MAX_DIFF_TOL} "
            f"(win={win['torch_version']} vs ref={ref['torch_version']})"
        )
        assert non_tie_flips == 0, f"{label}/{bname}: {non_tie_flips} non-tie argmax flips"
        assert gt_05 == 0, f"{label}/{bname}: {gt_05} frames with legal logit diff > 0.5"


def test_localization_loaded_by_infer_and_matches_trained_weights() -> None:
    """Verify bundled fair-localization-eng.json populates macro_obs_v1.event_opt_v2_tbl (not empty {})
    and matches the localization-only columns learned in v292982."""
    if not CKPT_V292982.is_file():
        pytest.skip(f"checkpoint not found: {CKPT_V292982}")
    loc_path = _REPO_DIR / "vocab" / "fair-localization-eng.json"
    assert loc_path.is_file(), f"bundled localization missing: {loc_path}"

    m = infer.load_model(CKPT_V292982, device=torch.device("cpu"))
    assert m.net.macro_obs_v1 is not None
    n_rows = int(m.net.macro_obs_v1.n_ev_opt_rows)
    tbl_loaded = m.net.macro_obs_v1.event_opt_v2_tbl.detach().cpu()
    tbl_expected = build_event_opt_v2_table(n_rows, m.vocab, loc_tables=load_localization_tables(loc_path))
    tbl_empty = build_event_opt_v2_table(n_rows, m.vocab, loc_tables={})

    # Must match bundled localization bit-for-bit (never silently empty {})
    assert torch.equal(tbl_loaded, tbl_expected), "macro_obs_v1.event_opt_v2_tbl did not load bundled fair-localization-eng.json"
    loc_only_cols = [c for c in range(tbl_expected.shape[1]) if tbl_empty[:, c].abs().max() == 0 and tbl_expected[:, c].abs().max() > 0]
    assert len(loc_only_cols) >= 8, f"unexpected loc_only_cols={loc_only_cols}"
    assert int((tbl_loaded[:, loc_only_cols].abs().max(1).values > 0).sum()) >= 50

    # Zero-init option_out.weight on loc_only_cols (slice 38..66) confirms checkpoint trained WITH localization
    w_ev = m.net.macro_obs_v1.option_out.weight.detach().cpu()[:, 38:66]
    loc_only_rms = float(w_ev[:, loc_only_cols].pow(2).mean().sqrt())
    assert loc_only_rms > 1e-3, f"expected trained weights on loc-only event cols, got rms={loc_only_rms:.6f}"


def test_fp32_cross_torch_env_parity_fool_v292982_calc6r6() -> None:
    """Permanent fp32 CPU parity gate (Windows Mod torch vs WSL reference torch) on Fool v292982 (calc6r6)."""
    _require_wsl_python()
    m, recs = _collect_diverse_frames_cpu(
        CKPT_V292982, "FOOL", seeds=(794001, 794002, 794003), min_combat=16, min_event_fp=4
    )
    win = _eval_fp32_cpu_with_mo1(m, recs)
    ref = _eval_wsl_fp32_cpu_with_mo1(CKPT_V292982, recs)
    _assert_bucket_parity(recs, win, ref, label="fool_v292982_calc6r6")


def test_fp32_cross_torch_env_parity_fool_v271266_calc6r4() -> None:
    """Permanent fp32 CPU parity gate (Windows Mod torch vs WSL reference torch) on Fool v271266 (calc6r4)."""
    _require_wsl_python()
    m, recs = _collect_diverse_frames_cpu(
        CKPT_V271266, "FOOL", seeds=(794001, 794002, 794003), min_combat=16, min_event_fp=4
    )
    win = _eval_fp32_cpu_with_mo1(m, recs)
    ref = _eval_wsl_fp32_cpu_with_mo1(CKPT_V271266, recs)
    _assert_bucket_parity(recs, win, ref, label="fool_v271266_calc6r4")
