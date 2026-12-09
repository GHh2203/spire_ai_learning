"""Tests for Calc6r6 / Fool v292982 model loading, fp32 parity vs WSL T2 reference,
batched forward_batch_with_trunk + 384-d trunk feature `g`, and calc6r4 6-role backward compat."""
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
if str(_SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(_SERVER_DIR))

import infer
import spire.tokenize as tokenize_mod
from infer import (
    AdvisorEngine,
    LoadedModel,
    attach_score_hook,
    load_model,
    probe_character_from_ckpt_file,
)
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, ResetCmd, encode_reset, parse_frame
from spire.schema import G, Kind, RESET_FLAGS_CALC6R6_ALL, n_tables_for, reset_flags_for
from spire.tokenize import Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

CKPT_T2 = Path(r"C:\Users\yl\cc\sts2\local_fool\PICK\nb3\t2_latest.pt")
CALC6R4_WEIGHTS_DIR = Path(r"C:\Users\yl\cc\sts2\local_fool\REPLAY\weights")
NATIVE_DLL = Path(r"L:\sts2-rust114\dist\v0.114.0-rc12b-calc6r6-ccperf\windows\fast_native_runtime.dll")
NATIVE_VOCAB_DIR = Path(r"L:\sts2-rust114\dist\v0.114.0-rc12b-calc6r6-ccperf\windows\vocab")
WSL_T2_STAGE = "/workspace/sts2/integration/py-stage-v01140-fool-t2-pf2-m2-rc12b"
WSL_PYTHON = "/workspace/sts2/venv/bin/python"

EXPECTED_CALC6R6_RF = 268434203
EXPECTED_CALC6R4_RF = 134216475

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
    """Minimal self-contained ctypes wrapper around fast_native_runtime ABI v2 for test frame capture."""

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


@pytest.fixture(scope="module")
def t2_engine() -> AdvisorEngine:
    if not CKPT_T2.is_file():
        pytest.skip(f"Fool v292982 checkpoint not found: {CKPT_T2}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return AdvisorEngine(CKPT_T2, device=dev, weights="ema", rules_mode="ckpt", ux_guard=False)


@pytest.fixture(scope="module")
def calc6r6_real_sequence(t2_engine: AdvisorEngine) -> list[bytes]:
    """Collect a real multi-screen sequence of Calc6r6 frames (non-combat + combat)."""
    if not NATIVE_DLL.is_file():
        pytest.skip(f"native runtime dll not found: {NATIVE_DLL}")
    m = t2_engine.model
    fool_id = int(m.vocab["character"].index["FOOL"])
    rf = int(m.reset_flags)
    payloads: list[bytes] = []
    with _NativeCaptureBatch(NATIVE_DLL, threads=2, vocab_dir=NATIVE_VOCAB_DIR) as batch:
        h, fr = batch.reset_real(ResetCmd((fool_id,), 10, 776010, flags=rf, max_decisions=30000))
        pl = m.make_trackers()
        try:
            for _ in range(18):
                if not fr.is_obs or fr.n_actions <= 0:
                    break
                payloads.append(bytes(fr.payload))
                acts, _lgs, _pw, _g, samps = m.forward_batch_with_trunk(
                    [fr], [pl], want_g=False, use_bf16=False, mutate_states=True, return_samples=True
                )
                act = int(acts[0])
                if pl.history is not None:
                    pl.history.record(fr, samps[0], act)
                if pl.cycle is not None:
                    pl.cycle.record(fr, act)
                nxt = batch.step_real(h, act, int(fr.step_id))
                if nxt is None:
                    break
                fr = nxt
        finally:
            batch.release([h])
    assert len(payloads) >= 8, f"expected >= 8 real Calc6r6 frames, got {len(payloads)}"
    kinds = {Kind(int(parse_frame(b).gvals[G.KIND])).name for b in payloads}
    assert "COMBAT" in kinds, f"expected at least one COMBAT frame in sequence, got kinds={kinds}"
    return payloads


def test_schema_calc6r6_constants_and_windows_pure_python_fallback() -> None:
    assert int(RESET_FLAGS_CALC6R6_ALL) == (1 << 27)
    rf = reset_flags_for(
        True,
        calc=True,
        map_in_combat=True,
        known_draw_positions=True,
        structured_obs=True,
        public_inputs_v2=True,
        calc3=True,
        calc4=True,
        calc5=True,
        calc6=True,
        calc6r6=True,
    )
    assert int(rf) == EXPECTED_CALC6R6_RF
    assert n_tables_for(
        True, True, hidden=False, structured_obs=True, public_inputs_v2=True,
        calc5_inputs=True, calc6_inputs=True, calc6r6_inputs=True,
    ) == 34
    assert n_tables_for(
        True, True, hidden=False, structured_obs=True, public_inputs_v2=True,
        calc5_inputs=True, calc6_inputs=True, calc6r6_inputs=False,
    ) == 32
    # Pure-Python tokenizer path works smoothly without Linux _native.so on Windows
    if sys.platform == "win32":
        assert tokenize_mod._native is None


def test_t2_latest_loads_with_expected_reset_flags_and_metadata(t2_engine: AdvisorEngine) -> None:
    m = t2_engine.model
    assert int(m.reset_flags) == EXPECTED_CALC6R6_RF
    assert m.expected_n_tables == 34
    assert m.allowed_n_tables == (34,)
    assert m.effective_character == "FOOL"
    assert m.version == 292982
    assert probe_character_from_ckpt_file(CKPT_T2) == "FOOL"

    hello = t2_engine.hello()
    assert hello["ok"] is True
    assert hello["reset_flags"] == EXPECTED_CALC6R6_RF
    assert hello["model_character"] == "FOOL"
    tok_meta = hello["model"]["tokenizer"]
    assert tok_meta["calc6r6_inputs"] is True
    assert tok_meta["reset_flags"] == EXPECTED_CALC6R6_RF
    mc = hello["model"]["model_config"]
    for flag in (
        "calc6r6_inputs_v1",
        "draw_top_select_v1",
        "enchant_select_v1",
        "dominated_and_power_first_v1",
        "pile_forecast_v2",
        "macro_pubrun_fix_v1",
    ):
        assert mc[flag] is True, f"expected model_config.{flag} == True"


def test_t2_latest_infer_and_reset_flags_negotiation(
    t2_engine: AdvisorEngine, calc6r6_real_sequence: list[bytes]
) -> None:
    # Real 34-table Calc6r6 frames infer cleanly (act_score_out hook captures dts1_act_logit)
    for idx, payload in enumerate(calc6r6_real_sequence):
        resp = t2_engine.infer(
            req_id=idx + 1,
            game="calc6r6-single",
            frame_bytes=payload,
            prev_action=-1,
            reset_flags=EXPECTED_CALC6R6_RF,
            peek=True,
        )
        assert resp["ok"] is True
        assert resp["reset_flags"] == EXPECTED_CALC6R6_RF
        assert 0.0 <= resp["pwin"] <= 1.0
        assert len(resp["actions"]) == parse_frame(payload).n_actions
        assert np.isfinite(resp["value"])

    # 32-table Calc6r4 frame triggers clean reset_flags_mismatch negotiating 268434203
    m = t2_engine.model
    fool_id = int(m.vocab["character"].index["FOOL"])
    with _NativeCaptureBatch(NATIVE_DLL, threads=1, vocab_dir=NATIVE_VOCAB_DIR) as batch:
        h, fr32 = batch.reset_real(ResetCmd((fool_id,), 10, 776010, flags=EXPECTED_CALC6R4_RF, max_decisions=30000))
        try:
            assert int(fr32.header[8]) == 32
            mismatch = t2_engine.infer(
                req_id=999,
                game="calc6r6-mismatch",
                frame_bytes=bytes(fr32.payload),
                prev_action=-1,
                reset_flags=EXPECTED_CALC6R4_RF,
                peek=True,
            )
            assert mismatch["ok"] is False
            assert mismatch["error"] == "reset_flags_mismatch"
            assert mismatch["reset_flags"] == EXPECTED_CALC6R6_RF
        finally:
            batch.release([h])


def test_forward_batch_with_trunk_contract_and_zero_hook_leaks(
    t2_engine: AdvisorEngine, calc6r6_real_sequence: list[bytes]
) -> None:
    m = t2_engine.model
    frames = [parse_frame(b) for b in calc6r6_real_sequence[:8]]
    B = len(frames)

    # Empty batch contract
    a0, l0, p0, g0 = t2_engine.forward_batch_with_trunk([], want_g=True, use_bf16=False)
    assert a0 == [] and l0 == []
    assert p0.shape == (0,) and p0.dtype == np.float32
    assert g0 is not None and g0.shape == (0, 384) and g0.dtype == np.float32
    _, _, _, g0_none = t2_engine.forward_batch_with_trunk([], want_g=False, use_bf16=False)
    assert g0_none is None

    # Standard batched call with want_g=True and hook-leak check
    hooks_before = len(m.net.aux_head._forward_pre_hooks)
    acts, logits, pwin, trunk_g = t2_engine.forward_batch_with_trunk(
        frames, None, want_g=True, use_bf16=False, chunk_size=64
    )
    assert len(m.net.aux_head._forward_pre_hooks) == hooks_before
    assert m.raw_score_box[0] is None
    assert len(acts) == B and len(logits) == B
    assert pwin.shape == (B,) and pwin.dtype == np.float32
    assert np.all(np.isfinite(pwin)) and np.all((pwin >= 0.0) & (pwin <= 1.0))
    assert trunk_g is not None and trunk_g.shape == (B, 384) and trunk_g.dtype == np.float32
    assert np.all(np.isfinite(trunk_g))
    for i, fr in enumerate(frames):
        assert 0 <= acts[i] < fr.n_actions
        assert logits[i].shape == (fr.n_actions,) and logits[i].dtype == np.float32
        assert np.isfinite(logits[i][acts[i]])

    # want_g=False returns None
    acts_ng, logits_ng, pwin_ng, g_ng = t2_engine.forward_batch_with_trunk(
        frames, None, want_g=False, use_bf16=False
    )
    assert g_ng is None
    assert acts_ng == acts
    assert np.max(np.abs(pwin_ng - pwin)) < 1e-5

    # Chunking parity (chunk_size=3 vs chunk_size=64; allow ~2e-5 CUDA GEMM tiling jitter across B=3 vs B=8)
    acts_c, logits_c, pwin_c, g_c = t2_engine.forward_batch_with_trunk(
        frames, None, want_g=True, use_bf16=False, chunk_size=3
    )
    assert acts_c == acts
    assert np.max(np.abs(pwin_c - pwin)) < 1e-5
    assert g_c is not None and np.max(np.abs(g_c - trunk_g)) < 2e-5
    for lg1, lg2 in zip(logits, logits_c):
        fin = np.isfinite(lg1)
        assert np.array_equal(fin, np.isfinite(lg2))
        assert float(np.max(np.abs(lg1[fin] - lg2[fin]))) < 2e-5

    # State non-mutation default (mutate_states=False) vs explicit in-place (mutate_states=True)
    trackers = [m.make_trackers() for _ in frames[:3]]
    acts_ro, logits_ro, _pw_ro, g_ro = t2_engine.forward_batch_with_trunk(
        frames[:3], trackers, want_g=True, use_bf16=False, mutate_states=False
    )
    for st in trackers:
        if st.cycle is not None:
            assert st.cycle.observed is None, "mutate_states=False must not mutate CycleBan"
    acts_rw, logits_rw, _pw_rw, g_rw, samps_rw = t2_engine.forward_batch_with_trunk(
        frames[:3], trackers, want_g=True, use_bf16=False, mutate_states=True, return_samples=True
    )
    assert len(samps_rw) == 3
    for st in trackers:
        if st.cycle is not None:
            assert st.cycle.observed is not None, "mutate_states=True should observe CycleBan in-place"
    assert acts_ro == acts_rw
    assert g_ro is not None and g_rw is not None and float(np.max(np.abs(g_ro - g_rw))) < 1e-5

    # Hook cleanup on error path (bad frame raises without leaking aux_head pre-hook)
    with pytest.raises(ValueError):
        t2_engine.forward_batch_with_trunk(frames[:1], states=[], want_g=True, use_bf16=False)
    assert len(m.net.aux_head._forward_pre_hooks) == hooks_before


def test_forward_batch_with_trunk_use_compile_parity() -> None:
    """Verify optional use_compile=True matches eager logits and trunk g to < 1e-5 on a synthetic SpireNet."""
    vocab = Vocab(make_synthetic_vocab())
    catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
    tok = Tokenizer(vocab, TokenizerConfig(pool_children=True, public_history=False, cycle_ban=False))
    mc = ModelConfig(d_model=64, n_heads=4, n_layers=2, d_ff=128, d_id=16, d_static=16, d_cond=32)
    net = SpireNet(tok.layout, mc, catalog).eval().requires_grad_(False)
    raw_box = attach_score_hook(net)
    loaded = LoadedModel(
        ckpt_path=Path("synthetic.pt"),
        weights="ema",
        requested_rules_mode="mask",
        device=torch.device("cpu"),
        vocab=vocab,
        vocab_path=None,
        catalog=catalog,
        catalog_path=None,
        removal_path=None,
        removal=None,
        tok=tok,
        net=net,
        version=1,
        samples_seen=0,
        floors_scale=50.0,
        extra={},
        accepted_vocab_hashes=frozenset({vocab.hash}),
        raw_score_box=raw_box,
    )
    # Build two minimal OBS frames using test_server helper
    from tests.test_server import _pack_obs_frame  # type: ignore[import-not-found]

    f1 = parse_frame(_pack_obs_frame(vocab_hash=vocab.hash, catalog_hash=catalog.hash, episode_id=1, step_id=0))
    f2 = parse_frame(_pack_obs_frame(vocab_hash=vocab.hash, catalog_hash=catalog.hash, episode_id=1, step_id=1))
    a_e, l_e, p_e, g_e = loaded.forward_batch_with_trunk([f1, f2], want_g=True, use_bf16=False, use_compile=False)
    a_c, l_c, p_c, g_c = loaded.forward_batch_with_trunk(
        [f1, f2], want_g=True, use_bf16=False, use_compile=True, compile_backend="eager"
    )
    a_c_ng, l_c_ng, p_c_ng, g_c_ng = loaded.forward_batch_with_trunk(
        [f1, f2], want_g=False, use_bf16=False, use_compile=True, compile_backend="eager"
    )
    # Single shared compiled graph reused across want_g=True and want_g=False
    assert len(loaded._compiled_cache) == 1
    assert g_c_ng is None
    assert a_e == a_c == a_c_ng
    assert g_e is not None and g_c is not None and g_e.shape == (2, 64) and g_c.shape == (2, 64)
    assert float(np.max(np.abs(g_e - g_c))) < 1e-5
    assert float(np.max(np.abs(p_e - p_c))) < 1e-5
    assert np.array_equal(p_c, p_c_ng)
    for lg1, lg2, lg3 in zip(l_e, l_c, l_c_ng):
        assert float(np.max(np.abs(lg1 - lg2))) < 1e-5
        assert np.array_equal(lg2, lg3)


def test_t2_latest_fp32_logit_and_trunk_g_parity_vs_wsl_ref(
    t2_engine: AdvisorEngine, calc6r6_real_sequence: list[bytes]
) -> None:
    """Compare Windows Mod fp32 logits + 384-d trunk g against WSL T2 reference stage (< 1e-5)."""
    if shutil.which("wsl") is None:
        pytest.skip("WSL not available")
    probe = subprocess.run(
        ["wsl", "-e", "test", "-d", WSL_T2_STAGE],
        capture_output=True,
        check=False,
    )
    if probe.returncode != 0:
        pytest.skip(f"WSL T2 reference stage not found: {WSL_T2_STAGE}")

    m = t2_engine.model
    frames = [parse_frame(b) for b in calc6r6_real_sequence]
    dev_type = m.device.type  # "cuda" or "cpu"

    # 1) Windows Mod batched fp32 forward
    acts_b, lgs_b, pw_b, g_b = t2_engine.forward_batch_with_trunk(
        frames, None, want_g=True, use_bf16=False, chunk_size=64
    )
    assert g_b is not None and g_b.shape == (len(frames), 384) and np.all(np.isfinite(g_b))

    # 2) Windows Mod sequential CycleBan fp32 forward
    pl = m.make_trackers()
    acts_s: list[int] = []
    lgs_s: list[np.ndarray] = []
    pw_s_list: list[float] = []
    g_s_list: list[np.ndarray] = []
    for fr in frames:
        a1, l1, p1, g1, ss1 = t2_engine.forward_batch_with_trunk(
            [fr], [pl], want_g=True, use_bf16=False, mutate_states=True, return_samples=True
        )
        act = int(a1[0])
        if pl.history is not None:
            pl.history.record(fr, ss1[0], act)
        if pl.cycle is not None:
            pl.cycle.record(fr, act)
        acts_s.append(act)
        lgs_s.append(l1[0])
        pw_s_list.append(float(p1[0]))
        assert g1 is not None
        g_s_list.append(g1[0])
    pw_s = np.asarray(pw_s_list, dtype=np.float32)
    g_s = np.stack(g_s_list, axis=0)

    # 3) WSL T2 reference stage on the exact same frames & device type
    repo_root = _SERVER_DIR.parent
    with tempfile.TemporaryDirectory() as td:
        in_pkl = Path(td) / "frames.pkl"
        out_pkl = Path(td) / "ref.pkl"
        with in_pkl.open("wb") as f:
            pickle.dump(calc6r6_real_sequence, f)

        wsl_code = f"""
import os, pickle, sys, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, {WSL_T2_STAGE!r})
from spire.proto import parse_frame
from spire.vocab import Vocab, Catalog
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.model import SpireNet, ModelConfig
from spire.cycle import CycleBan
from spire.removal import load_rule

os.environ['SPIREHOST_LOCALIZATION'] = {_to_wsl_path(repo_root / 'vocab' / 'fair-localization-eng.json')!r}
ck = torch.load({_to_wsl_path(CKPT_T2)!r}, map_location='cpu', weights_only=True)
extra = ck['extra']
vocab = Vocab.load({_to_wsl_path(repo_root / 'vocab' / 'vocab.json')!r})
cat = Catalog.load({_to_wsl_path(repo_root / 'vocab' / 'catalog.json')!r}, vocab)
rem_path = {_to_wsl_path(repo_root / 'vocab' / 'removal-ratings.json')!r}
tok_d = dict(extra['tokenizer'])
tok_d['removal_ratings'] = rem_path
tok_cfg = TokenizerConfig(**tok_d)
tok = Tokenizer(vocab, tok_cfg)
net = SpireNet(tok.layout, ModelConfig(**extra['model_config']), cat)
net.load_state_dict(ck['ema'], strict=True)
dev = torch.device({dev_type!r} if ({dev_type!r} != 'cuda' or torch.cuda.is_available()) else 'cpu')
net = net.to(dev).eval().requires_grad_(False)
rem = load_rule(vocab, rem_path)

with open({_to_wsl_path(in_pkl)!r}, 'rb') as f:
    payloads = pickle.load(f)
frames = [parse_frame(b) for b in payloads]

enc = tok.encode_batch(frames, sort=False)
batch = tok.collate_encoded(enc, 0, len(frames))
cap = [None]
h = net.aux_head.register_forward_pre_hook(lambda _m, inp: cap.__setitem__(0, inp[0]))
try:
    with torch.inference_mode():
        out = net(batch_to(batch, dev, non_blocking=False))
        g_b = cap[0].detach().float().cpu().numpy()
finally:
    h.remove()
lg_np = out['logits'].detach().float().cpu().numpy()
pw_b = torch.sigmoid(out['pwin_logit'].detach().float()).cpu().numpy().astype(np.float32)
lgs_b = [lg_np[j, :fr.n_actions].astype(np.float32) for j, fr in enumerate(frames)]
acts_b = [int(np.argmax(np.where(np.isfinite(l), l, -np.inf))) for l in lgs_b]

cyc = CycleBan(vocab, commit_select=tok_cfg.commit_select, removal=rem, mode=tok_cfg.rules_mode,
               mask_dominated_potion_discard=tok_cfg.mask_dominated_potion_discard,
               mask_reward_relic_before_card=tok_cfg.mask_reward_relic_before_card)
acts_s, lgs_s, pw_s, g_s = [], [], [], []
for fr in frames:
    enc1 = tok.encode_batch([fr], sort=False)
    s1 = enc1.samples()[0]
    cyc.observe(fr, s1)
    b1 = tok.collate_encoded(enc1, 0, 1)
    cap[0] = None
    h = net.aux_head.register_forward_pre_hook(lambda _m, inp: cap.__setitem__(0, inp[0]))
    try:
        with torch.inference_mode():
            o1 = net(batch_to(b1, dev, non_blocking=False))
            g1 = cap[0].detach().float().cpu().numpy()[0]
    finally:
        h.remove()
    l1 = o1['logits'][0, :fr.n_actions].detach().float().cpu().numpy().astype(np.float32)
    p1 = float(torch.sigmoid(o1['pwin_logit'][0].detach().float()).cpu())
    a1 = int(np.argmax(np.where(np.isfinite(l1), l1, -np.inf)))
    cyc.record(fr, a1)
    acts_s.append(a1); lgs_s.append(l1); pw_s.append(p1); g_s.append(g1)

with open({_to_wsl_path(out_pkl)!r}, 'wb') as f:
    pickle.dump({{
        'acts_b': acts_b, 'lgs_b': lgs_b, 'pw_b': pw_b, 'g_b': g_b,
        'acts_s': acts_s, 'lgs_s': lgs_s, 'pw_s': np.asarray(pw_s, np.float32), 'g_s': np.stack(g_s, 0),
    }}, f)
"""
        wsl_env = ["OMP_NUM_THREADS=1", "MKL_NUM_THREADS=1"]
        if dev_type == "cpu":
            wsl_env.insert(0, "CUDA_VISIBLE_DEVICES=")
        proc = subprocess.run(
            ["wsl", "-e", "env", *wsl_env, WSL_PYTHON, "-c", wsl_code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"WSL reference failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
        with out_pkl.open("rb") as f:
            ref: dict[str, Any] = pickle.load(f)

    for mode, (a_m, l_m, p_m, g_m) in (
        ("b", (acts_b, lgs_b, pw_b, g_b)),
        ("s", (acts_s, lgs_s, pw_s, g_s)),
    ):
        assert a_m == ref[f"acts_{mode}"], f"action mismatch in mode={mode}"
        max_lg = 0.0
        for lm, lr in zip(l_m, ref[f"lgs_{mode}"]):
            fm, fr_mask = np.isfinite(lm), np.isfinite(lr)
            assert np.array_equal(fm, fr_mask), f"legal mask mismatch in mode={mode}"
            if fm.any():
                max_lg = max(max_lg, float(np.max(np.abs(lm[fm] - lr[fr_mask]))))
        max_pw = float(np.max(np.abs(p_m - ref[f"pw_{mode}"])))
        max_g = float(np.max(np.abs(g_m - ref[f"g_{mode}"])))
        assert max_lg < 1e-5, f"mode={mode}: max logit diff {max_lg:.3e} >= 1e-5"
        assert max_pw < 1e-5, f"mode={mode}: max pwin diff {max_pw:.3e} >= 1e-5"
        assert max_g < 1e-5, f"mode={mode}: max trunk g diff {max_g:.3e} >= 1e-5"


def test_calc6r4_all_six_roles_backward_compatibility(calc6r6_real_sequence: list[bytes]) -> None:
    """All 6 existing calc6r4 checkpoints (incl. FOOL v255133) must load cleanly and infer on 32-table frames."""
    if not CALC6R4_WEIGHTS_DIR.is_dir():
        pytest.skip(f"calc6r4 weights dir not found: {CALC6R4_WEIGHTS_DIR}")
    ckpts = sorted(CALC6R4_WEIGHTS_DIR.glob("*.pt"))
    assert len(ckpts) == 6, f"expected 6 calc6r4 checkpoints, found {[p.name for p in ckpts]}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with _NativeCaptureBatch(NATIVE_DLL, threads=1, vocab_dir=NATIVE_VOCAB_DIR) as batch:
        for p in ckpts:
            m = load_model(p, device=dev)
            assert int(m.reset_flags) == EXPECTED_CALC6R4_RF, f"{p.name}: rf={m.reset_flags}"
            assert m.expected_n_tables == 32, f"{p.name}: expected_n_tables={m.expected_n_tables}"
            assert m.allowed_n_tables == (32,)
            ch = m.effective_character
            assert ch is not None and ch in m.vocab["character"].index
            cid = int(m.vocab["character"].index[ch])
            eng = AdvisorEngine.from_loaded_model(m, ux_guard=False)

            h, fr = batch.reset_real(ResetCmd((cid,), 10, 776100, flags=EXPECTED_CALC6R4_RF, max_decisions=30000))
            try:
                assert int(fr.header[8]) == 32
                resp = eng.infer(
                    req_id=1,
                    game=f"c6r4-{ch}",
                    frame_bytes=bytes(fr.payload),
                    prev_action=-1,
                    reset_flags=EXPECTED_CALC6R4_RF,
                    peek=True,
                )
                assert resp["ok"] is True, f"{p.name} infer failed: {resp}"
                assert resp["reset_flags"] == EXPECTED_CALC6R4_RF
                assert np.isfinite(resp["value"])

                acts, lgs, pw, g = eng.forward_batch_with_trunk([fr], want_g=True, use_bf16=False)
                assert len(acts) == 1 and 0 <= acts[0] < fr.n_actions
                assert lgs[0].shape == (fr.n_actions,) and np.isfinite(lgs[0][acts[0]])
                assert pw.shape == (1,) and np.isfinite(pw[0])
                assert g is not None and g.shape == (1, int(m.net.config.d_model)) and np.all(np.isfinite(g))

                # Calc6r4 engine must cleanly reject a 34-table Calc6r6 frame with reset_flags_mismatch
                if ch == "FOOL":
                    mm = eng.infer(
                        req_id=2,
                        game="c6r4-vs-c6r6",
                        frame_bytes=calc6r6_real_sequence[0],
                        prev_action=-1,
                        reset_flags=EXPECTED_CALC6R6_RF,
                        peek=True,
                    )
                    assert mm["ok"] is False
                    assert mm["error"] == "reset_flags_mismatch"
                    assert mm["reset_flags"] == EXPECTED_CALC6R4_RF
            finally:
                batch.release([h])
