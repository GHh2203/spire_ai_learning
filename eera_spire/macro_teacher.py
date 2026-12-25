"""Parent-Side Full-Trajectory & Macro Teacher Client for Scheduled DAgger + KL Distillation.

Spawns ``eera_spire/macro_teacher_worker.py`` in an isolated child process over a dedicated Unix
domain socketpair so:
  1. Zero ``spire`` top-level package collision between ``eera_spire`` and ``spire-advisor/server``.
  2. Supports BOTH:
       - Full-Trajectory Scheduled DAgger + Dense KL across 100% of Combat + Macro frames
         (with per-slot ``PublicHistory`` + ``CycleBan`` state tracking and dual ``(kl_probs, act_probs)``
         returned in 1 batched GPU IPC call per cohort step).
       - Macro-only end-of-rollout KL distillation when ``dagger_beta == 0`` and ``full_kl_coef == 0``
         but ``macro_kl_coef > 0``.
  3. Instant 100% VRAM release via ``close()`` when teacher guidance is annealed to ``0.0`` (and zero
     teacher active during all standalone Official A10 Dev / Blind evaluations).
"""

from __future__ import annotations

import os
import pickle
import socket
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from eera_spire.builder_host import resolve_host_paths
from spire.schema import G, Kind


# Strategic non-combat macro screens (excludes Kind.COMBAT and trivial Kind.REWARD loot-bag menu)
MACRO_GUIDED_KIND_CODES: frozenset[int] = frozenset(
    int(k)
    for k in (
        Kind.EVENT,
        Kind.MAP,
        Kind.CARD_REWARD,
        Kind.SHOP,
        Kind.REST,
        Kind.TREASURE,
        Kind.CARD_SELECT,
        Kind.BUNDLE,
    )
)


def should_capture_macro_payload(frame: Any, allowed_mask: np.ndarray) -> bool:
    """Return True iff ``frame`` is a non-combat strategic macro decision with >= 2 legal actions."""
    if frame is None or frame.is_terminal:
        return False
    g = frame.gvals
    if bool(g[G.IN_COMBAT]):
        return False
    if int(g[G.KIND]) not in MACRO_GUIDED_KIND_CODES:
        return False
    if int(np.asarray(allowed_mask, dtype=bool).sum()) < 2:
        return False
    return True


def resolve_default_teachers_dir(explicit_dir: str | Path | None = None) -> Path | None:
    """Locate directory containing the 6 SpireNet v2.2 EMA checkpoints on devbox or Colab."""
    candidates: list[Path] = []
    if explicit_dir:
        candidates.append(Path(explicit_dir))
    env_p = os.environ.get("EERA_TEACHERS_DIR")
    if env_p:
        candidates.append(Path(env_p))
    repo_root = Path(__file__).resolve().parents[1]
    candidates.extend(
        [
            Path("/content/teachers_v22"),
            repo_root / "training_project" / "checkpoints" / "teachers_v22",
        ]
    )
    for d in candidates:
        if d.is_dir() and len(list(d.glob("*.pt"))) >= 6:
            return d
    return None


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("MacroTeacherWorker socket closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Any:
    hdr = _recv_exact(sock, 8)
    (length,) = struct.unpack("<Q", hdr)
    return pickle.loads(_recv_exact(sock, length))


def _send_msg(sock: socket.socket, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("<Q", len(data)))
    sock.sendall(data)


class MacroTeacherClient:
    """Isolated persistent subprocess client for 6-character 1-4P full-trajectory & macro teacher guidance."""

    def __init__(
        self,
        teachers_dir: str | Path,
        *,
        device: str = "cuda",
        host_dir: str | Path | None = None,
        chunk_size: int = 192,
        only_roles: Sequence[str] | None = None,
    ) -> None:
        self.teachers_dir = Path(teachers_dir).resolve()
        self.device = device
        self.only_roles: tuple[str, ...] | None = (
            tuple(str(r).strip().upper() for r in only_roles if str(r).strip())
            if only_roles
            else None
        )
        self._closed = False

        _, _, game_dir, vocab_dir = resolve_host_paths(host_dir=host_dir)
        worker_py = Path(__file__).resolve().parent / "macro_teacher_worker.py"

        parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(child_sock.fileno(), True)

        env = dict(os.environ)
        if game_dir.is_dir():
            env["SPIREHOST_GAME_DIR"] = str(game_dir)
        # Strip PYTHONPATH so worker cleanly controls its own sys.path without spirenet/py collision
        env.pop("PYTHONPATH", None)

        cmd = [
            sys.executable,
            str(worker_py),
            "--fd",
            str(child_sock.fileno()),
            "--teachers-dir",
            str(self.teachers_dir),
            "--vocab-dir",
            str(vocab_dir) if vocab_dir.is_dir() else "",
            "--device",
            str(device),
            "--chunk-size",
            str(chunk_size),
        ]
        if self.only_roles:
            cmd.extend(["--only-roles", ",".join(self.only_roles)])
        self._proc = subprocess.Popen(
            cmd,
            env=env,
            pass_fds=(child_sock.fileno(),),
        )
        child_sock.close()
        self._sock = parent_sock

        status, info = _recv_msg(self._sock)
        if status != "READY":
            self.close()
            raise RuntimeError(f"MacroTeacherWorker failed to initialize:\n{info}")
        self.loaded_characters: tuple[str, ...] = tuple(info)

    def reset_slots(self, slot_ids: Sequence[int] | None = None) -> None:
        if self._closed:
            return
        payload = [int(s) for s in slot_ids] if slot_ids is not None else None
        _send_msg(self._sock, ("RESET_SLOTS", payload))
        status, res = _recv_msg(self._sock)
        if status != "OK":
            raise RuntimeError(f"MacroTeacherWorker RESET_SLOTS failed:\n{res}")

    def predict_probs_batch(
        self,
        payloads: Sequence[bytes],
        allowed_masks: Sequence[np.ndarray],
        *,
        temperature: float = 1.0,
        slot_ids: Sequence[int] | None = None,
        prev_actions: Sequence[int | None] | None = None,
        skip_forward: Sequence[bool] | None = None,
    ) -> list[np.ndarray]:
        if self._closed:
            raise RuntimeError("MacroTeacherClient is already closed")
        if not payloads:
            return []
        sk_list = [bool(x) for x in skip_forward] if skip_forward is not None else None
        if slot_ids is not None:
            p_acts = list(prev_actions) if prev_actions is not None else [None] * len(payloads)
            if sk_list is not None:
                items = [
                    (bytes(raw), np.asarray(mask, dtype=bool), float(temperature), int(sid), pa, sk)
                    for raw, mask, sid, pa, sk in zip(payloads, allowed_masks, slot_ids, p_acts, sk_list)
                ]
            else:
                items = [
                    (bytes(raw), np.asarray(mask, dtype=bool), float(temperature), int(sid), pa)
                    for raw, mask, sid, pa in zip(payloads, allowed_masks, slot_ids, p_acts)
                ]
        else:
            items = [
                (bytes(raw), np.asarray(mask, dtype=bool), float(temperature))
                for raw, mask in zip(payloads, allowed_masks)
            ]
        out_all: list[np.ndarray] = []
        max_ipc_batch = 2048
        for i0 in range(0, len(items), max_ipc_batch):
            _send_msg(self._sock, ("PREDICT_PROBS", items[i0 : i0 + max_ipc_batch]))
            status, res = _recv_msg(self._sock)
            if status != "OK":
                raise RuntimeError(f"MacroTeacherWorker PREDICT_PROBS failed:\n{res}")
            out_all.extend(res)
        return out_all

    def predict_dual_probs_batch(
        self,
        payloads: Sequence[bytes],
        allowed_masks: Sequence[np.ndarray],
        *,
        kl_temperature: float = 1.0,
        act_temperature: float = 0.20,
        slot_ids: Sequence[int] | None = None,
        prev_actions: Sequence[int | None] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Single-pass GPU query returning ``(kl_probs_list, act_probs_list)`` for DAgger rollout."""
        if self._closed:
            raise RuntimeError("MacroTeacherClient is already closed")
        if not payloads:
            return [], []
        raw_list = [bytes(r) for r in payloads]
        mask_list = [np.asarray(m, dtype=bool) for m in allowed_masks]
        s_list = [int(s) for s in slot_ids] if slot_ids is not None else None
        pa_list = list(prev_actions) if prev_actions is not None else None
        kl_all: list[np.ndarray] = []
        act_all: list[np.ndarray] = []
        max_ipc_batch = 2048
        for i0 in range(0, len(raw_list), max_ipc_batch):
            i1 = i0 + max_ipc_batch
            _send_msg(
                self._sock,
                (
                    "PREDICT_DUAL_PROBS",
                    (
                        raw_list[i0:i1],
                        mask_list[i0:i1],
                        float(kl_temperature),
                        float(act_temperature),
                        s_list[i0:i1] if s_list is not None else None,
                        pa_list[i0:i1] if pa_list is not None else None,
                    ),
                ),
            )
            status, res = _recv_msg(self._sock)
            if status != "OK":
                raise RuntimeError(f"MacroTeacherWorker PREDICT_DUAL_PROBS failed:\n{res}")
            kl_sub, act_sub = res
            kl_all.extend(kl_sub)
            act_all.extend(act_sub)
        return kl_all, act_all

    def predict_stage1_targets_batch(
        self,
        payloads: Sequence[bytes],
        allowed_masks: Sequence[np.ndarray],
        *,
        combat_kl_temperature: float = 1.0,
        macro_kl_temperature: float = 1.15,
        act_temperature: float = 0.20,
        slot_ids: Sequence[int] | None = None,
        prev_actions: Sequence[int | None] | None = None,
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[float]]:
        """Single-pass GPU query returning ``(kl_probs, act_probs, val_probs_51, pwin_probs)`` for V7 Stage 1."""
        if self._closed:
            raise RuntimeError("MacroTeacherClient is already closed")
        if not payloads:
            return [], [], [], []
        raw_list = [bytes(r) for r in payloads]
        mask_list = [np.asarray(m, dtype=bool) for m in allowed_masks]
        s_list = [int(s) for s in slot_ids] if slot_ids is not None else None
        pa_list = list(prev_actions) if prev_actions is not None else None
        kl_all: list[np.ndarray] = []
        act_all: list[np.ndarray] = []
        val_all: list[np.ndarray] = []
        pwin_all: list[float] = []
        max_ipc_batch = 2048
        for i0 in range(0, len(raw_list), max_ipc_batch):
            i1 = i0 + max_ipc_batch
            _send_msg(
                self._sock,
                (
                    "PREDICT_STAGE1_TARGETS",
                    (
                        raw_list[i0:i1],
                        mask_list[i0:i1],
                        float(combat_kl_temperature),
                        float(macro_kl_temperature),
                        float(act_temperature),
                        s_list[i0:i1] if s_list is not None else None,
                        pa_list[i0:i1] if pa_list is not None else None,
                    ),
                ),
            )
            status, res = _recv_msg(self._sock)
            if status != "OK":
                raise RuntimeError(f"MacroTeacherWorker PREDICT_STAGE1_TARGETS failed:\n{res}")
            kl_sub, act_sub, val_sub, pwin_sub = res
            kl_all.extend(kl_sub)
            act_all.extend(act_sub)
            val_all.extend(val_sub)
            pwin_all.extend(float(x) for x in pwin_sub)
        return kl_all, act_all, val_all, pwin_all

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            _send_msg(self._sock, ("CLOSE", None))
            _recv_msg(self._sock)
        except Exception:
            pass
        try:
            self._sock.close()
        except Exception:
            pass
        try:
            self._proc.wait(timeout=5.0)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=2.0)
            except Exception:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
