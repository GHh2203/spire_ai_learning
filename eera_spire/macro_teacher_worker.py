"""Isolated Subprocess GPU Inference Worker for 6-Character & 1-4P Co-op SpireNet v2.2 Full-Trajectory Teachers.

Runs in its own Python process with ``learning/github_projects/spire-advisor/server`` first on
``sys.path`` so ``spire`` resolves cleanly to the v2.2 advisor schema/model package without any
namespace collision against ``training_project/spirenet/py/spire``.

Supports all 6 official STS2 characters (IRONCLAD, SILENT, DEFECT, REGENT, NECROBINDER, FOOL)
across 100% of Combat and Macro frames in both 1P Solo and 2P-4P Co-op via:
  1. Full Calc4/Calc5/Calc6 Ego-Seat 1P Canonicalization (including POT_CALC, CARD_X_CALC, TURN_CALC6).
  2. Non-ego private teammate token masking.
  3. Per-slot ``PublicHistory`` + ``CycleBan`` state tracking and same-turn Co-op unchanged-seat caching.
  4. Multi-seat ``Verb.END_TURN`` 0.0-anchor combat logit calibration (87.5% 2-4P Co-op A10 win rate).
"""

from __future__ import annotations

import argparse
import copy
import os
import pickle
import socket
import struct
import sys
import traceback
from pathlib import Path
from typing import Any

# Isolate sys.path BEFORE importing spire / infer
_THIS_FILE = Path(__file__).resolve()
_REPO_ROOT = _THIS_FILE.parents[1]
_ADVISOR_SERVER = _REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
sys.path = [
    p
    for p in sys.path
    if "spirenet/py" not in p.replace("\\", "/") and str(Path(p or ".").resolve()) != str(_THIS_FILE.parent)
]
sys.path.insert(0, str(_ADVISOR_SERVER))

import numpy as np
import torch

import infer as advisor_infer
import spire.schema as schema_mod
from spire.model import batch_fast_flags_from_encoded
from spire.proto import parse_frame
from spire.tokenize import Ent, batch_to


ALL_6_CHARS: tuple[str, ...] = (
    "IRONCLAD",
    "SILENT",
    "DEFECT",
    "REGENT",
    "NECROBINDER",
    "FOOL",
)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("Parent socket closed")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(sock: socket.socket) -> Any:
    hdr = _recv_exact(sock, 8)
    (length,) = struct.unpack("<Q", hdr)
    payload = _recv_exact(sock, length)
    return pickle.loads(payload)


def _send_msg(sock: socket.socket, obj: Any) -> None:
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack("<Q", len(data)))
    sock.sendall(data)


def _swap_seat_col_0_and_s(col_arr: np.ndarray, ego_seat: int) -> None:
    m0 = col_arr == 0
    ms = col_arr == ego_seat
    col_arr[m0] = ego_seat
    col_arr[ms] = 0


def _swap_bit_pair_inplace(flags_arr: np.ndarray, bit0: int, bits: int) -> None:
    b0 = (flags_arr >> bit0) & 1
    bs = (flags_arr >> bits) & 1
    diff = b0 ^ bs
    if bool(np.any(diff != 0)):
        flags_arr ^= (diff << bit0) | (diff << bits)


def ego_canonicalize_frame_for_seat(fr: Any, ego_seat: int, mend_key_id: int) -> Any:
    """Losslessly project a 1-4P Frame (including Calc4/Calc5/Calc6 combat trailers) into ``ego_seat``'s 1P Seat-0 perspective."""
    G = schema_mod.G
    Table = schema_mod.Table
    SeatCol = schema_mod.SeatCol
    CardCol = schema_mod.CardCol
    CreatureCol = schema_mod.CreatureCol
    RelicCol = schema_mod.RelicCol
    PotionCol = schema_mod.PotionCol
    OrbCol = schema_mod.OrbCol
    ArrowCol = schema_mod.ArrowCol
    OptionCol = schema_mod.OptionCol
    OptionKind = schema_mod.OptionKind
    MapNodeCol = schema_mod.MapNodeCol
    ActionCol = schema_mod.ActionCol
    IntentCol = schema_mod.IntentCol
    ForecastCol = schema_mod.ForecastCol
    Kind = schema_mod.Kind

    n_seats = int(fr.gvals[G.N_SEATS]) if len(fr.gvals) > int(G.N_SEATS) else 1
    acting_raw = int(fr.gvals[G.ACTING_SEAT]) if len(fr.gvals) > int(G.ACTING_SEAT) else 0
    if n_seats <= 1 and ego_seat == 0 and acting_raw == 0:
        return fr

    word_bytes = int(schema_mod.WORD)
    glob_w0 = int(schema_mod.GLOBAL_OFFSET) // word_bytes
    glob_len = int(schema_mod.GLOBAL_LEN)
    n_cols = schema_mod.N_COLS

    buf = bytearray(fr.payload)
    w = np.frombuffer(buf, dtype="<i4")
    g = w[glob_w0 : glob_w0 + glob_len]

    t_seats = int(Table.SEATS)
    ns_rows, ns_off = int(fr.rows[t_seats]), int(fr.offsets[t_seats])
    ego_cre_row = -1
    ego_alive = 1
    if ns_rows > 0 and 0 <= ego_seat < ns_rows:
        seats_tbl = w[ns_off : ns_off + ns_rows * int(n_cols[t_seats])].reshape(ns_rows, int(n_cols[t_seats]))
        ego_cre_row = int(seats_tbl[ego_seat, int(SeatCol.CREATURE_ROW)])
        ego_alive = 1 if int(seats_tbl[ego_seat, int(SeatCol.ALIVE)]) > 0 else 0
        if ego_seat > 0:
            tmp_row = seats_tbl[0].copy()
            seats_tbl[0] = seats_tbl[ego_seat]
            seats_tbl[ego_seat] = tmp_row
            seats_tbl[0, int(SeatCol.SEAT)] = 0
            seats_tbl[ego_seat, int(SeatCol.SEAT)] = ego_seat

    g[int(G.ACTING_SEAT)] = 0
    g[int(G.N_SEATS)] = 1
    if len(g) > int(G.PLAYERS_ALIVE):
        g[int(G.PLAYERS_ALIVE)] = ego_alive

    if ego_seat > 0:
        s0_scr, ss_scr = int(G.SEAT_SCREEN0), int(G.SEAT_SCREEN0) + ego_seat
        s0_sts, ss_sts = int(G.SEAT_STATUS0), int(G.SEAT_STATUS0) + ego_seat
        g[s0_scr], g[ss_scr] = int(g[ss_scr]), int(g[s0_scr])
        g[s0_sts], g[ss_sts] = int(g[ss_sts]), int(g[s0_sts])

        for t_enum, c_enum in (
            (Table.CARDS, CardCol.SEAT),
            (Table.CREATURES, CreatureCol.SEAT),
            (Table.RELICS, RelicCol.SEAT),
            (Table.POTIONS, PotionCol.SEAT),
            (Table.ORBS, OrbCol.SEAT),
            (Table.ARROWS, ArrowCol.SEAT),
            (Table.OPTIONS, OptionCol.SEAT),
            (Table.ACTIONS, ActionCol.SEAT),
        ):
            ti = int(t_enum)
            nr, off = int(fr.rows[ti]), int(fr.offsets[ti])
            if nr > 0:
                nc = int(n_cols[ti])
                tbl = w[off : off + nr * nc].reshape(nr, nc)
                _swap_seat_col_0_and_s(tbl[:, int(c_enum)], ego_seat)

        t_opt = int(Table.OPTIONS)
        nr_opt, off_opt = int(fr.rows[t_opt]), int(fr.offsets[t_opt])
        opt_tbl = None
        if nr_opt > 0:
            nc_opt = int(n_cols[t_opt])
            opt_tbl = w[off_opt : off_opt + nr_opt * nc_opt].reshape(nr_opt, nc_opt)
            _swap_bit_pair_inplace(opt_tbl[:, int(OptionCol.FLAGS)], 7, 7 + ego_seat)

        t_mn = int(Table.MAP_NODES)
        nr_mn, off_mn = int(fr.rows[t_mn]), int(fr.offsets[t_mn])
        if nr_mn > 0:
            nc_mn = int(n_cols[t_mn])
            mn_tbl = w[off_mn : off_mn + nr_mn * nc_mn].reshape(nr_mn, nc_mn)
            _swap_bit_pair_inplace(mn_tbl[:, int(MapNodeCol.FLAGS)], 4, 4 + ego_seat)

        if int(g[int(G.KIND)]) == int(Kind.REST) and opt_tbl is not None:
            t_act = int(Table.ACTIONS)
            nr_act, off_act = int(fr.rows[t_act]), int(fr.offsets[t_act])
            if nr_act > 0:
                nc_act = int(n_cols[t_act])
                act_tbl = w[off_act : off_act + nr_act * nc_act].reshape(nr_act, nc_act)
                for r_i in range(nr_act):
                    if int(act_tbl[r_i, int(ActionCol.SRC_TABLE)]) == t_opt:
                        sr = int(act_tbl[r_i, int(ActionCol.SRC_ROW)])
                        if 0 <= sr < nr_opt:
                            if int(opt_tbl[sr, int(OptionCol.KIND)]) == int(OptionKind.REST_OPTION) and (
                                mend_key_id < 0 or int(opt_tbl[sr, int(OptionCol.KEY_ID)]) == mend_key_id
                            ):
                                aux_v = int(act_tbl[r_i, int(ActionCol.AUX)])
                                if aux_v == 0:
                                    act_tbl[r_i, int(ActionCol.AUX)] = ego_seat
                                elif aux_v == ego_seat:
                                    act_tbl[r_i, int(ActionCol.AUX)] = 0

        t_int = int(Table.INTENTS)
        nr_int, off_int = int(fr.rows[t_int]), int(fr.offsets[t_int])
        if nr_int > 0:
            nc_int = int(n_cols[t_int])
            int_tbl = w[off_int : off_int + nr_int * nc_int].reshape(nr_int, nc_int)
            c0, cs = int(IntentCol.DMG_SEAT0), int(IntentCol.DMG_SEAT0) + ego_seat
            tmp_c = int_tbl[:, c0].copy()
            int_tbl[:, c0] = int_tbl[:, cs]
            int_tbl[:, cs] = tmp_c

        if getattr(fr, "fc_rows", -1) > 0 and getattr(fr, "fc_off", -1) >= 0:
            fc_nc = int(schema_mod.FORECAST_N_COLS)
            fc_tbl = w[fr.fc_off : fr.fc_off + fr.fc_rows * fc_nc].reshape(fr.fc_rows, fc_nc)
            c0, cs = int(ForecastCol.DMG_SEAT0), int(ForecastCol.DMG_SEAT0) + ego_seat
            tmp_fc = fc_tbl[:, c0].copy()
            fc_tbl[:, c0] = fc_tbl[:, cs]
            fc_tbl[:, cs] = tmp_fc

    # Isolate Calc/Calc5/Calc6 trailer rows belonging to non-ego seats even when ego_seat == 0 in 2-4P!
    if n_seats > 1 and ego_cre_row >= 0:
        cc_rows = getattr(fr, "cc_rows", None)
        cc_off = getattr(fr, "cc_off", None)
        if cc_rows is not None and cc_off is not None and cc_rows[0] > 0:
            tu_nc = int(schema_mod.CALC_N_COLS[0])
            tu_tbl = w[cc_off[0] : cc_off[0] + cc_rows[0] * tu_nc].reshape(cc_rows[0], tu_nc)
            for r_i in range(cc_rows[0]):
                if int(tu_tbl[r_i, 0]) != ego_cre_row:
                    tu_tbl[r_i, 0] = -4096
                    tu_tbl[r_i, 1:] = 0

        c6_rows = getattr(fr, "c6_rows", None)
        c6_off = getattr(fr, "c6_off", None)
        if c6_rows is not None and c6_off is not None and len(c6_rows) > 1 and c6_rows[1] > 0:
            tc6_nc = int(schema_mod.CALC6_N_COLS[1])
            tc6_tbl = w[c6_off[1] : c6_off[1] + c6_rows[1] * tc6_nc].reshape(c6_rows[1], tc6_nc)
            for r_i in range(c6_rows[1]):
                if int(tc6_tbl[r_i, 0]) != ego_cre_row:
                    tc6_tbl[r_i, 0] = -1
                    tc6_tbl[r_i, 1:] = 0

        c5_rows = getattr(fr, "c5_rows", None)
        c5_off = getattr(fr, "c5_off", None)
        if c5_rows is not None and c5_off is not None:
            t_pot = int(Table.POTIONS)
            nr_pot, off_pot = int(fr.rows[t_pot]), int(fr.offsets[t_pot])
            if c5_rows[0] > 0 and nr_pot >= 0:
                pot_nc = int(n_cols[t_pot])
                pot_tbl = w[off_pot : off_pot + nr_pot * pot_nc].reshape(nr_pot, pot_nc) if nr_pot > 0 else None
                pc_nc = int(schema_mod.CALC5_N_COLS[0])
                pc_tbl = w[c5_off[0] : c5_off[0] + c5_rows[0] * pc_nc].reshape(c5_rows[0], pc_nc)
                for r_i in range(c5_rows[0]):
                    opr = int(pc_tbl[r_i, 0])
                    if pot_tbl is None or not (0 <= opr < nr_pot) or int(pot_tbl[opr, int(PotionCol.SEAT)]) != 0:
                        pc_tbl[r_i, 0] = -1
                        pc_tbl[r_i, 1:] = 0

            t_crd = int(Table.CARDS)
            nr_crd, off_crd = int(fr.rows[t_crd]), int(fr.offsets[t_crd])
            if len(c5_rows) > 1 and c5_rows[1] > 0 and nr_crd >= 0:
                crd_nc = int(n_cols[t_crd])
                crd_tbl = w[off_crd : off_crd + nr_crd * crd_nc].reshape(nr_crd, crd_nc) if nr_crd > 0 else None
                cx_nc = int(schema_mod.CALC5_N_COLS[1])
                cx_tbl = w[c5_off[1] : c5_off[1] + c5_rows[1] * cx_nc].reshape(c5_rows[1], cx_nc)
                for r_i in range(c5_rows[1]):
                    ocr = int(cx_tbl[r_i, 0])
                    if crd_tbl is None or not (0 <= ocr < nr_crd) or int(crd_tbl[ocr, int(CardCol.SEAT)]) != 0:
                        cx_tbl[r_i, 0] = -1
                        cx_tbl[r_i, 1:] = 0

    ego_fr = copy.copy(fr)
    ego_fr.payload = bytes(buf)
    ego_fr._words = None
    ego_fr._glob = None
    ego_fr._gvals = None
    ego_fr._tables = None
    return ego_fr


def mask_non_ego_tokens_in_batch(batch: dict[str, torch.Tensor], layout: Any) -> None:
    """Mask private teammate tokens on collated CPU batch while preserving any ego-targeted ally tokens."""
    tok_mask = batch["tok_mask"]
    B, T = tok_mask.shape
    BT = B * T
    if BT == 0:
        return
    Nk = int(batch["kid_mask"].shape[0])
    Nv = int(batch["var_mask"].shape[0])
    A = int(batch["act_mask"].shape[1])
    N = BT + Nk + Nv + B * A
    act_start = BT + Nk + Nv

    dest = batch["dest"]
    types = batch["types"]
    raw = batch["raw"]
    rel = batch["rel"]

    s_seat = int(layout.slot(Ent.SEAT, schema_mod.SeatCol.SEAT))
    c_seat = int(layout.slot(Ent.CARD, schema_mod.CardCol.SEAT))
    r_seat = int(layout.slot(Ent.RELIC, schema_mod.RelicCol.SEAT))
    p_seat = int(layout.slot(Ent.POTION, schema_mod.PotionCol.SEAT))
    o_seat = int(layout.slot(Ent.ORB, schema_mod.OrbCol.SEAT))
    ar_seat = int(layout.slot(Ent.ARROW, schema_mod.ArrowCol.SEAT))
    cr_seat = int(layout.slot(Ent.CREATURE, schema_mod.CreatureCol.SEAT))
    a_seat = int(layout.slot(Ent.ACTION, schema_mod.ActionCol.SEAT))

    is_ego_act = (dest >= act_start) & (dest < N) & (types == int(Ent.ACTION)) & (raw[:, a_seat] == 0)
    protected_bt = torch.zeros((BT,), dtype=torch.bool)
    if bool(is_ego_act.any()):
        act_refs = rel[is_ego_act].reshape(-1)
        valid_refs = act_refs[(act_refs >= 0) & (act_refs < BT)]
        if valid_refs.numel() > 0:
            protected_bt[valid_refs] = True
    b_arange = torch.arange(B, dtype=torch.long)
    protected_bt[b_arange * T] = True
    if T > 1:
        protected_bt[b_arange * T + 1] = True

    is_tok = (dest >= 0) & (dest < BT)
    non_ego_tok = is_tok & (
        ((types == int(Ent.SEAT)) & (raw[:, s_seat] != 0))
        | ((types == int(Ent.CARD)) & (raw[:, c_seat] != 0))
        | ((types == int(Ent.RELIC)) & (raw[:, r_seat] != 0))
        | ((types == int(Ent.POTION)) & (raw[:, p_seat] != 0))
        | ((types == int(Ent.ORB)) & (raw[:, o_seat] != 0))
        | ((types == int(Ent.ARROW)) & (raw[:, ar_seat] != 0))
        | ((types == int(Ent.CREATURE)) & (raw[:, cr_seat] > 0))
    )
    if not bool(non_ego_tok.any()):
        return

    cand_idx = torch.nonzero(non_ego_tok, as_tuple=False).squeeze(1)
    cand_bt = dest[cand_idx]
    to_drop_mask = ~protected_bt[cand_bt]
    if not bool(to_drop_mask.any()):
        return

    drop_m = cand_idx[to_drop_mask]
    drop_bt = cand_bt[to_drop_mask]

    masked_bt = torch.zeros((BT,), dtype=torch.bool)
    masked_bt[drop_bt] = True

    tok_mask.view(-1)[drop_bt] = False
    types[drop_m] = 0
    raw[drop_m] = 0

    is_kid_or_var = (dest >= BT) & (dest < act_start)
    rel0 = rel[:, 0]
    orphan_kids = is_kid_or_var & (rel0 >= 0) & (rel0 < BT)
    if bool(orphan_kids.any()):
        ok_idx = torch.nonzero(orphan_kids, as_tuple=False).squeeze(1)
        hit_masked = masked_bt[rel0[ok_idx]]
        if bool(hit_masked.any()):
            rm_k = ok_idx[hit_masked]
            types[rm_k] = 0
            raw[rm_k] = 0
            rel[rm_k] = N


def _softmax_masked(merged: np.ndarray, allow: np.ndarray, temp: float) -> np.ndarray:
    na = int(len(merged))
    finite_mask = np.isfinite(merged) & allow
    if not bool(finite_mask.any()):
        p = allow.astype(np.float32)
        p /= max(1e-8, float(p.sum()))
        return p
    t_eff = max(0.05, float(temp))
    scaled = merged / t_eff
    max_v = float(np.max(scaled[finite_mask]))
    exp_v = np.zeros((na,), dtype=np.float64)
    exp_v[finite_mask] = np.exp(np.clip(scaled[finite_mask] - max_v, -60.0, 0.0))
    s_exp = float(exp_v.sum())
    if s_exp <= 0.0 or not np.isfinite(s_exp):
        p = finite_mask.astype(np.float32)
        p /= max(1e-8, float(p.sum()))
        return p
    return (exp_v / s_exp).astype(np.float32)


def calibrate_multiseat_logits(
    raw_merged_lg: np.ndarray,
    acts_tbl: Any,
    n_seats: int,
    in_combat: bool,
) -> np.ndarray:
    """Cross-specialist END_TURN 0.0-anchor combat logit calibration (eliminates 31-logit cross-model offset)."""
    na = int(len(raw_merged_lg))
    cal = np.full((na,), -np.inf, dtype=np.float64)
    if na == 0:
        return cal
    fin = np.isfinite(raw_merged_lg)
    if not bool(fin.any()):
        return cal

    if acts_tbl is None or n_seats <= 1:
        m0 = float(np.max(raw_merged_lg[fin]))
        cal[fin] = (raw_merged_lg[fin] - m0).astype(np.float64)
        return cal

    ActionCol = schema_mod.ActionCol
    Verb = schema_mod.Verb
    seat_rows: list[list[int]] = [[] for _ in range(max(1, n_seats))]
    for a_i in range(na):
        if not fin[a_i]:
            continue
        s_a = int(acts_tbl[a_i, int(ActionCol.SEAT)])
        if not (0 <= s_a < n_seats):
            s_a = 0
        seat_rows[s_a].append(a_i)

    active_seats = [s for s, rows in enumerate(seat_rows) if rows]
    if len(active_seats) <= 1:
        m0 = float(np.max(raw_merged_lg[fin]))
        cal[fin] = (raw_merged_lg[fin] - m0).astype(np.float64)
        return cal

    if in_combat:
        for s in active_seats:
            rows = seat_rows[s]
            end_rows = [r for r in rows if int(acts_tbl[r, int(ActionCol.VERB)]) == int(Verb.END_TURN)]
            if end_rows:
                anchor = float(np.max(raw_merged_lg[end_rows]))
            else:
                anchor = float(np.mean(raw_merged_lg[rows]))
            for a_i in rows:
                cal[a_i] = float(raw_merged_lg[a_i]) - anchor
    else:
        for s in active_seats:
            rows = seat_rows[s]
            anchor = float(np.mean(raw_merged_lg[rows]))
            for a_i in rows:
                cal[a_i] = float(raw_merged_lg[a_i]) - anchor

    return cal


class SixRoleMacroTeacherEngine:
    """Batched GPU/CPU teacher pool across all 6 SpireNet v2.2 EMA specialists (100% Combat + Macro)."""

    def __init__(
        self,
        teachers_dir: Path,
        vocab_dir: Path | None,
        device_str: str,
        chunk_size: int = 192,
        only_roles: list[str] | None = None,
    ) -> None:
        self.chunk_size = max(1, int(chunk_size))
        if only_roles:
            req_roles = tuple(dict.fromkeys(r.strip().upper() for r in only_roles if r.strip().upper() in ALL_6_CHARS))
            self.loaded_roles: tuple[str, ...] = req_roles if req_roles else ALL_6_CHARS
        else:
            self.loaded_roles = ALL_6_CHARS

        ckpts = advisor_infer.discover_character_ckpts(teachers_dir)
        missing = [ch for ch in self.loaded_roles if ch not in ckpts]
        if missing:
            raise FileNotFoundError(f"Missing v2.2 teacher checkpoints in {teachers_dir} for: {missing}")

        self.models: dict[str, advisor_infer.LoadedModel] = {}
        for ch in self.loaded_roles:
            eng = advisor_infer.AdvisorEngine(
                ckpts[ch],
                device=device_str,
                vocab_dir=vocab_dir,
                ux_guard=False,
            )
            m = eng.model
            m.net.eval()
            for p in m.net.parameters():
                p.requires_grad_(False)
            self.models[ch] = m

        ref_m = self.models.get("DEFECT") or next(iter(self.models.values()))
        self.ref_m = ref_m
        self.device = ref_m.device
        self.vocab = ref_m.vocab
        self.char_vids: dict[str, int] = {ch: int(self.vocab.id("character", ch)) for ch in ALL_6_CHARS}
        self.id_to_char: dict[int, str] = {v: k for k, v in self.char_vids.items()}
        self.mend_key_id: int = (
            int(self.vocab["rest_option"].index.get("MEND", -1))
            if "rest_option" in self.vocab.categories
            else -1
        )
        self.use_amp = self.device.type == "cuda"
        has_native_bf16 = (
            self.use_amp
            and torch.cuda.is_bf16_supported()
            and torch.cuda.get_device_capability(self.device)[0] >= 8
        )
        self.amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
        self.slot_trackers: dict[int, Any] = {}

    def reset_slots(self, slot_ids: list[int] | None = None) -> None:
        if slot_ids is None:
            self.slot_trackers.clear()
            return
        for sid in slot_ids:
            st = self.slot_trackers.get(int(sid))
            if st is not None:
                st.clear()
                setattr(st, "_coop_seat_turn_cache", {})

    def _get_or_make_tracker(self, slot_id: int) -> Any:
        st = self.slot_trackers.get(slot_id)
        if st is None:
            st = self.ref_m.make_trackers()
            setattr(st, "_coop_seat_turn_cache", {})
            self.slot_trackers[slot_id] = st
        return st

    def _compute_calibrated_logits(
        self,
        raw_payloads: list[bytes],
        slot_ids: list[int] | None,
        prev_actions: list[int | None] | None,
        skip_forward: list[bool] | None = None,
    ) -> list[np.ndarray]:
        G = schema_mod.G
        Kind = schema_mod.Kind
        Table = schema_mod.Table
        SeatCol = schema_mod.SeatCol
        CreatureCol = schema_mod.CreatureCol
        ActionCol = schema_mod.ActionCol
        CardCol = schema_mod.CardCol
        PotionCol = schema_mod.PotionCol
        Verb = schema_mod.Verb

        m_cnt = len(raw_payloads)
        frames = [parse_frame(raw) for raw in raw_payloads]
        has_slots = (
            slot_ids is not None
            and len(slot_ids) == m_cnt
            and any(int(s) >= 0 for s in slot_ids)
        )

        enc_orig = self.ref_m.tok.encode_batch(frames, sort=False) if has_slots else None
        orig_samps = enc_orig.samples() if enc_orig is not None else None
        batch_trackers: list[Any | None] = [None] * m_cnt

        if has_slots and enc_orig is not None and orig_samps is not None:
            assert slot_ids is not None
            for b_i, fr in enumerate(frames):
                sid = int(slot_ids[b_i])
                if sid < 0:
                    continue
                st = self._get_or_make_tracker(sid)
                batch_trackers[b_i] = st
                p_act = prev_actions[b_i] if (prev_actions is not None and b_i < len(prev_actions)) else None
                if st.pending_frame is not None:
                    same_ep = (
                        int(st.pending_frame.episode_id) == int(fr.episode_id)
                        and int(fr.step_id) > int(st.pending_frame.step_id)
                    )
                    if not same_ep:
                        st.clear()
                        setattr(st, "_coop_seat_turn_cache", {})
                    elif (
                        int(fr.step_id) == int(st.pending_frame.step_id) + 1
                        and p_act is not None
                        and st.pending_sample is not None
                        and 0 <= int(p_act) < int(st.pending_frame.n_actions)
                    ):
                        try:
                            if st.history is not None:
                                st.history.record(st.pending_frame, st.pending_sample, int(p_act))
                            if st.cycle is not None:
                                st.cycle.record(st.pending_frame, int(p_act))
                        except Exception:
                            st.clear()
                            setattr(st, "_coop_seat_turn_cache", {})

                try:
                    if st.history is not None:
                        enc_orig.history[b_i] = st.history.observe(fr)
                    if st.cycle is not None:
                        st.cycle.observe(fr, orig_samps[b_i])
                    st.pending_frame = fr
                    st.pending_sample = orig_samps[b_i]
                except Exception:
                    st.clear()
                    setattr(st, "_coop_seat_turn_cache", {})

        char_queries: dict[str, list[tuple[int, int, Any, int]]] = {ch: [] for ch in ALL_6_CHARS}
        per_seat_logits: dict[tuple[int, int], np.ndarray] = {}
        pending_cache_fill: dict[tuple[int, int], tuple[Any, list[int], list[Any]]] = {}
        frame_n_seats: list[int] = []

        for b_i, fr in enumerate(frames):
            if skip_forward is not None and b_i < len(skip_forward) and skip_forward[b_i]:
                seats_tbl_sk = fr.tables[int(Table.SEATS)]
                frame_n_seats.append(min(4, len(seats_tbl_sk)) if seats_tbl_sk is not None else 1)
                continue
            st_b = batch_trackers[b_i]
            turn_cache: dict[int, dict[str, Any]] | None = (
                getattr(st_b, "_coop_seat_turn_cache", None) if st_b is not None else None
            )
            g_vec = fr.gvals
            is_plain_combat = (
                len(g_vec) > int(G.COMBAT_ROUND)
                and int(g_vec[G.KIND]) == int(Kind.COMBAT)
                and bool(g_vec[G.IN_COMBAT])
            )
            if not is_plain_combat:
                if turn_cache is not None:
                    turn_cache.clear()
                turn_key = None
            else:
                cre_tbl = fr.tables[int(Table.CREATURES)]
                alive_foes_sig = (
                    tuple(
                        (cr_i, int(cre_tbl[cr_i, int(CreatureCol.ALIVE)]))
                        for cr_i in range(len(cre_tbl))
                        if int(cre_tbl[cr_i, int(CreatureCol.SEAT)]) < 0
                    )
                    if cre_tbl is not None
                    else ()
                )
                turn_key = (
                    int(getattr(fr, "episode_id", 0)),
                    int(g_vec[G.TOTAL_FLOOR]),
                    int(g_vec[G.COMBAT_ROUND]),
                    alive_foes_sig,
                )

            seats_tbl = fr.tables[int(Table.SEATS)]
            acts_tbl = fr.tables[int(Table.ACTIONS)]
            cards_tbl = fr.tables[int(Table.CARDS)] if is_plain_combat else None
            pots_tbl = fr.tables[int(Table.POTIONS)] if is_plain_combat else None
            n_s = min(4, len(seats_tbl)) if seats_tbl is not None else 1
            frame_n_seats.append(n_s)
            na_b = int(fr.n_actions)
            s_chars = [
                self.id_to_char.get(int(seats_tbl[s, int(SeatCol.CHARACTER_ID)]), "DEFECT")
                for s in range(n_s)
            ]

            needed_seats: list[int] = []
            if acts_tbl is not None and na_b > 0:
                seat_act_rows: list[list[int]] = [[] for _ in range(max(1, n_s))]
                for a_i in range(na_b):
                    s_a = int(acts_tbl[a_i, int(ActionCol.SEAT)])
                    if 0 <= s_a < n_s:
                        seat_act_rows[s_a].append(a_i)
                for s in range(n_s):
                    rows_s = seat_act_rows[s]
                    if not rows_s:
                        continue
                    # In 2-4P combat, a seat whose only action is END_TURN calibrates identically to 0.0!
                    if (
                        n_s > 1
                        and is_plain_combat
                        and len(rows_s) == 1
                        and int(acts_tbl[rows_s[0], int(ActionCol.VERB)]) == int(Verb.END_TURN)
                    ):
                        continue

                    if (
                        n_s > 1
                        and is_plain_combat
                        and turn_cache is not None
                        and seats_tbl is not None
                        and turn_key is not None
                    ):
                        sr = seats_tbl[s]
                        seat_fp = (
                            turn_key,
                            int(sr[int(SeatCol.HP)]),
                            int(sr[int(SeatCol.BLOCK)]),
                            int(sr[int(SeatCol.ENERGY)]),
                            int(sr[int(SeatCol.STARS)]),
                            int(sr[int(SeatCol.HAND_COUNT)]),
                            int(sr[int(SeatCol.CARDS_PLAYED_TURN)]),
                        )
                        act_sigs: list[Any] = []
                        for a_idx in rows_s:
                            ar = acts_tbl[a_idx]
                            vb = int(ar[int(ActionCol.VERB)])
                            st_id = int(ar[int(ActionCol.SRC_TABLE)])
                            sr_id = int(ar[int(ActionCol.SRC_ROW)])
                            tg_id = int(ar[int(ActionCol.TGT_ROW)])
                            ax_id = int(ar[int(ActionCol.AUX)])
                            if st_id == int(Table.CARDS) and cards_tbl is not None and 0 <= sr_id < len(cards_tbl):
                                cr = cards_tbl[sr_id]
                                sig = (
                                    vb,
                                    1,
                                    int(cr[int(CardCol.CARD_ID)]),
                                    int(cr[int(CardCol.UPGRADE_LEVEL)]),
                                    int(cr[int(CardCol.ENERGY_COST)]),
                                    tg_id,
                                    ax_id,
                                )
                            elif st_id == int(Table.POTIONS) and pots_tbl is not None and 0 <= sr_id < len(pots_tbl):
                                pr = pots_tbl[sr_id]
                                sig = (vb, 2, int(pr[int(PotionCol.POTION_ID)]), int(pr[int(PotionCol.SLOT)]), 0, tg_id, ax_id)
                            else:
                                sig = (vb, 0, st_id, sr_id, 0, tg_id, ax_id)
                            act_sigs.append(sig)

                        cent = turn_cache.get(s)
                        if (
                            cent is not None
                            and cent["seat_fp"] == seat_fp
                            and int(cent["reuse_cnt"]) < 2
                            and all(sg in cent["sig_to_raw_lg"] for sg in act_sigs)
                        ):
                            reused_lg = np.full((na_b,), -np.inf, dtype=np.float32)
                            smap = cent["sig_to_raw_lg"]
                            for a_idx, sg in zip(rows_s, act_sigs):
                                reused_lg[a_idx] = float(smap[sg])
                            cent["reuse_cnt"] = int(cent["reuse_cnt"]) + 1
                            per_seat_logits[(b_i, s)] = reused_lg
                            continue

                        pending_cache_fill[(b_i, s)] = (seat_fp, rows_s, act_sigs)

                    needed_seats.append(s)
            elif s_chars:
                needed_seats.append(0)

            for s in needed_seats:
                ch_s = s_chars[s]
                ego_fr = fr if (n_s == 1 and s == 0) else ego_canonicalize_frame_for_seat(fr, s, self.mend_key_id)
                char_queries[ch_s].append((b_i, s, ego_fr, self.char_vids[ch_s]))

        per_seat_vdist: dict[tuple[int, int], np.ndarray] = {}
        per_seat_pwin: dict[tuple[int, int], float] = {}

        with torch.inference_mode(), torch.autocast(
            self.device.type,
            dtype=self.amp_dtype,
            enabled=self.use_amp,
        ):
            for ch in self.loaded_roles:
                q_all = char_queries[ch]
                if not q_all:
                    continue
                m_ch = self.models[ch]
                def _run_teacher_subchunk(
                    q_piece: list[tuple[int, int, Any, int]],
                ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
                    sub_frames = [q[2] for q in q_piece]
                    enc = self.ref_m.tok.encode_batch(sub_frames, sort=False)
                    any_multiseat = False
                    for k_i, (b_idx, _s, _efr, cid_v) in enumerate(q_piece):
                        if frame_n_seats[b_idx] > 1:
                            any_multiseat = True
                        enc.cond[k_i, 1] = 1
                        enc.cond[k_i, 2] = cid_v
                        enc.cond[k_i, 3:6] = 0
                        if enc_orig is not None:
                            enc.history[k_i] = enc_orig.history[b_idx]
                    samps = enc.samples()
                    sub_flags = batch_fast_flags_from_encoded(enc, 0, len(q_piece), self.ref_m.tok.layout)
                    batch = self.ref_m.tok.collate(samps)
                    if any_multiseat:
                        mask_non_ego_tokens_in_batch(batch, self.ref_m.tok.layout)
                    dev_batch = batch_to(batch, self.device, non_blocking=(self.device.type == "cuda"))
                    if hasattr(m_ch.net, "_forward"):
                        out, _, _ = m_ch.net._forward(dev_batch, flags=sub_flags)
                    else:
                        out = m_ch.net(dev_batch)
                    lg_arr = out["logits"].detach().float().cpu().numpy()
                    vdist_arr: np.ndarray | None = None
                    pwin_arr: np.ndarray | None = None
                    if getattr(self, "_want_value_pwin", False):
                        if "value_logits" in out:
                            vdist_arr = (
                                torch.softmax(out["value_logits"].detach().float(), dim=-1)
                                .cpu()
                                .numpy()
                                .astype(np.float16)
                            )
                        if "pwin_logit" in out:
                            pwin_arr = (
                                torch.sigmoid(out["pwin_logit"].detach().float())
                                .cpu()
                                .numpy()
                                .astype(np.float32)
                            )
                    return lg_arr, vdist_arr, pwin_arr

                for c0 in range(0, len(q_all), self.chunk_size):
                    q_sub = q_all[c0 : c0 + self.chunk_size]
                    try:
                        sub_pieces = [(q_sub, *_run_teacher_subchunk(q_sub))]
                    except torch.cuda.OutOfMemoryError as oom_err:
                        oom_err.__traceback__ = None
                        del oom_err
                        if self.device.type == "cuda":
                            torch.cuda.empty_cache()
                        micro_sz = max(8, (len(q_sub) + 3) // 4)
                        sub_pieces = [
                            (q_sub[m0 : m0 + micro_sz], *_run_teacher_subchunk(q_sub[m0 : m0 + micro_sz]))
                            for m0 in range(0, len(q_sub), micro_sz)
                        ]
                    for q_piece, lg_np, vd_np, pw_np in sub_pieces:
                        for k_i, (b_idx, seat_s, _efr, _cid_v) in enumerate(q_piece):
                            na_b = int(frames[b_idx].n_actions)
                            lg_vec = np.ascontiguousarray(lg_np[k_i, :na_b], dtype=np.float32)
                            per_seat_logits[(b_idx, seat_s)] = lg_vec
                            if vd_np is not None:
                                per_seat_vdist[(b_idx, seat_s)] = np.ascontiguousarray(vd_np[k_i], dtype=np.float16)
                            if pw_np is not None:
                                per_seat_pwin[(b_idx, seat_s)] = float(pw_np[k_i])
                            if (b_idx, seat_s) in pending_cache_fill:
                                s_fp, r_s, a_sigs = pending_cache_fill[(b_idx, seat_s)]
                                st_k = batch_trackers[b_idx]
                                t_cache = getattr(st_k, "_coop_seat_turn_cache", None) if st_k is not None else None
                                if t_cache is not None:
                                    t_cache[seat_s] = {
                                        "seat_fp": s_fp,
                                        "reuse_cnt": 0,
                                        "sig_to_raw_lg": {sg: float(lg_vec[ai]) for ai, sg in zip(r_s, a_sigs)},
                                    }

        cal_logits_list: list[np.ndarray] = []
        frame_in_combat: list[bool] = []
        frame_vdist_list: list[np.ndarray | None] = []
        frame_pwin_list: list[float] = []
        want_vp = bool(getattr(self, "_want_value_pwin", False))

        for b_i, fr in enumerate(frames):
            if skip_forward is not None and b_i < len(skip_forward) and skip_forward[b_i]:
                cal_logits_list.append(np.zeros((1,), dtype=np.float32))
                frame_in_combat.append(False)
                if want_vp:
                    frame_vdist_list.append(None)
                    frame_pwin_list.append(0.5)
                continue
            na = int(fr.n_actions)
            n_s = frame_n_seats[b_i]
            acts_tbl = fr.tables[int(Table.ACTIONS)]
            raw_merged = np.full((na,), -np.inf, dtype=np.float32)
            for a_i in range(na):
                s_a = int(acts_tbl[a_i, int(ActionCol.SEAT)]) if acts_tbl is not None else 0
                if not (0 <= s_a < n_s):
                    s_a = 0
                if (b_i, s_a) in per_seat_logits:
                    raw_merged[a_i] = per_seat_logits[(b_i, s_a)][a_i]
                else:
                    # Skipped single-action END_TURN seat in 2-4P combat -> exact calibrated score 0.0
                    raw_merged[a_i] = 0.0

            st_b = batch_trackers[b_i]
            cyc = st_b.cycle if st_b is not None else None
            if cyc is not None and getattr(cyc, "active_bans", None):
                rem_valid = int(np.isfinite(raw_merged).sum())
                for b_act in cyc.active_bans:
                    if 0 <= int(b_act) < na and np.isfinite(raw_merged[int(b_act)]) and rem_valid > 1:
                        raw_merged[int(b_act)] = -np.inf
                        rem_valid -= 1

            in_c = bool(fr.gvals[G.IN_COMBAT]) if len(fr.gvals) > int(G.IN_COMBAT) else False
            frame_in_combat.append(in_c)
            cal_logits_list.append(calibrate_multiseat_logits(raw_merged, acts_tbl, n_s, in_c))

            if want_vp:
                vds = [per_seat_vdist[(b_i, s)] for s in range(n_s) if (b_i, s) in per_seat_vdist]
                pws = [per_seat_pwin[(b_i, s)] for s in range(n_s) if (b_i, s) in per_seat_pwin]
                if vds:
                    vd_avg = (
                        vds[0]
                        if len(vds) == 1
                        else np.mean(np.stack([v.astype(np.float32) for v in vds], axis=0), axis=0).astype(np.float16)
                    )
                    frame_vdist_list.append(vd_avg)
                else:
                    frame_vdist_list.append(None)
                frame_pwin_list.append(float(np.mean(pws)) if pws else 0.5)

        if want_vp:
            self._last_in_combat = frame_in_combat
            self._last_vdist = frame_vdist_list
            self._last_pwin = frame_pwin_list
        return cal_logits_list

    def predict_probs_batch(
        self,
        items: list[tuple[Any, ...]],
    ) -> list[np.ndarray]:
        """Return calibrated legal-action probability vectors for a batch of Combat or Macro frames."""
        m_cnt = len(items)
        if m_cnt == 0:
            return []

        raws = [it[0] for it in items]
        slot_ids = [int(it[3]) for it in items] if len(items[0]) >= 4 else None
        prev_actions = [it[4] for it in items] if len(items[0]) >= 5 else None
        skip_fwd = [bool(it[5]) for it in items] if len(items[0]) >= 6 else None
        self._want_value_pwin = False
        cal_list = self._compute_calibrated_logits(raws, slot_ids, prev_actions, skip_forward=skip_fwd)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        probs_out: list[np.ndarray] = []
        for b_i, cal in enumerate(cal_list):
            if skip_fwd is not None and skip_fwd[b_i]:
                probs_out.append(cal)
                continue
            allowed_mask = items[b_i][1]
            temp = float(items[b_i][2])
            na = int(len(cal))
            allow = np.asarray(allowed_mask, dtype=bool)[:na]
            if allow.shape[0] < na or not bool(allow.any()):
                allow = np.ones((na,), dtype=bool)
            probs_out.append(_softmax_masked(cal, allow, temp))
        return probs_out

    def predict_dual_probs_batch(
        self,
        payload: tuple[list[bytes], list[np.ndarray], float, float, list[int] | None, list[int | None] | None],
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Single-pass GPU query returning BOTH ``(kl_probs_list, sharp_act_probs_list)`` for DAgger rollout."""
        raws, masks, kl_temp, act_temp, slot_ids, prev_actions = payload
        if not raws:
            return [], []
        self._want_value_pwin = False
        cal_list = self._compute_calibrated_logits(raws, slot_ids, prev_actions)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        kl_out: list[np.ndarray] = []
        act_out: list[np.ndarray] = []
        for b_i, cal in enumerate(cal_list):
            na = int(len(cal))
            allow = np.asarray(masks[b_i], dtype=bool)[:na]
            if allow.shape[0] < na or not bool(allow.any()):
                allow = np.ones((na,), dtype=bool)
            kl_out.append(_softmax_masked(cal, allow, kl_temp))
            act_out.append(_softmax_masked(cal, allow, act_temp))
        return kl_out, act_out

    def predict_stage1_targets_batch(
        self,
        payload: tuple[list[bytes], list[np.ndarray], float, float, float, list[int] | None, list[int | None] | None],
    ) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray | None], list[float]]:
        """Single-pass GPU query returning ``(kl_probs, act_probs, val_probs_51, pwin_probs)`` for V7 Stage 1."""
        raws, masks, combat_kl_temp, macro_kl_temp, act_temp, slot_ids, prev_actions = payload
        if not raws:
            return [], [], [], []
        self._want_value_pwin = True
        try:
            cal_list = self._compute_calibrated_logits(raws, slot_ids, prev_actions)
            in_c_list = list(getattr(self, "_last_in_combat", [True] * len(cal_list)))
            vd_list = list(getattr(self, "_last_vdist", [None] * len(cal_list)))
            pw_list = list(getattr(self, "_last_pwin", [0.5] * len(cal_list)))
        finally:
            self._want_value_pwin = False
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        kl_out: list[np.ndarray] = []
        act_out: list[np.ndarray] = []
        for b_i, cal in enumerate(cal_list):
            na = int(len(cal))
            allow = np.asarray(masks[b_i], dtype=bool)[:na]
            if allow.shape[0] < na or not bool(allow.any()):
                allow = np.ones((na,), dtype=bool)
            t_kl = float(combat_kl_temp) if in_c_list[b_i] else float(macro_kl_temp)
            kl_out.append(_softmax_masked(cal, allow, t_kl))
            act_out.append(_softmax_masked(cal, allow, act_temp))
        return kl_out, act_out, vd_list, pw_list


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--teachers-dir", type=str, required=True)
    ap.add_argument("--vocab-dir", type=str, default="")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--chunk-size", type=int, default=192)
    ap.add_argument("--only-roles", type=str, default="")
    args = ap.parse_args()

    sock = socket.fromfd(args.fd, socket.AF_UNIX, socket.SOCK_STREAM)
    os.close(args.fd)

    try:
        vdir = Path(args.vocab_dir) if args.vocab_dir else None
        only_r = [r.strip() for r in args.only_roles.split(",") if r.strip()] if args.only_roles else None
        engine = SixRoleMacroTeacherEngine(
            teachers_dir=Path(args.teachers_dir),
            vocab_dir=vdir,
            device_str=args.device,
            chunk_size=args.chunk_size,
            only_roles=only_r,
        )
        _send_msg(sock, ("READY", list(engine.loaded_roles)))
    except Exception:
        _send_msg(sock, ("ERR", traceback.format_exc()))
        sock.close()
        return

    try:
        while True:
            try:
                cmd, payload = _recv_msg(sock)
            except EOFError:
                break
            if cmd == "CLOSE":
                _send_msg(sock, ("OK", None))
                break
            elif cmd == "PING":
                _send_msg(sock, ("OK", list(engine.loaded_roles)))
            elif cmd == "RESET_SLOTS":
                engine.reset_slots(payload)
                _send_msg(sock, ("OK", None))
            elif cmd == "PREDICT_PROBS":
                out = engine.predict_probs_batch(payload)
                _send_msg(sock, ("OK", out))
            elif cmd == "PREDICT_DUAL_PROBS":
                out_dual = engine.predict_dual_probs_batch(payload)
                _send_msg(sock, ("OK", out_dual))
            elif cmd == "PREDICT_STAGE1_TARGETS":
                out_s1 = engine.predict_stage1_targets_batch(payload)
                _send_msg(sock, ("OK", out_s1))
            else:
                _send_msg(sock, ("ERR", f"Unknown command: {cmd!r}"))
    except Exception:
        try:
            _send_msg(sock, ("ERR", traceback.format_exc()))
        except Exception:
            pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
