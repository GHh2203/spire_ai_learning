"""真引擎原生 Linux fork(2) + MODE_RESAMPLE (零暗牌作弊) Boss 战门控 CVaR 信念搜索器.

核心原理:
1. 门控零开销 (Gated Search):
   - 常规楼层 / 唯一合法动作 / 策略极度确信 (top1_prob >= prob_gate) 时: 0 次 fork, 直接贪心极速落子.
   - 进入 Boss 战 (RoomType == Boss) 或高危战斗回合, 且候选动作存在分歧时: 触发 Linux fork(2) 写时复制信念搜索.
2. 公平重采样 + 公共随机数 (Fair-Play MODE_RESAMPLE + Common Random Numbers):
   - 从独立的 SplitMix64 流生成 U 个合法暗抽牌堆重排宇宙种子 (绝不读取父进程真实暗牌顺序).
   - 对策略网络选出的 Top-M 候选动作 (a_0, ..., a_{M-1}), 一次性通过单条 FORK 指令拉起 K = M * U 个子进程,
     令所有候选动作面对完全相同的 U 个平行抽牌宇宙 (方差骤降).
3. GPU 批量推演 + CVaR 尾部风险规避评分:
   - K 个子进程通过 AF_UNIX 套接字并发推进 H 步 (或直至收到 MSG_FIGHT_END 战斗结算帧),
     每一步在 RTX 5070 Ti 上合批执行 bf16 推理.
   - 对每个候选动作统计 U 个宇宙的战斗存活/血量/胜率效用分布, 按
       Score(a_m) = (1 - cvar_weight) * Mean(R_m) + cvar_weight * CVaR_alpha(R_m) + prior_coef * log_pi(a_m)
     选出既能赢下 Boss 又能规避极端鬼抽暴死的鲁棒最优动作.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
if "spire" not in sys.modules and str(ADVISOR_SERVER) not in sys.path:
    sys.path.insert(0, str(ADVISOR_SERVER))

from spire.proto import Frame, ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import CMD_MAGIC, FRAME_MAGIC, CreatureCol, CreatureKind, G, H, Kind, MsgType, Result, SeatCol, Table


def _get_advisor_infer() -> Any:
    if str(ADVISOR_SERVER) not in sys.path:
        sys.path.insert(0, str(ADVISOR_SERVER))
    import infer as advisor_infer
    return advisor_infer

# 复用 gym 协议常量 (Search Wire Protocol)
FORK_CMD = 4
MSG_FORKED = 4
MSG_FIGHT_END = 5
HELLO_MAGIC = 0x4B465053  # "SPFK"
HELLO_BYTES = 64
MODE_RESAMPLE = 0
FLAG_DIE_WITH_PARENT = 2
PRACTICE_FLAGS = FLAG_DIE_WITH_PARENT
FIGHT_WON = 1
_U32 = 0xFFFFFFFF
_M64 = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15

SEED_ALPHABET = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
_SEED_INDEX = {c: i for i, c in enumerate(SEED_ALPHABET)}


def seed_to_wire(seed: str) -> int:
    s = seed.upper().replace("O", "0").replace("I", "1").strip()
    if len(s) != 12 or any(c not in _SEED_INDEX for c in s):
        raise ValueError(f"not a 12-character game seed: {seed!r}")
    x = 0
    for c in s:
        x = x * len(SEED_ALPHABET) + _SEED_INDEX[c]
    return x


def splitmix64(x: int) -> int:
    z = x & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


class FairSeedStream:
    """独立于父局种子的 SplitMix64 随机数流 (严守 Fair-Play 零暗牌泄露规范)."""

    def __init__(self, seed: int = 20261211) -> None:
        self.seed = seed & _M64
        self.n = 0

    def next_u64(self) -> int:
        self.n += 1
        return splitmix64(self.seed + self.n * _GOLDEN)


def encode_fork_cmd(step_id: int, seeds: Sequence[int], tag: int, sock_path: str, mode: int = MODE_RESAMPLE) -> bytes:
    n = len(seeds)
    p = sock_path.encode("utf-8")
    if not (1 <= len(p) <= 107):
        raise ValueError(f"AF_UNIX path length out of range: {sock_path!r}")
    body = struct.pack("<8i", CMD_MAGIC, FORK_CMD, step_id, n, mode, tag, len(p), PRACTICE_FLAGS)
    body += b"".join(struct.pack("<II", s & _U32, (s >> 32) & _U32) for s in seeds)
    body += p + b"\0" * ((-len(p)) % 4)
    return struct.pack("<I", len(body)) + body


def wire_msg_type(payload: bytes) -> int:
    magic, _, mt = struct.unpack_from("<3i", payload, 0)
    if (magic & _U32) != FRAME_MAGIC:
        raise RuntimeError(f"bad frame magic 0x{magic & _U32:08X}")
    return int(mt)


def parse_hello_msg(payload: bytes) -> tuple[int, int, int]:
    """返回 (child_pid, tag, child_index)."""
    if len(payload) != HELLO_BYTES:
        raise RuntimeError(f"expected HELLO {HELLO_BYTES}B, got {len(payload)}B")
    w = struct.unpack_from("<10iII4i", payload, 0)
    if (w[0] & _U32) != HELLO_MAGIC:
        raise RuntimeError(f"bad HELLO magic 0x{w[0] & _U32:08X}")
    return int(w[2]), int(w[4]), int(w[5])


def parse_fight_end_msg(payload: bytes) -> dict[str, Any]:
    """解析 MSG_FIGHT_END 战斗结算包: 返回胜负、结束血量比与存活状态."""
    w = struct.unpack_from("<12i", payload, 16 * 4)
    outcome = int(w[2])
    n_seats = int(w[3])
    terminal_follows = int(w[4])
    s = struct.unpack_from(f"<{10 * n_seats}i", payload, 28 * 4)
    hp_end = max(0, int(s[0]))
    max_hp_end = max(1, int(s[1]))
    alive_end = int(s[2])
    hp_fork = max(0, int(s[3]))
    return {
        "outcome": outcome,
        "won": outcome == FIGHT_WON and alive_end > 0,
        "terminal_follows": bool(terminal_follows),
        "hp_end": hp_end,
        "max_hp_end": max_hp_end,
        "hp_ratio": min(1.0, hp_end / max_hp_end),
        "hp_delta_ratio": (hp_end - hp_fork) / max_hp_end,
        "alive_end": alive_end > 0,
    }


def recv_exact(sock: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None if len(buf) == 0 else bytes(buf)
        buf.extend(chunk)
    return bytes(buf)


def recv_sock_msg(sock: socket.socket) -> bytes | None:
    hdr = recv_exact(sock, 4)
    if hdr is None or len(hdr) < 4:
        return None
    (ln,) = struct.unpack("<I", hdr)
    payload = recv_exact(sock, ln)
    if payload is None or len(payload) < ln:
        return None
    return payload


def compute_cvar_action_scores(
    returns_matrix: np.ndarray,
    prior_log_probs: np.ndarray,
    *,
    cvar_alpha: float = 0.5,
    cvar_weight: float = 0.60,
    prior_coef: float = 0.04,
) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """根据 (M, U) 平行宇宙回报矩阵计算每个候选动作的 CVaR 风险规避综合得分.

    参数:
      returns_matrix: shape (M, U), M 个候选动作在 U 个相同抽牌宇宙下的推演效用值
      prior_log_probs: shape (M,), 策略网络在根节点赋予 M 个候选动作的 log_prob
      cvar_alpha: 最差 alpha 分位比例 (例如 0.5 代表最差一半抽牌宇宙的平均表现)
      cvar_weight: CVaR 尾部风险权重 (0=纯期望值, 1=纯最差尾部)
      prior_coef: 先验策略正则系数 (防止有限采样在近似平局时偏离强先验)

    返回:
      (best_idx_in_candidates, total_scores, mean_scores, cvar_scores)
    """
    if returns_matrix.ndim != 2 or returns_matrix.shape[0] == 0:
        raise ValueError(f"invalid returns_matrix shape: {returns_matrix.shape}")
    m_cand, u_univ = returns_matrix.shape
    k_tail = max(1, int(math.ceil(max(0.05, min(1.0, cvar_alpha)) * u_univ)))
    sorted_r = np.sort(returns_matrix, axis=1)  # 升序: 前 k_tail 列即最差宇宙
    cvar_scores = sorted_r[:, :k_tail].mean(axis=1)
    mean_scores = returns_matrix.mean(axis=1)
    clipped_logp = np.maximum(prior_log_probs.astype(np.float64), -8.0)
    total_scores = (1.0 - cvar_weight) * mean_scores + cvar_weight * cvar_scores + prior_coef * clipped_logp
    best_m = int(np.argmax(total_scores))
    return best_m, total_scores, mean_scores, cvar_scores


@dataclass
class BossSearchConfig:
    top_m: int = 3
    num_universes: int = 4
    rollout_horizon: int = 28
    prob_gate: float = 0.90  # top1 概率低于该阈值时才触发分叉搜索 (确信步直接贪心)
    min_second_prob: float = 0.04  # 第二候选概率太低时不浪费搜索预算
    cvar_alpha: float = 0.50
    cvar_weight: float = 0.60
    prior_coef: float = 0.04
    boss_only: bool = True
    elite_low_hp_gate: float = 0.45  # 若 boss_only=False, 精英战血量低于此比例也启用搜索


def clone_game_trackers(st: Any) -> Any:
    adv = _get_advisor_infer()
    hist_copy = None if st.history is None else st.history.fork()
    cyc_copy = adv._snapshot_cycle(st.cycle)
    if cyc_copy is not None and st.cycle is not None:
        cyc_copy.observed = st.cycle.observed
        cyc_copy.active_bans = st.cycle.active_bans
        cyc_copy.status = st.cycle.status
        cyc_copy.rule_row = st.cycle.rule_row
        cyc_copy.rule_class = st.cycle.rule_class
    return adv.GameTrackers(history=hist_copy, cycle=cyc_copy)


def extract_seat0_hp_ratio(fr: Frame) -> float:
    seats = fr.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > 0:
        hp = max(0, int(seats[0, int(SeatCol.HP)]))
        mhp = max(1, int(seats[0, int(SeatCol.MAX_HP)]))
        return min(1.0, hp / mhp)
    return 0.0


def extract_room_and_foes(fr: Frame, vocab: Any) -> tuple[str, list[str]]:
    room_name = ""
    if len(fr.gvals) > int(G.ROOM_TYPE):
        rid = int(fr.gvals[int(G.ROOM_TYPE)])
        rcat = vocab.categories.get("enum:RoomType")
        if rcat is not None and 0 <= rid < len(rcat.entries):
            room_name = rcat.entries[rid]
    foes: list[str] = []
    creatures = fr.tables[int(Table.CREATURES)]
    if creatures is not None and len(creatures) > 0:
        mcat = vocab.categories.get("creature_model") or vocab.categories.get("monster")
        for row in creatures:
            kind = int(row[int(CreatureCol.KIND)])
            alive = int(row[int(CreatureCol.ALIVE)])
            if kind not in (int(CreatureKind.PLAYER), int(CreatureKind.PET)) and alive:
                mid = int(row[int(CreatureCol.MODEL_ID)])
                if mcat is not None and 0 <= mid < len(mcat.entries):
                    foes.append(mcat.entries[mid])
                else:
                    foes.append(f"ID_{mid}")
    return room_name, foes


def should_trigger_boss_search(
    fr: Frame,
    logits: np.ndarray,
    vocab: Any,
    cfg: BossSearchConfig,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """判定当前帧是否触发 Linux fork(2) CVaR 信念搜索, 并返回 (trigger, cand_actions, cand_log_probs)."""
    finite_idx = np.flatnonzero(np.isfinite(logits))
    if len(finite_idx) < 2:
        return False, finite_idx, np.zeros(len(finite_idx), dtype=np.float64)

    in_combat = bool(fr.gvals[G.IN_COMBAT]) if len(fr.gvals) > int(G.IN_COMBAT) else False
    kind = int(fr.gvals[G.KIND]) if len(fr.gvals) > int(G.KIND) else 0
    if not in_combat or kind not in (int(Kind.COMBAT), int(Kind.CARD_SELECT)):
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    room_name, _ = extract_room_and_foes(fr, vocab)
    is_boss = "Boss" in room_name
    is_low_hp_elite = (not cfg.boss_only) and ("Elite" in room_name) and (extract_seat0_hp_ratio(fr) <= cfg.elite_low_hp_gate)
    if not (is_boss or is_low_hp_elite):
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    # 计算合法动作 softmax 概率与 log_prob
    lg_legal = logits[finite_idx].astype(np.float64)
    lg_shift = lg_legal - np.max(lg_legal)
    exp_lg = np.exp(lg_shift)
    probs = exp_lg / np.sum(exp_lg)
    log_probs = lg_shift - math.log(float(np.sum(exp_lg)))

    order = np.argsort(-probs)
    top1_p = float(probs[order[0]])
    top2_p = float(probs[order[1]])
    if top1_p >= cfg.prob_gate or top2_p < cfg.min_second_prob:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    keep = [order[0]]
    for r in order[1 : cfg.top_m]:
        if float(probs[r]) >= cfg.min_second_prob:
            keep.append(r)
    if len(keep) < 2:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    cand_actions = finite_idx[np.array(keep, dtype=np.int64)]
    cand_logp = log_probs[np.array(keep, dtype=np.int64)]
    return True, cand_actions, cand_logp


class RealEngineBossCVaRSearcher:
    """驱动原生 Linux SpireHost.dll (--serve --search) 的在线 Boss 战 CVaR 信念搜索器."""

    def __init__(
        self,
        model: Any,
        *,
        dotnet_bin: str = "/home/gaohan/.dotnet9/dotnet",
        host_dll: str = "/home/gaohan/spire_host_linux/release/SpireHost.dll",
        game_dir: str = "/home/gaohan/spire_host_linux/game",
        cfg: BossSearchConfig | None = None,
        seed_stream_init: int = 20261211,
    ) -> None:
        self.m = model
        self.cfg = cfg or BossSearchConfig()
        self.seed_stream = FairSeedStream(seed_stream_init)
        self.tag_counter = 0

        self.sock_path = f"/tmp/spire-cvar-{os.getpid()}-{int(time.time()*1000)%100000}.sock"
        if os.path.exists(self.sock_path):
            os.unlink(self.sock_path)
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind(self.sock_path)
        self.listener.listen(64)
        self.listener.settimeout(20.0)

        host_env = {
            **os.environ,
            "SPIREHOST_GAME_DIR": game_dir,
            "DOTNET_EnableWriteXorExecute": "0",
            "DOTNET_TieredCompilation": "0",
            "DOTNET_TC_QuickJit": "0",
            "DOTNET_GCConserveMemory": "9",
            "DOTNET_EnableDiagnostics": "0",
            "DOTNET_PROCESSOR_COUNT": "2",
        }
        self.proc = subprocess.Popen(
            [dotnet_bin, host_dll, "--serve", "--search"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )

    def close(self) -> None:
        try:
            if self.proc.stdin:
                write_message(self.proc.stdin, encode_quit())
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()
        try:
            self.listener.close()
        except Exception:
            pass
        if os.path.exists(self.sock_path):
            try:
                os.unlink(self.sock_path)
            except OSError:
                pass

    def _parent_call(self, msg: bytes) -> bytes:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        write_message(self.proc.stdin, msg)
        raw = read_message(self.proc.stdout)
        if raw is None:
            err_txt = ""
            if self.proc.stderr is not None:
                try:
                    err_txt = self.proc.stderr.read().decode("utf-8", errors="replace")[-1200:]
                except Exception:
                    pass
            raise EOFError(f"Search SpireHost EOF (rc={self.proc.poll()}): {err_txt}")
        return raw

    def evaluate_candidates_via_fork(
        self,
        parent_frame: Frame,
        parent_state: Any,
        parent_sample: Any,
        cand_actions: np.ndarray,
        cand_log_probs: np.ndarray,
    ) -> dict[str, Any]:
        """在父进程当前 step_id 处一次性 fork M*U 个平行重采样宇宙并返回 CVaR 最优动作."""
        m_cand = len(cand_actions)
        u_univ = self.cfg.num_universes
        total_k = m_cand * u_univ
        self.tag_counter += 1
        tag = self.tag_counter

        # 生成 U 个宇宙种子, 并按 (cand_0..M-1) x (univ_0..U-1) 组装 Common Random Numbers 种子表
        univ_seeds = [self.seed_stream.next_u64() for _ in range(u_univ)]
        fork_seeds: list[int] = []
        child_meta: list[tuple[int, int]] = []  # index -> (m_idx, u_idx)
        for m_i in range(m_cand):
            for u_i in range(u_univ):
                fork_seeds.append(univ_seeds[u_i])
                child_meta.append((m_i, u_i))

        t_fork0 = time.perf_counter()
        raw_reply = self._parent_call(
            encode_fork_cmd(parent_frame.step_id, fork_seeds, tag=tag, sock_path=self.sock_path, mode=MODE_RESAMPLE)
        )
        mt = wire_msg_type(raw_reply)
        if mt != MSG_FORKED:
            # 比如刚好处于非战斗瞬间被拒绝 (FORK_REFUSED), 安全退回贪心先验
            return {
                "chosen_action": int(cand_actions[0]),
                "overrode_greedy": False,
                "fork_refused": True,
                "fork_ms": round((time.perf_counter() - t_fork0) * 1000.0, 2),
            }

        # 接收 total_k 个子进程的 AF_UNIX 连接 + HELLO + 首帧 OBS
        socks: list[socket.socket | None] = [None] * total_k
        child_frames: list[Frame | None] = [None] * total_k
        child_states: list[Any] = [clone_game_trackers(parent_state) for _ in range(total_k)]
        returns_mat = np.zeros((m_cand, u_univ), dtype=np.float64)
        done_flags = [False] * total_k

        try:
            for _ in range(total_k):
                conn, _ = self.listener.accept()
                conn.settimeout(15.0)
                hello_raw = recv_sock_msg(conn)
                if hello_raw is None:
                    conn.close()
                    raise RuntimeError("fork child closed before HELLO")
                _pid, h_tag, c_idx = parse_hello_msg(hello_raw)
                if h_tag != tag or not (0 <= c_idx < total_k):
                    conn.close()
                    raise RuntimeError(f"unexpected child HELLO tag={h_tag} idx={c_idx}")
                first_raw = recv_sock_msg(conn)
                if first_raw is None:
                    conn.close()
                    raise RuntimeError(f"fork child {c_idx} closed before initial OBS")
                socks[c_idx] = conn
                child_frames[c_idx] = parse_frame(first_raw)

            fork_ms = (time.perf_counter() - t_fork0) * 1000.0

            # 第一步: 在每个平行宇宙的根决策帧上立即执行对应的候选动作 a_m!
            for c_idx in range(total_k):
                m_i, u_i = child_meta[c_idx]
                act = int(cand_actions[m_i])
                c_fr = child_frames[c_idx]
                c_st = child_states[c_idx]
                assert c_fr is not None and socks[c_idx] is not None
                # 同步记录根节点历史与防循环状态
                if c_st.history is not None:
                    c_st.history.record(c_fr, parent_sample, act)
                if c_st.cycle is not None:
                    c_st.cycle.record(c_fr, act)
                socks[c_idx].sendall(encode_step(c_fr.step_id, act))

            # 读取第一步响应并进入深度 H 批量推演循环
            for depth in range(self.cfg.rollout_horizon):
                active_indices: list[int] = []
                batch_frames: list[Frame] = []
                batch_states: list[Any] = []

                for c_idx in range(total_k):
                    if done_flags[c_idx]:
                        continue
                    conn = socks[c_idx]
                    assert conn is not None
                    msg = recv_sock_msg(conn)
                    if msg is None:
                        done_flags[c_idx] = True
                        continue
                    m_type = wire_msg_type(msg)
                    m_i, u_i = child_meta[c_idx]
                    if m_type == MSG_FIGHT_END:
                        fe = parse_fight_end_msg(msg)
                        # FIGHT_END 后紧跟一帧 (战后 OBS 或 TERMINAL), 读完再优雅关闭连接
                        follow_raw = recv_sock_msg(conn)
                        post_pwin = 0.0
                        if follow_raw is not None and wire_msg_type(follow_raw) == int(MsgType.OBS):
                            post_fr = parse_frame(follow_raw)
                            _, _, pw_arr, _ = self.m.forward_batch_with_trunk(
                                [post_fr], [child_states[c_idx]], want_g=False, use_bf16=True, mutate_states=False
                            )
                            post_pwin = float(pw_arr[0])
                        elif fe["won"]:
                            post_pwin = 1.0
                        # 战斗胜负占主导权重 (1.0), 叠加存活血量比例 (0.35) 与全局通关胜率估值 (0.45)
                        if fe["won"]:
                            returns_mat[m_i, u_i] = 1.0 + 0.35 * fe["hp_ratio"] + 0.45 * post_pwin
                        else:
                            returns_mat[m_i, u_i] = -1.0 + 0.15 * fe["hp_ratio"]
                        done_flags[c_idx] = True
                    else:
                        fr_next = parse_frame(msg)
                        if fr_next.is_terminal:
                            won_run = int(fr_next.result) == int(Result.WIN)
                            returns_mat[m_i, u_i] = 1.80 if won_run else -1.0
                            done_flags[c_idx] = True
                        else:
                            child_frames[c_idx] = fr_next
                            active_indices.append(c_idx)
                            batch_frames.append(fr_next)
                            batch_states.append(child_states[c_idx])

                if not active_indices:
                    break

                # 在 RTX 5070 Ti 上单次合批执行所有活跃平行宇宙的 bf16 前向推理!
                acts, _, pwin_arr, _, samps = self.m.forward_batch_with_trunk(
                    batch_frames,
                    batch_states,
                    want_g=False,
                    use_bf16=True,
                    mutate_states=True,
                    return_samples=True,
                )

                is_last_step = depth == (self.cfg.rollout_horizon - 1)
                for b_pos, c_idx in enumerate(active_indices):
                    m_i, u_i = child_meta[c_idx]
                    fr_cur = batch_frames[b_pos]
                    if is_last_step:
                        # 到达推演视界上限 H: 用模型校准 pwin + 实时存活血量比例 Bootstrap 叶子效用!
                        hp_r = extract_seat0_hp_ratio(fr_cur)
                        pw = float(pwin_arr[b_pos])
                        returns_mat[m_i, u_i] = (2.0 * pw - 0.35) + 0.35 * hp_r
                        done_flags[c_idx] = True
                    else:
                        act_next = int(acts[b_pos])
                        st_cur = batch_states[b_pos]
                        if st_cur.history is not None:
                            st_cur.history.record(fr_cur, samps[b_pos], act_next)
                        if st_cur.cycle is not None:
                            st_cur.cycle.record(fr_cur, act_next)
                        conn = socks[c_idx]
                        assert conn is not None
                        conn.sendall(encode_step(fr_cur.step_id, act_next))

        finally:
            for conn in socks:
                if conn is not None:
                    try:
                        conn.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        conn.close()
                    except OSError:
                        pass

        best_m, total_scores, mean_scores, cvar_scores = compute_cvar_action_scores(
            returns_mat,
            cand_log_probs,
            cvar_alpha=self.cfg.cvar_alpha,
            cvar_weight=self.cfg.cvar_weight,
            prior_coef=self.cfg.prior_coef,
        )
        chosen_act = int(cand_actions[best_m])
        greedy_act = int(cand_actions[0])
        return {
            "chosen_action": chosen_act,
            "greedy_action": greedy_act,
            "overrode_greedy": chosen_act != greedy_act,
            "fork_refused": False,
            "fork_ms": round(fork_ms, 2),
            "search_total_ms": round((time.perf_counter() - t_fork0) * 1000.0, 2),
            "candidates": [int(a) for a in cand_actions.tolist()],
            "mean_scores": [round(float(x), 4) for x in mean_scores.tolist()],
            "cvar_scores": [round(float(x), 4) for x in cvar_scores.tolist()],
            "total_scores": [round(float(x), 4) for x in total_scores.tolist()],
        }

    def play_episode(self, seed_str: str, *, character: str = "DEFECT", ascension: int = 10, enable_search: bool = True) -> dict[str, Any]:
        """完整打完一局真实 sts2.dll A10 游戏 (可选开启/关闭 Boss 战 CVaR 搜索以做严格同种子 A/B 对比)."""
        cid = int(self.m.vocab.id("character", character))
        raw0 = self._parent_call(
            encode_reset(
                ResetCmd(
                    characters=(cid,),
                    ascension=ascension,
                    seed=seed_to_wire(seed_str),
                    flags=int(self.m.reset_flags),
                )
            )
        )
        fr = parse_frame(raw0)
        st = self.m.make_trackers()

        decisions = 0
        searches_triggered = 0
        greedy_overrides = 0
        fork_ms_list: list[float] = []
        last_floor = 0
        last_room = ""
        last_foes: list[str] = []
        t0 = time.time()

        while not fr.is_terminal:
            if len(fr.gvals) > int(G.TOTAL_FLOOR):
                last_floor = int(fr.gvals[int(G.TOTAL_FLOOR)])
            rm, foes = extract_room_and_foes(fr, self.m.vocab)
            if rm:
                last_room = rm
            if foes:
                last_foes = foes

            acts, logits_list, _, _, samps = self.m.forward_batch_with_trunk(
                [fr],
                [st],
                want_g=False,
                use_bf16=True,
                mutate_states=True,
                return_samples=True,
            )
            chosen = int(acts[0])
            lg = logits_list[0]
            samp = samps[0]

            if enable_search:
                trig, cand_acts, cand_logp = should_trigger_boss_search(fr, lg, self.m.vocab, self.cfg)
                if trig:
                    s_res = self.evaluate_candidates_via_fork(fr, st, samp, cand_acts, cand_logp)
                    if not s_res.get("fork_refused", False):
                        searches_triggered += 1
                        fork_ms_list.append(float(s_res["fork_ms"]))
                        chosen = int(s_res["chosen_action"])
                        if s_res["overrode_greedy"]:
                            greedy_overrides += 1

            if st.history is not None:
                st.history.record(fr, samp, chosen)
            if st.cycle is not None:
                st.cycle.record(fr, chosen)

            decisions += 1
            raw_next = self._parent_call(encode_step(fr.step_id, chosen))
            fr = parse_frame(raw_next)

        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else last_floor
        if fl <= 0:
            fl = last_floor
        won = int(fr.result) == int(Result.WIN)
        return {
            "seed": seed_str,
            "enable_search": enable_search,
            "win": won,
            "floor": fl,
            "decisions": decisions,
            "room_type": last_room,
            "foes": last_foes,
            "bosses_won": int(fr.gvals[G.BOSSES_WON]) if len(fr.gvals) > int(G.BOSSES_WON) else 0,
            "elites_won": int(fr.gvals[G.ELITES_WON]) if len(fr.gvals) > int(G.ELITES_WON) else 0,
            "searches_triggered": searches_triggered,
            "greedy_overrides": greedy_overrides,
            "mean_fork_ms": round(float(np.mean(fork_ms_list)), 2) if fork_ms_list else 0.0,
            "elapsed_s": round(time.time() - t0, 2),
        }


def main() -> None:
    ap = argparse.ArgumentParser(description="真引擎原生 Linux fork(2) MODE_RESAMPLE Boss 战 CVaR 信念搜索评测")
    ap.add_argument("--checkpoint", type=str, default="training_project/checkpoints/DEFECT-S48-v31332-ema.pt")
    ap.add_argument("--seeds", type=str, nargs="*", default=[], help="指定测试种子列表")
    ap.add_argument("--from-loss-report", type=str, default="", help="自动从此前盲测 JSON 读取所有 Boss 战败局种子")
    ap.add_argument("--top-m", type=int, default=3)
    ap.add_argument("--universes", type=int, default=4)
    ap.add_argument("--horizon", type=int, default=28)
    ap.add_argument("--cvar-alpha", type=float, default=0.50)
    ap.add_argument("--cvar-weight", type=float, default=0.60)
    ap.add_argument("--include-low-hp-elites", action="store_true")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=str, default="training_project/results_5070ti/real_sts2_boss_cvar_search_report.json")
    args = ap.parse_args()

    ckpt_path = (REPO_ROOT / args.checkpoint).resolve()
    advisor_infer = _get_advisor_infer()
    eng = advisor_infer.AdvisorEngine(ckpt_path, device=args.device, ux_guard=False)
    m = eng.model

    target_seeds: list[str] = list(args.seeds)
    if args.from_loss_report:
        rep_p = (REPO_ROOT / args.from_loss_report).resolve()
        rep_data = json.loads(rep_p.read_text(encoding="utf-8"))
        for item in rep_data.get("loss_episodes", []):
            rm = str(item.get("room_type", ""))
            if "Boss" in rm or (args.include_low_hp_elites and "Elite" in rm):
                if item["seed"] not in target_seeds:
                    target_seeds.append(item["seed"])

    if not target_seeds:
        # 默认包含 v2.1 50 局盲测解剖出的全部 7 局 Boss 战死因种子 (含 5 局 49 层双 Boss 决胜局!)
        target_seeds = [
            "DUFB72HE270Y",
            "XB83R5WP3FS7",
            "SRL6Z5J01Z99",
            "2KE42QMDVGH1",
            "NB09UT5QJH9T",
            "5JAA0KYB0HX4",
            "CFZRASXD751C",
        ]

    cfg = BossSearchConfig(
        top_m=args.top_m,
        num_universes=args.universes,
        rollout_horizon=args.horizon,
        cvar_alpha=args.cvar_alpha,
        cvar_weight=args.cvar_weight,
        boss_only=not args.include_low_hp_elites,
    )

    searcher = RealEngineBossCVaRSearcher(m, cfg=cfg)
    paired_results: list[dict[str, Any]] = []
    t0 = time.time()
    try:
        for idx, sd in enumerate(target_seeds, 1):
            base_ep = searcher.play_episode(sd, enable_search=False)
            cvar_ep = searcher.play_episode(sd, enable_search=True)
            rescued = (not base_ep["win"]) and cvar_ep["win"]
            regressed = base_ep["win"] and (not cvar_ep["win"])
            print(
                f"[{idx}/{len(target_seeds)}] seed={sd} | "
                f"Greedy: {'WIN ' if base_ep['win'] else 'LOSS'} (floor={base_ep['floor']}, {base_ep['foes']}) -> "
                f"Boss-CVaR: {'WIN ' if cvar_ep['win'] else 'LOSS'} (floor={cvar_ep['floor']}, "
                f"searches={cvar_ep['searches_triggered']}, overrides={cvar_ep['greedy_overrides']}, "
                f"fork_ms={cvar_ep['mean_fork_ms']}ms) "
                f"{'*** RESCUED! ***' if rescued else ''}",
                flush=True,
            )
            paired_results.append(
                {
                    "seed": sd,
                    "greedy": base_ep,
                    "boss_cvar_search": cvar_ep,
                    "rescued": rescued,
                    "regressed": regressed,
                }
            )
    finally:
        searcher.close()

    greedy_wins = sum(1 for r in paired_results if r["greedy"]["win"])
    cvar_wins = sum(1 for r in paired_results if r["boss_cvar_search"]["win"])
    rescued_cnt = sum(1 for r in paired_results if r["rescued"])
    regressed_cnt = sum(1 for r in paired_results if r["regressed"])
    fork_ms_vals = [r["boss_cvar_search"]["mean_fork_ms"] for r in paired_results if r["boss_cvar_search"]["mean_fork_ms"] > 0]

    summary = {
        "checkpoint": ckpt_path.name,
        "device": str(m.device),
        "search_config": cfg.__dict__,
        "n_seeds_tested": len(paired_results),
        "greedy_wins": greedy_wins,
        "boss_cvar_wins": cvar_wins,
        "net_rescued_games": cvar_wins - greedy_wins,
        "rescued_seeds": [r["seed"] for r in paired_results if r["rescued"]],
        "regressed_seeds": [r["seed"] for r in paired_results if r["regressed"]],
        "mean_fork_batch_ms": round(float(np.mean(fork_ms_vals)), 2) if fork_ms_vals else 0.0,
        "total_elapsed_s": round(time.time() - t0, 2),
        "paired_results": paired_results,
    }
    out_p = (REPO_ROOT / args.out).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "paired_results"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
