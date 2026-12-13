"""8x NVIDIA H100 分布式 30,000 局 2~4 人 Co-op Router MoE 联合 PPO 训练与每小时自动验收引擎.

核心能力:
  1. 底层按座位职业硬路由至 5 个官方满级专职模型 (DEFECT 12层 + IRONCLAD/SILENT/REGENT/NECROBINDER 8层, 统一 d_model=384);
  2. 顶层 8 卡 DDP 同步训练 CoopRouterMoE (~5.4M 参数): 同回合先后手调度 + 跨队友动作指针残差 + 51-Bin HL-Gauss 团队价值头;
  3. 35% 2P + 35% 3P + 30% 4P 随机全职业混排 + 每局随机座位置换 + 30% 场次混入高温带噪失误队友(屏蔽失误座位策略梯度);
  4. 实时 & 每隔 1.0 小时在 96 局零泄露验证集上自动分布式并行验收三大核心指标:
       - 团队通关率 (Team Win Rate: 总计及 2P / 3P / 4P 分项)
       - 宝箱零撞车率 (Treasure Zero-Collision Rate)
       - 路线一致率 (Map Route Consensus Rate)
  5. 跑满 30,000 局后自动在 360 局独立盲测集 + 96 局带飞失误队友盲测集上对比零样本官方基线并生成完整报告.
"""
from __future__ import annotations

import argparse
import collections
import copy
import datetime
import json
import math
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
for _p in (str(REPO_ROOT), str(ADVISOR_SERVER)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import infer as advisor_infer
import spire.schema as schema_mod
from spire.model import batch_fast_flags_from_encoded
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import ActionCol, CardCol, CreatureCol, G, Kind, MsgType, PotionCol, Result, SeatCol, Table, Verb
from spire.tokenize import Ent, batch_to

from training_project.coop_trainer.build_coop_dataset_splits import (
    ALL_5_CHARS,
    generate_coop_splits,
    load_all_existing_split_seeds,
)
from training_project.coop_trainer.coop_router_moe import (
    CHAR_TO_IDX,
    COOP_CAUSAL_FEATURE_NAMES,
    CoopRewardConfig,
    CoopRouterMoE,
    EpisodeCoopTracker,
    compute_coop_ppo_loss_and_step,
    compute_team_state_potential,
    compute_win_small_deck_bonus,
    ego_canonicalize_frame_for_seat,
    extract_coop_step_features,
    mask_non_ego_tokens_in_batch,
)
from training_project.coop_trainer.elastic_coop_pool import (
    ElasticPoolManager,
    launch_async_elastic_eval,
    poll_async_elastic_eval,
    run_coordinator_elastic_eval,
    run_elastic_helper_loop,
)
from training_project.v2_trainer.real_engine_boss_cvar_search import seed_to_wire
from training_project.v2_trainer.v23_macro_shaped_adapter import UnlimitedFreshSeedStream

# 多座联机 RESET_FLAGS: 官方 Calc6r4 (134216475) | AskEverySeat(64)
# 注意:
#   1. 严禁开启 DeckInCombat(4)! 官方 5 个单人权重 (134216475 & 4 == 0) 在战斗内从未见过 Zone.DECK Token,
#      强开 DeckInCombat 会往每回合灌入 80~140 个分布外 Token 并误触发 FLAG_NONCOMBAT_MACRO! (CoopRouter 由 EpisodeCoopTracker 自动缓存主牌组)
#   2. 严禁开启 OfferUndoEndTurn(128), 否则单人底座未训过 UNDO_END_TURN 会在战斗末无限循环!
MULTISEAT_COOP_FLAG_BITS = 1 << 6
# 4 人局通关约需 3,200~5,800 步决策 (单人通关约 950~1,450 步 x 4 人); 设为 12,000 彻底杜绝 3P/4P 终局被 DECISION_CAP 误判截断判负!
MULTISEAT_MAX_DECISIONS = 12000


def current_rss_mb() -> float:
    # Only the Linux training process needs resource. Evaluation helpers are also used on Windows.
    import resource
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(ru / (1024.0 * 1024.0) if sys.platform == "darwin" else ru / 1024.0, 1)


def calibrate_multiseat_base_logits(
    raw_merged_lg: np.ndarray,
    acts_tbl: Any,
    n_seats: int,
    in_combat: bool,
) -> np.ndarray:
    """跨角色专职模型 END_TURN 对数赔率锚定校准 (保留各座位出牌紧迫度差值, 消除 31-Logit 跨模型零点偏移).

    核心数学原理:
      1. 单座位行动帧 (|active_seats| <= 1): 仅减去全局最大值, argmax 与 softmax 100% 恒等不变;
      2. 多座战斗帧 (AskEverySeat, |active_seats| >= 2):
         以每个座位自身的 `Verb.END_TURN` 得分作为该座位的 0.0 锚点 (`cal[a] = raw[a] - raw[END_TURN_s]`):
         - 既完全消除了 5 个专职模型高达 31 个 Logit 的任意加性偏置 (`DEFECT -22.7` vs `NECROBINDER +8.2`),
         - 又 100% 保留了每个座位出牌相对于结束回合的真实紧迫度/收益差 (例如队友 +8.5 的核心易伤起手牌天然优先于 +0.2 的边缘填充牌, 绝不被 max-centering 抹平为同分 0.0!);
         - 若场上有任一座位存在正收益出牌 (`cal[a] > 0.0, Verb != END_TURN`), 将所有座位的 `END_TURN` 统一延后至 `-2.5`, 防止空手座位抢先锁死回合;
      3. 多座非战斗同时投票帧 (如宝箱/地图): 对每个活跃座位做均值居中 (`raw[a] - mean_s`), 保留座位内偏好锐度并消除跨模型偏置.
    """
    na = int(len(raw_merged_lg))
    cal = np.full((na,), -np.inf, dtype=np.float32)
    if na == 0:
        return cal
    fin = np.isfinite(raw_merged_lg)
    if not bool(fin.any()):
        return cal

    if acts_tbl is None or n_seats <= 1:
        m0 = float(np.max(raw_merged_lg[fin]))
        cal[fin] = (raw_merged_lg[fin] - m0).astype(np.float32)
        return cal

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
        cal[fin] = (raw_merged_lg[fin] - m0).astype(np.float32)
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
        # 注意: 严禁单独下压 END_TURN 得分!
        # 因为以 END_TURN 为 0.0 锚点后:
        #   - 任何队友真正想打的好牌天然满足 cal[card] > 0.0, 已经严格大于所有空手座位的 END_TURN (0.0);
        #   - 而底座判定不该乱用的药水/自伤牌满足 cal[bad] < 0.0, 保持 END_TURN == 0.0 才能守住不乱喝 Boss 药水的底线!
    else:
        for s in active_seats:
            rows = seat_rows[s]
            anchor = float(np.mean(raw_merged_lg[rows]))
            for a_i in rows:
                cal[a_i] = float(raw_merged_lg[a_i]) - anchor

    return cal


class RoleSpecialistPool:
    """加载并管理全部 5 个官方角色的满血专职模型, 按每帧各活跃座位执行主视角 1P 分布对齐 (Ego-1P Canonicalization) 与批量硬路由."""

    def __init__(self, ckpt_paths: Mapping[str, Path], device: str = "cuda", isolate_teammate_tokens: bool = True) -> None:
        self.engines: dict[str, advisor_infer.AdvisorEngine] = {}
        self.models: dict[str, advisor_infer.LoadedModel] = {}
        self.isolate_teammate_tokens = bool(isolate_teammate_tokens)
        for ch in ALL_5_CHARS:
            p = ckpt_paths[ch]
            if not p.is_file():
                raise FileNotFoundError(f"Missing specialist checkpoint for {ch}: {p}")
            eng = advisor_infer.AdvisorEngine(p, device=device, ux_guard=False)
            self.engines[ch] = eng
            self.models[ch] = eng.model
            self.models[ch].net.eval()
            for param in self.models[ch].net.parameters():
                param.requires_grad_(False)

        ref_m = self.models["DEFECT"]
        self.vocab = ref_m.vocab
        self.device = ref_m.device
        self.d_model = int(ref_m.net.config.d_model)
        self.base_reset_flags = int(ref_m.reset_flags)
        self.coop_reset_flags = self.base_reset_flags | MULTISEAT_COOP_FLAG_BITS
        self.char_vocab_ids: dict[str, int] = {
            ch: int(self.vocab.id("character", ch)) for ch in ALL_5_CHARS
        }
        self.id_to_char: dict[int, str] = {v: k for k, v in self.char_vocab_ids.items()}
        self.mend_key_id: int = (
            int(self.vocab["rest_option"].index.get("MEND", -1))
            if "rest_option" in self.vocab.categories
            else -1
        )

    def make_trackers(self) -> Any:
        return self.models["DEFECT"].make_trackers()

    def route_and_forward_batch(
        self,
        frames: Sequence[Any],
        trackers: Sequence[Any],
        cached_seat_g: np.ndarray,  # [M, 4, 384] (in-place updated for seats evaluated on this step)
    ) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[Any]]:
        """主视角 1P 分布对齐 (Ego-Seat Canonicalization + AdaLN 1P Cond + 队友私有 Token 隔离) 批量专职路由推理.

        注意: 本函数内部已完成原帧单次 `st.history.observe(fr)` 与 `st.cycle.observe(fr, orig_samps[j])`,
        调用方选定动作 `chosen` 后仅需执行 `st.cycle.record(fr, chosen)` (切勿重复 observe!).
        """
        m_cnt = len(frames)
        if m_cnt == 0:
            return [], np.zeros((0, 4, self.d_model), dtype=np.float32), np.zeros((0,), dtype=np.float32), []

        ref_m = self.models["DEFECT"]
        enc_orig = ref_m.tok.encode_batch(frames, sort=False)
        orig_samps = enc_orig.samples()
        for j, (fr, st) in enumerate(zip(frames, trackers)):
            if st.history is not None:
                enc_orig.history[j] = st.history.observe(fr)
            if st.cycle is not None:
                st.cycle.observe(fr, orig_samps[j])

        frame_seat_chars: list[list[str]] = []
        # 按职业分组收集 (b_i, seat_s, ego_frame, ego_char_vocab_id), 确保在 enc_ego 中每个职业对应连续区间 [lo:hi]
        char_seat_queries: dict[str, list[tuple[int, int, Any, int]]] = {ch: [] for ch in ALL_5_CHARS}
        per_seat_logits: dict[tuple[int, int], np.ndarray] = {}
        per_seat_g: dict[tuple[int, int], np.ndarray] = {}
        per_seat_pwin: dict[tuple[int, int], float] = {}
        pending_cache_fill: dict[tuple[int, int], tuple[Any, list[int], list[Any]]] = {}

        for b_i, fr in enumerate(frames):
            st_b = trackers[b_i]
            turn_cache: dict[int, dict[str, Any]] = getattr(st_b, "_coop_seat_turn_cache", None)
            if turn_cache is None:
                turn_cache = {}
                setattr(st_b, "_coop_seat_turn_cache", turn_cache)

            g_vec = fr.gvals
            is_plain_combat = (
                len(g_vec) > int(G.COMBAT_ROUND)
                and int(g_vec[G.KIND]) == int(Kind.COMBAT)
                and bool(g_vec[G.IN_COMBAT])
            )
            if not is_plain_combat:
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
            cards_tbl = fr.tables[int(Table.CARDS)] if is_plain_combat else None
            pots_tbl = fr.tables[int(Table.POTIONS)] if is_plain_combat else None
            n_s = min(4, len(seats_tbl)) if seats_tbl is not None else 1
            s_chars: list[str] = []
            for s in range(n_s):
                cid = int(seats_tbl[s, int(SeatCol.CHARACTER_ID)])
                s_chars.append(self.id_to_char.get(cid, "DEFECT"))
            frame_seat_chars.append(s_chars)

            acts_tbl = fr.tables[int(Table.ACTIONS)]
            na_b = int(fr.n_actions)
            needed_seats: list[int] = []
            if acts_tbl is not None and len(acts_tbl) > 0:
                seat_act_rows: list[list[int]] = [[] for _ in range(max(1, n_s))]
                for a_idx, a_row in enumerate(acts_tbl):
                    s_a = int(a_row[int(ActionCol.SEAT)])
                    if 0 <= s_a < n_s:
                        seat_act_rows[s_a].append(a_idx)
                for s in range(n_s):
                    rows_s = seat_act_rows[s]
                    if not rows_s:
                        continue
                    is_cached_endturn_only = (
                        len(rows_s) == 1
                        and int(acts_tbl[rows_s[0], int(ActionCol.VERB)]) == int(Verb.END_TURN)
                        and bool(np.any(cached_seat_g[b_i, s] != 0.0))
                    )
                    if is_cached_endturn_only:
                        continue

                    # 同回合未变动队友 Logit 缓存复用 (当某座位出了一张不影响队友手牌/能量/护甲且未击杀敌人的常规牌时, 跳过其余等待队友的重复 27.86M 前向)
                    if is_plain_combat and seats_tbl is not None and turn_key is not None:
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
                                sig = (vb, 1, int(cr[int(CardCol.CARD_ID)]), int(cr[int(CardCol.UPGRADE_LEVEL)]), int(cr[int(CardCol.ENERGY_COST)]), tg_id, ax_id)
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
                            and bool(np.any(cached_seat_g[b_i, s] != 0.0))
                            and all(sg in cent["sig_to_raw_lg"] for sg in act_sigs)
                        ):
                            reused_lg = np.full((na_b,), -np.inf, dtype=np.float32)
                            smap = cent["sig_to_raw_lg"]
                            for a_idx, sg in zip(rows_s, act_sigs):
                                reused_lg[a_idx] = float(smap[sg])
                            cent["reuse_cnt"] = int(cent["reuse_cnt"]) + 1
                            per_seat_logits[(b_i, s)] = reused_lg
                            per_seat_g[(b_i, s)] = cached_seat_g[b_i, s].copy()
                            per_seat_pwin[(b_i, s)] = float(cent["pwin"])
                            continue

                        pending_cache_fill[(b_i, s)] = (seat_fp, rows_s, act_sigs)

                    needed_seats.append(s)
            elif s_chars:
                needed_seats.append(0)

            if not needed_seats and not any((b_i, s) in per_seat_logits for s in range(n_s)) and s_chars and not bool(np.any(cached_seat_g[b_i, : len(s_chars)] != 0.0)):
                needed_seats.append(0)

            for s in needed_seats:
                ch_s = s_chars[s]
                ego_fr = ego_canonicalize_frame_for_seat(fr, s, self.mend_key_id, schema_mod)
                char_seat_queries[ch_s].append((b_i, s, ego_fr, self.char_vocab_ids[ch_s]))

        ego_frames_all: list[Any] = []
        ego_meta_all: list[tuple[int, int, str, int]] = []
        char_slices: dict[str, tuple[int, int]] = {}
        for ch in ALL_5_CHARS:
            q_list = char_seat_queries[ch]
            lo = len(ego_frames_all)
            for b_i, s, ego_fr, cid_v in q_list:
                ego_frames_all.append(ego_fr)
                ego_meta_all.append((b_i, s, ch, cid_v))
            hi = len(ego_frames_all)
            if hi > lo:
                char_slices[ch] = (lo, hi)

        use_bf16 = self.device.type == "cuda"

        if ego_frames_all:
            enc_ego = ref_m.tok.encode_batch(ego_frames_all, sort=False)
            # 强制 AdaLN / FiLM 条件向量 100% 落在单人已训练权重分布内: cond = [asc, 1, ego_char_vocab_id, 0, 0, 0]
            for k_idx, (b_i, _s, _ch, cid_v) in enumerate(ego_meta_all):
                enc_ego.cond[k_idx, 1] = 1
                enc_ego.cond[k_idx, 2] = cid_v
                enc_ego.cond[k_idx, 3:6] = 0
                enc_ego.history[k_idx] = enc_orig.history[b_i]
            ego_samps = enc_ego.samples()

            with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                for ch, (lo, hi) in char_slices.items():
                    sub_flags = batch_fast_flags_from_encoded(enc_ego, lo, hi, ref_m.tok.layout)
                    batch = ref_m.tok.collate(ego_samps[lo:hi])
                    if self.isolate_teammate_tokens:
                        mask_non_ego_tokens_in_batch(batch, ref_m.tok.layout, Ent, schema_mod)
                    dev_batch = batch_to(batch, self.device, non_blocking=(self.device.type == "cuda"))
                    m_ch = self.models[ch]
                    if hasattr(m_ch.net, "_forward"):
                        out, h_tok, _ = m_ch.net._forward(dev_batch, flags=sub_flags)
                        g_t = h_tok[:, 0, :]
                    else:
                        out = m_ch.net(dev_batch)
                        g_t = torch.zeros((hi - lo, self.d_model), device=self.device)

                    lg_np = out["logits"].detach().float().cpu().numpy()
                    g_np = np.ascontiguousarray(g_t.detach().float().cpu().numpy(), dtype=np.float32)
                    pw_np = torch.sigmoid(out["pwin_logit"].detach().float()).cpu().numpy()
                    pw_np = np.where(np.isfinite(pw_np), pw_np, np.float32(0.5))

                    for loc_j, k_idx in enumerate(range(lo, hi)):
                        b_idx, seat_s, _ch_k, _cid_k = ego_meta_all[k_idx]
                        na_b = int(frames[b_idx].n_actions)
                        lg_vec = np.ascontiguousarray(lg_np[loc_j, :na_b], dtype=np.float32)
                        per_seat_logits[(b_idx, seat_s)] = lg_vec
                        per_seat_g[(b_idx, seat_s)] = g_np[loc_j]
                        pw_val = float(pw_np[loc_j])
                        per_seat_pwin[(b_idx, seat_s)] = pw_val
                        if (b_idx, seat_s) in pending_cache_fill:
                            s_fp, r_s, a_sigs = pending_cache_fill[(b_idx, seat_s)]
                            t_cache = getattr(trackers[b_idx], "_coop_seat_turn_cache", None)
                            if t_cache is not None:
                                t_cache[seat_s] = {
                                    "seat_fp": s_fp,
                                    "reuse_cnt": 0,
                                    "pwin": pw_val,
                                    "sig_to_raw_lg": {sg: float(lg_vec[ai]) for ai, sg in zip(r_s, a_sigs)},
                                }

        base_logits_list: list[np.ndarray] = []
        base_pwin_arr = np.zeros((m_cnt,), dtype=np.float32)

        for b_i, fr in enumerate(frames):
            s_chars = frame_seat_chars[b_i]
            n_s = len(s_chars)
            pw_acc: list[float] = []
            for s in range(n_s):
                if (b_i, s) in per_seat_g:
                    cached_seat_g[b_i, s] = per_seat_g[(b_i, s)]
                    pw_acc.append(per_seat_pwin[(b_i, s)])
            for s in range(n_s, 4):
                cached_seat_g[b_i, s] = 0.0
            base_pwin_arr[b_i] = float(np.mean(pw_acc)) if pw_acc else 0.5

            acts_tbl = fr.tables[int(Table.ACTIONS)]
            na = int(fr.n_actions)
            raw_merged = np.full((na,), -np.inf, dtype=np.float32)
            for a_i in range(na):
                s_a = int(acts_tbl[a_i, int(ActionCol.SEAT)]) if acts_tbl is not None else 0
                if not (0 <= s_a < n_s):
                    s_a = 0
                if (b_i, s_a) in per_seat_logits:
                    raw_merged[a_i] = per_seat_logits[(b_i, s_a)][a_i]
                else:
                    # 被按需跳过的单动作 END_TURN 座位: 原始本座唯一动作得分为 0.0
                    raw_merged[a_i] = 0.0

            # 确保 CycleBan 禁止动作在跳过前向时也 100% 被屏蔽为 -inf
            cyc = trackers[b_i].cycle
            if cyc is not None and getattr(cyc, "active_bans", None):
                rem_valid = int(np.isfinite(raw_merged).sum())
                for b_act in cyc.active_bans:
                    if 0 <= int(b_act) < na and np.isfinite(raw_merged[int(b_act)]) and rem_valid > 1:
                        raw_merged[int(b_act)] = -np.inf
                        rem_valid -= 1

            in_c = bool(fr.gvals[G.IN_COMBAT]) if len(fr.gvals) > int(G.IN_COMBAT) else False
            cal_lg = calibrate_multiseat_base_logits(raw_merged, acts_tbl, n_s, in_c)
            base_logits_list.append(cal_lg)

        return base_logits_list, cached_seat_g.copy(), base_pwin_arr, list(orig_samps)


def _ddp_barrier(is_ddp: bool) -> None:
    if not is_ddp:
        return
    if torch.cuda.is_available() and dist.get_backend() == "nccl":
        dist.barrier(device_ids=[torch.cuda.current_device()])
    else:
        dist.barrier()


def setup_ddp_from_env_or_filestore(out_dir: Path, world_size_arg: int, rank_arg: int) -> tuple[int, int, bool]:
    """支持单卡、torchrun 或 Slurm Job Array 多节点 TCP Rendezvous 自动组网."""
    world_size = int(os.environ.get("WORLD_SIZE", world_size_arg))
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
    elif "SLURM_ARRAY_TASK_ID" in os.environ and world_size > 1:
        rank = int(os.environ["SLURM_ARRAY_TASK_ID"])
    else:
        rank = int(rank_arg)

    if world_size <= 1:
        return 0, 1, False

    if torch.cuda.is_available():
        local_dev = int(os.environ.get("LOCAL_RANK", 0))
        if local_dev >= torch.cuda.device_count():
            local_dev = 0
        torch.cuda.set_device(local_dev)

    backend = "nccl" if torch.cuda.is_available() else "gloo"
    timeout = datetime.timedelta(minutes=45)

    import inspect

    pg_kwargs: dict[str, Any] = {}
    if torch.cuda.is_available() and backend == "nccl" and "device_id" in inspect.signature(dist.init_process_group).parameters:
        pg_kwargs["device_id"] = torch.device(f"cuda:{torch.cuda.current_device()}")

    if "MASTER_ADDR" in os.environ and "MASTER_PORT" in os.environ:
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size, timeout=timeout, **pg_kwargs)
        return rank, world_size, True

    rdv_tag = os.environ.get("COOP_RDV_TAG") or os.environ.get("SLURM_ARRAY_JOB_ID") or "local"
    rdv_file = out_dir / f"ddp_rendezvous_{rdv_tag}.json"
    if rank == 0:
        host_ip = socket.gethostbyname(socket.gethostname())
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("", 0))
            port = int(s.getsockname()[1])
        tmp = out_dir / f"ddp_rendezvous_{rdv_tag}.tmp.{os.getpid()}"
        tmp.write_text(json.dumps({"host": host_ip, "port": port, "ts": time.time()}), encoding="utf-8")
        os.replace(tmp, rdv_file)
        print(f"=== [DDP Rank 0] Published TCP rendezvous at tcp://{host_ip}:{port} ({rdv_file.name}, waiting for {world_size} GPUs) ===", flush=True)
    else:
        t_wait0 = time.time()
        while not rdv_file.is_file():
            if time.time() - t_wait0 > 900:
                raise TimeoutError(f"Rank {rank} timed out waiting for {rdv_file}")
            time.sleep(1.0)

    info = json.loads(rdv_file.read_text(encoding="utf-8"))
    init_url = f"tcp://{info['host']}:{info['port']}"
    dist.init_process_group(backend=backend, init_method=init_url, rank=rank, world_size=world_size, timeout=timeout, **pg_kwargs)
    _ddp_barrier(True)
    if rank == 0:
        print(f"=== [DDP All {world_size} GPUs Connected!] Backend={backend} Master={init_url} ===", flush=True)
    return rank, world_size, True


def sample_coop_episode_spec(rng: np.random.Generator, seed_stream: UnlimitedFreshSeedStream) -> dict[str, Any]:
    """采样一局训练配置: 35% 2P + 35% 3P + 30% 4P, 随机全 5 职业组合与座位置换, 15% 概率混入 1 个适度带噪失误座位."""
    u = float(rng.random())
    n_seats = 2 if u < 0.35 else (3 if u < 0.70 else 4)
    if float(rng.random()) < 0.80:
        chars = list(rng.choice(ALL_5_CHARS, size=n_seats, replace=False))
    else:
        chars = list(rng.choice(ALL_5_CHARS, size=n_seats, replace=True))
    rng.shuffle(chars)
    seed_str, is_hard = seed_stream.next_seed()
    noisy_seat = int(rng.integers(0, n_seats)) if float(rng.random()) < 0.15 else -1
    return {
        "seed": seed_str,
        "n_seats": n_seats,
        "characters": [str(c) for c in chars],
        "ascension": 10,
        "noisy_seat": noisy_seat,
        "is_hard_replay": is_hard,
    }


def evaluate_coop_panel_sharded(
    pool: RoleSpecialistPool,
    router_model: CoopRouterMoE,
    panel: Sequence[Mapping[str, Any]],
    *,
    alpha: float,
    envs: int,
    dotnet: str,
    host_dll: str,
    game_dir: str,
    rank: int = 0,
    world_size: int = 1,
    is_ddp: bool = False,
    label: str = "Val",
) -> dict[str, Any]:
    """将评测面板按 (4P->3P->2P, 职业集合) 排序后均匀分片至全部 8 张 H100 并行跑完, 消除长局拖尾并汇总三大验收指标."""
    sorted_panel = sorted(
        panel,
        key=lambda x: (-int(x.get("n_seats", 2)), tuple(sorted(str(c) for c in x.get("characters", []))), str(x.get("seed", ""))),
    )
    shard = [dict(sorted_panel[idx]) for idx in range(rank, len(sorted_panel), world_size)]
    device = pool.device
    router_model.eval()

    n_workers = max(1, min(envs, max(1, len(shard))))
    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "2",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "1",
    }
    procs = [
        subprocess.Popen(
            [dotnet, host_dll, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            env=host_env,
        )
        for _ in range(n_workers)
    ]

    def send_and_recv(proc: subprocess.Popen, msg: bytes) -> Any:
        assert proc.stdin is not None and proc.stdout is not None
        write_message(proc.stdin, msg)
        raw = read_message(proc.stdout)
        if raw is None:
            raise EOFError(f"SpireHost EOF during {label}")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            raise RuntimeError(f"SpireHost ERROR code={int(fr.gvals[0])} in {label}")
        return fr

    def make_reset_bytes(item: Mapping[str, Any]) -> bytes:
        cids = tuple(pool.char_vocab_ids[str(c)] for c in item["characters"])
        n_s = len(cids)
        flags = pool.coop_reset_flags if n_s > 1 else pool.base_reset_flags
        return encode_reset(
            ResetCmd(
                characters=cids,
                ascension=int(item.get("ascension", 10)),
                view_mode=0,
                view_seat=-1,
                seed=seed_to_wire(str(item["seed"])),
                flags=flags,
                max_decisions=MULTISEAT_MAX_DECISIONS,
            )
        )

    rng_noisy = np.random.default_rng(991023 + rank * 7919)
    local_results: list[dict[str, Any]] = []
    next_i = 0

    act_items: list[dict[str, Any] | None] = [None] * n_workers
    act_frames: list[Any] = [None] * n_workers
    act_trackers: list[Any] = [pool.make_trackers() for _ in range(n_workers)]
    act_coop_tr: list[EpisodeCoopTracker] = [EpisodeCoopTracker() for _ in range(n_workers)]
    act_seat_g = np.zeros((n_workers, 4, pool.d_model), dtype=np.float32)
    act_seat_cids = np.zeros((n_workers, 4), dtype=np.int64)
    h_mac, h_mic = router_model.init_memories(n_workers, device)
    act_steps = [0] * n_workers
    act_floor = [0] * n_workers

    try:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            inits = []
            for w in range(n_workers):
                if next_i < len(shard):
                    it = shard[next_i]
                    next_i += 1
                    act_items[w] = it
                    act_trackers[w] = pool.make_trackers()
                    act_coop_tr[w].reset(len(it["characters"]))
                    act_seat_g[w] = 0.0
                    act_seat_cids[w] = 0
                    for s_i, ch in enumerate(it["characters"]):
                        act_seat_cids[w, s_i] = CHAR_TO_IDX[str(ch)]
                    act_steps[w] = 0
                    act_floor[w] = 0
                    inits.append((w, ex.submit(send_and_recv, procs[w], make_reset_bytes(it))))
            for w, fut in inits:
                act_frames[w] = fut.result()

            while any(it is not None for it in act_items):
                slots: list[int] = []
                obs_f: list[Any] = []
                obs_tr: list[Any] = []
                resets = []

                for w in range(n_workers):
                    it = act_items[w]
                    if it is None:
                        continue
                    fr = act_frames[w]
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else act_floor[w]
                        if fl <= 0:
                            fl = act_floor[w]
                        won = int(fr.result) == int(Result.WIN)
                        coop_m = act_coop_tr[w].summarize_episode_metrics()
                        local_results.append(
                            {
                                "id": it.get("id", it["seed"]),
                                "seed": it["seed"],
                                "n_seats": int(it["n_seats"]),
                                "characters": list(it["characters"]),
                                "noisy_seat": int(it.get("noisy_seat", -1)),
                                "win": won,
                                "floor": fl,
                                "decisions": act_steps[w],
                                **coop_m,
                            }
                        )
                        h_mac[w].zero_()
                        h_mic[w].zero_()
                        if next_i < len(shard):
                            nit = shard[next_i]
                            next_i += 1
                            act_items[w] = nit
                            act_trackers[w] = pool.make_trackers()
                            act_coop_tr[w].reset(len(nit["characters"]))
                            act_seat_g[w] = 0.0
                            act_seat_cids[w] = 0
                            for s_i, ch in enumerate(nit["characters"]):
                                act_seat_cids[w, s_i] = CHAR_TO_IDX[str(ch)]
                            act_steps[w] = 0
                            act_floor[w] = 0
                            resets.append((w, ex.submit(send_and_recv, procs[w], make_reset_bytes(nit))))
                        else:
                            act_items[w] = None
                            act_frames[w] = None
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            act_floor[w] = int(fr.gvals[int(G.TOTAL_FLOOR)])
                        slots.append(w)
                        obs_f.append(fr)
                        obs_tr.append(act_trackers[w])

                for w, fut in resets:
                    act_frames[w] = fut.result()
                if not slots:
                    continue

                sub_g_cache = act_seat_g[slots].copy()
                base_lgs, upd_seat_g, _, samps = pool.route_and_forward_batch(obs_f, obs_tr, sub_g_cache)
                act_seat_g[slots] = upd_seat_g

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

                for j, w in enumerate(slots):
                    fr = obs_f[j]
                    sf, sm, tf, af, a_s, a_t = extract_coop_step_features(fr, pool.vocab, schema_mod, act_coop_tr[w])
                    na = len(base_lgs[j])
                    sf_b[j] = sf
                    sm_b[j] = sm
                    tf_b[j] = tf
                    af_b[j, :na] = af[:na]
                    as_b[j, :na] = a_s[:na]
                    at_b[j, :na] = a_t[:na]
                    am_b[j, :na] = np.isfinite(base_lgs[j])
                    ic_b[j] = bool(fr.gvals[G.IN_COMBAT]) if len(fr.gvals) > int(G.IN_COMBAT) else False

                with torch.inference_mode():
                    out = router_model(
                        torch.from_numpy(upd_seat_g).to(device),
                        torch.from_numpy(act_seat_cids[slots]).to(device),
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
                    h_mac[slots] = out["next_h_macro"]
                    h_mic[slots] = out["next_h_micro"]

                step_futs = []
                for j, w in enumerate(slots):
                    fr = obs_f[j]
                    it = act_items[w]
                    assert it is not None
                    na = len(base_lgs[j])
                    blg = base_lgs[j]
                    fin = np.isfinite(blg)
                    comb = np.where(fin, blg + alpha * delta_np[j, :na], -np.inf)
                    chosen = int(np.argmax(comb)) if bool(fin.any()) else 0

                    # 若该局指定了 noisy_seat (Human-Carry 压力测试) 且当前选定动作/帧属于该座位, 注入高温噪声模拟人类失误
                    noisy_s = int(it.get("noisy_seat", -1))
                    if noisy_s >= 0 and bool(fin.any()):
                        seat_of_ch = int(as_b[j, chosen])
                        if seat_of_ch == noisy_s:
                            noisy_mask = fin & (as_b[j, :na] == noisy_s)
                            if bool(noisy_mask.any()):
                                l_sub = np.where(noisy_mask, blg / 2.2, -1e9)
                                l_sub = l_sub - np.max(l_sub)
                                p_sub = np.exp(np.clip(l_sub, -30, 0)) * noisy_mask.astype(np.float64)
                                p_sub /= max(1e-12, p_sub.sum())
                                chosen = int(rng_noisy.choice(na, p=p_sub))

                    act_coop_tr[w].record_decision_telemetry(fr, chosen, schema_mod)
                    st = obs_tr[j]
                    if st.cycle is not None and samps[j] is not None:
                        st.cycle.record(fr, chosen)
                    act_steps[w] += 1
                    step_futs.append((w, ex.submit(send_and_recv, procs[w], encode_step(fr.step_id, chosen))))

                for w, fut in step_futs:
                    act_frames[w] = fut.result()
    finally:
        q = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q)
                p.wait(timeout=2)
            except Exception:
                p.kill()

    if is_ddp and world_size > 1:
        gathered: list[list[dict[str, Any]]] = [[] for _ in range(world_size)]
        dist.all_gather_object(gathered, local_results)
        all_eps = [ep for sub in gathered for ep in sub]
    else:
        all_eps = local_results

    order_map = {str(it.get("id", it["seed"])): idx for idx, it in enumerate(panel)}
    all_eps.sort(key=lambda x: order_map.get(str(x.get("id", x["seed"])), 999999))
    return summarize_panel_metrics(all_eps)


def summarize_panel_metrics(episodes: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """汇总三大核心验收指标: 团队通关率 (总计 & 2P/3P/4P)、宝箱零撞车率、路线一致率."""
    n_tot = max(1, len(episodes))
    wins = sum(1 for e in episodes if e["win"])
    mean_fl = sum(float(e["floor"]) for e in episodes) / n_tot

    tr_rounds = sum(int(e.get("treasure_rounds", 0)) for e in episodes)
    tr_zerocol = sum(int(e.get("treasure_zero_collision_rounds", 0)) for e in episodes)
    mp_rounds = sum(int(e.get("map_branch_rounds", 0)) for e in episodes)
    mp_cons = sum(int(e.get("map_consensus_rounds", 0)) for e in episodes)

    by_seats: dict[str, Any] = {}
    for ns in (2, 3, 4):
        sub = [e for e in episodes if int(e["n_seats"]) == ns]
        if sub:
            sw = sum(1 for e in sub if e["win"])
            str_r = sum(int(e.get("treasure_rounds", 0)) for e in sub)
            str_z = sum(int(e.get("treasure_zero_collision_rounds", 0)) for e in sub)
            smp_r = sum(int(e.get("map_branch_rounds", 0)) for e in sub)
            smp_c = sum(int(e.get("map_consensus_rounds", 0)) for e in sub)
            by_seats[f"{ns}P"] = {
                "episodes": len(sub),
                "wins": sw,
                "team_win_rate": round(sw / len(sub), 4),
                "treasure_zero_collision_rate": round(str_z / max(1, str_r), 4) if str_r > 0 else 1.0,
                "route_consensus_rate": round(smp_c / max(1, smp_r), 4) if smp_r > 0 else 1.0,
            }

    return {
        "episodes_count": len(episodes),
        "wins": wins,
        "team_win_rate": round(wins / n_tot, 4),
        "mean_floor": round(mean_fl, 2),
        "treasure_rounds": tr_rounds,
        "treasure_zero_collision_rounds": tr_zerocol,
        "treasure_zero_collision_rate": round(tr_zerocol / max(1, tr_rounds), 4) if tr_rounds > 0 else 1.0,
        "map_branch_rounds": mp_rounds,
        "map_consensus_rounds": mp_cons,
        "route_consensus_rate": round(mp_cons / max(1, mp_rounds), 4) if mp_rounds > 0 else 1.0,
        "by_seat_count": by_seats,
        "episodes": list(episodes),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="8x H100 Distributed 30,000-Episode 2~4P Co-op Router MoE Joint PPO")
    ap.add_argument("--splits", type=str, default="training_project/configs/coop_234p_a10_splits.json")
    ap.add_argument("--ckpt-dir", type=str, default="training_project/checkpoints")
    ap.add_argument("--defect-ckpt", type=str, default="DEFECT-s48d12-h15-v104813-ema.pt")
    ap.add_argument("--ironclad-ckpt", type=str, default="IRONCLAD-s49r4-h18-v97070-ema.pt")
    ap.add_argument("--silent-ckpt", type=str, default="SILENT-s59r4-h18-v244774-ema.pt")
    ap.add_argument("--regent-ckpt", type=str, default="REGENT-s58r4-h15-v64618-ema.pt")
    ap.add_argument("--necrobinder-ckpt", type=str, default="NECROBINDER-s50r4-h12-v107696-ema.pt")
    ap.add_argument("--target-episodes", type=int, default=7000, help="8 卡全局累计目标训练局数")
    ap.add_argument("--max-train-hours", type=float, default=90.0)
    ap.add_argument("--episodes-per-rank-update", type=int, default=20, help="每张卡每次 PPO 更新收集局数")
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--minibatch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--action-alpha", type=float, default=0.45)
    ap.add_argument("--combat-temp", type=float, default=0.25, help="战斗微操采样温度 (保持底座战术纪律, 聚焦探索先后手与护航)")
    ap.add_argument("--macro-temp", type=float, default=0.40, help="非战斗宏观路线/宝箱/选牌采样温度")
    ap.add_argument("--envs", type=int, default=64, help="每张 H100 并发 C# SpireHost 多座房间数 (8x64=512 并发房间)")
    ap.add_argument("--recycle-host-every", type=int, default=75, help="定期重启 C# 子进程释放 .NET 堆内存")
    ap.add_argument("--val-check-hours", type=float, default=3.0, help="每隔 3.0 小时派 1 张辅助卡在后台异步执行 96 局验收 (主训练 0 停顿)")
    ap.add_argument("--world-size", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--dotnet", type=str, default="/public_hw/home/sci_hangao/.dotnet9/dotnet")
    ap.add_argument("--host-dll", type=str, default="/public_hw/home/sci_hangao/projects/spire_ai_learning/spire_host_coop_linux/release/SpireHost.dll")
    ap.add_argument("--game-dir", type=str, default="/public_hw/home/sci_hangao/projects/spire_ai_learning/spire_host_coop_linux/game")
    ap.add_argument("--out-dir", type=str, default="runs/coop_router_8gpu_30k")
    ap.add_argument("--elastic-pool", action="store_true", help="启用弹性 1~8 卡无阻塞共享池协调模式 (任意已分配 H100 0 秒开跑, 其余卡动态热加入)")
    ap.add_argument("--max-async-eval-gpus", type=int, default=1, help="异步不阻塞评测最多借用的辅助卡数 (仅借 1 卡, 其余 7 卡 100% 持续训练零中断)")
    ap.add_argument("--skip-final-blind", action="store_true")
    args = ap.parse_args()

    out_dir = (REPO_ROOT / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = (REPO_ROOT / "training_project" / "results_h100").resolve()
    res_dir.mkdir(parents=True, exist_ok=True)

    elastic_mgr: ElasticPoolManager | None = None
    env_ws = int(os.environ.get("WORLD_SIZE", args.world_size))
    auto_elastic = env_ws > 1 and ("MASTER_ADDR" not in os.environ) and (os.environ.get("COOP_DISABLE_ELASTIC", "0") != "1")
    if args.elastic_pool or auto_elastic:
        rank, world_size, is_ddp = 0, 1, False
        wid = f"r{args.rank}_j{os.environ.get('SLURM_JOB_ID', os.getpid())}"
        elastic_mgr = ElasticPoolManager(out_dir, worker_id=wid)
    else:
        rank, world_size, is_ddp = setup_ddp_from_env_or_filestore(out_dir, args.world_size, args.rank)

    splits_path = (REPO_ROOT / args.splits).resolve()
    if rank == 0 and not splits_path.is_file():
        generate_coop_splits(splits_path)
    _ddp_barrier(is_ddp)

    splits_data = json.loads(splits_path.read_text(encoding="utf-8"))
    val_panel: list[dict[str, Any]] = list(splits_data["splits"]["val"])
    test_panel: list[dict[str, Any]] = list(splits_data["splits"]["test"])
    carry_panel: list[dict[str, Any]] = list(splits_data["splits"]["carry_test"])

    forbidden_seeds = load_all_existing_split_seeds()
    for p_list in (val_panel, test_panel, carry_panel):
        for item in p_list:
            forbidden_seeds.add(str(item["seed"]))

    ckpt_root = (REPO_ROOT / args.ckpt_dir).resolve()
    ckpt_map = {
        "DEFECT": ckpt_root / args.defect_ckpt,
        "IRONCLAD": ckpt_root / args.ironclad_ckpt,
        "SILENT": ckpt_root / args.silent_ckpt,
        "REGENT": ckpt_root / args.regent_ckpt,
        "NECROBINDER": ckpt_root / args.necrobinder_ckpt,
    }

    dev_str = args.device
    if dev_str == "cuda" and not torch.cuda.is_available():
        dev_str = "cpu"

    pool = RoleSpecialistPool(ckpt_map, device=dev_str)
    device = pool.device

    if elastic_mgr is not None and not elastic_mgr.try_acquire_or_renew_leader():
        helper_res = run_elastic_helper_loop(
            elastic_mgr,
            pool,
            args=args,
            forbidden_seeds=forbidden_seeds,
            sample_spec_fn=sample_coop_episode_spec,
            evaluate_local_fn=evaluate_coop_panel_sharded,
            max_decisions=MULTISEAT_MAX_DECISIONS,
        )
        if helper_res != "PROMOTE_TO_LEADER":
            return

    router_raw = CoopRouterMoE(d_model=pool.d_model).to(device)
    # 断言 Step-0 严格全零残差
    with torch.no_grad():
        hm0, hc0 = router_raw.init_memories(2, device)
        chk = router_raw(
            torch.randn(2, 4, pool.d_model, device=device),
            torch.zeros(2, 4, dtype=torch.long, device=device),
            torch.randn(2, 4, 48, device=device),
            torch.ones(2, 4, dtype=torch.bool, device=device),
            torch.randn(2, 56, device=device),
            torch.randn(2, 6, 40, device=device),
            torch.zeros(2, 6, dtype=torch.long, device=device),
            torch.full((2, 6), -1, dtype=torch.long, device=device),
            torch.ones(2, 6, dtype=torch.bool, device=device),
            hm0,
            hc0,
            torch.ones(2, dtype=torch.bool, device=device),
        )
        assert float(chk["delta_logits"].abs().max().item()) == 0.0, "Step-0 CoopRouterMoE residual must be exact 0.0!"

    n_router_params = sum(p.numel() for p in router_raw.parameters())
    if rank == 0:
        print(
            f"=== [SpireCoop 8-GPU Marathon] WorldSize={world_size} | Envs/GPU={args.envs} (Total {world_size * args.envs} Rooms) ===\n"
            f"    TargetEpisodes={args.target_episodes} | CoopRouterMoE Params={n_router_params:,} | ShieldedSeeds={len(forbidden_seeds)}\n"
            f"    Hourly Val Panel={len(val_panel)} games | Blind Test={len(test_panel)} games + Carry={len(carry_panel)} games",
            flush=True,
        )

    ema_state = copy.deepcopy(router_raw.state_dict())
    best_val_state = copy.deepcopy(ema_state)
    best_val_score: tuple[float, float, float] = (-1.0, -1.0, 0.0)
    global_episodes_done = 0
    updates_done = 0
    prior_elapsed_s = 0.0
    hourly_history: list[dict[str, Any]] = []

    resume_path = out_dir / "coop_router_latest_resume.pt"
    migrated_to_ego_1p = False
    if resume_path.is_file():
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        router_raw.load_state_dict(ck["router_state"])
        ema_state = ck.get("ema_state", copy.deepcopy(router_raw.state_dict()))
        best_val_state = ck.get("best_val_state", copy.deepcopy(ema_state))
        best_val_score = tuple(ck.get("best_val_score", (-1.0, -1.0, 0.0)))  # type: ignore[assignment]
        global_episodes_done = int(ck.get("global_episodes_done", 0))
        updates_done = int(ck.get("updates_done", 0))
        prior_elapsed_s = float(ck.get("elapsed_s", 0.0))
        hourly_history = list(ck.get("hourly_history", []))
        best_val_file = out_dir / "coop_router_best_val.pt"
        if best_val_file.is_file():
            try:
                b_ck = torch.load(best_val_file, map_location=device, weights_only=False)
                b_sc = tuple(b_ck.get("best_val_score", (-1.0, -1.0, 0.0)))
                if b_sc > best_val_score and "router_ema_state" in b_ck:
                    best_val_score = b_sc  # type: ignore[assignment]
                    best_val_state = b_ck["router_ema_state"]
            except Exception:
                pass
        if not bool(ck.get("ego_1p_canonical_v2", False)):
            migrated_to_ego_1p = True
            with torch.no_grad():
                # 首次切换至主视角 1P 分布对齐引擎: 归零旧非对齐底座时期学到的动作残差偏置与人为避撞权重,
                # 100% 释放满血 1P 对齐底座的零退化实力, 同时完整保留累计训练局数与隐藏层特征投影!
                nn.init.zeros_(router_raw.seat_router_mlp[-1].weight)
                nn.init.zeros_(router_raw.seat_router_mlp[-1].bias)
                nn.init.zeros_(router_raw.act_ptr_mlp[-1].weight)
                nn.init.zeros_(router_raw.act_ptr_mlp[-1].bias)
                nn.init.zeros_(router_raw.pwin_res_head[-1].weight)
                nn.init.zeros_(router_raw.pwin_res_head[-1].bias)
                router_raw.causal_coop_w.zero_()
                ema_state = copy.deepcopy(router_raw.state_dict())
                best_val_state = copy.deepcopy(ema_state)
            if rank == 0:
                print(
                    f"  [Ego-1P Canonical Upgrade] Reset stale pre-canonical output residuals & chest penalties at Ep {global_episodes_done}!",
                    flush=True,
                )
        elif abs(float(router_raw.causal_coop_w[0].item())) > 0.40:
            with torch.no_grad():
                router_raw.causal_coop_w[0:5].zero_()
                ema_state["causal_coop_w"][0:5].zero_()
        if rank == 0:
            print(
                f"=== [Resume] Restored at global_episodes={global_episodes_done}/{args.target_episodes}, "
                f"updates={updates_done}, elapsed={prior_elapsed_s/3600:.2f}h ===",
                flush=True,
            )

    router_ddp: torch.nn.Module = (
        DDP(router_raw, device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=False)
        if is_ddp
        else router_raw
    )
    causal_params = [p for n, p in router_ddp.named_parameters() if "causal_coop_w" in n]
    core_params = [p for n, p in router_ddp.named_parameters() if "causal_coop_w" not in n]
    optimizer = torch.optim.AdamW(
        [
            {"params": core_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": causal_params, "lr": args.lr, "weight_decay": 1e-4},
        ]
    )
    if resume_path.is_file() and not migrated_to_ego_1p:
        ck = torch.load(resume_path, map_location=device, weights_only=False)
        if "optimizer_state" in ck:
            try:
                optimizer.load_state_dict(ck["optimizer_state"])
            except ValueError:
                if rank == 0:
                    print("  [Optimizer] Fresh AdamW moments.", flush=True)

    reward_cfg = CoopRewardConfig()
    hourly_jsonl = out_dir / "hourly_acceptance_log.jsonl"
    hourly_md = out_dir / "hourly_acceptance_report.md"

    # 若尚未写入 resume.pt 但已有历史 hourly_acceptance_log.jsonl (如已完成 Hour-0), 自动恢复避免重复跑基线!
    if not hourly_history and hourly_jsonl.is_file():
        for raw_ln in hourly_jsonl.read_text(encoding="utf-8").splitlines():
            raw_ln = raw_ln.strip()
            if raw_ln:
                try:
                    hourly_history.append(json.loads(raw_ln))
                except Exception:
                    pass
        if hourly_history and best_val_score[0] < 0:
            for h_rec in hourly_history:
                sc_h = (
                    float(h_rec.get("team_win_rate", 0.0)),
                    float(h_rec.get("mean_floor", 0.0)),
                    float(h_rec.get("route_consensus_rate", 0.0)),
                )
                if sc_h > best_val_score:
                    best_val_score = sc_h

    def eval_panel_dispatch(net_eval: CoopRouterMoE, panel_items: Sequence[Mapping[str, Any]], alpha_v: float, envs_v: int, lbl: str) -> dict[str, Any]:
        if elastic_mgr is not None:
            elastic_mgr.try_acquire_or_renew_leader()
            elastic_mgr.touch_heartbeat("coordinator_eval", {"label": lbl})
            return run_coordinator_elastic_eval(
                elastic_mgr,
                pool,
                net_eval,
                panel_items,
                alpha=alpha_v,
                envs=envs_v,
                dotnet=args.dotnet,
                host_dll=args.host_dll,
                game_dir=args.game_dir,
                max_decisions=MULTISEAT_MAX_DECISIONS,
                evaluate_local_fn=evaluate_coop_panel_sharded,
                summarize_fn=summarize_panel_metrics,
                label=lbl,
            )
        return evaluate_coop_panel_sharded(
            pool,
            net_eval,
            panel_items,
            alpha=alpha_v,
            envs=envs_v,
            dotnet=args.dotnet,
            host_dll=args.host_dll,
            game_dir=args.game_dir,
            rank=rank,
            world_size=world_size,
            is_ddp=is_ddp,
            label=lbl,
        )

    hot_override_file = out_dir / "hot_strategy_override.json"
    last_hot_mtime = 0.0
    active_hot_cfg: dict[str, Any] = {}

    def record_acceptance_result(
        hour_tag: str,
        elapsed_hr_v: float,
        ep_snap: int,
        up_snap: int,
        dt_v: float,
        val_m: Mapping[str, Any],
        evaluated_ema_sd: Mapping[str, torch.Tensor] | None = None,
        mode_tag: str = "HOURLY ACCEPTANCE",
    ) -> None:
        nonlocal best_val_score, best_val_state
        rec = {
            "tag": hour_tag,
            "elapsed_hours": round(elapsed_hr_v, 3),
            "global_episodes": int(ep_snap),
            "updates": int(up_snap),
            "eval_seconds": round(dt_v, 1),
            "team_win_rate": val_m["team_win_rate"],
            "wins": val_m["wins"],
            "episodes_count": val_m["episodes_count"],
            "treasure_zero_collision_rate": val_m["treasure_zero_collision_rate"],
            "route_consensus_rate": val_m["route_consensus_rate"],
            "mean_floor": val_m["mean_floor"],
            "by_seat_count": val_m["by_seat_count"],
        }
        if rank == 0:
            hourly_history.append(rec)
            with hourly_jsonl.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            lines = [
                "# 8x H100 多人 Co-op Router 每小时自动验收报告",
                "",
                "| 验收时刻 | 累计训练局数 | 团队通关率 (总 / 2P / 3P / 4P) | 宝箱零撞车率 | 路线一致率 | 平均层数 | 耗时 |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
            for h_item in hourly_history:
                bs = h_item.get("by_seat_count", {})
                wr2 = bs.get("2P", {}).get("team_win_rate", 0.0) * 100
                wr3 = bs.get("3P", {}).get("team_win_rate", 0.0) * 100
                wr4 = bs.get("4P", {}).get("team_win_rate", 0.0) * 100
                lines.append(
                    f"| `{h_item['tag']}` ({h_item['elapsed_hours']:.2f}h) | `{h_item['global_episodes']}` | "
                    f"**{h_item['team_win_rate']*100:.2f}%** ({wr2:.1f}% / {wr3:.1f}% / {wr4:.1f}%) | "
                    f"**{h_item['treasure_zero_collision_rate']*100:.2f}%** | "
                    f"**{h_item['route_consensus_rate']*100:.2f}%** | "
                    f"`{h_item['mean_floor']:.1f}` | `{h_item['eval_seconds']:.0f}s` |"
                )
            hourly_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
            bs_cur = val_m.get("by_seat_count", {})
            print(
                f"\n================ [{mode_tag} {hour_tag} @ Ep {ep_snap}] ================\n"
                f"  1. 团队通关率 (Team Win Rate)       : {val_m['wins']}/{val_m['episodes_count']} ({val_m['team_win_rate']*100:.2f}%) "
                f"[2P={bs_cur.get('2P',{}).get('team_win_rate',0)*100:.1f}% | 3P={bs_cur.get('3P',{}).get('team_win_rate',0)*100:.1f}% | 4P={bs_cur.get('4P',{}).get('team_win_rate',0)*100:.1f}%]\n"
                f"  2. 宝箱零撞车率 (Treasure Zero-Col) : {val_m['treasure_zero_collision_rounds']}/{val_m['treasure_rounds']} ({val_m['treasure_zero_collision_rate']*100:.2f}%)\n"
                f"  3. 路线一致率 (Route Consensus)     : {val_m['map_consensus_rounds']}/{val_m['map_branch_rounds']} ({val_m['route_consensus_rate']*100:.2f}%)\n"
                f"  Eval Time: {dt_v:.1f}s (Training Paused: 0.0s in Async Mode)\n"
                f"====================================================================================\n",
                flush=True,
            )

        cand_score = (
            float(val_m["team_win_rate"]),
            float(val_m["mean_floor"]),
            float(val_m["route_consensus_rate"]),
        )
        if cand_score >= best_val_score:
            best_val_score = cand_score
            best_val_state = copy.deepcopy(dict(evaluated_ema_sd) if evaluated_ema_sd is not None else ema_state)
            if rank == 0:
                torch.save(
                    {
                        "router_ema_state": best_val_state,
                        "best_val_score": best_val_score,
                        "global_episodes_done": int(ep_snap),
                        "updates_done": int(up_snap),
                        "val_metrics": {k: v for k, v in val_m.items() if k != "episodes"},
                    },
                    out_dir / "coop_router_best_val.pt",
                )
                print(f"  [BEST VAL UPDATED!] New best score={best_val_score}", flush=True)

    def harvest_completed_async_eval_if_any() -> bool:
        if elastic_mgr is None:
            return False
        polled = poll_async_elastic_eval(elastic_mgr, summarize_panel_metrics, device)
        if polled is None:
            return False
        meta, val_m, eval_sd = polled
        record_acceptance_result(
            meta["hour_tag"],
            meta["elapsed_hr"],
            meta["global_episodes"],
            meta["updates"],
            meta["eval_seconds"],
            val_m,
            evaluated_ema_sd=eval_sd,
            mode_tag="ASYNC NON-BLOCKING ACCEPTANCE",
        )
        return True

    def check_and_apply_hot_strategy_override() -> None:
        """支持中途免重启热调整训练超参、奖励权重或随时触发异步评测 (hot_strategy_override.json)."""
        nonlocal last_hot_mtime, active_hot_cfg
        if not hot_override_file.is_file():
            return
        try:
            mt = hot_override_file.stat().st_mtime
            if mt <= last_hot_mtime:
                return
            cfg_in = json.loads(hot_override_file.read_text(encoding="utf-8"))
            last_hot_mtime = mt
        except Exception as exc:
            print(f"  [Hot-Override Warning] Failed reading {hot_override_file.name}: {exc}", flush=True)
            return

        applied: dict[str, Any] = {}
        if "lr" in cfg_in:
            new_lr = float(cfg_in["lr"])
            args.lr = new_lr
            for pg in optimizer.param_groups:
                pg["lr"] = new_lr
            applied["lr"] = new_lr
        for k_arg in ("combat_temp", "macro_temp", "action_alpha", "val_check_hours"):
            if k_arg in cfg_in:
                setattr(args, k_arg, float(cfg_in[k_arg]))
                applied[k_arg] = float(cfg_in[k_arg])
        for k_int in ("target_episodes", "ppo_epochs", "minibatch_size", "max_async_eval_gpus", "episodes_per_rank_update"):
            if k_int in cfg_in:
                setattr(args, k_int, int(cfg_in[k_int]))
                applied[k_int] = int(cfg_in[k_int])
        rc_dict = cfg_in.get("reward_cfg", {})
        if isinstance(rc_dict, dict):
            for rk, rv in rc_dict.items():
                if hasattr(reward_cfg, rk):
                    setattr(reward_cfg, rk, float(rv))
                    applied[f"reward.{rk}"] = float(rv)
        cw_dict = cfg_in.get("set_causal_weights", {})
        if isinstance(cw_dict, dict) and cw_dict:
            name_to_i = {nm: idx for idx, nm in enumerate(COOP_CAUSAL_FEATURE_NAMES)}
            with torch.no_grad():
                for nm, val_w in cw_dict.items():
                    if nm in name_to_i:
                        i_w = name_to_i[nm]
                        router_raw.causal_coop_w[i_w] = float(val_w)
                        ema_state["causal_coop_w"][i_w] = float(val_w)
                        applied[f"causal.{nm}"] = float(val_w)

        active_hot_cfg = {
            "combat_temp": args.combat_temp,
            "macro_temp": args.macro_temp,
            "action_alpha": args.action_alpha,
            "reward_cfg": dict(rc_dict) if isinstance(rc_dict, dict) else {},
        }
        if elastic_mgr is not None:
            elastic_mgr.publish_policy(
                updates_done,
                router_raw.state_dict(),
                ema_state,
                stop=False,
                global_episodes=global_episodes_done,
                hot_cfg=active_hot_cfg,
            )
        print(f"  [Hot-Strategy Override Applied Live @ Ep {global_episodes_done}] {applied}", flush=True)

        trig = str(cfg_in.get("trigger_async_eval", "")).strip().lower()
        if trig in ("val", "carry", "test_sub") and elastic_mgr is not None:
            cur_hr = (prior_elapsed_s + (time.time() - t_train_start)) / 3600.0
            p_sel = carry_panel if trig == "carry" else (test_panel[:96] if trig == "test_sub" else val_panel)
            n_act = elastic_mgr.count_active_gpus()
            mw = min(max(1, int(args.max_async_eval_gpus)), max(1, n_act - 1))
            launch_async_elastic_eval(
                elastic_mgr,
                ema_state,
                p_sel,
                alpha=args.action_alpha,
                hour_tag=f"HotCheck-{trig}-Ep{global_episodes_done}",
                global_episodes=global_episodes_done,
                updates=updates_done,
                elapsed_hr=cur_hr,
                max_eval_workers=mw,
            )

    if elastic_mgr is not None:
        elastic_mgr.touch_heartbeat("coordinator", {"ep": global_episodes_done, "ver": updates_done})
        elastic_mgr.publish_policy(updates_done, router_raw.state_dict(), ema_state, stop=False, global_episodes=global_episodes_done, hot_cfg=active_hot_cfg)

    def run_and_record_hourly_acceptance(hour_tag: str, elapsed_hr: float, alpha_eval: float) -> dict[str, Any]:
        eval_net = CoopRouterMoE(d_model=pool.d_model).to(device)
        eval_net.load_state_dict(ema_state)
        eval_net.eval()
        t_v0 = time.time()
        val_m = eval_panel_dispatch(eval_net, val_panel, alpha_eval, min(args.envs, 32), f"Val-{hour_tag}")
        dt_v = time.time() - t_v0
        record_acceptance_result(hour_tag, elapsed_hr, global_episodes_done, updates_done, dt_v, val_m)
        return val_m

    # Hour-0 基线零样本验收, 或升级至 Ego-1P 主视角对齐引擎后立即执行一次 Val-96 验收以确认通关率跃升!
    t_train_start = time.time()
    if not hourly_history:
        val0 = run_and_record_hourly_acceptance("Hour-0-Baseline", 0.0, alpha_eval=0.0)
        best_val_score = (
            float(val0["team_win_rate"]),
            float(val0["mean_floor"]),
            float(val0["route_consensus_rate"]),
        )
    elif migrated_to_ego_1p:
        cur_hr = prior_elapsed_s / 3600.0
        val_up = run_and_record_hourly_acceptance(f"Hour-{len(hourly_history)}-Ego1P", cur_hr, alpha_eval=args.action_alpha)
        up_score = (
            float(val_up["team_win_rate"]),
            float(val_up["mean_floor"]),
            float(val_up["route_consensus_rate"]),
        )
        if up_score >= best_val_score:
            best_val_score = up_score
            best_val_state = copy.deepcopy(ema_state)
        if rank == 0:
            torch.save(
                {
                    "router_state": router_raw.state_dict(),
                    "ema_state": ema_state,
                    "best_val_state": best_val_state,
                    "best_val_score": best_val_score,
                    "optimizer_state": optimizer.state_dict(),
                    "global_episodes_done": global_episodes_done,
                    "updates_done": updates_done,
                    "elapsed_s": prior_elapsed_s + (time.time() - t_train_start),
                    "hourly_history": hourly_history,
                    "ego_1p_canonical_v2": True,
                },
                resume_path,
            )
            torch.save(
                {
                    "router_ema_state": best_val_state,
                    "best_val_score": best_val_score,
                    "global_episodes_done": global_episodes_done,
                    "updates_done": updates_done,
                    "val_metrics": {k: v for k, v in val_up.items() if k != "episodes"},
                },
                out_dir / "coop_router_best_val.pt",
            )

    next_val_check_hr = (math.floor((prior_elapsed_s / 3600.0) / max(0.1, args.val_check_hours)) + 1) * args.val_check_hours

    # 启动本卡的并发 C# SpireHost 房间池
    rng = np.random.default_rng(2026121600 + rank * 100003 + updates_done * 97)
    seed_stream = UnlimitedFreshSeedStream(forbidden_seeds, rng_seed=20261299 + rank * 50021)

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
            raise EOFError(f"Rank {rank} env {env_i} SpireHost EOF (rc={p.poll()})")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            raise RuntimeError(f"Rank {rank} env {env_i} SpireHost ERROR={int(fr.gvals[0])}")
        return fr

    def reset_env_slot(env_i: int, spec: dict[str, Any]) -> bytes:
        cids = tuple(pool.char_vocab_ids[c] for c in spec["characters"])
        return encode_reset(
            ResetCmd(
                characters=cids,
                ascension=10,
                view_mode=0,
                view_seat=-1,
                seed=seed_to_wire(spec["seed"]),
                flags=pool.coop_reset_flags,
                max_decisions=MULTISEAT_MAX_DECISIONS,
            )
        )

    env_specs: list[dict[str, Any]] = [sample_coop_episode_spec(rng, seed_stream) for _ in range(n_envs)]
    env_frames: list[Any] = [None] * n_envs
    env_trackers: list[Any] = [pool.make_trackers() for _ in range(n_envs)]
    env_coop_tr: list[EpisodeCoopTracker] = [EpisodeCoopTracker(s["n_seats"]) for s in env_specs]
    env_seat_g = np.zeros((n_envs, 4, pool.d_model), dtype=np.float32)
    env_seat_cids = np.zeros((n_envs, 4), dtype=np.int64)
    env_prev_phi = [0.0] * n_envs
    env_prev_floor = [0] * n_envs
    env_prev_elites = [0] * n_envs
    env_prev_bosses = [0] * n_envs
    env_ep_buf: list[list[dict[str, Any]]] = [[] for _ in range(n_envs)]
    ep_uid_counter = rank * 10_000_000 + updates_done * 1000
    env_ep_uid = [0] * n_envs

    h_mac, h_mic = router_raw.init_memories(n_envs, device)

    for e_i in range(n_envs):
        ep_uid_counter += 1
        env_ep_uid[e_i] = ep_uid_counter
        for s_i, ch in enumerate(env_specs[e_i]["characters"]):
            env_seat_cids[e_i, s_i] = CHAR_TO_IDX[ch]

    roll_wins_window: collections.deque[int] = collections.deque(maxlen=200)
    roll_tr_z_window: collections.deque[tuple[int, int]] = collections.deque(maxlen=200)
    roll_mp_c_window: collections.deque[tuple[int, int]] = collections.deque(maxlen=200)

    try:
        with ThreadPoolExecutor(max_workers=n_envs) as io_pool:
            futs = [(e_i, io_pool.submit(send_and_recv_env, e_i, reset_env_slot(e_i, env_specs[e_i]))) for e_i in range(n_envs)]
            for e_i, f in futs:
                fr0 = f.result()
                env_frames[e_i] = fr0
                phi0, _ = compute_team_state_potential(fr0, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])
                env_prev_phi[e_i] = phi0
                env_prev_floor[e_i] = int(fr0.gvals[G.TOTAL_FLOOR]) if len(fr0.gvals) > int(G.TOTAL_FLOOR) else 0
                env_prev_elites[e_i] = int(fr0.gvals[G.ELITES_WON]) if len(fr0.gvals) > int(G.ELITES_WON) else 0
                env_prev_bosses[e_i] = int(fr0.gvals[G.BOSSES_WON]) if len(fr0.gvals) > int(G.BOSSES_WON) else 0

            stop_training = False
            while not stop_training:
                t_up0 = time.time()
                router_raw.eval()
                batch_transitions: list[dict[str, Any]] = []
                local_eps_this_round = 0
                local_wins_this_round = 0
                local_tr_rounds = 0
                local_tr_zerocol = 0
                local_mp_rounds = 0
                local_mp_cons = 0
                local_steps_collected = 0
                last_elastic_poll = 0.0
                active_gpus_now = elastic_mgr.count_active_gpus() if elastic_mgr is not None else world_size
                target_round_eps = (
                    min(128, max(64, int(args.episodes_per_rank_update) * active_gpus_now))
                    if elastic_mgr is not None
                    else int(args.episodes_per_rank_update)
                )

                while local_eps_this_round < target_round_eps:
                    if elastic_mgr is not None and (time.time() - last_elastic_poll) >= 4.0:
                        last_elastic_poll = time.time()
                        elastic_mgr.try_acquire_or_renew_leader()
                        harvest_completed_async_eval_if_any()
                        check_and_apply_hot_strategy_override()
                        active_gpus_now = elastic_mgr.count_active_gpus()
                        elastic_mgr.touch_heartbeat("coordinator", {"ep": global_episodes_done, "ver": updates_done, "active_gpus": active_gpus_now})
                        target_round_eps = min(128, max(64, int(args.episodes_per_rank_update) * active_gpus_now))
                        drained_chunks = elastic_mgr.drain_rollout_chunks(
                            min_version=max(0, updates_done - 1),
                            max_episodes=max(32, target_round_eps - local_eps_this_round + 16),
                        )
                        for dck in drained_chunks:
                            batch_transitions.extend(dck.get("transitions", []))
                            local_eps_this_round += int(dck.get("episodes", 0))
                            local_wins_this_round += int(dck.get("wins", 0))
                            local_tr_rounds += int(dck.get("tr_r", 0))
                            local_tr_zerocol += int(dck.get("tr_z", 0))
                            local_mp_rounds += int(dck.get("mp_r", 0))
                            local_mp_cons += int(dck.get("mp_c", 0))
                        if local_eps_this_round >= target_round_eps:
                            break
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
                                batch_transitions.extend(env_ep_buf[e_i])
                                env_ep_buf[e_i] = []

                            cm = env_coop_tr[e_i].summarize_episode_metrics()
                            local_eps_this_round += 1
                            local_wins_this_round += int(won)
                            local_tr_rounds += cm["treasure_rounds"]
                            local_tr_zerocol += cm["treasure_zero_collision_rounds"]
                            local_mp_rounds += cm["map_branch_rounds"]
                            local_mp_cons += cm["map_consensus_rounds"]

                            roll_wins_window.append(int(won))
                            roll_tr_z_window.append((cm["treasure_zero_collision_rounds"], cm["treasure_rounds"]))
                            roll_mp_c_window.append((cm["map_consensus_rounds"], cm["map_branch_rounds"]))

                            if not env_specs[e_i]["is_hard_replay"]:
                                seed_stream.record_outcome(env_specs[e_i]["seed"], won)

                            # 定期重启宿主防止长跑内存碎片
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

                            new_spec = sample_coop_episode_spec(rng, seed_stream)
                            env_specs[e_i] = new_spec
                            env_trackers[e_i] = pool.make_trackers()
                            env_coop_tr[e_i].reset(new_spec["n_seats"])
                            env_seat_g[e_i] = 0.0
                            env_seat_cids[e_i] = 0
                            for s_i, ch in enumerate(new_spec["characters"]):
                                env_seat_cids[e_i, s_i] = CHAR_TO_IDX[ch]
                            h_mac[e_i].zero_()
                            h_mic[e_i].zero_()
                            ep_uid_counter += 1
                            env_ep_uid[e_i] = ep_uid_counter
                            reset_jobs.append((e_i, io_pool.submit(send_and_recv_env, e_i, reset_env_slot(e_i, new_spec))))
                        else:
                            # 将上一步至当前步的状态势差与推进奖励写入上一步 transition
                            cur_fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else env_prev_floor[e_i]
                            cur_el = int(fr.gvals[G.ELITES_WON]) if len(fr.gvals) > int(G.ELITES_WON) else env_prev_elites[e_i]
                            cur_bs = int(fr.gvals[G.BOSSES_WON]) if len(fr.gvals) > int(G.BOSSES_WON) else env_prev_bosses[e_i]
                            act_idx = int(fr.gvals[G.ACT_INDEX]) if len(fr.gvals) > int(G.ACT_INDEX) else 0
                            phi_cur, _ = compute_team_state_potential(fr, pool.vocab, schema_mod, reward_cfg, tracker=env_coop_tr[e_i])

                            step_r = float(phi_cur - env_prev_phi[e_i])
                            if cur_fl > env_prev_floor[e_i]:
                                step_r += reward_cfg.floor_step * float(cur_fl - env_prev_floor[e_i])
                            if cur_el > env_prev_elites[e_i]:
                                # 模块 A 第 4 条: 仅保留第一幕 (act_idx == 0) 精英奖励, 第二、三幕严格为 0.0!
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
                        # 训练采样与贪心评测严格共享同一尺度 (blg + alpha * delta), 仅在采样分布外层除以 tau_step!
                        comb_raw = np.where(fin, blg + args.action_alpha * delta_np[j, :na], -1e9)
                        joint_lg = np.where(fin, comb_raw / tau_step, -1e9)
                        max_lg = float(np.max(joint_lg))
                        exp_lg = np.exp(np.clip(joint_lg - max_lg, -30.0, 0.0)) * fin.astype(np.float64)
                        denom = max(1e-12, float(exp_lg.sum()))
                        probs = exp_lg / denom

                        if bool(fin.any()):
                            chosen = int(rng.choice(na, p=probs))
                        else:
                            chosen = 0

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

                        old_logp = float(math.log(max(1e-12, float(probs[chosen]))))
                        collided_now, consensus_now = env_coop_tr[e_i].record_decision_telemetry(fr, chosen, schema_mod)
                        imm_r = 0.0
                        if collided_now and (not is_noisy_step):
                            imm_r += reward_cfg.treasure_collision_step_penalty
                        if consensus_now and (not is_noisy_step):
                            imm_r += reward_cfg.map_consensus_bonus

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
                                "h_macro": pre_hmac[j].copy(),
                                "h_micro": pre_hmic[j].copy(),
                                "in_combat": bool(ic_b[j]),
                                "action": chosen,
                                "old_logp": old_logp,
                                "old_value": float(val_np[j]),
                                "base_pwin": float(base_pwins[j]),
                                "is_noisy_partner": is_noisy_step,
                                "reward": imm_r,
                                "done": False,
                            }
                        )

                        st = obs_tr[j]
                        if st.cycle is not None and samps[j] is not None:
                            st.cycle.record(fr, chosen)
                        local_steps_collected += 1
                        step_jobs.append((e_i, io_pool.submit(send_and_recv_env, e_i, encode_step(fr.step_id, chosen))))

                    for e_i, fut in step_jobs:
                        env_frames[e_i] = fut.result()

                # === 8 卡全局统计对齐与固定 Minibatch 数同步 ===
                if is_ddp:
                    min_tr_t = torch.tensor([len(batch_transitions)], dtype=torch.long, device=device)
                    dist.all_reduce(min_tr_t, op=dist.ReduceOp.MIN)
                    min_tr_cnt = int(min_tr_t.item())

                    sum_stats = torch.tensor(
                        [
                            local_eps_this_round,
                            local_wins_this_round,
                            len(batch_transitions),
                            local_tr_rounds,
                            local_tr_zerocol,
                            local_mp_rounds,
                            local_mp_cons,
                        ],
                        dtype=torch.long,
                        device=device,
                    )
                    dist.all_reduce(sum_stats, op=dist.ReduceOp.SUM)
                    g_eps_add = int(sum_stats[0].item())
                    g_wins_add = int(sum_stats[1].item())
                    g_steps_add = int(sum_stats[2].item())
                    g_tr_r = int(sum_stats[3].item())
                    g_tr_z = int(sum_stats[4].item())
                    g_mp_r = int(sum_stats[5].item())
                    g_mp_c = int(sum_stats[6].item())
                else:
                    min_tr_cnt = len(batch_transitions)
                    g_eps_add = local_eps_this_round
                    g_wins_add = local_wins_this_round
                    g_steps_add = len(batch_transitions)
                    g_tr_r = local_tr_rounds
                    g_tr_z = local_tr_zerocol
                    g_mp_r = local_mp_rounds
                    g_mp_c = local_mp_cons

                fixed_mbs = max(1, min_tr_cnt // args.minibatch_size)
                ppo_m = compute_coop_ppo_loss_and_step(
                    router_ddp,
                    optimizer,
                    batch_transitions,
                    reward_cfg,
                    device,
                    ppo_epochs=args.ppo_epochs,
                    minibatch_size=args.minibatch_size,
                    action_alpha=args.action_alpha,
                    fixed_minibatches_per_epoch=fixed_mbs,
                )

                global_episodes_done += g_eps_add
                updates_done += 1

                # 更新 EMA 权重 (带 Polyak 预热, 避免前几轮 96% 被初始零权重稀释)
                with torch.no_grad():
                    cur_sd = router_raw.state_dict()
                    ema_decay = min(0.92, float(updates_done) / float(updates_done + 3.0))
                    for k, v_cur in cur_sd.items():
                        if v_cur.is_floating_point():
                            ema_state[k].mul_(ema_decay).add_(v_cur.detach(), alpha=1.0 - ema_decay)
                        else:
                            ema_state[k].copy_(v_cur)

                dt_up = max(0.01, time.time() - t_up0)
                total_elapsed_s = prior_elapsed_s + (time.time() - t_train_start)
                elapsed_hr = total_elapsed_s / 3600.0

                if rank == 0:
                    wr_pct = 100.0 * g_wins_add / max(1, g_eps_add)
                    trz_pct = 100.0 * g_tr_z / max(1, g_tr_r) if g_tr_r > 0 else 100.0
                    mpc_pct = 100.0 * g_mp_c / max(1, g_mp_r) if g_mp_r > 0 else 100.0
                    cw = {
                        nm: round(float(router_raw.causal_coop_w[i].item()), 4)
                        for i, nm in enumerate(COOP_CAUSAL_FEATURE_NAMES[:6])
                    }
                    gpu_tag = f"{elastic_mgr.count_active_gpus()}xH100-Elastic" if elastic_mgr is not None else f"{world_size}xH100"
                    print(
                        f"=== [{gpu_tag} Co-op Update #{updates_done:3d} | Ep {global_episodes_done:5d}/{args.target_episodes}] "
                        f"团队通关率={wr_pct:5.2f}% ({g_wins_add}/{g_eps_add}) | "
                        f"宝箱零撞车率={trz_pct:5.2f}% ({g_tr_z}/{g_tr_r}) | "
                        f"路线一致率={mpc_pct:5.2f}% ({g_mp_c}/{g_mp_r}) | "
                        f"steps={g_steps_add} ({g_steps_add/dt_up:.0f}/s) KL={ppo_m['kl']:.4f} vLoss={ppo_m['val_loss']:.3f} "
                        f"gate={float(torch.tanh(router_raw.router_gate).item()):+.3f} t={elapsed_hr:.2f}h ({dt_up:.1f}s) ===\n"
                        f"    CoopWeights={cw} rss={current_rss_mb()}MB",
                        flush=True,
                    )

                # 每次 PPO 更新后立即先落盘最新断点并向所有在线 Helper 广播新策略
                if rank == 0:
                    torch.save(
                        {
                            "router_state": router_raw.state_dict(),
                            "ema_state": ema_state,
                            "best_val_state": best_val_state,
                            "best_val_score": best_val_score,
                            "optimizer_state": optimizer.state_dict(),
                            "global_episodes_done": global_episodes_done,
                            "updates_done": updates_done,
                            "elapsed_s": total_elapsed_s,
                            "hourly_history": hourly_history,
                            "ego_1p_canonical_v2": True,
                        },
                        resume_path,
                    )
                    if elastic_mgr is not None:
                        harvest_completed_async_eval_if_any()
                        check_and_apply_hot_strategy_override()
                        elastic_mgr.publish_policy(
                            updates_done,
                            router_raw.state_dict(),
                            ema_state,
                            stop=False,
                            global_episodes=global_episodes_done,
                            hot_cfg=active_hot_cfg,
                        )

                # Rank 0 判定是否到达每 1.0 小时验收线或训练终点
                ctrl = torch.zeros(2, dtype=torch.long, device=device)
                if rank == 0:
                    do_val = 1 if elapsed_hr >= next_val_check_hr else 0
                    do_stop = 1 if (global_episodes_done >= args.target_episodes or elapsed_hr >= args.max_train_hours) else 0
                    ctrl[0] = do_val
                    ctrl[1] = do_stop
                if is_ddp:
                    dist.broadcast(ctrl, src=0)

                if int(ctrl[0].item()) == 1:
                    hr_idx = int(round(next_val_check_hr / max(0.1, args.val_check_hours)))
                    # 异步非阻塞验收模式: 当在线 H100 >= 2 张时, 仅派发 1~2 张辅助卡在后台静默跑 Val-96,
                    # 主卡与其余 6~7 张训练卡 0.0 秒停顿继续全速推进 PPO 训练!
                    if elastic_mgr is not None and elastic_mgr.count_active_gpus() >= 2 and int(ctrl[1].item()) == 0:
                        n_act_g = elastic_mgr.count_active_gpus()
                        mw_eval = min(max(1, int(args.max_async_eval_gpus)), max(1, n_act_g - 1))
                        launched = launch_async_elastic_eval(
                            elastic_mgr,
                            ema_state,
                            val_panel,
                            alpha=args.action_alpha,
                            hour_tag=f"Hour-{hr_idx}",
                            global_episodes=global_episodes_done,
                            updates=updates_done,
                            elapsed_hr=elapsed_hr,
                            max_eval_workers=mw_eval,
                        )
                        if launched:
                            while next_val_check_hr <= elapsed_hr:
                                next_val_check_hr += args.val_check_hours
                    else:
                        run_and_record_hourly_acceptance(
                            f"Hour-{hr_idx}", elapsed_hr, alpha_eval=args.action_alpha
                        )
                        total_elapsed_s = prior_elapsed_s + (time.time() - t_train_start)
                        elapsed_hr = total_elapsed_s / 3600.0
                        while next_val_check_hr <= elapsed_hr:
                            next_val_check_hr += args.val_check_hours
                        if rank == 0:
                            torch.save(
                                {
                                    "router_state": router_raw.state_dict(),
                                    "ema_state": ema_state,
                                    "best_val_state": best_val_state,
                                    "best_val_score": best_val_score,
                                    "optimizer_state": optimizer.state_dict(),
                                    "global_episodes_done": global_episodes_done,
                                    "updates_done": updates_done,
                                    "elapsed_s": total_elapsed_s,
                                    "hourly_history": hourly_history,
                                    "ego_1p_canonical_v2": True,
                                },
                                resume_path,
                            )

                if int(ctrl[1].item()) == 1:
                    stop_training = True
    finally:
        if elastic_mgr is not None and global_episodes_done < args.target_episodes:
            elastic_mgr.release_leader()
        q_msg = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q_msg)
                p.wait(timeout=2)
            except Exception:
                p.kill()

    # 训练结束前先清理任何进行中的异步评测, 随后集合全 8 卡并行跑终局 Val + 360 局独立盲测 + 96 局带飞盲测!
    if elastic_mgr is not None:
        harvest_completed_async_eval_if_any()
        if elastic_mgr.active_eval_file.is_file():
            try:
                old_req = json.loads(elastic_mgr.active_eval_file.read_text(encoding="utf-8"))
                elastic_mgr.active_eval_file.unlink(missing_ok=True)
                import shutil as _shutil
                _shutil.rmtree(Path(str(old_req.get("eval_dir", ""))), ignore_errors=True)
            except Exception:
                pass
    final_elapsed_hr = (prior_elapsed_s + (time.time() - t_train_start)) / 3600.0
    final_val = run_and_record_hourly_acceptance("Final-Val", final_elapsed_hr, alpha_eval=args.action_alpha)
    cand_score = (
        float(final_val["team_win_rate"]),
        float(final_val["mean_floor"]),
        float(final_val["route_consensus_rate"]),
    )
    if cand_score >= best_val_score:
        best_val_score = cand_score
        best_val_state = copy.deepcopy(ema_state)
        if rank == 0:
            torch.save(
                {
                    "router_ema_state": best_val_state,
                    "best_val_score": best_val_score,
                    "global_episodes_done": global_episodes_done,
                    "updates_done": updates_done,
                    "val_metrics": {k: v for k, v in final_val.items() if k != "episodes"},
                },
                out_dir / "coop_router_best_val.pt",
            )

    if not args.skip_final_blind:
        best_val_file = out_dir / "coop_router_best_val.pt"
        if best_val_file.is_file():
            try:
                b_ck = torch.load(best_val_file, map_location=device, weights_only=False)
                b_sc = tuple(b_ck.get("best_val_score", (-1.0, -1.0, 0.0)))
                if b_sc > best_val_score and "router_ema_state" in b_ck:
                    best_val_score = b_sc  # type: ignore[assignment]
                    best_val_state = b_ck["router_ema_state"]
            except Exception:
                pass
        best_net = CoopRouterMoE(d_model=pool.d_model).to(device)
        best_net.load_state_dict(best_val_state)
        best_net.eval()

        if rank == 0:
            print("=== [Final Blind Evaluation] Running 360-Game Zero-Leakage Blind Test (Arm A Zero-Shot vs Arm B Co-op Router) ===", flush=True)

        blind_arm_a = eval_panel_dispatch(best_net, test_panel, 0.0, min(args.envs, 48), "Blind360-ZeroShot")
        blind_arm_b = eval_panel_dispatch(best_net, test_panel, args.action_alpha, min(args.envs, 48), "Blind360-CoopRouter")
        carry_arm_a = eval_panel_dispatch(best_net, carry_panel, 0.0, min(args.envs, 32), "Carry96-ZeroShot")
        carry_arm_b = eval_panel_dispatch(best_net, carry_panel, args.action_alpha, min(args.envs, 32), "Carry96-CoopRouter")

        if rank == 0:
            report = {
                "global_episodes_trained": global_episodes_done,
                "updates_done": updates_done,
                "world_size_gpus": world_size,
                "elapsed_hours": round(final_elapsed_hr, 3),
                "hourly_acceptance_history": hourly_history,
                "blind_test_360": {
                    "zero_shot_official_5specialists": {k: v for k, v in blind_arm_a.items() if k != "episodes"},
                    "trained_coop_router_moe": {k: v for k, v in blind_arm_b.items() if k != "episodes"},
                },
                "human_carry_test_96": {
                    "zero_shot_official_5specialists": {k: v for k, v in carry_arm_a.items() if k != "episodes"},
                    "trained_coop_router_moe": {k: v for k, v in carry_arm_b.items() if k != "episodes"},
                },
            }
            rep_json_str = json.dumps(report, indent=2, ensure_ascii=False)
            rep_path_7k = res_dir / "coop_8gpu_7k_final_report.json"
            rep_path = res_dir / "coop_8gpu_30k_final_report.json"
            rep_path_7k.write_text(rep_json_str, encoding="utf-8")
            rep_path.write_text(rep_json_str, encoding="utf-8")
            (out_dir / "coop_8gpu_7k_final_report.json").write_text(rep_json_str, encoding="utf-8")
            (out_dir / "coop_8gpu_30k_final_report.json").write_text(rep_json_str, encoding="utf-8")
            print(
                f"\n================ [FINAL {global_episodes_done}-EPISODE BLIND TEST REPORT SAVED] ================\n"
                f"  Blind 360 Team Win Rate      : Zero-Shot={blind_arm_a['team_win_rate']*100:.2f}% -> CoopRouter={blind_arm_b['team_win_rate']*100:.2f}%\n"
                f"  Blind 360 Treasure Zero-Col  : Zero-Shot={blind_arm_a['treasure_zero_collision_rate']*100:.2f}% -> CoopRouter={blind_arm_b['treasure_zero_collision_rate']*100:.2f}%\n"
                f"  Blind 360 Route Consensus    : Zero-Shot={blind_arm_a['route_consensus_rate']*100:.2f}% -> CoopRouter={blind_arm_b['route_consensus_rate']*100:.2f}%\n"
                f"  Human-Carry 96 Team Win Rate : Zero-Shot={carry_arm_a['team_win_rate']*100:.2f}% -> CoopRouter={carry_arm_b['team_win_rate']*100:.2f}%\n"
                f"  Report Path: {rep_path_7k}\n"
                f"================================================================================",
                flush=True,
            )

    if elastic_mgr is not None:
        elastic_mgr.publish_policy(updates_done, router_raw.state_dict(), ema_state, stop=True, global_episodes=global_episodes_done)
        elastic_mgr.release_leader()

    if is_ddp:
        _ddp_barrier(True)
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
