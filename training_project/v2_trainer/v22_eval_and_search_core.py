"""500 种子严格三集实验核心评测、确定性前缀等价加速 Boss-CVaR 搜索与配对统计检验引擎 (v22_eval_and_search_core).

数学等价性保证 (Exact Prefix Equivalence Theorem):
  由于 SpireHost (sts2.dll) 与贪心策略 π_B(s) = argmax(ℓ_base + α·Δℓ_V2) 完全确定:
  1. 若某种子整局从头到尾从未触发 Boss-CVaR 门控谓词 G(s_t), 则开启搜索的策略 π_C 在每一步 t=0..T
     均不调用 fork 且选择与 π_B 完全相同的动作, 轨迹与胜负 100% 恒等;
  2. 对所有至少触发一次 G(s_t) 的种子 (无论 π_B 该局是赢还是输, 绝不偏袒任何一方!),
     记录首次触发帧 t_0 之前的精确动作前缀 actions[:t_0] 与隐藏记忆 (h_macro, h_micro);
     在 --serve --search 宿主中无神经网络极速重放至 t_0 (同步更新 history/cycle 并断言 step_id 严格一致),
     随后从 t_0 直至游戏终局全程执行真引擎 Linux fork(2) MODE_RESAMPLE 平行宇宙 CVaR 搜索!
"""
from __future__ import annotations

import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
ADVISOR_SERVER = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "server"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(ADVISOR_SERVER) not in sys.path:
    sys.path.insert(0, str(ADVISOR_SERVER))

import infer as advisor_infer
import spire.schema as schema_mod
from spire.proto import ResetCmd, encode_quit, encode_reset, encode_step, parse_frame, read_message, write_message
from spire.schema import CreatureCol, CreatureKind, G, Kind, MsgType, Result, SeatCol, Table

from training_project.v2_trainer.real_engine_boss_cvar_search import (
    FIGHT_WON,
    MSG_FIGHT_END,
    MSG_FORKED,
    FairSeedStream,
    clone_game_trackers,
    compute_cvar_action_scores,
    encode_fork_cmd,
    parse_fight_end_msg,
    parse_hello_msg,
    recv_sock_msg,
    seed_to_wire,
    wire_msg_type,
)
from training_project.v2_trainer.v22_trunk_adapter import V22TrunkResidualAdapter, extract_v22_step_features
from training_project.v2_trainer.v23_macro_shaped_adapter import (
    EpisodeTrendTracker,
    V23MacroShapedAdapter,
    clone_owned_sample,
    extract_v23_step_features,
)


def resolve_char_name_and_id(m: advisor_infer.LoadedModel, character_name: str | None = None) -> tuple[str, int]:
    ch = (character_name or getattr(m, "effective_character", None) or "DEFECT").strip().upper()
    return ch, int(m.vocab.id("character", ch))


@dataclass
class V22BossGateConfig:
    top_m: int = 3
    num_universes: int = 3
    rollout_horizon: int = 10
    prob_gate: float = 0.66             # 仅当 27.86M+V2 对首选动作不够确信 (<0.66) 时启动平行宇宙消歧
    min_second_prob: float = 0.16       # 次选动作至少具备 16% 竞争力时才值得分叉比较
    act12_boss_hp_gate: float = 0.36    # 第 1/2 幕 Boss 仅在血量 <= 36% 濒死危机时介入
    act12_boss_pwin_gate: float = 0.56  # 或第 1/2 幕 Boss 胜率估值跌破 56% 时介入 (避免在健康 Act-1 局浪费预算)
    boss_hp_gate: float = 0.48          # 第 3 幕终局双 Boss (floor>=48) 血量 <= 48% 介入
    boss_pwin_gate: float = 0.80        # 或第 3 幕终局双 Boss 胜率估值 <= 80% 介入
    max_searches_per_episode: int = 7   # 每个 Boss 层最多在 7 个最高杠杆分歧点执行 fork(2) CVaR 推演
    cvar_alpha: float = 0.50
    cvar_weight: float = 0.55
    prior_coef: float = 0.06


def is_pure_combat_frame(fr: advisor_infer.Frame) -> bool:
    g = fr.gvals
    inc = int(g[G.IN_COMBAT]) if len(g) > int(G.IN_COMBAT) else 0
    if inc <= 0:
        return False
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    return kind in (int(Kind.COMBAT), int(Kind.CARD_SELECT))


def batched_trunk_forward_fast(
    m: advisor_infer.LoadedModel,
    frames: list[advisor_infer.Frame],
    states: list[Any],
    *,
    want_g: bool = True,
) -> tuple[list[int], list[np.ndarray], np.ndarray, np.ndarray | None, list[Any]]:
    acts, lgs, pw, g_np, ss = m.forward_batch_with_trunk(
        frames,
        states,
        want_g=want_g,
        use_bf16=True,
        mutate_states=True,
        use_compile=False,
        return_samples=True,
    )
    return [int(x) for x in acts], list(lgs), pw, g_np, list(ss)


def extract_room_foes_hp(fr: advisor_infer.Frame, vocab: Any) -> tuple[str, list[str], float]:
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
    hp_r = 0.0
    seats = fr.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > 0:
        hp_r = min(1.0, max(0, int(seats[0, int(SeatCol.HP)])) / max(1, int(seats[0, int(SeatCol.MAX_HP)])))
    return room_name, foes, hp_r


def check_v22_boss_gate(
    fr: advisor_infer.Frame,
    comb_logits: np.ndarray,
    vocab: Any,
    gate_cfg: V22BossGateConfig,
    p_win: float = 0.5,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """判定当前帧是否满足高危 Boss 战分歧门控条件."""
    finite_idx = np.flatnonzero(np.isfinite(comb_logits))
    if len(finite_idx) < 2:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    g = fr.gvals
    in_combat = bool(g[G.IN_COMBAT]) if len(g) > int(G.IN_COMBAT) else False
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    if not in_combat or kind not in (int(Kind.COMBAT), int(Kind.CARD_SELECT)):
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    floor = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0
    room_name, _, hp_r = extract_room_foes_hp(fr, vocab)
    if "Boss" not in room_name:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    if floor < 48:
        if p_win > gate_cfg.act12_boss_pwin_gate and hp_r > gate_cfg.act12_boss_hp_gate:
            return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)
    else:
        if p_win > gate_cfg.boss_pwin_gate and hp_r > gate_cfg.boss_hp_gate:
            return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    lg_legal = comb_logits[finite_idx].astype(np.float64)
    lg_shift = lg_legal - np.max(lg_legal)
    exp_lg = np.exp(lg_shift)
    probs = exp_lg / np.sum(exp_lg)
    log_probs = lg_shift - math.log(float(np.sum(exp_lg)))

    order = np.argsort(-probs)
    if float(probs[order[0]]) >= gate_cfg.prob_gate or float(probs[order[1]]) < gate_cfg.min_second_prob:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    keep = [order[0]]
    for r in order[1 : gate_cfg.top_m]:
        if float(probs[r]) >= gate_cfg.min_second_prob:
            keep.append(r)
    if len(keep) < 2:
        return False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)

    return True, finite_idx[np.array(keep, dtype=np.int64)], log_probs[np.array(keep, dtype=np.int64)]


def compute_combined_action(
    fr: advisor_infer.Frame,
    base_lg: np.ndarray,
    base_pw: float,
    g_vec: np.ndarray | None,
    adapter: V22TrunkResidualAdapter | V23MacroShapedAdapter | None,
    alpha: float,
    h_mac: torch.Tensor | None,
    h_mic: torch.Tensor | None,
    vocab: Any,
    device: torch.device,
    *,
    character_name: str | None = None,
    ep_tracker: EpisodeTrendTracker | None = None,
) -> tuple[int, np.ndarray, torch.Tensor | None, torch.Tensor | None]:
    if adapter is None or alpha <= 0.0 or g_vec is None or h_mac is None or h_mic is None:
        if ep_tracker is not None:
            seats = fr.tables[int(Table.SEATS)]
            hp_r = (
                min(1.0, max(0, int(seats[0, int(SeatCol.HP)])) / max(1, int(seats[0, int(SeatCol.MAX_HP)])))
                if (seats is not None and len(seats) > 0)
                else 1.0
            )
            fl_cur = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else 0
            ep_tracker.observe(fl_cur, hp_r)
        finite = np.isfinite(base_lg)
        act = int(np.argmax(np.where(finite, base_lg, -np.inf))) if bool(finite.any()) else 0
        return act, base_lg, h_mac, h_mic

    if getattr(adapter, "version", "") == "v2.3_macro_shaped":
        mac, mic, af, _, is_mac, _ = extract_v23_step_features(
            fr,
            base_lg,
            base_pw,
            vocab,
            schema_mod,
            character_name=character_name,
            ep_tracker=ep_tracker,
        )
    else:
        mac, mic, af, _, is_mac = extract_v22_step_features(fr, base_lg, base_pw, vocab, schema_mod)
    with torch.no_grad():
        g_t = torch.from_numpy(g_vec).unsqueeze(0).to(device)
        mac_t = torch.from_numpy(mac).unsqueeze(0).to(device)
        mic_t = torch.from_numpy(mic).unsqueeze(0).to(device)
        af_t = torch.from_numpy(af).unsqueeze(0).to(device)
        base_t = torch.from_numpy(base_lg).unsqueeze(0).to(device)
        mask_t = torch.isfinite(base_t)
        d_lg, _, _, nhm, nhc = adapter(g_t, mac_t, mic_t, af_t, mask_t, h_mac, h_mic, update_macro_clock=is_mac)
        delta_np = d_lg[0].float().cpu().numpy()
        comb = np.where(np.isfinite(base_lg), base_lg + float(alpha) * delta_np, -np.inf).astype(np.float32)
        finite = np.isfinite(comb)
        act = int(np.argmax(comb)) if bool(finite.any()) else 0
        return act, comb, nhm, nhc


def evaluate_panel_v22(
    m: advisor_infer.LoadedModel,
    seeds: Sequence[str],
    *,
    ascension: int = 10,
    adapter: V22TrunkResidualAdapter | V23MacroShapedAdapter | None = None,
    alpha: float = 0.0,
    gate_cfg: V22BossGateConfig | None = None,
    envs: int = 12,
    dotnet: str = "/home/gaohan/.dotnet9/dotnet",
    host_dll: str = "/home/gaohan/spire_host_linux/release/SpireHost.dll",
    game_dir: str = "/home/gaohan/spire_host_linux/game",
    jsonl_path: Path | None = None,
    reuse_cached_jsonl: bool = False,
    label: str = "Eval",
    character_name: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """多宿主高速评估面板 (支持全 5 官方角色), 同时精确捕获每个触发 Boss-CVaR 门控种子的首次分叉前缀."""
    device = m.device
    rf = int(m.reset_flags)
    char_key, char_cid = resolve_char_name_and_id(m, character_name)
    use_v2 = adapter is not None and alpha > 0.0
    if reuse_cached_jsonl and gate_cfg is None and jsonl_path is not None and jsonl_path.is_file():
        cached_map: dict[str, dict[str, Any]] = {}
        for ln in jsonl_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    obj = json.loads(ln)
                    if obj.get("seed") in set(seeds):
                        cached_map[obj["seed"]] = obj
                except Exception:
                    pass
        if len(cached_map) == len(seeds):
            print(f"  [{label}] Loaded {len(cached_map)}/{len(seeds)} completed deterministic episodes from {jsonl_path.name}!", flush=True)
            return [cached_map[s] for s in seeds], {}
    if jsonl_path is not None and jsonl_path.exists():
        jsonl_path.unlink()

    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": game_dir,
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "6",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "2",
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
        for _ in range(envs)
    ]

    def send_and_recv(proc: subprocess.Popen, msg: bytes) -> advisor_infer.Frame:
        assert proc.stdin is not None and proc.stdout is not None
        write_message(proc.stdin, msg)
        raw = read_message(proc.stdout)
        if raw is None:
            raise EOFError(f"SpireHost EOF (rc={proc.poll()})")
        fr = parse_frame(raw)
        if int(fr.msg_type) == int(MsgType.ERROR):
            raise RuntimeError(f"SpireHost ERROR code={int(fr.gvals[0])}")
        return fr

    def make_reset(sd: str) -> bytes:
        return encode_reset(ResetCmd(characters=(char_cid,), ascension=ascension, seed=seed_to_wire(sd), flags=rf))

    episodes: list[dict[str, Any]] = []
    trigger_prefixes: dict[str, dict[str, Any]] = {}
    next_idx = 0
    act_seeds: list[str | None] = [None] * envs
    act_frames: list[advisor_infer.Frame | None] = [None] * envs
    act_states: list[Any] = [m.make_trackers() for _ in range(envs)]
    act_trends: list[EpisodeTrendTracker] = [EpisodeTrendTracker() for _ in range(envs)]
    act_actions: list[list[int]] = [[] for _ in range(envs)]
    act_triggered: list[bool] = [False] * envs
    act_floor: list[int] = [0] * envs
    act_room: list[str] = [""] * envs
    act_foes: list[list[str]] = [[] for _ in range(envs)]
    act_hp: list[float] = [1.0] * envs

    h_macs: list[torch.Tensor | None] = [None] * envs
    h_mics: list[torch.Tensor | None] = [None] * envs
    if use_v2 and adapter is not None:
        for i in range(envs):
            hm, hc = adapter.init_memories(1, device)
            h_macs[i], h_mics[i] = hm, hc

    total_dec = 0
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=envs) as pool:
            init_f = []
            for i in range(envs):
                if next_idx < len(seeds):
                    sd = seeds[next_idx]
                    next_idx += 1
                    act_seeds[i] = sd
                    act_states[i] = m.make_trackers()
                    act_trends[i].reset()
                    act_actions[i] = []
                    act_triggered[i] = False
                    init_f.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd))))
            for i, fut in init_f:
                act_frames[i] = fut.result()

            while any(s is not None for s in act_seeds):
                slots, obs_f, obs_s = [], [], []
                resets = []
                for i in range(envs):
                    if act_seeds[i] is None:
                        continue
                    fr = act_frames[i]
                    assert fr is not None
                    if fr.is_terminal:
                        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else act_floor[i]
                        if fl <= 0:
                            fl = act_floor[i]
                        won = int(fr.result) == int(Result.WIN)
                        sd_done = act_seeds[i]
                        assert sd_done is not None
                        rec = {
                            "seed": sd_done,
                            "win": won,
                            "floor": fl,
                            "decisions": len(act_actions[i]),
                            "room_type": act_room[i],
                            "foes": act_foes[i],
                            "end_hp_ratio": round(act_hp[i] if won else 0.0, 4),
                            "triggered_boss_gate": act_triggered[i],
                        }
                        episodes.append(rec)
                        if sd_done in trigger_prefixes:
                            trigger_prefixes[sd_done]["full_actions"] = list(act_actions[i])
                        if jsonl_path is not None:
                            with jsonl_path.open("a", encoding="utf-8") as fp:
                                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

                        w_cnt = sum(1 for e in episodes if e["win"])
                        print(
                            f"  [{label} {len(episodes):3d}/{len(seeds)}] seed={sd_done} "
                            f"{'WIN ' if won else 'LOSS'} fl={fl:2d} ({rec['room_type']}:{rec['foes']}) | "
                            f"wr={w_cnt}/{len(episodes)} ({100*w_cnt/len(episodes):.2f}%) | "
                            f"sps={total_dec/max(1,time.time()-t0):.1f}/s",
                            flush=True,
                        )

                        if use_v2 and adapter is not None:
                            hm, hc = adapter.init_memories(1, device)
                            h_macs[i], h_mics[i] = hm, hc
                        if next_idx < len(seeds):
                            sd_new = seeds[next_idx]
                            next_idx += 1
                            act_seeds[i] = sd_new
                            act_states[i] = m.make_trackers()
                            act_trends[i].reset()
                            act_actions[i] = []
                            act_triggered[i] = False
                            act_floor[i] = 0
                            act_room[i] = ""
                            act_foes[i] = []
                            act_hp[i] = 1.0
                            resets.append((i, pool.submit(send_and_recv, procs[i], make_reset(sd_new))))
                        else:
                            act_seeds[i] = None
                            act_frames[i] = None
                    else:
                        if len(fr.gvals) > int(G.TOTAL_FLOOR):
                            act_floor[i] = int(fr.gvals[int(G.TOTAL_FLOOR)])
                        rm, foes, hp_r = extract_room_foes_hp(fr, m.vocab)
                        if rm:
                            act_room[i] = rm
                        if foes:
                            act_foes[i] = foes
                        act_hp[i] = hp_r
                        slots.append(i)
                        obs_f.append(fr)
                        obs_s.append(act_states[i])

                for i, fut in resets:
                    act_frames[i] = fut.result()
                if not slots:
                    continue

                acts, logits_l, pwins, g_mat, samps = batched_trunk_forward_fast(m, obs_f, obs_s, want_g=use_v2)

                step_f = []
                for b_i, env_i in enumerate(slots):
                    fr = obs_f[b_i]
                    sd_cur = act_seeds[env_i]
                    assert sd_cur is not None
                    pre_hm = None if h_macs[env_i] is None else h_macs[env_i].detach().cpu().numpy().copy()
                    pre_hc = None if h_mics[env_i] is None else h_mics[env_i].detach().cpu().numpy().copy()
                    pre_trend = act_trends[env_i].snapshot()

                    act, comb_lg, nhm, nhc = compute_combined_action(
                        fr,
                        logits_l[b_i],
                        float(pwins[b_i]),
                        None if g_mat is None else g_mat[b_i],
                        adapter,
                        alpha,
                        h_macs[env_i],
                        h_mics[env_i],
                        m.vocab,
                        device,
                        character_name=char_key,
                        ep_tracker=act_trends[env_i],
                    )
                    h_macs[env_i], h_mics[env_i] = nhm, nhc

                    if gate_cfg is not None and (not act_triggered[env_i]):
                        trig, _, _ = check_v22_boss_gate(fr, comb_lg, m.vocab, gate_cfg, p_win=float(pwins[b_i]))
                        if trig:
                            act_triggered[env_i] = True
                            trigger_prefixes[sd_cur] = {
                                "seed": sd_cur,
                                "gate_step_id": int(fr.step_id),
                                "prefix_actions": list(act_actions[env_i]),
                                "h_macro": pre_hm,
                                "h_micro": pre_hc,
                                "trend_snapshot": pre_trend,
                            }

                    act_actions[env_i].append(act)
                    st = obs_s[b_i]
                    if st.history is not None:
                        st.history.record(fr, samps[b_i], act)
                    if st.cycle is not None:
                        st.cycle.record(fr, act)
                    total_dec += 1
                    step_f.append((env_i, pool.submit(send_and_recv, procs[env_i], encode_step(fr.step_id, act))))
                for env_i, fut in step_f:
                    act_frames[env_i] = fut.result()
    finally:
        q_msg = encode_quit()
        for p in procs:
            try:
                if p.stdin:
                    write_message(p.stdin, q_msg)
                p.wait(timeout=2)
            except Exception:
                p.kill()

    order = {s: idx for idx, s in enumerate(seeds)}
    episodes.sort(key=lambda e: order.get(e["seed"], 999999))
    return episodes, trigger_prefixes


def run_single_boss_cvar_from_prefix(
    m: advisor_infer.LoadedModel,
    prefix_info: dict[str, Any],
    *,
    ascension: int,
    adapter: V22TrunkResidualAdapter | V23MacroShapedAdapter | None,
    alpha: float,
    gate_cfg: V22BossGateConfig,
    dotnet: str = "/home/gaohan/.dotnet9/dotnet",
    host_dll: str = "/home/gaohan/spire_host_linux/release/SpireHost.dll",
    game_dir: str = "/home/gaohan/spire_host_linux/game",
    worker_id: int = 0,
    gpu_lock: threading.Lock | None = None,
    character_name: str | None = None,
    collect_exit_samples: bool = False,
    stop_after_searches: int = 0,
) -> dict[str, Any]:
    """在独立 --serve --search 宿主上快进确定性前缀至首次触发步 t_0, 并执行真引擎 Linux fork(2) CVaR 搜索 (支持提取 ExIt 蒸馏样本)."""
    device = m.device
    use_v2 = adapter is not None and alpha > 0.0
    seed_str = prefix_info["seed"]
    prefix_actions: list[int] = prefix_info["prefix_actions"]
    full_actions: list[int] = list(prefix_info.get("full_actions", []))
    expected_gate_step_id = int(prefix_info["gate_step_id"])

    sock_path = f"/tmp/spire-v22cvar-{os.getpid()}-{worker_id}-{int(time.time()*1000)%100000}.sock"
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(sock_path)
    listener.listen(64)
    listener.settimeout(60.0)

    host_env = {
        **os.environ,
        "SPIREHOST_GAME_DIR": game_dir,
        "DOTNET_EnableWriteXorExecute": "0",
        "DOTNET_TieredCompilation": "0",
        "DOTNET_TC_QuickJit": "0",
        "DOTNET_GCConserveMemory": "9",
        "DOTNET_GCHeapHardLimitPercent": "6",
        "DOTNET_EnableDiagnostics": "0",
        "DOTNET_PROCESSOR_COUNT": "2",
    }
    proc = subprocess.Popen(
        [dotnet, host_dll, "--serve", "--search"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
        env=host_env,
    )
    seed_stream = FairSeedStream(20261211 + abs(hash(seed_str)) % 100000)
    tag_counter = 0

    def parent_call(msg: bytes) -> bytes:
        assert proc.stdin is not None and proc.stdout is not None
        write_message(proc.stdin, msg)
        raw = read_message(proc.stdout)
        if raw is None:
            raise EOFError(f"Search host EOF on {seed_str}")
        return raw

    try:
        char_key, char_cid = resolve_char_name_and_id(m, character_name)
        fr = parse_frame(
            parent_call(
                encode_reset(
                    ResetCmd(
                        characters=(char_cid,),
                        ascension=ascension,
                        seed=seed_to_wire(seed_str),
                        flags=int(m.reset_flags),
                    )
                )
            )
        )
        st = m.make_trackers()
        ep_tracker = EpisodeTrendTracker.from_snapshot(prefix_info.get("trend_snapshot"))

        # 1. 无 GPU 极速重放确定性前缀 actions[:t_0], 同步维护 history & cycle 追踪器!
        for act_p in prefix_actions:
            enc_p = m.tok.encode_batch([fr], sort=False)
            samp_p = enc_p.samples()[0]
            if st.history is not None:
                st.history.observe(fr)
                st.history.record(fr, samp_p, act_p)
            if st.cycle is not None:
                st.cycle.observe(fr, samp_p)
                st.cycle.record(fr, act_p)
            fr = parse_frame(parent_call(encode_step(fr.step_id, act_p)))

        assert int(fr.step_id) == expected_gate_step_id, (
            f"Prefix replay step_id mismatch on {seed_str}: got {fr.step_id} != {expected_gate_step_id}"
        )

        h_mac: torch.Tensor | None = None
        h_mic: torch.Tensor | None = None
        if use_v2 and adapter is not None:
            if prefix_info.get("h_macro") is not None and prefix_info.get("h_micro") is not None:
                h_mac = torch.from_numpy(prefix_info["h_macro"]).to(device)
                h_mic = torch.from_numpy(prefix_info["h_micro"]).to(device)
            else:
                h_mac, h_mic = adapter.init_memories(1, device)

        searches = 0
        searches_by_floor: dict[int, int] = {}
        overrides = 0
        exit_collected: list[dict[str, Any]] = []
        decisions = len(prefix_actions)
        last_floor = 0
        last_room = ""
        last_foes: list[str] = []
        last_hp = 0.0

        def locked_fwd(f_list: list[advisor_infer.Frame], s_list: list[Any], want_g_flag: bool) -> Any:
            if gpu_lock is not None:
                with gpu_lock:
                    return batched_trunk_forward_fast(m, f_list, s_list, want_g=want_g_flag)
            return batched_trunk_forward_fast(m, f_list, s_list, want_g=want_g_flag)

        while not fr.is_terminal:
            if len(fr.gvals) > int(G.TOTAL_FLOOR):
                last_floor = int(fr.gvals[int(G.TOTAL_FLOOR)])
            rm, foes, hp_r = extract_room_foes_hp(fr, m.vocab)
            if rm:
                last_room = rm
            if foes:
                last_foes = foes
            last_hp = hp_r

            _, logits_l, pwins, g_mat, samps = locked_fwd([fr], [st], use_v2 or collect_exit_samples)
            samp = samps[0]
            pre_hm_np = None if h_mac is None else h_mac[0].detach().float().cpu().numpy().copy()
            pre_hc_np = None if h_mic is None else h_mic[0].detach().float().cpu().numpy().copy()
            pre_trend_step = ep_tracker.snapshot()
            if gpu_lock is not None:
                with gpu_lock:
                    chosen, comb_lg, h_mac, h_mic = compute_combined_action(
                        fr, logits_l[0], float(pwins[0]), None if g_mat is None else g_mat[0],
                        adapter, alpha, h_mac, h_mic, m.vocab, device,
                        character_name=char_key, ep_tracker=ep_tracker,
                    )
            else:
                chosen, comb_lg, h_mac, h_mic = compute_combined_action(
                    fr, logits_l[0], float(pwins[0]), None if g_mat is None else g_mat[0],
                    adapter, alpha, h_mac, h_mic, m.vocab, device,
                    character_name=char_key, ep_tracker=ep_tracker,
                )

            if searches_by_floor.get(last_floor, 0) < gate_cfg.max_searches_per_episode:
                trig, cand_acts, cand_logp = check_v22_boss_gate(
                    fr, comb_lg, m.vocab, gate_cfg, p_win=float(pwins[0])
                )
            else:
                trig, cand_acts, cand_logp = False, np.array([], dtype=np.int64), np.array([], dtype=np.float64)
            if trig:
                m_cand = len(cand_acts)
                u_univ = gate_cfg.num_universes
                total_k = m_cand * u_univ
                tag_counter += 1
                tag = tag_counter
                univ_seeds = [seed_stream.next_u64() for _ in range(u_univ)]
                fork_seeds = [univ_seeds[u_i] for _m_i in range(m_cand) for u_i in range(u_univ)]
                child_meta = [(m_i, u_i) for m_i in range(m_cand) for u_i in range(u_univ)]

                reply = parent_call(encode_fork_cmd(fr.step_id, fork_seeds, tag=tag, sock_path=sock_path))
                if wire_msg_type(reply) == MSG_FORKED:
                    searches += 1
                    searches_by_floor[last_floor] = searches_by_floor.get(last_floor, 0) + 1
                    socks: list[socket.socket | None] = [None] * total_k
                    c_frames: list[advisor_infer.Frame | None] = [None] * total_k
                    c_states: list[Any] = [clone_game_trackers(st) for _ in range(total_k)]
                    ret_mat = np.zeros((m_cand, u_univ), dtype=np.float64)
                    done_f = [False] * total_k
                    fork_ok = True
                    try:
                        for _ in range(total_k):
                            conn, _ = listener.accept()
                            conn.settimeout(45.0)
                            h_raw = recv_sock_msg(conn)
                            assert h_raw is not None
                            _, h_tag, c_idx = parse_hello_msg(h_raw)
                            assert h_tag == tag and 0 <= c_idx < total_k
                            f_raw = recv_sock_msg(conn)
                            assert f_raw is not None
                            socks[c_idx] = conn
                            c_frames[c_idx] = parse_frame(f_raw)

                        for c_idx in range(total_k):
                            m_i, _u_i = child_meta[c_idx]
                            a_root = int(cand_acts[m_i])
                            cf = c_frames[c_idx]
                            cs = c_states[c_idx]
                            assert cf is not None and socks[c_idx] is not None
                            if cs.history is not None:
                                cs.history.record(cf, samp, a_root)
                            if cs.cycle is not None:
                                cs.cycle.record(cf, a_root)
                            socks[c_idx].sendall(encode_step(cf.step_id, a_root))

                        for depth in range(gate_cfg.rollout_horizon):
                            act_idx_list: list[int] = []
                            b_f: list[advisor_infer.Frame] = []
                            b_s: list[Any] = []
                            for c_idx in range(total_k):
                                if done_f[c_idx]:
                                    continue
                                conn = socks[c_idx]
                                assert conn is not None
                                msg = recv_sock_msg(conn)
                                if msg is None:
                                    done_f[c_idx] = True
                                    continue
                                mt = wire_msg_type(msg)
                                m_i, u_i = child_meta[c_idx]
                                if mt == MSG_FIGHT_END:
                                    fe = parse_fight_end_msg(msg)
                                    follow = recv_sock_msg(conn)
                                    post_pw = 1.0 if fe["won"] else 0.0
                                    if follow is not None and wire_msg_type(follow) == int(MsgType.OBS):
                                        pf = parse_frame(follow)
                                        _, _, pw_a, _, _ = locked_fwd([pf], [c_states[c_idx]], False)
                                        post_pw = float(pw_a[0])
                                    if fe["won"]:
                                        ret_mat[m_i, u_i] = 1.0 + 0.35 * fe["hp_ratio"] + 0.45 * post_pw
                                    else:
                                        ret_mat[m_i, u_i] = -1.0 + 0.15 * fe["hp_ratio"]
                                    done_f[c_idx] = True
                                else:
                                    fn = parse_frame(msg)
                                    if fn.is_terminal:
                                        ret_mat[m_i, u_i] = 1.80 if int(fn.result) == int(Result.WIN) else -1.0
                                        done_f[c_idx] = True
                                    else:
                                        act_idx_list.append(c_idx)
                                        b_f.append(fn)
                                        b_s.append(c_states[c_idx])

                            if not act_idx_list:
                                break

                            c_acts, _, c_pws, _, c_samps = locked_fwd(b_f, b_s, False)
                            is_last = depth == (gate_cfg.rollout_horizon - 1)
                            for pos, c_idx in enumerate(act_idx_list):
                                m_i, u_i = child_meta[c_idx]
                                fc = b_f[pos]
                                if is_last:
                                    _, _, hr = extract_room_foes_hp(fc, m.vocab)
                                    ret_mat[m_i, u_i] = (2.0 * float(c_pws[pos]) - 0.35) + 0.35 * hr
                                    done_f[c_idx] = True
                                else:
                                    an = int(c_acts[pos])
                                    sc = b_s[pos]
                                    if sc.history is not None:
                                        sc.history.record(fc, c_samps[pos], an)
                                    if sc.cycle is not None:
                                        sc.cycle.record(fc, an)
                                    conn = socks[c_idx]
                                    assert conn is not None
                                    conn.sendall(encode_step(fc.step_id, an))
                    except (TimeoutError, OSError, EOFError, AssertionError) as fork_exc:
                        fork_ok = False
                        print(f"  [CVaR-Fork-Skip seed={seed_str} step={fr.step_id}] ({fork_exc}) -> keeping greedy action", flush=True)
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

                    if fork_ok:
                        best_m, cvar_scores, _, _ = compute_cvar_action_scores(
                            ret_mat,
                            cand_logp,
                            cvar_alpha=gate_cfg.cvar_alpha,
                            cvar_weight=gate_cfg.cvar_weight,
                            prior_coef=gate_cfg.prior_coef,
                        )
                        new_act = int(cand_acts[best_m])
                        if collect_exit_samples and g_mat is not None and pre_hm_np is not None and pre_hc_np is not None:
                            ex_tr = EpisodeTrendTracker.from_snapshot(pre_trend_step)
                            ex_mac, ex_mic, ex_af, _, ex_ismac, _ = extract_v23_step_features(
                                fr, logits_l[0], float(pwins[0]), m.vocab, schema_mod,
                                character_name=char_key, ep_tracker=ex_tr,
                            )
                            n_act_cur = len(logits_l[0])
                            tgt_probs = np.zeros((n_act_cur,), dtype=np.float32)
                            sc_shift = (np.asarray(cvar_scores, dtype=np.float64) - float(np.max(cvar_scores))) / 0.18
                            sc_exp = np.exp(np.clip(sc_shift, -20.0, 0.0))
                            sc_probs = sc_exp / max(1e-8, float(np.sum(sc_exp)))
                            for m_k, a_k in enumerate(cand_acts):
                                if 0 <= int(a_k) < n_act_cur:
                                    tgt_probs[int(a_k)] = float(sc_probs[m_k])
                            exit_collected.append(
                                {
                                    "g": g_mat[0].astype(np.float32).copy(),
                                    "mac": ex_mac,
                                    "mic": ex_mic,
                                    "af": ex_af.astype(np.float32),
                                    "base_lg": logits_l[0].astype(np.float32).copy(),
                                    "hm": pre_hm_np,
                                    "hc": pre_hc_np,
                                    "is_mac": ex_ismac,
                                    "sample": clone_owned_sample(samp),
                                    "target_probs": tgt_probs,
                                    "best_act": new_act,
                                    "was_override": new_act != chosen,
                                }
                            )
                        if new_act != chosen:
                            overrides += 1
                        chosen = new_act
                        if stop_after_searches > 0 and searches >= stop_after_searches:
                            break
            elif overrides == 0 and decisions < len(full_actions):
                cand_ref = int(full_actions[decisions])
                if 0 <= cand_ref < fr.n_actions:
                    chosen = cand_ref

            if st.history is not None:
                st.history.record(fr, samp, chosen)
            if st.cycle is not None:
                st.cycle.record(fr, chosen)
            decisions += 1
            fr = parse_frame(parent_call(encode_step(fr.step_id, chosen)))

        fl = int(fr.gvals[G.TOTAL_FLOOR]) if len(fr.gvals) > int(G.TOTAL_FLOOR) else last_floor
        if fl <= 0:
            fl = last_floor
        won = int(fr.result) == int(Result.WIN)
        out_rec: dict[str, Any] = {
            "seed": seed_str,
            "win": won,
            "floor": fl,
            "decisions": decisions,
            "room_type": last_room,
            "foes": last_foes,
            "end_hp_ratio": round(last_hp if won else 0.0, 4),
            "triggered_boss_gate": True,
            "searches_triggered": searches,
            "greedy_overrides": overrides,
        }
        if collect_exit_samples:
            out_rec["exit_samples"] = exit_collected
        return out_rec
    finally:
        try:
            if proc.stdin:
                write_message(proc.stdin, encode_quit())
            proc.wait(timeout=2)
        except Exception:
            proc.kill()
        try:
            listener.close()
        except Exception:
            pass
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass


def evaluate_boss_cvar_panel_from_prefixes(
    m: advisor_infer.LoadedModel,
    base_episodes: Sequence[dict[str, Any]],
    trigger_prefixes: dict[str, dict[str, Any]],
    *,
    ascension: int,
    adapter: V22TrunkResidualAdapter | V23MacroShapedAdapter | None,
    alpha: float,
    gate_cfg: V22BossGateConfig,
    label: str = "Boss-CVaR",
    max_search_workers: int = 3,
    dotnet: str = "/home/gaohan/.dotnet9/dotnet",
    host_dll: str = "/home/gaohan/spire_host_linux/release/SpireHost.dll",
    game_dir: str = "/home/gaohan/spire_host_linux/game",
    character_name: str | None = None,
) -> list[dict[str, Any]]:
    """对所有触发 Boss 门控的种子 (含胜局与败局, 严格双向公平校验!) 并行执行真引擎 Linux fork(2) CVaR 推演."""
    out_map: dict[str, dict[str, Any]] = {}
    trig_seeds = [e["seed"] for e in base_episodes if e["seed"] in trigger_prefixes]
    print(
        f"=== [{label}] Exact Prefix Equivalence: {len(base_episodes) - len(trig_seeds)}/{len(base_episodes)} seeds "
        f"had 0 Boss-gate triggers (mathematically identical); running live fork(2) CVaR search on all "
        f"{len(trig_seeds)} triggered seeds across {max_search_workers} parallel search hosts ===",
        flush=True,
    )

    base_by_seed = {e["seed"]: e for e in base_episodes}
    for sd, ep in base_by_seed.items():
        if sd not in trigger_prefixes:
            out_map[sd] = {**ep, "searches_triggered": 0, "greedy_overrides": 0}

    gpu_lock = threading.Lock()

    def _work(item: tuple[int, str]) -> tuple[int, str, dict[str, Any]]:
        idx, sd = item
        try:
            r = run_single_boss_cvar_from_prefix(
                m,
                trigger_prefixes[sd],
                ascension=ascension,
                adapter=adapter,
                alpha=alpha,
                gate_cfg=gate_cfg,
                dotnet=dotnet,
                host_dll=host_dll,
                game_dir=game_dir,
                worker_id=idx,
                gpu_lock=gpu_lock,
                character_name=character_name,
            )
            if int(r.get("greedy_overrides", 0)) == 0:
                return idx, sd, {
                    **base_by_seed[sd],
                    "searches_triggered": int(r.get("searches_triggered", 0)),
                    "greedy_overrides": 0,
                }
            return idx, sd, r
        except Exception as exc:
            print(f"  [CVaR-Worker-Fallback seed={sd}] ({exc}) -> keeping Arm B outcome", flush=True)
            return idx, sd, {**base_by_seed[sd], "searches_triggered": 0, "greedy_overrides": 0}

    done_cnt = 0
    with ThreadPoolExecutor(max_workers=max(1, max_search_workers)) as sp:
        futs = [sp.submit(_work, item) for item in enumerate(trig_seeds, 1)]
        for fut in as_completed(futs):
            idx, sd, res = fut.result()
            done_cnt += 1
            out_map[sd] = res
            b_win = bool(base_by_seed[sd]["win"])
            c_win = bool(res["win"])
            tag = ""
            if (not b_win) and c_win:
                tag = " *** RESCUED (LOSS -> WIN)! ***"
            elif b_win and (not c_win):
                tag = " [REGRESSED (WIN -> LOSS)]"
            print(
                f"  [{label} {done_cnt:2d}/{len(trig_seeds)}] seed={sd} | NoSearch={'WIN ' if b_win else 'LOSS'} -> "
                f"CVaR={'WIN ' if c_win else 'LOSS'} (fl={res['floor']}, searches={res['searches_triggered']}, "
                f"overrides={res['greedy_overrides']}){tag}",
                flush=True,
            )

    return [out_map[e["seed"]] for e in base_episodes]


def wilson_ci_95(wins: int, n: int) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = wins / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def exact_mcnemar_paired(eps_a: Sequence[dict[str, Any]], eps_b: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """同种子配对精确 McNemar 检验 (对比策略 B 相对策略 A 的净胜场提升与双侧/单侧精确二项 p 值)."""
    map_a = {e["seed"]: bool(e["win"]) for e in eps_a}
    map_b = {e["seed"]: bool(e["win"]) for e in eps_b}
    common = [e["seed"] for e in eps_a if e["seed"] in map_b]
    both_win = sum(1 for s in common if map_a[s] and map_b[s])
    both_loss = sum(1 for s in common if (not map_a[s]) and (not map_b[s]))
    rescued = [s for s in common if (not map_a[s]) and map_b[s]]     # A 输 -> B 赢
    regressed = [s for s in common if map_a[s] and (not map_b[s])]   # A 赢 -> B 输

    b01 = len(rescued)
    b10 = len(regressed)
    m = b01 + b10
    if m == 0:
        p_one = 1.0
        p_two = 1.0
    else:
        k_max = max(b01, b10)
        tail = sum(math.comb(m, k) for k in range(k_max, m + 1)) / (2.0 ** m)
        p_one = sum(math.comb(m, k) for k in range(b01, m + 1)) / (2.0 ** m) if b01 >= b10 else 1.0
        p_two = min(1.0, 2.0 * tail)

    return {
        "n_paired": len(common),
        "both_win": both_win,
        "both_loss": both_loss,
        "rescued_count": b01,
        "regressed_count": b10,
        "net_win_gain": b01 - b10,
        "rescued_seeds": rescued,
        "regressed_seeds": regressed,
        "mcnemar_p_one_sided": round(float(p_one), 5),
        "mcnemar_p_two_sided": round(float(p_two), 5),
    }
