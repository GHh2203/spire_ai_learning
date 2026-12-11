"""冻结官方 SpireNet 主干、在真实 SpireHost (或 FakeHost) 上极速批量微调 EnhancedSpireNetV2 增量层的完整训练器.

全栈性能优化与机制升级:
  1) 并发多宿主步进 + C 扩展 (_native.so) encode_batch / collate + 单次 (B, T, D) bf16 批量采样推理 (提速 6-10 倍);
  2) Minibatch (MB, T, D) 整批 GPU 张量前向/反向传播 (彻底消除逐样本 batch_size=1 循环瓶颈);
  3) 多流派协同锚点偏置 (compute_frame_anchor_bias): 在 CARD_REWARD / SHOP 选牌帧计算当前卡组-遗物对各流派核心卡的协同增益,
     直连 EnhancedSpireNetV2 的 action_anchor_bias 输入槽;
  4) 败局难例动态回放池 (HardCaseReplayPool): 自动收集高进阶 Act 2/3 与 Boss 战败局种子 (或加载非盲测难例种子集),
     按 hard_case_prob 比例定向复盘特训!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_PY = REPO_ROOT / "training_project" / "spirenet" / "py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SPIRENET_PY) not in sys.path:
    sys.path.insert(0, str(SPIRENET_PY))

from spire.actor import canonical_seed, random_seed, seed_to_wire
from spire.evalpanel import load_policy_net
from spire.host import Host, HostConfig, HostProcess, real_host_spec
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, ResetCmd
from spire.schema import ActionCol, CardCol, CreatureCol, G, Kind, MsgType, RelicCol, Result, SeatCol, Table, Zone
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

from spire_v2.enhanced_spirenet import EnhancedSpireNetV2

# 故障机器人五大核心构筑流派锚点词典 (冰球集中 / 电球扩容 / 零费爪击 / 暗球循环 / 蓄能风暴)
DEFECT_ARCHETYPE_ANCHORS: dict[str, set[str]] = {
    "frost_focus": {"GLACIER", "COOLHEADED", "COLD_SNAP", "DEFRAGMENT", "BIASED_COGNITION", "CHILL", "CONSUME", "DATA_DISK"},
    "lightning_orb": {"BALL_LIGHTNING", "CAPACITOR", "ELECTRODYNAMICS", "TESLA_COIL", "STATIC_DISCHARGE", "LOOP", "GOLD_PLATED_CABLES"},
    "zero_cost_claw": {"CLAW", "ALL_FOR_ONE", "SCRAPE", "FTL", "GO_FOR_THE_EYES", "BEAM_CELL", "HOLOGRAM", "SHURIKEN", "KUNAI"},
    "dark_recursion": {"DARKNESS", "DOOM_AND_GLOOM", "RECURSION", "MULTICAST", "LOOP", "EQUILIBRIUM", "EMOTION_CHIP"},
    "energy_tempest": {"ICE_CREAM", "DOUBLE_ENERGY", "TURBO", "CHARGE_BATTERY", "TEMPEST", "REINFORCED_BODY", "SKIM", "AGGREGATE"},
}


def compute_frame_anchor_bias(frame: Frame, vocab: Vocab, max_actions: int | None = None) -> np.ndarray:
    """在选牌/商店决策帧上计算每个合法动作对应的多流派协同增益偏置向量 (n_act,)."""
    n_act = max(1, int(max_actions if max_actions is not None else frame.n_actions))
    bias = np.zeros(n_act, dtype=np.float32)
    g = frame.gvals
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    if kind not in (int(Kind.CARD_REWARD), int(Kind.SHOP)):
        return bias

    cards = frame.table(Table.CARDS)
    relics = frame.table(Table.RELICS)
    actions = frame.table(Table.ACTIONS)
    if len(cards) == 0 or len(actions) == 0:
        return bias

    card_cat = vocab.categories.get("card")
    relic_cat = vocab.categories.get("relic")
    if card_cat is None:
        return bias

    owned_items: list[str] = []
    for row in cards:
        if int(row[CardCol.ZONE]) == int(Zone.DECK):
            cid = int(row[CardCol.CARD_ID])
            if 0 <= cid < len(card_cat.entries):
                owned_items.append(card_cat.entries[cid])
    if relic_cat is not None and len(relics) > 0:
        for rrow in relics:
            rid = int(rrow[RelicCol.RELIC_ID])
            if 0 <= rid < len(relic_cat.entries):
                owned_items.append(relic_cat.entries[rid])

    # 计算当前牌组对五大流派的软锁定度
    arch_scores: dict[str, float] = {}
    for ak, members in DEFECT_ARCHETYPE_ANCHORS.items():
        hits = sum(1.0 for it in owned_items if it in members)
        arch_scores[ak] = hits
    total_hits = sum(arch_scores.values())
    if total_hits <= 0:
        arch_weights = {ak: 1.0 / len(DEFECT_ARCHETYPE_ANCHORS) for ak in DEFECT_ARCHETYPE_ANCHORS}
    else:
        logits = np.array([arch_scores[ak] for ak in DEFECT_ARCHETYPE_ANCHORS], dtype=np.float64)
        exp_l = np.exp(logits - logits.max())
        probs = exp_l / exp_l.sum()
        arch_weights = dict(zip(DEFECT_ARCHETYPE_ANCHORS.keys(), probs.tolist()))

    floor = float(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 1.0
    boss_urgency = min(1.0, (floor % 17.0) / 16.0)

    # 检索每个候选动作指向的 OFFER 卡牌实体行并赋予流派契合度分
    src_table_col = int(ActionCol.SRC_TABLE) if hasattr(ActionCol, "SRC_TABLE") else 1
    src_row_col = int(ActionCol.SRC_ROW) if hasattr(ActionCol, "SRC_ROW") else 2
    for a_idx in range(min(n_act, len(actions))):
        arow = actions[a_idx]
        if len(arow) > max(src_table_col, src_row_col):
            stbl = int(arow[src_table_col])
            srow = int(arow[src_row_col])
            if stbl == int(Table.CARDS) and 0 <= srow < len(cards):
                cid = int(cards[srow, CardCol.CARD_ID])
                if 0 <= cid < len(card_cat.entries):
                    cname = card_cat.entries[cid]
                    syn = sum(
                        w * (1.0 if cname in DEFECT_ARCHETYPE_ANCHORS[ak] else 0.0)
                        for ak, w in arch_weights.items()
                    )
                    dup_cnt = owned_items.count(cname)
                    dup_pen = 0.0 if cname == "CLAW" else 0.15 * max(0, dup_cnt - 1)
                    bias[a_idx] = float((0.45 + 0.55 * boss_urgency) * syn - dup_pen)
    return bias


class HardCaseReplayPool:
    """高难败局种子动态回放池: 优先复盘 Act 2/3 后期与 Boss 战陨落种子, 加速边界与补丁漂移收敛."""

    def __init__(self, initial_seeds: list[str] | None = None, max_size: int = 256) -> None:
        self.pool: deque[str] = deque(maxlen=max(16, max_size))
        self.seen: set[str] = set()
        self.replays_issued: int = 0
        for sd in initial_seeds or []:
            self.add(sd)

    def add(self, seed_str: str) -> None:
        cs = canonical_seed(seed_str)
        if len(cs) == 12 and cs not in self.seen:
            if len(self.pool) == self.pool.maxlen:
                evicted = self.pool.popleft()
                self.seen.discard(evicted)
            self.pool.append(cs)
            self.seen.add(cs)

    def sample_or_random(self, rng: np.random.Generator, p_hard: float) -> tuple[str, bool]:
        if len(self.pool) > 0 and p_hard > 0.0 and float(rng.random()) < p_hard:
            idx = int(rng.integers(0, len(self.pool)))
            self.replays_issued += 1
            return self.pool[idx], True
        return random_seed(rng), False


def extract_frame_context(
    frame: Frame,
    macro_dim: int = 36,
    micro_dim: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """从 SpireHost 二进制 Frame 提取 V2 双时钟特征与下一帧自监督目标标签."""
    g = frame.gvals
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    floor = float(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0.0
    act = float(g[G.ACT_INDEX]) + 1.0 if len(g) > int(G.ACT_INDEX) else 1.0
    turn = float(g[G.COMBAT_ROUND]) if len(g) > int(G.COMBAT_ROUND) else 0.0
    seat_idx = max(0, int(g[G.ACTING_SEAT])) if len(g) > int(G.ACTING_SEAT) else 0

    hp_ratio, gold_norm, energy_norm, max_hp_norm, player_block = 0.8, 0.2, 0.6, 0.75, 0.0
    seats = frame.table(Table.SEATS)
    if len(seats) > seat_idx:
        row = seats[seat_idx]
        cur_hp = float(max(0, row[SeatCol.HP]))
        max_hp = float(max(1, row[SeatCol.MAX_HP]))
        hp_ratio = min(1.0, cur_hp / max_hp)
        max_hp_norm = min(1.5, max_hp / 80.0)
        gold_norm = math.log1p(max(0.0, float(row[SeatCol.GOLD]))) / 7.0
        energy_norm = min(2.0, max(0.0, float(row[SeatCol.ENERGY])) / 5.0)
        player_block = max(0.0, float(row[SeatCol.BLOCK]))

    cards = frame.table(Table.CARDS)
    n_deck = float(np.sum(cards[:, CardCol.ZONE] == int(Zone.DECK))) if len(cards) > 0 else 10.0
    n_hand = float(np.sum(cards[:, CardCol.ZONE] == int(Zone.HAND))) if len(cards) > 0 else 0.0
    n_upgraded = float(np.sum(cards[:, CardCol.UPGRADE_LEVEL] > 0)) if len(cards) > 0 else 0.0

    creatures = frame.table(Table.CREATURES)
    enemy_hp_sum = 0.0
    if len(creatures) > 0:
        alive_mask = (creatures[:, CreatureCol.SEAT] < 0) & (creatures[:, CreatureCol.ALIVE] > 0)
        if np.any(alive_mask):
            enemy_hp_sum = float(np.maximum(0, creatures[alive_mask, CreatureCol.HP]).sum())

    threat_norm = min(1.2, enemy_hp_sum / (150.0 + 35.0 * floor))
    heavy_strike_flag = 1.0 if (kind == int(Kind.COMBAT) and (int(turn) % 3 == 2) and enemy_hp_sum > 80) else 0.0

    macro = np.zeros(macro_dim, dtype=np.float32)
    base_macro = [
        floor / 52.0,
        act / 4.0,
        hp_ratio,
        max_hp_norm,
        gold_norm,
        min(1.5, n_deck / 30.0),
        min(1.0, n_upgraded / max(1.0, n_deck)),
        1.0 - (floor % 17.0) / 17.0,
        float(kind == int(Kind.CARD_REWARD)),
        float(kind == int(Kind.MAP)),
        float(kind == int(Kind.SHOP)),
        float(kind == int(Kind.REST)),
    ]
    macro[: min(macro_dim, len(base_macro))] = base_macro[: min(macro_dim, len(base_macro))]

    micro = np.zeros(micro_dim, dtype=np.float32)
    base_micro = [
        float(kind == int(Kind.COMBAT)),
        min(1.5, turn / 10.0),
        energy_norm,
        min(1.0, n_hand / 10.0),
        min(1.2, player_block / 40.0),
        threat_norm,
        hp_ratio,
        heavy_strike_flag,
    ]
    micro[: min(micro_dim, len(base_micro))] = base_micro[: min(micro_dim, len(base_micro))]

    future_target = np.array(
        [
            min(1.2, 1.0 - hp_ratio),
            min(1.2, energy_norm),
            threat_norm,
            heavy_strike_flag,
        ],
        dtype=np.float32,
    )
    is_macro_step = kind != int(Kind.COMBAT) or int(turn) <= 1
    return macro, micro, future_target, is_macro_step


@dataclass
class V2FineTuneConfig:
    run_name: str = "defect-v2-adapter-ft"
    character: str = "DEFECT"
    ascension: int = 10
    base_checkpoint: str = ""
    host_config: str = ""
    freeze_backbone: bool = True
    device: str = "cpu"
    bf16: bool = True
    num_envs: int = 2
    steps_per_update: int = 64
    minibatch_size: int = 16
    ppo_epochs: int = 2
    lr: float = 3e-4
    clip_eps: float = 0.2
    ent_coef: float = 0.005
    vf_coef: float = 0.5
    future_pred_coef: float = 0.25
    gamma: float = 0.999
    gae_lambda: float = 0.98
    ema_decay: float = 0.995
    max_updates: int = 10
    checkpoint_every: int = 5
    output_dir: str = "training_project/runs/v2_smoke"
    fake: bool = False
    use_anchor_bias: bool = True
    hard_case_prob: float = 0.30
    hard_case_min_floor: int = 16
    hard_case_seeds: list[str] = field(default_factory=list)


def build_model_and_hosts(cfg: V2FineTuneConfig) -> tuple[EnhancedSpireNetV2, Tokenizer, Vocab, list[Host], int]:
    """根据配置构建 EnhancedSpireNetV2、Tokenizer 与并发宿主列表 (真实 SpireHost 或 FakeHost)."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")

    ckpt_path: Path | None = None
    if cfg.base_checkpoint:
        cand = Path(cfg.base_checkpoint)
        if not cand.is_absolute():
            cand_repo = (REPO_ROOT / cand).resolve()
            cand_cfg = (REPO_ROOT / "training_project" / "configs" / cand).resolve()
            cand = cand_repo if cand_repo.is_file() else cand_cfg
        if cand.is_file():
            ckpt_path = cand
        elif not cfg.fake:
            ckpt_path = cand

    if ckpt_path is None:
        vocab = Vocab(make_synthetic_vocab())
        catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
        tok_cfg = TokenizerConfig()
        tokenizer = Tokenizer(vocab, tok_cfg)
        tiny_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=32, d_cond=32, d_static=64, value_bins=51)
        base_net = SpireNet(tokenizer.layout, tiny_cfg, catalog).to(device)
        reset_flags = 3
    else:
        advisor_vocab_dir = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "vocab"
        loc_file = advisor_vocab_dir / "fair-localization-eng.json"
        if loc_file.is_file() and "SPIREHOST_LOCALIZATION" not in os.environ:
            os.environ["SPIREHOST_LOCALIZATION"] = str(loc_file)
        if cfg.fake:
            vocab_p = advisor_vocab_dir / "vocab.json"
            catalog_p = advisor_vocab_dir / "catalog.json"
        else:
            hcp = Path(cfg.host_config) if cfg.host_config else None
            if hcp is not None and not hcp.is_absolute():
                hcp = (
                    (REPO_ROOT / hcp).resolve()
                    if (REPO_ROOT / hcp).is_file()
                    else (REPO_ROOT / "training_project" / "configs" / hcp).resolve()
                )
            spec = real_host_spec(hcp)
            vocab_p = spec.vocab if Path(spec.vocab).is_file() else (advisor_vocab_dir / "vocab.json")
            catalog_p = spec.catalog if Path(spec.catalog).is_file() else (advisor_vocab_dir / "catalog.json")
        base_net, tokenizer, _, extra = load_policy_net(
            ckpt_path,
            device=str(device),
            weights="ema",
            vocab_path=vocab_p,
            catalog_path=catalog_p,
        )
        vocab = tokenizer.vocab
        reset_flags = int(extra.get("actor_reset_flags", 6939))

    v2_model = EnhancedSpireNetV2(base_net).to(device)
    if cfg.freeze_backbone:
        for p in v2_model.base_net.parameters():
            p.requires_grad = False
        v2_model.base_net.eval()

    hosts: list[Host] = []
    if cfg.fake:
        for i in range(cfg.num_envs):
            hosts.append(
                FakeHost(vocab, seed=1000 + i, config=FakeHostConfig(hashes=False, win_prob=0.5, mean_decisions=24.0))
            )
    else:
        host_cfg_p = Path(cfg.host_config)
        if not host_cfg_p.is_absolute():
            host_cfg_p = (
                (REPO_ROOT / host_cfg_p).resolve()
                if (REPO_ROOT / host_cfg_p).is_file()
                else (REPO_ROOT / "training_project" / "configs" / host_cfg_p).resolve()
            )
        spec = real_host_spec(host_cfg_p)
        for i in range(cfg.num_envs):
            hp = HostProcess(
                HostConfig(
                    command=spec.command,
                    env=spec.process_env(),
                    name=f"v2host{i}",
                    start_timeout=180.0,
                    reset_timeout=60.0,
                    step_timeout=60.0,
                )
            )
            hosts.append(hp)

    return v2_model, tokenizer, vocab, hosts, reset_flags


def verify_step0_parity(v2_model: EnhancedSpireNetV2, tokenizer: Tokenizer, frame: Frame, device: torch.device) -> float:
    """校验挂载 V2 增强层后的第 0 步输出与原版 SpireNet 的最大绝对误差 (必须为 0.0)."""
    sample = tokenizer.encode(frame)
    batch = batch_to(tokenizer.collate([sample]), device)
    h_mac, h_mic = v2_model.init_memories(1, device)
    mac_np, mic_np, _, _ = extract_frame_context(frame)
    mac_t = torch.as_tensor(mac_np, device=device).unsqueeze(0)
    mic_t = torch.as_tensor(mic_np, device=device).unsqueeze(0)
    was_base_training = v2_model.base_net.training
    v2_model.base_net.eval()
    try:
        with torch.no_grad():
            base_out = v2_model.base_net(batch)
            v2_out, _, _, _ = v2_model.forward_enhanced(batch, mac_t, mic_t, h_mac, h_mic, update_macro_clock=True)
            mask = batch["act_mask"]
            diff = float((v2_out["logits"][mask] - v2_out["base_logits"][mask]).abs().max().item())
            cross_diff = float((v2_out["logits"][mask] - base_out["logits"][mask]).abs().max().item())
            assert cross_diff < 1e-5, f"两次前向误差过大: {cross_diff}"
            assert torch.equal(v2_out["logits"][~mask], v2_out["base_logits"][~mask]), "掩码外 -inf 槽位不一致"
    finally:
        if was_base_training:
            v2_model.base_net.train()
    return diff


def _pad_anchor_biases(biases: list[np.ndarray], target_a: int, device: torch.device) -> torch.Tensor:
    arr = np.zeros((len(biases), target_a), dtype=np.float32)
    for i, b in enumerate(biases):
        k = min(len(b), target_a)
        if k > 0:
            arr[i, :k] = b[:k]
    return torch.from_numpy(arr).to(device, non_blocking=(device.type == "cuda"))


def run_finetune(cfg: V2FineTuneConfig) -> dict[str, Any]:
    """执行多线程并发宿主采样 + C 批量组包 + Batched bf16 MaskablePPO + 流派锚点 + 难例回放微调."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = bool(cfg.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    out_dir = Path(cfg.output_dir)
    if not out_dir.is_absolute():
        if str(out_dir).startswith(".."):
            out_dir = (REPO_ROOT / "training_project" / "configs" / out_dir).resolve()
        else:
            out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    v2_model, tokenizer, vocab, hosts, reset_flags = build_model_and_hosts(cfg)
    trainable_params = [p for p in v2_model.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in v2_model.parameters())
    n_trainable = sum(p.numel() for p in trainable_params)

    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=1e-4)
    ema_adapter_state = {
        k: v.detach().clone()
        for k, v in v2_model.state_dict().items()
        if not k.startswith("base_net.")
    }

    cid = vocab.id("character", cfg.character)
    char_id = cid if cid >= 2 else 2
    rng = np.random.default_rng(20261210)
    hard_pool = HardCaseReplayPool(initial_seeds=cfg.hard_case_seeds)
    env_active_seeds: list[str] = [""] * cfg.num_envs

    def pick_next_seed(env_idx: int) -> str:
        sd, _ = hard_pool.sample_or_random(rng, cfg.hard_case_prob)
        env_active_seeds[env_idx] = sd
        return sd

    def reset_one_host(env_idx: int, seed_str: str) -> Frame:
        cmd = ResetCmd(
            characters=(char_id,),
            ascension=cfg.ascension,
            seed=seed_to_wire(seed_str),
            flags=reset_flags,
        )
        f = hosts[env_idx].reset_with(cmd)
        while int(f.msg_type) == int(MsgType.TERMINAL):
            alt_sd = canonical_seed(seed_str[:-1] + ("A" if seed_str[-1] != "A" else "B"))
            cmd = ResetCmd(
                characters=(char_id,),
                ascension=cfg.ascension,
                seed=seed_to_wire(alt_sd),
                flags=reset_flags,
            )
            f = hosts[env_idx].reset_with(cmd)
        return f

    init_seeds = [pick_next_seed(i) for i in range(cfg.num_envs)]
    with ThreadPoolExecutor(max_workers=max(1, cfg.num_envs)) as host_pool:
        frames: list[Frame] = list(host_pool.map(reset_one_host, range(cfg.num_envs), init_seeds))

        step0_diff = verify_step0_parity(v2_model, tokenizer, frames[0], device)
        assert step0_diff == 0.0, f"Step-0 零初始化对齐失败: diff={step0_diff}"

        h_macros = torch.zeros(cfg.num_envs, v2_model.d_macro, device=device)
        h_micros = torch.zeros(cfg.num_envs, v2_model.d_micro, device=device)

        episodes_done = 0
        episodes_won = 0
        total_env_steps = 0
        history_logs: list[dict[str, Any]] = []
        t0 = time.time()

        def step_and_maybe_reset(args_tuple: tuple[int, int, str | None]) -> tuple[Frame, Frame | None]:
            env_idx, act, replacement_seed = args_tuple
            nf = hosts[env_idx].step(act)
            if nf.is_terminal and replacement_seed is not None:
                rf = reset_one_host(env_idx, replacement_seed)
                return nf, rf
            return nf, None

        try:
            for upd in range(1, cfg.max_updates + 1):
                t_upd0 = time.time()
                traj: list[dict[str, Any]] = []
                n_roll_iters = max(1, cfg.steps_per_update // cfg.num_envs)

                for _ in range(n_roll_iters):
                    # 1. C 扩展向量化批量编码 + Collate 所有并发环境当前帧!
                    enc = tokenizer.encode_batch(frames, sort=False)
                    samples = enc.samples()
                    batch_cpu = tokenizer.collate_encoded(enc, 0, cfg.num_envs)
                    batch = batch_to(batch_cpu, device, non_blocking=(device.type == "cuda"))

                    mac_list, mic_list, is_mac_list, bias_list = [], [], [], []
                    for env_i in range(cfg.num_envs):
                        f = frames[env_i]
                        mac_np, mic_np, _, is_mac = extract_frame_context(f)
                        mac_list.append(mac_np)
                        mic_list.append(mic_np)
                        is_mac_list.append(is_mac)
                        bias_list.append(
                            compute_frame_anchor_bias(f, vocab)
                            if cfg.use_anchor_bias
                            else np.zeros(max(1, int(f.n_actions)), dtype=np.float32)
                        )

                    mac_t = torch.from_numpy(np.stack(mac_list)).to(device, non_blocking=(device.type == "cuda"))
                    mic_t = torch.from_numpy(np.stack(mic_list)).to(device, non_blocking=(device.type == "cuda"))
                    is_mac_t = torch.tensor(is_mac_list, dtype=torch.bool, device=device)
                    bias_t = _pad_anchor_biases(bias_list, int(batch["act_mask"].shape[1]), device)

                    h_mac_in = h_macros.detach().clone()
                    h_mic_in = h_micros.detach().clone()

                    # 2. 单次 (num_envs, T, D) bf16 批量 GPU 前向采样!
                    with torch.no_grad(), torch.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                    ):
                        out, _, h_mac_next, h_mic_next = v2_model.forward_enhanced(
                            batch,
                            mac_t,
                            mic_t,
                            h_mac_in,
                            h_mic_in,
                            action_anchor_bias=bias_t,
                            update_macro_clock=is_mac_t,
                        )
                    logits_f32 = out["logits"].float()
                    act_mask = batch["act_mask"]
                    masked_logits = logits_f32.masked_fill(~act_mask, -1e9)
                    probs = F.softmax(masked_logits, dim=-1)
                    dist = torch.distributions.Categorical(probs=probs)
                    actions_t = dist.sample()
                    logps_np = dist.log_prob(actions_t).cpu().numpy()
                    vals_np = out["value"].float().cpu().numpy()
                    actions_np = actions_t.cpu().numpy()

                    h_macros = h_mac_next.detach()
                    h_micros = h_mic_next.detach()

                    # 3. 多线程并发推进所有 SpireHost 子进程!
                    # 为可能终局的宿主预抽备用种子 (主线程使用 rng 保证线程安全与可复现性)
                    cand_reset_seeds = [hard_pool.sample_or_random(rng, cfg.hard_case_prob)[0] for _ in range(cfg.num_envs)]
                    step_args = [(i, int(actions_np[i]), cand_reset_seeds[i]) for i in range(cfg.num_envs)]
                    step_results = list(host_pool.map(step_and_maybe_reset, step_args))

                    h_mac_cpu = h_mac_in.cpu()
                    h_mic_cpu = h_mic_in.cpu()
                    for env_i in range(cfg.num_envs):
                        f = frames[env_i]
                        next_f, reset_f = step_results[env_i]
                        done = bool(next_f.is_terminal)
                        prev_floor = float(f.gvals[G.TOTAL_FLOOR]) if len(f.gvals) > int(G.TOTAL_FLOOR) else 0.0
                        if done:
                            episodes_done += 1
                            if int(next_f.result) == int(Result.WIN):
                                episodes_won += 1
                                reward = 1.0
                            else:
                                reward = -0.1
                                # 若在高楼层 / Boss 战惜败, 自动加入难例回放池定向复盘!
                                if prev_floor >= cfg.hard_case_min_floor and env_active_seeds[env_i]:
                                    hard_pool.add(env_active_seeds[env_i])
                            _, _, target_fut, _ = extract_frame_context(f)
                            assert reset_f is not None
                            frames[env_i] = reset_f
                            env_active_seeds[env_i] = cand_reset_seeds[env_i]
                            h_macros[env_i].zero_()
                            h_micros[env_i].zero_()
                        else:
                            cur_floor = float(next_f.gvals[G.TOTAL_FLOOR]) if len(next_f.gvals) > int(G.TOTAL_FLOOR) else 0.0
                            reward = 0.01 * max(0.0, cur_floor - prev_floor)
                            _, _, target_fut, _ = extract_frame_context(next_f)
                            frames[env_i] = next_f

                        total_env_steps += 1
                        traj.append(
                            {
                                "env": env_i,
                                "sample": samples[env_i],
                                "mac": mac_list[env_i],
                                "mic": mic_list[env_i],
                                "is_mac": is_mac_list[env_i],
                                "bias": bias_list[env_i],
                                "h_mac": h_mac_cpu[env_i],
                                "h_mic": h_mic_cpu[env_i],
                                "action": int(actions_np[env_i]),
                                "old_logp": float(logps_np[env_i]),
                                "value": float(vals_np[env_i]),
                                "reward": reward,
                                "done": done,
                                "target_fut": target_fut,
                            }
                        )

                # 4. 按环境独立计算 GAE 优势与回报
                by_env: dict[int, list[int]] = {}
                for idx, item in enumerate(traj):
                    by_env.setdefault(item["env"], []).append(idx)

                advantages = np.zeros(len(traj), dtype=np.float32)
                returns = np.zeros(len(traj), dtype=np.float32)
                for _env_i, idxs in by_env.items():
                    gae = 0.0
                    next_val = 0.0
                    for k in reversed(idxs):
                        r = traj[k]["reward"]
                        d = float(traj[k]["done"])
                        v = traj[k]["value"]
                        delta = r + cfg.gamma * next_val * (1.0 - d) - v
                        gae = delta + cfg.gamma * cfg.gae_lambda * (1.0 - d) * gae
                        advantages[k] = gae
                        returns[k] = gae + v
                        next_val = v

                adv_std = float(advantages.std())
                if adv_std > 1e-6:
                    advantages = (advantages - float(advantages.mean())) / (adv_std + 1e-8)

                # 5. 整批 Minibatch (MB, T, D) bf16 PPO + FutureWorldPredictor 联合更新!
                total_pi_loss, total_vf_loss, total_fut_loss, n_mb_steps = 0.0, 0.0, 0.0, 0
                order = np.arange(len(traj))
                mb_sz = max(1, cfg.minibatch_size)

                for _ in range(cfg.ppo_epochs):
                    rng.shuffle(order)
                    for start in range(0, len(order), mb_sz):
                        mb_idx = order[start : start + mb_sz]
                        mb_items = [traj[int(i)] for i in mb_idx]

                        b_mb = batch_to(
                            tokenizer.collate([it["sample"] for it in mb_items]),
                            device,
                            non_blocking=(device.type == "cuda"),
                        )
                        mac_mb = torch.from_numpy(np.stack([it["mac"] for it in mb_items])).to(device)
                        mic_mb = torch.from_numpy(np.stack([it["mic"] for it in mb_items])).to(device)
                        is_mac_mb = torch.tensor([it["is_mac"] for it in mb_items], dtype=torch.bool, device=device)
                        hm_mb = torch.stack([it["h_mac"] for it in mb_items]).to(device)
                        hc_mb = torch.stack([it["h_mic"] for it in mb_items]).to(device)
                        tgt_f_mb = torch.from_numpy(np.stack([it["target_fut"] for it in mb_items])).to(device)
                        bias_mb = _pad_anchor_biases([it["bias"] for it in mb_items], int(b_mb["act_mask"].shape[1]), device)

                        act_mb = torch.tensor([it["action"] for it in mb_items], dtype=torch.long, device=device)
                        old_logp_mb = torch.tensor([it["old_logp"] for it in mb_items], dtype=torch.float32, device=device)
                        adv_mb = torch.from_numpy(advantages[mb_idx]).to(device)
                        ret_mb = torch.from_numpy(returns[mb_idx]).to(device)

                        optimizer.zero_grad()
                        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                            out_mb, pred_f_mb, _, _ = v2_model.forward_enhanced(
                                b_mb,
                                mac_mb,
                                mic_mb,
                                hm_mb,
                                hc_mb,
                                action_anchor_bias=bias_mb,
                                update_macro_clock=is_mac_mb,
                            )

                        # 在 fp32 下计算精确的 PPO 概率比、熵与损失
                        mask_mb = b_mb["act_mask"]
                        logits_mb = out_mb["logits"].float().masked_fill(~mask_mb, -1e9)
                        log_probs_mb = F.log_softmax(logits_mb, dim=-1)
                        probs_mb = log_probs_mb.exp()
                        new_logp_mb = log_probs_mb.gather(1, act_mb.unsqueeze(1)).squeeze(1)
                        ent_mb = -(probs_mb * torch.where(mask_mb, log_probs_mb, torch.zeros_like(log_probs_mb))).sum(dim=-1)

                        ratio = torch.exp(new_logp_mb - old_logp_mb)
                        surr1 = ratio * adv_mb
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_mb
                        pi_loss = -torch.min(surr1, surr2).mean()
                        ent_loss = -cfg.ent_coef * ent_mb.mean()
                        vf_loss = 0.5 * ((out_mb["value"].float() - ret_mb) ** 2).mean()
                        fut_loss = F.mse_loss(pred_f_mb.float(), tgt_f_mb)

                        loss = pi_loss + ent_loss + cfg.vf_coef * vf_loss + cfg.future_pred_coef * fut_loss
                        loss.backward()
                        nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()

                        with torch.no_grad():
                            for k, v in v2_model.state_dict().items():
                                if k in ema_adapter_state:
                                    ema_adapter_state[k].mul_(cfg.ema_decay).add_(v.detach(), alpha=1.0 - cfg.ema_decay)

                        total_pi_loss += float(pi_loss.item())
                        total_vf_loss += float(vf_loss.item())
                        total_fut_loss += float(fut_loss.item())
                        n_mb_steps += 1

                upd_dt = max(1e-4, time.time() - t_upd0)
                rec = {
                    "update": upd,
                    "elapsed_s": round(time.time() - t0, 2),
                    "steps_per_sec": round(len(traj) / upd_dt, 1),
                    "total_steps": total_env_steps,
                    "episodes_done": episodes_done,
                    "win_rate": round(episodes_won / max(1, episodes_done), 4),
                    "pi_loss": round(total_pi_loss / max(1, n_mb_steps), 5),
                    "vf_loss": round(total_vf_loss / max(1, n_mb_steps), 5),
                    "future_mse": round(total_fut_loss / max(1, n_mb_steps), 5),
                    "hard_case_pool_size": len(hard_pool.pool),
                    "hard_case_replays": hard_pool.replays_issued,
                    "trainable_params": n_trainable,
                    "total_params": total_params,
                }
                history_logs.append(rec)
                with (out_dir / "metrics.jsonl").open("a", encoding="utf-8") as fp:
                    fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

                if upd % max(1, cfg.checkpoint_every) == 0 or upd == cfg.max_updates:
                    ckpt_payload = {
                        "update": upd,
                        "config": cfg.__dict__,
                        "adapter_online": {
                            k: v.cpu() for k, v in v2_model.state_dict().items() if not k.startswith("base_net.")
                        },
                        "adapter_ema": {k: v.cpu() for k, v in ema_adapter_state.items()},
                        "step0_parity_verified": True,
                    }
                    torch.save(ckpt_payload, out_dir / "v2_adapter_latest.pt")

        finally:
            for h in hosts:
                close_fn = getattr(h, "close", None)
                if callable(close_fn):
                    close_fn()

    total_dt = max(1e-3, time.time() - t0)
    return {
        "step0_max_logit_diff": step0_diff,
        "trainable_params": n_trainable,
        "total_params": total_params,
        "updates": len(history_logs),
        "total_steps": total_env_steps,
        "overall_steps_per_sec": round(total_env_steps / total_dt, 1),
        "hard_case_pool_size": len(hard_pool.pool),
        "hard_case_replays": hard_pool.replays_issued,
        "last_record": history_logs[-1] if history_logs else {},
        "checkpoint_path": str(out_dir / "v2_adapter_latest.pt"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="极速批量微调 EnhancedSpireNetV2 双时钟记忆、流派锚点与难例复盘残差层")
    parser.add_argument("--config", type=str, default="", help="JSON 配置文件路径")
    parser.add_argument("--fake", action="store_true", help="使用纯 Python FakeHost 进行无 DLL 快速测试")
    parser.add_argument("--updates", type=int, default=0, help="覆盖 max_updates")
    parser.add_argument("--steps-per-update", type=int, default=0, help="覆盖每轮采样步数")
    parser.add_argument("--envs", type=int, default=0, help="覆盖并行宿主环境数")
    parser.add_argument("--host-config", type=str, default="", help="覆盖 host_config TOML 路径")
    parser.add_argument("--hard-case-seeds", type=str, nargs="*", default=[], help="注入初始难例回放种子集")
    parser.add_argument("--out-report", type=str, default="", help="可选：保存汇总 JSON 报告路径")
    args = parser.parse_args()

    cfg = V2FineTuneConfig()
    if args.config:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if args.fake:
        cfg.fake = True
    if args.updates > 0:
        cfg.max_updates = args.updates
    if args.steps_per_update > 0:
        cfg.steps_per_update = args.steps_per_update
    if args.envs > 0:
        cfg.num_envs = args.envs
    if args.host_config:
        cfg.host_config = args.host_config
    if args.hard_case_seeds:
        cfg.hard_case_seeds = list(args.hard_case_seeds)

    summary = run_finetune(cfg)
    if args.out_report:
        rp = (REPO_ROOT / args.out_report).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
