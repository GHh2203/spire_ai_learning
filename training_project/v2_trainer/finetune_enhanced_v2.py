"""冻结官方 SpireNet 主干、在真实 SpireHost (或 FakeHost) 上微调 EnhancedSpireNetV2 增量层的完整训练器.

用法示例:
  1) Mac / CI 本地无 DLL 冒烟训练验证 (--fake):
     python3 training_project/v2_trainer/finetune_enhanced_v2.py --fake --updates 3 --steps-per-update 32 --envs 2

  2) 5070 Ti (16GB) 笔记本真实 sts2.dll + 官方满级权重冻结主干微调:
     python training_project/v2_trainer/finetune_enhanced_v2.py \
         --config training_project/configs/laptop_5070ti_defect_v2_ft.json
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from dataclasses import dataclass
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

from spire.actor import random_seed, seed_to_wire
from spire.evalpanel import load_policy_net
from spire.host import Host, HostConfig, HostProcess, real_host_spec
from spire.model import ModelConfig, SpireNet
from spire.proto import Frame, ResetCmd
from spire.schema import CardCol, CreatureCol, G, Kind, MsgType, Result, SeatCol, Table, Zone
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

from spire_v2.enhanced_spirenet import EnhancedSpireNetV2


def extract_frame_context(
    frame: Frame,
    macro_dim: int = 36,
    micro_dim: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """从 SpireHost 二进制 Frame 提取 V2 双时钟特征与下一帧自监督目标标签.

    返回:
      macro_ctx: (macro_dim,) 慢时钟当局战略特征 (层数、幕数、血量比、金币、卡组规模与费用分布等)
      micro_evt: (micro_dim,) 快时钟回合状态特征 (房间类型、回合数、能量、场上怪物总血量/总意图伤害等)
      future_target: (4,) 自监督世界模型真实观测 [当前掉血比, 剩余能量归一化, 场攻威胁比, 高危重击标志]
      is_macro_step: bool 是否触发慢时钟更新 (进入新层、选牌、商店、火堆、地图等非连续出牌帧)
    """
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
        for cr in creatures:
            if int(cr[CreatureCol.SEAT]) < 0 and int(cr[CreatureCol.ALIVE]) > 0:
                enemy_hp_sum += max(0.0, float(cr[CreatureCol.HP]))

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
        1.0 - (floor % 17.0) / 17.0,  # 距离当前幕 Boss 的紧迫度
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
    bf16: bool = False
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
                hcp = (REPO_ROOT / hcp).resolve() if (REPO_ROOT / hcp).is_file() else (REPO_ROOT / "training_project" / "configs" / hcp).resolve()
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

    # Step-0 零初始化对齐自检：确保在未更新前与官方基座输出 100% 逐比特一致
    hosts: list[Host] = []
    if cfg.fake:
        for i in range(cfg.num_envs):
            hosts.append(
                FakeHost(vocab, seed=1000 + i, config=FakeHostConfig(hashes=False, win_prob=0.5, mean_decisions=24.0))
            )
    else:
        host_cfg_p = Path(cfg.host_config)
        if not host_cfg_p.is_absolute():
            host_cfg_p = (REPO_ROOT / host_cfg_p).resolve() if (REPO_ROOT / host_cfg_p).is_file() else (REPO_ROOT / "training_project" / "configs" / host_cfg_p).resolve()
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


def run_finetune(cfg: V2FineTuneConfig) -> dict[str, Any]:
    """执行在线并行采样 + MaskablePPO + 自监督未来世界模型预测微调."""
    device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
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

    def reset_env(env_idx: int) -> Frame:
        cmd = ResetCmd(
            characters=(char_id,),
            ascension=cfg.ascension,
            seed=seed_to_wire(random_seed(rng)),
            flags=reset_flags,
        )
        f = hosts[env_idx].reset_with(cmd)
        while int(f.msg_type) == int(MsgType.TERMINAL):
            cmd = ResetCmd(
                characters=(char_id,),
                ascension=cfg.ascension,
                seed=seed_to_wire(random_seed(rng)),
                flags=reset_flags,
            )
            f = hosts[env_idx].reset_with(cmd)
        return f

    frames: list[Frame] = [reset_env(i) for i in range(cfg.num_envs)]
    step0_diff = verify_step0_parity(v2_model, tokenizer, frames[0], device)
    assert step0_diff == 0.0, f"Step-0 零初始化对齐失败: diff={step0_diff}"

    h_macros = [torch.zeros(1, v2_model.d_macro, device=device) for _ in range(cfg.num_envs)]
    h_micros = [torch.zeros(1, v2_model.d_micro, device=device) for _ in range(cfg.num_envs)]

    episodes_done = 0
    episodes_won = 0
    history_logs: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        for upd in range(1, cfg.max_updates + 1):
            traj: list[dict[str, Any]] = []
            for _ in range(max(1, cfg.steps_per_update // cfg.num_envs)):
                for env_i in range(cfg.num_envs):
                    f = frames[env_i]
                    sample = tokenizer.encode(f)
                    batch = batch_to(tokenizer.collate([sample]), device)
                    mac_np, mic_np, _, is_mac = extract_frame_context(f)
                    mac_t = torch.as_tensor(mac_np, device=device).unsqueeze(0)
                    mic_t = torch.as_tensor(mic_np, device=device).unsqueeze(0)

                    h_mac_in = h_macros[env_i].detach()
                    h_mic_in = h_micros[env_i].detach()

                    with torch.no_grad():
                        out, pred_fut, h_mac_next, h_mic_next = v2_model.forward_enhanced(
                            batch, mac_t, mic_t, h_mac_in, h_mic_in, update_macro_clock=is_mac
                        )
                        logits = out["logits"][0]
                        act_mask = batch["act_mask"][0]
                        masked_logits = logits.masked_fill(~act_mask, -1e9)
                        probs = F.softmax(masked_logits, dim=-1)
                        dist = torch.distributions.Categorical(probs=probs)
                        action = int(dist.sample().item())
                        logp = float(dist.log_prob(torch.tensor(action, device=device)).item())
                        val = float(out["value"][0].item())

                    h_macros[env_i] = h_mac_next.detach()
                    h_micros[env_i] = h_mic_next.detach()

                    next_f = hosts[env_i].step(action)
                    done = bool(next_f.is_terminal)
                    reward = 0.0
                    if done:
                        episodes_done += 1
                        if int(next_f.result) == int(Result.WIN):
                            episodes_won += 1
                            reward = 1.0
                        else:
                            reward = -0.1
                        _, _, target_fut, _ = extract_frame_context(f)
                        frames[env_i] = reset_env(env_i)
                        h_macros[env_i].zero_()
                        h_micros[env_i].zero_()
                    else:
                        prev_floor = float(f.gvals[G.TOTAL_FLOOR]) if len(f.gvals) > int(G.TOTAL_FLOOR) else 0.0
                        cur_floor = float(next_f.gvals[G.TOTAL_FLOOR]) if len(next_f.gvals) > int(G.TOTAL_FLOOR) else 0.0
                        reward = 0.01 * max(0.0, cur_floor - prev_floor)
                        _, _, target_fut, _ = extract_frame_context(next_f)
                        frames[env_i] = next_f

                    traj.append(
                        {
                            "env": env_i,
                            "sample": sample,
                            "mac": mac_np,
                            "mic": mic_np,
                            "is_mac": is_mac,
                            "h_mac": h_mac_in.cpu(),
                            "h_mic": h_mic_in.cpu(),
                            "action": action,
                            "old_logp": logp,
                            "value": val,
                            "reward": reward,
                            "done": done,
                            "target_fut": target_fut,
                        }
                    )

            # 按每个环境独立计算 GAE 优势与回报
            by_env: dict[int, list[int]] = {}
            for idx, item in enumerate(traj):
                by_env.setdefault(item["env"], []).append(idx)

            advantages = np.zeros(len(traj), dtype=np.float32)
            returns = np.zeros(len(traj), dtype=np.float32)
            for env_i, idxs in by_env.items():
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

            # PPO + 自监督 FutureWorldPredictor 联合梯度更新
            total_pi_loss, total_vf_loss, total_fut_loss, n_steps = 0.0, 0.0, 0.0, 0
            amp_ctx = (
                torch.autocast(device_type="cuda", dtype=torch.bfloat16)
                if (cfg.bf16 and device.type == "cuda")
                else torch.autocast(device_type="cpu", enabled=False)
            )

            order = np.arange(len(traj))
            for _ in range(cfg.ppo_epochs):
                rng.shuffle(order)
                for start in range(0, len(order), max(1, cfg.minibatch_size)):
                    mb_idx = order[start : start + max(1, cfg.minibatch_size)]
                    optimizer.zero_grad()
                    pi_losses, vf_losses, fut_losses, ent_losses = [], [], [], []
                    for i_row in mb_idx:
                        it = traj[int(i_row)]
                        b_one = batch_to(tokenizer.collate([it["sample"]]), device)
                        mac_t = torch.as_tensor(it["mac"], device=device).unsqueeze(0)
                        mic_t = torch.as_tensor(it["mic"], device=device).unsqueeze(0)
                        hm = it["h_mac"].to(device)
                        hc = it["h_mic"].to(device)
                        tgt_f = torch.as_tensor(it["target_fut"], device=device).unsqueeze(0)

                        with amp_ctx:
                            out, pred_f, _, _ = v2_model.forward_enhanced(
                                b_one, mac_t, mic_t, hm, hc, update_macro_clock=it["is_mac"]
                            )
                            logits = out["logits"][0].masked_fill(~b_one["act_mask"][0], -1e9)
                            log_probs = F.log_softmax(logits, dim=-1)
                            probs = log_probs.exp()
                            new_logp = log_probs[it["action"]]
                            entropy = -(probs * torch.where(b_one["act_mask"][0], log_probs, torch.zeros_like(log_probs))).sum()

                            ratio = torch.exp(new_logp - it["old_logp"])
                            adv_t = torch.tensor(advantages[int(i_row)], device=device)
                            surr1 = ratio * adv_t
                            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t
                            pi_losses.append(-torch.min(surr1, surr2))
                            ent_losses.append(-cfg.ent_coef * entropy)

                            ret_t = torch.tensor(returns[int(i_row)], device=device)
                            vf_losses.append(0.5 * (out["value"][0] - ret_t) ** 2)
                            fut_losses.append(F.mse_loss(pred_f, tgt_f))

                    loss = (
                        torch.stack(pi_losses).mean()
                        + torch.stack(ent_losses).mean()
                        + cfg.vf_coef * torch.stack(vf_losses).mean()
                        + cfg.future_pred_coef * torch.stack(fut_losses).mean()
                    )
                    loss.backward()
                    nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()

                    with torch.no_grad():
                        for k, v in v2_model.state_dict().items():
                            if k in ema_adapter_state:
                                ema_adapter_state[k].mul_(cfg.ema_decay).add_(v.detach(), alpha=1.0 - cfg.ema_decay)

                    total_pi_loss += float(torch.stack(pi_losses).mean().item())
                    total_vf_loss += float(torch.stack(vf_losses).mean().item())
                    total_fut_loss += float(torch.stack(fut_losses).mean().item())
                    n_steps += 1

            rec = {
                "update": upd,
                "elapsed_s": round(time.time() - t0, 2),
                "episodes_done": episodes_done,
                "win_rate": round(episodes_won / max(1, episodes_done), 4),
                "pi_loss": round(total_pi_loss / max(1, n_steps), 5),
                "vf_loss": round(total_vf_loss / max(1, n_steps), 5),
                "future_mse": round(total_fut_loss / max(1, n_steps), 5),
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

    return {
        "step0_max_logit_diff": step0_diff,
        "trainable_params": n_trainable,
        "total_params": total_params,
        "updates": len(history_logs),
        "last_record": history_logs[-1] if history_logs else {},
        "checkpoint_path": str(out_dir / "v2_adapter_latest.pt"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="微调 EnhancedSpireNetV2 双时钟记忆与未来预测残差层")
    parser.add_argument("--config", type=str, default="", help="JSON 配置文件路径")
    parser.add_argument("--fake", action="store_true", help="使用纯 Python FakeHost 进行无 DLL 快速测试")
    parser.add_argument("--updates", type=int, default=0, help="覆盖 max_updates")
    parser.add_argument("--steps-per-update", type=int, default=0, help="覆盖每轮采样步数")
    parser.add_argument("--envs", type=int, default=0, help="覆盖并行宿主环境数")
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

    summary = run_finetune(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
