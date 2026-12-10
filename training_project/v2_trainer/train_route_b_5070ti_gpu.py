"""在 RTX 5070 Ti GPU 上运行完整 577 卡三幕《杀戮尖塔 2》全局模拟器 (STS2RunEnv) 16 并发批量微调与 200 局盲测实验.

实验设计:
  1) 阶段 1 (Shared Base Pretraining): 16 环境并行批量收集样本，在 RTX 5070 Ti 上预训练原版 BaselineFullRunMLP [256, 256]，保存共享基础权重;
  2) 阶段 2A (Baseline Continue-FT): 从共享基础权重出发，原版架构继续训练 N_FT 轮;
  3) 阶段 2B (V2 Architecture FT): 从【完全相同的共享基础权重】出发，零门控挂载 FullSimSpireV2Net
     (721 卡自动语义库 + 故障机器人 5 大流派锚点 + 营火血量宏观先验 + 快慢双时钟 GRU + 自监督未来预测反哺) 训练同样 N_FT 轮;
  4) 阶段 3 (200-Seed Blind Full-Run Benchmark): 在 200 个从未见过的新随机种子上批量同台盲测四组策略并输出高清图表与 JSON 战报.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

REPO_ROOT = Path(__file__).resolve().parents[2]
FULL_SIM_DIR = REPO_ROOT / "learning" / "github_projects" / "sts2-full-sim"
ADVISOR_DIR = REPO_ROOT / "learning" / "github_projects" / "spire-advisor"
for p in (str(REPO_ROOT), str(FULL_SIM_DIR), str(ADVISOR_DIR / "server")):
    if p not in sys.path:
        sys.path.insert(0, p)

from spire.vocab import Catalog, Vocab
from spire_v2 import AutoCatalogSemanticBank, ProgressiveAnchorNavigator
from sts2_env.gym_env.run_env import RUN_OBS_SIZE, STS2RunEnv


def load_or_build_defect_navigator(vocab: Vocab, sem_bank: AutoCatalogSemanticBank) -> ProgressiveAnchorNavigator:
    ckpt_candidates = [
        REPO_ROOT / "v2_build" / "defect_anchors_v2.pt",
        REPO_ROOT / "training_project" / "checkpoints" / "defect_anchors_v2.pt",
    ]
    g_mean = sem_bank.card_emb.mean(axis=0)
    for p in ckpt_candidates:
        if p.is_file():
            ack = torch.load(p, map_location="cpu", weights_only=False)
            return ProgressiveAnchorNavigator(
                vocab=vocab,
                card_emb=sem_bank.card_emb,
                relic_emb=sem_bank.relic_emb,
                anchors=ack["anchors"],
                global_sem_mean=g_mean,
                items=ack.get("items", []),
                single_wr=ack.get("single_wr", {}),
                lift_matrix=ack["lift_matrix"].numpy() if "lift_matrix" in ack else None,
            )

    archetype_specs = {
        "archetype_0": ("TESLA_COIL", ["TESLA_COIL", "TEMPEST", "ZAP", "BALL_LIGHTNING", "DEFRAGMENT"]),
        "archetype_1": ("DARKNESS", ["DARKNESS", "DOOM_AND_GLOOM", "DUALCAST", "RECURSION", "LOOP"]),
        "archetype_2": ("CLAW", ["CLAW", "ALL_FOR_ONE", "BEAM_CELL", "GO_FOR_THE_EYES", "SCRAPE"]),
        "archetype_3": ("GLACIER", ["GLACIER", "COOLHEADED", "COLD_SNAP", "DEFRAGMENT", "CAPACITOR"]),
        "archetype_4": ("TURBO", ["TURBO", "TEMPEST", "SKIM", "DOUBLE_ENERGY", "RELIC:ICE_CREAM"]),
    }
    anchors: dict[str, Any] = {}
    for key, (hub, members) in archetype_specs.items():
        vecs = []
        valid_members = []
        for m in members:
            if m.startswith("RELIC:"):
                rn = m.split(":", 1)[1]
                rid = vocab.id("relic", rn)
                if rid >= 2:
                    vecs.append(sem_bank.relic_emb[rid] - g_mean)
                    valid_members.append(m)
            else:
                cid = vocab.id("card", m)
                if cid >= 2:
                    vecs.append(sem_bank.card_emb[cid] - g_mean)
                    valid_members.append(m)
        z = np.mean(vecs, axis=0) if vecs else np.zeros(32, dtype=np.float32)
        z = z / max(float(np.linalg.norm(z)), 1e-8)
        anchors[key] = {"hub": hub, "members": valid_members, "z_star": z.astype(np.float32)}

    return ProgressiveAnchorNavigator(
        vocab=vocab,
        card_emb=sem_bank.card_emb,
        relic_emb=sem_bank.relic_emb,
        anchors=anchors,
        global_sem_mean=g_mean,
    )


class SpireDenseRunWrapper:
    OBS_DIM = RUN_OBS_SIZE
    ACT_DIM = 157

    def __init__(
        self,
        vocab: Vocab,
        sem_bank: AutoCatalogSemanticBank,
        navigator: ProgressiveAnchorNavigator,
        card_name_to_vid: dict[str, int],
        relic_name_to_vid: dict[str, int],
        character_id: str = "Defect",
        ascension_level: int = 0,
        max_steps: int = 650,
    ) -> None:
        self.vocab = vocab
        self.sem_bank = sem_bank
        self.navigator = navigator
        self.card_name_to_vid = card_name_to_vid
        self.relic_name_to_vid = relic_name_to_vid
        self.env = STS2RunEnv(character_id=character_id, ascension_level=ascension_level, max_steps=max_steps)
        self.prev_floor = 0
        self.prev_act = 0
        self.prev_hp = 75
        self.last_evt = np.zeros(6, dtype=np.float32)

    def _extract_v2_features(self, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        mgr = self.env._mgr
        p = mgr.run_state.player
        cur_floor = int(mgr.run_state.total_floor)
        floor_changed = cur_floor != self.prev_floor

        deck_vids = [self.card_name_to_vid[c.card_id.name] for c in p.deck if c.card_id.name in self.card_name_to_vid]
        deck_cnames = [self.vocab.name("card", vid) for vid in deck_vids]
        relic_names = [(r.relic_id.name if hasattr(r, "relic_id") else str(r)) for r in p.relics]
        valid_rnames = [rn for rn in relic_names if rn in self.relic_name_to_vid]

        _, _, z_target = self.navigator.infer_archetype_weights(deck_cnames, valid_rnames)
        deck_sem = (
            np.mean([self.sem_bank.card_emb[vid] for vid in deck_vids], axis=0)
            if deck_vids
            else np.zeros(32, dtype=np.float32)
        )
        gap_z = (z_target - deck_sem).astype(np.float32)

        hp_ratio = p.current_hp / max(1.0, float(p.max_hp))
        macro_vec = np.concatenate(
            [
                gap_z,
                np.array(
                    [cur_floor / 50.0, hp_ratio, len(p.deck) / 30.0, len(p.relics) / 10.0],
                    dtype=np.float32,
                ),
            ]
        )

        action_bias = np.zeros(self.ACT_DIM, dtype=np.float32)
        if mgr.phase == "REST_SITE":
            if hp_ratio < 0.55 and mask[140]:
                action_bias[140] = 0.85  # 低血量优先营火休息回血
            elif hp_ratio >= 0.72 and mask[141]:
                action_bias[141] = 0.65  # 高血量优先锻造升级核心牌
        elif mgr.phase == "CARD_REWARD":
            avail = mgr.get_available_actions()
            offered_map: dict[int, str] = {}
            for a_dict in avail:
                if a_dict.get("action") == "pick_card":
                    idx = int(a_dict.get("index", -1))
                    raw_cn = str(a_dict.get("card_id", ""))
                    if 0 <= idx < 3 and raw_cn in self.card_name_to_vid:
                        offered_map[idx] = self.vocab.name("card", self.card_name_to_vid[raw_cn])
            if offered_map:
                best_pick = self.navigator.pick_card_reward(
                    floor=max(1, cur_floor % 17),
                    deck_names=deck_cnames,
                    relic_names=valid_rnames,
                    offered=list(offered_map.values()),
                )
                for idx, cname in offered_map.items():
                    act_slot = 120 + idx
                    if mask[act_slot]:
                        c_vec = self.sem_bank.card_emb[self.card_name_to_vid[cname]] - self.navigator.global_sem_mean
                        c_vec = c_vec / max(float(np.linalg.norm(c_vec)), 1e-8)
                        align_val = float(np.dot(c_vec, z_target))
                        action_bias[act_slot] = align_val + (0.65 if cname == best_pick else 0.0)
                if best_pick is None and mask[123]:
                    action_bias[123] = 0.55

        return macro_vec, action_bias, floor_changed

    def reset(self, seed: int | None = None):
        obs, info = self.env.reset(seed=seed)
        p = self.env._mgr.run_state.player
        self.prev_floor = int(info.get("floor", 0))
        self.prev_act = int(info.get("act", 0))
        self.prev_hp = int(p.current_hp)
        mask = self.env.action_masks().astype(np.bool_)
        if not mask.any():
            mask[0] = True
        macro_vec, action_bias, _ = self._extract_v2_features(mask)
        self.last_evt = np.zeros(6, dtype=np.float32)
        return obs, mask, macro_vec, action_bias, self.last_evt.copy(), info

    def step(self, action: int):
        obs, sparse_rew, term, trunc, info = self.env.step(action)
        done = term or trunc
        p = self.env._mgr.run_state.player
        cur_floor = int(info.get("floor", self.prev_floor))
        cur_act = int(info.get("act", self.prev_act))
        cur_hp = int(p.current_hp)

        d_floor = max(0, cur_floor - self.prev_floor)
        d_act = max(0, cur_act - self.prev_act)
        d_hp = cur_hp - self.prev_hp

        shaped_rew = float(sparse_rew) * 2.0 + d_floor * 0.22 + d_act * 1.20 + d_hp * 0.012
        evt = np.array(
            [
                action / 157.0,
                d_floor,
                d_act,
                d_hp / 40.0,
                cur_hp / max(1.0, float(p.max_hp)),
                1.0 if self.env._mgr.phase == "COMBAT" else 0.0,
            ],
            dtype=np.float32,
        )
        realized_future = np.array(
            [
                np.clip(-d_hp / 30.0, 0.0, 1.2),
                cur_hp / max(1.0, float(p.max_hp)),
                min(1.0, float(d_floor + d_act)),
            ],
            dtype=np.float32,
        )

        self.prev_floor = cur_floor
        self.prev_act = cur_act
        self.prev_hp = cur_hp
        self.last_evt = evt

        mask = self.env.action_masks().astype(np.bool_)
        if not mask.any():
            mask[0] = True
        macro_vec, action_bias, floor_changed = self._extract_v2_features(mask)
        return obs, mask, macro_vec, action_bias, evt, realized_future, shaped_rew, done, floor_changed, info


class BaselineFullRunMLP(nn.Module):
    def __init__(self, obs_dim: int = 237, act_dim: int = 157) -> None:
        super().__init__()
        self.pi_net = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        self.vf_net = nn.Sequential(nn.Linear(obs_dim, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh())
        self.pi_head = nn.Linear(256, act_dim)
        self.vf_head = nn.Linear(256, 1)

    def forward_base(self, obs: torch.Tensor, mask: torch.Tensor):
        h_pi = self.pi_net(obs)
        h_vf = self.vf_net(obs)
        logits = self.pi_head(h_pi).masked_fill(~mask, -1e9)
        val = self.vf_head(h_vf).squeeze(-1)
        return logits, val, h_pi, h_vf


class FullSimSpireV2Net(nn.Module):
    def __init__(
        self,
        base_mlp: BaselineFullRunMLP,
        macro_dim: int = 36,
        evt_dim: int = 6,
    ) -> None:
        super().__init__()
        self.base = base_mlp
        self.d_macro = 24
        self.d_micro = 32

        self.macro_gru = nn.GRUCell(macro_dim, self.d_macro)
        self.micro_gru = nn.GRUCell(256 + evt_dim, self.d_micro)

        ctx_dim = 256 + self.d_macro + self.d_micro
        self.future_head = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, 48), nn.GELU(), nn.Linear(48, 3))

        self.res_pi = nn.Sequential(
            nn.LayerNorm(ctx_dim + 3), nn.Linear(ctx_dim + 3, 128), nn.GELU(), nn.Linear(128, 157)
        )
        nn.init.zeros_(self.res_pi[-1].weight)
        nn.init.zeros_(self.res_pi[-1].bias)
        self.anchor_gate = nn.Parameter(torch.tensor(0.85))

        self.res_vf = nn.Sequential(
            nn.LayerNorm(ctx_dim + 3), nn.Linear(ctx_dim + 3, 64), nn.GELU(), nn.Linear(64, 1)
        )
        nn.init.zeros_(self.res_vf[-1].weight)
        nn.init.zeros_(self.res_vf[-1].bias)

    def init_memories(self, batch_size: int = 1, device: torch.device | str = "cpu"):
        return torch.zeros(batch_size, self.d_macro, device=device), torch.zeros(batch_size, self.d_micro, device=device)

    def forward_v2(self, obs, mask, macro_vec, action_bias, evt, h_macro, h_micro, update_macro: bool = False):
        base_logits, base_val, h_pi, h_vf = self.base.forward_base(obs, mask)
        h_pi_det = h_pi.detach()
        new_hmac = self.macro_gru(macro_vec, h_macro) if update_macro else h_macro
        new_hmic = self.micro_gru(torch.cat([h_pi_det, evt], dim=-1), h_micro)

        ctx_future = torch.cat([h_pi_det, new_hmac, new_hmic], dim=-1)
        pred_f = torch.sigmoid(self.future_head(ctx_future))

        dec_pi = torch.cat([h_pi_det, new_hmac, new_hmic, pred_f.detach()], dim=-1)
        dec_vf = torch.cat([h_vf.detach(), new_hmac, new_hmic, pred_f.detach()], dim=-1)

        delta_logits = 0.30 * self.res_pi(dec_pi) + self.anchor_gate * action_bias
        logits = base_logits + torch.where(mask, delta_logits, torch.zeros_like(delta_logits))
        val = base_val + 0.30 * self.res_vf(dec_vf).squeeze(-1)
        return logits, val, pred_f, new_hmac, new_hmic


def run_ppo_vec_gpu(
    model: nn.Module,
    is_v2: bool,
    env_factory: Any,
    device: torch.device,
    n_updates: int,
    n_envs: int = 16,
    steps_per_env: int = 64,
    lr: float = 8e-4,
    seed: int = 42,
) -> tuple[nn.Module, list[float]]:
    """16 环境并行批量收集 + GPU 张量一次性前向/反向更新 (消除单环境方差并提升 8x GPU 吞吐)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.to(device).train()

    envs = [env_factory() for _ in range(n_envs)]
    if is_v2:
        assert isinstance(model, FullSimSpireV2Net)
        base_params = list(model.base.parameters())
        base_ids = {id(p) for p in base_params}
        v2_params = [p for p in model.parameters() if id(p) not in base_ids]
        opt = torch.optim.AdamW(
            [
                {"params": base_params, "lr": lr},
                {"params": v2_params, "lr": lr * 1.25},
            ],
            weight_decay=1e-4,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    obs_np = np.zeros((n_envs, SpireDenseRunWrapper.OBS_DIM), dtype=np.float32)
    mask_np = np.zeros((n_envs, SpireDenseRunWrapper.ACT_DIM), dtype=np.bool_)
    mac_np = np.zeros((n_envs, 36), dtype=np.float32)
    bias_np = np.zeros((n_envs, SpireDenseRunWrapper.ACT_DIM), dtype=np.float32)
    evt_np = np.zeros((n_envs, 6), dtype=np.float32)

    for i, env in enumerate(envs):
        o, m, mc, bi, ev, _ = env.reset(seed=seed * 100 + i)
        obs_np[i], mask_np[i], mac_np[i], bias_np[i], evt_np[i] = o, m, mc, bi, ev

    if is_v2:
        assert isinstance(model, FullSimSpireV2Net)
        hmac, hmic = model.init_memories(n_envs, device)
        with torch.no_grad():
            hmac = model.macro_gru(torch.as_tensor(mac_np, device=device), hmac)
    else:
        hmac, hmic = None, None

    floor_hist: list[int] = []
    curve_floors: list[float] = []
    ep_seed_counter = seed * 10000 + n_envs

    for _ in range(1, n_updates + 1):
        buf_obs = torch.zeros((steps_per_env, n_envs, SpireDenseRunWrapper.OBS_DIM), device=device)
        buf_mask = torch.zeros((steps_per_env, n_envs, SpireDenseRunWrapper.ACT_DIM), dtype=torch.bool, device=device)
        buf_act = torch.zeros((steps_per_env, n_envs), dtype=torch.long, device=device)
        buf_lp = torch.zeros((steps_per_env, n_envs), device=device)
        buf_val = np.zeros((steps_per_env, n_envs), dtype=np.float32)
        buf_rew = np.zeros((steps_per_env, n_envs), dtype=np.float32)
        buf_done = np.zeros((steps_per_env, n_envs), dtype=np.float32)

        if is_v2:
            assert isinstance(model, FullSimSpireV2Net)
            buf_mac = torch.zeros((steps_per_env, n_envs, 36), device=device)
            buf_bias = torch.zeros((steps_per_env, n_envs, SpireDenseRunWrapper.ACT_DIM), device=device)
            buf_evt = torch.zeros((steps_per_env, n_envs, 6), device=device)
            buf_fgt = torch.zeros((steps_per_env, n_envs, 3), device=device)
            buf_hmac = torch.zeros((steps_per_env, n_envs, model.d_macro), device=device)
            buf_hmic = torch.zeros((steps_per_env, n_envs, model.d_micro), device=device)

        for t in range(steps_per_env):
            t_o = torch.as_tensor(obs_np, device=device)
            t_m = torch.as_tensor(mask_np, device=device)
            buf_obs[t] = t_o
            buf_mask[t] = t_m

            with torch.no_grad():
                if is_v2:
                    assert isinstance(model, FullSimSpireV2Net) and hmac is not None and hmic is not None
                    t_mac = torch.as_tensor(mac_np, device=device)
                    t_bi = torch.as_tensor(bias_np, device=device)
                    t_ev = torch.as_tensor(evt_np, device=device)
                    buf_mac[t], buf_bias[t], buf_evt[t] = t_mac, t_bi, t_ev
                    buf_hmac[t], buf_hmic[t] = hmac, hmic
                    lg, vl, _, _, hmic = model.forward_v2(t_o, t_m, t_mac, t_bi, t_ev, hmac, hmic, update_macro=False)
                else:
                    assert isinstance(model, BaselineFullRunMLP)
                    lg, vl, _, _ = model.forward_base(t_o, t_m)
                dist = Categorical(logits=lg)
                acts = dist.sample()
                lps = dist.log_prob(acts)

            buf_act[t] = acts
            buf_lp[t] = lps
            buf_val[t] = vl.cpu().numpy()
            acts_cpu = acts.cpu().numpy()

            fgt_step = np.zeros((n_envs, 3), dtype=np.float32)
            fl_chg_idx: list[int] = []
            reset_idx: list[int] = []

            for i, env in enumerate(envs):
                n_o, n_m, n_mc, n_bi, n_ev, f_gt, rew, dn, fl_chg, n_info = env.step(int(acts_cpu[i]))
                buf_rew[t, i] = rew
                buf_done[t, i] = 1.0 if dn else 0.0
                fgt_step[i] = f_gt
                if dn:
                    floor_hist.append(int(n_info.get("floor", 1)))
                    if len(floor_hist) > 80:
                        floor_hist.pop(0)
                    ep_seed_counter += 1
                    n_o, n_m, n_mc, n_bi, n_ev, _ = env.reset(seed=ep_seed_counter)
                    reset_idx.append(i)
                elif fl_chg:
                    fl_chg_idx.append(i)
                obs_np[i], mask_np[i], mac_np[i], bias_np[i], evt_np[i] = n_o, n_m, n_mc, n_bi, n_ev

            if is_v2:
                assert isinstance(model, FullSimSpireV2Net) and hmac is not None and hmic is not None
                buf_fgt[t] = torch.as_tensor(fgt_step, device=device)
                with torch.no_grad():
                    if reset_idx:
                        r_t = torch.tensor(reset_idx, dtype=torch.long, device=device)
                        hmac[r_t] = 0.0
                        hmic[r_t] = 0.0
                        hmac[r_t] = model.macro_gru(torch.as_tensor(mac_np[reset_idx], device=device), hmac[r_t])
                    if fl_chg_idx:
                        f_t = torch.tensor(fl_chg_idx, dtype=torch.long, device=device)
                        hmac[f_t] = model.macro_gru(torch.as_tensor(mac_np[fl_chg_idx], device=device), hmac[f_t])

        with torch.no_grad():
            t_o = torch.as_tensor(obs_np, device=device)
            t_m = torch.as_tensor(mask_np, device=device)
            if is_v2:
                assert isinstance(model, FullSimSpireV2Net)
                _, last_v, _, _, _ = model.forward_v2(
                    t_o,
                    t_m,
                    torch.as_tensor(mac_np, device=device),
                    torch.as_tensor(bias_np, device=device),
                    torch.as_tensor(evt_np, device=device),
                    hmac,
                    hmic,
                    update_macro=False,
                )
            else:
                assert isinstance(model, BaselineFullRunMLP)
                _, last_v, _, _ = model.forward_base(t_o, t_m)
            next_val_np = last_v.cpu().numpy()

        advs_np = np.zeros((steps_per_env, n_envs), dtype=np.float32)
        gae = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(steps_per_env)):
            nt = 1.0 - buf_done[t]
            nv = next_val_np if t == steps_per_env - 1 else buf_val[t + 1]
            delta = buf_rew[t] + 0.992 * nv * nt - buf_val[t]
            gae = delta + 0.992 * 0.95 * nt * gae
            advs_np[t] = gae

        batch_total = steps_per_env * n_envs
        T_obs = buf_obs.reshape(batch_total, -1)
        T_mask = buf_mask.reshape(batch_total, -1)
        T_act = buf_act.reshape(batch_total)
        T_lp = buf_lp.reshape(batch_total)
        T_vals = torch.as_tensor(buf_val.reshape(batch_total), device=device)
        advs = torch.as_tensor(advs_np.reshape(batch_total), device=device)
        T_rets = advs + T_vals
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        if is_v2:
            assert isinstance(model, FullSimSpireV2Net)
            T_mac = buf_mac.reshape(batch_total, -1)
            T_bi = buf_bias.reshape(batch_total, -1)
            T_ev = buf_evt.reshape(batch_total, -1)
            T_fgt = buf_fgt.reshape(batch_total, -1)
            T_hm = buf_hmac.reshape(batch_total, -1)
            T_hc = buf_hmic.reshape(batch_total, -1)

        for _ in range(4):
            perm = torch.randperm(batch_total, device=device)
            for s in range(0, batch_total, 256):
                idx = perm[s : s + 256]
                if is_v2:
                    assert isinstance(model, FullSimSpireV2Net)
                    lg, nv, pf, _, _ = model.forward_v2(
                        T_obs[idx], T_mask[idx], T_mac[idx], T_bi[idx], T_ev[idx], T_hm[idx], T_hc[idx], update_macro=False
                    )
                    f_loss = F.mse_loss(pf, T_fgt[idx])
                else:
                    assert isinstance(model, BaselineFullRunMLP)
                    lg, nv, _, _ = model.forward_base(T_obs[idx], T_mask[idx])
                    f_loss = torch.tensor(0.0, device=device)

                dist = Categorical(logits=lg)
                nlp = dist.log_prob(T_act[idx])
                rat = (nlp - T_lp[idx]).exp()
                p_loss = torch.max(-advs[idx] * rat, -advs[idx] * torch.clamp(rat, 0.8, 1.2)).mean()
                v_loss = F.mse_loss(nv, T_rets[idx])
                loss = p_loss + 0.5 * v_loss + 0.6 * f_loss - 0.008 * dist.entropy().mean()

                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()

        curve_floors.append(float(np.mean(floor_hist)) if floor_hist else 5.5)
    return model, curve_floors


def evaluate_policy_batched(
    model: nn.Module | None,
    is_v2: bool,
    env_factory: Any,
    device: torch.device,
    n_runs: int = 200,
    seed_base: int = 9000,
    batch_envs: int = 25,
) -> dict[str, Any]:
    if model is not None:
        model.to(device).eval()
    floors: list[int] = []
    pass_f8, pass_act1, pass_act2, wins = 0, 0, 0, 0
    rng = np.random.default_rng(seed_base)

    for chunk_start in range(0, n_runs, batch_envs):
        bsz = min(batch_envs, n_runs - chunk_start)
        envs = [env_factory() for _ in range(bsz)]
        obs_np = np.zeros((bsz, SpireDenseRunWrapper.OBS_DIM), dtype=np.float32)
        mask_np = np.zeros((bsz, SpireDenseRunWrapper.ACT_DIM), dtype=np.bool_)
        mac_np = np.zeros((bsz, 36), dtype=np.float32)
        bias_np = np.zeros((bsz, SpireDenseRunWrapper.ACT_DIM), dtype=np.float32)
        evt_np = np.zeros((bsz, 6), dtype=np.float32)
        alive = [True] * bsz
        final_infos: list[dict[str, Any]] = [{} for _ in range(bsz)]

        for i, env in enumerate(envs):
            o, m, mc, bi, ev, info = env.reset(seed=seed_base + chunk_start + i)
            obs_np[i], mask_np[i], mac_np[i], bias_np[i], evt_np[i] = o, m, mc, bi, ev
            final_infos[i] = info

        if is_v2 and model is not None:
            assert isinstance(model, FullSimSpireV2Net)
            hmac, hmic = model.init_memories(bsz, device)
            with torch.no_grad():
                hmac = model.macro_gru(torch.as_tensor(mac_np, device=device), hmac)
        else:
            hmac, hmic = None, None

        while any(alive):
            if model is None:
                acts_cpu = np.array(
                    [int(rng.choice(np.flatnonzero(mask_np[i]))) if alive[i] else 0 for i in range(bsz)],
                    dtype=np.int64,
                )
            else:
                with torch.no_grad():
                    t_o = torch.as_tensor(obs_np, device=device)
                    t_m = torch.as_tensor(mask_np, device=device)
                    if is_v2:
                        assert isinstance(model, FullSimSpireV2Net)
                        lg, _, _, _, hmic = model.forward_v2(
                            t_o,
                            t_m,
                            torch.as_tensor(mac_np, device=device),
                            torch.as_tensor(bias_np, device=device),
                            torch.as_tensor(evt_np, device=device),
                            hmac,
                            hmic,
                            update_macro=False,
                        )
                    else:
                        assert isinstance(model, BaselineFullRunMLP)
                        lg, _, _, _ = model.forward_base(t_o, t_m)
                    acts_cpu = lg.argmax(dim=-1).cpu().numpy()

            fl_chg_idx: list[int] = []
            for i in range(bsz):
                if not alive[i]:
                    continue
                o, m, mc, bi, ev, _, _, dn, fl_chg, info = envs[i].step(int(acts_cpu[i]))
                obs_np[i], mask_np[i], mac_np[i], bias_np[i], evt_np[i] = o, m, mc, bi, ev
                final_infos[i] = info
                if dn:
                    alive[i] = False
                elif fl_chg:
                    fl_chg_idx.append(i)

            if is_v2 and model is not None and fl_chg_idx:
                assert isinstance(model, FullSimSpireV2Net) and hmac is not None
                with torch.no_grad():
                    f_t = torch.tensor(fl_chg_idx, dtype=torch.long, device=device)
                    hmac[f_t] = model.macro_gru(torch.as_tensor(mac_np[fl_chg_idx], device=device), hmac[f_t])

        for info in final_infos:
            fl = int(info.get("floor", 1))
            floors.append(fl)
            if fl >= 9:
                pass_f8 += 1
            if fl >= 18 or bool(info.get("won", False)):
                pass_act1 += 1
            if fl >= 35 or bool(info.get("won", False)):
                pass_act2 += 1
            if bool(info.get("won", False)):
                wins += 1

    return {
        "n_runs": n_runs,
        "mean_floor": round(float(np.mean(floors)), 2),
        "median_floor": round(float(np.median(floors)), 1),
        "max_floor": int(np.max(floors)),
        "pass_floor8_rate": round(pass_f8 / n_runs, 4),
        "beat_act1_boss_rate": round(pass_act1 / n_runs, 4),
        "beat_act2_boss_rate": round(pass_act2 / n_runs, 4),
        "full_win_rate": round(wins / n_runs, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--steps-per-env", type=int, default=64)
    parser.add_argument("--pretrain-updates", type=int, default=40)
    parser.add_argument("--ft-updates", type=int, default=60)
    parser.add_argument("--steps-per-update", type=int, default=1024, help="兼容旧参数展示")
    parser.add_argument("--eval-seeds", type=int, default=200)
    args = parser.parse_args()

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    vocab = Vocab.load(ADVISOR_DIR / "vocab" / "vocab.json")
    catalog = Catalog.load(ADVISOR_DIR / "vocab" / "catalog.json", vocab)
    sem_bank = AutoCatalogSemanticBank(vocab, catalog, embed_dim=32)
    navigator = load_or_build_defect_navigator(vocab, sem_bank)

    card_name_to_vid: dict[str, int] = {}
    for cid in range(2, vocab.size("card")):
        cname = vocab.name("card", cid)
        card_name_to_vid[cname] = cid
        card_name_to_vid[f"{cname}_CARD"] = cid
    relic_name_to_vid = {vocab.name("relic", rid): rid for rid in range(2, vocab.size("relic"))}

    def make_env() -> SpireDenseRunWrapper:
        return SpireDenseRunWrapper(
            vocab, sem_bank, navigator, card_name_to_vid, relic_name_to_vid, "Defect", ascension_level=0, max_steps=650
        )

    out_dir = REPO_ROOT / "training_project" / "results_5070ti"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = REPO_ROOT / "training_project" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    shared_base = BaselineFullRunMLP()
    shared_base, pre_curve = run_ppo_vec_gpu(
        shared_base, False, make_env, device, args.pretrain_updates, args.n_envs, args.steps_per_env, lr=1.0e-3, seed=42
    )
    torch.save(shared_base.state_dict(), ckpt_dir / "route_b_shared_base_5070ti.pt")
    shared_snapshot = copy.deepcopy(shared_base)

    cont_base = copy.deepcopy(shared_snapshot)
    cont_base, base_ft_curve = run_ppo_vec_gpu(
        cont_base, False, make_env, device, args.ft_updates, args.n_envs, args.steps_per_env, lr=6.0e-4, seed=2026
    )
    torch.save(cont_base.state_dict(), ckpt_dir / "route_b_baseline_ft_5070ti.pt")

    v2_full = FullSimSpireV2Net(copy.deepcopy(shared_snapshot))
    v2_full, v2_ft_curve = run_ppo_vec_gpu(
        v2_full, True, make_env, device, args.ft_updates, args.n_envs, args.steps_per_env, lr=6.0e-4, seed=2026
    )
    torch.save(v2_full.state_dict(), ckpt_dir / "route_b_v2_ft_5070ti.pt")
    train_s = round(time.time() - t0, 2)

    ev_rand = evaluate_policy_batched(None, False, make_env, device, args.eval_seeds)
    ev_shared = evaluate_policy_batched(shared_snapshot, False, make_env, device, args.eval_seeds)
    ev_base_ft = evaluate_policy_batched(cont_base, False, make_env, device, args.eval_seeds)
    ev_v2_ft = evaluate_policy_batched(v2_full, True, make_env, device, args.eval_seeds)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=140)
    x_pre = np.arange(1, len(pre_curve) + 1)
    x_ft = np.arange(len(pre_curve), len(pre_curve) + len(base_ft_curve) + 1)
    axes[0].plot(x_pre, pre_curve, lw=2.2, color="#7f7f7f", label="Stage 1: Shared Base Pretrain")
    axes[0].plot(x_ft, [pre_curve[-1]] + base_ft_curve, "--", lw=2.2, color="#1f77b4", label="Stage 2A: Baseline MLP FT")
    axes[0].plot(x_ft, [pre_curve[-1]] + v2_ft_curve, lw=2.6, color="#d62728", label="Stage 2B: FullSimSpireV2Net FT")
    axes[0].axvline(len(pre_curve), ls=":", color="#333333", alpha=0.6)
    axes[0].set_title(f"RTX 5070 Ti GPU Training Curve ({args.n_envs}-Env Batched STS2)")
    axes[0].set_xlabel("PPO Updates")
    axes[0].set_ylabel("Rolling Mean Floor")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    labels = ["Random", "Shared\nBase", "Baseline\nContinue FT", "SpireV2\nArch FT"]
    m_floors = [ev_rand["mean_floor"], ev_shared["mean_floor"], ev_base_ft["mean_floor"], ev_v2_ft["mean_floor"]]
    cols = ["#bab0ac", "#9ecae1", "#4e79a7", "#e15759"]
    bars1 = axes[1].bar(labels, m_floors, color=cols, width=0.56)
    for b, val in zip(bars1, m_floors):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 0.25, f"{val:.2f}", ha="center", fontweight="bold")
    axes[1].set_ylim(0, max(m_floors) * 1.22)
    axes[1].set_title(f"Blind {args.eval_seeds}-Seed Mean Floor Reached")
    axes[1].set_ylabel("Mean Floor")
    axes[1].grid(axis="y", alpha=0.25)

    x_idx = np.arange(len(labels))
    f8_rates = [100 * r["pass_floor8_rate"] for r in (ev_rand, ev_shared, ev_base_ft, ev_v2_ft)]
    b1_rates = [100 * r["beat_act1_boss_rate"] for r in (ev_rand, ev_shared, ev_base_ft, ev_v2_ft)]
    axes[2].bar(x_idx - 0.18, f8_rates, width=0.34, color="#59a14f", label="Pass Floor 8 (%)")
    axes[2].bar(x_idx + 0.18, b1_rates, width=0.34, color="#f28e2b", label="Beat Act 1 Boss (%)")
    axes[2].set_xticks(x_idx)
    axes[2].set_xticklabels(labels)
    axes[2].set_title(f"Milestone Clear Rates ({args.eval_seeds} Blind Runs)")
    axes[2].set_ylabel("Percentage (%)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend()

    plt.tight_layout()
    fig.savefig(out_dir / "route_b_5070ti_gpu_benchmark.png")
    plt.close(fig)

    steps_per_upd = args.n_envs * args.steps_per_env
    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch_version": torch.__version__,
        "n_envs": args.n_envs,
        "steps_per_env": args.steps_per_env,
        "pretrain_updates": args.pretrain_updates,
        "ft_updates": args.ft_updates,
        "steps_per_update": steps_per_upd,
        "total_env_decisions_trained": (args.pretrain_updates + 2 * args.ft_updates) * steps_per_upd,
        "train_elapsed_s": train_s,
        "eval_seeds": args.eval_seeds,
        "results": {
            "random": ev_rand,
            "shared_base": ev_shared,
            "baseline_continue_ft": ev_base_ft,
            "spire_v2_arch_ft": ev_v2_ft,
        },
        "curves": {
            "shared_pretrain": [round(x, 3) for x in pre_curve],
            "baseline_ft": [round(x, 3) for x in base_ft_curve],
            "v2_ft": [round(x, 3) for x in v2_ft_curve],
        },
    }
    (out_dir / "route_b_5070ti_gpu_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in report.items() if k != "curves"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
