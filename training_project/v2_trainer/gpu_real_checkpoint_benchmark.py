"""在 RTX 5070 Ti GPU 上加载官方真实 19M DEFECT 预训练权重 (DEFECT-S48-v31332-ema.pt)，
实测 EnhancedSpireNetV2 零门控无损挂载、bf16 吞吐率/显存占用，并执行 40 轮冻结主干 GPU 微调验证.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_PY = REPO_ROOT / "training_project" / "spirenet" / "py"
ADVISOR_VOCAB = REPO_ROOT / "learning" / "github_projects" / "spire-advisor" / "vocab"

for p in (str(REPO_ROOT), str(SPIRENET_PY)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["SPIREHOST_LOCALIZATION"] = str(ADVISOR_VOCAB / "fair-localization-eng.json")

from spire.actor import random_seed, seed_to_wire
from spire.evalpanel import load_policy_net
from spire.proto import ResetCmd
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import batch_to

from spire_v2.enhanced_spirenet import EnhancedSpireNetV2
from training_project.v2_trainer.finetune_enhanced_v2 import extract_frame_context


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        while chunk := fp.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def run_real_19m_gpu_verification(
    ckpt_path: Path,
    device_str: str = "cuda",
    n_ft_updates: int = 30,
    steps_per_update: int = 64,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    sha = sha256_file(ckpt_path)
    t_load0 = time.time()
    base_net, tokenizer, ckpt_ver, extra = load_policy_net(
        ckpt_path,
        device=str(device),
        weights="ema",
        vocab_path=ADVISOR_VOCAB / "vocab.json",
        catalog_path=ADVISOR_VOCAB / "catalog.json",
    )
    load_s = round(time.time() - t_load0, 3)

    v2_model = EnhancedSpireNetV2(base_net).to(device)
    for p in v2_model.base_net.parameters():
        p.requires_grad = False
    v2_model.base_net.eval()

    total_params = sum(p.numel() for p in v2_model.parameters())
    backbone_params = sum(p.numel() for p in v2_model.base_net.parameters())
    trainable_v2_params = sum(p.numel() for p in v2_model.parameters() if p.requires_grad)

    vocab = tokenizer.vocab
    defect_id = vocab.id("character", "DEFECT")
    reset_flags = int(extra.get("actor_reset_flags", 6939))
    host = FakeHost(vocab, seed=20261210, config=FakeHostConfig(hashes=False, win_prob=0.6, mean_decisions=28.0))
    rng = np.random.default_rng(42)

    f0 = host.reset_with(
        ResetCmd(characters=(defect_id,), ascension=10, seed=seed_to_wire(random_seed(rng)), flags=reset_flags)
    )
    s0 = tokenizer.encode(f0)
    b0 = batch_to(tokenizer.collate([s0]), device)
    mac0, mic0, _, _ = extract_frame_context(f0)
    mac0_t = torch.as_tensor(mac0, device=device).unsqueeze(0)
    mic0_t = torch.as_tensor(mic0, device=device).unsqueeze(0)
    hm0, hc0 = v2_model.init_memories(1, device)

    # 1. Step-0 逐比特无损挂载检验 (在真实 19.0M 官方权重上验证 max_logit_diff == 0.0)
    with torch.no_grad():
        base_out = v2_model.base_net(b0)
        v2_out, _, _, _ = v2_model.forward_enhanced(b0, mac0_t, mic0_t, hm0, hc0, update_macro_clock=True)
        mask0 = b0["act_mask"]
        step0_logit_diff = float((v2_out["logits"][mask0] - base_out["logits"][mask0]).abs().max().item())
        step0_val_diff = float((v2_out["value"] - base_out["value"]).abs().max().item())

    # 2. 测量 RTX 5070 Ti 批量推理延迟与吞吐率 (Batch=16, bf16)
    b16 = batch_to(tokenizer.collate([s0] * 16), device)
    mac16 = mac0_t.expand(16, -1)
    mic16 = mic0_t.expand(16, -1)
    hm16, hc16 = v2_model.init_memories(16, device)
    use_bf16 = device.type == "cuda"
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if use_bf16
        else torch.autocast(device_type="cpu", enabled=False)
    )

    with torch.no_grad(), amp_ctx:
        for _ in range(5):
            v2_model.forward_enhanced(b16, mac16, mic16, hm16, hc16, update_macro_clock=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_bench0 = time.perf_counter()
    n_iters = 40
    with torch.no_grad(), amp_ctx:
        for _ in range(n_iters):
            v2_model.forward_enhanced(b16, mac16, mic16, hm16, hc16, update_macro_clock=False)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt_bench = time.perf_counter() - t_bench0
    batch16_ms = round((dt_bench / n_iters) * 1000.0, 3)
    decisions_per_sec = round((16 * n_iters) / max(dt_bench, 1e-6), 1)

    # 3. 执行冻结 19M 主干的 GPU V2 残差适配器微调循环 (验证反向传播、bf16 稳定性与损失收敛)
    opt = torch.optim.AdamW([p for p in v2_model.parameters() if p.requires_grad], lr=4e-4, weight_decay=1e-4)
    ft_losses: list[dict[str, float]] = []
    frame = f0
    h_mac, h_mic = v2_model.init_memories(1, device)
    t_ft0 = time.time()

    for upd in range(1, n_ft_updates + 1):
        traj = []
        for _ in range(steps_per_update):
            if frame.is_terminal:
                frame = host.reset_with(
                    ResetCmd(characters=(defect_id,), ascension=10, seed=seed_to_wire(random_seed(rng)), flags=reset_flags)
                )
                h_mac.zero_()
                h_mic.zero_()
            samp = tokenizer.encode(frame)
            bat = batch_to(tokenizer.collate([samp]), device)
            m_np, c_np, _, is_m = extract_frame_context(frame)
            mt = torch.as_tensor(m_np, device=device).unsqueeze(0)
            ct = torch.as_tensor(c_np, device=device).unsqueeze(0)
            hm_in, hc_in = h_mac.detach(), h_mic.detach()

            with torch.no_grad(), amp_ctx:
                out, _, h_mac, h_mic = v2_model.forward_enhanced(bat, mt, ct, hm_in, hc_in, update_macro_clock=is_m)
                lgt = out["logits"][0].float().masked_fill(~bat["act_mask"][0], -1e9)
                probs = F.softmax(lgt, dim=-1)
                dist = torch.distributions.Categorical(probs=probs)
                act = int(dist.sample().item())
                logp = float(dist.log_prob(torch.tensor(act, device=device)).item())
                val = float(out["value"][0].float().item())

            nxt = host.step(act)
            rew = (1.0 if int(nxt.result) == 1 else -0.1) if nxt.is_terminal else 0.01
            _, _, tgt_fut, _ = extract_frame_context(frame if nxt.is_terminal else nxt)
            traj.append((samp, m_np, c_np, is_m, hm_in.clone(), hc_in.clone(), act, logp, val, rew, nxt.is_terminal, tgt_fut))
            frame = nxt

        # 计算 GAE 与单轮联合更新
        advs = np.zeros(len(traj), dtype=np.float32)
        rets = np.zeros(len(traj), dtype=np.float32)
        gae, next_v = 0.0, 0.0
        for idx in reversed(range(len(traj))):
            _, _, _, _, _, _, _, _, v, r, d, _ = traj[idx]
            delta = r + 0.999 * next_v * (1.0 - float(d)) - v
            gae = delta + 0.999 * 0.98 * (1.0 - float(d)) * gae
            advs[idx] = gae
            rets[idx] = gae + v
            next_v = v
        if advs.std() > 1e-6:
            advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        opt.zero_grad()
        pi_l, vf_l, fut_l = [], [], []
        for idx, (samp, m_np, c_np, is_m, hm_in, hc_in, act, old_lp, _, _, _, tgt_fut) in enumerate(traj):
            bat = batch_to(tokenizer.collate([samp]), device)
            mt = torch.as_tensor(m_np, device=device).unsqueeze(0)
            ct = torch.as_tensor(c_np, device=device).unsqueeze(0)
            tf = torch.as_tensor(tgt_fut, device=device).unsqueeze(0)
            with amp_ctx:
                out, pf, _, _ = v2_model.forward_enhanced(bat, mt, ct, hm_in, hc_in, update_macro_clock=is_m)
                lgt = out["logits"][0].float().masked_fill(~bat["act_mask"][0], -1e9)
                lp = F.log_softmax(lgt, dim=-1)[act]
                ratio = torch.exp(lp - old_lp)
                at = torch.tensor(advs[idx], device=device)
                pi_l.append(-torch.min(ratio * at, torch.clamp(ratio, 0.8, 1.2) * at))
                vf_l.append(0.5 * (out["value"][0].float() - float(rets[idx])) ** 2)
                fut_l.append(F.mse_loss(pf.float(), tf))

        loss = torch.stack(pi_l).mean() + 0.5 * torch.stack(vf_l).mean() + 0.3 * torch.stack(fut_l).mean()
        loss.backward()
        nn.utils.clip_grad_norm_([p for p in v2_model.parameters() if p.requires_grad], 1.0)
        opt.step()
        ft_losses.append(
            {
                "update": upd,
                "pi_loss": round(float(torch.stack(pi_l).mean().item()), 5),
                "vf_loss": round(float(torch.stack(vf_l).mean().item()), 5),
                "future_mse": round(float(torch.stack(fut_l).mean().item()), 5),
            }
        )

    ft_elapsed = round(time.time() - t_ft0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    save_dir = out_dir or (REPO_ROOT / "training_project" / "results_5070ti")
    save_dir.mkdir(parents=True, exist_ok=True)
    adapter_ckpt = save_dir / "real_19m_v2_adapter.pt"
    torch.save(
        {
            "base_checkpoint_name": ckpt_path.name,
            "base_checkpoint_sha256": sha,
            "base_version": ckpt_ver,
            "adapter_state_dict": {
                k: v.cpu() for k, v in v2_model.state_dict().items() if not k.startswith("base_net.")
            },
        },
        adapter_ckpt,
    )

    report = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else [],
        "torch_version": torch.__version__,
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": sha,
        "checkpoint_version": ckpt_ver,
        "load_time_s": load_s,
        "backbone_params": backbone_params,
        "trainable_v2_adapter_params": trainable_v2_params,
        "total_params": total_params,
        "trainable_ratio_pct": round(100.0 * trainable_v2_params / total_params, 4),
        "step0_max_logit_diff": step0_logit_diff,
        "step0_max_value_diff": step0_val_diff,
        "bf16_batch16_latency_ms": batch16_ms,
        "bf16_throughput_decisions_per_sec": decisions_per_sec,
        "peak_vram_mb": peak_vram_mb,
        "ft_updates": n_ft_updates,
        "ft_elapsed_s": ft_elapsed,
        "future_mse_first": ft_losses[0]["future_mse"] if ft_losses else None,
        "future_mse_last": ft_losses[-1]["future_mse"] if ft_losses else None,
        "loss_curve": ft_losses,
    }
    (save_dir / "real_19m_gpu_verification.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(REPO_ROOT / "training_project" / "checkpoints" / "DEFECT-S48-v31332-ema.pt"),
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--updates", type=int, default=30)
    args = parser.parse_args()

    rep = run_real_19m_gpu_verification(Path(args.checkpoint), device_str=args.device, n_ft_updates=args.updates)
    print(json.dumps({k: v for k, v in rep.items() if k != "loss_curve"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
