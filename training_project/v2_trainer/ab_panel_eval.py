"""在同一组官方盲测种子面板上对比 Vanilla SpireNet 与 EnhancedSpireNetV2 的胜率、置信区间与败因分布.

用法示例:
  1) 本地无 DLL 冒烟对比 (--fake):
     python3 training_project/v2_trainer/ab_panel_eval.py --fake --limit-seeds 10

  2) 5070 Ti 笔记本真实 sts2.dll 盲测对比 (例如前 100 个盲测种子或全量 1,000 种子):
     python training_project/v2_trainer/ab_panel_eval.py \
         --base-checkpoint training_project/checkpoints/DEFECT-S48-v31332-ema.pt \
         --v2-adapter training_project/runs/defect_v2_adapter_ft/v2_adapter_latest.pt \
         --panel training_project/spirenet/eval/panels/DEFECT-a10-blind1000.json \
         --host-config training_project/spirenet/py/configs/hosts/windows_lowmem.toml \
         --limit-seeds 100 --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIRENET_PY = REPO_ROOT / "training_project" / "spirenet" / "py"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SPIRENET_PY) not in sys.path:
    sys.path.insert(0, str(SPIRENET_PY))

from spire.actor import random_seed, seed_to_wire
from spire.evalpanel import load_policy_net, mcnemar_exact, wilson_interval
from spire.host import Host, HostConfig, HostProcess, real_host_spec
from spire.model import ModelConfig, SpireNet
from spire.proto import ResetCmd
from spire.schema import G, MsgType, Result
from spire.synth import FakeHost, FakeHostConfig
from spire.tokenize import Tokenizer, TokenizerConfig, batch_to
from spire.vocab import Catalog, Vocab, make_synthetic_catalog, make_synthetic_vocab

from spire_v2.enhanced_spirenet import EnhancedSpireNetV2
from training_project.v2_trainer.finetune_enhanced_v2 import extract_frame_context


def evaluate_seeds_on_host(
    host: Host,
    tokenizer: Tokenizer,
    model: SpireNet | EnhancedSpireNetV2,
    seeds: list[str],
    char_id: int,
    ascension: int,
    reset_flags: int,
    device: torch.device,
    use_v2: bool,
) -> list[dict[str, Any]]:
    """逐种子贪心确定性评估 (temperature=0 argmax)，记录胜负、终局层数与败因幕段."""
    records: list[dict[str, Any]] = []
    for seed_str in seeds:
        cmd = ResetCmd(
            characters=(char_id,),
            ascension=ascension,
            seed=seed_to_wire(seed_str),
            flags=reset_flags,
        )
        f = host.reset_with(cmd)
        steps = 0
        last_floor = 0
        if use_v2:
            assert isinstance(model, EnhancedSpireNetV2)
            h_mac, h_mic = model.init_memories(1, device)
        else:
            h_mac, h_mic = None, None

        while not f.is_terminal and steps < 10000:
            last_floor = int(f.gvals[G.TOTAL_FLOOR]) if len(f.gvals) > int(G.TOTAL_FLOOR) else last_floor
            sample = tokenizer.encode(f)
            batch = batch_to(tokenizer.collate([sample]), device)
            with torch.no_grad():
                if use_v2:
                    assert isinstance(model, EnhancedSpireNetV2) and h_mac is not None and h_mic is not None
                    mac_np, mic_np, _, is_mac = extract_frame_context(f)
                    mac_t = torch.as_tensor(mac_np, device=device).unsqueeze(0)
                    mic_t = torch.as_tensor(mic_np, device=device).unsqueeze(0)
                    out, _, h_mac, h_mic = model.forward_enhanced(
                        batch, mac_t, mic_t, h_mac, h_mic, update_macro_clock=is_mac
                    )
                else:
                    out = model(batch)
                logits = out["logits"][0].masked_fill(~batch["act_mask"][0], -1e9)
                action = int(logits.argmax(dim=-1).item())
            f = host.step(action)
            steps += 1

        final_floor = int(f.gvals[G.TOTAL_FLOOR]) if len(f.gvals) > int(G.TOTAL_FLOOR) else last_floor
        win = int(f.result) == int(Result.WIN)
        death_act = 0 if win else (1 if final_floor <= 17 else (2 if final_floor <= 34 else 3))
        records.append(
            {
                "seed": seed_str,
                "win": win,
                "floor": final_floor,
                "decisions": steps,
                "death_act": death_act,
            }
        )
    return records


def summarize_ab(base_recs: list[dict[str, Any]], v2_recs: list[dict[str, Any]]) -> dict[str, Any]:
    """计算配对胜率、Wilson 95% 置信区间、McNemar 精确检验 p 值与分幕折戟分布."""
    n = len(base_recs)
    b_wins = sum(int(r["win"]) for r in base_recs)
    v_wins = sum(int(r["win"]) for r in v2_recs)

    only_base = sum(1 for a, b in zip(base_recs, v2_recs) if a["win"] and not b["win"])
    only_v2 = sum(1 for a, b in zip(base_recs, v2_recs) if (not a["win"]) and b["win"])

    def failure_taxonomy(recs: list[dict[str, Any]]) -> dict[str, int]:
        return {
            "act1_losses": sum(1 for r in recs if r["death_act"] == 1),
            "act2_losses": sum(1 for r in recs if r["death_act"] == 2),
            "act3_losses": sum(1 for r in recs if r["death_act"] == 3),
        }

    b_lo, b_hi = wilson_interval(b_wins, n)
    v_lo, v_hi = wilson_interval(v_wins, n)
    return {
        "n_seeds": n,
        "baseline": {
            "wins": b_wins,
            "win_rate": round(b_wins / max(1, n), 4),
            "wilson_95_ci": [round(b_lo, 4), round(b_hi, 4)],
            "mean_floor": round(sum(r["floor"] for r in base_recs) / max(1, n), 2),
            "failure_taxonomy": failure_taxonomy(base_recs),
        },
        "enhanced_v2": {
            "wins": v_wins,
            "win_rate": round(v_wins / max(1, n), 4),
            "wilson_95_ci": [round(v_lo, 4), round(v_hi, 4)],
            "mean_floor": round(sum(r["floor"] for r in v2_recs) / max(1, n), 2),
            "failure_taxonomy": failure_taxonomy(v2_recs),
        },
        "paired_mcnemar": {
            "base_win_v2_loss": only_base,
            "base_loss_v2_win": only_v2,
            "net_gain_games": only_v2 - only_base,
            "p_value": round(mcnemar_exact(only_base, only_v2), 5),
        },
    }


def run_ab_eval(
    *,
    fake: bool = False,
    base_checkpoint: str = "",
    v2_adapter: str = "",
    panel_path: str = "",
    host_config: str = "",
    limit_seeds: int = 20,
    ascension: int = 10,
    character: str = "DEFECT",
    device_str: str = "cpu",
) -> dict[str, Any]:
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")

    if fake or not base_checkpoint:
        vocab = Vocab(make_synthetic_vocab())
        catalog = Catalog(make_synthetic_catalog(vocab, seed=1), vocab)
        tokenizer = Tokenizer(vocab, TokenizerConfig())
        tiny_cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, d_id=32, d_cond=32, d_static=64, value_bins=51)
        base_net = SpireNet(tokenizer.layout, tiny_cfg, catalog).to(device).eval()
        reset_flags = 3
    else:
        spec = real_host_spec(Path(host_config).resolve() if host_config else None)
        base_net, tokenizer, _, extra = load_policy_net(
            Path(base_checkpoint).resolve(),
            device=str(device),
            weights="ema",
            vocab_path=spec.vocab,
            catalog_path=spec.catalog,
        )
        vocab = tokenizer.vocab
        reset_flags = int(extra.get("actor_reset_flags", 6939))

    v2_net = EnhancedSpireNetV2(base_net).to(device).eval()
    if v2_adapter and Path(v2_adapter).exists():
        payload = torch.load(Path(v2_adapter), map_location=device, weights_only=True)
        adapter_sd = payload.get("adapter_ema") or payload.get("adapter_online") or {}
        missing_ok = v2_net.state_dict()
        for k, v in adapter_sd.items():
            if k in missing_ok:
                missing_ok[k] = v.to(device)
        v2_net.load_state_dict(missing_ok)

    if panel_path and Path(panel_path).exists():
        panel_raw = json.loads(Path(panel_path).read_text(encoding="utf-8"))
        seeds = list(panel_raw["seeds"])[:limit_seeds]
        asc_list = panel_raw.get("ascensions") or [ascension]
        ascension = int(asc_list[0])
    else:
        import numpy as np
        rng_s = np.random.default_rng(2026)
        seeds = [random_seed(rng_s) for _ in range(limit_seeds)]

    cid = vocab.id("character", character)
    char_id = cid if cid >= 2 else 2

    def make_one_host() -> Host:
        if fake:
            return FakeHost(vocab, seed=42, config=FakeHostConfig(hashes=False, win_prob=0.65, mean_decisions=20.0))
        spec = real_host_spec(Path(host_config).resolve() if host_config else None)
        return HostProcess(
            HostConfig(
                command=spec.command,
                env=spec.process_env(),
                start_timeout=180.0,
                reset_timeout=60.0,
                step_timeout=60.0,
            )
        )

    t0 = time.time()
    h_base = make_one_host()
    try:
        base_recs = evaluate_seeds_on_host(
            h_base, tokenizer, base_net, seeds, char_id, ascension, reset_flags, device, use_v2=False
        )
    finally:
        if callable(getattr(h_base, "close", None)):
            h_base.close()

    h_v2 = make_one_host()
    try:
        v2_recs = evaluate_seeds_on_host(
            h_v2, tokenizer, v2_net, seeds, char_id, ascension, reset_flags, device, use_v2=True
        )
    finally:
        if callable(getattr(h_v2, "close", None)):
            h_v2.close()

    report = summarize_ab(base_recs, v2_recs)
    report["elapsed_s"] = round(time.time() - t0, 2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="同种子配对盲测对比 Vanilla SpireNet vs EnhancedSpireNetV2")
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--base-checkpoint", type=str, default="")
    parser.add_argument("--v2-adapter", type=str, default="")
    parser.add_argument("--panel", type=str, default="")
    parser.add_argument("--host-config", type=str, default="")
    parser.add_argument("--limit-seeds", type=int, default=20)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    rep = run_ab_eval(
        fake=args.fake,
        base_checkpoint=args.base_checkpoint,
        v2_adapter=args.v2_adapter,
        panel_path=args.panel,
        host_config=args.host_config,
        limit_seeds=args.limit_seeds,
        device_str=args.device,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
