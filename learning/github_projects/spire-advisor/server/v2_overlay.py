"""SpireAdvisor 服务端 V2 增强插件层 (v2_overlay):
1. 实时多流派雷达诊断 (v2_insights): 零开销从任意 OBS Frame 识别当前卡组-遗物锁定的核心构筑流派、流派雷达权重与 Boss 紧迫度;
2. 可选挂载 EnhancedSpireNetV2 增量残差权重 (--v2-adapter / SPIREADVISOR_V2_ADAPTER):
   激活快慢双时钟记忆 (Macro-GRU + Micro-GRU) 与自监督未来世界模型预测 (FutureFramePredictor),
   并在保持第 0 步逐比特零损兼容的前提下为合法动作叠加 Δlogits 修正.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SERVER_DIR = Path(__file__).resolve().parent
# The optional training package lives four levels up in a source checkout.
# Installed Windows builds may be much closer to the drive root.
_REPO_ROOT = _SERVER_DIR.parent.parent.parent.parent
if str(_REPO_ROOT) not in sys.path and (_REPO_ROOT / "spire_v2").is_dir():
    sys.path.append(str(_REPO_ROOT))

from spire.proto import Frame
from spire.schema import CardCol, CreatureCol, G, Kind, RelicCol, SeatCol, Table, Zone
from spire.tokenize import Tokenizer, batch_to
from spire.vocab import Vocab

ARCHETYPE_CLUSTERS: dict[str, set[str]] = {
    "frost_focus": {"GLACIER", "COOLHEADED", "COLD_SNAP", "DEFRAGMENT", "BIASED_COGNITION", "CHILL", "CONSUME", "DATA_DISK"},
    "lightning_orb": {"BALL_LIGHTNING", "CAPACITOR", "ELECTRODYNAMICS", "TESLA_COIL", "STATIC_DISCHARGE", "LOOP", "GOLD_PLATED_CABLES"},
    "zero_cost_claw": {"CLAW", "ALL_FOR_ONE", "SCRAPE", "FTL", "GO_FOR_THE_EYES", "BEAM_CELL", "HOLOGRAM", "SHURIKEN", "KUNAI"},
    "dark_recursion": {"DARKNESS", "DOOM_AND_GLOOM", "RECURSION", "MULTICAST", "LOOP", "EQUILIBRIUM", "EMOTION_CHIP"},
    "energy_tempest": {"ICE_CREAM", "DOUBLE_ENERGY", "TURBO", "CHARGE_BATTERY", "TEMPEST", "REINFORCED_BODY", "SKIM", "AGGREGATE"},
}


def analyze_frame_archetype_radar(frame: Frame, vocab: Vocab) -> dict[str, Any]:
    """从单帧 OBS 快速提取当前卡组流派雷达分布与 Boss 距离紧迫度 (< 0.1 ms)."""
    g = frame.gvals
    floor = int(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0
    cards = frame.tables[int(Table.CARDS)]
    relics = frame.tables[int(Table.RELICS)]
    card_cat = vocab.categories.get("card")
    relic_cat = vocab.categories.get("relic")

    owned: list[str] = []
    if cards is not None and card_cat is not None and len(cards) > 0:
        for row in cards:
            if int(row[int(CardCol.ZONE)]) in (int(Zone.DECK), int(Zone.HAND), int(Zone.DRAW), int(Zone.DISCARD)):
                cid = int(row[int(CardCol.CARD_ID)])
                if 0 <= cid < len(card_cat.entries):
                    owned.append(card_cat.entries[cid])
    if relics is not None and relic_cat is not None and len(relics) > 0:
        for rrow in relics:
            rid = int(rrow[int(RelicCol.RELIC_ID)])
            if 0 <= rid < len(relic_cat.entries):
                owned.append(relic_cat.entries[rid])

    unique_owned = set(owned)
    raw_hits = {k: sum(1.0 for it in unique_owned if it in members) for k, members in ARCHETYPE_CLUSTERS.items()}
    if sum(raw_hits.values()) <= 0:
        radar = {k: round(1.0 / len(ARCHETYPE_CLUSTERS), 3) for k in ARCHETYPE_CLUSTERS}
        dominant = "balanced_starter"
    else:
        keys = list(ARCHETYPE_CLUSTERS.keys())
        arr = np.array([raw_hits[k] for k in keys], dtype=np.float64)
        exp_a = np.exp((arr - arr.max()) * 1.15)
        probs = exp_a / exp_a.sum()
        radar = {k: round(float(p), 3) for k, p in zip(keys, probs.tolist())}
        dominant = keys[int(np.argmax(probs))]

    boss_urgency = round(min(1.0, (max(0, floor) % 17) / 16.0), 3)
    return {
        "active_archetype": dominant,
        "archetype_radar": radar,
        "boss_urgency": boss_urgency,
        "deck_unique_signals": int(sum(raw_hits.values())),
    }


def _extract_v2_ctx(frame: Frame, macro_dim: int = 36, micro_dim: int = 8) -> tuple[np.ndarray, np.ndarray, bool]:
    g = frame.gvals
    kind = int(g[G.KIND]) if len(g) > int(G.KIND) else 0
    floor = float(g[G.TOTAL_FLOOR]) if len(g) > int(G.TOTAL_FLOOR) else 0.0
    act = float(g[G.ACT_INDEX]) + 1.0 if len(g) > int(G.ACT_INDEX) else 1.0
    turn = float(g[G.COMBAT_ROUND]) if len(g) > int(G.COMBAT_ROUND) else 0.0
    seat_idx = max(0, int(g[G.ACTING_SEAT])) if len(g) > int(G.ACTING_SEAT) else 0

    hp_ratio, gold_norm, energy_norm, max_hp_norm, player_block = 0.8, 0.2, 0.6, 0.75, 0.0
    seats = frame.tables[int(Table.SEATS)]
    if seats is not None and len(seats) > seat_idx:
        row = seats[seat_idx]
        cur_hp = float(max(0, row[int(SeatCol.HP)]))
        max_hp = float(max(1, row[int(SeatCol.MAX_HP)]))
        hp_ratio = min(1.0, cur_hp / max_hp)
        max_hp_norm = min(1.5, max_hp / 80.0)
        gold_norm = math.log1p(max(0.0, float(row[int(SeatCol.GOLD)]))) / 7.0
        energy_norm = min(2.0, max(0.0, float(row[int(SeatCol.ENERGY)])) / 5.0)
        player_block = max(0.0, float(row[int(SeatCol.BLOCK)]))

    cards = frame.tables[int(Table.CARDS)]
    n_deck = float(np.sum(cards[:, int(CardCol.ZONE)] == int(Zone.DECK))) if (cards is not None and len(cards) > 0) else 10.0
    n_hand = float(np.sum(cards[:, int(CardCol.ZONE)] == int(Zone.HAND))) if (cards is not None and len(cards) > 0) else 0.0
    n_upg = float(np.sum(cards[:, int(CardCol.UPGRADE_LEVEL)] > 0)) if (cards is not None and len(cards) > 0) else 0.0

    creatures = frame.tables[int(Table.CREATURES)]
    enemy_hp_sum = 0.0
    if creatures is not None and len(creatures) > 0:
        alive_m = (creatures[:, int(CreatureCol.SEAT)] < 0) & (creatures[:, int(CreatureCol.ALIVE)] > 0)
        if np.any(alive_m):
            enemy_hp_sum = float(np.maximum(0, creatures[alive_m, int(CreatureCol.HP)]).sum())

    threat_norm = min(1.2, enemy_hp_sum / (150.0 + 35.0 * floor))
    heavy_flag = 1.0 if (kind == int(Kind.COMBAT) and (int(turn) % 3 == 2) and enemy_hp_sum > 80) else 0.0

    macro = np.zeros(macro_dim, dtype=np.float32)
    b_mac = [
        floor / 52.0,
        act / 4.0,
        hp_ratio,
        max_hp_norm,
        gold_norm,
        min(1.5, n_deck / 30.0),
        min(1.0, n_upg / max(1.0, n_deck)),
        1.0 - (floor % 17.0) / 17.0,
        float(kind == int(Kind.CARD_REWARD)),
        float(kind == int(Kind.MAP)),
        float(kind == int(Kind.SHOP)),
        float(kind == int(Kind.REST)),
    ]
    macro[: min(macro_dim, len(b_mac))] = b_mac[: min(macro_dim, len(b_mac))]

    micro = np.zeros(micro_dim, dtype=np.float32)
    b_mic = [
        float(kind == int(Kind.COMBAT)),
        min(1.5, turn / 10.0),
        energy_norm,
        min(1.0, n_hand / 10.0),
        min(1.2, player_block / 40.0),
        threat_norm,
        hp_ratio,
        heavy_flag,
    ]
    micro[: min(micro_dim, len(b_mic))] = b_mic[: min(micro_dim, len(b_mic))]
    is_mac = kind != int(Kind.COMBAT) or int(turn) <= 1
    return macro, micro, is_mac


class V2AdapterRuntime:
    """管理可选挂载的 EnhancedSpireNetV2 增量权重与多局双时钟记忆."""

    def __init__(self, adapter_ckpt_path: Path | str) -> None:
        self.adapter_path = Path(adapter_ckpt_path).resolve()
        payload = torch.load(self.adapter_path, map_location="cpu", weights_only=False)
        self.state_dict: dict[str, torch.Tensor] = payload.get("adapter_ema") or payload.get("adapter_online") or {}
        # 从 micro_gru.weight_ih_l0 (3*d_micro, d_model + micro_evt_dim) 自动推断该 Adapter 适配的 d_model
        w_ih = self.state_dict.get("micro_gru.weight_ih")
        self.expected_d_model: int | None = (int(w_ih.shape[1]) - 8) if w_ih is not None else None
        self._wrapped_cache: dict[int, Any] = {}
        self._memories: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    def reset_game(self, game_id: str) -> None:
        self._memories.pop(game_id, None)

    def maybe_evaluate(
        self,
        game_id: str,
        base_net: torch.nn.Module,
        tok: Tokenizer,
        batch_cpu: dict[str, torch.Tensor],
        frame: Frame,
        device: torch.device,
        *,
        peek: bool = False,
    ) -> tuple[np.ndarray | None, dict[str, float] | None]:
        """若当前 base_net 的 d_model 与 Adapter 匹配, 返回 (delta_logits_np, future_prediction_dict)."""
        d_model = int(getattr(getattr(base_net, "config", None), "d_model", -1))
        if self.expected_d_model is not None and d_model != self.expected_d_model:
            return None, None
        try:
            from spire_v2.enhanced_spirenet import EnhancedSpireNetV2
        except ImportError:
            return None, None

        key = id(base_net)
        v2_net = self._wrapped_cache.get(key)
        if v2_net is None:
            v2_net = EnhancedSpireNetV2(base_net).to(device).eval()
            v2_net.load_state_dict(self.state_dict, strict=False)
            self._wrapped_cache[key] = v2_net

        h_mac, h_mic = self._memories.get(game_id) or v2_net.init_memories(1, device)
        h_mac = h_mac.to(device)
        h_mic = h_mic.to(device)
        mac_np, mic_np, is_mac = _extract_v2_ctx(frame)
        mac_t = torch.from_numpy(mac_np).unsqueeze(0).to(device)
        mic_t = torch.from_numpy(mic_np).unsqueeze(0).to(device)

        with torch.inference_mode():
            dev_b = batch_to(batch_cpu, device, non_blocking=False)
            out, pred_f, nh_mac, nh_mic = v2_net.forward_enhanced(
                dev_b, mac_t, mic_t, h_mac, h_mic, update_macro_clock=is_mac
            )
            delta_lg = out["delta_logits"][0, : frame.n_actions].float().cpu().numpy()
            pf = pred_f[0].float().cpu().numpy()

        if not peek:
            self._memories[game_id] = (nh_mac.detach(), nh_mic.detach())

        fut_info = {
            "expected_damage_ratio": round(float(pf[0]), 4),
            "next_energy_norm": round(float(pf[1]), 4),
            "combat_threat_index": round(float(pf[2]), 4),
            "heavy_strike_alert_prob": round(float(pf[3]), 4),
        }
        return delta_lg, fut_info
