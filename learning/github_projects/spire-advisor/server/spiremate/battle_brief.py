"""Real-time Battle & RL Tactical Briefing Builder for SpireMate.

Combines:
1. Decoded ``Frame`` + ``Vocab`` + RL ``AdvisorEngine.infer()`` outputs (``p_win``, ``value``, ``hp_pred``,
   Top-3 ranked actions & probabilities/logit deltas, archetype insights) stored per ``(session, seat)``;
2. Optional localized ``action_labels`` and ``team_snapshot`` sent by the C# Mod (exact localized Chinese/English
   card names, monster intents, relic lists, player nicknames, and recent 2-3 game events).

Produces:
- A token-efficient (~350-550 tokens) structured briefing injected into the dynamic user turn of the LLM prompt
  so SillyTavern persona bots know **both** their own hand/relics/RL optimal move **and** every human/bot
  teammate's live HP/relics/hand/RL recommendation;
- A zero-cost local tactical signal string for Mode 2 (``零成本本地快捷战术信号``) requiring zero LLM API calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Mapping, Sequence

from spire.proto import Frame
from spire.schema import (
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    ItemZone,
    Kind,
    SeatCol,
    Table,
    Zone,
)
from spire.vocab import Vocab


KIND_CN: Mapping[int, str] = {
    int(Kind.MAP): "地图选路",
    int(Kind.COMBAT): "战斗出牌",
    int(Kind.CARD_SELECT): "卡牌选择",
    int(Kind.REWARD): "战利品领取",
    int(Kind.CARD_REWARD): "三选一抓牌",
    int(Kind.EVENT): "随机事件",
    int(Kind.SHOP): "商人商店",
    int(Kind.REST): "火堆休整",
    int(Kind.TREASURE): "宝箱选遗物",
    int(Kind.CONFIRM): "弹窗确认",
    int(Kind.BUNDLE): "卡包选择",
    int(Kind.CRYSTAL): "水晶球占卜",
    int(Kind.TERMINAL): "本局结算",
}


def _cat_entry(vocab: Vocab | None, cat_name: str, idx: int) -> str:
    if vocab is None or idx < 0:
        return ""
    cat = vocab.categories.get(cat_name)
    if cat is None or not (0 <= idx < len(cat.entries)):
        return ""
    raw = cat.entries[idx]
    if not raw or raw.startswith("<"):
        return ""
    return raw


@dataclass
class TopActionItem:
    row: int
    label: str
    prob: float
    logit: float
    delta_logit: float


@dataclass
class SeatBriefSnapshot:
    session: str
    seat: int
    character: str = "UNKNOWN"
    kind_id: int = 0
    kind_cn: str = "未知"
    act_index: int = 1
    total_floor: int = 1
    ascension: int = 0
    in_combat: bool = False
    combat_round: int = 0
    hp: int = 0
    max_hp: int = 0
    block: int = 0
    energy: int = 0
    max_energy: int = 0
    gold: int = 0
    deck_count: int = 0
    pwin: float = 0.5
    prev_pwin: float | None = None
    hp_pred: float | None = None
    hand_cards: list[str] = field(default_factory=list)
    offer_cards: list[str] = field(default_factory=list)
    relics: list[str] = field(default_factory=list)
    potions: list[str] = field(default_factory=list)
    enemies: list[str] = field(default_factory=list)
    all_seats_summary: list[str] = field(default_factory=list)
    top_actions: list[TopActionItem] = field(default_factory=list)
    ux_guard_reason: str = ""
    updated_at: float = 0.0


class BattleBriefBuilder:
    """Thread-safe per-(session, seat) RL tactical snapshot store & prompt brief formatter."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshots: dict[tuple[str, int], SeatBriefSnapshot] = {}
        self._recent_events: dict[str, list[str]] = {}

    @staticmethod
    def split_session_and_seat(game_key: str, explicit_seat: int | None = None) -> tuple[str, int]:
        if explicit_seat is not None and explicit_seat >= 0:
            base = game_key.split(":s", 1)[0]
            return base, int(explicit_seat)
        if ":s" in game_key:
            base, tail = game_key.rsplit(":s", 1)
            if tail.isdigit():
                return base, int(tail)
        return game_key, 0

    def record_event(self, session: str, event_line: str) -> None:
        txt = event_line.strip()
        if not txt:
            return
        with self._lock:
            arr = self._recent_events.setdefault(session, [])
            if not arr or arr[-1] != txt:
                arr.append(txt[:160])
                if len(arr) > 8:
                    del arr[:-8]

    def reset_session(self, session_or_game: str) -> None:
        base, _ = self.split_session_and_seat(session_or_game)
        with self._lock:
            to_del = [k for k in self._snapshots if k[0] == base or f"{k[0]}:s{k[1]}" == session_or_game]
            for k in to_del:
                self._snapshots.pop(k, None)
            self._recent_events.pop(base, None)

    def record_infer_snapshot(
        self,
        *,
        game_key: str,
        seat: int | None,
        frame: Frame,
        vocab: Vocab | None,
        infer_resp: Mapping[str, Any],
        action_labels: Sequence[str] | None = None,
    ) -> SeatBriefSnapshot:
        session, seat_idx = self.split_session_and_seat(game_key, seat)
        gvals = frame.gvals
        if seat is None:
            acting = int(gvals[int(G.ACTING_SEAT)])
            view = int(gvals[int(G.VIEW_SEAT)])
            if acting >= 0:
                seat_idx = acting
            elif view >= 0:
                seat_idx = view

        kind_id = int(gvals[int(G.KIND)])
        in_combat = bool(gvals[int(G.IN_COMBAT)])
        seats_tbl = frame.tables[int(Table.SEATS)]
        n_seats = len(seats_tbl) if seats_tbl is not None else 0

        hp = max_hp = block = energy = max_energy = gold = deck_cnt = 0
        char_name = str(infer_resp.get("frame_character") or "UNKNOWN")
        all_seats_lines: list[str] = []
        if seats_tbl is not None and n_seats > 0:
            for s in range(n_seats):
                row = seats_tbl[s]
                c_raw = _cat_entry(vocab, "character", int(row[int(SeatCol.CHARACTER_ID)])) or f"Seat{s}"
                s_hp = int(row[int(SeatCol.HP)])
                s_mhp = int(row[int(SeatCol.MAX_HP)])
                s_blk = int(row[int(SeatCol.BLOCK)])
                s_en = int(row[int(SeatCol.ENERGY)])
                s_men = int(row[int(SeatCol.MAX_ENERGY)])
                s_gold = int(row[int(SeatCol.GOLD)])
                s_deck = int(row[int(SeatCol.DECK_COUNT)])
                alive = bool(row[int(SeatCol.ALIVE)])
                status_tag = "存活" if alive else "已阵亡"
                blk_str = f" 盾{s_blk}" if s_blk > 0 else ""
                en_str = f" ⚡{s_en}/{s_men}" if in_combat else ""
                all_seats_lines.append(
                    f"{s + 1}P({c_raw}, {status_tag}): HP {s_hp}/{s_mhp}{blk_str}{en_str}, 金币{s_gold}, 牌组{s_deck}张"
                )
                if s == min(seat_idx, n_seats - 1):
                    hp, max_hp, block = s_hp, s_mhp, s_blk
                    energy, max_energy, gold, deck_cnt = s_en, s_men, s_gold, s_deck
                    if char_name == "UNKNOWN":
                        char_name = c_raw

        # Hand & offer cards from CARDS table
        hand_cards: list[str] = []
        offer_cards: list[str] = []
        cards_tbl = frame.tables[int(Table.CARDS)]
        if cards_tbl is not None and len(cards_tbl) > 0:
            for crow in cards_tbl:
                z = int(crow[int(CardCol.ZONE)])
                c_seat = int(crow[int(CardCol.SEAT)])
                cid = int(crow[int(CardCol.CARD_ID)])
                upg = int(crow[int(CardCol.UPGRADE_LEVEL)])
                cost = int(crow[int(CardCol.ENERGY_COST)])
                cname = _cat_entry(vocab, "card", cid) or f"Card#{cid}"
                if upg > 0:
                    cname += "+" if upg == 1 else f"+{upg}"
                if z == int(Zone.HAND) and (c_seat == seat_idx or c_seat < 0):
                    cost_s = f"{cost}费" if cost >= 0 else "X/不可出"
                    hand_cards.append(f"{cname}({cost_s})")
                elif z in (int(Zone.OFFER), int(Zone.CHOICE)) and (c_seat == seat_idx or c_seat < 0):
                    offer_cards.append(cname)

        # Relics & Potions (col 0 = zone, col 1 = seat, col 2 = slot/pos, col 3 = id in schema v1)
        relics: list[str] = []
        rels_tbl = frame.tables[int(Table.RELICS)]
        if rels_tbl is not None and len(rels_tbl) > 0:
            for rrow in rels_tbl:
                if len(rrow) >= 4 and int(rrow[0]) == int(ItemZone.OWNED) and int(rrow[1]) == seat_idx:
                    rname = _cat_entry(vocab, "relic", int(rrow[3]))
                    if rname:
                        relics.append(rname)

        potions: list[str] = []
        pots_tbl = frame.tables[int(Table.POTIONS)]
        if pots_tbl is not None and len(pots_tbl) > 0:
            for prow in pots_tbl:
                if len(prow) >= 4 and int(prow[0]) == int(ItemZone.OWNED) and int(prow[1]) == seat_idx:
                    pname = _cat_entry(vocab, "potion", int(prow[3]))
                    if pname:
                        potions.append(pname)

        # Enemies from CREATURES table
        enemies: list[str] = []
        cre_tbl = frame.tables[int(Table.CREATURES)]
        if in_combat and cre_tbl is not None and len(cre_tbl) > 0:
            for erow in cre_tbl:
                if int(erow[int(CreatureCol.KIND)]) == int(CreatureKind.ENEMY) and int(erow[int(CreatureCol.ALIVE)]) != 0:
                    mname = _cat_entry(vocab, "monster", int(erow[int(CreatureCol.MODEL_ID)])) or "敌人"
                    ehp = int(erow[int(CreatureCol.HP)])
                    emhp = int(erow[int(CreatureCol.MAX_HP)])
                    eblk = int(erow[int(CreatureCol.BLOCK)])
                    b_s = f" 盾{eblk}" if eblk > 0 else ""
                    enemies.append(f"{mname}(HP {ehp}/{emhp}{b_s})")

        # Top-3 RL actions
        raw_actions = infer_resp.get("actions") or []
        top_items: list[TopActionItem] = []
        for a in raw_actions:
            if not isinstance(a, Mapping) or a.get("banned"):
                continue
            r_idx = int(a.get("row", 0))
            lbl = (
                str(action_labels[r_idx]).strip()
                if action_labels is not None and 0 <= r_idx < len(action_labels) and str(action_labels[r_idx]).strip()
                else f"动作#{r_idx}"
            )
            top_items.append(
                TopActionItem(
                    row=r_idx,
                    label=lbl,
                    prob=float(a.get("prob", 0.0)),
                    logit=float(a.get("logit", 0.0)),
                    delta_logit=float(a.get("delta_logit", 0.0)),
                )
            )
            if len(top_items) >= 3:
                break

        pwin = float(infer_resp.get("pwin", 0.5))
        hp_pred_val = infer_resp.get("hp_pred")
        hp_pred = float(hp_pred_val) if isinstance(hp_pred_val, (int, float)) else None

        with self._lock:
            prev = self._snapshots.get((session, seat_idx))
            prev_pwin = prev.pwin if prev is not None else None
            snap = SeatBriefSnapshot(
                session=session,
                seat=seat_idx,
                character=char_name,
                kind_id=kind_id,
                kind_cn=KIND_CN.get(kind_id, f"阶段{kind_id}"),
                act_index=int(gvals[int(G.ACT_INDEX)]) + 1,
                total_floor=int(gvals[int(G.TOTAL_FLOOR)]),
                ascension=int(gvals[int(G.ASCENSION)]),
                in_combat=in_combat,
                combat_round=int(gvals[int(G.COMBAT_ROUND)]),
                hp=hp,
                max_hp=max_hp,
                block=block,
                energy=energy,
                max_energy=max_energy,
                gold=gold,
                deck_count=deck_cnt,
                pwin=pwin,
                prev_pwin=prev_pwin,
                hp_pred=hp_pred,
                hand_cards=hand_cards[:12],
                offer_cards=offer_cards[:10],
                relics=relics[:16],
                potions=potions[:6],
                enemies=enemies[:8],
                all_seats_summary=all_seats_lines,
                top_actions=top_items,
                ux_guard_reason=str(infer_resp.get("ux_guard_reason") or ""),
                updated_at=time.time(),
            )
            self._snapshots[(session, seat_idx)] = snap
            return snap

    def get_snapshot(self, session: str, seat: int) -> SeatBriefSnapshot | None:
        base, _ = self.split_session_and_seat(session, seat)
        with self._lock:
            return self._snapshots.get((base, seat))

    def build_local_tactical_signal(
        self,
        *,
        session: str,
        seat: int,
        action_label_override: str = "",
    ) -> dict[str, Any]:
        """Zero-LLM-cost Mode 2 local tactical quick bubble derived purely from RL p_win & Top-1 action."""
        snap = self.get_snapshot(session, seat)
        if snap is None:
            return {
                "ok": True,
                "seat": seat,
                "signal": "⚡ 战术核心就绪，随时配合出牌。",
                "tone": "info",
                "pwin": 0.5,
            }
        best_lbl = action_label_override.strip() or (snap.top_actions[0].label if snap.top_actions else "待命")
        pct = snap.pwin * 100.0
        delta_pct = (snap.pwin - snap.prev_pwin) * 100.0 if snap.prev_pwin is not None else 0.0

        if snap.pwin < 0.35 or delta_pct <= -12.0:
            tone = "danger"
            msg = f"⚠️ 战况吃紧(胜率 {pct:.0f}%)！优先执行：{best_lbl}"
        elif snap.kind_id == int(Kind.MAP):
            tone = "route"
            msg = f"🗺️ 路线推演(胜率 {pct:.0f}%) → 建议走：{best_lbl}"
        elif snap.kind_id in (int(Kind.CARD_REWARD), int(Kind.TREASURE), int(Kind.SHOP)):
            tone = "pick"
            msg = f"💡 构筑评估(胜率 {pct:.0f}%) → 倾向：{best_lbl}"
        else:
            tone = "normal"
            msg = f"⚡ 胜率 {pct:.0f}% | 拟执行：{best_lbl}"
        return {
            "ok": True,
            "seat": seat,
            "signal": msg,
            "tone": tone,
            "pwin": snap.pwin,
            "best_action": best_lbl,
        }

    def build_llm_battle_brief(
        self,
        *,
        session: str,
        bot_seats: Sequence[int],
        speaker_seat: int | None = None,
        speaker_name: str = "房主",
        client_team_snapshot: Mapping[str, Any] | None = None,
    ) -> str:
        """Assemble the ~350-550 token structured battle & RL tactical briefing for LLM context injection."""
        base, _ = self.split_session_and_seat(session)
        with self._lock:
            any_snap: SeatBriefSnapshot | None = None
            for s in (*bot_seats, speaker_seat if speaker_seat is not None else 0, 0, 1, 2, 3):
                cand = self._snapshots.get((base, int(s)))
                if cand is not None:
                    any_snap = cand
                    break
            recent_ev = list(self._recent_events.get(base, ()))

        lines: list[str] = ["=== 实时战况与 RL 战术简报 ==="]
        if client_team_snapshot:
            # C# Mod provided localized live team state (cards/intents/relics with exact game localization!)
            hdr = str(client_team_snapshot.get("header") or "").strip()
            if hdr:
                lines.append(f"[全局进度] {hdr}")
            players_info = client_team_snapshot.get("players")
            if isinstance(players_info, Sequence) and not isinstance(players_info, str):
                lines.append("[全队面板]")
                for p in players_info[:4]:
                    if isinstance(p, Mapping):
                        p_seat = int(p.get("seat", 0)) + 1
                        p_name = p.get("name") or f"{p_seat}P"
                        p_char = p.get("character") or ""
                        p_hp = p.get("hp_text") or ""
                        p_hand = p.get("hand_text") or ""
                        p_rel = p.get("relics_text") or ""
                        row_txt = f"- {p_seat}P {p_name}({p_char}): {p_hp}"
                        if p_rel:
                            row_txt += f" | 遗物:{p_rel}"
                        if p_hand:
                            row_txt += f" | 手牌:{p_hand}"
                        lines.append(row_txt)
                    elif isinstance(p, str):
                        lines.append(f"- {p}")
            enemies_info = client_team_snapshot.get("enemies")
            if isinstance(enemies_info, Sequence) and not isinstance(enemies_info, str) and enemies_info:
                lines.append("[敌方状态与本回合意图] " + "；".join(str(e) for e in enemies_info[:6]))
            offers_info = str(client_team_snapshot.get("offers_text") or "").strip()
            if offers_info:
                lines.append(f"[当前候选牌/商品/选项] {offers_info}")
            client_events = client_team_snapshot.get("recent_events")
            if isinstance(client_events, Sequence) and not isinstance(client_events, str):
                for ce in client_events[-3:]:
                    if str(ce).strip() and str(ce).strip() not in recent_ev:
                        recent_ev.append(str(ce).strip())
        elif any_snap is not None:
            rnd_txt = f" 第{any_snap.combat_round}回合" if any_snap.in_combat else ""
            lines.append(
                f"[全局进度] 第{any_snap.act_index}幕 第{any_snap.total_floor}层 | 进阶{any_snap.ascension} | 当前阶段:{any_snap.kind_cn}{rnd_txt}"
            )
            if any_snap.all_seats_summary:
                lines.append("[全队面板] " + " / ".join(any_snap.all_seats_summary))
            if any_snap.enemies:
                lines.append("[场上敌人] " + "；".join(any_snap.enemies))

        # Per-Bot RL reasoning & Top-3 recommendations
        for b_seat in bot_seats:
            bs = self.get_snapshot(base, int(b_seat))
            if bs is None:
                continue
            p_txt = f"{bs.pwin * 100.0:.1f}%"
            trend = ""
            if bs.prev_pwin is not None:
                diff = (bs.pwin - bs.prev_pwin) * 100.0
                if abs(diff) >= 3.0:
                    trend = f"({'上升' if diff > 0 else '下降'}{abs(diff):.1f}%)"
            top_str = (
                " > ".join(f"#{i + 1} {a.label}(置信度{a.prob * 100:.0f}%)" for i, a in enumerate(bs.top_actions))
                if bs.top_actions
                else "暂无待选动作"
            )
            hand_s = f" | 当前手牌:[{', '.join(bs.hand_cards)}]" if bs.hand_cards and not client_team_snapshot else ""
            offer_s = f" | 面前候选:[{', '.join(bs.offer_cards)}]" if bs.offer_cards and not client_team_snapshot else ""
            rel_s = f" | 关键遗物:[{', '.join(bs.relics[:8])}]" if bs.relics and not client_team_snapshot else ""
            lines.append(
                f"[{b_seat + 1}P Bot({bs.character}) RL战术直觉] 预测通关胜率 p_win={p_txt}{trend} | RL最优决策排序: {top_str}{hand_s}{offer_s}{rel_s}"
            )

        # Also include the asking human player's RL Top-3 advice if available!
        if speaker_seat is not None and speaker_seat not in bot_seats:
            hs = self.get_snapshot(base, int(speaker_seat))
            if hs is not None and hs.top_actions:
                htop = " > ".join(f"#{i + 1} {a.label}(置信度{a.prob * 100:.0f}%)" for i, a in enumerate(hs.top_actions))
                lines.append(
                    f"[提问队友 {speaker_seat + 1}P {speaker_name} 座位的 RL 胜率建议] p_win={hs.pwin * 100.0:.1f}% | 推荐动作排序: {htop}"
                )

        if recent_ev:
            lines.append("[最近刚发生的动作] " + " → ".join(recent_ev[-3:]))

        return "\n".join(lines)
