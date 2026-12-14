"""Optional LLM + SillyTavern Companion Engine for SpireMate.

Design guarantees:
1. Strict Hand/Mouth Separation (做法 A): RL 100% controls gameplay actions; LLM 100% reads RL's p_win &
   Top-3 actions from ``BattleBriefBuilder`` to roleplay, explain moves, and banter in character.
2. Zero-Key Graceful Fallback: When ``api_key`` is unset (and endpoint is not a keyless local server such as
   Ollama / LM Studio on localhost), ``is_llm_available()`` is False — never throws, never blocks gameplay,
   and falls back cleanly to Mode 2 local tactical signals.
3. Dual Memory Cache:
   - Persistent cross-run bond summary per ``card_id`` stored via ``TavernCardLibrary``;
   - KV Prompt Cache alignment: ``system`` message contains ONLY the deterministic persona + STS2 lore + cross-run
     memory prefix for private chats only, while live battle brief + recent chat history go into the user turn.
4. Targeted 1-on-1 Chat vs. ``[全队]`` Seat-Ordered Sequential Replies (``2P -> 3P -> 4P``, max 1 sentence each,
   allowing natural banter/reaction to the previous Bot's line in a single low-latency LLM request).
"""
from __future__ import annotations

from collections import OrderedDict
import dataclasses
from dataclasses import dataclass
import json
import logging
import re
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .battle_brief import BattleBriefBuilder
from .tavern_card import STS2_COMMON_SENSE_PROMPT, TavernCard, TavernCardLibrary

log = logging.getLogger("spiremate.llm")

_LOCAL_HOSTS = ("127.0.0.1", "localhost", "::1", "0.0.0.0")


@dataclass
class CompanionConfig:
    api_base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    temperature: float = 0.72
    max_tokens: int = 240
    timeout_sec: float = 18.0
    inject_sts2_lore: bool = True
    auto_banter_enabled: bool = True

    def is_local_keyless_endpoint(self) -> bool:
        url = self.api_base_url.strip().lower()
        return any(f"://{h}" in url for h in _LOCAL_HOSTS)

    @property
    def llm_enabled(self) -> bool:
        return bool(self.api_key.strip()) or (bool(self.api_base_url.strip()) and self.is_local_keyless_endpoint())

    def to_public_dict(self) -> dict[str, Any]:
        masked = ""
        k = self.api_key.strip()
        if k:
            masked = (k[:4] + "..." + k[-4:]) if len(k) > 10 else "****"
        return {
            "api_base_url": self.api_base_url,
            "has_api_key": bool(k),
            "api_key_masked": masked,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout_sec": self.timeout_sec,
            "inject_sts2_lore": self.inject_sts2_lore,
            "auto_banter_enabled": self.auto_banter_enabled,
            "llm_enabled": self.llm_enabled,
        }


def _one_sentence_cap(text: str, max_chars: int = 90) -> str:
    """Trim a team-mode reply cleanly to at most 1 sentence so multi-bot replies stay punchy."""
    cleaned = re.sub(r"\s+", " ", text.strip()).strip("\"'“”")
    if not cleaned:
        return ""
    # Split after first terminal sentence punctuation (keep punctuation)
    m = re.search(r"[。！？!?~～]+", cleaned)
    if m and m.end() >= 6:
        cleaned = cleaned[: m.end()]
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1] + "…"
    return cleaned


def _two_sentence_cap(text: str, max_chars: int = 160) -> str:
    cleaned = re.sub(r"\s+", " ", text.strip())
    if len(cleaned) > max_chars:
        cleaned = cleaned[: max_chars - 1] + "…"
    return cleaned


_PET_MOODS = frozenset(("neutral", "happy", "curious", "shy", "sad", "worried"))
_PET_TAG = re.compile(r"\[\s*mood\s*=\s*([^\]\n]{0,48})\]", re.I)


_PET_PREFIX = re.compile(
    r"^\s*[\[【]\s*(?:(mood)\s*[:=：]\s*([^\]】\n]{0,48})|"
    r"(neutral|happy|curious|shy|sad|worried))\s*[\]】]", re.I)


def _pet_reply(raw: str) -> tuple[str, str]:
    # Consume only reserved prefixes. A formal tag takes precedence over a bare label.
    raw = raw.strip()
    mood = fallback = None
    while (tag := _PET_PREFIX.match(raw)) is not None:
        if tag[1] and mood is None:
            mood = tag[2].strip().lower()
        elif tag[3] and fallback is None:
            fallback = tag[3].lower()
        raw = raw[tag.end():].lstrip()
    mood = mood if mood is not None else fallback
    raw = re.sub(r"[\[【]\s*/\s*mood\s*[\]】]", "", raw, flags=re.I)
    return _two_sentence_cap(_PET_TAG.sub("", raw)), mood if mood in _PET_MOODS else "neutral"


class SpireMateCompanionEngine:
    """Orchestrates Tavern persona cards, RL battle briefings, chat history, and OpenAI-compatible LLM calls."""

    def __init__(
        self,
        storage_dir: str | Path,
        brief_builder: BattleBriefBuilder,
        *,
        llm_transport: Callable[[CompanionConfig, list[dict[str, str]]], str] | None = None,
    ) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = self.storage_dir / "companion_config.json"
        self.library = TavernCardLibrary(self.storage_dir)
        self.brief_builder = brief_builder
        self._transport = llm_transport or self._default_openai_chat_call
        self._lock = threading.RLock()
        self.config = self._load_config()
        # Per-session rolling chat log: list of "Speaker: text"
        self._chat_logs: dict[str, list[str]] = {}
        # Never alias public game keys, even if a game or a card contains separators.
        self._private_logs: OrderedDict[tuple[str, str], list[str]] = OrderedDict()

    def _load_config(self) -> CompanionConfig:
        if not self.config_path.is_file():
            return CompanionConfig()
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            cfg = CompanionConfig(
                api_base_url=str(raw.get("api_base_url", "https://api.deepseek.com/v1")),
                api_key=str(raw.get("api_key", "")),
                model=str(raw.get("model", "deepseek-chat")),
                temperature=float(raw.get("temperature", 0.72)),
                max_tokens=int(raw.get("max_tokens", 240)),
                timeout_sec=float(raw.get("timeout_sec", 18.0)),
                inject_sts2_lore=bool(raw.get("inject_sts2_lore", True)),
                auto_banter_enabled=bool(raw.get("auto_banter_enabled", True)),
            )
            return cfg
        except Exception as e:
            log.warning("failed reading companion_config.json: %s", e)
            return CompanionConfig()

    def update_config(self, patch: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "api_base_url" in patch and patch["api_base_url"] is not None:
                self.config.api_base_url = str(patch["api_base_url"]).strip().rstrip("/")
            if "api_key" in patch and patch["api_key"] is not None:
                # Allow clearing with "" or setting a new key; ignore masked placeholder
                new_key = str(patch["api_key"]).strip()
                if "..." not in new_key and new_key != "****":
                    self.config.api_key = new_key
            if "model" in patch and patch["model"] is not None:
                self.config.model = str(patch["model"]).strip() or self.config.model
            if "temperature" in patch and patch["temperature"] is not None:
                self.config.temperature = max(0.0, min(1.5, float(patch["temperature"])))
            if "max_tokens" in patch and patch["max_tokens"] is not None:
                self.config.max_tokens = max(48, min(1024, int(patch["max_tokens"])))
            if "inject_sts2_lore" in patch and patch["inject_sts2_lore"] is not None:
                self.config.inject_sts2_lore = bool(patch["inject_sts2_lore"])
            if "auto_banter_enabled" in patch and patch["auto_banter_enabled"] is not None:
                self.config.auto_banter_enabled = bool(patch["auto_banter_enabled"])

            self.config_path.write_text(
                json.dumps(dataclasses.asdict(self.config), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return self.config.to_public_dict()

    @staticmethod
    def _default_openai_chat_call(cfg: CompanionConfig, messages: list[dict[str, str]]) -> str:
        base = cfg.api_base_url.strip().rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        payload = {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "stream": False,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "SpireMate/1.0",
        }
        if cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.api_key.strip()}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_sec) as resp:
                raw = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", errors="replace")[:240]
            except Exception:
                pass
            raise RuntimeError(f"LLM HTTP {e.code}: {detail or e.reason}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"LLM network error: {e.reason}") from e

        choices = raw.get("choices")
        if not isinstance(choices, Sequence) or not choices:
            raise RuntimeError("LLM returned empty choices")
        msg = choices[0].get("message") if isinstance(choices[0], Mapping) else None
        content = str((msg or {}).get("content") or "").strip()
        # Strip <think>...</think> reasoning blocks if user connects a reasoning model (e.g. deepseek-reasoner)
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        return content

    def _append_chat_log(self, session: str, line: str) -> None:
        with self._lock:
            arr = self._chat_logs.setdefault(session, [])
            arr.append(line[:220])
            if len(arr) > 14:
                del arr[:-14]

    def get_chat_history(self, session: str) -> list[str]:
        with self._lock:
            return list(self._chat_logs.get(session, ()))

    def reset_session_chat(self, session: str) -> None:
        with self._lock:
            self._chat_logs.pop(session, None)
            for key in list(self._private_logs):
                if key[0] == session:
                    del self._private_logs[key]

    def private_chat(
        self, *, session: str, card_id: str, message: str, speaker_seat: int = 0,
        memory_enabled: bool = True, snapshot: Mapping[str, Any] | None = None,
        pet_emotion: bool = False,
    ) -> dict[str, Any]:
        """Local owner's companion. No game seat, no team queue, no implicit fallback card."""
        card = self.library.get(card_id)
        if not card_id or card.card_id != card_id:
            return {"ok": False, "error": "unknown_card"}
        if not session.strip() or not message.strip():
            return {"ok": False, "error": "empty_dialogue"}
        key = (session, card_id)
        with self._lock:
            cfg = dataclasses.replace(self.config)
            if not cfg.llm_enabled:
                return {"ok": False, "error": "companion_not_configured"}
            log_lines = self._private_logs.setdefault(key, [])
            self._private_logs.move_to_end(key)
            while len(self._private_logs) > 64:
                self._private_logs.popitem(last=False)
            history = "\n".join(log_lines[-8:])
        memory = self.library.load_memory(card_id).to_prompt_text() if memory_enabled else ""
        prefix = card.build_static_persona_prefix(
            inject_sts2_lore=cfg.inject_sts2_lore, cross_run_memory=memory, private=True)
        brief = "当前没有可用的对局画面，请勿假定正在战斗。"
        if snapshot:
            brief = self.brief_builder.build_llm_battle_brief(
                session=session, bot_seats=[], speaker_seat=speaker_seat,
                speaker_name="玩家", client_team_snapshot=snapshot)
        turn = (
            f"{brief}\n你是玩家的私人陪伴角色，没有独立游戏席位。"
            "你可以聊天和讨论当前局面，不能通过聊天执行托管或其他游戏操作。"
            f"\n最近的私聊记录\n{history}\n玩家：{message.strip()[:500]}\n"
            "用一两句自然的话回复，不带名字前缀。"
        )
        try:
            if pet_emotion:
                turn += ("\n在正文前只写一个情绪标记，例如 [mood=shy]。"
                         "根据你此刻的情绪从 neutral 平静、happy 开心、curious 疑惑、shy 害羞、"
                         "sad 委屈、worried 担心中选一个。标记后直接写对白。")
            raw = self._transport(cfg, [
                {"role": "system", "content": prefix},
                {"role": "user", "content": turn},
            ]).strip()
            if pet_emotion:
                text, mood = _pet_reply(raw)
            else:
                text = _two_sentence_cap(raw)
        except Exception:
            # Never echo a provider response or personal prompt into shared logs.
            return {"ok": False, "error": "companion_unavailable"}
        if not text:
            return {"ok": False, "error": "empty_reply"}
        with self._lock:
            if self._private_logs.get(key) is not log_lines:
                return {"ok": False, "error": "dialogue_reset"}
            if memory_enabled and message.strip().startswith(("记住：", "记住:")):
                fact = message.strip()[3:].strip()[:120]
                if fact:
                    self.library.save_memory(card_id, highlight="玩家希望我记住 · " + fact)
            log_lines.extend(("玩家：" + message.strip()[:220], card.name + "：" + text))
            del log_lines[:-14]
        result = {"ok": True, "card_id": card_id, "name": card.name, "text": text}
        if pet_emotion:
            result["emotion"] = mood
        return result

    def chat(
        self,
        *,
        session: str,
        target_mode: str,
        bots: Sequence[Mapping[str, Any]],
        user_message: str = "",
        speaker_name: str = "房主",
        speaker_seat: int = 0,
        trigger_kind: str = "user_chat",
        target_seat: int | None = None,
        one_reply: bool = False,
        client_team_snapshot: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate targeted 1-on-1 reply or seat-ordered [全队] sequential replies (max 1 sentence per Bot).

        Each entry in ``bots`` describes an active Bot seat:
            ``{"seat": 1, "mode": 3, "card_id": "builtin_echo_defect", "bot_name": "艾可", "character": "DEFECT"}``
        where ``mode`` is:
            1 = 安静纯享 (silent)
            2 = 零成本本地快捷战术信号 (local RL signal)
            3 = 酒馆角色卡陪玩 (SillyTavern LLM persona)
        """
        base_session, _ = self.brief_builder.split_session_and_seat(session)
        with self._lock:
            cfg = dataclasses.replace(self.config)

        # Sort bots strictly by seat index ascending (2P -> 3P -> 4P)
        sorted_bots = sorted(
            [b for b in bots if isinstance(b, Mapping)],
            key=lambda item: int(item.get("seat", 1)),
        )
        if target_mode == "single" and target_seat is not None:
            active_bots = [b for b in sorted_bots if int(b.get("seat", -1)) == int(target_seat)]
        else:
            active_bots = list(sorted_bots)

        prompt_text = user_message.strip()
        if not prompt_text:
            if trigger_kind == "quick_ask_move":
                prompt_text = "这步你觉得该怎么打？给我分析一下胜率和最优动作。"
            elif trigger_kind == "quick_rate_pick":
                prompt_text = "快帮我锐评一下眼前的候选牌/遗物，拿哪张最赚？"
            elif trigger_kind == "quick_poke":
                prompt_text = "（戳了戳你）现在状态怎么样，跟我聊两句！"
            elif trigger_kind.startswith("event_"):
                prompt_text = f"（场上触发节点：{trigger_kind}，请结合当前战况简短冒一句符合人设的反应）"
            else:
                prompt_text = "现在局势怎么样？"

        if trigger_kind == "user_chat" and user_message.strip():
            self._append_chat_log(base_session, f"{speaker_seat + 1}P {speaker_name}: {user_message.strip()}")

        # Filter bots that can actually speak (mode 2 or mode 3)
        speaking_bots = [b for b in active_bots if int(b.get("mode", 3)) in (2, 3)]
        if not speaking_bots:
            return {"ok": True, "llm_used": False, "replies": []}

        if one_reply and target_mode == "team":
            # Prefer a speaking persona over a tactical signal for ordinary conversation.
            speaking_bots = [next((b for b in speaking_bots if int(b.get("mode", 3)) == 3), speaking_bots[0])]

        # Separate Mode-3 Tavern bots vs Mode-2 Local-Signal bots; if no API key, Mode-3 gracefully degrades to Mode-2!
        llm_ready = cfg.llm_enabled
        tavern_bots = [b for b in speaking_bots if int(b.get("mode", 3)) == 3 and llm_ready]
        local_bots = [b for b in speaking_bots if int(b.get("mode", 3)) == 2 or not llm_ready]

        replies_by_seat: dict[int, dict[str, Any]] = {}

        # 1) Mode-2 or Keyless Fallback bots -> instant 0ms local tactical signal
        for lb in local_bots:
            b_seat = int(lb.get("seat", 1))
            card = self.library.get(str(lb.get("card_id") or ""))
            b_name = str(lb.get("bot_name") or card.name or f"Bot {b_seat + 1}P")
            sig = self.brief_builder.build_local_tactical_signal(session=base_session, seat=b_seat)
            text = sig["signal"]
            if not llm_ready and int(lb.get("mode", 3)) == 3:
                text = f"{sig['signal']}（未配置 LLM API Key，当前使用本地战术信号）"
            replies_by_seat[b_seat] = {
                "seat": b_seat,
                "bot_name": b_name,
                "card_id": card.card_id,
                "voice_id": card.voice_id,
                "text": text,
                "is_local_signal": True,
            }

        # 2) Mode-3 Tavern Persona bots with LLM configured
        if tavern_bots:
            bot_seat_indices = [int(b.get("seat", 1)) for b in tavern_bots]
            brief_text = self.brief_builder.build_llm_battle_brief(
                session=base_session,
                bot_seats=bot_seat_indices,
                speaker_seat=speaker_seat,
                speaker_name=speaker_name,
                client_team_snapshot=client_team_snapshot,
            )
            recent_chat = "\n".join(self.get_chat_history(base_session)[-8:]) or "（暂无前序对话）"

            try:
                if len(tavern_bots) == 1:
                    tb = tavern_bots[0]
                    b_seat = int(tb.get("seat", 1))
                    card = self.library.get(str(tb.get("card_id") or ""))
                    b_name = str(tb.get("bot_name") or card.name)
                    # Never pass private card instructions, examples or memories to public chat.
                    sys_prompt = (
                        f"你在公共频道扮演队友「{b_name}」。说话风格：{card.public_style()}。"
                        "只依据当前提供的战况回答，缺少胜率或动作信息时不要捏造。"
                        + ("\n" + STS2_COMMON_SENSE_PROMPT if cfg.inject_sts2_lore else "")
                    )
                    max_rule = (
                        "请严格只回复 1 句简短口语台词（不超过 55 字）。"
                        if target_mode == "team" or trigger_kind.startswith("event_")
                        else "请用 1~2 句自然简练的口语台词回复（不超过 110 字），切勿长篇大论。"
                    )
                    user_turn = (
                        f"{brief_text}\n\n"
                        f"=== 本局近期聊天记录 ===\n{recent_chat}\n\n"
                        f"=== 当前互动请求 ===\n"
                        f"你当前处于 {b_seat + 1}P 座位。队友「{speaker_seat + 1}P {speaker_name}」对你说：{prompt_text}\n"
                        f"{max_rule} 直接输出你的角色台词本身，不要加名字前缀或引号。"
                    )
                    raw_out = self._transport(
                        cfg,
                        [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_turn},
                        ],
                    )
                    # Strip accidental leading "艾可：" prefix
                    raw_out = re.sub(rf"^{re.escape(b_name)}\s*[:：]\s*", "", raw_out.strip())
                    final_line = (
                        _one_sentence_cap(raw_out)
                        if (target_mode == "team" or trigger_kind.startswith("event_"))
                        else _two_sentence_cap(raw_out)
                    )
                    if final_line:
                        replies_by_seat[b_seat] = {
                            "seat": b_seat,
                            "bot_name": b_name,
                            "card_id": card.card_id,
                            "voice_id": card.voice_id,
                            "text": final_line,
                            "is_local_signal": False,
                        }
                else:
                    # [全队] Multi-Bot Seat-Ordered Sequential Replies (2P -> 3P -> 4P, max 1 sentence each, can react to previous bot!)
                    cards_meta: list[tuple[int, str, TavernCard]] = []
                    persona_blocks: list[str] = []
                    for tb in tavern_bots:
                        b_seat = int(tb.get("seat", 1))
                        card = self.library.get(str(tb.get("card_id") or ""))
                        b_name = str(tb.get("bot_name") or card.name)
                        cards_meta.append((b_seat, b_name, card))
                        persona_blocks.append(f"【{b_seat + 1}P 角色：{b_name}】{card.public_style()}")

                    order_desc = " -> ".join(f"{s + 1}P({n})" for s, n, _ in cards_meta)
                    sys_prompt = (
                        "你是《杀戮尖塔2》多人联机小队的多角色对话编导，需要根据每位 AI 队友各自绑定的酒馆角色卡人设与 RL 胜率简报，"
                        f"严格按照座位先后顺序（{order_desc}）依次生成各角色的发言。\n\n"
                        + "\n\n".join(persona_blocks)
                        + ("\n\n" + STS2_COMMON_SENSE_PROMPT if cfg.inject_sts2_lore else "")
                        + "\n\n【全队顺序接话铁律】\n"
                        "1. 必须按座位顺序先后发言；后发言的角色可以自然接前一位角色的话茬（赞同、吐槽或补充细节），营造真实队友默契感。\n"
                        "2. **每位角色严格只能说 1 句话（每句不超过 50 字）**，干脆利落绝不刷屏！\n"
                        "3. 战术判断必须 100% 遵循《实时战况与 RL 战术简报》中的 p_win 胜率与最优动作。\n"
                        "4. 输出格式严格为每行一位角色：`[2P] 台词内容`、`[3P] 台词内容`（使用对应座位号如 2P/3P/4P）。"
                    )
                    expected_tags = "\n".join(f"[{s + 1}P] （{n}的1句台词）" for s, n, _ in cards_meta)
                    user_turn = (
                        f"{brief_text}\n\n"
                        f"=== 本局近期聊天记录 ===\n{recent_chat}\n\n"
                        f"=== 全队频道提问 ===\n"
                        f"队友「{speaker_seat + 1}P {speaker_name}」对全队说：{prompt_text}\n"
                        f"请严格按以下座位顺序每人输出最多 1 句话：\n{expected_tags}"
                    )
                    raw_out = self._transport(
                        cfg,
                        [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": user_turn},
                        ],
                    )
                    parsed_by_p = self._parse_tagged_team_lines(raw_out, cards_meta)
                    for b_seat, b_name, card in cards_meta:
                        line = _one_sentence_cap(parsed_by_p.get(b_seat, ""))
                        if line:
                            replies_by_seat[b_seat] = {
                                "seat": b_seat,
                                "bot_name": b_name,
                                "card_id": card.card_id,
                                "voice_id": card.voice_id,
                                "text": line,
                                "is_local_signal": False,
                            }
            except Exception as e:
                log.warning("SpireMate LLM call failed (%s); degrading cleanly to local tactical signal", e)
                for tb in tavern_bots:
                    b_seat = int(tb.get("seat", 1))
                    card = self.library.get(str(tb.get("card_id") or ""))
                    b_name = str(tb.get("bot_name") or card.name)
                    sig = self.brief_builder.build_local_tactical_signal(session=base_session, seat=b_seat)
                    replies_by_seat[b_seat] = {
                        "seat": b_seat,
                        "bot_name": b_name,
                        "card_id": card.card_id,
                        "voice_id": card.voice_id,
                        "text": sig["signal"],
                        "is_local_signal": True,
                        "llm_error": str(e)[:160],
                    }

        ordered_replies = [replies_by_seat[k] for k in sorted(replies_by_seat)]
        for r in ordered_replies:
            self._append_chat_log(base_session, f"{int(r['seat']) + 1}P {r['bot_name']}: {r['text']}")

        return {
            "ok": True,
            "llm_used": bool(tavern_bots) and not any(r.get("llm_error") for r in ordered_replies),
            "target_mode": target_mode,
            "replies": ordered_replies,
        }

    @staticmethod
    def _parse_tagged_team_lines(
        raw_out: str,
        cards_meta: Sequence[tuple[int, str, TavernCard]],
    ) -> dict[int, str]:
        """Parse ``[2P] ...`` / ``2P: ...`` / ``角色名: ...`` lines in ascending seat order."""
        found: dict[int, str] = {}
        non_empty_lines = [ln.strip() for ln in raw_out.splitlines() if ln.strip()]
        for ln in non_empty_lines:
            matched = False
            for b_seat, b_name, _ in cards_meta:
                p_num = b_seat + 1
                pat = rf"^(?:\[{p_num}P\]|【{p_num}P】|{p_num}P|{re.escape(b_name)})\s*[:：\]】-]?\s*(.+)$"
                m = re.match(pat, ln, flags=re.IGNORECASE)
                if m and b_seat not in found:
                    # Also strip duplicate name prefix if `[2P] 艾可：...`
                    txt = re.sub(rf"^{re.escape(b_name)}\s*[:：]\s*", "", m.group(1).strip())
                    found[b_seat] = txt
                    matched = True
                    break
            if not matched and len(cards_meta) == len(non_empty_lines):
                # Positional fallback if model omitted tags
                idx = non_empty_lines.index(ln)
                seat_id = cards_meta[idx][0]
                if seat_id not in found:
                    found[seat_id] = ln
        return found
