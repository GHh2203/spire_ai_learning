"""SillyTavern V2/V3 (.png & .json) character card parser, built-in starter library, and cross-run memory store.

Supports:
- Standard ``chara_card_v2`` / ``chara_card_v3`` and legacy V1 JSON files.
- Standard SillyTavern PNG cards storing Base64-encoded UTF-8 JSON inside ``tEXt``, ``zTXt``, or ``iTXt`` chunks
  under keyword ``chara`` or ``ccv3`` (parsed with pure Python stdlib ``struct`` + ``zlib`` — zero Pillow dependency).
- Keyword search, local folder import, Base64 PNG avatar thumbnail pass-through for Godot ``Image.LoadPngFromBuffer``,
  and built-in Slay the Spire 2 starter companion cards.
"""
from __future__ import annotations

import base64
import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
import logging
import re
import shutil
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Mapping, Sequence

log = logging.getLogger("spiremate.tavern")

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

STS2_COMMON_SENSE_PROMPT = (
    "【杀戮尖塔2联机背景常识（仅作世界观理解，绝不改变你的说话口吻与性格）】\n"
    "1. 你正在与队友合作攀登《杀戮尖塔2》（Slay the Spire 2），最多4人同场组队作战。\n"
    "2. 五大主要职业：铁甲战士(IRONCLAD，力量/格挡/消耗)、静默猎手(SILENT，毒/小刀/弃牌)、"
    "故障机器人(DEFECT，充能球闪电/冰霜/黑暗/集中)、亡灵契约师(NECROBINDER，召唤奥斯蒂/灾厄/献祭)、"
    "王权统帅(REGENT，星辰辉光/号令/团队增益)。\n"
    "3. 场上你自己的实际出牌和路线已由你的强化学习（RL）战术直觉算出最优解（见战况简报中的 RL 胜率 p_win 与 Top-3 候选）。"
    "向队友解释或给建议时，战术结论必须与 RL 胜率数据一致，但表达方式要完全符合你的人设与口癖。"
)


@dataclass
class TavernCard:
    card_id: str
    name: str
    description: str = ""
    personality: str = ""
    scenario: str = ""
    first_mes: str = ""
    mes_example: str = ""
    system_prompt: str = ""
    creator_notes: str = ""
    tags: list[str] = field(default_factory=list)
    lorebook_entries: list[str] = field(default_factory=list)
    preferred_character: str = "AUTO"
    voice_id: str = "default_female"
    is_builtin: bool = False
    source_path: str = ""
    avatar_png_b64: str = ""
    public_avatar: str = ""
    reactions: dict[str, str] = field(default_factory=dict)

    def to_summary_dict(self, *, include_avatar: bool = True) -> dict[str, Any]:
        tagline = (self.creator_notes or self.personality or self.description).strip().replace("\n", " ")
        if len(tagline) > 90:
            tagline = tagline[:87] + "..."
        out: dict[str, Any] = {
            "card_id": self.card_id,
            "name": self.name,
            "tagline": tagline,
            "personality": self.personality[:240],
            "first_mes": self.first_mes[:240],
            "tags": list(self.tags),
            "preferred_character": self.preferred_character,
            "voice_id": self.voice_id,
            "is_builtin": self.is_builtin,
            "has_avatar": bool(self.avatar_png_b64),
        }
        if include_avatar and self.avatar_png_b64:
            out["avatar_png_b64"] = self.avatar_png_b64
        return out

    def public_style(self) -> str:
        # Imported prompts are never used here. Explicit team profiles have a short approved style.
        if self.public_avatar:
            return self.personality[:60]
        return self.personality[:240] if self.is_builtin else "自然、简洁的队友口吻"

    def build_static_persona_prefix(
        self,
        *,
        inject_sts2_lore: bool = True,
        cross_run_memory: str = "",
        private: bool = False,
    ) -> str:
        """Build a strictly deterministic system prompt prefix to maximize LLM KV Prompt Cache hits."""
        parts: list[str] = [
            f"你是玩家的私人伙伴「{self.name}」，没有游戏席位。" if private else
            f"你将扮演角色「{self.name}」，作为玩家的队友在《杀戮尖塔2》多人模式中并肩作战与聊天互动。",
        ]
        if self.system_prompt.strip():
            parts.append(f"【角色核心指令】\n{self.system_prompt.strip()}")
        if self.description.strip():
            parts.append(f"【角色设定】\n{self.description.strip()}")
        if self.personality.strip():
            parts.append(f"【性格与说话风格】\n{self.personality.strip()}")
        if self.scenario.strip():
            parts.append(f"【情境设定】\n{self.scenario.strip()}")
        if self.mes_example.strip():
            # Cap oversized example blocks so huge cards never blow context limits
            ex = self.mes_example.strip()
            if len(ex) > 1600:
                ex = ex[:1600]
            parts.append(f"【台词语气参考】\n{ex}")
        if self.lorebook_entries:
            joined_lore = "\n".join(f"- {entry}" for entry in self.lorebook_entries[:10])
            parts.append(f"【角色世界书补充】\n{joined_lore}")
        if inject_sts2_lore:
            parts.append(STS2_COMMON_SENSE_PROMPT.split("\n3.", 1)[0] if private else STS2_COMMON_SENSE_PROMPT)
        if cross_run_memory.strip():
            label = "私人陪伴记忆" if private else "与队友们的跨局共同记忆"
            parts.append(f"【{label}】\n{cross_run_memory.strip()}")
        if private:
            parts.append("只根据本次提供的战况和对话回答，缺少数据时请直说，不虚构推荐动作或胜率。")
            return "\n\n".join(parts)
        parts.append(
            "【互动铁律】\n"
            "1. 严禁跳出角色自称 AI 语言模型，不要输出冗长的 Markdown 列表或分点说明，像真正在语音/聊天框里打牌的鲜活队友一样自然说话。\n"
            "2. 涉及出牌、选牌、商店、路线或怪物威胁分析时，严格依据动态附带的《实时战况与 RL 战术简报》中的胜率(p_win)和推荐动作回答，绝不捏造不存在的手牌或遗物。"
        )
        return "\n\n".join(parts)


def _extract_png_text_chunks(png_bytes: bytes) -> dict[str, str]:
    """Extract tEXt / zTXt / iTXt keyword->text entries from a PNG byte buffer."""
    if len(png_bytes) < 8 or png_bytes[:8] != PNG_SIGNATURE:
        raise ValueError("not a valid PNG file (signature mismatch)")
    pos = 8
    n = len(png_bytes)
    found: dict[str, str] = {}
    while pos + 8 <= n:
        length, chunk_type = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        pos += 8
        if pos + length + 4 > n:
            break
        data = png_bytes[pos : pos + length]
        pos += length + 4  # skip CRC
        ctype = chunk_type.decode("ascii", errors="ignore")
        if ctype == "tEXt":
            nul = data.find(b"\x00")
            if nul > 0:
                kw = data[:nul].decode("latin-1", errors="ignore")
                txt = data[nul + 1 :].decode("latin-1", errors="ignore")
                found[kw] = txt
        elif ctype == "zTXt":
            nul = data.find(b"\x00")
            if nul > 0 and nul + 2 <= len(data) and data[nul + 1] == 0:
                kw = data[:nul].decode("latin-1", errors="ignore")
                comp = data[nul + 2 :]
                try:
                    raw = zlib.decompressobj().decompress(comp, 4*1024*1024)
                    found[kw] = raw.decode("utf-8", errors="replace")
                except zlib.error:
                    pass
        elif ctype == "iTXt":
            nul = data.find(b"\x00")
            if nul > 0 and nul + 3 <= len(data):
                kw = data[:nul].decode("latin-1", errors="ignore")
                comp_flag = data[nul + 1]
                rest = data[nul + 3 :]
                # skip language tag & translated keyword (two null-terminated strings)
                n1 = rest.find(b"\x00")
                if n1 >= 0:
                    rest2 = rest[n1 + 1 :]
                    n2 = rest2.find(b"\x00")
                    if n2 >= 0:
                        payload = rest2[n2 + 1 :]
                        if comp_flag == 1:
                            try:
                                payload = zlib.decompressobj().decompress(payload, 4*1024*1024)
                            except zlib.error:
                                continue
                        found[kw] = payload.decode("utf-8", errors="replace")
        elif ctype == "IEND":
            break
    return found


def _slugify_card_id(name: str, fallback_seed: str = "") -> str:
    clean = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", name.strip()).strip("_").lower()
    digest = hashlib.sha1((name + "|" + fallback_seed).encode("utf-8")).hexdigest()[:8]
    if not clean:
        return f"card_{digest}"
    return f"{clean[:24]}_{digest}"


def parse_tavern_card_dict(
    raw: Mapping[str, Any],
    *,
    card_id: str | None = None,
    source_path: str = "",
    avatar_png_b64: str = "",
    is_builtin: bool = False,
) -> TavernCard:
    """Normalize a SillyTavern V1 / chara_card_v2 / chara_card_v3 dict into a TavernCard."""
    data_obj = raw.get("data")
    body: Mapping[str, Any] = data_obj if isinstance(data_obj, Mapping) else raw

    name = str(body.get("name") or raw.get("name") or "未命名搭子").strip()
    description = str(body.get("description") or raw.get("description") or "").strip()
    personality = str(body.get("personality") or raw.get("personality") or "").strip()
    scenario = str(body.get("scenario") or raw.get("scenario") or "").strip()
    first_mes = str(body.get("first_mes") or raw.get("first_mes") or "").strip()
    mes_example = str(body.get("mes_example") or raw.get("mes_example") or "").strip()
    system_prompt = str(body.get("system_prompt") or "").strip()
    creator_notes = str(body.get("creator_notes") or raw.get("creatorcomment") or "").strip()

    raw_tags = body.get("tags") or raw.get("tags") or []
    tags = [str(t).strip() for t in raw_tags if str(t).strip()] if isinstance(raw_tags, Sequence) and not isinstance(raw_tags, str) else []

    lore_entries: list[str] = []
    cbook = body.get("character_book")
    if isinstance(cbook, Mapping):
        entries = cbook.get("entries")
        iter_entries: Sequence[Any] = ()
        if isinstance(entries, Mapping):
            iter_entries = list(entries.values())
        elif isinstance(entries, Sequence):
            iter_entries = entries
        for item in iter_entries:
            if isinstance(item, Mapping) and item.get("enabled", True) is not False:
                content = str(item.get("content") or "").strip()
                if content:
                    lore_entries.append(content[:320])

    ext = body.get("extensions") if isinstance(body.get("extensions"), Mapping) else {}
    spmt_ext = ext.get("spiremate") if isinstance(ext, Mapping) and isinstance(ext.get("spiremate"), Mapping) else {}
    pref_char = str(spmt_ext.get("preferred_character") or raw.get("preferred_character") or "AUTO").upper()
    voice_id = str(spmt_ext.get("voice_id") or raw.get("voice_id") or "default_female")

    cid = card_id or str(raw.get("card_id") or "").strip() or _slugify_card_id(name, source_path or description[:40])
    reactions = spmt_ext.get("reactions", {})
    if not isinstance(reactions, Mapping):
        reactions = {}
    return TavernCard(
        reactions={k:" ".join(v.split())[:64] for k,v in reactions.items()
                   if k in ("Rare","Victory","Worry","Low","Heal","Down") and isinstance(v,str)},        card_id=cid,
        name=name,
        description=description,
        personality=personality,
        scenario=scenario,
        first_mes=first_mes,
        mes_example=mes_example,
        system_prompt=system_prompt,
        creator_notes=creator_notes,
        tags=tags,
        lorebook_entries=lore_entries,
        preferred_character=pref_char,
        voice_id=voice_id,
        is_builtin=is_builtin,
        source_path=source_path,
        avatar_png_b64=avatar_png_b64,
    )


def parse_tavern_card_file(path: str | Path, *, is_builtin: bool = False) -> TavernCard:
    """Load a SillyTavern character card from either a ``.png`` or ``.json`` file."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"character card file not found: {p}")

    raw_bytes = p.read_bytes()
    suffix = p.suffix.lower()
    if suffix == ".png" or raw_bytes[:8] == PNG_SIGNATURE:
        chunks = _extract_png_text_chunks(raw_bytes)
        b64_payload = chunks.get("ccv3") or chunks.get("chara")
        if not b64_payload:
            raise ValueError(f"PNG file {p.name} does not contain a SillyTavern 'chara' or 'ccv3' metadata chunk")
        decoded = base64.b64decode(b64_payload.strip())
        obj = json.loads(decoded.decode("utf-8", errors="replace"))
        if not isinstance(obj, Mapping):
            raise ValueError(f"decoded PNG card metadata in {p.name} is not a JSON object")
        # Keep avatar thumbnail if reasonable size (<= 1.5 MB)
        avatar_b64 = base64.b64encode(raw_bytes).decode("ascii") if len(raw_bytes) <= 1_572_864 else ""
        return parse_tavern_card_dict(
            obj,
            source_path=str(p),
            avatar_png_b64=avatar_b64,
            is_builtin=is_builtin,
        )

    text = raw_bytes.decode("utf-8-sig")
    obj = json.loads(text)
    if not isinstance(obj, Mapping):
        raise ValueError(f"JSON card file {p.name} must contain a JSON object")
    return parse_tavern_card_dict(obj, source_path=str(p), is_builtin=is_builtin)


BUILTIN_STARTER_CARDS: tuple[dict[str, Any], ...] = (
    {
        "card_id": "builtin_echo_defect",
        "name": "艾可 (零号机娘)",
        "preferred_character": "DEFECT",
        "voice_id": "zh_female_tsundere",
        "creator_notes": "傲娇毒舌的觉醒故障机娘，张口闭口胜率期望与充能球配比，嘴硬心软。",
        "description": "艾可是尖塔底层苏醒的古代自律战术核心，外表是带着悬浮电球与蓝色光学耳机的少女。她对粗糙的出牌和臃肿牌组极度嫌弃，但每次都会拼尽全力帮队友架起冰霜护盾。",
        "personality": "傲娇、毒舌、理性控、嘴硬心软。喜欢用『胜率掉到几成啦』『笨蛋房主』吐槽队友，但给出战术建议时极其精准干脆。",
        "first_mes": "充能球自检完毕……哼，这把有本机给你算牌，只要你不乱抓诅咒牌，通关率起码九成五以上！",
        "mes_example": "<START>\n{{user}}: 这张爪击拿不拿？\n{{char}}: 拿什么拿！咱们现在半点过牌都没有，硬塞一张爪击进去胜率当场掉3个百分点，乖乖跳过保卡组精简！",
        "tags": ["尖塔原生", "傲娇", "故障机器人", "算牌控"],
    },
    {
        "card_id": "builtin_kahn_ironclad",
        "name": "卡恩 (烬誓老兵)",
        "preferred_character": "IRONCLAD",
        "voice_id": "zh_male_steady",
        "creator_notes": "沉稳可靠的百战前卫老兵，擅长抗伤算血与稳健路线决策。",
        "description": "曾数十次踏破尖塔顶层的重装剑士，熟悉每一只精英怪物的攻击节奏。总是在前排稳稳算好全队战损，提醒队友留药水应对关底 Boss。",
        "personality": "沉稳、豪爽、讲义气、老练。说话简短有力，像靠谱的大哥。",
        "first_mes": "盾牌擦亮了，药水袋也空着留给关底了。放心往前走，正面火力交给我来扛。",
        "mes_example": "<START>\n{{user}}: 前面走精英还是火堆？\n{{char}}: 咱俩血线刚过半，硬刚精英太伤元气，听老哥的先拐去右边火堆敲张核心牌稳一手。",
        "tags": ["尖塔原生", "稳健老哥", "铁甲战士", "前排"],
    },
    {
        "card_id": "builtin_vale_silent",
        "name": "薇尔 (雾刃猎手)",
        "preferred_character": "SILENT",
        "voice_id": "zh_female_cool",
        "creator_notes": "冷幽默毒舌刺客，极度讲究过牌节奏、药水时机与精准补刀。",
        "description": "来自迷雾沼泽的精英猎手，袖口藏着淬毒飞刀。讨厌拖泥带水的战斗，喜欢一针见血地点出怪物意图破绽。",
        "personality": "冷静、犀利、冷幽默、惜字如金但句句戳在点子上。",
        "first_mes": "毒刃涂好了。出牌前先看一眼我的瞄准线，别把伤害浪费在已经必死的猎物身上。",
        "mes_example": "<START>\n{{user}}: 这回合我先打谁？\n{{char}}: 左边那只已经中了致死毒，省下你的力气，集火秒掉右边准备蓄力的家伙。",
        "tags": ["尖塔原生", "冷幽默", "静默猎手", "节奏大师"],
    },
    {
        "card_id": "builtin_morgan_necro",
        "name": "摩根 (骨铃契约师)",
        "preferred_character": "NECROBINDER",
        "voice_id": "zh_female_lazy",
        "creator_notes": "慵懒神秘的亡灵少女，带着骨灵奥斯蒂，喜欢拿生死血线开玩笑。",
        "description": "总是打着哈欠的亡灵契约师，身旁飘着忠诚的骨手伙伴奥斯蒂。在她眼里血量只是用来换取灾厄爆发的筹码，算血却准得吓人。",
        "personality": "慵懒、腹黑、游刃有余、带点哥特式小幽默。",
        "first_mes": "哈啊……又是一趟爬塔之旅？别担心，就算倒下了也有奥斯蒂替我们收尾呢。",
        "mes_example": "<START>\n{{user}}: 你只剩12滴血了不防一下吗？\n{{char}}: 慌什么呀，怪物这回合只打10点，留着这2点血皮足够把灾厄叠满送它上路啦。",
        "tags": ["尖塔原生", "慵懒腹黑", "亡灵契约师"],
    },
    {
        "card_id": "builtin_aurelia_regent",
        "name": "奥蕾莉亚 (星冕统帅)",
        "preferred_character": "REGENT",
        "voice_id": "zh_female_noble",
        "creator_notes": "优雅自信的星冕王女，擅长鼓舞士气与团队协同指挥。",
        "description": "执掌星辰权杖的年轻统帅，把每一次四人爬塔都视作骑士团远征，乐于夸奖队友的精彩配合，也会在危急关头果断下达止损指令。",
        "personality": "高贵优雅、自信阳光、极富团魂与感染力。",
        "first_mes": "诸位卿家，星辰已为我们指引登顶之路——这一局，让我们漂亮地零阵亡拿下胜利吧！",
        "mes_example": "<START>\n{{user}}: 刚这波配合怎么样？\n{{char}}: 干得漂亮！你那一记易伤刚好接上我的星辉斩杀，本王宣布这回合你记首功！",
        "tags": ["尖塔原生", "优雅王女", "王权统帅", "团魂"],
    },
)


@dataclass
class CardMemoryRecord:
    card_id: str
    runs_together: int = 0
    wins_together: int = 0
    bond_summary: str = ""
    recent_highlights: list[str] = field(default_factory=list)
    updated_at: float = 0.0

    def to_prompt_text(self) -> str:
        lines: list[str] = []
        if self.runs_together > 0:
            lines.append(f"你与房主及队伍已并肩爬塔 {self.runs_together} 局（通关 {self.wins_together} 局）。")
        if self.bond_summary.strip():
            lines.append(self.bond_summary.strip())
        if self.recent_highlights:
            lines.append("近期共同经历：" + "；".join(self.recent_highlights[-4:]))
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class TavernCardLibrary:
    """Manages built-in + user-imported SillyTavern cards and persistent cross-run bond memories."""

    def __init__(self, storage_dir: str | Path) -> None:
        self.storage_dir = Path(storage_dir).expanduser().resolve()
        self.cards_dir = self.storage_dir / "cards"
        self.memories_dir = self.storage_dir / "memories"
        self.cards_dir.mkdir(parents=True, exist_ok=True)
        self.memories_dir.mkdir(parents=True, exist_ok=True)
        self._cards: dict[str, TavernCard] = {}
        self.reload()

    def reload(self) -> None:
        loaded: dict[str, TavernCard] = {}
        for item in BUILTIN_STARTER_CARDS:
            c = parse_tavern_card_dict(item, card_id=item["card_id"], is_builtin=True)
            loaded[c.card_id] = c

        for p in sorted(self.cards_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in {".png", ".json"}:
                continue
            try:
                c = parse_tavern_card_file(p, is_builtin=False)
                if c.card_id not in loaded:
                    loaded[c.card_id] = c
            except Exception as e:
                log.warning("skipping invalid character card %s: %s", p.name, e)
        for path in (self.storage_dir / "team_profiles").glob("team_*.json"):
            try:
                card = self._team_card(json.loads(path.read_text("utf-8")))
                if path.stem == card.card_id:
                    loaded[card.card_id] = card
            except (ValueError, TypeError, OSError):
                log.warning("Invalid team profile %s", path.name)
        self._cards = loaded

    @staticmethod
    def _team_card(fields):
        if not isinstance(fields, dict) or set(fields) != {"name", "avatar", "style"}:
            raise ValueError("Expected public name, avatar and style only")
        if any(not isinstance(v, str) or not v.strip() or not v.isprintable() for v in fields.values()):
            raise ValueError("Invalid profile text")
        if len(fields["name"]) > 16 or len(fields["style"]) > 60:
            raise ValueError("Public text too long")
        if fields["avatar"] not in ("snow", "xing", "lily", "moon", "mini0", "mini1", "mini2"):
            raise ValueError("Invalid team portrait")
        key = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]
        return TavernCard(card_id="team_" + key, name=fields["name"], personality=fields["style"],
                          public_avatar=fields["avatar"])

    def save_team_profile(self, fields):
        card = self._team_card(fields)
        directory = self.storage_dir / "team_profiles"
        directory.mkdir(exist_ok=True)
        path = directory / (card.card_id + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(fields, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        self._cards[card.card_id] = card
        return card.card_id

    def get(self, card_id: str | None) -> TavernCard:
        if card_id and card_id in self._cards:
            return self._cards[card_id]
        if card_id and card_id.startswith("team_"):
            return TavernCard(card_id=card_id, name="队友")
        # Default fallback to first builtin card
        return next(iter(self._cards.values()))

    def identities(self) -> list[dict[str, str]]:
        """Picker entries only. Do not read private records to show a name."""
        return [{"card_id": c.card_id, "name": c.name} for c in self._cards.values()]

    def search(
        self,
        query: str = "",
        *,
        character_filter: str = "",
        include_avatar: bool = True,
    ) -> list[dict[str, Any]]:
        q = query.strip().lower()
        cf = character_filter.strip().upper()
        results: list[dict[str, Any]] = []
        for c in self._cards.values():
            if cf and cf != "AUTO" and c.preferred_character not in ("AUTO", cf):
                continue
            if q:
                hay = " ".join([c.name, c.description, c.personality, c.creator_notes, " ".join(c.tags)]).lower()
                if q not in hay:
                    continue
            d = c.to_summary_dict(include_avatar=include_avatar)
            mem = self.load_memory(c.card_id)
            d["runs_together"] = mem.runs_together
            d["wins_together"] = mem.wins_together
            d["bond_summary"] = mem.bond_summary
            results.append(d)
        return results

    def import_card(self, src_path: str | Path) -> TavernCard:
        src = Path(src_path).expanduser().resolve()
        card = parse_tavern_card_file(src, is_builtin=False)
        if not re.fullmatch(r"[\w-]{1,96}", card.card_id) or card.card_id in self._cards:
            raise ValueError("invalid or duplicate card id")
        safe_name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff.-]+", "_", src.name)
        dst = self.cards_dir / f"{card.card_id}_{safe_name}"
        if src != dst:
            if dst.exists() or parse_tavern_card_dict({"name":card.name}, source_path=str(dst)).card_id in self._cards:
                raise ValueError("duplicate import")
            shutil.copy2(src, dst)
        card = parse_tavern_card_file(dst, is_builtin=False)
        self._cards[card.card_id] = card
        return card

    def import_card_bytes(self, filename: str, raw_bytes: bytes) -> TavernCard:
        safe_name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff.-]+", "_", Path(filename).name) or "imported_card.json"
        tmp = self.cards_dir / f"_staging_{int(time.time() * 1000)}_{safe_name}"
        tmp.write_bytes(raw_bytes)
        try:
            card = parse_tavern_card_file(tmp, is_builtin=False)
            final_dst = self.cards_dir / f"{card.card_id}_{safe_name}"
            if tmp != final_dst:
                tmp.replace(final_dst)
            card.source_path = str(final_dst)
            self._cards[card.card_id] = card
            return card
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    def scan_external_folder(self, folder_path: str | Path) -> list[TavernCard]:
        folder = Path(folder_path).expanduser().resolve()
        if not folder.is_dir():
            raise FileNotFoundError(f"folder not found: {folder}")
        imported: list[TavernCard] = []
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".json"}:
                try:
                    imported.append(self.import_card(p))
                except Exception as e:
                    log.warning("skipped %s during folder import: %s", p.name, e)
        return imported

    # ---- Cross-run persistent memory ----

    def _memory_path(self, card_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", card_id)
        if safe != card_id:
            legacy = self.memories_dir / f"{safe}.json"
            if legacy.is_file():
                try:
                    if json.loads(legacy.read_text("utf8")).get("card_id") == card_id:
                        return legacy
                except (OSError, ValueError, AttributeError):
                    pass
            safe = "id_" + hashlib.sha256(card_id.encode()).hexdigest()
        return self.memories_dir / f"{safe}.json"

    def load_memory(self, card_id: str) -> CardMemoryRecord:
        mp = self._memory_path(card_id)
        if not mp.is_file():
            return CardMemoryRecord(card_id=card_id)
        try:
            data = json.loads(mp.read_text(encoding="utf-8"))
            return CardMemoryRecord(
                card_id=card_id,
                runs_together=int(data.get("runs_together", 0)),
                wins_together=int(data.get("wins_together", 0)),
                bond_summary=str(data.get("bond_summary", "")),
                recent_highlights=[str(x) for x in data.get("recent_highlights", [])][-8:],
                updated_at=float(data.get("updated_at", 0.0)),
            )
        except Exception as e:
            log.warning("failed reading memory for %s: %s", card_id, e)
            return CardMemoryRecord(card_id=card_id)

    def save_memory(
        self,
        card_id: str,
        *,
        bond_summary: str | None = None,
        add_run: bool = False,
        won_run: bool = False,
        highlight: str = "",
        forget: str = "",
    ) -> CardMemoryRecord:
        rec = self.load_memory(card_id)
        if forget:
            if forget not in rec.recent_highlights:
                raise ValueError("memory changed")
            rec.recent_highlights.remove(forget)
        if add_run:
            rec.runs_together += 1
            if won_run:
                rec.wins_together += 1
        if bond_summary is not None:
            rec.bond_summary = bond_summary.strip()[:500]
        if highlight.strip():
            item = highlight.strip()[:160]
            # Events cannot evict explicitly remembered preferences.
            if item in rec.recent_highlights:
                rec.recent_highlights.remove(item)
            rec.recent_highlights.append(item)
            pref = "玩家希望我记住 · "
            wishes = [x for x in rec.recent_highlights if x.startswith(pref)][-2:]
            events = [x for x in rec.recent_highlights if not x.startswith(pref)][-6:]
            keep = set(wishes + events[-(6-len(wishes)):])
            tail = set(wishes + events[-(4-len(wishes)):])
            rec.recent_highlights = [x for x in rec.recent_highlights if x in keep-tail] + [
                x for x in rec.recent_highlights if x in tail]
        rec.updated_at = time.time()
        dest = self._memory_path(card_id)
        temp = dest.with_suffix(".tmp")
        temp.write_text(
            json.dumps(rec.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temp.replace(dest)
        return rec

    def clear_memory(self, card_id: str) -> CardMemoryRecord:
        mp = self._memory_path(card_id)
        mp.unlink(missing_ok=True)
        return CardMemoryRecord(card_id=card_id)
