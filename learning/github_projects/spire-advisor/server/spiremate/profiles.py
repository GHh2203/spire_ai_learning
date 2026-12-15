"""Private aliases, replaceable character sheets and local game reactions."""
from __future__ import annotations
import dataclasses
import hashlib
import json
import logging
import tempfile
import re
from pathlib import Path

from .tavern_card import parse_tavern_card_file

EXAMPLES = Path(__file__).with_name("examples")
FIELDS = ("description", "personality", "scenario", "system_prompt", "first_mes",
          "mes_example", "creator_notes", "tags", "lorebook_entries", "reactions")
EVENTS = {
    "Victory": ("战斗胜利", "这回配合得还不错嘛。"),
    "Rare": ("获得稀有牌", "稀有牌！快让我看看。"),
    "Worry": ("在战斗中受伤", "被打到了？小心一点啦。"),
    "Down": ("战斗中倒下", "先歇一下吧，我陪你看队友打。"),
    "Low": ("战斗中生命告急", "血量告急，先保护好自己！"),
    "Heal": ("恢复生命", "好些了吧？我才没担心呢。"),
}


def short(name):
    return re.split(r"\s*[(（]", name, 1)[0].strip()


def source_card(path):
    path = Path(path)
    if path.suffix.lower() not in (".png", ".json") or path.stat().st_size > 16*1024*1024:
        raise ValueError("invalid file")
    card = parse_tavern_card_file(path)
    if not (card.personality or card.description or card.system_prompt):
        raise ValueError("missing persona")
    if sum(len(str(getattr(card, k))) for k in FIELDS) > 100_000:
        raise ValueError("large card")
    return card


class PrivateProfiles:
    def __init__(self, companion, directory):
        self.ai = companion
        self.library = companion.library
        self.folder = Path(directory) / "profiles"
        self.folder.mkdir(parents=True, exist_ok=True)
        self.samples = {key: source_card(EXAMPLES / (key+".json"))
                        for key in ("aili", "feixia", "qingyou", "yuebai")}
        for key in ("feixia", "qingyou", "yuebai"):
            cid = "mate_" + key
            self.library._cards[cid] = dataclasses.replace(
                self.samples[key], card_id=cid, source_path="", is_builtin=True)
        self.original = dict(self.library._cards)
        self.states = {}
        for cid in self.original:
            path = self.path(cid)
            state = {}
            try:
                if path.exists():
                    state = json.loads(path.read_text("utf8"))
                self.library._cards[cid] = self.effective(cid, state)
            except (ValueError, TypeError, AttributeError, KeyError, OSError):
                logging.warning("Unreadable private profile %s", path.stem)
                state = {}
            self.states[cid] = state

    def path(self, cid):
        return self.folder / (hashlib.sha256(cid.encode()).hexdigest()+".json")

    def effective(self, cid, state):
        base = self.original[cid]
        alias = state.get("alias") or base.name
        role = state.get("role", {})
        old = short(state.get("source", base.name))
        def render(value):
            if isinstance(value, list):
                return [render(x) for x in value]
            if isinstance(value, dict):
                return {k: render(v) for k,v in value.items()}
            if old and old != short(alias):
                value = value.replace(old, short(alias))
            return re.sub(r"\{\{(char|user)\}\}", lambda m:
                          short(alias) if m[1].lower()=="char" else "玩家",value,flags=re.I)
        fields = {k: render(role.get(k, getattr(base, k))) for k in FIELDS}
        return dataclasses.replace(base, name=alias, **fields)

    def forget_context(self, cid):
        for key in list(self.ai._private_logs):
            if key[1] == cid:
                del self.ai._private_logs[key]

    def change(self, header):
        action = header.get("action")
        cid = header["card_id"]
        state = self.states[cid].copy()
        current = self.library._cards[cid]
        if action == "event":
            key = header["event"]
            label, fallback = EVENTS[key]
            if header.get("memory_enabled") is True:
                floor = max(0, min(int(header.get("floor", 0)), 9999))
                line = (f"第{floor}层 · " if floor else "") + label
                recent = self.library.load_memory(cid).recent_highlights
                if not recent or line != recent[-1]:
                    self.library.save_memory(cid, highlight=line)
            return dict(text=current.reactions.get(key) or fallback)
        if action == "rename":
            name = header["name"].strip()
            if not re.fullmatch(r"[\w· .\-]{1,16}", name):
                return dict(ok=False, error="invalid_name")
            if any(short(card.name).casefold()==name.casefold()
                   for k,card in self.library._cards.items() if k!=cid):
                return dict(ok=False, error="name_taken")
            state["alias"] = name
        elif action == "apply":
            preset = header.get("preset")
            other = self.samples[preset] if preset else source_card(header["path"])
            state.update(source=other.name, role={k:getattr(other,k) for k in FIELDS})
        elif action == "restore":
            state.pop("source", None)
            state.pop("role", None)
        elif action != "get":
            raise ValueError("unknown action")
        card = self.effective(cid, state)
        if action != "get":
            dest = self.path(cid)
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, ensure_ascii=False), "utf8")
            tmp.replace(dest)
            self.states[cid] = state
            self.library._cards[cid] = card
            self.forget_context(cid)
        return dict(name=short(card.name), source=state.get("source", "初始设定"),
                    style=card.personality[:120], greeting=card.first_mes[:160])

    def dispatch(self, header, frame):
        op = header["op"]
        cid = header.get("card_id")
        with self.ai._lock:
            if op == "spmt_import_card":
                if frame:
                    suffix = Path(header.get("filename") or "card.png").suffix.lower()
                    if len(frame)>16*1024*1024 or suffix not in (".json",".png"):
                        raise ValueError("bad card")
                    with tempfile.TemporaryDirectory(dir=self.folder) as folder:
                        tmp = Path(folder) / ("upload"+suffix)
                        tmp.write_bytes(frame)
                        return self.dispatch(dict(op=op,path=str(tmp)), b"")
                if header.get("folder"):
                    folder = Path(header["folder"])
                    added = []
                    for path in sorted(folder.iterdir()):
                        if path.is_file() and path.suffix.lower() in (".json",".png"):
                            try:
                                result = self.dispatch(dict(op=op,path=str(path)), b"")
                                if "card" in result:
                                    result["card"].pop("avatar_png_b64",None)
                                    added.append(result["card"])
                            except (ValueError, OSError, AttributeError, TypeError):
                                continue
                    return dict(imported_count=len(added), cards=added)
                path = Path(header["path"]).resolve()
                card = source_card(path)
                if card.card_id in self.original or any(
                        short(c.name).casefold()==short(card.name).casefold()
                        for c in self.library._cards.values()):
                    return dict(ok=False, error="name_taken")
                card = self.library.import_card(path)
                self.original[card.card_id] = card
                self.states[card.card_id] = {}
                card = self.effective(card.card_id, {})
                self.library._cards[card.card_id] = card
                return dict(card=card.to_summary_dict(include_avatar=True))
            if cid not in self.original:
                return dict(ok=False, error="unknown_card")
            if op=="spmt_profile":
                return dict(card_id=cid, **self.change(header))
            action = header.get("action", "get")
            if action == "clear":
                rec = self.library.clear_memory(cid)
                self.forget_context(cid)
            elif action == "forget":
                item = header.get("highlight")
                if not isinstance(item, str) or not item:
                    return dict(ok=False, error="invalid_highlight")
                rec = self.library.save_memory(cid, forget=item)
                self.forget_context(cid)
            elif action == "save":
                rec = self.library.save_memory(cid, bond_summary=header.get("bond_summary"),
                    highlight=header.get("highlight") or "", add_run=header.get("add_run") is True,
                    won_run=header.get("won_run") is True)
            elif action == "get":
                rec = self.library.load_memory(cid)
            else:
                raise ValueError("unknown memory action")
            return dict(memory=rec.to_dict())
