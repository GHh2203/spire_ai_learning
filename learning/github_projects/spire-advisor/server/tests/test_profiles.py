"""End-to-end private companion tests using a local deterministic transport."""
import sys
from pathlib import Path
import json, base64, struct, zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from companion_server import CompanionOnlyEngine

ECHO="builtin_echo_defect"
OTHER="mate_yuebai"
EXAMPLES=Path(__file__).resolve().parents[1]/"spiremate/examples"


def call(e,action,card=ECHO,op="spmt_profile",**fields):
    return e.handle_request(dict(id=11,op=op,card_id=card,action=action,**fields), b"")


def prepare(tmp_path):
    e=CompanionOnlyEngine(tmp_path)
    ai=e.spiremate_companion
    ai.update_config(dict(api_key="local-only"))
    prompts=[]
    def respond(cfg,messages):
        prompts.append(messages[0]["content"])
        return "收到。"
    ai._transport=respond
    return e,prompts


def test_alias_and_personality_are_independent(tmp_path):
    e,_=prepare(tmp_path)
    old=call(e,"get")
    assert call(e,"save",op="spmt_memory",bond_summary="偏爱篝火")["ok"]
    assert call(e,"rename",name="艾力")["ok"]
    assert call(e,"apply",path=str(EXAMPLES/"aili.json"))["ok"]
    assert call(e,"event",event="Rare",floor=8,memory_enabled=True)["text"].startswith("稀有牌！")
    e,prompts=prepare(tmp_path)
    assert call(e,"get")["name"]=="艾力"
    assert call(e,"send",op="spmt_private_chat",game="test",message="你好")["ok"]
    assert all(s in prompts[-1] for s in ("艾力","风铃修理师","偏爱篝火","第8层","铜片"))
    assert "艾可" not in prompts[-1] and "{{char}}" not in prompts[-1]
    assert call(e,"send",OTHER,op="spmt_private_chat",game="test",message="你好")["ok"]
    assert all(s not in prompts[-1] for s in ("艾力","偏爱篝火","第8层"))
    restored=call(e,"restore")
    assert restored["style"]==old["style"] and restored["name"]=="艾力"
    assert call(e,"get",op="spmt_memory")["memory"]["bond_summary"]=="偏爱篝火"


def test_opt_out_and_erase(tmp_path):
    e,p=prepare(tmp_path)
    def say(enabled,msg):
        assert call(e,"send",op="spmt_private_chat",game="private",message=msg,memory_enabled=enabled)["ok"]
    say(True,"记住：称我为旅人")
    say(False,"记住：喜欢咖啡")
    assert "旅人" not in p[-1]
    call(e,"event",event="Low",floor=21,memory_enabled=False)
    say(True,"晚安")
    assert "旅人" in p[-1] and "咖啡" not in p[-1] and "第21层" not in p[-1]
    assert call(e,"clear",op="spmt_memory")["ok"]
    say(True,"早上好")
    assert "旅人" not in p[-1]


def test_examples_and_errors(tmp_path):
    e,_=prepare(tmp_path)
    for f in EXAMPLES.glob("*.json"):
        assert call(e,"apply",preset=f.stem)["ok"]
        for key in ["Rare","Victory","Heal","Low","Worry"]:
            assert call(e,"event",event=key)["text"]==json.loads(f.read_text("utf8"))["data"]["extensions"]["spiremate"]["reactions"][key]
    before=call(e,"get")
    assert not call(e,"rename",name="月白")["ok"]
    assert not call(e,"rename",name=" ")["ok"]
    assert not call(e,"apply",preset="../notacard")["ok"]
    assert not call(e,"get","no-such-card")["ok"]
    invalid=tmp_path/"bad.json"
    invalid.write_text("{}")
    assert not call(e,"apply",path=str(invalid))["ok"]
    assert call(e,"get")==before


def test_metadata_and_new_import(tmp_path):
    e,_=prepare(tmp_path)
    card=tmp_path/"custom.json"
    card.write_text(json.dumps({"name":"花铃","personality":"认真","description":"{{char}}是园丁"}))
    png=tmp_path/"custom.png"
    part=b"tEXtchara\0"+base64.b64encode(card.read_bytes())
    png.write_bytes(b"\x89PNG\r\n\x1a\n"+struct.pack(">I",len(part)-4)+part+struct.pack(">I",zlib.crc32(part)))
    assert call(e,"apply",path=str(png))["style"]=="认真"
    k=call(e,"import",op="spmt_import_card",path=str(card))["card"]["card_id"]
    assert k!=ECHO and call(e,"rename",k,name="小花")["ok"]
    e,_=prepare(tmp_path)
    assert call(e,"get",k)["name"]=="小花"
    assert call(e,"get")["name"]=="艾可"


def test_events_cannot_displace_explicit_preferences(tmp_path):
    e,p=prepare(tmp_path)
    assert call(e,"send",op="spmt_private_chat",game="before",message="记住：最喜欢海盐糖")["ok"]
    for i in range(20):
        assert call(e,"event",event="Victory",floor=i,memory_enabled=True)["ok"]
    e,p=prepare(tmp_path)
    assert call(e,"send",op="spmt_private_chat",game="after",message="我喜欢什么")["ok"]
    assert "海盐糖" in p[-1] and "第19层" in p[-1]
    assert "第1层" not in p[-1]


def test_private_upload_does_not_overwrite_profiles(tmp_path):
    e,_=prepare(tmp_path)
    original=call(e,"get")
    data=dict(name="花铃",personality="活泼",card_id=ECHO)
    h=dict(op="spmt_import_card",filename="a.json")
    assert not e.handle_request(h,json.dumps(data).encode())["ok"]
    assert call(e,"get")==original
    data.pop("card_id")
    result=e.handle_request(h,json.dumps(data).encode())
    assert result["ok"] and result["op"]==h["op"]
    assert call(e,"get",result["card"]["card_id"])["name"]=="花铃"


def test_private_greetings_follow_alias(tmp_path):
    e,_=prepare(tmp_path)
    h={"op":"spmt_list_cards","names_only":True}
    assert all(set(row)=={"name","card_id"} for row in e.handle_request(h,b"")["cards"])
    call(e,"rename",name="艾力")
    call(e,"apply",preset="aili")
    cards=e.handle_request(dict(h,include_greeting=True),b"")["cards"]
    echo=next(c for c in cards if c["card_id"]==ECHO)
    assert "铃铛" in echo["greeting"] and echo["name"]=="艾力"
    assert "bond_summary" not in echo


def test_public_invite_is_a_separate_allowlist(tmp_path):
    from spiremate.tavern_card import TavernCardLibrary
    fields = dict(name="艾力", avatar="mini0", style="嘴硬心软")
    lib = TavernCardLibrary(tmp_path/"team")
    key = lib.save_team_profile(fields)
    assert key == lib.save_team_profile(fields)
    assert json.loads((tmp_path/"team"/"team_profiles"/(key+".json")).read_text("utf-8")) == fields
    loaded = TavernCardLibrary(tmp_path/"team").get(key)
    assert (loaded.name, loaded.public_avatar, loaded.public_style()) == ("艾力","mini0","嘴硬心软")
    assert not loaded.system_prompt and not loaded.lorebook_entries and not loaded.first_mes
    for bad in [dict(memory="私密"),dict(name="  "),dict(avatar="../photo"),dict(style="x"*61),dict(system_prompt="secret")]:
        try:
            lib.save_team_profile(dict(fields, **bad))
        except ValueError:
            continue
        raise AssertionError("unexpected public field accepted")
    assert lib.get(ECHO).name != "艾力"


def test_forget_only_selected_highlight_and_death_event(tmp_path):
    e = CompanionOnlyEngine(tmp_path)
    entry = call(e, "event", event="Down", floor=2, memory_enabled=True)
    assert entry["ok"] and "血量告急" not in entry["text"]
    op = "spmt_memory"
    state = call(e, "save", op=op, bond_summary="队长", highlight="玩家希望我记住 · 喜欢格挡")["memory"]
    down, wish = state["recent_highlights"]
    assert "倒下" in down
    assert not call(e, "forget", op=op, card=OTHER, highlight=wish)["ok"]
    assert call(e, "forget", op=op, highlight=down)["ok"]
    assert not call(e, "forget", op=op, highlight=down)["ok"]
    reloaded = CompanionOnlyEngine(tmp_path)
    record = call(reloaded, "get", op=op)["memory"]
    assert record["bond_summary"] == "队长" and record["recent_highlights"] == [wish]
