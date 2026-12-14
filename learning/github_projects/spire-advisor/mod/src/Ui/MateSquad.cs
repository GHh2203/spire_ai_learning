using System;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    internal readonly record struct SeatInfo(ulong Id, string Hero, string Card, string Name, bool Signals = false);
    internal static readonly string[] Heroes = { "DEFECT", "IRONCLAD", "SILENT", "NECROBINDER", "REGENT", "RANDOM" };
    internal static readonly string[] HeroNames = { "故障机器人", "铁甲战士", "静默猎手", "亡灵契约师", "王权统帅", "随机职业" };
    private readonly List<(string Id, string Name)> _publicCards = new();
    private readonly List<SeatInfo> _members = new();
    private VBoxContainer _squad = null!;
    private Label _summary = null!, _explanation = null!;
    private Button _add = null!, _remove = null!, _apply = null!;
    private readonly Button[] _slots = new Button[3];
    private OptionButton _hero = null!, _persona = null!;
    private ulong _editingBot;
    private bool _canAdd = true, _inRun, _loadedTeam;
    private string _composition = "";
    public event Action? TeamCardsRequested;
    public event Action<ulong, string, string>? SeatRequested;
    public event Action<ulong>? RemoveRequested;

    private Button _join=null!;
    private Label _joinInfo=null!,_preview=null!;
    private bool _fromPartner;
    private string _inviting="";
    internal static string ShortName(string text)
    {
        if (string.IsNullOrWhiteSpace(text)) return "伙伴";
        int suffix=text.IndexOf(" (",StringComparison.Ordinal);
        return suffix>0 && text.EndsWith(")") ? text[..suffix] : text;
    }
    private static string HeroName(string hero)
    {
        int i=Array.IndexOf(Heroes,hero);
        return i<0?hero:HeroNames[i];
    }
    internal static string TeamName(string hero,string name,bool hasPersona)
    {
        string job=HeroName(hero);
        return hasPersona ? $"{ShortName(name)} · {job} (AI)" : $"{job} (AI)";
    }
    private static string SeatName(SeatInfo seat) =>
        TeamName(seat.Hero,seat.Name,seat.Card.Length>0);
    private void InviteState()
    {
        if(_join==null)return;
        bool present=_members.Exists(s=>s.Card==_card);
        _join.Visible=_host.Visible;
        _join.Disabled=!_host.Visible||_inRun||_lobbyLocked||present||!_canAdd||Partner.Length==0;
        _join.Text=present?"已在队伍中":_inRun?"已开局":!_canAdd&&_members.Count+_humans>=4?"队伍已满":"邀请一起爬塔";
        _joinInfo.Text=!_host.Visible?"只有房主能邀请 AI 队友。" :
            _inRun?"已开局，下一局可邀请伙伴一起爬塔。" :
            _lobbyLocked?"请先取消准备，再调整队伍。" :
            present?"队伍里的发言和你的个人对话分开。" :
            !_canAdd?"队伍最多 4 人，请先腾出一个名额。" :
            "作为 AI 队友占 1 个名额。个人对话和记忆不会带入队伍。";
    }
    private void InvitePartner()
    {
        InviteState();
        if(_join.Disabled)return;
        _fromPartner=true;
        _inviting=_card;
        SetPage(Page.Squad);
    }
    private void PrepareInvite(bool loaded)
    {
        if(_inviting.Length==0||_page!=Page.Squad)return;
        if(!loaded)
        {
            int preferred=Array.IndexOf(new[]{"builtin_echo_defect","builtin_kahn_ironclad","builtin_vale_silent",
                "builtin_morgan_necro","builtin_aurelia_regent"},_inviting);
            if(preferred>=0)_hero.Select(preferred);
        }
        string name=_cards.Find(c=>c.Id==_inviting).Name??"";
        int index=_publicCards.FindIndex(c=>c.Id==_inviting&&c.Name==name);
        if(loaded&&index>=0&&!_persona.IsItemDisabled(index+1)&&_editingBot==0)
        {
            _persona.Disabled=_inRun||!_canAdd||_lobbyLocked;
            _persona.Select(index+1);
            _inviting="";
            ExplainSeat();
            return;
        }
        _persona.Disabled=true;
        _apply.Disabled=true;
        _preview.Text="邀请 "+ShortName(name);
        _explanation.Text=!loaded?"正在查找队伍角色…":
            !_loadedTeam?"队伍服务未连接。连接后请返回伙伴页重试。" :
            index<0?"队伍角色库中没有匹配的角色。请单独导入同一张角色卡，或返回后在「AI 队友」中手动选择。":
            "这位伙伴已在队伍中。";
    }
    private void BuildSquad(Control parent)
    {
        _squad = new VBoxContainer { Name = "SquadPanel", Visible = false };
        parent.AddChild(_squad);
        _squad.AddThemeConstantOverride("separation", _t.Px(14));
        var header = _t.Row(_squad);
        _summary = _t.Text(header, "每位 AI 队友占 1 个名额", 13, Jade, true, true);
        _add = _t.ActionButton(header, "Add", "＋ 添加 AI 队友", () => { _inviting=""; EditSeat(0); }, false, 12);
        var slots = _t.Row(_squad);
        for (int i = 0; i < _slots.Length; i++)
        {
            int index = i;
            _slots[i] = _t.ActionButton(slots, "Slot" + i, "", () =>
            {
                if (index < _members.Count) { _inviting="";EditSeat(_members[index].Id); }
            }, true, 12);
            _slots[i].Visible = false;
        }
        Heading(_squad,"使用的职业");
        var fields = _squad;
        OptionButton Picker(string id, string hint)
        {
            var b = new OptionButton { Name = id, TooltipText = hint, FitToLongestItem = false,
                FocusMode = Control.FocusModeEnum.None, ClipText = true, SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            _t.FontFor(b, 19);b.CustomMinimumSize=_t.Size(0,48);
            _t.Paint(b, false, Jade);
            fields.AddChild(b);
            return b;
        }
        _hero = Picker("Hero", "战斗职业");
        foreach (var caption in HeroNames) _hero.AddItem(caption);
        Heading(_squad,"在队伍里聊天");
        _persona = Picker("Persona", "选择发言角色，不读取个人记忆");
        _persona.ItemSelected += _ => ExplainSeat();
        _hero.ItemSelected += _ => ExplainSeat();
        _preview=_t.Text(_squad,"",19,Jade,true,true);
        _preview.ClipText=true;
        _explanation = _t.Text(_squad, "", 16, Mist, wrap: true);
        var row = _t.Row(_squad);
        _remove = _t.ActionButton(row, "RemoveSeat", "移除", () =>
        {
            if (!_inRun && _editingBot != 0) RemoveRequested?.Invoke(_editingBot);
        }, false);
        _apply = _t.ActionButton(row, "ApplySeat", "加入小队", () =>
        {
            if (_apply.Disabled || _inviting.Length>0 || _lobbyLocked || _inRun || (_editingBot == 0 && !_canAdd) || _hero.Selected < 0 || _persona.Selected < 0) return;
            int card = _persona.Selected - 1;
            if (card >= _publicCards.Count) return;
            SeatRequested?.Invoke(_editingBot, Heroes[_hero.Selected], card < 0 ? "" : _publicCards[card].Id);
        }, true);
        _t.Solid(_apply,Jade);
        EditSeat(0);
    }

    public void SetSquad(int humans, bool playing, bool canAdd, IReadOnlyList<SeatInfo> roster)
    {
        string signature = $"{humans}|{playing}|{canAdd}|" + string.Join("|", roster);
        if (signature == _composition) return;
        _composition = signature;
        _inRun = playing;
        _canAdd = canAdd && !playing && humans + roster.Count < 4;
        _members.Clear();
        _members.AddRange(roster);
        _humans = humans;
        RefreshLobby();
        InviteState();
        _add.Disabled = !_canAdd;
        _add.Text = playing ? "已开局" : _canAdd ? "＋ 添加 AI 队友" : "队伍已满";
        _summary.Text = $"{humans} 名玩家   ·   {_members.Count} 名 AI 队友";
        _battle.TooltipText = $"队伍   {humans + _members.Count}/4";
        for (int i = 0; i < _slots.Length; i++)
        {
            var btn = _slots[i];
            btn.Visible = i < _members.Count;
            if (!btn.Visible) continue;
            var member = _members[i];
            var shortName=member.Card==""?HeroName(member.Hero):ShortName(member.Name);
            btn.Text = _members.Count==1?SeatName(member):shortName;
            btn.TextOverrunBehavior=TextServer.OverrunBehavior.TrimEllipsis;
            btn.TooltipText = SeatName(member) + (member.Card == "" ? " · 不发言" : " · 可聊天");
        }
        EditSeat(_members.Exists(m => m.Id == _editingBot) ? _editingBot :
            _canAdd || _members.Count == 0 ? 0 : _members[0].Id);
    }

    public void SetTeamCards(IEnumerable<(string Id, string Name)> cards, bool online)
    {
        _publicCards.Clear();
        _loadedTeam = online;
        foreach (var item in cards)
            if (item.Id != "" && item.Name != "" && !_publicCards.Exists(c => c.Id == item.Id))
                _publicCards.Add(item);
        int hero = _hero.Selected;
        EditSeat(_editingBot);
        if (hero >= 0) _hero.Select(hero);
        ExplainSeat();
        PrepareInvite(true);
    }

    private void EditSeat(ulong id)
    {
        _add.Visible=!_fromPartner || id!=0;
        _title.Text=_page==Page.Squad&&_fromPartner&&id==0?"邀请伙伴入队":_page==Page.Squad?"AI 队友":_title.Text;
        _editingBot = id;
        var slot = _members.Find(m => m.Id == id);
        for (int i = 0; i < _members.Count && i < _slots.Length; i++)
            _t.Paint(_slots[i], id == _members[i].Id, Jade);
        int hero = id == 0 ? _members.Count % 5 : Array.IndexOf(Heroes, slot.Hero);
        _hero.Select(Math.Max(0, hero));
        _persona.Clear();
        _persona.AddItem("不发言");
        int index = 0;
        foreach (var item in _publicCards)
        {
            bool bound = _members.Exists(m => m.Id != id && m.Card == item.Id);
            _persona.AddItem(item.Name + (bound ? " · 已入队" : ""));
            int n = _persona.ItemCount - 1;
            _persona.SetItemDisabled(n, bound);
            if (item.Id == slot.Card && !bound) index = n;
        }
        if (id != 0 && index == 0 && (slot.Card != "" || slot.Signals))
        {
            // Preserve a signal-only or offline binding until the host explicitly chooses a change.
            _persona.AddItem(slot.Signals ? "战术信号" : slot.Name + " · 待连接");
            index = _persona.ItemCount - 1;
            _persona.SetItemDisabled(index, true);
        }
        _persona.Select(index);
        _hero.Disabled = _persona.Disabled = _inRun || (id == 0 && !_canAdd);
        _remove.Visible = id != 0 && !_inRun;
        ExplainSeat();
    }

    private void ExplainSeat()
    {
        int selected = _persona.Selected;
        if(_inviting.Length>0){_apply.Disabled=true;_persona.Disabled=true;return;}
        _apply.Disabled = _hero.Disabled || _lobbyLocked || selected < 0 || selected > _publicCards.Count;
        _apply.Visible=!_inRun;
        _apply.Text = _editingBot == 0 ? "加入队伍" : "保存更改";
        string name=selected>0&&selected<=_publicCards.Count?_publicCards[selected-1].Name:
            _members.Find(m=>m.Id==_editingBot).Name??"";
        _preview.Text = _hero.Selected<0?"":TeamName(Heroes[_hero.Selected],name,selected>0&&name.Length>0);
        _preview.TooltipText=_preview.Text;
        _explanation.Text = _inRun ? "已开局，下一局可调整队伍。" :
            _lobbyLocked?"请先取消准备。" :
            _apply.Disabled ? "暂时无法修改，请检查队伍服务与空余名额。" :
            selected > 0 ? "会在队伍发言，不读取个人记忆。聊天角色不改变打法。" :
            _loadedTeam ? "独立打牌，不在队伍里发言。" :
            "可先加入不发言的队友。连接队伍服务后可选择聊天角色。";
    }
    public void SquadHint(string text) => _explanation.Text = text;
    public void FocusSeat(ulong id) { _inviting=""; if (_members.Exists(m => m.Id == id)) EditSeat(id); }
}
