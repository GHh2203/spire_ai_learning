using System;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateTheme;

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

    private void BuildSquad(Control parent)
    {
        _squad = new VBoxContainer { Name = "SquadPanel", Visible = false };
        parent.AddChild(_squad);
        _squad.AddThemeConstantOverride("separation", _t.Px(6));
        var header = _t.Row(_squad);
        _summary = _t.Text(header, "每名 Bot 占 1 席", 13, Jade, true, true);
        _add = _t.ActionButton(header, "Add", "＋ 新队友", () => EditSeat(0), false, 12);
        var slots = _t.Row(_squad);
        for (int i = 0; i < _slots.Length; i++)
        {
            int index = i;
            _slots[i] = _t.ActionButton(slots, "Slot" + i, "", () =>
            {
                if (index < _members.Count) EditSeat(_members[index].Id);
            }, true, 12);
            _slots[i].Visible = false;
        }
        var fields = _t.Row(_squad);
        OptionButton Picker(string id, string hint)
        {
            var b = new OptionButton { Name = id, TooltipText = hint, FitToLongestItem = false,
                FocusMode = Control.FocusModeEnum.None, ClipText = true, SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            _t.FontFor(b, 13);
            _t.Paint(b, false, Jade);
            fields.AddChild(b);
            return b;
        }
        _hero = Picker("Hero", "战斗职业");
        foreach (var caption in HeroNames) _hero.AddItem(caption);
        _persona = Picker("Persona", "绑定公共角色，不读取私聊记忆");
        _persona.ItemSelected += _ => ExplainSeat();
        _explanation = _t.Text(_squad, "", 12, Mist, wrap: true);
        var row = _t.Row(_squad);
        _remove = _t.ActionButton(row, "RemoveSeat", "移除", () =>
        {
            if (!_inRun && _editingBot != 0) RemoveRequested?.Invoke(_editingBot);
        }, false);
        _t.ActionButton(row, "TeamLibrary", "公共卡库", () => TavernRequested?.Invoke(), true, 12);
        _apply = _t.ActionButton(row, "ApplySeat", "加入小队", () =>
        {
            if (_inRun || (_editingBot == 0 && !_canAdd) || _hero.Selected < 0 || _persona.Selected < 0) return;
            int card = _persona.Selected - 1;
            if (card >= _publicCards.Count) return;
            SeatRequested?.Invoke(_editingBot, Heroes[_hero.Selected], card < 0 ? "" : _publicCards[card].Id);
        }, true);
        _t.Paint(_apply, true, Jade);
        EditSeat(0);
    }

    private void ToggleSquad()
    {
        if (!_host.Visible) return;
        if (_squad.Visible) { _squad.Visible = false; return; }
        ClosePersonal();
        _options.Visible = false;
        _squad.Visible = true;
        EditSeat(_canAdd || _members.Count == 0 ? 0 : _members[0].Id);
        TeamCardsRequested?.Invoke();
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
        _add.Disabled = !_canAdd;
        _add.Text = playing ? "已开局" : _canAdd ? "＋ 新队友" : "队伍已满";
        _summary.Text = $"{humans} 名玩家   ·   {_members.Count} 名 Bot";
        _battle.Text = $"战斗小队   {humans + _members.Count}/4";
        for (int i = 0; i < _slots.Length; i++)
        {
            var btn = _slots[i];
            btn.Visible = i < _members.Count;
            if (!btn.Visible) continue;
            var member = _members[i];
            btn.Text = $"{i + 1}  {member.Name}";
            btn.TooltipText = member.Name + (member.Card == "" ? " · 只战斗" : " · AI 陪玩");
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
    }

    private void EditSeat(ulong id)
    {
        _editingBot = id;
        var slot = _members.Find(m => m.Id == id);
        for (int i = 0; i < _members.Count && i < _slots.Length; i++)
            _t.Paint(_slots[i], id == _members[i].Id, Jade);
        int hero = id == 0 ? _members.Count % 5 : Array.IndexOf(Heroes, slot.Hero);
        _hero.Select(Math.Max(0, hero));
        _persona.Clear();
        _persona.AddItem("只战斗");
        int index = 0;
        foreach (var item in _publicCards)
        {
            bool bound = _members.Exists(m => m.Id != id && m.Card == item.Id);
            _persona.AddItem(item.Name + (bound ? " · 已入队" : " · 陪玩"));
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
        _apply.Disabled = _hero.Disabled || selected < 0 || selected > _publicCards.Count;
        _apply.Text = _inRun ? "已锁定" : _editingBot == 0 ? "加入小队" : "保存更改";
        _explanation.Text = _inRun ? "战斗编队已锁定，下一局可调整。" :
            _apply.Disabled ? "选择职业和互动方式后保存。" :
            selected > 0 ? "陪玩角色会在公共频道发言，私聊和记忆独立。" :
            _loadedTeam ? "只战斗不发言。选择公共角色可开启陪玩。" :
            "可先添加纯战斗 Bot，连接队伍服务后可绑定角色。";
    }
    public void SquadHint(string text) => _explanation.Text = text;
    public void FocusSeat(ulong id) { if (_members.Exists(m => m.Id == id)) EditSeat(id); }
}
