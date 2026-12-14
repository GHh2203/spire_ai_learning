using System;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    private sealed class Conversation
    {
        public string Draft = "";
        public readonly Queue<(int Seat, string Name, string Target, string Body)> Lines = new();
    }

    public const string Team = "";
    public const string DefaultCard = "builtin_echo_defect";
    private readonly Dictionary<string, Conversation> _feeds = new();
    private readonly List<(string Id, string Name)> _cards = new();
    private Button _privateTab = null!, _publicTab = null!, _memory = null!, _share = null!;
    private OptionButton _picker = null!;
    private Label _presence = null!;
    private string _card = DefaultCard;
    public string MainCard { get; private set; } = DefaultCard;
    public string MainName => _cards.Find(x => x.Id == MainCard).Name ?? "";
    private Button _pin = null!, _home = null!;
    public string Channel { get; private set; } = DefaultCard;
    public bool Private => Channel != Team;
    public string Partner => _cards.Find(x => x.Id == _card).Name ?? "";
    public event Action? ChannelChanged, ReloadRequested, MemoryRequested, ShareRequested;
    public event Action<string>? CardRequested;

    private void BuildChannels(Control stack, Control options)
    {
        var tabs = _t.Row(stack);
        _privateTab = _t.ActionButton(tabs, "Private", "私聊", () => Switch(_card));
        _publicTab = _t.ActionButton(tabs, "Public", "公共", () => Switch(Team));
        _picker = new OptionButton {
            Name = "Partner", FitToLongestItem = false, ClipText = true,
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, FocusMode = Control.FocusModeEnum.None
        };
        _t.FontFor(_picker, 13, true);
        _t.Paint(_picker, false, Lilac);
        tabs.AddChild(_picker);
        _picker.ItemSelected += i =>
        {
            if (i < 0 || i >= _cards.Count) return;
            SelectChat(_cards[(int)i].Id);
        };
        _privateHelp = _t.ActionButton(stack, "PrivateHelp", "", OpenPrivateSetup, true, 12);
        _t.Paint(_privateHelp, true, Gold);
        _privateHelp.Visible = false;
        _home = _t.ActionButton(tabs, "GoHome", "主伙伴", () => SelectChat(MainCard), false, 12);
        var personal = _t.Row(options);
        _memory = _t.ActionButton(personal, "Memory", "", () => MemoryRequested?.Invoke(), true, 12);
        _share = _t.ActionButton(personal, "Share", "", () => ShareRequested?.Invoke(), true, 12);
        _t.ActionButton(personal, "Reload", "刷新伙伴", () => ReloadRequested?.Invoke(), false, 12);
        _presence = _t.Text(options, "", 12, Mist, wrap: true);
        SetPresence("");
        SetPreferences(true, false);
    }

    public void SetPresence(string text)
    {
        _presence.Visible = text.Length > 0;
        _presence.Text = text;
    }

    public void SetPreferences(bool memory, bool share)
    {
        _memory.Text = memory ? "长期记忆 · 开" : "长期记忆 · 关";
        _share.Text = share ? "公开主伙伴名" : "隐藏主伙伴名";
        _t.Paint(_memory, memory, Lilac);
        _t.Paint(_share, share, Gold);
    }

    private void SelectChat(string id)
    {
        int index = _cards.FindIndex(c => c.Id == id);
        if (index < 0) return;
        _card = id;
        _picker.Select(index);
        Switch(id);
    }

    private void SetMain()
    {
        if (Partner.Length == 0 || !Private || _card == MainCard) return;
        MainCard = _card;
        CardRequested?.Invoke(MainCard);
        RefreshCompanion();
    }

    private void RefreshCompanion()
    {
        _pin.Text = _card == MainCard ? "我的主伙伴" : "设为主伙伴";
        _pin.Disabled = _card == MainCard || Partner.Length == 0;
        _home.Visible = Private && _card != MainCard;
        _home.TooltipText = "回到 " + MainName;
        _pet.TooltipText = Pill.TooltipText = (MainName.Length > 0 ? MainName : "主伙伴") + " · 点击私聊";
        ShowCompanionArt(Private ? _card : MainCard, MainCard);
        for (int i = 0; i < _cards.Count; i++)
        {
            var c = _cards[i];
            string label = (c.Id == MainCard ? "★ " : "") + (c.Name.Length == 0 ? "伙伴未连接" : c.Name);
            if (_picker.GetItemText(i) != label) _picker.SetItemText(i, label);
        }
    }

    public void SetCards(string id, IEnumerable<(string Id, string Name)> cards, string? open = null)
    {
        if (string.IsNullOrWhiteSpace(id)) id = DefaultCard;
        string active = open ?? (id == MainCard ? _card : id);
        MainCard = id;
        _cards.Clear();
        _picker.Clear();
        foreach (var card in cards)
        {
            if (string.IsNullOrWhiteSpace(card.Id) || string.IsNullOrWhiteSpace(card.Name)) continue;
            _picker.AddItem(card.Name);
            _cards.Add(card);
        }
        int index = _cards.FindIndex(c => c.Id == id);
        if (index < 0)
        {
            index = _cards.Count;
            _cards.Add((id, ""));
            _picker.AddItem("伙伴未连接");
        }
        int activeIndex = _cards.FindIndex(c => c.Id == active);
        if (activeIndex >= 0) index = activeIndex;
        _picker.Select(index);
        _card = _cards[index].Id;
        if (Private) Switch(_card);
        else RefreshCompanion();
    }

    public void SetPublicAvailable(bool available)
    {
        _publicTab.Visible = available;
        _share.Visible = available;
        if (!available && !Private) Switch(_card);
    }

    private Conversation Feed(string key)
    {
        if (!_feeds.TryGetValue(key, out var feed)) _feeds[key] = feed = new();
        return feed;
    }

    public void ResetRoom()
    {
        _feeds.Clear();
        _card = MainCard;
        _picker.Select(_cards.FindIndex(c => c.Id == _card));
        Channel = _card;
        ClosePersonal();
        _squad.Visible = false;
        Clear();
        Select(-1);
        SetPresence("");
        ChannelChanged?.Invoke();
        PaintChannel();
    }

    public void RestorePrivateDraft(string key, string text)
    {
        if (key == Team) return;
        if (key == Channel) RestoreDraft(text);
        else if (Feed(key).Draft.Length == 0) Feed(key).Draft = text;
    }

    public void RestoreDraft(string text)
    {
        if (_input.Text.Length == 0) _input.Text = text;
    }

    private void Switch(string key)
    {
        if (key == Team && !_publicTab.Visible) return;
        if (key != Channel)
        {
            CloseProfile();
            Feed(Channel).Draft = _input.Text;
            Channel = key;
            ChannelChanged?.Invoke();
            Clear();
            var feed = Feed(key);
            _input.Text = feed.Draft;
            foreach (var line in feed.Lines) Add(line.Seat, line.Name, line.Target, line.Body);
        }
        PaintChannel();
    }

    private void PaintChannel()
    {
        _t.Paint(_privateTab, Private, Lilac);
        _t.Paint(_publicTab, !Private, Jade);
        _picker.Visible = Private;
        _privateHelp.Visible = Private && !_credentials.Visible && _privateHelp.Text.Length > 0;
        RefreshCompanion();
        if (!Private) ClosePersonal();
        _channels.Visible = !Private;
        Select(Target);
    }

    public void Post(string key, int seat, string name, string target, string body)
    {
        var lines = Feed(key).Lines;
        lines.Enqueue((seat, name, target, body));
        if (lines.Count > 45) lines.Dequeue();
        if (key == Channel) Add(seat, name, target, body);
    }
}

internal static class MatePolicy
{
    public static bool CanAdd(bool host, int humans, int bots) =>
        host && humans >= 1 && humans <= 4 && bots >= 0 && bots < 4 - humans;

    public static string VisibleName(bool share, bool bound, string name) =>
        share && !bound && name.Length <= 24 && !name.Contains('\n') && !name.Contains('\r') ? name : "";
}
