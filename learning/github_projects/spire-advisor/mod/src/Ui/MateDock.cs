using System;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateTheme;

namespace SpireAdvisor.Ui;

// Plain Godot view. Its caller owns the session, networking, speech and config.
internal sealed partial class MateDock
{
    private readonly MateTheme _t;
    private readonly Label _role, _status, _voiceHint;
    private readonly HBoxContainer _host, _channels;
    private readonly Button _mic, _tts;
    private readonly Button[] _modes = new Button[3];
    private readonly ScrollContainer _scroll;
    private readonly VBoxContainer _messages;
    private readonly LineEdit _input;
    private readonly List<int> _seats = new();
    private readonly Button[] _targets = new Button[5];
    private Vector2? _custom;
    private Vector2 _dragOffset;
    private bool _dragging;
    private MateLink? _shown;
    private int _mode = -1;
    private bool _wasAtEnd = true;
    public int Target { get; private set; } = -1;
    public bool IsTyping => Panel.Visible && (Panel.GetViewport().GuiGetFocusOwner() is LineEdit edit && Panel.IsAncestorOf(edit));
    public PanelContainer Panel { get; }
    public Button Pill { get; }
    public event Action<bool>? OpenRequested;
    public event Action? TavernRequested, MicRequested, SpeechRequested;
    public event Action<int>? ModeRequested;
    public event Action<string>? SendRequested, PromptRequested;

    public MateDock(Node layer, float scale)
    {
        _t = new MateTheme(scale);
        Pill = new Button { Name = "Open", Text = "", TooltipText = "打开聊天 · F4", Flat = true, FocusMode = Control.FocusModeEnum.None };
        _t.FontFor(Pill, 14, true);
        Pill.Pressed += () => { if (!_petMoved) { SelectChat(MainCard); OpenRequested?.Invoke(true); } };
        layer.AddChild(Pill);
        // Root buttons live on a canvas, not inside a layout container.
        Pill.CustomMinimumSize = _t.Size(106, 106);
        Pill.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
        Pill.GuiInput += MovePet;
        _pet = Art(Pill, "snow", 106, 106);
        _pet.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        if (_pet.Texture == null) Pill.Text = "聊天 · F4";
        Panel = new PanelContainer
        {
            Name = "MateDock",
            CustomMinimumSize = _t.Size(396, 530),
            MouseFilter = Control.MouseFilterEnum.Stop
        };
        var shell = _t.Shell();
        shell.BgColor = new Color("211f36fa");
        shell.BorderColor = new Color("a88daf");
        shell.SetCornerRadiusAll(_t.Px(20));
        Panel.AddThemeStyleboxOverride("panel", shell);
        Panel.MinimumSizeChanged += Panel.ResetSize;
        layer.AddChild(Panel);
        var stack = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        stack.AddThemeConstantOverride("separation", _t.Px(7));
        Panel.AddChild(stack);
        var head = _t.Row(stack, 8);
        var avatar = _avatar = Art(head, "snow", 44, 44);
        avatar.MouseFilter = Control.MouseFilterEnum.Stop;
        avatar.MouseDefaultCursorShape = Control.CursorShape.PointingHand;
        avatar.TooltipText = "显示或隐藏立绘";
        avatar.GuiInput += ev => { if (ev is InputEventMouseButton { Pressed: true, ButtonIndex: MouseButton.Left }) TogglePortrait(); };
        _t.Text(head, "SpireMate", 19, new Color("ffccdf"), true);
        _role = _t.Text(head, "", 12, Mist, false, true);
        var options = new VBoxContainer { Name = "Options", Visible = false };
        _t.ActionButton(head, "More", "设置", () => ToggleOptions(), false, 12);
        _t.ActionButton(head, "Collapse", "收起   F4", () => OpenRequested?.Invoke(false), false, 12);
        head.MouseFilter = Control.MouseFilterEnum.Stop;
        head.MouseDefaultCursorShape = Control.CursorShape.Drag;
        head.GuiInput += Drag;
        var actionsRow = _t.Row(stack);
        var chat = _t.ActionButton(actionsRow, "ChatPartner", "角色酒馆", TogglePersonal, true);
        _t.Paint(chat, true, Lilac);
        chat.TooltipText = "选角色、导入角色卡或配置私聊，不占战斗席位";
        _host = _t.Row(actionsRow, 5);
        _host.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _battle = _t.ActionButton(_host, "Squad", "战斗小队", ToggleSquad, true);
        _battle.TooltipText = "房主在开局前添加，占 1 个队伍席位";
        _t.Paint(_battle, true, Jade);
        _options = options;
        BuildPersonal(stack);
        BuildSquad(stack);
        BuildLobby(layer);
        stack.AddChild(options);
        var link = _t.Row(options);
        _status = _t.Text(link, "", 12, Mist, true, true);
        _status.MouseFilter = Control.MouseFilterEnum.Pass;
        _teamSettings = _t.ActionButton(link, "Tavern", "队伍与公共 API", () => TavernRequested?.Invoke(), false, 12);
        _t.ActionButton(link, "Portrait", "立绘", TogglePortrait, false, 12);
        _t.Rule(options);
        var modes = _t.Row(options);
        _t.Text(modes, "托管", 13, Mist, true);
        string[] captions = { "手动", "仅战斗", "全自动" };
        for (int i = 0; i < 3; i++)
        {
            int id = i;
            _modes[i] = _t.ActionButton(modes, "Mode" + id, captions[id], () => ModeRequested?.Invoke(id), true);
        }
        BuildChannels(stack, options);
        _channels = _t.Row(stack, 5);
        for (int i = 0; i < _targets.Length; i++)
        {
            int index = i;
            _targets[i] = _t.ActionButton(_channels, "Channel" + i, "", () =>
            {
                if (index <= _seats.Count) Select(index == 0 ? -1 : _seats[index - 1]);
            }, true);
        }
        var well = new PanelContainer { SizeFlagsVertical = Control.SizeFlags.ExpandFill, CustomMinimumSize = _t.Size(0, 146) };
        well.AddThemeStyleboxOverride("panel", _t.Box(new Color("18182a"), new Color("403957"), 14, 11, 12));
        stack.AddChild(well);
        _scroll = new ScrollContainer
        {
            Name = "Feed",
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
            VerticalScrollMode = ScrollContainer.ScrollMode.Auto,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill
        };
        well.AddChild(_scroll);
        _messages = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _messages.AddThemeConstantOverride("separation", _t.Px(10));
        _scroll.AddChild(_messages);
        var bar = _scroll.GetVScrollBar();
        bar.ValueChanged += _ => _wasAtEnd = bar.Value + bar.Page >= bar.MaxValue - 4;
        bar.Changed += () => { if (_wasAtEnd) _scroll.SetDeferred(ScrollContainer.PropertyName.ScrollVertical, (int)bar.MaxValue); };
        var quick = _t.Row(options, 5);
        string[] asks = { "问打法", "评手牌", "打招呼", "我防守", "集火" };
        string[] actions = { "quick_ask_move", "quick_rate_pick", "quick_poke", "这回合我来架盾抗伤！", "大家集中火力秒高威胁怪！" };
        for (int i = 0; i < asks.Length; i++)
        {
            int q = i;
            var b = _t.ActionButton(quick, "Quick" + i, asks[i], () =>
            {
                if (q < 3) PromptRequested?.Invoke(actions[q]); else SendRequested?.Invoke(actions[q]);
            }, true, 12);
            b.AddThemeColorOverride("font_color", q < 3 ? Blue : Gold);
        }
        var inputRow = _t.Row(stack);
        _input = new LineEdit
        {
            Name = "Message",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = _t.Size(0, 38),
            KeepEditingOnTextSubmit = true,
            MaxLength = 500,
            ClearButtonEnabled = true
        };
        _input.AddThemeStyleboxOverride("normal", _t.Box(new Color("18182a"), new Color("534767"), 12, 12, 5));
        _input.AddThemeStyleboxOverride("focus", _t.Box(Colors.Transparent, Jade, 8, 12, 5));
        _input.AddThemeColorOverride("font_placeholder_color", Mist);
        _input.AddThemeColorOverride("font_color", Paper);
        _t.FontFor(_input, 14);
        _input.TextSubmitted += _ => Submit();
        _input.FocusEntered += () => _editing = true;
        _input.FocusExited += () =>
        {
            if (!_editing || !Panel.Visible || Input.IsMouseButtonPressed(MouseButton.Left)
                || Input.IsKeyPressed(Key.Escape)) { _editing = false; return; }
            // Restore a dropped keyboard focus, but never steal it from another editor or dialog.
            Callable.From(() =>
            {
                if (!_editing || !GodotObject.IsInstanceValid(_input) || !_input.IsVisibleInTree()) return;
                var owner = _input.GetViewport().GuiGetFocusOwner();
                if (owner == null && !Input.IsMouseButtonPressed(MouseButton.Left) && _input.GetWindow().HasFocus())
                    _input.GrabFocus();
                else if (owner != _input) _editing = false;
            }).CallDeferred();
        };
        _input.GuiInput += e =>
        {
            if (e is InputEventKey { Pressed: true, Echo: false, Keycode: Key.Tab })
            {
                Cycle(); _input.AcceptEvent();
            }
        };
        inputRow.AddChild(_input);
        var send = _t.ActionButton(inputRow, "Send", "发送", Submit);
        send.CustomMinimumSize = _t.Size(64, 38);
        send.AddThemeStyleboxOverride("normal", _t.Box(Jade, Jade, 8));
        send.AddThemeColorOverride("font_color", Ink);
        var audio = _t.Row(options);
        _mic = _t.ActionButton(audio, "Mic", "", () => MicRequested?.Invoke(), true, 12);
        _tts = _t.ActionButton(audio, "Speech", "", () => SpeechRequested?.Invoke(), true, 12);
        _voiceHint = _t.Text(stack, "", 12, Jade);
        _voiceHint.ClipText = true;
        _voiceHint.Visible = false;
        SetVoice(false, false, false);
        SetMode(0);
        SetTargets(Array.Empty<(int, string)>());
        SetCards(DefaultCard, new[] { (DefaultCard, "艾可") });
        SetRole(true);
        SetLink(MateLink.Resolve(false, false, "", "", "", "", null));
        Show(true);
    }

    public void Show(bool open)
    {
        Panel.Visible = open; Pill.Visible = !open;
        if (!open)
        {
            _editing = false;
            if (_input.HasFocus()) _input.ReleaseFocus();
            ClosePersonal();
            _squad.Visible = false;
        }
        _portrait.Visible = open && _showPortrait;
        _dragging = false;
    }
    public void SetMode(int mode)
    {
        mode = Math.Clamp(mode, 0, 2);
        if (_mode == mode) return;
        _mode = mode;
        for (int i = 0; i < 3; i++) _t.Paint(_modes[i], mode == i, i == 2 ? Gold : Jade);
    }
    public void SetRole(bool host, bool solo = false)
    {
        string caption = host ? (solo ? "单人" : "房主") : "队员";
        if (_role.Text == caption) return;
        _host.Visible = host;
        if (!host) _squad.Visible = false;
        _teamSettings.Visible = host;
        _role.Text = caption;
    }
    public void SetLink(MateLink link)
    {
        if (_shown == link) return;
        _shown = link;
        _status.Text = "●  " + link.Caption;
        _status.TooltipText = link.Detail;
        _status.AddThemeColorOverride("font_color", link.State switch
        {
            MateState.Ready => Jade,
            MateState.Relay => Blue,
            MateState.Mismatch or MateState.Failed => Alert,
            _ => Gold
        });
    }
    public void SetVoice(bool mic, bool hold, bool tts)
    {
        _mic.Text = hold ? "正在听…" : mic ? "常开麦克风" : "按住 F2 说话";
        _mic.TooltipText = "点击切换常开麦克风";
        _tts.Text = tts ? "播报开启    F3" : "播报关闭    F3";
        _t.Paint(_mic, hold || mic, Jade);
        _t.Paint(_tts, tts, Blue);
    }
    public void VoiceHint(string hint)
    {
        if (_voiceHint.Text == hint) return;
        _voiceHint.Visible = !string.IsNullOrEmpty(hint);
        _voiceHint.Text = hint; _voiceHint.TooltipText = hint;
    }
    public void SetTargets(IReadOnlyList<(int Seat, string Name)> roster)
    {
        _seats.Clear();
        _targets[0].Text = "全队";
        for (int i = 1; i < _targets.Length; i++)
        {
            var b = _targets[i];
            b.Visible = i <= roster.Count;
            if (!b.Visible) continue;
            var (seat, name) = roster[i - 1];
            _seats.Add(seat);
            b.Text = $"@{name}";
            b.TooltipText = $"公共频道 · {seat + 1}P {name}";
        }
        Select(_seats.Contains(Target) ? Target : -1);
    }
    private void Select(int seat)
    {
        Target = seat;
        for (int i = 0; i <= _seats.Count; i++)
        {
            int id = i == 0 ? -1 : _seats[i - 1];
            _t.Paint(_targets[i], id == Target, i == 0 ? Gold : Seat(id));
            if (id == Target) _input.PlaceholderText = Private ? "悄悄说点什么…" : "公共频道   " + _targets[i].Text;
        }
    }
    public void Cycle()
    {
        if (Private) return;
        int next = _seats.IndexOf(Target) + 1;
        Select(next < _seats.Count ? _seats[next] : -1);
    }
    private void Submit()
    {
        string text = _input.Text.Trim();
        if (text.Length == 0) return;
        _input.Text = "";
        SendRequested?.Invoke(text);
        if (_input.IsVisibleInTree()) _input.GrabFocus();
    }

    public void Notice(string text)
    {
        _t.Text(_messages, text, 12, Mist, wrap: true);
        Trim();
    }
    public void Add(int seat, string name, string target, string body)
    {
        var row = _t.Row(_messages, 9);
        Color tint = seat < 0 ? Lilac : Seat(seat);
        if (seat < 0) Art(row, ArtName(_card), 36, 36);
        else
        {
            var badge = new PanelContainer { CustomMinimumSize = _t.Size(32, 32), SizeFlagsVertical = Control.SizeFlags.ShrinkBegin };
            badge.AddThemeStyleboxOverride("panel", _t.Box(Ink.Lerp(tint, .13f), new Color(tint, .5f), 16, 2, 1));
            row.AddChild(badge);
            var mark = _t.Text(badge, $"{seat + 1}P", 12, tint, true);
            mark.HorizontalAlignment = HorizontalAlignment.Center;
        }
        var stack = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        stack.AddThemeConstantOverride("separation", _t.Px(2));
        row.AddChild(stack);
        string clean = name.Replace("🤖", "").Trim();
        if (clean.StartsWith($"{seat + 1}P ")) clean = clean.Substring(3).Trim();
        var author = _t.Text(stack, (clean + "   " + target).Trim(), 13, tint, true, true);
        author.TooltipText = author.Text;
        var bubble = new PanelContainer();
        bubble.AddThemeStyleboxOverride("panel", _t.Box(new Color("26253c").Lerp(tint, .065f), Colors.Transparent, 12, 10, 7));
        stack.AddChild(bubble);
        _t.Text(bubble, body, 14, Paper, wrap: true);
        Trim();
    }
    private void Trim()
    {
        while (_messages.GetChildCount() > 45)
        {
            var old = _messages.GetChild(0);
            _messages.RemoveChild(old);
            old.QueueFree();
        }
    }
    public void Clear()
    {
        foreach (Node n in _messages.GetChildren()) { _messages.RemoveChild(n); n.QueueFree(); }
        _wasAtEnd = true;
        _input.Clear();
    }
    private void Drag(InputEvent e)
    {
        if (e is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            if (mb.DoubleClick) { _custom = null; _dragging = false; return; }
            _dragging = mb.Pressed;
            _dragOffset = Panel.Position - mb.GlobalPosition;
        }
        else if (_dragging && e is InputEventMouseMotion motion)
        {
            _custom = motion.GlobalPosition + _dragOffset;
        }
    }
    // Panel size is measured after Godot has applied font/locale minimums.
    public void Place(Vector2 viewport, bool playing, Rect2 hud, Vector2? demoPosition = null)
    {
        if (viewport.X < 1 || viewport.Y < 1) return;
        PlaceLobby(viewport, demoPosition.HasValue);
        Control c = Panel.Visible ? Panel : Pill;
        Vector2 size = c.Size;
        Vector2 corner = viewport - _t.Size(14, 14);
        float fit = Math.Min(1f, Math.Min((corner.X - 10) / Math.Max(1, size.X), (corner.Y - 10) / Math.Max(1, size.Y)));
        fit = Math.Max(.1f, fit);
        c.Scale = Vector2.One * fit;
        size *= fit;
        float x = playing ? corner.X - size.X : 16 * _t.S;
        float bottom = viewport.Y - size.Y - (playing ? 72 : 110) * _t.S;
        float y = playing ? bottom : Math.Min(bottom, 380 * _t.S);
        if (!Panel.Visible) y = playing ? 90 * _t.S : 380 * _t.S;
        var pos = new Vector2(x, y);
        if (playing && hud.HasArea() && new Rect2(pos, size).Intersects(hud.Grow(8)))
        {
            float below = hud.End.Y + 10;
            if (below + size.Y <= corner.Y) pos.Y = below;
            else
            {
                float leftGap = hud.Position.X - 24;
                float rightGap = viewport.X - hud.End.X - 24;
                float available = Math.Max(leftGap, rightGap);
                if (available > 0 && available < size.X)
                {
                    fit *= available / size.X;
                    c.Scale = Vector2.One * fit;
                    size = c.Size * fit;
                }
                pos.X = rightGap > leftGap ? corner.X - size.X : 12;
            }
        }
        if (demoPosition.HasValue) pos = demoPosition.Value;
        if (Panel.Visible && _custom.HasValue) pos = _custom.Value;
        if (!Panel.Visible && _petPosition.HasValue) pos = _petPosition.Value;
        c.Position = pos.Clamp(new Vector2(6, 6), (corner - size).Max(new Vector2(6, 6))).Round();
        PlacePortrait(c, size, viewport, hud, fit);
    }
}
