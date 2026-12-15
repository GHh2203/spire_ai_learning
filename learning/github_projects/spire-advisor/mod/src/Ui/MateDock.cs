using System;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

// Plain Godot view. Its caller owns the session, networking, speech and config.
internal sealed partial class MateDock
{
    private readonly MateChatTheme _t;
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
    public bool IsTyping => (_active && _line.HasFocus()) || Panel.Visible && (Panel.GetViewport().GuiGetFocusOwner() is LineEdit edit && Panel.IsAncestorOf(edit));
    internal Rect2 HandExclusion {
        get {
            var area=Panel.Visible?Panel.GetGlobalRect():_strip.Visible?_strip.GetGlobalRect():Pill.Visible?Pill.GetGlobalRect():default;
            if(_portrait.Visible)area=area.Merge(_portrait.GetGlobalRect());
            if(_tip.Visible)area=area.Merge(_tip.GetGlobalRect());
            if(Pill.Visible && area.HasArea())area=area.Merge(Pill.GetGlobalRect());
            return area;
        }
    }
    public PanelContainer Panel { get; }
    public Button Pill { get; }
    public event Action<bool>? OpenRequested;
    public event Action? TavernRequested, MicRequested, SpeechRequested;
    public event Action<int>? ModeRequested;
    public event Action<string>? SendRequested, PromptRequested;

    public MateDock(Node layer, float scale)
    {
        _t = new MateChatTheme(scale);
        Pill = new Button { Name = "Open", Text = "", TooltipText = "打开聊天 · F4", Flat = true, FocusMode = Control.FocusModeEnum.None };
        _t.FontFor(Pill, 14, true);
        Pill.Pressed += SnowClick;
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
            CustomMinimumSize = _t.Size(496, 662),
            MouseFilter = Control.MouseFilterEnum.Stop
        };
        var shell = _t.Shell();
        Panel.AddThemeStyleboxOverride("panel", shell);
        Panel.MinimumSizeChanged += Panel.ResetSize;
        layer.AddChild(Panel);
        var stack = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        stack.AddThemeConstantOverride("separation", _t.Px(14));
        Panel.AddChild(stack);
        var head = _t.Row(stack, 10);
        head.CustomMinimumSize=_t.Size(0,60);
        _back=IconButton(head,"Back","back","返回",()=>SetPage(_page==Page.Menu?Page.Chat:_page==Page.Squad&&_fromPartner?Page.Partner:Page.Menu));
        _title=_t.Text(head,"设置",25,Paper,true,true);
        _avatar=Art(head,"snow",58,58);
        _avatar.MouseFilter=Control.MouseFilterEnum.Stop;
        _avatar.MouseDefaultCursorShape=Control.CursorShape.PointingHand;
        _avatar.TooltipText="打开酒馆 · 换伙伴或导入角色卡";
        _avatar.GuiInput+=ev=>{if(ev is InputEventMouseButton {Pressed:true,ButtonIndex:MouseButton.Left})SetPage(Page.Partner);};
        _identity=Column(head,0);_identity.SizeFlagsVertical=Control.SizeFlags.ShrinkCenter;
        _pickHere=_t.Row(_identity,4);
        _teamTitle=_t.Text(_pickHere,"队伍聊天",23,Paper,true,true);
        _role=_t.Text(_identity,"",16,Mist,false,true);
        _role.MouseFilter=Control.MouseFilterEnum.Pass;_role.MouseDefaultCursorShape=Control.CursorShape.Drag;
        _identity.MouseFilter=Control.MouseFilterEnum.Pass;
        _barTavern=_t.ActionButton(head,"MyTavern","酒馆",()=>SetPage(Page.Partner),false,18);
        _barTavern.SizeFlagsVertical=Control.SizeFlags.ShrinkCenter;
        _barTavern.TooltipText="选择伙伴、导入酒馆角色卡、查看陪伴档案";
        _t.Paint(_barTavern,true,Lilac);
        _gear=IconButton(head,"More","gear","设置",()=>SetPage(Page.Menu));
        IconButton(head,"Collapse","close","收起 · F4",()=>OpenRequested?.Invoke(false));
        head.MouseFilter=Control.MouseFilterEnum.Stop;
        head.MouseDefaultCursorShape=Control.CursorShape.Drag;
        head.GuiInput+=Drag;
        _chat=Column(stack,13);_chat.SizeFlagsVertical=Control.SizeFlags.ExpandFill;
        _book=new ScrollContainer{Name="SettingsBook",Visible=false,HorizontalScrollMode=ScrollContainer.ScrollMode.Disabled,
            SizeFlagsVertical=Control.SizeFlags.ExpandFill};
        stack.AddChild(_book);
        var book=Column(_book,12);
        _menu=Column(book,13);
        Entry(_menu,"ChatPartner","heart","酒馆","换伙伴、导入角色卡或查看陪伴档案",Lilac,()=>SetPage(Page.Partner));
        _host=_t.Row(_menu,0);
        _battle=Entry(_host,"Squad","bot","AI 队友","加入队伍独立打牌，每位占 1 个名额",Gold,()=>SetPage(Page.Squad));
        Entry(_menu,"Takeover","tune","我的托管","让 AI 操作我的角色，不增加队友",Blue,()=>SetPage(Page.Control));
        Entry(_menu,"PrivatePrefs","key","聊天设置","伙伴聊天模型与语音",Jade,()=>SetPage(Page.Model));
        Entry(_menu,"Preferences","star","显示与记忆","角色立绘、长期记忆与名字可见性",Lilac,()=>SetPage(Page.Options));
        BuildPersonal(book);
        BuildSquad(book);
        BuildLobby(layer);
        var options=_options=Column(book,12);
        options.Name="Options";
        Heading(options,"伙伴显示");
        _portraitButton=_t.ActionButton(options,"MateShowPortrait","显示角色立绘",TogglePortrait,true);ToggleSkin(_portraitButton,false);
        _teamSettings=_t.ActionButton(_squad,"Tavern","队伍酒馆 · 角色库与聊天模型",()=>TavernRequested?.Invoke(),true,16);
        Heading(options,"记忆与分享");
        BuildChannels(_chat,options);
        _t.Text(options,"关闭长期记忆后，伙伴聊天不再使用陪伴档案。",16,Mist,wrap:true);
        var control=_control=Column(book,16);
        Heading(control,"谁来操作我的角色？");
        var modes=_t.Row(control);
        string[] captions={"自己打牌","战斗托管","全程托管"};
        for(int i=0;i<3;i++){
            int id=i;
            _modes[i]=_t.ActionButton(modes,"Mode"+id,captions[id],()=>ModeRequested?.Invoke(id),true);
        }
        _modeHint=_t.Text(control,"",18,Paper,wrap:true);
        _t.Text(control,"仅控制你自己的角色，不占新的队伍名额。",16,Mist,wrap:true);
        _status=_t.Text(control,"",16,Mist,false,true);
        _status.MouseFilter=Control.MouseFilterEnum.Pass;
        _channels = _t.Row(_chat, 5);
        for (int i = 0; i < _targets.Length; i++)
        {
            int index = i;
            _targets[i] = _t.ActionButton(_channels, "Channel" + i, "", () =>
            {
                if (index <= _seats.Count) Select(index == 0 ? -1 : _seats[index - 1]);
            }, true);
        }
        var well = new PanelContainer { SizeFlagsVertical = Control.SizeFlags.ExpandFill, CustomMinimumSize = _t.Size(0, 146) };
        well.AddThemeStyleboxOverride("panel", _t.Box(new Color("f5ede3"), Colors.Transparent, 22, 13, 16));
        _chat.AddChild(well);
        EmptyState(well);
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

        var quick = _quick = _t.Row(_chat,5);_quick.Visible=false;
        string[] asks = { "问打法", "评手牌", "打招呼", "我防守", "集火" };
        string[] actions = { "quick_ask_move", "quick_rate_pick", "quick_poke", "这回合我来架盾抗伤！", "大家集中火力秒高威胁怪！" };
        for (int i = 0; i < asks.Length; i++)
        {
            int q = i;
            var b = _t.ActionButton(quick, "Quick" + i, asks[i], () =>
            {
                _quick.Visible=false;
                if (q < 3) PromptRequested?.Invoke(actions[q]); else SendRequested?.Invoke(actions[q]);
            }, true, 12);
            b.AddThemeColorOverride("font_color", q < 3 ? Blue : Gold);
        }
        var inputRow = _t.Row(_chat,9);
        IconButton(inputRow,"QuickMenu","bolt","快捷发言",()=>_quick.Visible=!_quick.Visible);
        _input = new LineEdit
        {
            Name = "Message",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = _t.Size(0, 56),
            KeepEditingOnTextSubmit = true,
            MaxLength = 500,
            ClearButtonEnabled = true, ExpandToTextLength = false
        };
        _t.FieldSkin(_input,20);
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
        var send = _send = _t.ActionButton(inputRow,"Send","发送",Submit,false,19);
        send.CustomMinimumSize = _t.Size(86,56);_t.Solid(send,Jade);
        Heading(_credentials,"语音");
        var audio = _t.Row(_credentials);
        _mic = _t.ActionButton(audio, "Mic", "", () => MicRequested?.Invoke(), true, 12);
        _tts = _t.ActionButton(audio, "Speech", "", () => SpeechRequested?.Invoke(), true, 12);
        _voiceHint = _t.Text(_chat, "", 16, Jade);
        _voiceHint.ClipText = true;
        _voiceHint.Visible = false;
        SetVoice(false, false, false);
        SetMode(0);
        SetTargets(Array.Empty<(int, string)>());
        SetCards(DefaultCard, new[] { (DefaultCard, "艾可") });
        SetRole(true);
        SetLink(MateLink.Resolve(false, false, "", "", "", "", null));
        SetupSnow(layer);
        SetPage(Page.Chat);
        Show(true);
    }

    public void Show(bool open)
    {
        SyncWhisper();
        bool carry=open && _active && _line.HasFocus();
        if(carry)_savedCaret=_line.CaretColumn;
        bool returning=!open && _compact && Private && Channel==MainCard && (_input.HasFocus()||_resumeInput);
        if(!open){
            if(returning)_savedCaret=_input.CaretColumn;
            if(!Private||Channel!=MainCard)_compact=false;
            _quick.Visible=false;
            _resumeInput=false;_editing=false;
            if(_input.HasFocus())_input.ReleaseFocus();
            if(_page!=Page.Chat)SetPage(Page.Chat);
        }
        Panel.Visible=open;Pill.Visible=!open;
        if(carry){
            _line.ReleaseFocus();
            Callable.From(()=>{if(GodotObject.IsInstanceValid(_input)&&_input.IsVisibleInTree()){
                _input.GrabFocus();_input.CaretColumn=_savedCaret;
            }}).CallDeferred();
        }
        _resumeStrip=returning;
        _portrait.Visible = open && _showPortrait && _page==Page.Chat;
        _dragging = false;
    }
    private Button _send=null!;
    private Label _modeHint=null!;
    private VBoxContainer _control=null!;
    private string _position="";
    private void Audience()
    {
        _role.Text=Private ? (_publicTab.Visible ? "仅自己可见" : "我的伙伴") :
            (_position+"  ·  全队可见");
        _send.Text=Private?"发送":"发到队伍";
        _send.CustomMinimumSize=_t.Size(Private?86:116,56);
    }
    public void SetMode(int mode)
    {
        mode = Math.Clamp(mode, 0, 2);
        if (_mode == mode) return;
        _mode = mode;
        _modeHint.Text = mode switch {
            1 => "AI 负责战斗出牌。路线、选牌和事件由你决定。",
            2 => "AI 接管出牌、路线和奖励等选择。选回「自己打牌」可结束托管。",
            _ => "由你操作，AI 队友仍会独立打牌。"
        };
        for (int i = 0; i < 3; i++) _t.Paint(_modes[i], mode == i, i == 2 ? Gold : Jade);
    }
    public void SetRole(bool host, bool solo = false)
    {
        string caption = host ? (solo ? "单人" : "房主") : "队员";
        if (_position == caption) return;
        _position=caption;
        _host.Visible = host;
        if (!host && _page==Page.Squad) SetPage(Page.Menu);
        _teamSettings.Visible = _teamLibrary.Visible = host;
        Audience();
        InviteState();
    }
    public void SetLink(MateLink link)
    {
        if (_shown == link) return;
        _shown = link;
        _status.Text = "●  战斗服务   " + link.Caption;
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
            b.Text = $"@{ShortName(name)}";
            b.TextOverrunBehavior=TextServer.OverrunBehavior.TrimEllipsis;
            b.TooltipText = $"队伍频道 · {seat + 1}P {name}";
        }
        _channels.Visible=!Private&&_seats.Count>0;
        Select(_seats.Contains(Target) ? Target : -1);
    }
    private void Select(int seat)
    {
        Target = seat;
        for (int i = 0; i <= _seats.Count; i++)
        {
            int id = i == 0 ? -1 : _seats[i - 1];
            _t.Paint(_targets[i], id == Target, i == 0 ? Gold : Seat(id));
            if (id == Target) _input.PlaceholderText = Private ? $"和{ShortName(Partner)}聊聊…" :
                id<0?"发给全队…":$"{_targets[i].Text} · 全队可见";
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
        _empty.Visible=false;
        _t.Text(_messages, text, 16, Mist, wrap: true);
        Trim();
    }
    public void Add(int seat, string name, string target, string body)
    {
        ChatLine(seat,name,target,body);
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
        _empty.Visible=true;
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
        float y = playing ? Math.Min(bottom,Math.Max(_t.Px(96),viewport.Y*.11f)) : Math.Min(bottom, 290 * _t.S);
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
        SnowLayout(playing,viewport,hud);
    }
}
