using System;
using System.Collections.Generic;
using System.Linq;
using Godot;
using SpireAdvisor.Ui;
using static SpireAdvisor.Ui.MateTheme;

public partial class Main : Node2D
{
    private readonly MateTheme _theme = new(1);
    private readonly string[] _scenes = { "单人", "我 + 2 AI", "3 人 + 1 AI", "模型错配", "离线" };
    private readonly List<(int, string)> _roster = new();
    private readonly List<Button> _tabs = new();
    private MateDock _dock = null!;
    private Hud _hud = null!;
    private Label _feedback = null!;
    private int _scene, _mode;
    private bool _microphone, _speech = true;
    private bool _testing;
    private Vector2 _dockPos = new(837, 182);
    private Vector2 _hudPos = new(175, 223);

    public override async void _Ready()
    {
        try
        {
            string[] args = OS.GetCmdlineUserArgs();
            if (args.Contains("--release-loop"))
            {
                await CheckReleaseLoop();
                GetTree().Quit();
                return;
            }
            Initialize();
            if (args.Contains("--test")) { _testing = true; await CheckView(); }
            if (args.Contains("--capture")) Capture();
            else if (_testing) GetTree().Quit();
        }
        catch (Exception e) { GD.PushError(e.ToString()); GetTree().Quit(1); }
    }
    private void Initialize()
    {
        Hud.BodyFont = new SystemFont { FontNames = new[] { "Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC" } };
        Hud.BoldFont = new SystemFont { FontNames = new[] { "Microsoft YaHei UI", "Microsoft YaHei", "Noto Sans CJK SC" }, FontWeight = 700 };
        var top = new HBoxContainer { Position = new Vector2(64, 36) };
        top.AddThemeConstantOverride("separation", 10);
        AddChild(top);
        _theme.Emblem(top, Gold);
        _theme.Text(top, "SpireMate", 23, Paper, true);
        _theme.Text(top, "   /   界面调试", 16, Mist);
        var tabs = new HBoxContainer { Position = new Vector2(472, 38) };
        tabs.AddThemeConstantOverride("separation", 7);
        AddChild(tabs);
        for (int i = 0; i < _scenes.Length; i++)
        {
            int id = i;
            Button b = _theme.ActionButton(tabs, "Scene" + i, _scenes[i], () => LoadScene(id), false, 14);
            b.CustomMinimumSize = new Vector2(94, 36); _tabs.Add(b);
        }
        var note = _theme.Text(this, "本地预览    /    模拟数据", 14, Mist, true);
        note.Position = new Vector2(1190, 45);
        var line = new ColorRect { Position = new Vector2(64, 104), Size = new Vector2(1312, 1), Color = new Color(Mist, .24f) };
        AddChild(line);
        _hud = new Hud(this, 1.08f, _hudPos, true, false);
        _hud.OpenSettings = () => Feedback("实机设置由 F11 打开。预览只切换界面状态，不会更改游戏配置。");
        var layer = new CanvasLayer { Layer = 92 };
        AddChild(layer);
        _dock = new MateDock(layer, 1.04f);
        _dock.OpenRequested += _dock.Show;
        bool memory = true, share = false;
        _dock.MemoryRequested += () => _dock.SetPreferences(memory = !memory, share);
        _dock.ShareRequested += () => _dock.SetPreferences(memory, share = !share);
        _dock.CardRequested += _ => _dock.SetPreferences(memory, share = false);
        _dock.ReloadRequested += () => Feedback("预览使用内置示例角色。");
        _dock.SetCards(MateDock.DefaultCard, new[] { (MateDock.DefaultCard, "艾可"), ("kahn", "卡恩") });
        _dock.ModeRequested += i => { _mode = i; _dock.SetMode(i); Feedback("已切换演示托管模式，不会控制游戏。"); };
        _dock.MicRequested += () => { _microphone = !_microphone; Voice(); Feedback("仅预览麦克风状态，不采集声音。"); };
        _dock.SpeechRequested += ToggleSpeech;
        _dock.SendRequested += msg =>
        {
            _dock.Post(_dock.Channel, 0, "我", _dock.Private ? "" : _dock.Target < 0 ? "全队" : $"@{_dock.Target + 1}P", msg);
            Reply("收到。先保留一点能量，再看下个行动。");
        };
        _dock.PromptRequested += q => Reply(q switch
        {
            "quick_ask_move" => "先把格挡补满，剩下的能量用来过牌。",
            "quick_rate_pick" => "这手牌能防住本轮，注意下回合的能量。",
            _ => "在呢！下一步你来决定。"
        });
        _dock.TavernRequested += () => Feedback("角色工坊连接游戏内的队友和角色卡服务。预览不读取本地角色卡或密钥。");
        var notes = new Dictionary<string, string>();
        _dock.NoteRequested += (id, seq, text) =>
        {
            if (text != null) notes[id] = text;
            _dock.ShowNote(id, seq, notes.GetValueOrDefault(id, ""), text != null);
        };
        _dock.TeamCardsRequested += () => _dock.SetTeamCards(new[] {
            (MateDock.DefaultCard, "艾可"), ("kahn","卡恩"), ("vale","薇尔") }, true);
        _dock.SeatRequested += (id, hero, card) =>
        {
            if (id == 0 && _demoSeats.Count == 3) return;
            string display = card switch { "kahn" => "卡恩", "vale" => "薇尔", MateDock.DefaultCard => "艾可",
                _ => MateDock.HeroNames[Array.IndexOf(MateDock.Heroes, hero)] + " Bot" };
            ulong key = id == 0 ? ++_demoKey : id;
            var entry = new MateDock.SeatInfo(key, hero, card, display);
            if (id == 0) _demoSeats.Add(entry);
            else _demoSeats[_demoSeats.FindIndex(x => x.Id == id)] = entry;
            SyncDemo();
            _dock.FocusSeat(key);
        };
        _dock.LobbyPickRequested += (id, hero) =>
        {
            var old = _demoSeats.Find(x => x.Id == id);
            var seat = new MateDock.SeatInfo(id == 0 ? ++_demoKey : id, hero, old.Card ?? "", hero);
            if (id == 0) _demoSeats.Add(seat);
            else _demoSeats[_demoSeats.FindIndex(x => x.Id == id)] = seat;
            SyncDemo();
        };
        _dock.RemoveRequested += id => { _demoSeats.RemoveAll(x => x.Id == id); SyncDemo(); };
        _feedback = _theme.Text(this, "", 15, Paper);
        _feedback.Position = new Vector2(110, 819);
        _feedback.Size = new Vector2(1220, 30);
        _feedback.HorizontalAlignment = HorizontalAlignment.Center;
        LoadScene(1);
        QueueRedraw();
    }
    private readonly List<MateDock.SeatInfo> _demoSeats = new();
    private ulong _demoKey;
    private void SyncDemo()
    {
        _roster.Clear();
        for (int i = 0; i < _demoSeats.Count; i++)
            if (_demoSeats[i].Card != "") _roster.Add((i+1, _demoSeats[i].Name));
        _dock.SetSquad(1, false, _demoSeats.Count < 3, _demoSeats);
        _dock.SetTargets(_roster);
        _dock.SetPublicAvailable(_demoSeats.Count > 0);
    }

    private void Feedback(string text) => _feedback.Text = text;
    private void Reply(string text)
    {
        if (_scene == 4) { _dock.Notice("当前离线，消息仅在预览中显示。"); return; }
        if (_dock.Private) { _dock.Post(_dock.Channel, -1, _dock.Partner, "", text); return; }
        if (_roster.Count == 0) { _dock.Notice("当前没有 AI 队友。点击「+ 队友」添加。"); return; }
        foreach (var (seat, name) in _roster)
            if (_dock.Target == -1 || _dock.Target == seat) { _dock.Post(MateDock.Team, seat, name, "", text); break; }
    }
    private void Voice(bool held = false) => _dock.SetVoice(_microphone, held, _speech);
    private void ToggleSpeech() { _speech = !_speech; Voice(); }
    private void LoadScene(int id)
    {
        _scene = id;
        for (int i = 0; i < _tabs.Count; i++) _theme.Paint(_tabs[i], id == i, Jade);
        _dock.SetRole(id != 2, id == 0);
        _dock.ResetRoom();
        _dock.SetPublicAvailable(id != 0);
        if (id != 0) ((Button)_dock.Panel.FindChild("Public", true, false)).EmitSignal(Button.SignalName.Pressed);
        _dock.Show(true);
        Voice();
        _dock.SetTargets(Array.Empty<(int, string)>());
        _roster.Clear();
        if (id == 2) _roster.Add((3, "星弦"));
        else if (id != 0) _roster.AddRange(new[] { (1, "艾可"), (2, "卡恩") });
        _demoSeats.Clear();
        foreach (var item in _roster)
        {
            int seat = item.Item1;
            _demoSeats.Add(new(++_demoKey, MateDock.Heroes[seat-1],
                seat == 1 ? MateDock.DefaultCard : seat == 2 ? "kahn" : "vale", item.Item2));
        }
        _dock.SetSquad(id == 2 ? 3 : 1, false, id != 2, _demoSeats);
        _dock.SetTargets(_roster);
        _dock.SetLink(MateLink.Resolve(id == 2, id != 4, "demo.pt", "DEFECT", id == 3 ? "IRONCLAD" : "DEFECT", "auto", null));
        _dock.Post(MateDock.DefaultCard, -1, "艾可", "", "来啦！今天也一起爬塔吧。");
        if (id == 0)
        {
            _dock.Post(_dock.Channel, 0, "我", "", "这回合先防守怎么样？");
            _dock.Post(_dock.Channel, -1, _dock.Partner, "", "好呀，先把格挡叠起来。还剩一点能量的话，咱们再过张牌看看？");
        }
        else if (id == 2)
        {
            _dock.SetPresence("1P  手动   ·   2P  仅战斗托管   ·   3P  手动");
            _dock.Post(MateDock.Team, 0, "阿青", "全队", "大家准备好了吗？");
            _dock.Post(MateDock.Team, 1, "我", "@星弦", "这回合能帮我补一点格挡吗？");
            _dock.Post(MateDock.Team, 3, "星弦", "", "交给我吧，你放心过牌。");
            _dock.Post(MateDock.Team, 2, "小北", "", "那我来收尾！");
        }
        else
        {
            _dock.Post(MateDock.Team, 0, "我", "全队", "这回合怎么配合？");
            _dock.Post(MateDock.Team, 1, "艾可", "", "我来补格挡。你先过牌，看看能不能多留一点能量。");
            _dock.Post(MateDock.Team, 0, "我", "@卡恩", "右侧目标交给你？");
            _dock.Post(MateDock.Team, 2, "卡恩", "", "包在我身上！");
        }
        _hud.SetVisible(id >= 3);
        ShowAdvice();
        Feedback("F4   收起 / 展开       ·       F7   数据详情       ·       F8   显示建议       ·       拖动面板标题调整位置");
    }
    private void ShowAdvice()
    {
        bool offline = _scene == 4, mismatch = _scene == 3;
        _hud.SetWarning(mismatch ? "角色与模型不匹配，已暂停自动托管。请在设置里切换模型。" : null, mismatch);
        _hud.SetModel(offline ? "离线" : _scene == 2 ? "房主转发" : "故障机器人   /   示例");
        _hud.SetContext("第 1 幕    /    第 2 层     ·     战斗    /    回合 1     ·     能量 3");
        _hud.SetStatus(offline ? "未连接推理服务。保留手动控制，等待重新连接。" : null);
        if (offline || mismatch) { _hud.ClearRows(); _hud.SetMetrics(null, null, null, null, null); return; }
        _hud.SetMetrics(.768, .926, .65, 41.4, 50);
        var rows = new[] { ("建立格挡", .437), ("集中攻击  ·  右侧", .263), ("补充手牌", .156), ("保留能量", .091), ("结束回合", .053) };
        _hud.SetRows(rows.Select((r, i) => new HudRow { Text = r.Item1, Prob = r.Item2, Best = i == 0, DeltaLogit = Math.Log(r.Item2 / .437) }).ToArray(),
            Array.Empty<HudRow>(), "", "示例策略分布    /    仅用于检查界面");
    }
    public override void _Process(double delta)
    {
        if (_dock != null && !_testing) _dock.Place(GetViewportRect().Size, true, _hud.Bounds, _dockPos);
    }
    public override void _UnhandledKeyInput(InputEvent e)
    {
        if (e is not InputEventKey k || k.Echo || _dock.IsTyping) return;
        if (k.Keycode == Key.F2) Voice(k.Pressed);
        if (!k.Pressed) return;
        switch (k.Keycode)
        {
            case Key.Tab when _dock.Panel.Visible: _dock.Cycle(); break;
            case Key.F3: ToggleSpeech(); break;
            case Key.F4: _dock.Show(!_dock.Panel.Visible); break;
            case Key.F7: _hud.ToggleDetail(); ShowAdvice(); break;
            case Key.F8: _hud.Toggle(); break;
            case Key.Escape: GetTree().Quit(); break;
        }
    }

    private async System.Threading.Tasks.Task CheckView()
    {
        async System.Threading.Tasks.Task Layout()
        {
            for (int pass = 0; pass < 4; pass++) await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
        }
        int n = 0;
        void Check(bool ok, string name) { if (!ok) throw new Exception(name); n++; }
        Button ButtonNamed(string name) => (Button)_dock.Panel.FindChild(name, true, false);
        void Click(string name) => ButtonNamed(name).EmitSignal(Button.SignalName.Pressed);
        Check(MateLink.Resolve(false, false, "", "", "", "", null).State == MateState.Offline, "offline");
        Check(MateLink.Resolve(true, false, "", "", "", "", null).State == MateState.Relay, "relay");
        Check(MateLink.Resolve(false, true, "x", "a", "b", "", null).State == MateState.Mismatch, "mismatch");
        Check(MateLink.Resolve(false, true, "x", "a", "a", "auto", null).State == MateState.Ready, "ready");
        Check(MateLink.Resolve(false, true, "", "", "", "", null).State == MateState.Waiting, "waiting");
        Check(MateLink.Resolve(false, true, "", "", "", "", "failure").State == MateState.Failed, "failed");
        Check(MateLink.Resolve(false, true, "x", "defect", "DEFECT", "manual", null).Caption.Contains("固定"), "case-insensitive character");
        for (int i = 0; i < _scenes.Length; i++)
        {
            LoadScene(i);
            await Layout();
            if (i == 3 || i == 4)
            {
                var label = (Label)FindChild(i == 3 ? "ModelWarning" : "LinkStatus", true, false);
                Check(label.IsVisibleInTree() && label.Size.Y > 12 && label.GetVisibleLineCount() > 0,
                    "unreadable HUD warning in scene " + i + " " + label.Size);
            }
            var area = new Rect2(Vector2.Zero, GetViewportRect().Size);
            _dock.Place(area.Size, true, _hud.Bounds, _dockPos);
            Check((!_hud.Visible || area.Encloses(_hud.Bounds)) && area.Encloses(_dock.Panel.GetGlobalRect())
                && !_hud.Bounds.Intersects(_dock.Panel.GetGlobalRect()), "scene geometry " + i);
        }
        _hud.SetWarning(new string('错', 600), true);
        await Layout();
        Check(_hud.Bounds.Size.Y < 540 && _hud.Bounds.Size.X < 640, "long warning");
        Check(MatePolicy.CanAdd(true, 1, 2) && !MatePolicy.CanAdd(true, 1, 3), "solo plus three");
        Check(MatePolicy.CanAdd(true, 3, 0) && !MatePolicy.CanAdd(true, 3, 1), "three plus one");
        Check(!MatePolicy.CanAdd(false, 1, 0) && !MatePolicy.CanAdd(true, 4, 0), "host gate");
        Check(MatePolicy.VisibleName(false, false, "secret") == "", "hidden identity");
        Check(MatePolicy.VisibleName(true, true, "bound") == "", "duplicate identity");
        Check(MatePolicy.VisibleName(true, false, "mate") == "mate", "shared name");
        LoadScene(0);
        Check(_dock.Private && !ButtonNamed("Public").IsVisibleInTree(), "solo private only");
        Check(!ButtonNamed("Mode2").IsVisibleInTree(), "settings closed");
        LoadScene(2);
        Click("More");
        Check(!ButtonNamed("Squad").IsVisibleInTree() && !ButtonNamed("Tavern").IsVisibleInTree(), "peer visibility");
        LoadScene(1);
        Check(ButtonNamed("Squad").IsVisibleInTree(), "host visibility");
        var editor = (LineEdit)_dock.Panel.FindChild("Message", true, false);
        var lines = _dock.Panel.FindChild("Feed", true, false).GetChild(0);
        var pacing = new SpireAdvisor.Multiplayer.BotPacing();
        Check(pacing.Begin(0, false, 130) == 130 && pacing.Begin(90, true, 130) == 130, "stable deadline");
        Check(!pacing.Expired(1399, 0) && pacing.Expired(1400, 0) && pacing.Starved(2400), "bounded wait");
        Check(!SpireAdvisor.Multiplayer.BotPacing.CanVote(7,1,1800,7,1,1000) &&
            SpireAdvisor.Multiplayer.BotPacing.CanVote(7,1,1800,7,2,1000) &&
            SpireAdvisor.Multiplayer.BotPacing.CanVote(7,1,1800,7,1,1801), "map vote dedup, floor and retry");
        Check(((TextureRect)_dock.Pill.GetChild(0)).Texture != null, "pet art embedded");
        Check(((TextureRect)_dock.Panel.GetParent().FindChild("portrait", true, false)).Texture != null, "portrait embedded");
        int publicCount = lines.GetChildCount();
        editor.Text = "public draft";
        Click("Private");
        Check(_dock.Private && editor.Text == "" && lines.GetChildCount() == 1, "private feed");
        editor.Text = "secret";
        _dock.Post(MateDock.Team, 2, "team", "", "delayed");
        Check(lines.GetChildCount() == 1, "public reply hidden");
        var picker = (OptionButton)_dock.Panel.FindChild("Partner", true, false);
        picker.Select(1); picker.EmitSignal(OptionButton.SignalName.ItemSelected, 1L);
        Check(_dock.Channel == "kahn" && editor.Text == "" && lines.GetChildCount() == 0, "different companion");
        picker.Select(0); picker.EmitSignal(OptionButton.SignalName.ItemSelected, 0L);
        Check(editor.Text == "secret", "private draft restored");
        Click("Public");
        Check(editor.Text == "public draft" && lines.GetChildCount() == publicCount + 1, "public draft restored");
        _dock.Post(MateDock.DefaultCard, -1, "partner", "", "private reply");
        Check(lines.GetChildCount() == publicCount + 1, "late private reply hidden");
        Click("Private");
        Check(lines.GetChildCount() == 2, "reply kept");
        _dock.ResetRoom();
        Check(_dock.Private && lines.GetChildCount() == 0 && editor.Text == "", "new room empty");
        Click("Public");
        Click("Channel2"); Check(_dock.Target == 2, "select buddy");
        _dock.Cycle(); Check(_dock.Target == -1, "cycle");
        Click("Channel1");
        _dock.SetTargets(new[] { (2, "long name / 超长队友名字测试") });
        Check(_dock.Target == -1, "lost target resets");
        Click("Mode1"); Check(_mode == 1, "combat toggle");
        Click("Mode2"); Check(_mode == 2, "full toggle");
        Click("Mode0"); Check(_mode == 0, "manual toggle");
        Click("Collapse"); Check(_dock.Pill.Visible && !_dock.Panel.Visible, "collapse");
        _dock.Pill.EmitSignal(Button.SignalName.Pressed); Check(_dock.Panel.Visible, "reopen");
        var input = (LineEdit)_dock.Panel.FindChild("Message", true, false);
        input.Text = "   测试   "; Click("Send"); Check(input.Text == "", "send");
        Click("Mic"); Check(_microphone, "mock voice");
        Click("Mic"); Click("Speech"); Check(!_speech, "mock narration"); Click("Speech");
        LoadScene(0);
        Click("Squad");
        Check(ButtonNamed("Add").IsVisibleInTree(), "host opens squad");
        Click("ApplySeat");
        Check(_demoSeats.Count == 1 && _roster.Count == 0, "silent bot not mentionable");
        var persona = (OptionButton)_dock.Panel.FindChild("Persona", true, false);
        persona.Select(1); persona.EmitSignal(OptionButton.SignalName.ItemSelected, 1L);
        Click("ApplySeat");
        Check(_demoSeats.Count == 1 && _roster.Count == 1, "binding reuses seat");
        Click("Add");
        Check(persona.IsItemDisabled(1), "duplicate role blocked");
        Click("ApplySeat"); Click("Add"); Click("ApplySeat");
        Check(_demoSeats.Count == 3 && ButtonNamed("Add").Disabled, "three bots");
        Click("Slot0");
        persona.Select(0); persona.EmitSignal(OptionButton.SignalName.ItemSelected, 0L);
        Click("ApplySeat");
        Check(_demoSeats.Count == 3 && _roster.Count == 0, "unbind keeps seat");
        Click("RemoveSeat");
        Check(_demoSeats.Count == 2 && !ButtonNamed("Add").Disabled, "slot reclaimed");
        Click("Squad");
        Click("Public");
        Click("Quick1");
        for (int i = 0; i < 70; i++) _dock.Add(1, "艾可", "", new string('长', 120));
        var feed = (ScrollContainer)_dock.Panel.FindChild("Feed", true, false);
        Check(feed.GetChild(0).GetChildCount() == 45, "bounded feed");
        _dock.SetTargets(new[] { (1, new string('星', 80)), (2, "卡恩"), (3, "星弦"), (4, "队友四") });
        _dock.VoiceHint(new string('麦', 200));
        await Layout();
        Check(_dock.Panel.Size.X <= 440 && _dock.Panel.Size.Y <= 610, "long chat and names " + _dock.Panel.Size);
        Check(feed.GetVScrollBar().MaxValue > feed.Size.Y, "overflow scroll");
        Click("Channel4"); Check(_dock.Target == 4, "fourth bot seat");
        Click("Channel0"); Check(_dock.Target == -1, "team channel");
        foreach (var v in new[] { new Vector2(1024, 600), new Vector2(1280, 720), new Vector2(1920, 1080), new Vector2(3840, 2160) })
        {
            foreach (bool playing in new[] { false, true })
            {
                var hud = new Rect2(v.X - 560, 60, 548, 418);
                _dock.Place(v, playing, hud);
                var box = _dock.Panel.GetGlobalRect();
                Check(new Rect2(Vector2.Zero, v).Encloses(box), "in bounds " + v + " " + box);
                if (playing) Check(!box.Intersects(hud), "clear of HUD " + v);
            }
        }
        _dock.VoiceHint("");
        LoadScene(1);
        input.GrabFocus();
        input.EmitSignal(Control.SignalName.GuiInput, new InputEventKey { Keycode = Key.Tab, Pressed = true });
        Check(_dock.Target == 1, "tab while typing");
        input.ReleaseFocus();
        _UnhandledKeyInput(new InputEventKey { Keycode = Key.Tab, Pressed = true });
        Check(_dock.Target == 2, "tab outside input");
        Click("ChatPartner");
        Check(_dock.Private && _dock.Panel.FindChild("PrivateSettings",true,false) is Control { Visible:true }, "personal editor");
        picker.Select(1); picker.EmitSignal(OptionButton.SignalName.ItemSelected, 1L);
        Check(_dock.MainCard == MateDock.DefaultCard && _dock.Partner == "卡恩", "guest chat keeps main");
        Click("Profile");
        var note = (LineEdit)_dock.Panel.FindChild("BondNote", true, false);
        note.Text = "only for Kahn";
        Click("SaveNote");
        Click("GoHome");
        Check(!note.IsVisibleInTree() && note.Text == "", "hide role notes on switch");
        Click("Profile");
        var nextNote = (LineEdit)_dock.Panel.FindChild("BondNote", true, false);
        Check(nextNote != note && nextNote.Text == "", "separate private memories");
        picker.Select(1); picker.EmitSignal(OptionButton.SignalName.ItemSelected, 1L);
        Click("Profile");
        Check(((LineEdit)_dock.Panel.FindChild("BondNote", true, false)).Text == "only for Kahn", "note restored");
        Click("Pin");
        Check(_dock.MainName == "卡恩", "explicit pin");
        picker.Select(0); picker.EmitSignal(OptionButton.SignalName.ItemSelected, 0L);
        Click("GoHome");
        Check(_dock.Channel == "kahn" && _dock.MainName == "卡恩", "return to main");
        Click("PrivatePrefs");
        var token = (LineEdit)_dock.Panel.FindChild("PrivateKey",true,false);
        Check(token.Secret, "masked key");
        _dock.PersonalStatus("https://example.org/v1", "test", true, true);
        string? sent = null;
        _dock.PrivateSaveRequested += (_, _, key) => sent = key;
        ((LineEdit)_dock.Panel.FindChild("PrivateUrl",true,false)).Text = "https://example.com/v1";
        Click("SavePrivate");
        Check(sent == "", "do not forward saved key to a different provider");
        Click("ChatPartner");
        input.GrabFocus();
        input.Text = "继续输入";
        input.EmitSignal(LineEdit.SignalName.TextSubmitted, input.Text);
        await Layout();
        Check(input.HasFocus() && input.Text == "", "typing after submit");
        _dock.Show(false);
        await Layout();
        Check(!_dock.IsTyping && _dock.Pill.Visible, "release when collapsed");
        LoadScene(0);
        _dock.Show(false);
        var lobby = _dock.Panel.GetParent().GetNode<PanelContainer>("LobbyBots");
        Button Quick(string name) => (Button)lobby.FindChild(name, true, false);
        void Hit(string name) => Quick(name).EmitSignal(Button.SignalName.Pressed);
        Check(!lobby.Visible, "outside lobby hidden");
        _dock.SetLobby(true);
        Check(Quick("LobbyAdd").IsVisibleInTree() && !_dock.Panel.Visible, "host can recruit with chat hidden");
        Hit("LobbyAdd");
        await Layout();
        Check(Quick("LobbyHero4").IsVisibleInTree(), "all classes exposed");
        Hit("LobbyHero4");
        Check(_demoSeats.Count == 1 && _demoSeats[0].Hero == "REGENT", "pick with two clicks");
        Hit("LobbySeat0"); Hit("LobbyHero2");
        Check(_demoSeats.Count == 1 && _demoSeats[0].Hero == "SILENT", "change in place");
        Hit("LobbyAdd"); Hit("LobbyHero1");
        Hit("LobbyAdd"); Hit("LobbyHero3");
        Check(_demoSeats.Count == 3 && Quick("LobbyAdd").Disabled, "quick roster full");
        Hit("LobbySeat1"); Hit("LobbyRemove");
        Check(_demoSeats.Count == 2 && !Quick("LobbyAdd").Disabled, "quick removal");
        Hit("LobbyAdd"); _dock.SetLobby(true, true); Hit("LobbyHero0");
        Check(_demoSeats.Count == 2 && Quick("LobbyAdd").Disabled, "host ready locks picks");
        _dock.SetLobby(false);
        Check(!lobby.Visible, "guest or game hides controls");
        _dock.Show(true);
        _dock.PrivateIssue("私聊未配置");
        Click("PrivateHelp");
        Check(ButtonNamed("TestPrivate").IsVisibleInTree(), "single-click private setup");
        _dock.PrivateIssue("");
        Click("ChatPartner");
        CheckReleaseAssembly();
        GD.Print($"UI_CHECKS_OK {n}");
    }
    // Exercise the actual release DLL in Godot without starting the game or
    // resolving its gameplay assemblies. The editor uses linked source instead.
    private void CheckReleaseAssembly()
    {
        string? file = System.Environment.GetEnvironmentVariable("SPIREMATE_TEST_DLL");
        if (string.IsNullOrEmpty(file)) return;
        var loader = System.Runtime.Loader.AssemblyLoadContext.GetLoadContext(typeof(Main).Assembly)!;
        var dll = loader.LoadFromAssemblyPath(System.IO.Path.GetFullPath(file));
        var type = dll.GetType("SpireAdvisor.Ui.MateDock", true)!;
        var layer = new CanvasLayer();
        AddChild(layer);
        object view = Activator.CreateInstance(type, layer, 1.0f)!;
        void Call(string name, params object[] args) => type.GetMethod(name)!.Invoke(view, args);
        Call("SetRole", false, false);
        Call("SetMode", 2);
        Call("Add", 1, "Test", "", "Windows smoke test");
        Call("Show", true);
        var panel = layer.GetNode<PanelContainer>("MateDock");
        ((Button)panel.FindChild("More", true, false)).EmitSignal(Button.SignalName.Pressed);
        if (!panel.IsVisibleInTree() || ((Button)panel.FindChild("Add", true, false)).IsVisibleInTree()
            || panel.FindChild("Feed", true, false).GetChild(0).GetChildCount() != 1)
            throw new Exception("Release DLL peer view failed");
        Call("Show", false);
        if (panel.Visible || !layer.GetNode<Button>("Open").Visible)
            throw new Exception("Release DLL collapse failed");
        layer.QueueFree();
        GD.Print("RELEASE_DOCK_OK");
    }
    private async void Capture()
    {
        try
        {
            string path = ProjectSettings.GlobalizePath("res://captures");
            System.IO.Directory.CreateDirectory(path);
            for (int i = 0; i < _scenes.Length; i++)
            {
                LoadScene(i);
                for (int j = 0; j < 7; j++) await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                var feed = (ScrollContainer)_dock.Panel.FindChild("Feed", true, false);
                GD.Print($"scene={i} hud={_hud.Bounds} dock={_dock.Panel.GetGlobalRect()} feed={feed.Size}");
                using Image img = GetViewport().GetTexture().GetImage();
                if (img.SavePng(path + "/scene-" + i + ".png") != Error.Ok) throw new Exception("PNG export failed");
            }
            LoadScene(0);
            foreach (string view in new[] { "personal", "pet", "squad", "lobby", "private" })
            {
                if (view == "personal")
                {
                    ((Button)_dock.Panel.FindChild("ChatPartner", true, false)).EmitSignal(Button.SignalName.Pressed);
                    _dock.PersonalStatus("https://example.com/v1", "demo", true, true);
                    ((Button)_dock.Panel.FindChild("Profile",true,false)).EmitSignal(Button.SignalName.Pressed);
                    ((LineEdit)_dock.Panel.FindChild("BondNote",true,false)).Text = "叫我队长，路线尽量稳一点。";
                }
                else if (view == "pet") _dock.Show(false);
                else if (view == "lobby")
                {
                    LoadScene(1);
                    _dock.Show(false);
                    _dockPos = new Vector2(1100, 162);
                    _dock.SetLobby(true);
                    ((Button)_dock.Panel.GetParent().FindChild("LobbyAdd", true, false)).EmitSignal(Button.SignalName.Pressed);
                }
                else if (view == "private")
                {
                    _dock.SetLobby(false);
                    _dockPos = new Vector2(837, 140);
                    LoadScene(0);
                    _dock.PrivateIssue("私聊未配置 · 点此设置私聊模型");
                    ((Button)_dock.Panel.FindChild("PrivateHelp", true, false)).EmitSignal(Button.SignalName.Pressed);
                    _dock.PersonalStatus("https://example.com/v1", "demo", false, false);
                }
                else
                {
                    LoadScene(1);
                    ((Button)_dock.Panel.FindChild("Squad", true, false)).EmitSignal(Button.SignalName.Pressed);
                    ((Button)_dock.Panel.FindChild("Slot0", true, false)).EmitSignal(Button.SignalName.Pressed);
                }
                for (int j = 0; j < 7; j++) await ToSignal(RenderingServer.Singleton, RenderingServer.SignalName.FramePostDraw);
                using Image img = GetViewport().GetTexture().GetImage();
                if (img.SavePng(path + "/" + view + ".png") != Error.Ok) throw new Exception("PNG export failed");
            }
            GD.Print("CAPTURES_OK");
            GetTree().Quit();
        }
        catch (Exception e) { GD.PushError(e.ToString()); GetTree().Quit(1); }
    }
    // Original mountain panorama for the test bench only. No game art is bundled.
    public override void _Draw()
    {
        var rand = new Random(4601);
        var sky = new[] { new Color("0d1628"), new Color("263755"), new Color("714e65"), new Color("f0a978") };
        DrawRect(new Rect2(0, 645, 2300, 430), sky[3]);
        for (int i = 0; i < 650; i++)
        {
            float v = 3 * i / 650f;
            DrawRect(new Rect2(0, i, 2300, 1), sky[(int)v].Lerp(sky[(int)v + 1], v % 1));
        }
        for (int i = 0; i < 170; i++)
        {
            var pt = new Vector2(rand.Next(1440), rand.Next(120, 465));
            DrawCircle(pt, .3f + rand.NextSingle(), new Color(Paper, rand.NextSingle() * .55f), true, -1, true);
        }
        Vector2 moon = new(374, 606);
        for (int r = 180; r > 62; r -= 4) DrawCircle(moon, r, new Color(Gold, .018f));
        DrawCircle(moon, 65, new Color("ffdfac"), true, -1, true);
        for (int i = 0; i < 6; i++)
        {
            float edge = 590 + i * 46;
            var color = new Color(new[] { "aa7380", "815471", "544264", "353653", "20263e", "101927" }[i]);
            var points = new List<Vector2> { new(0, 1600) };
            for (int x = 0; x <= 2304; x += 8)
            {
                float y = edge + 52 * Mathf.Sin(x * .007f + i * 1.9f) + 18 * Mathf.Sin(x * .032f + i) + 9 * rand.NextSingle();
                y += i < 3 ? Mathf.Max(0, 100 - Mathf.Abs(x - 374) * .48f) : 0;
                points.Add(new Vector2(x, y));
                if (i >= 3 && rand.NextSingle() < .6f)
                {
                    float ht = (i - 2) * (3 + rand.NextSingle() * 9);
                    DrawColoredPolygon(new Vector2[] { new(x - ht * .26f, y + 4), new(x, y - ht), new(x + ht * .26f, y + 4) }, color);
                }
            }
            points.Add(new Vector2(2304, 1600)); DrawColoredPolygon(points.ToArray(), color);
        }
        for (int i = 0; i < 140; i++) DrawRect(new Rect2(0, 760 + i, 2300, 1), new Color(Ink, i / 140f));
    }
}
