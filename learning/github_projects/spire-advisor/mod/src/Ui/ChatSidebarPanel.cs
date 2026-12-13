using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Multiplayer;
using SpireAdvisor.Net;

namespace SpireAdvisor.Ui;

/// <summary>
/// Role-Adaptive Multiplayer & AI Bot Chat / Voice Sidebar (toggled via F4).
///
/// Implements all locked-in user UX specifications:
/// 1. Top Avatar Target Lock Bar (`[👥 全队]` + `[🤖 2P·角色A]` `[🤖 3P·角色B]` ...):
///    - Click an avatar OR press `Tab` to lock onto a single Bot or `[全队]`;
///    - Voice input (`F2` Push-to-Talk & Sidebar `[🎤]` Toggle) binds automatically to the currently locked target;
///    - In `[全队]` mode, Bots reply sequentially in ascending seat order (2P -> 3P -> 4P), max 1 sentence each,
///      revealed smoothly with staggered timing and sequential non-overlapping TTS audio!
/// 2. Voice Controls:
///    - Hold `F2` = Push-to-Talk (press to speak, release to transcribe & send);
///    - Click Sidebar `[🎤 语音常开]` = Hands-free continuous VAD toggle;
///    - Press `F3` or Click Sidebar `[🔊 语音播报]` = Toggle per-character sequential TTS playback.
/// 3. Host vs. Connected Teammate Client UI Adaptation:
///    - Host sees `[🤖 AI队友 & 酒馆工坊]` + Character Select Lobby `[➕ 一键加 AI 队友]` quick bar;
///    - Connected Teammate Client automatically hides Host-only Bot/API config buttons and shows a clean client view
///      with their own 3-tier AI Takeover selector (`手动` / `半自动(仅战斗)` / `全自动`) + synced team/Bot chat & voice.
/// </summary>
public sealed class ChatSidebarPanel : IDisposable
{
    private sealed class StaggeredBubble
    {
        public double ShowAtSec;
        public int Seat;
        public string Sender = "";
        public string TargetHint = "";
        public string Text = "";
        public string WavB64 = "";
        public bool BroadcastToPeers;
    }

    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly AdvisorClient _client;
    private readonly TavernManagerPanel _tavernManager;
    private readonly VoiceRecorderAndPlayer _voice;
    private readonly string _sessionId;
    private readonly float _scale;

    private readonly CanvasLayer _layer;
    private readonly Button _collapsedPillBtn;
    private readonly PanelContainer _sidebarPanel;
    private readonly Label _roleBadgeLabel;
    private readonly HBoxContainer _hostManageRow;
    private readonly Button[] _takeoverBtns = new Button[3];
    private readonly HBoxContainer _targetAvatarsRow;
    private readonly Button _micToggleBtn;
    private readonly Button _ttsToggleBtn;
    private readonly Label _voiceHintLabel;
    private readonly ScrollContainer _msgScroll;
    private readonly VBoxContainer _msgList;
    private readonly LineEdit _chatInput;

    // Target lock state: -1 = [👥 全队], 1..3 = locked single Bot seat (or bot index in lobby)
    private int _lockedTargetSeat = -1;
    private readonly List<int> _availableBotTargets = new List<int>();
    private string _targetBarSig = "";
    private bool _prevTabDown;
    private long _rpcIdCounter = 50000;
    private readonly Queue<StaggeredBubble> _staggerQueue = new Queue<StaggeredBubble>();
    private readonly List<string> _plainHistoryForSave = new List<string>();
    private bool _dragging;
    private Vector2 _dragOffset;
    private Vector2 _customPos = new Vector2(-1, -1);

    public Action<HumanTakeoverMode>? TakeoverModeChanged;

    public bool IsPanelOpen => _sidebarPanel.Visible;

    public bool IsTypingFocused =>
        (_sidebarPanel.Visible && _chatInput.HasFocus()) || _tavernManager.IsInputFocused();

    public IReadOnlyList<string> RecentChatHistory => _plainHistoryForSave;

    public ChatSidebarPanel(
        Node root,
        Config cfg,
        string configPath,
        AdvisorClient client,
        TavernManagerPanel tavernManager,
        string sessionId,
        float scale)
    {
        _cfg = cfg;
        _configPath = configPath;
        _client = client;
        _tavernManager = tavernManager;
        _sessionId = sessionId;
        _scale = scale;

        _layer = new CanvasLayer { Layer = 92, Name = "SpireMateChatSidebar" };
        root.AddChild(_layer);

        _voice = new VoiceRecorderAndPlayer(_layer);
        _voice.UtteranceCaptured = OnVoiceWavCaptured;

        // 1. Collapsed Floating Mini Button (top-right edge when F4 collapses panel)
        _collapsedPillBtn = new Button
        {
            Text = " 💬 AI搭子与联机互动 (F4) ",
            FocusMode = Control.FocusModeEnum.None,
            Visible = !_cfg.ChatPanelOpen,
        };
        if (Hud.BoldFont != null) _collapsedPillBtn.AddThemeFontOverride("font", Hud.BoldFont);
        _collapsedPillBtn.AddThemeFontSizeOverride("font_size", Math.Max(11, (int)(12 * scale)));
        _collapsedPillBtn.Pressed += () => SetPanelOpen(true);
        _layer.AddChild(_collapsedPillBtn);

        // 2. Expanded Right-Side Chat & Tactical Sidebar
        StyleBoxFlat panelStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.05f, 0.065f, 0.09f, 0.89f),
            BorderColor = new Color(Hud.Gold, 0.85f),
            ShadowColor = new Color(0f, 0f, 0f, 0.45f),
            ShadowSize = (int)(10 * scale),
        };
        panelStyle.SetBorderWidthAll(Math.Max(1, (int)(2 * scale)));
        panelStyle.SetCornerRadiusAll((int)(10 * scale));
        panelStyle.SetContentMarginAll(10 * scale);

        _sidebarPanel = new PanelContainer
        {
            CustomMinimumSize = new Vector2(340 * scale, 430 * scale),
            MouseFilter = Control.MouseFilterEnum.Stop,
            Visible = _cfg.ChatPanelOpen,
        };
        _sidebarPanel.AddThemeStyleboxOverride("panel", panelStyle);
        _sidebarPanel.GuiInput += OnPanelDragGuiInput;
        _layer.AddChild(_sidebarPanel);

        VBoxContainer v = new VBoxContainer();
        v.AddThemeConstantOverride("separation", (int)(6 * scale));
        _sidebarPanel.AddChild(v);

        // ---- Header Row ----
        HBoxContainer hdr = new HBoxContainer();
        hdr.AddThemeConstantOverride("separation", (int)(6 * scale));
        v.AddChild(hdr);

        _roleBadgeLabel = MakeLabel("👑 SpireMate 搭子频道", 13, Hud.Gold, bold: true);
        _roleBadgeLabel.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        hdr.AddChild(_roleBadgeLabel);

        hdr.AddChild(MakeSmallButton("收起(F4)", () => SetPanelOpen(false)));

        // ---- Host-Only Quick Bot & Tavern Workshop Bar (hidden automatically for connected clients!) ----
        _hostManageRow = new HBoxContainer();
        _hostManageRow.AddThemeConstantOverride("separation", (int)(5 * scale));
        v.AddChild(_hostManageRow);

        _hostManageRow.AddChild(MakeSmallButton("➕ 加AI队友", () =>
        {
            if (VirtualBotRegistry.Count >= 4)
            {
                AppendSystemNotice("最多可添加 4 名虚拟 AI 队友。");
                return;
            }
            VirtualBotSlot bot = VirtualBotRegistry.AddOrCreateNextBot();
            bool synced = VirtualLobbyInjector.EnsureMultiplayerHostLobby(out _) && VirtualLobbyInjector.SyncBotsIntoActiveLobby();
            AppendSystemNotice(synced
                ? $"已向房间添加虚拟 AI 队友「🤖 {bot.DisplayName} ({VirtualBotRegistry.GetCharacterChineseName(bot.CharacterEntry)})」！"
                : $"已配置 AI 队友「🤖 {bot.DisplayName}」，进入选人大厅后将自动加入槽位！");
            RefreshTargetAvatarBar(force: true);
        }));

        _hostManageRow.AddChild(MakeSmallButton("🎴 酒馆卡库 & API", () => _tavernManager.Toggle()));

        // ---- Per-Player 3-Tier Human Seat Takeover Bar (Manual / Semi-Auto / Full-Auto) ----
        HBoxContainer takeRow = new HBoxContainer();
        takeRow.AddThemeConstantOverride("separation", (int)(4 * scale));
        v.AddChild(takeRow);
        takeRow.AddChild(MakeLabel("托管:", 11, Hud.Muted, bold: true));

        string[] tLabels = { "手动", "半自动(仅战斗)", "全自动" };
        for (int m = 0; m < 3; m++)
        {
            int modeVal = m;
            Button tb = MakeSmallButton(tLabels[m], () => SetHumanTakeoverMode((HumanTakeoverMode)modeVal));
            tb.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            _takeoverBtns[m] = tb;
            takeRow.AddChild(tb);
        }
        RefreshTakeoverButtons();

        // ---- Top Avatar Target Lock Bar (Click or Tab to switch single Bot / [👥 全队]) ----
        _targetAvatarsRow = new HBoxContainer();
        _targetAvatarsRow.AddThemeConstantOverride("separation", (int)(4 * scale));
        v.AddChild(_targetAvatarsRow);

        // ---- Voice Input / Output Controls ----
        HBoxContainer voiceRow = new HBoxContainer();
        voiceRow.AddThemeConstantOverride("separation", (int)(5 * scale));
        v.AddChild(voiceRow);

        _micToggleBtn = MakeSmallButton("🎤 语音常开:关 (长按F2说)", () =>
        {
            _voice.ToggleContinuousMic();
            RefreshVoiceButtons();
        });
        _micToggleBtn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        voiceRow.AddChild(_micToggleBtn);

        _ttsToggleBtn = MakeSmallButton("🔊 语音(F3):关", ToggleVoiceOutput);
        voiceRow.AddChild(_ttsToggleBtn);
        RefreshVoiceButtons();

        _voiceHintLabel = MakeLabel("", 11, Hud.Good, bold: false);
        _voiceHintLabel.Visible = false;
        v.AddChild(_voiceHintLabel);

        // ---- Scrolling Message Feed ----
        StyleBoxFlat feedBg = new StyleBoxFlat
        {
            BgColor = new Color(0.03f, 0.04f, 0.06f, 0.72f),
            BorderColor = new Color(1f, 1f, 1f, 0.08f),
        };
        feedBg.SetBorderWidthAll(1);
        feedBg.SetCornerRadiusAll((int)(6 * scale));
        feedBg.SetContentMarginAll(6 * scale);

        PanelContainer feedWrap = new PanelContainer
        {
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(310 * scale, 210 * scale),
        };
        feedWrap.AddThemeStyleboxOverride("panel", feedBg);
        v.AddChild(feedWrap);

        _msgScroll = new ScrollContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
        };
        feedWrap.AddChild(_msgScroll);

        _msgList = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        _msgList.AddThemeConstantOverride("separation", (int)(5 * scale));
        _msgScroll.AddChild(_msgList);

        // ---- 1-Click Quick Tactical & Companion Buttons ----
        HBoxContainer quickRow = new HBoxContainer();
        quickRow.AddThemeConstantOverride("separation", (int)(4 * scale));
        v.AddChild(quickRow);

        quickRow.AddChild(MakeSmallButton("💡问怎么打", () => TriggerCompanionPrompt("", "quick_ask_move")));
        quickRow.AddChild(MakeSmallButton("🃏评这手牌", () => TriggerCompanionPrompt("", "quick_rate_pick")));
        quickRow.AddChild(MakeSmallButton("👋戳TA", () => TriggerCompanionPrompt("", "quick_poke")));
        quickRow.AddChild(MakeSmallButton("🛡️我防", () => SendHumanChat("这回合我来架盾抗伤！")));
        quickRow.AddChild(MakeSmallButton("⚔️集火", () => SendHumanChat("大家集中火力秒高威胁怪！")));

        // ---- Text Input Row ----
        HBoxContainer inputRow = new HBoxContainer();
        inputRow.AddThemeConstantOverride("separation", (int)(5 * scale));
        v.AddChild(inputRow);

        _chatInput = new LineEdit
        {
            PlaceholderText = "对 [👥 全队] 说话… (按 Tab 切换单聊对象)",
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            CustomMinimumSize = new Vector2(230 * scale, 30 * scale),
        };
        if (Hud.BodyFont != null) _chatInput.AddThemeFontOverride("font", Hud.BodyFont);
        _chatInput.AddThemeFontSizeOverride("font_size", Math.Max(11, (int)(12 * scale)));
        _chatInput.TextSubmitted += txt =>
        {
            string trimmed = (txt ?? "").Trim();
            _chatInput.Text = "";
            _chatInput.ReleaseFocus();
            if (!string.IsNullOrEmpty(trimmed))
            {
                SendHumanChat(trimmed);
            }
        };
        inputRow.AddChild(_chatInput);

        inputRow.AddChild(MakeSmallButton("发送", () =>
        {
            string trimmed = (_chatInput.Text ?? "").Trim();
            _chatInput.Text = "";
            _chatInput.ReleaseFocus();
            if (!string.IsNullOrEmpty(trimmed))
            {
                SendHumanChat(trimmed);
            }
        }));

        SpmtNetRelay.PacketReceivedOnMainThread += OnSpmtNetworkPacket;
        VirtualBotRegistry.RosterChanged += () => RefreshTargetAvatarBar(force: true);

        AppendSystemNotice("欢迎使用 SpireMate！F4 开关面板，长按 F2 语音对话，F3 开关语音播报；战斗中点击队友头像或人物可开关查看队友手牌。");
        RefreshTargetAvatarBar(force: true);
    }

    public void SetPanelOpen(bool open)
    {
        _cfg.ChatPanelOpen = open;
        _sidebarPanel.Visible = open;
        _collapsedPillBtn.Visible = !open;
        if (!open && _chatInput.HasFocus()) _chatInput.ReleaseFocus();
        _cfg.Save(_configPath);
    }

    public void TogglePanel() => SetPanelOpen(!IsPanelOpen);

    public void SetPushToTalkKeyHeld(bool held)
    {
        _voice.SetPushToTalkHeld(held);
        RefreshVoiceButtons();
    }

    public void ToggleVoiceOutput()
    {
        _cfg.VoiceOutputEnabled = !_cfg.VoiceOutputEnabled;
        if (!_cfg.VoiceOutputEnabled) _voice.StopAndClearTts();
        _cfg.Save(_configPath);
        RefreshVoiceButtons();
    }

    public void SetHumanTakeoverMode(HumanTakeoverMode mode)
    {
        _cfg.HumanTakeoverMode = (int)mode;
        _cfg.Save(_configPath);
        RefreshTakeoverButtons();
        TakeoverModeChanged?.Invoke(mode);
    }

    public void RefreshTakeoverButtons()
    {
        int cur = Math.Clamp(_cfg.HumanTakeoverMode, 0, 2);
        for (int i = 0; i < 3; i++)
        {
            _takeoverBtns[i].Modulate = i == cur ? new Color(0.60f, 1.0f, 0.72f) : new Color(0.80f, 0.80f, 0.84f);
        }
    }

    public void AppendBotTacticalSignal(int seat, string botName, string text)
    {
        AppendChatBubble(seat, $"🤖 {botName}", "", text);
        if (SpmtNetRelay.IsHostOrSolo)
        {
            SpmtNetRelay.BroadcastFromHost(new JsonObject
            {
                ["spmt"] = "chat_msg",
                ["seat"] = seat,
                ["sender"] = $"🤖 {botName}",
                ["target_hint"] = "",
                ["text"] = text,
            });
        }
    }

    public void Tick(double deltaSec)
    {
        PositionControls();
        AdaptRoleUi();
        RefreshTargetAvatarBar(force: false);

        // Tab cycling across [👥 全队] -> [2P Bot] -> [3P Bot] -> [4P Bot] when panel is open!
        bool tabDown = Input.IsKeyPressed(Key.Tab);
        if (tabDown && !_prevTabDown && IsPanelOpen && (_chatInput.HasFocus() || _availableBotTargets.Count > 0))
        {
            if (_chatInput.HasFocus())
            {
                CycleLockedTarget();
            }
        }
        _prevTabDown = tabDown;

        // Voice Tick
        _voice.Tick(deltaSec, _cfg.VoiceOutputEnabled);
        string vHint = _voice.StatusHint;
        _voiceHintLabel.Visible = !string.IsNullOrEmpty(vHint);
        if (_voiceHintLabel.Visible) _voiceHintLabel.Text = vHint;

        // Staggered multi-bot sequential bubble reveal (2P -> 0.55s -> 3P -> 0.55s -> 4P)
        double nowSec = Time.GetTicksMsec() / 1000.0;
        while (_staggerQueue.Count > 0 && nowSec >= _staggerQueue.Peek().ShowAtSec)
        {
            StaggeredBubble b = _staggerQueue.Dequeue();
            AppendChatBubble(b.Seat, b.Sender, b.TargetHint, b.Text);
            if (!string.IsNullOrEmpty(b.WavB64))
            {
                _voice.EnqueueTtsWavBase64(b.WavB64, _cfg.VoiceOutputEnabled);
            }
            if (b.BroadcastToPeers && SpmtNetRelay.IsHostOrSolo)
            {
                SpmtNetRelay.BroadcastFromHost(new JsonObject
                {
                    ["spmt"] = "chat_msg",
                    ["seat"] = b.Seat,
                    ["sender"] = b.Sender,
                    ["target_hint"] = b.TargetHint,
                    ["text"] = b.Text,
                });
            }
        }
    }

    private void OnPanelDragGuiInput(InputEvent e)
    {
        if (e is InputEventMouseButton mb && mb.ButtonIndex == MouseButton.Left)
        {
            _dragging = mb.Pressed;
            _dragOffset = _sidebarPanel.GlobalPosition - mb.GlobalPosition;
        }
        else if (e is InputEventMouseMotion mm && _dragging)
        {
            Viewport? vp = _layer.GetViewport();
            Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
            Vector2 next = mm.GlobalPosition + _dragOffset;
            _customPos = new Vector2(
                Math.Clamp(next.X, 4f, Math.Max(4f, vpSize.X - 180f)),
                Math.Clamp(next.Y, 4f, Math.Max(4f, vpSize.Y - 100f)));
            _sidebarPanel.Position = _customPos;
        }
    }

    private void PositionControls()
    {
        Viewport? vp = _layer.GetViewport();
        Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
        if (vpSize.X <= 0 || vpSize.Y <= 0) vpSize = new Vector2(1920, 1080);

        bool inActiveRun = RunManager.Instance?.DebugOnlyGetState() != null && !(RunManager.Instance?.HasRunEnded ?? true);
        Vector2 pSize = _sidebarPanel.Size;
        if (pSize.X < 200f || pSize.Y < 200f) pSize = new Vector2(340f * _scale, 430f * _scale);

        _collapsedPillBtn.Position = inActiveRun
            ? new Vector2(Math.Max(18f * _scale, vpSize.X - 230f * _scale), 92f * _scale)
            : new Vector2(18f * _scale, 380f * _scale);

        if (_customPos.X >= 0 && _customPos.Y >= 0)
        {
            _sidebarPanel.Position = _customPos;
            return;
        }
        // In Menu/Lobby: Left-lower dock (Y=380*scale) so all 4 top-left lobby player slots AND bottom-right Embark stay unobstructed.
        // In Active Run: Right-lower dock (below SpireAdvisor's top-right HUD) so all 4 top-left teammate portraits & standing heroes stay unobstructed!
        if (inActiveRun)
        {
            _sidebarPanel.Position = new Vector2(
                Math.Max(18f * _scale, vpSize.X - pSize.X - 18f * _scale),
                Math.Clamp(445f * _scale, 60f, Math.Max(60f, vpSize.Y - pSize.Y - 95f)));
        }
        else
        {
            _sidebarPanel.Position = new Vector2(
                18f * _scale,
                Math.Clamp(380f * _scale, 60f, Math.Max(60f, vpSize.Y - pSize.Y - 120f)));
        }
    }

    private void AdaptRoleUi()
    {
        bool isHost = SpmtNetRelay.IsHostOrSolo;
        _hostManageRow.Visible = isHost;
        _roleBadgeLabel.Text = isHost ? "👑 SpireMate 搭子互动 (房主)" : "🤝 SpireMate 联机互动 (队友)";
    }

    private void RefreshVoiceButtons()
    {
        bool micOn = _voice.IsContinuousMicEnabled;
        bool ptt = _voice.IsPushToTalkActive;
        _micToggleBtn.Text = ptt
            ? " 🎙️ F2说话中… "
            : (micOn ? " 🎤 语音常开:开 " : " 🎤 常开:关(长按F2说) ");
        _micToggleBtn.Modulate = (ptt || micOn) ? new Color(0.55f, 1.0f, 0.68f) : new Color(0.85f, 0.85f, 0.88f);

        _ttsToggleBtn.Text = _cfg.VoiceOutputEnabled ? " 🔊 语音(F3):开 " : " 🔇 语音(F3):关 ";
        _ttsToggleBtn.Modulate = _cfg.VoiceOutputEnabled ? new Color(0.55f, 1.0f, 0.68f) : new Color(0.85f, 0.85f, 0.88f);
    }

    private void RefreshTargetAvatarBar(bool force)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        IReadOnlyList<VirtualBotSlot> roster = VirtualBotRegistry.GetBotsSnapshot();

        List<(int Seat, string Label)> targets = new List<(int, string)>();
        if (run != null && run.Players.Count > 1)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                VirtualBotSlot? b = VirtualBotRegistry.GetBotForSeat(run, s);
                if (b != null)
                {
                    targets.Add((s, $"🤖{s + 1}P·{b.DisplayName}"));
                }
            }
        }
        else
        {
            for (int i = 0; i < roster.Count; i++)
            {
                targets.Add((i + 1, $"🤖{i + 2}P·{roster[i].DisplayName}"));
            }
        }

        string sig = _lockedTargetSeat + "|" + string.Join(",", targets.Select(t => $"{t.Seat}:{t.Label}"));
        if (!force && sig == _targetBarSig) return;
        _targetBarSig = sig;

        _availableBotTargets.Clear();
        foreach (var t in targets) _availableBotTargets.Add(t.Seat);
        if (_lockedTargetSeat >= 0 && !_availableBotTargets.Contains(_lockedTargetSeat))
        {
            _lockedTargetSeat = -1;
        }

        foreach (Node c in _targetAvatarsRow.GetChildren()) c.QueueFree();

        Button teamBtn = MakeSmallButton("👥 全队", () =>
        {
            _lockedTargetSeat = -1;
            RefreshTargetAvatarBar(force: true);
        });
        teamBtn.Modulate = _lockedTargetSeat == -1 ? new Color(1.0f, 0.90f, 0.45f) : new Color(0.76f, 0.78f, 0.82f);
        _targetAvatarsRow.AddChild(teamBtn);

        string activeTargetName = "👥 全队 (顺序每人1句)";
        foreach ((int seat, string lbl) in targets)
        {
            int targetSeat = seat;
            string targetLbl = lbl;
            Button bBtn = MakeSmallButton(lbl, () =>
            {
                _lockedTargetSeat = targetSeat;
                RefreshTargetAvatarBar(force: true);
            });
            bool active = _lockedTargetSeat == targetSeat;
            bBtn.Modulate = active ? VirtualBotRegistry.GetSeatColor(targetSeat) : new Color(0.76f, 0.78f, 0.82f);
            if (active) activeTargetName = targetLbl;
            _targetAvatarsRow.AddChild(bBtn);
        }

        _chatInput.PlaceholderText = $"对 [{activeTargetName}] 说话… (Tab切人)";
    }

    private void CycleLockedTarget()
    {
        if (_availableBotTargets.Count == 0)
        {
            _lockedTargetSeat = -1;
            return;
        }
        if (_lockedTargetSeat < 0)
        {
            _lockedTargetSeat = _availableBotTargets[0];
        }
        else
        {
            int idx = _availableBotTargets.IndexOf(_lockedTargetSeat);
            _lockedTargetSeat = (idx < 0 || idx + 1 >= _availableBotTargets.Count) ? -1 : _availableBotTargets[idx + 1];
        }
        RefreshTargetAvatarBar(force: true);
    }

    private void OnVoiceWavCaptured(byte[] wavBytes)
    {
        if (SpmtNetRelay.IsHostOrSolo)
        {
            JsonObject req = new JsonObject
            {
                ["op"] = "spmt_stt",
                ["id"] = ++_rpcIdCounter,
            };
            _client.PostSpireMateRpc(req, wavBytes, reply =>
            {
                if (reply["ok"]?.GetValue<bool>() ?? false)
                {
                    string txt = (reply["text"]?.GetValue<string>() ?? "").Trim();
                    if (!string.IsNullOrEmpty(txt))
                    {
                        SendHumanChat(txt);
                    }
                }
                else
                {
                    AppendSystemNotice("语音转写提示: " + (reply["error"]?.GetValue<string>() ?? "未识别到清晰语音"));
                }
            });
        }
        else
        {
            // Connected Teammate Client sends compact base64 WAV to Host for STT + Bot reply!
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : 1;
            string myName = VirtualBotRegistry.GetSeatDisplayName(run, mySeat);
            SpmtNetRelay.SendToHostFromClient(new JsonObject
            {
                ["spmt"] = "client_voice_req",
                ["seat"] = mySeat,
                ["speaker"] = myName,
                ["target_seat"] = _lockedTargetSeat,
                ["wav_b64"] = Convert.ToBase64String(wavBytes),
            });
        }
    }

    public void SendHumanChat(string message)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : 0;
        string myName = VirtualBotRegistry.GetSeatDisplayName(run, mySeat);
        string targetHint = ResolveTargetHintLabel(run, _lockedTargetSeat);

        AppendChatBubble(mySeat, $"{mySeat + 1}P {myName}", targetHint, message);

        if (SpmtNetRelay.IsHostOrSolo)
        {
            SpmtNetRelay.BroadcastFromHost(new JsonObject
            {
                ["spmt"] = "chat_msg",
                ["seat"] = mySeat,
                ["sender"] = $"{mySeat + 1}P {myName}",
                ["target_hint"] = targetHint,
                ["text"] = message,
            });
            DispatchHostBotChatRequest(mySeat, myName, message, "user_chat", _lockedTargetSeat);
        }
        else
        {
            SpmtNetRelay.SendToHostFromClient(new JsonObject
            {
                ["spmt"] = "client_chat_req",
                ["seat"] = mySeat,
                ["speaker"] = myName,
                ["target_seat"] = _lockedTargetSeat,
                ["target_hint"] = targetHint,
                ["text"] = message,
            });
        }
    }

    private void TriggerCompanionPrompt(string userMsg, string triggerKind)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : 0;
        string myName = VirtualBotRegistry.GetSeatDisplayName(run, mySeat);

        if (SpmtNetRelay.IsHostOrSolo)
        {
            DispatchHostBotChatRequest(mySeat, myName, userMsg, triggerKind, _lockedTargetSeat);
        }
        else
        {
            SpmtNetRelay.SendToHostFromClient(new JsonObject
            {
                ["spmt"] = "client_chat_req",
                ["seat"] = mySeat,
                ["speaker"] = myName,
                ["target_seat"] = _lockedTargetSeat,
                ["trigger_kind"] = triggerKind,
                ["text"] = userMsg,
            });
        }
    }

    private void DispatchHostBotChatRequest(int speakerSeat, string speakerName, string message, string triggerKind, int targetSeat)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        JsonArray botsArr = BuildActiveBotsJson(run);
        if (botsArr.Count == 0)
        {
            if (triggerKind != "user_chat")
            {
                AppendSystemNotice("当前还没有添加 AI 队友，点击上方「➕ 加AI队友」即可召唤搭子互动！");
            }
            return;
        }

        string targetMode = targetSeat >= 0 ? "single" : "team";
        JsonObject req = new JsonObject
        {
            ["op"] = "spmt_chat",
            ["id"] = ++_rpcIdCounter,
            ["game"] = _sessionId,
            ["target_mode"] = targetMode,
            ["target_seat"] = targetSeat >= 0 ? targetSeat : null,
            ["bots"] = botsArr,
            ["message"] = message,
            ["speaker_name"] = speakerName,
            ["speaker_seat"] = speakerSeat,
            ["trigger_kind"] = triggerKind,
            ["include_tts"] = _cfg.VoiceOutputEnabled,
            ["team_snapshot"] = BuildLiveTeamSnapshotJson(run),
        };

        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (!(reply["ok"]?.GetValue<bool>() ?? false) || reply["replies"] is not JsonArray reps)
            {
                return;
            }
            double baseSec = Time.GetTicksMsec() / 1000.0;
            int idx = 0;
            foreach (JsonNode? item in reps)
            {
                if (item is not JsonObject ro) continue;
                int bSeat = ro["seat"]?.GetValue<int>() ?? 1;
                string bName = ro["bot_name"]?.GetValue<string>() ?? $"Bot {bSeat + 1}P";
                string text = ro["text"]?.GetValue<string>() ?? "";
                string wavB64 = ro["wav_b64"]?.GetValue<string>() ?? "";
                if (string.IsNullOrWhiteSpace(text)) continue;

                _staggerQueue.Enqueue(new StaggeredBubble
                {
                    ShowAtSec = baseSec + idx * 0.55, // Seat-ordered staggered appearance (2P -> 0.55s -> 3P -> 0.55s -> 4P)!
                    Seat = bSeat,
                    Sender = $"🤖 {bSeat + 1}P·{bName}",
                    TargetHint = targetSeat >= 0 ? $"▸ {speakerSeat + 1}P" : "",
                    Text = text,
                    WavB64 = wavB64,
                    BroadcastToPeers = true,
                });
                idx++;
            }
        });
    }

    private void OnSpmtNetworkPacket(ulong senderId, JsonObject hdr, byte[] payload)
    {
        string kind = hdr["spmt"]?.GetValue<string>() ?? "";
        switch (kind)
        {
            case "chat_msg":
            {
                int seat = hdr["seat"]?.GetValue<int>() ?? 0;
                string sender = hdr["sender"]?.GetValue<string>() ?? "队友";
                string targetHint = hdr["target_hint"]?.GetValue<string>() ?? "";
                string text = hdr["text"]?.GetValue<string>() ?? "";
                AppendChatBubble(seat, sender, targetHint, text);
                // If connected client has local F3 Voice Output enabled and a Bot just spoke, synthesize local TTS!
                if (!SpmtNetRelay.IsHostOrSolo && _cfg.VoiceOutputEnabled && sender.Contains("🤖") && _client.Connected)
                {
                    VirtualBotSlot? bot = VirtualBotRegistry.GetBotForSeat(RunManager.Instance?.DebugOnlyGetState(), seat);
                    JsonObject ttsReq = new JsonObject
                    {
                        ["op"] = "spmt_tts",
                        ["id"] = ++_rpcIdCounter,
                        ["text"] = text,
                        ["voice_id"] = bot?.VoiceId ?? "default_female",
                    };
                    _client.PostSpireMateRpc(ttsReq, null, rep =>
                    {
                        string wb = rep["wav_b64"]?.GetValue<string>() ?? "";
                        if (!string.IsNullOrEmpty(wb)) _voice.EnqueueTtsWavBase64(wb, _cfg.VoiceOutputEnabled);
                    });
                }
                break;
            }
            case "client_chat_req" when SpmtNetRelay.IsHostOrSolo:
            {
                int seat = hdr["seat"]?.GetValue<int>() ?? 1;
                string speaker = hdr["speaker"]?.GetValue<string>() ?? $"玩家{seat + 1}P";
                int tSeat = hdr["target_seat"]?.GetValue<int>() ?? -1;
                string tHint = hdr["target_hint"]?.GetValue<string>() ?? "";
                string trig = hdr["trigger_kind"]?.GetValue<string>() ?? "user_chat";
                string text = hdr["text"]?.GetValue<string>() ?? "";

                if (!string.IsNullOrWhiteSpace(text))
                {
                    AppendChatBubble(seat, $"{seat + 1}P {speaker}", tHint, text);
                    SpmtNetRelay.BroadcastFromHost(new JsonObject
                    {
                        ["spmt"] = "chat_msg",
                        ["seat"] = seat,
                        ["sender"] = $"{seat + 1}P {speaker}",
                        ["target_hint"] = tHint,
                        ["text"] = text,
                    }, excludePeerId: senderId);
                }
                DispatchHostBotChatRequest(seat, speaker, text, trig, tSeat);
                break;
            }
            case "client_voice_req" when SpmtNetRelay.IsHostOrSolo:
            {
                int seat = hdr["seat"]?.GetValue<int>() ?? 1;
                string speaker = hdr["speaker"]?.GetValue<string>() ?? $"玩家{seat + 1}P";
                int tSeat = hdr["target_seat"]?.GetValue<int>() ?? -1;
                string wavB64 = hdr["wav_b64"]?.GetValue<string>() ?? "";
                if (string.IsNullOrEmpty(wavB64)) break;

                JsonObject sttReq = new JsonObject
                {
                    ["op"] = "spmt_stt",
                    ["id"] = ++_rpcIdCounter,
                    ["wav_b64"] = wavB64,
                };
                _client.PostSpireMateRpc(sttReq, null, rep =>
                {
                    string txt = (rep["text"]?.GetValue<string>() ?? "").Trim();
                    if (string.IsNullOrEmpty(txt)) return;
                    string tHint = ResolveTargetHintLabel(RunManager.Instance?.DebugOnlyGetState(), tSeat);
                    AppendChatBubble(seat, $"{seat + 1}P {speaker}", tHint, txt);
                    SpmtNetRelay.BroadcastFromHost(new JsonObject
                    {
                        ["spmt"] = "chat_msg",
                        ["seat"] = seat,
                        ["sender"] = $"{seat + 1}P {speaker}",
                        ["target_hint"] = tHint,
                        ["text"] = txt,
                    });
                    DispatchHostBotChatRequest(seat, speaker, txt, "user_chat", tSeat);
                });
                break;
            }
        }
    }

    private static JsonArray BuildActiveBotsJson(RunState? run)
    {
        JsonArray arr = new JsonArray();
        if (run != null && run.Players.Count > 1)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                VirtualBotSlot? b = VirtualBotRegistry.GetBotForSeat(run, s);
                if (b != null)
                {
                    arr.Add(new JsonObject
                    {
                        ["seat"] = s,
                        ["mode"] = (int)b.InteractionMode,
                        ["card_id"] = b.TavernCardId,
                        ["bot_name"] = b.DisplayName,
                        ["character"] = run.Players[s].Character?.Id.Entry ?? b.CharacterEntry,
                    });
                }
            }
        }
        else
        {
            IReadOnlyList<VirtualBotSlot> roster = VirtualBotRegistry.GetBotsSnapshot();
            for (int i = 0; i < roster.Count; i++)
            {
                VirtualBotSlot b = roster[i];
                arr.Add(new JsonObject
                {
                    ["seat"] = i + 1,
                    ["mode"] = (int)b.InteractionMode,
                    ["card_id"] = b.TavernCardId,
                    ["bot_name"] = b.DisplayName,
                    ["character"] = b.CharacterEntry,
                });
            }
        }
        return arr;
    }

    /// <summary>
    /// Extracts live localized game state (every player's HP, energy, relics, hand cards, and enemy intents)
    /// so SillyTavern persona bots have 100% accurate localized awareness of the board!
    /// </summary>
    private static JsonObject? BuildLiveTeamSnapshotJson(RunState? run)
    {
        if (run == null || run.Players.Count == 0) return null;
        try
        {
            bool inCombat = CombatManager.Instance?.IsInProgress == true;
            CombatState? cs = inCombat ? CombatManager.Instance?.DebugOnlyGetState() : null;
            string roomName = run.CurrentRoom?.GetType().Name.Replace("Room", "") ?? "Map";
            string hdr = $"第{run.CurrentActIndex + 1}幕 第{run.TotalFloor}层 | 进阶{run.AscensionLevel} | 当前场景:{roomName}"
                + (cs != null ? $" (战斗第{cs.RoundNumber}回合)" : "");

            JsonArray playersArr = new JsonArray();
            for (int s = 0; s < run.Players.Count; s++)
            {
                Player p = run.Players[s];
                string pName = VirtualBotRegistry.GetSeatDisplayName(run, s);
                string charCn = VirtualBotRegistry.GetCharacterChineseName(p.Character?.Id.Entry);
                Creature c = p.Creature;
                string blk = c.Block > 0 ? $" 格挡{c.Block}" : "";
                PlayerCombatState? pcs = inCombat ? p.PlayerCombatState : null;
                string en = pcs != null ? $" ⚡{pcs.Energy}/{pcs.MaxEnergy}" : "";
                string hpTxt = c.IsDead ? "已阵亡" : $"HP {c.CurrentHp}/{c.MaxHp}{blk}{en} 金币{p.Gold} 牌组{p.Deck.Cards.Count}张";

                string relicsTxt = string.Join("、", p.Relics.Take(8).Select(r => r.Title));
                string handTxt = pcs != null
                    ? string.Join("、", pcs.Hand.Cards.Take(10).Select(card =>
                    {
                        string cost = card.EnergyCost.CostsX ? "X" : Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.All)).ToString();
                        return $"{card.Title}{(card.IsUpgraded ? "+" : "")}({cost}费)";
                    }))
                    : "";

                playersArr.Add(new JsonObject
                {
                    ["seat"] = s,
                    ["name"] = pName,
                    ["character"] = charCn,
                    ["hp_text"] = hpTxt,
                    ["relics_text"] = relicsTxt,
                    ["hand_text"] = handTxt,
                });
            }

            JsonArray enemiesArr = new JsonArray();
            if (cs != null)
            {
                foreach (Creature foe in cs.Enemies)
                {
                    if (foe.IsDead) continue;
                    string fBlk = foe.Block > 0 ? $" 盾{foe.Block}" : "";
                    string intentDesc = DescribeEnemyIntents(foe, cs.Allies);
                    enemiesArr.Add($"{foe.Name}(HP {foe.CurrentHp}/{foe.MaxHp}{fBlk}{intentDesc})");
                }
            }

            return new JsonObject
            {
                ["header"] = hdr,
                ["players"] = playersArr,
                ["enemies"] = enemiesArr,
            };
        }
        catch
        {
            return null;
        }
    }

    private static string DescribeEnemyIntents(Creature foe, IReadOnlyList<Creature> allies)
    {
        try
        {
            IReadOnlyList<AbstractIntent>? intents = foe.Monster?.NextMove?.Intents;
            if (intents == null || intents.Count == 0) return "";
            List<string> parts = new List<string>(2);
            foreach (AbstractIntent it in intents)
            {
                if (it is AttackIntent atk)
                {
                    int dmg = atk.GetSingleDamage(allies, foe);
                    int hits = Math.Max(1, atk.Repeats);
                    parts.Add(hits > 1 ? $"意图攻击 {dmg}x{hits}" : $"意图攻击 {dmg}");
                }
                else
                {
                    parts.Add($"意图:{it.GetType().Name.Replace("Intent", "")}");
                }
            }
            return parts.Count > 0 ? ", " + string.Join("+", parts) : "";
        }
        catch
        {
            return "";
        }
    }

    private static string ResolveTargetHintLabel(RunState? run, int targetSeat)
    {
        if (targetSeat < 0) return "";
        if (run != null && targetSeat < run.Players.Count)
        {
            return $"▸ {targetSeat + 1}P·{VirtualBotRegistry.GetSeatDisplayName(run, targetSeat)}";
        }
        IReadOnlyList<VirtualBotSlot> roster = VirtualBotRegistry.GetBotsSnapshot();
        int idx = targetSeat - 1;
        if (idx >= 0 && idx < roster.Count) return $"▸ {roster[idx].DisplayName}";
        return $"▸ {targetSeat + 1}P";
    }

    private void AppendSystemNotice(string text)
    {
        Label lbl = MakeLabel("💡 " + text, 11, Hud.Mid, bold: false);
        lbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _msgList.AddChild(lbl);
        TrimAndScrollBottom();
    }

    private void AppendChatBubble(int seat, string sender, string targetHint, string text)
    {
        Color seatCol = VirtualBotRegistry.GetSeatColor(seat);
        VBoxContainer item = new VBoxContainer();
        item.AddThemeConstantOverride("separation", 1);

        string hdrTxt = string.IsNullOrEmpty(targetHint) ? sender : $"{sender}  {targetHint}";
        Label hdrLbl = MakeLabel(hdrTxt, 11, seatCol, bold: true);
        Label bodyLbl = MakeLabel(text, 12, Hud.Cream, bold: false);
        bodyLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;

        item.AddChild(hdrLbl);
        item.AddChild(bodyLbl);
        _msgList.AddChild(item);

        _plainHistoryForSave.Add($"{hdrTxt}: {text}");
        if (_plainHistoryForSave.Count > 30) _plainHistoryForSave.RemoveAt(0);

        TrimAndScrollBottom();
    }

    private void TrimAndScrollBottom()
    {
        while (_msgList.GetChildCount() > 45)
        {
            Node oldest = _msgList.GetChild(0);
            _msgList.RemoveChild(oldest);
            oldest.QueueFree();
        }
        Callable.From(() =>
        {
            ScrollBar? vbar = _msgScroll.GetVScrollBar();
            if (vbar != null) _msgScroll.ScrollVertical = (int)vbar.MaxValue + 500;
        }).CallDeferred();
    }

    private Label MakeLabel(string text, int size, Color color, bool bold)
    {
        Label l = new Label { Text = text };
        Font? f = bold ? (Hud.BoldFont ?? Hud.BodyFont) : Hud.BodyFont;
        if (f != null) l.AddThemeFontOverride("font", f);
        l.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(size * _scale)));
        l.AddThemeColorOverride("font_color", color);
        return l;
    }

    private Button MakeSmallButton(string text, Action onClick)
    {
        Button b = new Button
        {
            Text = " " + text + " ",
            FocusMode = Control.FocusModeEnum.None,
        };
        if (Hud.BodyFont != null) b.AddThemeFontOverride("font", Hud.BodyFont);
        b.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(11 * _scale)));
        b.Pressed += onClick;
        return b;
    }

    public void Dispose()
    {
        SpmtNetRelay.PacketReceivedOnMainThread -= OnSpmtNetworkPacket;
        _voice.Dispose();
    }
}
