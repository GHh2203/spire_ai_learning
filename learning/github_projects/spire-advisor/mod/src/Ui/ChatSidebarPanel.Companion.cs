using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Multiplayer;

namespace SpireAdvisor.Ui;

public sealed partial class ChatSidebarPanel
{
    private object? _room;
    private int _roomVersion, _channelVersion;
    private readonly HashSet<string> _waiting = new();
    internal string ChatSession => _sessionId + "-room-" + _roomVersion;
    private double _presenceTimer;
    private readonly Dictionary<int, (string Text, double Until)> _presence = new();

    private void BindCompanion()
    {
        _view.ChannelChanged += () =>
        {
            _channelVersion++;
            _voice.CancelCapture();
            RefreshVoiceButtons();
        };
        _view.CardRequested += id =>
        {
            _cfg.MainCardId = id;
            // Consent applies to the chosen character only.
            _cfg.ShareCompanionName = false;
            SavePreferences();
        };
        _view.MemoryRequested += () =>
        {
            _cfg.MainMemoryEnabled = !_cfg.MainMemoryEnabled;
            SavePreferences();
        };
        _view.ShareRequested += () =>
        {
            _cfg.ShareCompanionName = !_cfg.ShareCompanionName;
            SavePreferences();
        };
        _view.ReloadRequested += () => LoadCards(true);
        _view.SetPreferences(_cfg.MainMemoryEnabled, _cfg.ShareCompanionName);
        _view.SetCards(_cfg.MainCardId, new[] { (MateDock.DefaultCard, "艾可") });
        LoadCards(false);
    }

    private void SavePreferences()
    {
        _cfg.Save(_configPath);
        _view.SetPreferences(_cfg.MainMemoryEnabled, _cfg.ShareCompanionName);
        _presenceTimer = 0;
    }

    private void LoadCards(bool notify)
    {
        var request = new JsonObject {
            ["op"] = "spmt_list_cards", ["id"] = ++_rpcIdCounter, ["names_only"] = true,
            ["include_avatar"] = false
        };
        _client.PostSpireMateRpc(request, null, reply =>
        {
            if (_disposed) return;
            if (reply["cards"] is not JsonArray cards)
            {
                if (notify) AppendSystemNotice("请先启动本机伙伴服务。");
                return;
            }
            _view.SetCards(_cfg.MainCardId, cards.OfType<JsonObject>().Select(c =>
                (c["card_id"]?.GetValue<string>() ?? "", c["name"]?.GetValue<string>() ?? "")));
        }, _cfg.CompanionPort);
    }

    private void SendPrivate(string text)
    {
        string key = _view.Channel;
        if (key == MateDock.Team || string.IsNullOrWhiteSpace(text)) return;
        if (!_waiting.Add(key))
        {
            _view.RestoreDraft(text);
            AppendSystemNotice("伙伴正在回复，消息已留在输入框。");
            return;
        }
        int room = _roomVersion;
        var run = RunManager.Instance?.DebugOnlyGetState();
        int seat = run == null ? 0 : Scanner.ResolveLocalSeat(run);
        _view.Post(key, seat, "我", "", text);
        var req = new JsonObject {
            ["op"] = "spmt_private_chat", ["id"] = ++_rpcIdCounter, ["game"] = ChatSession,
            ["card_id"] = key, ["message"] = text, ["memory_enabled"] = _cfg.MainMemoryEnabled,
            ["speaker_seat"] = seat, ["team_snapshot"] = BuildLiveTeamSnapshotJson(run)
        };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (_disposed || room != _roomVersion) return;
            _waiting.Remove(key);
            if (reply["ok"]?.GetValue<bool>() == true && reply["card_id"]?.GetValue<string>() == key)
            {
                _view.Post(key, -1, reply["name"]?.GetValue<string>() ?? "伙伴", "",
                    reply["text"]?.GetValue<string>() ?? "");
                return;
            }
            string tip = reply["error"]?.GetValue<string>() switch
            {
                "companion_not_configured" => "请先在本机伙伴服务中配置聊天模型。",
                "unknown_card" => "找不到这位伙伴，请在设置里刷新伙伴。",
                "companion_unavailable" or "empty_reply" => "聊天模型暂时没有回应。",
                _ => "本机伙伴服务未就绪，请检查连接。"
            };
            _view.Post(key, -1, "私聊提示", "", tip);
        }, _cfg.CompanionPort);
    }

    internal void RefreshRoom()
    {
        var run = RunManager.Instance?.DebugOnlyGetState();
        object? next = (object?)run ?? VirtualLobbyInjector.CurrentLobby;
        if (ReferenceEquals(next, _room)) return;
        _room = next;
        _roomVersion++;
        _presenceTimer = 0;
        _presence.Clear();
        _staggerQueue.Clear();
        _plainHistoryForSave.Clear();
        _waiting.Clear();
        _voice.StopAndClearTts();
        _view.ResetRoom();
        _rosterCountdown = 0;
    }

    // Only a display name and a status. No card, private prompt, history or commands.
    private void TickPresence(RunState? run, double delta)
    {
        if (run == null || run.Players.Count <= 1) return;
        _presenceTimer -= delta;
        if (_presenceTimer > 0) return;
        _presenceTimer = 4;
        int seat = Scanner.ResolveLocalSeat(run);
        if (seat < 0 || seat >= run.Players.Count) return;
        bool bound = SpmtNetRelay.IsHostOrSolo && VirtualBotRegistry.GetBotsSnapshot()
            .Any(b => b.TavernCardId == _cfg.MainCardId && (int)b.InteractionMode == 3);
        var status = new JsonObject { ["spmt"] = "mate_status_req", ["mode"] = _cfg.HumanTakeoverMode };
        string name = MatePolicy.VisibleName(_cfg.ShareCompanionName, bound, _view.Partner);
        if (name != "") status["name"] = name;
        if (SpmtNetRelay.IsHostOrSolo) ReceivePresence(seat, status, true);
        else SpmtNetRelay.SendToHostFromClient(status);
        double now = Godot.Time.GetTicksMsec() / 1000.0;
        foreach (int stale in _presence.Where(p => p.Value.Until < now).Select(p => p.Key).ToArray())
            _presence.Remove(stale);
        RenderPresence();
    }

    private void ReceivePresence(int seat, JsonObject request, bool forward)
    {
        var run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || seat < 0 || seat >= run.Players.Count ||
            VirtualBotRegistry.IsVirtualBotNetId(run.Players[seat].NetId)) return;
        int mode = request["mode"]?.GetValue<int>() ?? 0;
        if (mode < 0 || mode > 2) return;
        string name = MatePolicy.VisibleName(true, false, request["name"]?.GetValue<string>() ?? "");
        if (forward)
        {
            var clean = new JsonObject { ["spmt"] = "mate_status", ["seat"] = seat, ["mode"] = mode };
            if (name != "") clean["name"] = name;
            SpmtNetRelay.BroadcastFromHost(clean);
        }
        string state = mode switch { 1 => "仅战斗托管", 2 => "全自动托管", _ => "手动" };
        _presence[seat] = ($"{seat + 1}P  {name} {state}".Trim(), Godot.Time.GetTicksMsec() / 1000.0 + 12);
        RenderPresence();
    }

    private void RenderPresence() =>
        _view.SetPresence(string.Join("   ·   ", _presence.OrderBy(p => p.Key).Select(p => p.Value.Text)));
}
