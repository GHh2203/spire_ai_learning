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
/// Game bindings for the shared companion dock. Hosts manage the roster,
/// peers relay chat, and voice and quick prompts follow the selected seat.
/// </summary>
public sealed partial class ChatSidebarPanel : IDisposable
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
    private readonly CanvasLayer _layer;
    private readonly MateDock _view;
    private int _lockedTargetSeat => _view.Target;
    private string _targetBarSig = "";
    private double _rosterCountdown;
    private long _rpcIdCounter = 50000;
    private readonly Queue<StaggeredBubble> _staggerQueue = new Queue<StaggeredBubble>();
    private readonly List<string> _plainHistoryForSave = new List<string>();
    private bool _disposed;

    public Action<HumanTakeoverMode>? TakeoverModeChanged;

    internal Rect2 HandExclusion => _view.HandExclusion;
    public bool IsPanelOpen => _view.Panel.Visible;

    public bool IsTypingFocused =>
        _view.IsTyping || _tavernManager.IsInputFocused();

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

        _layer = new CanvasLayer { Layer = 92, Name = "SpireMateChatSidebar" };
        root.AddChild(_layer);

        _voice = new VoiceRecorderAndPlayer(_layer);
        _voice.UtteranceCaptured = OnVoiceWavCaptured;

        _view = new MateDock(_layer, scale);
        _view.Show(cfg.ChatPanelOpen);
        _view.OpenRequested += SetPanelOpen;
        _view.TeamCardsRequested += LoadTeamCards;
        _view.SeatRequested += ConfigureBot;
        _view.PublishRequested += PublishPersona;
        _view.LobbyPickRequested += QuickPick;
        _view.RemoveRequested += RemoveBot;
        _view.TavernRequested += () => { if (SpmtNetRelay.IsHostOrSolo) _tavernManager.Toggle(); };
        _view.ModeRequested += mode => SetHumanTakeoverMode((HumanTakeoverMode)mode);
        _view.MicRequested += () => { _voice.ToggleContinuousMic(); RefreshVoiceButtons(); };
        _view.SpeechRequested += ToggleVoiceOutput;
        _view.PromptRequested += key => TriggerCompanionPrompt("", key);
        _view.SendRequested += SendHumanChat;
        RefreshTakeoverButtons();
        RefreshVoiceButtons();
        _view.SetRole(SpmtNetRelay.IsHostOrSolo);
        SpmtNetRelay.PacketReceivedOnMainThread += OnSpmtNetworkPacket;
        VirtualBotRegistry.RosterChanged += OnRosterChanged;
        BindCompanion();
        RefreshTargetAvatarBar(force: true);
    }

    private void OnRosterChanged() => _rosterCountdown = 0;

    public void SetPanelOpen(bool open)
    {
        _cfg.ChatPanelOpen = open;
        _view.Show(open);
        _cfg.Save(_configPath);
    }

    internal void CycleChannel() => _view.Cycle();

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
        _view.SetMode(_cfg.HumanTakeoverMode);
        _presenceTimer = 0;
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

    internal void Tick(double deltaSec, Rect2 hud, MateLink link)
    {
        var runManager = RunManager.Instance;
        RunState? run = runManager?.DebugOnlyGetState();
        bool playing = run != null && runManager?.HasRunEnded == false;
        _view.SetRole(SpmtNetRelay.IsHostOrSolo, playing && run?.Players.Count == 1);
        if (!SpmtNetRelay.IsHostOrSolo && _tavernManager.Visible) _tavernManager.Hide();
        if (_libraryWasOpen && !_tavernManager.Visible && SpmtNetRelay.IsHostOrSolo) LoadTeamCards();
        _libraryWasOpen = _tavernManager.Visible;
        TickPresence(run, deltaSec);
        _view.SetLink(link);
        bool hostLobby = !playing && VirtualLobbyInjector.CurrentLobby?.NetService is MegaCrit.Sts2.Core.Multiplayer.NetHostGameService;
        _view.SetLobby(hostLobby, hostLobby && !VirtualLobbyInjector.CanEditBots());
        _view.LocalSeat=playing&&run!=null?Scanner.ResolveLocalSeat(run):LobbySelf();
        ObserveSnow(playing?run:null,deltaSec);
        _view.Place(_layer.GetViewport().GetVisibleRect().Size, playing, hud);
        _rosterCountdown -= deltaSec;
        if (_rosterCountdown <= 0)
        {
            RefreshTargetAvatarBar(force: false);
            _rosterCountdown = 0.25;
        }
        _voice.Tick(deltaSec, _cfg.VoiceOutputEnabled);
        _view.VoiceHint(_voice.StatusHint);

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

    private void RefreshVoiceButtons() =>
        _view.SetVoice(_voice.IsContinuousMicEnabled, _voice.IsPushToTalkActive, _cfg.VoiceOutputEnabled);

    private readonly Dictionary<string, string> _teamCards = new();
    private readonly Dictionary<string,(string Art,string Style)> _publicProfiles = new();
    private int _teamSequence;
    private void PublishPersona(int ticket,string hero,string name,string art,string style)
    {
        if(!SpmtNetRelay.IsHostOrSolo || !_view.CurrentInvite(ticket) || !VirtualLobbyInjector.CanAddBot()
            || !VirtualLobbyInjector.CanEditBots()){_view.InviteResult(ticket,"");return;}
        var request=new JsonObject{["op"]="spmt_team_profile",["id"]=++_rpcIdCounter,
            ["profile"]=new JsonObject{["name"]=name,["avatar"]=art,["style"]=style}};
        _client.PostSpireMateRpc(request,null,reply=>{
            if(_disposed || !_view.CurrentInvite(ticket))return;
            string key=reply["card_id"]?.GetValue<string>()??"";
            if(!SpmtNetRelay.IsHostOrSolo || !VirtualLobbyInjector.CanEditBots() || !VirtualLobbyInjector.CanAddBot() ||
                reply["ok"]?.GetValue<bool>()!=true || !key.StartsWith("team_",StringComparison.Ordinal) ||
                VirtualBotRegistry.InUse(key,0)){_view.InviteResult(ticket,"");return;}
            _publicProfiles[key]=(art,style);
            _teamCards[key]=name;
            _view.InviteResult(ticket,key);
            _view.SetTeamCards(_teamCards.Select(pair=>(pair.Key,pair.Value)),true,true);
            ConfigureBot(0,hero,key);
        });
    }
    private bool _libraryWasOpen;
    private void LoadTeamCards()
    {
        if (!SpmtNetRelay.IsHostOrSolo) return;
        int generation = ++_teamSequence;
        var req = new JsonObject { ["op"] = "spmt_list_cards", ["id"] = ++_rpcIdCounter,
            ["names_only"] = true, ["team_previews"] = true, ["include_avatar"] = false };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (_disposed || !SpmtNetRelay.IsHostOrSolo || generation != _teamSequence) return;
            _teamCards.Clear();
            _publicProfiles.Clear();
            if (reply["cards"] is JsonArray cards)
                foreach (var item in cards.OfType<JsonObject>())
                {
                    var id = item["card_id"]?.GetValue<string>();
                    var name = item["name"]?.GetValue<string>();
                    if (!string.IsNullOrWhiteSpace(id) && !string.IsNullOrWhiteSpace(name))
                    {
                        _teamCards[id] = name;
                        if(item["avatar"]?.GetValue<string>() is string art && Array.IndexOf(MateDock.Portraits,art)>=0)
                            _publicProfiles[id]=(art,item["style"]?.GetValue<string>()??"");
                    }
                }
            _view.SetTeamCards(_teamCards.Select(pair => (pair.Key, pair.Value)), reply["cards"] is JsonArray, reply["team_previews"]?.GetValue<bool>()==true);
        });
    }

    private void QuickPick(ulong id, string hero)
    {
        var lobby = VirtualLobbyInjector.CurrentLobby;
        if (lobby?.NetService is not MegaCrit.Sts2.Core.Multiplayer.NetHostGameService ||
            !VirtualLobbyInjector.CanEditBots() || Array.IndexOf(MateDock.Heroes, hero) < 0) return;
        if (hero == "RANDOM") hero = VirtualLobbyInjector.ResolveCharacterModel(hero).Id.Entry;
        var bot = VirtualBotRegistry.GetByNetId(id);
        string? oldHero = bot?.CharacterEntry, oldName = bot?.DisplayName;
        if (id == 0) bot = VirtualBotRegistry.Configure(0, hero, "", "");
        else if (bot != null)
        {
            bot.CharacterEntry = hero;
            if (bot.InteractionMode == BotInteractionMode.Silent)
                bot.DisplayName = VirtualBotRegistry.GetCharacterChineseName(hero) + " Bot";
        }
        if (bot == null) { _view.LobbyError("没有可用席位，请检查队伍人数。"); return; }
        if (!VirtualLobbyInjector.SyncBotsIntoActiveLobby() ||
            !lobby.Players.Exists(p => p.id == bot.BotNetId && p.isReady && p.character.Id.Entry == hero))
        {
            if (id == 0) VirtualBotRegistry.RemoveBot(bot.BotNetId);
            else { bot.CharacterEntry = oldHero!; bot.DisplayName = oldName!; }
            VirtualLobbyInjector.SyncBotsIntoActiveLobby();
            _view.LobbyError("席位同步失败，请检查大厅后重试。");
        }
        else _view.LobbyError("");
        RefreshTargetAvatarBar(true);
    }

    private void ConfigureBot(ulong id, string hero, string card)
    {
        if (!VirtualLobbyInjector.CanEditBots()) return;
        // Only cards offered by the team service may enter a public seat.
        if (card != "" && !_teamCards.ContainsKey(card)) { _view.SquadHint("请先将这位伙伴导入队伍角色库"); return; }
        var bot = VirtualBotRegistry.Configure(id, hero, card, card == "" ? "" : _teamCards[card]);
        if (bot == null) { _view.SquadHint("请检查空余席位和重复角色"); return; }
        if(_publicProfiles.TryGetValue(card,out var profile)){
            bot.PublicAvatar=profile.Art;
            bot.PublicStyle=profile.Style;
        }
        bool synced = VirtualLobbyInjector.EnsureMultiplayerHostLobby(out _) && VirtualLobbyInjector.SyncBotsIntoActiveLobby();
        RefreshTargetAvatarBar(true);
        _view.FocusSeat(bot.BotNetId);
        _view.SquadHint(synced ? "已同步至选人大厅" : "已登记，进入选人大厅后确认席位");
    }

    private void RemoveBot(ulong id)
    {
        if (!VirtualLobbyInjector.CanEditBots() || !VirtualBotRegistry.RemoveBot(id)) return;
        if (VirtualLobbyInjector.CurrentLobby != null && !VirtualLobbyInjector.SyncBotsIntoActiveLobby())
            _view.LobbyError("移除未同步，请重新检查席位。");
        RefreshTargetAvatarBar(true);
    }

    // The game caches nameplates when a seat joins. A persona-only change
    // does not trigger the game's character-change path. Update only virtual seats.
    private static void RefreshLobbyNames()
    {
        if(VirtualLobbyInjector.CurrentLobby==null)return;
        var screen=VirtualLobbyInjector.ActiveCharSelectScreen;
        var players=screen?.FindChild("RemotePlayerContainer",true,false);
        if(players==null)return;
        foreach(var child in players.FindChildren("*","",true,false))
        {
            if(child is not MegaCrit.Sts2.Core.Nodes.Multiplayer.NRemoteLobbyPlayer row)continue;
            var bot=VirtualBotRegistry.GetByNetId(row.PlayerId);
            if(bot==null)continue;
            if(row.FindChild("NameplateLabel",true,false) is not Godot.Label label)continue;
            string display=MateDock.TeamName(bot.CharacterEntry,bot.DisplayName,
                bot.InteractionMode==BotInteractionMode.TavernPersona);
            if(label.Text!=display)label.Text=display;
        }
    }

    private void RefreshTargetAvatarBar(bool force)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        IReadOnlyList<VirtualBotSlot> roster = VirtualBotRegistry.GetBotsSnapshot();

        bool playing = run != null && RunManager.Instance?.HasRunEnded == false;
        if (SpmtNetRelay.IsHostOrSolo)
        {
            int humans = playing ? run!.Players.Count(p => !VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) :
                VirtualLobbyInjector.HumansInLobby;
            _view.SetSquad(humans, playing, VirtualLobbyInjector.CanAddBot(),
                roster.Select(b => new MateDock.SeatInfo(b.BotNetId, b.CharacterEntry,
                    b.InteractionMode == BotInteractionMode.TavernPersona ? b.TavernCardId : "",
                    b.DisplayName, b.InteractionMode == BotInteractionMode.LocalTacticalSignal)).ToArray());
        }
        List<(int Seat, string Label)> targets = new List<(int, string)>();
        if (run != null && run.Players.Count > 1)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                VirtualBotSlot? b = VirtualBotRegistry.GetBotForSeat(run, s);
                if (b != null && b.InteractionMode != BotInteractionMode.Silent)
                {
                    targets.Add((s, b.DisplayName));
                }
            }
        }
        else
        {
            for (int i = 0; i < roster.Count; i++)
            {
                if (roster[i].InteractionMode != BotInteractionMode.Silent) targets.Add((LobbyPosition(roster[i],i), roster[i].DisplayName));
            }
        }

        // A silent AI cannot read or answer messages. Never hide a human teammate.
        int humansHere = run!=null ? run.Players.Count(p=>!VirtualBotRegistry.IsVirtualBotNetId(p.NetId))
            : VirtualLobbyInjector.HumansInLobby;
        _view.SetPublicAvailable(humansHere>1 || targets.Count>0 ||
            (!SpmtNetRelay.IsHostOrSolo && VirtualLobbyInjector.CurrentLobby?.Players.Count>1));
        string sig = string.Join(",", targets.Select(t => $"{t.Seat}:{t.Label}"));
        if (!force && sig == _targetBarSig) return;
        _targetBarSig = sig;
        if(!playing)RefreshLobbyNames();

        _view.SetTargets(targets);
    }

    private void OnVoiceWavCaptured(byte[] wavBytes)
    {
        int voiceChannel = _channelVersion;
        int target = _lockedTargetSeat;
        if (_view.Private || SpmtNetRelay.IsHostOrSolo)
        {
            JsonObject req = new JsonObject
            {
                ["op"] = "spmt_stt",
                ["id"] = ++_rpcIdCounter,
            };
            _client.PostSpireMateRpc(req, wavBytes, reply =>
            {
                if (_disposed || voiceChannel != _channelVersion || (!_view.Private && target != _lockedTargetSeat)) return;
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
            }, _view.Private ? _cfg.CompanionPort : null);
        }
        else
        {
            // Connected Teammate Client sends compact base64 WAV to Host for STT + Bot reply!
            RunState? run = RunManager.Instance?.DebugOnlyGetState();
            int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : LobbySelf();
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
        if (_view.Private) { SendPrivate(message); return; }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : LobbySelf();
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
        if (_view.Private)
        {
            SendPrivate(triggerKind switch
            {
                "quick_ask_move" => "这回合怎么打比较好？",
                "quick_rate_pick" => "帮我看看现在的手牌吧。",
                _ => "嘿，今天怎么样？"
            });
            return;
        }
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        int mySeat = run != null ? Scanner.ResolveLocalSeat(run) : LobbySelf();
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
                AppendSystemNotice("当前没有会聊天的 AI 队友。房主可在开局前选择聊天角色。");
            }
            return;
        }

        string targetMode = targetSeat >= 0 ? "single" : "team";
        JsonObject req = new JsonObject
        {
            ["op"] = "spmt_chat",
            ["id"] = ++_rpcIdCounter,
            ["game"] = ChatSession,
            ["target_mode"] = targetMode,
            ["one_reply"] = true,
            ["target_seat"] = targetSeat >= 0 ? targetSeat : null,
            ["bots"] = botsArr,
            ["message"] = message,
            ["speaker_name"] = speakerName,
            ["speaker_seat"] = speakerSeat,
            ["trigger_kind"] = triggerKind,
            ["include_tts"] = _cfg.VoiceOutputEnabled,
            ["team_snapshot"] = BuildLiveTeamSnapshotJson(run),
        };

        int room = _roomVersion;
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (_disposed || room != _roomVersion || !SpmtNetRelay.IsHostOrSolo) return;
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
                string bName = ro["bot_name"]?.GetValue<string>() ?? "AI 队友";
                // Label the reply with the identity at send time, even after a lobby edit.
                var sender=botsArr.OfType<JsonObject>().FirstOrDefault(b=>b["seat"]?.GetValue<int>()==bSeat);
                if(sender!=null)bName=MateDock.TeamName(sender["character"]?.GetValue<string>()??"",
                    sender["bot_name"]?.GetValue<string>()??bName,sender["mode"]?.GetValue<int>()==3);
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
            case "mate_status_req" when SpmtNetRelay.IsHostOrSolo:
                ReceivePresence(SpmtNetRelay.HumanSeat(senderId), hdr, true);
                break;
            case "mate_status" when !SpmtNetRelay.IsHostOrSolo:
                ReceivePresence(hdr["seat"]?.GetValue<int>() ?? -1, hdr, false);
                break;
            case "chat_msg" when !SpmtNetRelay.IsHostOrSolo:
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
                int seat = SpmtNetRelay.HumanSeat(senderId);
                if (seat < 0) return;
                string speaker = VirtualBotRegistry.GetSeatDisplayName(RunManager.Instance?.DebugOnlyGetState(), seat);
                int tSeat = hdr["target_seat"]?.GetValue<int>() ?? -1;
                string tHint = ResolveTargetHintLabel(RunManager.Instance?.DebugOnlyGetState(), tSeat);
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
                int seat = SpmtNetRelay.HumanSeat(senderId);
                if (seat < 0) return;
                string speaker = VirtualBotRegistry.GetSeatDisplayName(RunManager.Instance?.DebugOnlyGetState(), seat);
                int tSeat = hdr["target_seat"]?.GetValue<int>() ?? -1;
                string wavB64 = hdr["wav_b64"]?.GetValue<string>() ?? "";
                if (string.IsNullOrEmpty(wavB64)) break;

                JsonObject sttReq = new JsonObject
                {
                    ["op"] = "spmt_stt",
                    ["id"] = ++_rpcIdCounter,
                    ["wav_b64"] = wavB64,
                };
                int room = _roomVersion;
                _client.PostSpireMateRpc(sttReq, null, rep =>
                {
                    if (_disposed || room != _roomVersion || !SpmtNetRelay.IsHostOrSolo || SpmtNetRelay.HumanSeat(senderId) != seat) return;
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
                if (b != null && b.InteractionMode != BotInteractionMode.Silent)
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
                if (b.InteractionMode == BotInteractionMode.Silent) continue;
                arr.Add(new JsonObject
                {
                    ["seat"] = LobbyPosition(b,i),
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

    private static int LobbySelf()
    {
        var lobby=VirtualLobbyInjector.CurrentLobby;
        if(lobby!=null)
            foreach(var player in lobby.Players)
                if(player.id==lobby.NetService.NetId)return player.slotId;
        return SpmtNetRelay.IsHostOrSolo?0:1;
    }

    private static int LobbyPosition(VirtualBotSlot member,int index)
    {
        var lobby=VirtualLobbyInjector.CurrentLobby;
        if(lobby!=null)
            foreach(var player in lobby.Players)
                if(player.id==member.BotNetId)return player.slotId;
        return VirtualLobbyInjector.HumansInLobby+index;
    }

    private static string ResolveTargetHintLabel(RunState? run, int targetSeat)
    {
        if (targetSeat < 0) return "";
        if (run != null && targetSeat < run.Players.Count)
        {
            return $"@{targetSeat + 1}P·{MateDock.ShortName(VirtualBotRegistry.GetSeatDisplayName(run, targetSeat))}";
        }
        IReadOnlyList<VirtualBotSlot> roster = VirtualBotRegistry.GetBotsSnapshot();
        for(int idx=0;idx<roster.Count;idx++)
            if(LobbyPosition(roster[idx],idx)==targetSeat)
                return $"@{targetSeat+1}P·{MateDock.ShortName(roster[idx].DisplayName)}";
        return $"@{targetSeat + 1}P";
    }

    private void AppendSystemNotice(string text)
    {
        if (!_disposed) _view.Notice(text);
    }

    private void AppendChatBubble(int seat, string sender, string targetHint, string text)
    {
        if (_disposed) return;
        _view.Post(MateDock.Team, seat, sender, targetHint, text);
        string header = string.IsNullOrEmpty(targetHint) ? sender : $"{sender}  {targetHint}";
        _plainHistoryForSave.Add($"{header}: {text}");
        if (_plainHistoryForSave.Count > 30) _plainHistoryForSave.RemoveAt(0);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ObserveSnow(null,0);
        SpmtNetRelay.PacketReceivedOnMainThread -= OnSpmtNetworkPacket;
        VirtualBotRegistry.RosterChanged -= OnRosterChanged;
        _tavernManager.Detach();
        _voice.Dispose();
        if (GodotObject.IsInstanceValid(_layer)) _layer.QueueFree();
    }
}
