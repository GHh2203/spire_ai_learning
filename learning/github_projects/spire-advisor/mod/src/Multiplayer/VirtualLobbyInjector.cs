using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Game.Lobby;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Lobby;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Nodes.Screens.CharacterSelect;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Runs;
using MegaCrit.Sts2.Core.Unlocks;

namespace SpireAdvisor.Multiplayer;

/// <summary>
/// Steam-compliant virtual AI teammate lobby & NetHostGameService closed-loop injector.
///
/// Key invariants:
/// 1. Virtual Bot NetIds (0x53504D41_54450001..0004) are resolved locally in PlatformUtil.GetPlayerName* and
///    swallowed in NetHostGameService.SendMessageToClientInternal so they NEVER reach steam_api64.dll or ENet sockets.
/// 2. The host sends the final ready seat in PlayerJoinedMessage. Later changes
///    to a virtual seat travel in the host's SpireMate roster.
/// 3. Handles lockstep CombatStateSynchronizer (SyncPlayerDataMessage), remote hook enqueues, action resumes,
///    and room-exit reward skips automatically for virtual Bot seats.
/// </summary>
public static class VirtualLobbyInjector
{
    public static StartRunLobby? ActiveLobby { get; private set; }
    public static NCharacterSelectScreen? ActiveCharSelectScreen { get; private set; }

    public static StartRunLobby? CurrentLobby =>
        GodotObject.IsInstanceValid(ActiveCharSelectScreen) && ActiveCharSelectScreen!.IsInsideTree()
            && ActiveCharSelectScreen.IsVisibleInTree() ? ActiveLobby : null;

    public static int HumansInLobby =>
        CurrentLobby?.Players.Count(player => !VirtualBotRegistry.IsVirtualBotNetId(player.id)) ?? 1;

    public static bool CanEditBots()
    {
        var run = MegaCrit.Sts2.Core.Runs.RunManager.Instance;
        var lobby = CurrentLobby;
        if (lobby != null && (lobby._isBeginningRun || lobby.Players.Exists(p => p.id == lobby.NetService.NetId && p.isReady)))
            return false;
        return SpmtNetRelay.IsHostOrSolo && (run?.DebugOnlyGetState() == null || run.HasRunEnded);
    }

    public static bool CanAddBot() =>
        CanEditBots() && Ui.MatePolicy.CanAdd(true, HumansInLobby, VirtualBotRegistry.Count);

    private static readonly Random s_rng = new Random();

    private static void PatchRequired(Harmony h, MethodInfo? target, string label, HarmonyMethod? prefix = null, HarmonyMethod? postfix = null)
    {
        if (target == null)
        {
            Log.Error($"[SpireMate] Required Harmony target missing: {label}");
            return;
        }
        h.Patch(target, prefix: prefix, postfix: postfix);
    }

    public static void Install(Harmony h)
    {
        // 1. Intercept PlatformUtil.GetPlayerName / GetPlayerNameRaw for virtual Bot IDs (never touches Steamworks!)
        PatchRequired(h,
            AccessTools.Method(typeof(PlatformUtil), nameof(PlatformUtil.GetPlayerName), new[] { typeof(PlatformType), typeof(ulong) }),
            "PlatformUtil.GetPlayerName",
            prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GetPlayerNamePrefix)));
        PatchRequired(h,
            AccessTools.Method(typeof(PlatformUtil), nameof(PlatformUtil.GetPlayerNameRaw), new[] { typeof(PlatformType), typeof(ulong) }),
            "PlatformUtil.GetPlayerNameRaw",
            prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GetPlayerNamePrefix)));

        // 2. Capture active StartRunLobby on NCharacterSelectScreen + auto-ready saved Virtual Bots on NMultiplayerLoadGameScreen!
        PatchRequired(h,
            AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeMultiplayerAsHost)),
            "NCharacterSelectScreen.InitializeMultiplayerAsHost",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnCharSelectHostReadyPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeSingleplayer)),
            "NCharacterSelectScreen.InitializeSingleplayer",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnCharSelectNonHostPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(NMultiplayerLoadGameScreen), nameof(NMultiplayerLoadGameScreen.InitializeAsHost)),
            "NMultiplayerLoadGameScreen.InitializeAsHost",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnLoadGameHostReadyPostfix)));

        PatchRequired(h,
            AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeMultiplayerAsClient)),
            "NCharacterSelectScreen.InitializeMultiplayerAsClient",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnCharSelectNonHostPostfix)));

        // 3. Intercept concrete NetHost implementations (SteamHost & ENetHost) so virtual Bot IDs never hit Steamworks/ENet sockets!
        string[] concreteHosts =
        {
            "MegaCrit.Sts2.Core.Multiplayer.Transport.Steam.SteamHost",
            "MegaCrit.Sts2.Core.Multiplayer.Transport.ENet.ENetHost",
        };
        foreach (string hostTypeName in concreteHosts)
        {
            Type? ht = typeof(RunManager).Assembly.GetType(hostTypeName);
            if (ht == null || ht.IsAbstract) continue;
            MethodInfo? sendMethod = AccessTools.Method(ht, nameof(MegaCrit.Sts2.Core.Multiplayer.Transport.NetHost.SendMessageToClient));
            if (sendMethod != null && !sendMethod.IsAbstract)
            {
                h.Patch(sendMethod, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(NetHostSendToClientPrefix)));
            }
            MethodInfo? discMethod = AccessTools.Method(ht, nameof(MegaCrit.Sts2.Core.Multiplayer.Transport.NetHost.DisconnectClient));
            if (discMethod != null && !discMethod.IsAbstract)
            {
                h.Patch(discMethod, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(NetHostDisconnectClientPrefix)));
            }
        }

        // 4. Hook CombatStateSynchronizer.StartSync (MegaCrit.Sts2.Core.Multiplayer.CombatStateSynchronizer)
        //    so virtual Bot seats reply with SyncPlayerDataMessage on run start and every map-point entry!
        PatchRequired(h,
            AccessTools.Method(typeof(CombatStateSynchronizer), nameof(CombatStateSynchronizer.StartSync)),
            "CombatStateSynchronizer.StartSync",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(CombatStartSyncPostfix)));

        // 5. End-of-Turn Phase 1 Relay (CombatModule.cs:206-243): when local host player enqueues ReadyToBeginEnemyTurnAction,
        //    relay ReadyToBeginEnemyTurnAction for every virtual Bot seat (alive or dead) so SetReadyToBeginEnemyTurn completes!
        PatchRequired(h,
            AccessTools.Method(typeof(ActionQueueSet), nameof(ActionQueueSet.EnqueueWithoutSynchronizing)),
            "ActionQueueSet.EnqueueWithoutSynchronizing",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnActionEnqueuedPostfix)));

        // 6. Remote virtual Bot choice/hook/resume/room-exit/act-change duties (strictly scoped to IsVirtualBotNetId!)
        PatchRequired(h,
            AccessTools.Method(typeof(GenericHookGameAction), nameof(GenericHookGameAction.SetChoiceContext)),
            "GenericHookGameAction.SetChoiceContext",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(HookSetChoiceContextPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(GameActionPlayerChoiceContext), nameof(GameActionPlayerChoiceContext.SignalPlayerChoiceEnded)),
            "GameActionPlayerChoiceContext.SignalPlayerChoiceEnded",
            prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GameActionChoiceEndedPrefix)));
        PatchRequired(h,
            AccessTools.Method(typeof(HookPlayerChoiceContext), nameof(HookPlayerChoiceContext.SignalPlayerChoiceEnded)),
            "HookPlayerChoiceContext.SignalPlayerChoiceEnded",
            prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(HookChoiceEndedPrefix)));
        PatchRequired(h,
            AccessTools.Method(typeof(RewardsSetSynchronizer), nameof(RewardsSetSynchronizer.BeforeLeavingRoom)),
            "RewardsSetSynchronizer.BeforeLeavingRoom",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(BeforeLeavingRoomRewardsPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(RestSiteSynchronizer), nameof(RestSiteSynchronizer.BeforeLocalRestSiteExited)),
            "RestSiteSynchronizer.BeforeLocalRestSiteExited",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(BeforeLocalRestSiteExitedPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(MerchantSynchronizer), nameof(MerchantSynchronizer.BeforeLocalMerchantExited)),
            "MerchantSynchronizer.BeforeLocalMerchantExited",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(BeforeLocalMerchantExitedPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(ActChangeSynchronizer), nameof(ActChangeSynchronizer.SetLocalPlayerReady)),
            "ActChangeSynchronizer.SetLocalPlayerReady",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnLocalActReadyPostfix)));
        PatchRequired(h,
            AccessTools.Method(typeof(RunManager), nameof(RunManager.CleanUp)),
            "RunManager.CleanUp",
            postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnRunCleanUpPostfix)));

        Log.Info("[SpireMate] VirtualLobbyInjector multiplayer lockstep patches installed");
    }

    private static bool GetPlayerNamePrefix(ulong playerId, ref string __result)
    {
        if (!VirtualBotRegistry.IsVirtualBotNetId(playerId)) return true;
        VirtualBotSlot? bot = VirtualBotRegistry.GetByNetId(playerId);
        __result = bot != null ? $"{SpireAdvisor.Ui.MateDock.TeamName(bot.CharacterEntry,bot.DisplayName,bot.InteractionMode==BotInteractionMode.TavernPersona)}" : $"AI 队友 #{playerId & 0xFF}";
        return false;
    }

    private static bool NetHostSendToClientPrefix(ulong peerId) =>
        !VirtualBotRegistry.IsVirtualBotNetId(peerId);

    private static bool NetHostDisconnectClientPrefix(ulong peerId) =>
        !VirtualBotRegistry.IsVirtualBotNetId(peerId);

    private static bool _upgradingSolo;

    private static void OnCharSelectHostReadyPostfix(NCharacterSelectScreen __instance)
    {
        ActiveCharSelectScreen = __instance;
        ActiveLobby = __instance.Lobby;
        // The solo-upgrade caller syncs the roster once after initialization.
        if (!_upgradingSolo && VirtualBotRegistry.Count > 0) SyncBotsIntoActiveLobby();
    }

    private static void OnCharSelectNonHostPostfix(NCharacterSelectScreen __instance)
    {
        ActiveCharSelectScreen = __instance;
        ActiveLobby = __instance.Lobby;
    }

    private static void OnLoadGameHostReadyPostfix(NMultiplayerLoadGameScreen __instance, SerializableRun run)
    {
        try
        {
            LoadRunLobby? loadLobby = __instance._runLobby;
            if (loadLobby == null || run?.Players == null) return;
            CompanionSaveStore.TryRestoreForLoadedLobby(run.Players);
            foreach (SerializablePlayer sp in run.Players)
            {
                if (!VirtualBotRegistry.IsVirtualBotNetId(sp.NetId)) continue;
                if (loadLobby.Players.Exists(p => p.id == sp.NetId)) continue;
                LoadRunLobbyPlayer lp = new LoadRunLobbyPlayer
                {
                    id = sp.NetId,
                    isModded = true,
                    isReady = false,
                };
                loadLobby.Players.Add(lp);
                loadLobby.LobbyListener?.PlayerConnected(lp);
                loadLobby.HandlePlayerReadyMessage(new LobbyPlayerSetReadyMessage { ready = true }, sp.NetId);
                BroadcastLobbyStruct("MegaCrit.Sts2.Core.Multiplayer.Messages.Lobby.PlayerReconnectedMessage", ("lobbyPlayer", lp));
            }
            Log.Info("[SpireMate] Auto-reconnected saved virtual AI teammates into LoadRunLobby");
        }
        catch (Exception e)
        {
            Log.Warn("OnLoadGameHostReadyPostfix warning: " + e.Message);
        }
    }

    /// <summary>
    /// Converts a Singleplayer character select screen into a local ENet Host multiplayer lobby on-the-fly
    /// if the user clicks "+ 添加 AI 队友" from Solo Character Select without having opened Multiplayer -> Host first!
    /// </summary>
    public static bool EnsureMultiplayerHostLobby(out string error)
    {
        error = "";
        if (CurrentLobby != null && ActiveCharSelectScreen != null && CanEditBots())
        {
            if (ActiveCharSelectScreen.Lobby != null && ActiveCharSelectScreen.Lobby.NetService is NetHostGameService)
            {
                ActiveLobby = ActiveCharSelectScreen.Lobby;
                return true;
            }
            // Upgrade solo character select screen to local ENet host automatically so user can add 1-3 bots with 1 click!
            try
            {
                NetHostGameService localHost = new NetHostGameService(PeerVersionInfo.LocalDefault());
                NetErrorInfo? err = localHost.StartENetHost(33771, 4);
                if (err.HasValue)
                {
                    // Retry with dynamic port fallback
                    err = localHost.StartENetHost(33772, 4);
                }
                if (!err.HasValue)
                {
                    _upgradingSolo = true;
                    try { ActiveCharSelectScreen.InitializeMultiplayerAsHost(localHost, 4); }
                    finally { _upgradingSolo = false; }
                    ActiveLobby = ActiveCharSelectScreen.Lobby;
                    Log.Info("SpireMate upgraded character select screen to local multiplayer Host lobby for AI teammates");
                    return ActiveLobby != null;
                }
                error = "本地联机主机端口启动失败";
                return false;
            }
            catch (Exception e)
            {
                error = "请从主菜单【多人游戏 -> 创建主机】进入选人界面后再添加 AI 队友 (" + e.Message + ")";
                return false;
            }
        }
        error = "请先进入【选人界面】（单人选人或多人创建主机大厅）再添加本局 AI 队友";
        return false;
    }

    internal static void ApplyGuestHeroes(IEnumerable<VirtualBotSlot> roster)
    {
        var lobby = CurrentLobby;
        if (lobby?.NetService is not NetClientGameService || lobby._isBeginningRun) return;
        foreach (var bot in roster)
        {
            // Never create seats on guests or re-roll a host choice.
            if (!VirtualBotRegistry.IsVirtualBotNetId(bot.BotNetId) || bot.CharacterEntry == "RANDOM" ||
                Array.IndexOf(VirtualBotRegistry.SupportedCharacterEntries, bot.CharacterEntry) < 0) continue;
            int index = lobby.Players.FindIndex(p => p.id == bot.BotNetId);
            if (index >= 0 && lobby.Players[index].character.Id.Entry != bot.CharacterEntry)
                lobby.ChangeCharacter(bot.BotNetId, ResolveCharacterModel(bot.CharacterEntry), false);
        }
    }

    public static CharacterModel ResolveCharacterModel(string entry)
    {
        IReadOnlyList<CharacterModel> allChars = ModelDb.AllCharacters.ToList();
        string norm = (entry ?? "").Trim().ToUpperInvariant();
        if (norm == "RANDOM" || string.IsNullOrEmpty(norm))
        {
            return allChars[s_rng.Next(allChars.Count)];
        }
        foreach (CharacterModel c in allChars)
        {
            if (string.Equals(c.Id.Entry, norm, StringComparison.OrdinalIgnoreCase)
                || c.Id.Entry.Contains(norm, StringComparison.OrdinalIgnoreCase))
            {
                return c;
            }
        }
        return allChars[0];
    }

    public static bool SyncBotsIntoActiveLobby()
    {
        StartRunLobby? lobby = ActiveLobby;
        if (lobby == null || lobby._isBeginningRun) return false;
        if (lobby.NetService is not NetHostGameService) return false;

        try
        {
            IReadOnlyList<VirtualBotSlot> desired = VirtualBotRegistry.GetBotsSnapshot();
            HashSet<ulong> desiredIds = new HashSet<ulong>(desired.Select(b => b.BotNetId));

            // 1. Remove any virtual bots from lobby that were deleted from VirtualBotRegistry
            for (int i = lobby.Players.Count - 1; i >= 0; i--)
            {
                ulong pid = lobby.Players[i].id;
                if (VirtualBotRegistry.IsVirtualBotNetId(pid) && !desiredIds.Contains(pid))
                {
                    lobby.OnDisconnectedFromClientAsHost(pid, default);
                }
            }

            // 2. Add or update each desired virtual bot in lobby
            UnlockState hostUnlocks = lobby.GetUnlockState();
            SerializableUnlockState serUnlocks = hostUnlocks.ToSerializable();
            int maxAsc = Math.Max(10, lobby.MaxAscension);

            foreach (VirtualBotSlot bot in desired)
            {
                bool alreadyIn = lobby.Players.Exists(p => p.id == bot.BotNetId);
                if (!alreadyIn)
                {
                    if (lobby.Players.Count >= 4) return false;
                    var added = lobby.TryAddPlayerInFirstAvailableSlot(serUnlocks, maxAsc, maxAsc, true, bot.BotNetId);
                    if (!added.HasValue) return false;

                    ActiveCharSelectScreen?.PlayerConnected(added.Value);
                }

                var current = lobby.Players.Find(p => p.id == bot.BotNetId);
                if (alreadyIn && current.isReady && (bot.CharacterEntry == "RANDOM" ||
                    string.Equals(current.character.Id.Entry, bot.CharacterEntry, StringComparison.OrdinalIgnoreCase))) continue;
                var charModel = ResolveCharacterModel(bot.CharacterEntry);
                if (bot.CharacterEntry == "RANDOM") bot.CharacterEntry = charModel.Id.Entry;
                lobby.ChangeCharacter(bot.BotNetId, charModel, false);
                if (!current.isReady) lobby.HandlePlayerReadyMessage(new LobbyPlayerSetReadyMessage { ready = true }, bot.BotNetId);
                if (!alreadyIn)
                {
                    // Publish the selected character and ready state, not the temporary default.
                    var joined = lobby.Players.Find(p => p.id == bot.BotNetId);
                    BroadcastLobbyStruct("MegaCrit.Sts2.Core.Multiplayer.Messages.Lobby.PlayerJoinedMessage", ("lobbyPlayer", joined));
                }
            }

            SpmtNetRelay.BroadcastBotRosterFromHost();
            return true;
        }
        catch (Exception e)
        {
            Log.Warn("SyncBotsIntoActiveLobby error: " + e.Message);
            return false;
        }
    }

    private static void BroadcastLobbyStruct(string fullTypeName, params (string Field, object Value)[] fields)
    {
        try
        {
            if (ActiveLobby?.NetService is not NetHostGameService hostSvc) return;
            Type? msgType = typeof(RunManager).Assembly.GetType(fullTypeName);
            if (msgType == null) return;
            object boxed = Activator.CreateInstance(msgType)!;
            foreach ((string fName, object fVal) in fields)
            {
                FieldInfo? fi = msgType.GetField(fName, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                fi?.SetValue(boxed, fVal);
            }
            MethodInfo? sendAll = typeof(NetHostGameService)
                .GetMethods(BindingFlags.Public | BindingFlags.Instance)
                .FirstOrDefault(m => m.Name == nameof(NetHostGameService.SendMessage) && m.IsGenericMethodDefinition && m.GetParameters().Length == 1);
            sendAll?.MakeGenericMethod(msgType).Invoke(hostSvc, new[] { boxed });
        }
        catch (Exception e)
        {
            Log.Warn($"BroadcastLobbyStruct({fullTypeName}) skipped: {e.Message}");
        }
    }

    /// <summary>Process a virtual peer's message as the host would after deserialization.</summary>
    public static void DeliverFromVirtualBot<T>(T message, ulong botNetId) where T : INetMessage
    {
        if (!VirtualBotRegistry.IsVirtualBotNetId(botNetId) ||
            RunManager.Instance?.NetService is not NetHostGameService hostSvc) return;
        try
        {
            DispatchBotMessage(hostSvc, message, botNetId);
        }
        catch (Exception e)
        {
            Log.Warn($"DeliverFromVirtualBot<{typeof(T).Name}>({botNetId:X}) failed: {e.Message}");
        }
    }

    private static void DispatchBotMessage(NetHostGameService host, INetMessage message, ulong botNetId)
    {
        // Match NetHostGameService.OnPacketReceived. RequestEnqueueAction is host-only:
        // the game itself sends the resulting action, so forwarding it here would duplicate it.
        if (message.ShouldBroadcast)
        {
            host.BroadcastMessage(message, botNetId, message.Mode.ToChannelId(), botNetId);
        }
        host._messageBus.SendMessageToAllHandlers(message, botNetId);
    }

    // ---- Lockstep Sync & Remote Choice Duties for Virtual Bot Seats ----

    private static void CombatStartSyncPostfix(CombatStateSynchronizer __instance)
    {
        RunState? run = __instance._runState ?? RunManager.Instance?.DebugOnlyGetState();
        if (run == null || RunManager.Instance?.NetService is not NetHostGameService) return;

        int syncedCount = 0;
        for (int s = 0; s < run.Players.Count; s++)
        {
            Player p = run.Players[s];
            if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
            ulong botId = p.NetId;
            SerializablePlayer snap = p.ToSerializable();
            syncedCount++;
            Callable.From(() =>
            {
                DeliverFromVirtualBot(new SyncPlayerDataMessage { player = snap }, botId);
            }).CallDeferred();
        }
        if (syncedCount > 0)
        {
            Log.Info($"[SpireMate] Queued SyncPlayerDataMessage for {syncedCount} virtual AI teammate(s)");
        }
        CompanionSaveStore.SaveForActiveRun(run);
    }

    private static void OnActionEnqueuedPostfix(GameAction gameAction)
    {
        if (gameAction is not ReadyToBeginEnemyTurnAction) return;
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || run.Players.Count <= 1 || rm.NetService is not NetHostGameService) return;
        if (gameAction.OwnerId != LocalContext.NetId) return;

        Callable.From(() =>
        {
            RunManager? curRm = RunManager.Instance;
            RunState? curRun = curRm?.DebugOnlyGetState();
            if (curRm == null || curRun == null || !CombatManager.Instance.IsInProgress) return;
            RunLocation loc = curRm.RunLocationTargetedBuffer.CurrentLocation;
            for (int s = 0; s < curRun.Players.Count; s++)
            {
                Player p = curRun.Players[s];
                if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
                DeliverFromVirtualBot(new RequestEnqueueActionMessage
                {
                    action = new ReadyToBeginEnemyTurnAction(p).ToNetAction(),
                    location = loc,
                }, p.NetId);
            }
        }).CallDeferred();
    }

    private static void HookSetChoiceContextPostfix(GenericHookGameAction __instance)
    {
        if (!VirtualBotRegistry.IsVirtualBotNetId(__instance.OwnerId)) return;
        if (RunManager.Instance?.NetService is not NetHostGameService) return;
        ulong ownerId = __instance.OwnerId;
        uint hookId = __instance.HookId;
        GameActionType actionType = __instance.ActionType;
        Callable.From(() =>
        {
            RunManager? rm = RunManager.Instance;
            if (rm == null) return;
            DeliverFromVirtualBot(new RequestEnqueueHookActionMessage
            {
                hookActionId = hookId,
                gameActionType = actionType,
                location = rm.RunLocationTargetedBuffer.CurrentLocation,
            }, ownerId);
        }).CallDeferred();
    }

    private static void GameActionChoiceEndedPrefix(GameActionPlayerChoiceContext __instance)
    {
        PostVirtualBotResume(__instance.Action);
    }

    private static void HookChoiceEndedPrefix(HookPlayerChoiceContext __instance)
    {
        PostVirtualBotResume(__instance.GameAction);
    }

    private static void PostVirtualBotResume(GameAction? action)
    {
        if (action == null || !VirtualBotRegistry.IsVirtualBotNetId(action.OwnerId)) return;
        if (RunManager.Instance?.NetService is not NetHostGameService) return;
        if (action.Id is not uint actionId) return;
        ulong ownerId = action.OwnerId;
        Callable.From(() =>
        {
            RunManager? rm = RunManager.Instance;
            if (rm == null) return;
            DeliverFromVirtualBot(new RequestResumeActionAfterPlayerChoiceMessage
            {
                actionId = actionId,
                location = rm.RunLocationTargetedBuffer.CurrentLocation,
            }, ownerId);
        }).CallDeferred();
    }

    private static void BeforeLeavingRoomRewardsPostfix(RewardsSetSynchronizer __instance)
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || RunManager.Instance?.NetService is not NetHostGameService) return;
        RunLocation loc = RunManager.Instance.RunLocationTargetedBuffer.CurrentLocation;
        try
        {
            for (int s = 0; s < run.Players.Count && s < __instance._rewardStates.Count; s++)
            {
                Player p = run.Players[s];
                if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
                var stack = __instance._rewardStates[s].rewardsStack;
                int guard = stack.Count;
                while (stack.Count > 0 && guard-- > 0)
                {
                    RewardsSet topSet = stack[stack.Count - 1].set;
                    DeliverFromVirtualBot(new RewardSetSkippedMessage { location = loc, setId = topSet.Id }, p.NetId);
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("BeforeLeavingRoomRewardsPostfix virtual bot cleanup skipped: " + e.Message);
        }
    }

    // MerchantRoom.BeforeExit runs locally on each peer after travel is committed.
    // Only the virtual seats lack an ExitingMerchantRoomMessage. The game's own
    // MarkPlayerLeaving is idempotent and keeps the barrier intact for humans.
    private static void BeforeLocalMerchantExitedPostfix(MerchantSynchronizer __instance)
    {
        int count = 0;
        foreach (var player in __instance._runState.Players)
        {
            if (!VirtualBotRegistry.IsVirtualBotNetId(player.NetId)) continue;
            __instance.MarkPlayerLeaving(player.NetId);
            count++;
        }
        if (count != 0) Log.Info($"Merchant exit acknowledged for {count} virtual seats");
    }

    private static void BeforeLocalRestSiteExitedPostfix(RestSiteSynchronizer __instance)
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || rm.NetService is not NetHostGameService) return;
        RunLocation loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        try
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                Player p = run.Players[s];
                if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
                if (__instance.GetOptionsForPlayer(p).Count > 0)
                {
                    DeliverFromVirtualBot(new RestSiteSkippedMessage { Location = loc }, p.NetId);
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("BeforeLocalRestSiteExitedPostfix virtual bot cleanup skipped: " + e.Message);
        }
    }

    private static void OnLocalActReadyPostfix(ActChangeSynchronizer __instance)
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || rm.NetService is not NetHostGameService) return;
        int actIdx = run.CurrentActIndex;
        Callable.From(() =>
        {
            RunManager? curRm = RunManager.Instance;
            RunState? curRun = curRm?.DebugOnlyGetState();
            if (curRm == null || curRun == null || curRun.CurrentActIndex != actIdx) return;
            RunLocation loc = curRm.RunLocationTargetedBuffer.CurrentLocation;
            for (int s = 0; s < curRun.Players.Count; s++)
            {
                Player p = curRun.Players[s];
                if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
                if (__instance._readyPlayers != null && s < __instance._readyPlayers.Count && __instance._readyPlayers[s]) continue;
                DeliverFromVirtualBot(new RequestEnqueueActionMessage
                {
                    action = new VoteToMoveToNextActAction(p, actIdx).ToNetAction(),
                    location = loc,
                }, p.NetId);
            }
        }).CallDeferred();
    }

    private static void OnRunCleanUpPostfix(RunManager __instance)
    {
        try
        {
            // Prevent vanilla StS2 stale disposed RunLobby leak into subsequent singleplayer runs (SpireHost lead ruling Q10)
            if (__instance.RunLobby != null)
            {
                __instance.RunLobby = null;
            }
        }
        catch { }
    }
}
