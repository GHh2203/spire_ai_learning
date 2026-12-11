using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using Godot;
using HarmonyLib;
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
/// 2. Real Steam / ENet human teammates connected to the same StartRunLobby receive normal PlayerJoinedMessage /
///    LobbyPlayerChangedCharacterMessage / LobbyPlayerSetReadyMessage broadcasts from the Host, so all human players
///    see the virtual AI teammates in both the lobby and the entire run!
/// 3. Handles lockstep CombatStateSynchronizer (SyncPlayerDataMessage), remote hook enqueues, action resumes,
///    and room-exit reward skips automatically for virtual Bot seats.
/// </summary>
public static class VirtualLobbyInjector
{
    public static StartRunLobby? ActiveLobby { get; private set; }
    public static NCharacterSelectScreen? ActiveCharSelectScreen { get; private set; }

    private static readonly Random s_rng = new Random();

    public static void Install(Harmony h)
    {
        // 1. Intercept PlatformUtil.GetPlayerName / GetPlayerNameRaw for virtual Bot IDs (never touches Steamworks!)
        var getName = AccessTools.Method(typeof(PlatformUtil), nameof(PlatformUtil.GetPlayerName), new[] { typeof(PlatformType), typeof(ulong) });
        if (getName != null)
        {
            h.Patch(getName, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GetPlayerNamePrefix)));
        }
        var getNameRaw = AccessTools.Method(typeof(PlatformUtil), nameof(PlatformUtil.GetPlayerNameRaw), new[] { typeof(PlatformType), typeof(ulong) });
        if (getNameRaw != null)
        {
            h.Patch(getNameRaw, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GetPlayerNamePrefix)));
        }

        // 2. Capture active StartRunLobby on NCharacterSelectScreen
        var initHost = AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeMultiplayerAsHost));
        if (initHost != null)
        {
            h.Patch(initHost, postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnCharSelectHostReadyPostfix)));
        }
        var initSingle = AccessTools.Method(typeof(NCharacterSelectScreen), nameof(NCharacterSelectScreen.InitializeSingleplayer));
        if (initSingle != null)
        {
            h.Patch(initSingle, postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(OnCharSelectSinglePostfix)));
        }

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

        // Hook CombatStateSynchronizer.StartSync so virtual Bot seats reply with SyncPlayerDataMessage on map-point entry!
        Type? syncType = typeof(RunManager).Assembly.GetType("MegaCrit.Sts2.Core.Multiplayer.Game.CombatStateSynchronizer");
        MethodInfo? startSync = syncType != null ? AccessTools.Method(syncType, "StartSync") : null;
        if (startSync != null)
        {
            h.Patch(startSync, postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(CombatStartSyncPostfix)));
        }

        // 4. Remote virtual Bot choice/hook/resume duties (from RemoteSeatPatches.cs, strictly scoped to IsVirtualBotNetId!)
        var hookSetCtx = AccessTools.Method(typeof(GenericHookGameAction), nameof(GenericHookGameAction.SetChoiceContext));
        if (hookSetCtx != null)
        {
            h.Patch(hookSetCtx, postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(HookSetChoiceContextPostfix)));
        }
        var resumeGa = AccessTools.Method(typeof(GameActionPlayerChoiceContext), nameof(GameActionPlayerChoiceContext.SignalPlayerChoiceEnded));
        if (resumeGa != null)
        {
            h.Patch(resumeGa, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(GameActionChoiceEndedPrefix)));
        }
        var resumeHook = AccessTools.Method(typeof(HookPlayerChoiceContext), nameof(HookPlayerChoiceContext.SignalPlayerChoiceEnded));
        if (resumeHook != null)
        {
            h.Patch(resumeHook, prefix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(HookChoiceEndedPrefix)));
        }
        var beforeLeaveRewards = AccessTools.Method(
            typeof(MegaCrit.Sts2.Core.Multiplayer.Game.RewardsSetSynchronizer),
            "BeforeLeavingRoom");
        if (beforeLeaveRewards != null)
        {
            h.Patch(beforeLeaveRewards, postfix: new HarmonyMethod(typeof(VirtualLobbyInjector), nameof(BeforeLeavingRoomRewardsPostfix)));
        }
    }

    private static bool GetPlayerNamePrefix(ulong playerId, ref string __result)
    {
        if (!VirtualBotRegistry.IsVirtualBotNetId(playerId)) return true;
        VirtualBotSlot? bot = VirtualBotRegistry.GetByNetId(playerId);
        __result = bot != null ? $"🤖 {bot.DisplayName}" : $"🤖 AI 搭子 #{playerId & 0xFF}";
        return false;
    }

    private static bool NetHostSendToClientPrefix(ulong peerId) =>
        !VirtualBotRegistry.IsVirtualBotNetId(peerId);

    private static bool NetHostDisconnectClientPrefix(ulong peerId) =>
        !VirtualBotRegistry.IsVirtualBotNetId(peerId);

    private static void OnCharSelectHostReadyPostfix(NCharacterSelectScreen __instance)
    {
        ActiveCharSelectScreen = __instance;
        ActiveLobby = __instance.Lobby;
        // Re-inject any configured virtual bots if room has space
        SyncBotsIntoActiveLobby();
    }

    private static void OnCharSelectSinglePostfix(NCharacterSelectScreen __instance)
    {
        ActiveCharSelectScreen = __instance;
        ActiveLobby = __instance.Lobby;
    }

    /// <summary>
    /// Converts a Singleplayer character select screen into a local ENet Host multiplayer lobby on-the-fly
    /// if the user clicks "+ 添加 AI 队友" from Solo Character Select without having opened Multiplayer -> Host first!
    /// </summary>
    public static bool EnsureMultiplayerHostLobby(out string error)
    {
        error = "";
        if (ActiveCharSelectScreen != null && GodotObject.IsInstanceValid(ActiveCharSelectScreen))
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
                    ActiveCharSelectScreen.InitializeMultiplayerAsHost(localHost, 4);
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
        if (lobby == null || lobby.NetService is not NetHostGameService) return false;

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
                    if (lobby.Players.Count >= 4) break;
                    var added = lobby.TryAddPlayerInFirstAvailableSlot(serUnlocks, maxAsc, maxAsc, true, bot.BotNetId);
                    if (!added.HasValue) continue;

                    // Notify local UI + broadcast PlayerJoinedMessage to all real human clients!
                    StartRunLobbyPlayer joinedPlayer = added.Value;
                    ActiveCharSelectScreen?.PlayerConnected(joinedPlayer);
                    BroadcastLobbyStruct("MegaCrit.Sts2.Core.Multiplayer.Messages.Lobby.PlayerJoinedMessage", ("lobbyPlayer", joinedPlayer));
                }

                CharacterModel charModel = ResolveCharacterModel(bot.CharacterEntry);
                lobby.ChangeCharacter(bot.BotNetId, charModel, false);
                lobby.HandlePlayerReadyMessage(new LobbyPlayerSetReadyMessage { ready = true }, bot.BotNetId);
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

    /// <summary>Delivers a client->host INetMessage directly into NetHostGameService._messageBus on behalf of a Virtual Bot.</summary>
    public static void DeliverFromVirtualBot<T>(T message, ulong botNetId) where T : INetMessage
    {
        if (RunManager.Instance?.NetService is not NetHostGameService hostSvc) return;
        try
        {
            hostSvc._messageBus.SendMessageToAllHandlers(message, botNetId);
        }
        catch (Exception e)
        {
            Log.Warn($"DeliverFromVirtualBot<{typeof(T).Name}>({botNetId:X}) failed: {e.Message}");
        }
    }

    // ---- Lockstep Sync & Remote Choice Duties for Virtual Bot Seats ----

    private static void CombatStartSyncPostfix()
    {
        RunState? run = RunManager.Instance?.DebugOnlyGetState();
        if (run == null || RunManager.Instance?.NetService is not NetHostGameService) return;

        for (int s = 0; s < run.Players.Count; s++)
        {
            Player p = run.Players[s];
            if (!VirtualBotRegistry.IsVirtualBotNetId(p.NetId)) continue;
            ulong botId = p.NetId;
            SerializablePlayer snap = p.ToSerializable();
            Callable.From(() =>
            {
                DeliverFromVirtualBot(new SyncPlayerDataMessage { player = snap }, botId);
            }).CallDeferred();
        }
        CompanionSaveStore.SaveForActiveRun(run);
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

    private static void BeforeLeavingRoomRewardsPostfix(MegaCrit.Sts2.Core.Multiplayer.Game.RewardsSetSynchronizer __instance)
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
}
