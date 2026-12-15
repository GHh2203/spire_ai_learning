using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Potions;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Advisor;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireAdvisor.Net;
using SpireHost.Driver;
using SpireHost.Driver.Combat;

namespace SpireAdvisor.Multiplayer;

/// <summary>
/// Per-seat RL decision & action driver for Virtual AI Teammates (Seats 1..3 on Host).
///
/// Features:
/// - Independent per-seat RL state encoding (`FrameSource.EncodeForSeat`) & `AdvisorClient.PostSeat` inference;
/// - Uses a shorter, bounded pace for virtual seats, separate from player autoplay;
/// - Publishes short-lived card target hints (`LiveAimPointer`) during the pre-play window so all
///   teammates see which card the Bot is holding and which enemy/ally it is aiming at before the card lands;
/// - Respects `TeamPriorityMode.RespectHumanFirst` (waits for human map/shared-event votes and treasure relic picks);
/// - Handles remote `PlayerChoiceSynchronizer.WaitForRemoteChoice` prompts (card reward picks & in-combat card selects);
/// - Emits Mode-2 zero-cost local tactical signals or triggers Mode-3 Tavern highlight banter on clutch moments.
/// </summary>
public sealed class VirtualBotDriver
{
    private sealed class PendingRemoteChoice
    {
        public Player Player = null!;
        public uint ChoiceId;
        public SelectionPrompt? Prompt;
        public CardReward? CardReward;
    }

    private sealed class BotSeatRuntime
    {
        public readonly Decision Decision = new Decision();
        public readonly CombatContext CombatCtx = new CombatContext();
        public readonly MapContext MapCtx = new MapContext();
        public readonly RewardContext RewardCtx = new RewardContext();
        public readonly ShopContext ShopCtx = new ShopContext();
        public readonly RestContext RestCtx = new RestContext();
        public readonly TreasureContext TreasureCtx = new TreasureContext();
        public readonly EventContext EventCtx = new EventContext();
        public readonly List<string> Labels = new List<string>();

        public long ReqSerial;
        public long RepliedSerial = -1;
        public ulong LastFrameHash;
        public int StepId;
        public int PrevAction = -1;
        public int PrevStepId = -1;
        public JsonObject? LastReply;
        public double ReadyToActAtMs;
        public bool AimPublished;
        public int VotedMapGen = -1, VoteFloor = -1, FrameGeneration = -1;
        public double VoteRetryAt, EventRetryAt, RequestAt, NextWarning, NextActionAt;
        public string Waiting = "initial";
        public DecisionKind? PendingKind;
        public readonly BotPacing Timing = new();
        public int VotedEventRoomFloor = -1;
        public uint VotedEventPage = uint.MaxValue;
        public int OpenedChestFloor = -1;
        public int PickedTreasureFloor = -1;
        public int FinishedRestFloor = -1;
        public int FinishedShopFloor = -1;
        public int FinishedEventFloor = -1;
        public int DismissedTerminalRewardSetId = -1;
        public double LastSignalAtSec;
    }

    private static readonly Dictionary<ulong, PendingRemoteChoice> s_pendingChoices = new Dictionary<ulong, PendingRemoteChoice>();
    private static readonly Dictionary<CardReward, IReadOnlyList<CardRewardAlternative>> s_remoteCardAlts =
        new Dictionary<CardReward, IReadOnlyList<CardRewardAlternative>>();
    private static readonly Dictionary<ulong, int?> s_treasureVotes = new Dictionary<ulong, int?>();
    private static readonly Dictionary<ulong, ulong> s_pendingMendTargets = new Dictionary<ulong, ulong>();

    private readonly Config _cfg;
    private readonly FrameSource _frames;
    private readonly Scanner _scanner;
    private readonly AdvisorClient _client;
    internal string SessionId { get; set; }
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly BotSeatRuntime[] _seats =
    {
        new BotSeatRuntime(),
        new BotSeatRuntime(),
        new BotSeatRuntime(),
        new BotSeatRuntime(),
    };
    private double _nextPollMs;
    private int _firstBot;
    private int _combatCursor;
    private int _preparedGeneration = -1;
    private void PrepareParty(RunState run)
    {
        if (!_client.Connected || _preparedGeneration == _client.ConnectGeneration) return;
        _preparedGeneration = _client.ConnectGeneration;
        if (_client.Hello?["prepare_party"]?.GetValue<bool>() != true) return;
        var names = new JsonArray();
        foreach (var player in run.Players) names.Add(player.Character.Id.Entry);
        _client.PostSpireMateRpc(new JsonObject { ["op"] = "prepare_party", ["party"] = names }, null,
            reply => Log.Info(reply["ok"]?.GetValue<bool>() == true
                ? "Co-op party prepared" : "Co-op party will load on demand"));
    }

    private bool _combatClaimed;
    private long _nextRequest;
    private double _lastProgress, _nextTrace;
    private int _lastSavedFloor = -1;
    private RunState? _activeRun;

    /// <summary>Raised when a Mode-2 Bot emits a local tactical signal or a Mode-3 highlight event occurs.</summary>
    public event Action<int, string, string>? TacticalBubbleEmitted;

    public VirtualBotDriver(Config cfg, FrameSource frames, Scanner scanner, AdvisorClient client, string sessionId)
    {
        _cfg = cfg;
        _frames = frames;
        _scanner = scanner;
        _client = client;
        SessionId = sessionId;
    }

    public static void InstallPatches(Harmony h)
    {
        var waitRemote = AccessTools.Method(
            typeof(PlayerChoiceSynchronizer),
            nameof(PlayerChoiceSynchronizer.WaitForRemoteChoice),
            new[] { typeof(Player), typeof(uint) });
        if (waitRemote != null)
        {
            h.Patch(waitRemote, prefix: new HarmonyMethod(typeof(VirtualBotDriver), nameof(WaitForRemoteChoicePrefix)));
        }

        var altGen = AccessTools.Method(typeof(CardRewardAlternative), "Generate");
        if (altGen != null)
        {
            h.Patch(altGen, postfix: new HarmonyMethod(typeof(VirtualBotDriver), nameof(CardRewardAltGeneratePostfix)));
        }

        var trBegin = AccessTools.Method(typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.BeginRelicPicking));
        if (trBegin != null)
        {
            h.Patch(trBegin, prefix: new HarmonyMethod(typeof(VirtualBotDriver), nameof(OnTreasureBeginPrefix)));
        }
        var trPicked = AccessTools.Method(typeof(TreasureRoomRelicSynchronizer), nameof(TreasureRoomRelicSynchronizer.OnPicked));
        if (trPicked != null)
        {
            h.Patch(trPicked, postfix: new HarmonyMethod(typeof(VirtualBotDriver), nameof(OnTreasurePickedPostfix)));
        }
    }

    private static void OnTreasureBeginPrefix() => s_treasureVotes.Clear();

    private static void OnTreasurePickedPostfix(Player player, int? index)
    {
        if (player != null) s_treasureVotes[player.NetId] = index;
    }

    private static void WaitForRemoteChoicePrefix(Player player, uint choiceId)
    {
        if (player == null || !VirtualBotRegistry.IsVirtualBotNetId(player.NetId)) return;
        SelectionPrompt? current = SelectionCapture.Current;
        SelectionPrompt? myPrompt = current != null && (current.Task == null || current.IsOpen) && ReferenceEquals(current.Player, player)
            ? current : SelectionCapture.TopFor(player);

        CardReward? activeCr = null;
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        if (myPrompt == null && rm != null && run != null)
        {
            int seat = run.GetPlayerSlotIndex(player);
            if (seat >= 0 && seat < rm.RewardsSetSynchronizer._rewardStates.Count)
            {
                var stack = rm.RewardsSetSynchronizer._rewardStates[seat].rewardsStack;
                if (stack.Count > 0)
                {
                    foreach (Reward rw in stack[stack.Count - 1].set.Rewards)
                    {
                        if (rw is CardReward cr && !cr.SuccessfullySelected)
                        {
                            activeCr = cr;
                            break;
                        }
                    }
                }
            }
        }

        s_pendingChoices[player.NetId] = new PendingRemoteChoice
        {
            Player = player,
            ChoiceId = choiceId,
            Prompt = myPrompt,
            CardReward = activeCr,
        };
    }

    private static void CardRewardAltGeneratePostfix(CardReward cardReward, IReadOnlyList<CardRewardAlternative> __result)
    {
        if (cardReward?.Player != null && VirtualBotRegistry.IsVirtualBotNetId(cardReward.Player.NetId) && __result != null)
        {
            s_remoteCardAlts[cardReward] = __result;
        }
    }

    public void Step()
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        if (rm == null || run == null || rm.HasRunEnded || run.IsGameOver || run.Players.Count <= 1)
        {
            return;
        }
        if (rm.NetService is not NetHostGameService)
        {
            return;
        }

        if (!ReferenceEquals(run, _activeRun))
        {
            _activeRun = run;
            _preparedGeneration = -1;
            _combatCursor = 0;
            _lastSavedFloor = -1;
            for (int i = 0; i < _seats.Length; i++) _seats[i] = new BotSeatRuntime();
            s_pendingChoices.Clear();
            s_remoteCardAlts.Clear();
            s_treasureVotes.Clear();
            s_pendingMendTargets.Clear();
        }

        CompanionSaveStore.TryRestoreForRun(run);
        PrepareParty(run);
        if (run.TotalFloor != _lastSavedFloor)
        {
            s_pendingMendTargets.Clear();
            _lastSavedFloor = run.TotalFloor;
            _lastProgress = _clock.Elapsed.TotalMilliseconds;
            Log.Info($"Bots floor={run.TotalFloor} room={run.CurrentRoom?.GetType().Name} players={run.Players.Count} connected={_client.Connected}");
            CompanionSaveStore.SaveForActiveRun(run);
            SpmtNetRelay.BroadcastBotRosterFromHost();
        }

        bool replyArrived = false;
        // Drain any newly arrived per-seat RL replies
        for (int s = 1; s < run.Players.Count && s < 4; s++)
        {
            JsonObject? rep = _client.TakeSeatReply(s, out long repSer);
            if (rep != null && repSer == _seats[s].ReqSerial)
            {
                replyArrived = true;
                _seats[s].LastReply = rep;
                _seats[s].RepliedSerial = repSer;
                double pwin = rep["pwin"]?.GetValue<double>() ?? 0.5;
                VirtualBotSlot? slot = VirtualBotRegistry.GetBotForSeat(run, s);
                if (slot != null) slot.LastPwin = pwin;
            }
        }

        double nowMs = _clock.Elapsed.TotalMilliseconds;
        if (!replyArrived && nowMs < _nextPollMs) return;
        _nextPollMs = nowMs + (CombatManager.Instance.IsInProgress ? 16.0 : 65.0);
        if (nowMs - _lastProgress > 9000 && nowMs >= _nextTrace && VirtualBotRegistry.Count > 0)
        {
            _nextTrace = nowMs + 15000;
            Log.Info($"Bots waiting floor={run.TotalFloor} room={run.CurrentRoom?.GetType().Name} changing={rm.IsChangingRooms} paused={rm.IsPaused} combat={CombatManager.Instance.IsInProgress} pending={s_pendingChoices.Count} connected={_client.Connected}");
            for (int i = 1; i < Math.Min(4, run.Players.Count); ++i)
            {
                var state = _seats[i];
                Log.Info($"Bot {i} waiting={state.Waiting} pending={state.PendingKind} step={state.StepId} reply={state.LastReply != null} vote={state.VotedMapGen} floor={state.VoteFloor} rewardsDismissed={state.DismissedTerminalRewardSetId}");
            }
        }

        if (rm.IsChangingRooms || rm.IsPaused) return;
        RunContext? ctx = _scanner.EnsureRunContext();
        if (ctx == null) return;
        // Keep pending remote prompts live even while the engine is resolving another action.
        if (s_pendingChoices.Count == 0 && (rm.ActionExecutor.IsRunning ||
            rm.ActionExecutor.CurrentlyRunningAction != null || !rm.ActionQueueSet.IsEmpty)) return;
        WinHistory.Fill(run, _scanner.Counters);

        int count = Math.Min(3, run.Players.Count - 1);
        // A submitted card changes every observer's state. Do not spend the
        // whole queue decoding rival predictions for a board that will be gone.
        // The next eligible actor keeps priority until a real action is issued.
        _combatClaimed = false;
        int start = CombatManager.Instance.IsInProgress ? _combatCursor % count : _firstBot++ % count;
        for (int i = 0; i < count; i++)
        {
            if (rm.IsChangingRooms || rm.HasRunEnded) break;
            int s = 1 + (start + i) % count;
            Player botPlayer = run.Players[s];
            if (!VirtualBotRegistry.IsVirtualBotNetId(botPlayer.NetId)) continue;
            try { StepSingleVirtualSeat(rm, run, ctx, botPlayer, s, nowMs); }
            catch (Exception ex)
            {
                var state = _seats[s];
                if (nowMs < state.NextWarning) continue;
                state.NextWarning = nowMs + 5000;
                Log.Warn($"Bot {s} failed floor={run.TotalFloor} kind={state.Decision.Kind}: {ex}");
            }
        }
    }

    private void StepSingleVirtualSeat(RunManager rm, RunState run, RunContext ctx, Player botPlayer, int seat, double nowMs)
    {
        BotSeatRuntime rt = _seats[seat];

        // 1. Handle immediate remote choice waits (card reward pick / combat card select prompt)
        if (s_pendingChoices.TryGetValue(botPlayer.NetId, out PendingRemoteChoice? choice))
        {
            rt.Waiting = "choice";
            s_pendingChoices.Remove(botPlayer.NetId);
            ResolveRemoteChoice(botPlayer, choice);
            return;
        }

        if (nowMs < rt.NextActionAt) return;
        // Resolve selections above even while another seat has the play slot.
        if (_combatClaimed && CombatManager.Instance.IsInProgress)
        {
            rt.Waiting = "other-seat";
            return;
        }
        // Wait until engine action queue is quiescent before enumerating next seat decision
        if (rm.ActionExecutor.IsRunning || rm.ActionExecutor.CurrentlyRunningAction != null || !rm.ActionQueueSet.IsEmpty)
        {
            rt.Waiting = "action-queue";
            return;
        }

        // While the reply is outstanding do not repeatedly enumerate cards and run play hooks.
        // The reply still has to pass the current decision kind and frame hash checks below.
        if (rt.PendingKind == DecisionKind.Combat && CombatManager.Instance.IsInProgress
            && rt.LastReply == null && _client.Connected && rt.FrameGeneration == _client.ConnectGeneration
            && !rt.Timing.Expired(nowMs, rt.RequestAt) && !botPlayer.Creature.IsDead)
        {
            _combatClaimed = true;
            return;
        }
        rt.Waiting = "room";
        if (!TryBuildSeatDecision(rm, run, botPlayer, seat, rt, out bool shouldWaitHumanFirst))
        {
            return;
        }
        if (shouldWaitHumanFirst)
        {
            rt.Waiting = "human";
            return;
        }

        Decision d = rt.Decision;
        d.Episode = ctx;
        if (d.Kind is DecisionKind.Map or DecisionKind.Shop or DecisionKind.Rest or DecisionKind.Event or DecisionKind.Reward or DecisionKind.Treasure)
        {
            RoomDecisions.ExtendPotions(run, botPlayer, d, seat);
        }
        d.Seal(allowAbandon: false);
        if (d.Actions.Count == 0) return;
        if (d.Kind == DecisionKind.Combat) _combatClaimed = true;

        // A human map vote is already the final decision in follow mode.
        if (d.Kind == DecisionKind.Map && _cfg.TeamPriorityMode == (int)TeamPriorityMode.RespectHumanFirst
            && _cfg.HumanTakeoverMode != (int)HumanTakeoverMode.FullAuto
            && AnyHumanVotedMap(run, rm.MapSelectionSynchronizer, out var human) && human.HasValue)
        {
            int follow = d.Actions.FindIndex(a => a.Verb == Verb.Travel && a.Source.MapPoint.coord == human.Value);
            if (follow >= 0) { ExecuteBotAction(rm, run, botPlayer, seat, rt, d, follow); return; }
        }

        // Auto single / Auto gold fast-path
        if (d.Actions.Count == 1)
        {
            ExecuteBotAction(rm, run, botPlayer, seat, rt, d, 0);
            return;
        }
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if ((d.Actions[i].Flags & ActionFlags.AutoGold) != 0)
            {
                ExecuteBotAction(rm, run, botPlayer, seat, rt, d, i);
                return;
            }
        }

        rt.Waiting = "inference";
        // Wait for an in-flight result before encoding again. Validate it against
        // the current frame below before actually applying anything.
        if (rt.PendingKind == d.Kind && rt.LastReply == null && _client.Connected
            && rt.FrameGeneration == _client.ConnectGeneration && !rt.Timing.Expired(nowMs, rt.RequestAt))
            return;
        // Encode seat perspective OBS frame & request RL inference if state changed
        byte[] frameBytes = _frames.EncodeForSeat(d, seat, run.Players.Count, _scanner.Episode, rt.StepId + 1, 0);
        ulong hash = FrameSource.ContentHash(frameBytes);
        int generation = _client.Connected ? _client.ConnectGeneration : -1;
        if (rt.PendingKind == d.Kind && rt.FrameGeneration == generation && rt.Timing.Starved(nowMs)
            && (hash != rt.LastFrameHash || rt.LastReply?["ok"]?.GetValue<bool>() != true))
        {
            // Never apply a stale reply to a different action list.
            int safe = PickActionIndex(d, null, false);
            Log.Warn($"Bot {seat} {d.Kind} starvation fallback after multiple board changes floor={run.TotalFloor}");
            ClearBotAimPointer(seat);
            ExecuteBotAction(rm, run, botPlayer, seat, rt, d, safe);
            return;
        }
        if (hash != rt.LastFrameHash || rt.PendingKind != d.Kind || rt.FrameGeneration != generation)
        {
            rt.LastFrameHash = hash;
            rt.StepId++;
            rt.LastReply = null;
            rt.AimPublished = false;
            rt.FrameGeneration = generation;
            rt.RequestAt = nowMs;
            rt.ReadyToActAtMs = rt.Timing.Begin(nowMs, rt.PendingKind == d.Kind, DelayForDecisionMs(d.Kind, Verb.PlayCard));
            rt.PendingKind = d.Kind;

            rt.Labels.Clear();
            JsonArray lblArr = new JsonArray();
            for (int i = 0; i < d.Actions.Count; i++)
            {
                string lbl = Labels.Of(d, i);
                rt.Labels.Add(lbl);
                lblArr.Add(lbl);
            }

            if (_client.Connected)
            {
                long ser = rt.ReqSerial = ++_nextRequest;
                JsonObject hdr = new JsonObject
                {
                    ["op"] = "infer",
                    ["id"] = ser,
                    ["game"] = SessionId,
                    ["seat"] = seat,
                    ["prev_action"] = rt.PrevAction,
                    ["prev_step_id"] = rt.PrevStepId >= 0 ? rt.PrevStepId : null,
                    ["reset_flags"] = _frames.CurrentResetFlags,
                    ["peek"] = false,
                    ["action_labels"] = lblArr,
                };
                _client.PostSeat(seat, new Request { Header = hdr, Frame = frameBytes, Serial = ser });
                // Only an executed choice may supply history for the next changed frame.
                rt.PrevAction = rt.PrevStepId = -1;
            }
            return;
        }

        // Pick top action from RL reply (or safe heuristic fallback if Python server isn't connected yet)
        bool waiting = _client.Connected && rt.LastReply == null && !rt.Timing.Expired(nowMs, rt.RequestAt);
        int chosenIdx = PickActionIndex(d, rt.LastReply, waiting);
        if (!waiting && _client.Connected && (rt.LastReply?["ok"]?.GetValue<bool>() != true) && nowMs >= rt.NextWarning)
        {
            rt.NextWarning = nowMs + 5000;
            Log.Warn($"Bot {seat} {d.Kind} missing or failed reply, using legal fallback at floor={run.TotalFloor}");
        }
        if (chosenIdx < 0 || chosenIdx >= d.Actions.Count) return;

        LegalAction chosen = d.Actions[chosenIdx];
        VirtualBotSlot? botSlot = VirtualBotRegistry.GetBotForSeat(run, seat);
        if (botSlot != null && chosenIdx < rt.Labels.Count)
        {
            botSlot.LastBestActionLabel = rt.Labels[chosenIdx];
            botSlot.PlannedCard = chosen.Verb == Verb.PlayCard ? chosen.Source.Card : null;
            botSlot.PlannedTarget = !chosen.Target.IsNone ? chosen.Target.Creature : null;
        }

        // Send a short target cue only for the inspected hand.
        if (!rt.AimPublished && d.Kind == DecisionKind.Combat && (chosen.Verb == Verb.PlayCard || chosen.Verb == Verb.UsePotion))
        {
            rt.AimPublished = true;
            PublishBotAimPointer(run, seat, chosen);
        }

        if (nowMs < rt.ReadyToActAtMs) return;

        // Clear aim pointer and execute action!
        ClearBotAimPointer(seat);
        rt.PrevAction = chosenIdx;
        rt.PrevStepId = rt.StepId;

        MaybeEmitMode2TacticalSignal(run, seat, botSlot, rt, chosenIdx);
        ExecuteBotAction(rm, run, botPlayer, seat, rt, d, chosenIdx);
    }

    private int DelayForDecisionMs(DecisionKind kind, Verb verb) => kind switch
    {
        DecisionKind.Combat => Math.Clamp((verb == Verb.EndTurn
            ? _cfg.AutoplayDelayCombatEndTurnMs : _cfg.AutoplayDelayCombatCardMs) / 16, 36, 140),
        DecisionKind.Map => Math.Clamp(_cfg.AutoplayDelayMapMs / 5, 100, 350),
        _ => Math.Clamp(_cfg.AutoplayDelayMacroMs / 5, 100, 350),
    };

    private static int PickActionIndex(Decision d, JsonObject? reply, bool clientConnected)
    {
        if (reply != null && (reply["ok"]?.GetValue<bool>() ?? false) && reply["actions"] is JsonArray arr && arr.Count > 0)
        {
            foreach (JsonNode? item in arr)
            {
                if (item is JsonObject ao && !(ao["banned"]?.GetValue<bool>() ?? false))
                {
                    int r = ao["row"]?.GetValue<int>() ?? -1;
                    if (r >= 0 && r < d.Actions.Count) return r;
                }
            }
        }
        if (clientConnected) return -1;

        // Canonical sort puts EndTurn ahead of PlayCard. Never spend a potion on a timeout.
        if (d.Kind == DecisionKind.Combat)
        {
            int play = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard);
            if (play >= 0) return play;
            int end = d.Actions.FindIndex(a => a.Verb == Verb.EndTurn);
            if (end >= 0) return end;
        }
        // Noncombat fallback preserves the original room decision order.
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if (d.Actions[i].Verb != Verb.DiscardPotion) return i;
        }
        return 0;
    }

    private void PublishBotAimPointer(RunState run, int seat, LegalAction action)
    {
        string title;
        string costText = "";
        int ctype = 3;
        if (action.Verb == Verb.PlayCard && action.Source.Card is CardModel card)
        {
            title = card.Title + (card.IsUpgraded ? "+" : "");
            costText = card.EnergyCost.CostsX ? "X费" : $"{Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.All))}费";
            ctype = card.Type switch
            {
                CardType.Attack => 0,
                CardType.Skill => 1,
                CardType.Power => 2,
                _ => 3,
            };
        }
        else if (action.Verb == Verb.UsePotion)
        {
            PotionModel? pot = run.Players[seat].GetPotionAtSlotIndex(action.Source.Index);
            title = pot != null ? $"药水:{pot.Title}" : "使用药水";
        }
        else
        {
            return;
        }

        int handCount = run.Players[seat].PlayerCombatState?.Hand.Cards.Count ?? -1;
        int handIndex = -1;
        string key = "";
        if(action.Verb == Verb.PlayCard && action.Source.Card is CardModel planned) {
            handIndex = SpireAdvisor.Ui.TeammateHandAndPointerOverlay.HandIndex(run.Players[seat], planned);
            key = planned.Id.Entry;
        }
        int tgtOrd = action.Target.IsNone ? -1 : action.Target.Index;
        double nowSec = Time.GetTicksMsec() / 1000.0;
        double durSec = Math.Max(0.45, _cfg.AutoplayDelayCombatCardMs / 1000.0 + 0.15);
        VirtualBotRegistry.SetAimPointer(seat, new LiveAimPointer
        {
            Seat = seat,
            CardTitle = title,
            HandCount = handCount, HandIndex = handIndex, CardKey = key,
            CostText = costText,
            CardTypeColor = ctype,
            TargetCreatureOrdinal = tgtOrd,
            IsBotPreview = true,
            ExpireAtSec = nowSec + durSec,
        });

        SpmtNetRelay.BroadcastFromHost(new JsonObject
        {
            ["spmt"] = "aim",
            ["seat"] = seat,
            ["handCount"] = handCount, ["handIndex"] = handIndex, ["cardKey"] = key,
            ["title"] = title,
            ["cost"] = costText,
            ["ctype"] = ctype,
            ["tgt"] = tgtOrd,
            ["bot"] = true,
        }, null, NetTransferMode.Unreliable);
    }

    private static void ClearBotAimPointer(int seat)
    {
        VirtualBotRegistry.SetAimPointer(seat, null);
        SpmtNetRelay.BroadcastFromHost(new JsonObject
        {
            ["spmt"] = "aim",
            ["seat"] = seat,
            ["clear"] = true,
        }, null, NetTransferMode.Unreliable);
    }

    private void MaybeEmitMode2TacticalSignal(RunState run, int seat, VirtualBotSlot? slot, BotSeatRuntime rt, int chosenIdx)
    {
        if (slot == null || slot.InteractionMode != BotInteractionMode.LocalTacticalSignal) return;
        double nowSec = Time.GetTicksMsec() / 1000.0;
        // Emit concise tactical signals on macro rooms, route picks, or low-pwin danger turns (throttled to avoid spam)
        bool isMacro = rt.Decision.Kind != DecisionKind.Combat;
        bool isDanger = slot.LastPwin < 0.38;
        if (!isMacro && !isDanger && nowSec - rt.LastSignalAtSec < 14.0) return;
        if (nowSec - rt.LastSignalAtSec < 4.0) return;
        rt.LastSignalAtSec = nowSec;

        string lbl = chosenIdx < rt.Labels.Count ? rt.Labels[chosenIdx] : "继续推进";
        string msg = isDanger
            ? $"⚠️ 高危警戒(胜率 {slot.LastPwin * 100:0}%) → 优先：{lbl}"
            : $"⚡ 胜率 {slot.LastPwin * 100:0}% | 执行：{lbl}";
        TacticalBubbleEmitted?.Invoke(seat, slot.DisplayName, msg);
    }

    private bool TryBuildSeatDecision(
        RunManager rm,
        RunState run,
        Player botPlayer,
        int seat,
        BotSeatRuntime rt,
        out bool shouldWaitHumanFirst)
    {
        shouldWaitHumanFirst = false;
        bool respectHuman = _cfg.TeamPriorityMode == (int)TeamPriorityMode.RespectHumanFirst && _cfg.HumanTakeoverMode != (int)HumanTakeoverMode.FullAuto;

        // 1. Combat
        CombatManager cm = CombatManager.Instance;
        if (cm.IsInProgress)
        {
            if (botPlayer.Creature.IsDead) return false;
            NotReady why = CombatDecision.Enumerate(
                cm, rm, run, seat, rt.CombatCtx,
                rt.Decision.Reset(DecisionKind.Combat, null, actingSeat: seat, context: rt.CombatCtx));
            if (why != NotReady.Ready) rt.Waiting = why.ToString();
            return why == NotReady.Ready;
        }

        // 2. Pending RewardsSet stack for this remote Bot seat
        if (seat < rm.RewardsSetSynchronizer._rewardStates.Count)
        {
            var rStack = rm.RewardsSetSynchronizer._rewardStates[seat].rewardsStack;
            if (rStack.Count > 0)
            {
                RewardsSet topSet = rStack[rStack.Count - 1].set;
                bool completed = rm.RewardsSetSynchronizer.IsRewardsSetCompleted(topSet);
                bool isTerminal = topSet.Room is CombatRoom;
                if (!completed && !(isTerminal && rt.DismissedTerminalRewardSetId == topSet.Id))
                {
                    rt.RewardCtx.Set = topSet;
                    rt.RewardCtx.Terminal = isTerminal;
                    RoomDecisions.Reward(run, topSet, rt.RewardCtx, rt.Decision, seat);
                    if (!isTerminal)
                    {
                        // Non-terminal reward set (e.g., Neow blessing or Event reward): MUST either pick or Proceed(skip)
                        // so RewardsSet.Offer completes and unblocks EventSynchronizer._pendingOptionTasks!
                        if (rt.Decision.Actions.Count > 0) return true;
                    }
                    else
                    {
                        // Terminal combat reward set: act if untaken rewards exist; if only Proceed remains, fall through!
                        bool hasRewardPick = rt.Decision.Actions.Exists(a => a.Verb == Verb.ChooseOption);
                        if (hasRewardPick) return true;
                        rt.DismissedTerminalRewardSetId = topSet.Id;
                    }
                }
            }
        }

        // 3. Current non-combat room (MUST complete before Map Vote so Bots always finish Neow/Event/Rest/Shop/Treasure!)
        switch (run.CurrentRoom)
        {
            case RestSiteRoom when rt.FinishedRestFloor != run.TotalFloor:
            {
                if (RoomDecisions.Rest(run, botPlayer, rt.RestCtx, rt.Decision, seat)) return true;
                rt.FinishedRestFloor = run.TotalFloor;
                break;
            }
            case MerchantRoom when rt.FinishedShopFloor != run.TotalFloor:
            {
                MerchantInventory inv = rm.MerchantSynchronizer.GetInventoryFor(botPlayer);
                string? wait = RoomDecisions.Shop(botPlayer, run, inv, rt.ShopCtx, rt.Decision, seat);
                if (wait == null) return true;
                // A purchase may open a card choice. Wait for completion before
                // voting, even when a human already has the map open.
                rt.Waiting = "shop-" + wait;
                return false;
            }
            case TreasureRoom troom:
            {
                if (rt.OpenedChestFloor != run.TotalFloor)
                {
                    RoomDecisions.Treasure(troom, TreasurePhase.Chest, Array.Empty<RelicModel>(), false, rt.TreasureCtx, rt.Decision, seat, run.Players.Count);
                    return true;
                }
                IReadOnlyList<RelicModel>? relics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
                if (relics != null && relics.Count > 0 && rt.PickedTreasureFloor != run.TotalFloor)
                {
                    if (respectHuman && !AllHumansPickedTreasure(run, rm.TreasureRoomRelicSynchronizer))
                    {
                        shouldWaitHumanFirst = true;
                        return true;
                    }
                    RoomDecisions.Treasure(troom, TreasurePhase.Relic, relics, false, rt.TreasureCtx, rt.Decision, seat, run.Players.Count);
                    return true;
                }
                break;
            }
            case EventRoom when rt.FinishedEventFloor != run.TotalFloor:
            {
                EventModel ev = rm.EventSynchronizer.GetEventForPlayer(botPlayer);
                if (ev == null) break;
                if (rm.EventSynchronizer._pendingOptionTasks.Exists(t => !t.IsCompleted))
                {
                    return false; // still executing an event option task (e.g. awaiting reward/card select)
                }
                if (ev.IsFinished)
                {
                    rt.FinishedEventFloor = run.TotalFloor;
                    _scanner.Context?.SetSeatMapOpen(seat, true);
                    break;
                }
                if (ev.IsShared)
                {
                    if (rm.EventSynchronizer.GetPlayerVote(botPlayer).HasValue
                        || (rt.VotedEventRoomFloor == run.TotalFloor && rt.VotedEventPage == rm.EventSynchronizer._pageIndex && _clock.Elapsed.TotalMilliseconds < rt.EventRetryAt))
                    {
                        return false;
                    }
                    if (respectHuman && !AnyHumanVotedSharedEvent(run, rm.EventSynchronizer, out _))
                    {
                        shouldWaitHumanFirst = true;
                        return true;
                    }
                }
                if (RoomDecisions.Event(ev, botPlayer, rt.EventCtx, rt.Decision, seat)) return true;
                break;
            }
        }

        // 4. Map Vote (do NOT gate on mapScreen.IsTravelEnabled, which disables once the Host casts their map vote!)
        MapSelectionSynchronizer mapSync = rm.MapSelectionSynchronizer;
        MapVote? existingBotVote = mapSync.GetVote(botPlayer);
        bool botAlreadyVoted = existingBotVote.HasValue && existingBotVote.Value.mapGenerationCount == mapSync.MapGenerationCount;
        if (!botAlreadyVoted && BotPacing.CanVote(rt.VotedMapGen, rt.VoteFloor, rt.VoteRetryAt,
                mapSync.MapGenerationCount, run.TotalFloor, _clock.Elapsed.TotalMilliseconds)
            && Hook.ShouldProceedToNextMapPoint(run))
        {
            bool humanVoted = AnyHumanVotedMap(run, mapSync, out _);
            NMapScreen? mapScreen = NMapScreen.Instance;
            if (humanVoted || (mapScreen != null && mapScreen.IsOpen))
            {
                if (!RoomDecisions.Map(run, rt.MapCtx, rt.Decision, seat)) return false;
                if (respectHuman && !humanVoted)
                {
                    shouldWaitHumanFirst = true;
                    return true;
                }
                return true;
            }
        }
        return false;
    }

    private static bool AnyHumanVotedMap(RunState run, MapSelectionSynchronizer sync, out MapCoord? votedCoord)
    {
        votedCoord = null;
        try
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                if (VirtualBotRegistry.IsVirtualBotNetId(run.Players[s].NetId)) continue;
                MapVote? mv = sync.GetVote(run.Players[s]);
                if (mv.HasValue && mv.Value.mapGenerationCount == sync.MapGenerationCount)
                {
                    votedCoord = mv.Value.coord;
                    return true;
                }
            }
        }
        catch { }
        return false;
    }

    private static bool AnyHumanVotedSharedEvent(RunState run, EventSynchronizer sync, out int votedOption)
    {
        votedOption = -1;
        for (int s = 0; s < run.Players.Count; s++)
        {
            if (VirtualBotRegistry.IsVirtualBotNetId(run.Players[s].NetId)) continue;
            uint? v = sync.GetPlayerVote(run.Players[s]);
            if (v.HasValue)
            {
                votedOption = (int)v.Value;
                return true;
            }
        }
        return false;
    }

    private static bool AllHumansPickedTreasure(RunState run, TreasureRoomRelicSynchronizer sync)
    {
        _ = sync;
        for (int s = 0; s < run.Players.Count; s++)
        {
            ulong nid = run.Players[s].NetId;
            if (VirtualBotRegistry.IsVirtualBotNetId(nid)) continue;
            if (!s_treasureVotes.TryGetValue(nid, out int? v) || !v.HasValue) return false;
        }
        return true;
    }

    private void ExecuteBotAction(RunManager rm, RunState run, Player botPlayer, int seat, BotSeatRuntime rt, Decision d, int actionIndex)
    {
        _lastProgress = _clock.Elapsed.TotalMilliseconds;
        if (d.Kind == DecisionKind.Combat) _combatCursor = seat;
        if (_cfg.LogDecisions)
            Log.Info($"AI play seat={seat} floor={run.TotalFloor} kind={d.Kind} action={d.Actions[actionIndex].Verb} candidates={d.Actions.Count} step={rt.StepId} ms={(rt.PendingKind == d.Kind ? _lastProgress-rt.RequestAt : 0):F0}");
        rt.Waiting = "action-sent";
        rt.NextActionAt = _lastProgress + (d.Kind == DecisionKind.Combat ? 95 : 160);
        rt.PendingKind = null;
        rt.LastReply = null;
        rt.ReqSerial = -1;
        LegalAction a = d.Actions[actionIndex];
        ulong botId = botPlayer.NetId;
        RunLocation loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        bool respectHuman = _cfg.TeamPriorityMode == (int)TeamPriorityMode.RespectHumanFirst && _cfg.HumanTakeoverMode != (int)HumanTakeoverMode.FullAuto;

        // Universal potion use/discard (in-combat and out-of-combat frames)
        if (a.Verb == Verb.UsePotion)
        {
            PotionModel? pot = botPlayer.GetPotionAtSlotIndex(a.Source.Index);
            if (pot != null)
            {
                TargetType tt = pot.TargetType;
                Creature? arg = !a.Target.IsNone
                    ? a.Target.Creature
                    : (a.Payload as Creature ?? (tt == TargetType.Self || pot.IsValidTarget(botPlayer.Creature) ? botPlayer.Creature : null));
                VirtualBotRegistry.MarkPotionQueued(pot);
                SendBotGameAction(rm, botId, new UsePotionAction(pot, arg, CombatManager.Instance.IsInProgress));
            }
            return;
        }
        if (a.Verb == Verb.DiscardPotion)
        {
            SendBotGameAction(rm, botId, new DiscardPotionGameAction(botPlayer, (uint)a.Source.Index, CombatManager.Instance.IsInProgress));
            return;
        }

        switch (d.Kind)
        {
            case DecisionKind.Combat:
            {
                switch (a.Verb)
                {
                    case Verb.PlayCard:
                    {
                        CardModel card = a.Source.Card;
                        Creature? target = a.Target.IsNone ? null : a.Target.Creature;
                        if (card.CanPlayTargeting(target))
                        {
                            SendBotGameAction(rm, botId, new PlayCardAction(card, target));
                        }
                        break;
                    }
                    case Verb.EndTurn:
                        if (botPlayer.PlayerCombatState != null)
                        {
                            SendBotGameAction(rm, botId, new EndPlayerTurnAction(botPlayer, botPlayer.PlayerCombatState.TurnNumber));
                        }
                        break;
                }
                break;
            }
            case DecisionKind.Map:
            {
                if (a.Verb == Verb.Travel)
                {
                    MapSelectionSynchronizer sync = rm.MapSelectionSynchronizer;
                    MapCoord targetCoord = a.Source.MapPoint.coord;
                    if (respectHuman && AnyHumanVotedMap(run, sync, out MapCoord? humanCoord) && humanCoord.HasValue)
                    {
                        targetCoord = humanCoord.Value;
                    }
                    rt.VotedMapGen = sync.MapGenerationCount;
                    rt.VoteFloor = run.TotalFloor;
                    rt.VoteRetryAt = _clock.Elapsed.TotalMilliseconds + 1800;
                    Log.Info($"Bot {seat} map vote floor={run.TotalFloor} gen={rt.VotedMapGen}");
                    MapLocation source = new MapLocation(run.CurrentMapCoord, run.CurrentActIndex);
                    MapVote vote = default;
                    vote.coord = targetCoord;
                    vote.mapGenerationCount = sync.MapGenerationCount;
                    SendBotGameAction(rm, botId, new VoteForMapCoordAction(botPlayer, source, vote));
                }
                break;
            }
            case DecisionKind.Reward:
            {
                if (a.Verb == Verb.ChooseOption && rt.RewardCtx.Set != null)
                {
                    VirtualLobbyInjector.DeliverFromVirtualBot(new RewardSelectedMessage
                    {
                        location = loc,
                        setId = rt.RewardCtx.Set.Id,
                        rewardIndex = a.Source.Index,
                    }, botId);
                }
                else if (a.Verb == Verb.Proceed && rt.RewardCtx.Set != null)
                {
                    if (!rt.RewardCtx.Terminal)
                    {
                        VirtualLobbyInjector.DeliverFromVirtualBot(new RewardSetSkippedMessage
                        {
                            location = loc,
                            setId = rt.RewardCtx.Set.Id,
                        }, botId);
                    }
                    else
                    {
                        rt.DismissedTerminalRewardSetId = rt.RewardCtx.Set.Id;
                        _scanner.Context?.SetSeatMapOpen(seat, true);
                    }
                }
                break;
            }
            case DecisionKind.Rest:
            {
                if (a.Verb == Verb.Proceed)
                {
                    rt.FinishedRestFloor = run.TotalFloor;
                    _scanner.Context?.SetSeatMapOpen(seat, true);
                }
                else if (a.Verb == Verb.ChooseOption)
                {
                    if (a.Source.RestOption is MendRestSiteOption)
                    {
                        Player? target = RoomDecisions.MendTarget(run.Players, botPlayer, a.Aux);
                        if (target == null) return;
                        s_pendingMendTargets[botId] = target.NetId;
                    }
                    OptionIndexChosenMessage msg = default;
                    msg.type = OptionIndexType.RestSite;
                    msg.optionIndex = (uint)a.Source.Index;
                    msg.location = loc;
                    VirtualLobbyInjector.DeliverFromVirtualBot(msg, botId);
                }
                break;
            }
            case DecisionKind.Shop:
            {
                if (a.Verb == Verb.Proceed)
                {
                    rt.FinishedShopFloor = run.TotalFloor;
                    _scanner.Context?.SetSeatMapOpen(seat, true);
                }
                else if (a.Verb == Verb.ChooseOption && a.Source.ShopEntry.Id.HasValue)
                {
                    VirtualLobbyInjector.DeliverFromVirtualBot(new MerchantEntryPurchasedMessage
                    {
                        Location = loc,
                        id = a.Source.ShopEntry.Id.Value,
                    }, botId);
                }
                break;
            }
            case DecisionKind.Treasure:
            {
                if (a.Verb == Verb.OpenChest)
                {
                    rt.OpenedChestFloor = run.TotalFloor;
                    VirtualLobbyInjector.DeliverFromVirtualBot(new TreasureChestOpenedMessage { Location = loc }, botId);
                }
                else if (a.Verb == Verb.ChooseOption)
                {
                    int pickIndex = a.Source.Index;
                    IReadOnlyList<RelicModel>? curRelics = rm.TreasureRoomRelicSynchronizer.CurrentRelics;
                    if (respectHuman && curRelics != null && curRelics.Count > 1)
                    {
                        HashSet<int> humanTaken = new HashSet<int>();
                        for (int s = 0; s < run.Players.Count; s++)
                        {
                            ulong nid = run.Players[s].NetId;
                            if (VirtualBotRegistry.IsVirtualBotNetId(nid)) continue;
                            if (s_treasureVotes.TryGetValue(nid, out int? hv) && hv.HasValue) humanTaken.Add(hv.Value);
                        }
                        if (humanTaken.Contains(pickIndex))
                        {
                            for (int ri = 0; ri < curRelics.Count; ri++)
                            {
                                if (!humanTaken.Contains(ri))
                                {
                                    pickIndex = ri;
                                    break;
                                }
                            }
                        }
                    }
                    rt.PickedTreasureFloor = run.TotalFloor;
                    SendBotGameAction(rm, botId, new PickRelicAction(botPlayer, pickIndex, rm.TreasureRoomRelicSynchronizer._currentRound));
                }
                break;
            }
            case DecisionKind.Event:
            {
                EventModel ev = rm.EventSynchronizer.GetEventForPlayer(botPlayer);
                if (a.Verb == Verb.Proceed || (a.Verb == Verb.ChooseOption && a.Source.EventOption != null && a.Source.EventOption.IsProceed))
                {
                    rt.FinishedEventFloor = run.TotalFloor;
                    _scanner.Context?.SetSeatMapOpen(seat, true);
                }
                else if (a.Verb == Verb.ChooseOption && ev != null)
                {
                    int optIdx = a.Source.Index;
                    if (ev.IsShared)
                    {
                        if (respectHuman && AnyHumanVotedSharedEvent(run, rm.EventSynchronizer, out int humanOpt) && humanOpt >= 0 && humanOpt < ev.CurrentOptions.Count)
                        {
                            optIdx = humanOpt;
                        }
                        rt.VotedEventRoomFloor = run.TotalFloor;
                        rt.VotedEventPage = rm.EventSynchronizer._pageIndex;
                        rt.EventRetryAt = _clock.Elapsed.TotalMilliseconds + 1800;
                        VotedForSharedEventOptionMessage vmsg = default;
                        vmsg.optionIndex = (uint)optIdx;
                        vmsg.pageIndex = rm.EventSynchronizer._pageIndex;
                        vmsg.location = loc;
                        VirtualLobbyInjector.DeliverFromVirtualBot(vmsg, botId);
                    }
                    else
                    {
                        OptionIndexChosenMessage emsg = default;
                        emsg.type = OptionIndexType.Event;
                        emsg.optionIndex = (uint)optIdx;
                        emsg.location = loc;
                        VirtualLobbyInjector.DeliverFromVirtualBot(emsg, botId);
                    }
                }
                break;
            }
        }
    }

    private static void SendBotGameAction(RunManager rm, ulong botNetId, GameAction action)
    {
        VirtualLobbyInjector.DeliverFromVirtualBot(new RequestEnqueueActionMessage
        {
            action = action.ToNetAction(),
            location = rm.RunLocationTargetedBuffer.CurrentLocation,
        }, botNetId);
    }

    private static void ResolveRemoteChoice(Player botPlayer, PendingRemoteChoice pending)
    {
        try
        {
            PlayerChoiceResult result;
            if (s_pendingMendTargets.Remove(botPlayer.NetId, out ulong mendTargetNetId) &&
                botPlayer.RunState.CurrentRoom is RestSiteRoom && pending.Prompt == null && pending.CardReward == null)
            {
                result = PlayerChoiceResult.FromPlayerId(mendTargetNetId);
            }
            else if (pending.CardReward != null)
            {
                // Pick the highest-rarity / upgraded card offer (or index 0) cleanly on remote card reward prompt
                result = PlayerChoiceResult.FromIndex(0);
            }
            else if (pending.Prompt != null)
            {
                List<CardModel> cands = RebuildPromptCandidates(pending.Prompt);
                int count = Math.Clamp(pending.Prompt.ExpectMin > 0 ? pending.Prompt.ExpectMin : 1, 0, cands.Count);
                List<CardModel> picked = cands.Take(count).ToList();
                result = EncodePromptChoiceResult(pending.Prompt, cands, picked);
            }
            else
            {
                result = PlayerChoiceResult.FromIndex(0);
            }

            Callable.From(() =>
            {
                VirtualLobbyInjector.DeliverFromVirtualBot(new PlayerChoiceMessage
                {
                    choiceId = pending.ChoiceId,
                    result = result.ToNetData(),
                }, botPlayer.NetId);
            }).CallDeferred();
        }
        catch (Exception e)
        {
            Log.Warn("ResolveRemoteChoice fallback error: " + e.Message);
        }
    }

    private static List<CardModel> RebuildPromptCandidates(SelectionPrompt p)
    {
        Player player = p.Player;
        switch (p.InnerEntry)
        {
            case CardSelectEntry.ChooseACardScreen:
                return p.GivenCards != null ? new List<CardModel>(p.GivenCards) : new List<CardModel>();
            case CardSelectEntry.SimpleGridForRewards:
                return p.GivenResults != null ? p.GivenResults.Select(r => r.Card).ToList() : new List<CardModel>();
            case CardSelectEntry.SimpleGrid:
                return p.GivenCards != null ? p.GivenCards.ToList() : new List<CardModel>();
            case CardSelectEntry.CombatPileFiltered:
            {
                if (p.Pile == null) return new List<CardModel>();
                IEnumerable<CardModel> seq = p.Filter == null ? p.Pile.Cards : p.Pile.Cards.Where(p.Filter).ToList();
                if (p.Pile.Type == PileType.Draw)
                {
                    seq = seq.OrderBy(x => x.Rarity).ThenBy(x => x);
                }
                return seq.ToList();
            }
            case CardSelectEntry.DeckForUpgrade:
                return PileType.Deck.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList();
            case CardSelectEntry.DeckForTransformation:
                return PileType.Deck.GetPile(player).Cards.Where(c => c.Type != CardType.Quest && c.IsTransformable).ToList();
            case CardSelectEntry.DeckForEnchantmentCards:
            {
                if (p.GivenCards == null || p.GivenCards.Count == 0) return new List<CardModel>();
                Player owner = p.GivenCards[0].Owner;
                var indexMap = PileType.Deck.GetPile(owner).Cards.Select((card, idx) => (card, idx)).ToDictionary(x => x.card, x => x.idx);
                return p.GivenCards.OrderBy(c => indexMap.TryGetValue(c, out int idx) ? idx : 0).ToList();
            }
            case CardSelectEntry.DeckGeneric:
            {
                List<CardModel> source = PileType.Deck.GetPile(player).Cards.ToList();
                List<CardModel> list = p.Filter == null ? source : source.Where(p.Filter).ToList();
                return p.SortingOrder != null ? list.OrderBy(p.SortingOrder).ToList() : list;
            }
            case CardSelectEntry.Hand:
                return PileType.Hand.GetPile(player).Cards.Where(p.Filter ?? (_ => true)).ToList();
            case CardSelectEntry.HandForUpgrade:
                return PileType.Hand.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList();
            default:
                return p.GivenCards != null ? p.GivenCards.ToList() : new List<CardModel>();
        }
    }

    private static PlayerChoiceResult EncodePromptChoiceResult(SelectionPrompt p, List<CardModel> candidates, List<CardModel> picked)
    {
        switch (p.InnerEntry)
        {
            case CardSelectEntry.ChooseACardScreen:
                return PlayerChoiceResult.FromIndex(picked.Count > 0 ? candidates.IndexOf(picked[0]) : -1);
            case CardSelectEntry.SimpleGridForRewards:
            case CardSelectEntry.SimpleGrid:
                return PlayerChoiceResult.FromIndexes(picked.Select(c => candidates.IndexOf(c)).Where(i => i >= 0).ToList());
            case CardSelectEntry.CombatPileFiltered:
            case CardSelectEntry.Hand:
                return PlayerChoiceResult.FromMutableCombatCards(picked);
            case CardSelectEntry.HandForUpgrade:
                return PlayerChoiceResult.FromMutableCombatCard(picked.FirstOrDefault());
            case CardSelectEntry.DeckForUpgrade:
            case CardSelectEntry.DeckForTransformation:
            case CardSelectEntry.DeckForEnchantmentCards:
            case CardSelectEntry.DeckGeneric:
                return PlayerChoiceResult.FromMutableDeckCards(picked);
            default:
                return p.Kind switch
                {
                    CardSelectKind.ChooseACard => PlayerChoiceResult.FromIndex(picked.Count > 0 ? candidates.IndexOf(picked[0]) : -1),
                    CardSelectKind.SimpleGrid or CardSelectKind.SimpleGridRewards =>
                        PlayerChoiceResult.FromIndexes(picked.Select(c => candidates.IndexOf(c)).Where(i => i >= 0).ToList()),
                    CardSelectKind.HandUpgrade => PlayerChoiceResult.FromMutableCombatCard(picked.FirstOrDefault()),
                    CardSelectKind.CombatPile or CardSelectKind.Hand or CardSelectKind.HandDiscard =>
                        PlayerChoiceResult.FromMutableCombatCards(picked),
                    _ => PlayerChoiceResult.FromMutableDeckCards(picked),
                };
        }
    }
}
