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
/// - Reuses vanilla `Config.AutoplayDelay*` sliders (`650ms` card play, `800ms` end turn, `1500ms` map/macro);
/// - Publishes live pre-play colored Bezier aiming pointers (`LiveAimPointer`) during the pre-play window so all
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
        public int VotedMapGen = -1;
        public int VotedEventRoomFloor = -1;
        public uint VotedEventPage = uint.MaxValue;
        public int OpenedChestFloor = -1;
        public int PickedTreasureFloor = -1;
        public int FinishedRestFloor = -1;
        public int FinishedShopFloor = -1;
        public double LastSignalAtSec;
    }

    private static readonly Dictionary<ulong, PendingRemoteChoice> s_pendingChoices = new Dictionary<ulong, PendingRemoteChoice>();
    private static readonly Dictionary<CardReward, IReadOnlyList<CardRewardAlternative>> s_remoteCardAlts =
        new Dictionary<CardReward, IReadOnlyList<CardRewardAlternative>>();
    private static readonly Dictionary<ulong, int?> s_treasureVotes = new Dictionary<ulong, int?>();

    private readonly Config _cfg;
    private readonly FrameSource _frames;
    private readonly Scanner _scanner;
    private readonly AdvisorClient _client;
    private readonly string _sessionId;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private readonly BotSeatRuntime[] _seats =
    {
        new BotSeatRuntime(),
        new BotSeatRuntime(),
        new BotSeatRuntime(),
        new BotSeatRuntime(),
    };
    private double _nextPollMs;
    private int _lastSavedFloor = -1;

    /// <summary>Raised when a Mode-2 Bot emits a local tactical signal or a Mode-3 highlight event occurs.</summary>
    public event Action<int, string, string>? TacticalBubbleEmitted;

    public VirtualBotDriver(Config cfg, FrameSource frames, Scanner scanner, AdvisorClient client, string sessionId)
    {
        _cfg = cfg;
        _frames = frames;
        _scanner = scanner;
        _client = client;
        _sessionId = sessionId;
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
        SelectionPrompt? topPrompt = SelectionCapture.Top();
        SelectionPrompt? myPrompt = topPrompt != null && ReferenceEquals(topPrompt.Player, player) ? topPrompt : null;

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

        CompanionSaveStore.TryRestoreForRun(run);
        if (run.TotalFloor != _lastSavedFloor)
        {
            _lastSavedFloor = run.TotalFloor;
            CompanionSaveStore.SaveForActiveRun(run);
            SpmtNetRelay.BroadcastBotRosterFromHost();
        }

        // Drain any newly arrived per-seat RL replies
        for (int s = 1; s < run.Players.Count && s < 4; s++)
        {
            JsonObject? rep = _client.TakeSeatReply(s, out long repSer);
            if (rep != null && repSer == _seats[s].ReqSerial)
            {
                _seats[s].LastReply = rep;
                _seats[s].RepliedSerial = repSer;
                double pwin = rep["pwin"]?.GetValue<double>() ?? 0.5;
                VirtualBotSlot? slot = VirtualBotRegistry.GetBotForSeat(run, s);
                if (slot != null) slot.LastPwin = pwin;
            }
        }

        double nowMs = _clock.Elapsed.TotalMilliseconds;
        if (nowMs < _nextPollMs) return;
        _nextPollMs = nowMs + 85.0;

        if (rm.IsChangingRooms || rm.IsPaused) return;
        RunContext? ctx = _scanner.EnsureRunContext();
        if (ctx == null) return;
        WinHistory.Fill(run, _scanner.Counters);

        for (int s = 1; s < run.Players.Count && s < 4; s++)
        {
            Player botPlayer = run.Players[s];
            if (!VirtualBotRegistry.IsVirtualBotNetId(botPlayer.NetId)) continue;
            StepSingleVirtualSeat(rm, run, ctx, botPlayer, s, nowMs);
        }
    }

    private void StepSingleVirtualSeat(RunManager rm, RunState run, RunContext ctx, Player botPlayer, int seat, double nowMs)
    {
        BotSeatRuntime rt = _seats[seat];

        // 1. Handle immediate remote choice waits (card reward pick / combat card select prompt)
        if (s_pendingChoices.TryGetValue(botPlayer.NetId, out PendingRemoteChoice? choice))
        {
            s_pendingChoices.Remove(botPlayer.NetId);
            ResolveRemoteChoice(botPlayer, choice);
            return;
        }

        // Wait until engine action queue is quiescent before enumerating next seat decision
        if (rm.ActionExecutor.IsRunning || rm.ActionExecutor.CurrentlyRunningAction != null || !rm.ActionQueueSet.IsEmpty)
        {
            return;
        }

        if (!TryBuildSeatDecision(rm, run, botPlayer, seat, rt, out bool shouldWaitHumanFirst))
        {
            return;
        }
        if (shouldWaitHumanFirst)
        {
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

        // Auto single / Auto gold fast-path
        if (d.Actions.Count == 1)
        {
            if (nowMs >= rt.ReadyToActAtMs)
            {
                rt.ReadyToActAtMs = nowMs + Math.Max(250, _cfg.AutoplayDelayAutoProceedMs);
                ExecuteBotAction(rm, run, botPlayer, seat, rt, d, 0);
            }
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

        // Encode seat perspective OBS frame & request RL inference if state changed
        byte[] frameBytes = _frames.EncodeForSeat(d, seat, run.Players.Count, _scanner.Episode, rt.StepId, 0);
        ulong hash = FrameSource.ContentHash(frameBytes);
        if (hash != rt.LastFrameHash)
        {
            rt.LastFrameHash = hash;
            rt.StepId++;
            rt.LastReply = null;
            rt.AimPublished = false;
            rt.ReadyToActAtMs = nowMs + DelayForDecisionMs(d.Kind, Verb.PlayCard);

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
                long ser = ++rt.ReqSerial;
                JsonObject hdr = new JsonObject
                {
                    ["op"] = "infer",
                    ["id"] = ser,
                    ["game"] = _sessionId,
                    ["seat"] = seat,
                    ["prev_action"] = rt.PrevAction,
                    ["prev_step_id"] = rt.PrevStepId >= 0 ? rt.PrevStepId : null,
                    ["reset_flags"] = _frames.EffectiveResetFlags,
                    ["peek"] = false,
                    ["action_labels"] = lblArr,
                };
                _client.PostSeat(seat, new Request { Header = hdr, Frame = frameBytes, Serial = ser });
            }
            return;
        }

        // Pick top action from RL reply (or safe heuristic fallback if Python server isn't connected yet)
        int chosenIdx = PickActionIndex(d, rt.LastReply, _client.Connected);
        if (chosenIdx < 0 || chosenIdx >= d.Actions.Count) return;

        LegalAction chosen = d.Actions[chosenIdx];
        VirtualBotSlot? botSlot = VirtualBotRegistry.GetBotForSeat(run, seat);
        if (botSlot != null && chosenIdx < rt.Labels.Count)
        {
            botSlot.LastBestActionLabel = rt.Labels[chosenIdx];
            botSlot.PlannedCard = chosen.Verb == Verb.PlayCard ? chosen.Source.Card : null;
            botSlot.PlannedTarget = !chosen.Target.IsNone ? chosen.Target.Creature : null;
        }

        // Publish pre-play colored aiming arrow & card badge during the pacing delay window!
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
        rt.ReadyToActAtMs = nowMs + DelayForDecisionMs(d.Kind, chosen.Verb);
        MaybeEmitMode2TacticalSignal(run, seat, botSlot, rt, chosenIdx);
        ExecuteBotAction(rm, run, botPlayer, seat, rt, d, chosenIdx);
    }

    private int DelayForDecisionMs(DecisionKind kind, Verb verb) => kind switch
    {
        DecisionKind.Combat => verb == Verb.EndTurn
            ? Math.Max(250, _cfg.AutoplayDelayCombatEndTurnMs)
            : Math.Max(250, _cfg.AutoplayDelayCombatCardMs),
        DecisionKind.Map => Math.Max(350, _cfg.AutoplayDelayMapMs),
        _ => Math.Max(350, _cfg.AutoplayDelayMacroMs),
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
        if (clientConnected) return -1; // still waiting for 30ms reply

        // Offline fallback if Python server is stopped: play first legal card or end turn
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

        int tgtOrd = action.Target.IsNone ? -1 : action.Target.Index;
        double nowSec = Time.GetTicksMsec() / 1000.0;
        double durSec = Math.Max(0.45, _cfg.AutoplayDelayCombatCardMs / 1000.0 + 0.15);
        VirtualBotRegistry.SetAimPointer(seat, new LiveAimPointer
        {
            Seat = seat,
            CardTitle = title,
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
                if (!completed)
                {
                    rt.RewardCtx.Set = topSet;
                    rt.RewardCtx.Terminal = topSet.Room is CombatRoom;
                    RoomDecisions.Reward(run, topSet, rt.RewardCtx, rt.Decision, seat);
                    // Only act on untaken rewards; if only Proceed remains on terminal set, fall through to Map vote!
                    bool hasRewardPick = rt.Decision.Actions.Exists(a => a.Verb == Verb.ChooseOption);
                    if (hasRewardPick) return true;
                }
            }
        }

        // 3. Map Vote (when NMapScreen is travel-enabled or current room is complete)
        MapSelectionSynchronizer mapSync = rm.MapSelectionSynchronizer;
        NMapScreen? mapScreen = NMapScreen.Instance;
        if (mapScreen != null && mapScreen.IsOpen && mapScreen.IsTravelEnabled && rt.VotedMapGen != mapSync.MapGenerationCount)
        {
            if (!RoomDecisions.Map(run, rt.MapCtx, rt.Decision, seat)) return false;
            if (respectHuman && !AnyHumanVotedMap(run, mapSync, out MapCoord? humanCoord))
            {
                shouldWaitHumanFirst = true;
                return true;
            }
            return true;
        }

        // 4. Current non-combat room
        switch (run.CurrentRoom)
        {
            case RestSiteRoom when rt.FinishedRestFloor != run.TotalFloor:
            {
                if (!RoomDecisions.Rest(run, botPlayer, rt.RestCtx, rt.Decision, seat)) return false;
                return true;
            }
            case MerchantRoom when rt.FinishedShopFloor != run.TotalFloor:
            {
                MerchantInventory inv = rm.MerchantSynchronizer.GetInventoryFor(botPlayer);
                return RoomDecisions.Shop(botPlayer, run, inv, rt.ShopCtx, rt.Decision, seat) == null;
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
                return false;
            }
            case EventRoom:
            {
                EventModel ev = rm.EventSynchronizer.GetEventForPlayer(botPlayer);
                if (ev == null || ev.IsFinished || rm.EventSynchronizer._pendingOptionTasks.Exists(t => !t.IsCompleted))
                {
                    return false;
                }
                if (ev.IsShared)
                {
                    if (rt.VotedEventRoomFloor == run.TotalFloor && rt.VotedEventPage == rm.EventSynchronizer._pageIndex)
                    {
                        return false;
                    }
                    if (respectHuman && !AnyHumanVotedSharedEvent(run, rm.EventSynchronizer, out _))
                    {
                        shouldWaitHumanFirst = true;
                        return true;
                    }
                }
                return RoomDecisions.Event(ev, botPlayer, rt.EventCtx, rt.Decision, seat);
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
                if (mv.HasValue)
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
        LegalAction a = d.Actions[actionIndex];
        ulong botId = botPlayer.NetId;
        RunLocation loc = rm.RunLocationTargetedBuffer.CurrentLocation;
        bool respectHuman = _cfg.TeamPriorityMode == (int)TeamPriorityMode.RespectHumanFirst && _cfg.HumanTakeoverMode != (int)HumanTakeoverMode.FullAuto;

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
                    case Verb.UsePotion:
                    {
                        PotionModel? pot = botPlayer.GetPotionAtSlotIndex(a.Source.Index);
                        if (pot != null)
                        {
                            TargetType tt = pot.TargetType;
                            Creature? arg = tt == TargetType.AnyEnemy || (tt == TargetType.AnyPlayer && pot.CanThrowAtAlly())
                                ? (a.Target.IsNone ? null : a.Target.Creature)
                                : (tt == TargetType.Self || pot.IsValidTarget(botPlayer.Creature) ? botPlayer.Creature : null);
                            VirtualBotRegistry.MarkPotionQueued(pot);
                            SendBotGameAction(rm, botId, new UsePotionAction(pot, arg, CombatManager.Instance.IsInProgress));
                        }
                        break;
                    }
                    case Verb.DiscardPotion:
                        SendBotGameAction(rm, botId, new DiscardPotionGameAction(botPlayer, (uint)a.Source.Index, CombatManager.Instance.IsInProgress));
                        break;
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
                else if (a.Verb == Verb.Proceed && rt.RewardCtx.Set != null && !rt.RewardCtx.Terminal)
                {
                    VirtualLobbyInjector.DeliverFromVirtualBot(new RewardSetSkippedMessage
                    {
                        location = loc,
                        setId = rt.RewardCtx.Set.Id,
                    }, botId);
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
                if (a.Verb == Verb.ChooseOption && ev != null)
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
            if (pending.CardReward != null)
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
        return p.Kind switch
        {
            CardSelectKind.ChooseACard or CardSelectKind.SimpleGrid =>
                p.GivenCards != null ? p.GivenCards.ToList() : new List<CardModel>(),
            CardSelectKind.SimpleGridRewards =>
                p.GivenResults != null ? p.GivenResults.Select(r => r.Card).ToList() : new List<CardModel>(),
            CardSelectKind.CombatPile =>
                p.Pile != null ? (p.Filter == null ? p.Pile.Cards.ToList() : p.Pile.Cards.Where(p.Filter).ToList()) : new List<CardModel>(),
            CardSelectKind.DeckUpgrade =>
                PileType.Deck.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList(),
            CardSelectKind.DeckTransform =>
                PileType.Deck.GetPile(player).Cards.Where(c => c.Type != CardType.Quest && c.IsTransformable).ToList(),
            CardSelectKind.DeckRemoval or CardSelectKind.DeckGeneric =>
                PileType.Deck.GetPile(player).Cards.Where(p.Filter ?? (_ => true)).ToList(),
            CardSelectKind.Hand or CardSelectKind.HandDiscard =>
                PileType.Hand.GetPile(player).Cards.Where(p.Filter ?? (_ => true)).ToList(),
            CardSelectKind.HandUpgrade =>
                PileType.Hand.GetPile(player).Cards.Where(c => c.IsUpgradable).ToList(),
            _ => p.GivenCards != null ? p.GivenCards.ToList() : new List<CardModel>(),
        };
    }

    private static PlayerChoiceResult EncodePromptChoiceResult(SelectionPrompt p, List<CardModel> candidates, List<CardModel> picked)
    {
        return p.Kind switch
        {
            CardSelectKind.ChooseACard =>
                PlayerChoiceResult.FromIndex(picked.Count > 0 ? candidates.IndexOf(picked[0]) : -1),
            CardSelectKind.SimpleGrid or CardSelectKind.SimpleGridRewards =>
                PlayerChoiceResult.FromIndexes(picked.Select(c => candidates.IndexOf(c)).Where(i => i >= 0).ToList()),
            CardSelectKind.HandUpgrade =>
                PlayerChoiceResult.FromMutableCombatCard(picked.FirstOrDefault()),
            CardSelectKind.CombatPile or CardSelectKind.Hand or CardSelectKind.HandDiscard =>
                PlayerChoiceResult.FromMutableCombatCards(picked),
            _ => PlayerChoiceResult.FromMutableDeckCards(picked),
        };
    }
}
