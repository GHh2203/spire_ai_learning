using System;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Obs.Schema;

namespace SpireHost.Driver;

/// <summary>Public win history (obs O3, GLOBAL 44-48): the host counts CombatManager.CombatWon; see SpireAdvisor.Game.WinHistory.</summary>
public sealed class EpisodeCounters
{
    public long CombatsWon;
    public int ElitesWon;
    public int BossesWon;
    public int LastWonRoomType = -1;
    public int LastWonTotalFloor = -1;
}

public sealed class RunContext
{
    private readonly bool[] _seatMapOpen = new bool[4];
    private readonly bool[] _seatActReady = new bool[4];
    private readonly int[] _seatFlags = new int[4];

    public RunContext(RunState run, EpisodeCounters counters)
    {
        Run = run;
        Counters = counters;
    }

    public RunState Run { get; }

    public RunManager RunManager => RunManager.Instance;

    public EpisodeCounters Counters { get; }

    /// <summary>Public draw-pile position knowledge maintained by read-only Harmony hooks (DrawKnowledgeTracker).</summary>
    public DrawPileKnowledge DrawKnowledge { get; } = new DrawPileKnowledge();

    public bool IntentPerformed(Creature enemy) => SpireAdvisor.Game.IntentTracker.IntentPerformed(enemy);

    public bool IsPotionQueued(PotionModel potion) =>
        SpireAdvisor.Multiplayer.VirtualBotRegistry.IsPotionQueued(potion) || potion.IsQueued;

    public void ResetRoomStatus()
    {
        Array.Clear(_seatMapOpen);
        Array.Clear(_seatActReady);
        Array.Clear(_seatFlags);
    }

    public void SetSeatMapOpen(int seat, bool open = true)
    {
        if ((uint)seat < 4u) _seatMapOpen[seat] = open;
    }

    public void SetSeatFlag(int seat, int flagBit)
    {
        if ((uint)seat < 4u) _seatFlags[seat] |= flagBit;
    }

    public DecisionKind SeatScreen(int seat)
    {
        if (CombatManager.Instance.IsInProgress)
        {
            return DecisionKind.Combat;
        }
        if ((uint)seat < 4u && _seatActReady[seat])
        {
            return DecisionKind.None;
        }
        AbstractRoom? room = Run.CurrentRoom;
        if (((uint)seat < 4u && _seatMapOpen[seat]) || room is MapRoom)
        {
            return DecisionKind.Map;
        }
        return room switch
        {
            EventRoom => DecisionKind.Event,
            MerchantRoom => DecisionKind.Shop,
            RestSiteRoom => DecisionKind.Rest,
            TreasureRoom => DecisionKind.Treasure,
            _ => DecisionKind.None,
        };
    }

    public int SeatStatusBits(int seat)
    {
        if ((uint)seat >= 4u) return 0;
        int bits = _seatFlags[seat];
        if (_seatMapOpen[seat]) bits |= (int)SeatStatus.Proceeded;
        if (_seatActReady[seat]) bits |= (int)SeatStatus.ActReady;
        return bits;
    }
}
