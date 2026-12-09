using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Runs.History;
using SpireHost.Driver;

namespace SpireAdvisor.Game;

/// <summary>
/// GLOBAL 44-48 (public win history). The host counts CombatManager.CombatWon during the episode; the advisor may attach
/// to a run in the middle (a continued save), so the counts are derived from the run's public history instead: every
/// room entered is recorded (RunManager.EnterRoom appends a MapPointRoomHistoryEntry, TotalFloor = number of map point
/// entries), and every combat room of the history was won except the one whose combat is still in progress.
/// </summary>
public static class WinHistory
{
    public static void Fill(RunState run, EpisodeCounters c)
    {
        c.CombatsWon = 0;
        c.ElitesWon = 0;
        c.BossesWon = 0;
        c.LastWonRoomType = -1;
        c.LastWonTotalFloor = -1;
        bool inProgress = CombatManager.Instance.IsInProgress;
        int floor = 0;
        int lastFloor = -1;
        RoomType lastType = RoomType.Unassigned;
        int combats = 0;
        List<(RoomType type, int floor)> won = new List<(RoomType, int)>();
        foreach (IReadOnlyList<MapPointHistoryEntry> act in run.MapPointHistory)
        {
            foreach (MapPointHistoryEntry e in act)
            {
                floor++;
                foreach (MapPointRoomHistoryEntry r in e.Rooms)
                {
                    if (r.RoomType == RoomType.Monster || r.RoomType == RoomType.Elite || r.RoomType == RoomType.Boss)
                    {
                        won.Add((r.RoomType, floor));
                        combats++;
                    }
                }
            }
        }
        if (inProgress && won.Count > 0)
        {
            won.RemoveAt(won.Count - 1);
        }
        foreach ((RoomType type, int f) in won)
        {
            c.CombatsWon++;
            if (type == RoomType.Elite)
            {
                c.ElitesWon++;
            }
            else if (type == RoomType.Boss)
            {
                c.BossesWon++;
            }
            lastType = type;
            lastFloor = f;
        }
        if (won.Count > 0)
        {
            c.LastWonRoomType = (int)lastType;
            c.LastWonTotalFloor = lastFloor;
        }
    }
}
