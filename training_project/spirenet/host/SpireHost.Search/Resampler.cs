using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Ascension;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.Extensions;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Serialization;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;

namespace SpireHost.Search;

/// <summary>How a draw pile is ordered before the re-draw.</summary>
public enum PileOrder
{
    /// <summary>The search resampler: a TOTAL canonical order on card states (<see cref="Resampler.SortCanonical"/>).</summary>
    Canonical = 0,

    /// <summary>
    /// TEST ONLY (leak-test positive control): the game's own ListExtensions.StableShuffle = List.Sort by
    /// AbstractModel.CompareTo (model Id only; List.Sort is not stable) + shuffle. Same-Id cards that differ (Strike /
    /// Strike+) keep a relative order that comes from the true pile: a leak.
    /// </summary>
    GameStableShuffle = 1,
}

/// <summary>
/// Re-randomisation of a fork child (plan step H3; fork study section 3): every hidden quantity of the running fight is
/// replaced by a fresh sample drawn from the search seed alone, through the game's own objects and routines.
///   * every seat's DRAW PILE ORDER: driven by the shared per-player <see cref="DrawPileKnowledge"/> (GitHub Issue #2).
///     Publicly known exact Top [0..T-1] and Bottom [N-B..N-1] slots are pinned in place; each hidden slice
///     (TopUnordered, Unknown middle, BottomUnordered) is independently put into a total canonical order that is a
///     function of that slice's multiset of card states only (<see cref="SortCanonical"/>), then shuffled with the
///     game's UnstableShuffle and a fresh Rng. Discard and exhaust piles keep their order (the game shows them unsorted);
///   * all 12 RUN streams (RunRngSet.MockRng), every seat's 4 PLAYER streams, every monster's own Rng and the encounter's Rng.
/// Kept from the truth: each monster's displayed next move and its move-state machine (public history), and every hidden
/// but deterministic field (audit H5).
/// The search seed comes from the client (master search seed + public counters); nothing of the game is mixed in.
/// </summary>
public static class Resampler
{
    /// <summary>Resampler algorithm version recorded in fork provenance logs (v2 = conditional encounter pools + exact Bayes shared-ancient posterior).</summary>
    public const int Version = 2;

    public sealed class Info
    {
        public int ResamplerVersion = Version;
        public ulong Seed;
        public ulong MacroSeed;
        public int CardsRedrawn;

        /// <summary>Adjacent draw-pile cards equal under the canonical order (indistinguishable states; their relative order does not matter).</summary>
        public int CanonicalTies;

        public string ActEntry = "";
        public int NormalVisited;
        public int EliteVisited;
        public string FirstNewNormalEncounter = "";
        public string FirstNewEliteEncounter = "";
    }

    private static readonly FieldInfo s_runRngSeedField =
        typeof(RunRngSet).GetField("<Seed>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)!;
    private static readonly FieldInfo s_playerRngSeedField =
        typeof(PlayerRngSet).GetField("<Seed>k__BackingField", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)!;
    private static readonly PropertyInfo s_runActsProp =
        typeof(RunState).GetProperty(nameof(RunState.Acts), BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public)!;
    private static readonly FieldInfo s_cardRarityRngField =
        FindInstanceField(typeof(MegaCrit.Sts2.Core.Odds.CardRarityOdds), "_rng");
    private static readonly FieldInfo s_potionRewardRngField =
        FindInstanceField(typeof(MegaCrit.Sts2.Core.Odds.PotionRewardOdds), "_rng");
    private static readonly FieldInfo s_unknownMapPointRngField =
        FindInstanceField(typeof(MegaCrit.Sts2.Core.Odds.UnknownMapPointOdds), "_rng");

    private static FieldInfo FindInstanceField(Type type, string name)
    {
        for (Type? cur = type; cur != null; cur = cur.BaseType)
        {
            FieldInfo? f = cur.GetField(name, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly);
            if (f != null)
            {
                return f;
            }
        }
        throw new MissingFieldException(type.FullName, name);
    }

    /// <summary>Re-seed an existing Rng instance IN-PLACE so cached references (AbstractOdds._rng, etc.) are also resampled.</summary>
    internal static void ReseedInPlace(Rng target, ulong seed)
    {
        target.LoadFromSerializable(new Rng(seed).ToSerializable());
    }

    internal static void SetRunRngSeed(RunRngSet rngSet, ulong seed) => s_runRngSeedField.SetValue(rngSet, seed);

    internal static void SetPlayerRngSeed(PlayerRngSet rngSet, ulong seed) => s_playerRngSeedField.SetValue(rngSet, seed);

    /// <summary>
    /// Re-seeds all run and player RNG streams (plus RunRngSet.Seed and PlayerRngSet.Seed read when
    /// EncounterModel.GenerateMonstersWithSlots and CombatState.CreateCreature spawn a restarted combat)
    /// from <paramref name="seed"/>. Optionally also re-randomises future macro state when FlagGame is set.
    /// </summary>
    public static void ReseedForDeckRestart(RunContext ctx, ulong seed, bool resampleMacroState = false)
    {
        Rng r = new Rng(seed);
        SetRunRngSeed(ctx.Run.Rng, r.NextUnsignedLong());
        IReadOnlyList<Player> players = ctx.Run.Players;
        for (int s = 0; s < players.Count; s++)
        {
            Player p = players[s];
            SetPlayerRngSeed(p.PlayerRng, r.NextUnsignedLong());
            foreach (PlayerRngType t in Enum.GetValues<PlayerRngType>())
            {
                ulong pSeed = r.NextUnsignedLong();
                Rng target = p.PlayerRng._rngs[t];
                ReseedInPlace(target, pSeed);
                if (t == PlayerRngType.Rewards)
                {
                    s_cardRarityRngField.SetValue(p.PlayerOdds.CardRarity, target);
                    s_potionRewardRngField.SetValue(p.PlayerOdds.PotionReward, target);
                }
            }
        }
        foreach (RunRngType t in Enum.GetValues<RunRngType>())
        {
            ulong rSeed = r.NextUnsignedLong();
            Rng target = ctx.Run.Rng._rngs[t];
            ReseedInPlace(target, rSeed);
            if (t == RunRngType.UnknownMapPoint)
            {
                s_unknownMapPointRngField.SetValue(ctx.Run.Odds.UnknownMapPoint, target);
            }
        }
        if (resampleMacroState)
        {
            ulong macroSeed = r.NextUnsignedLong();
            RerandomiseMacroState(ctx, new Rng(macroSeed), info: null, macroSeed: macroSeed);
        }
    }

    public static Info Rerandomise(
        RunContext ctx,
        ObsEncoder keyEncoder,
        ulong seed,
        PileOrder order,
        bool resampleMacroState = false)
    {
        Info info = new Info { Seed = seed };
        Rng r = new Rng(seed);
        IReadOnlyList<Player> players = ctx.Run.Players;
        for (int s = 0; s < players.Count; s++)
        {
            Player p = players[s];
            PlayerCombatState? pcs = p.PlayerCombatState;
            if (pcs != null)
            {
                List<CardModel> cards = pcs.DrawPile._cards;
                PlayerDrawKnowledge? dk = ctx.DrawKnowledge.TryGet(p);
                if (order == PileOrder.Canonical)
                {
                    if (dk == null || !dk.HasAnyConstraint)
                    {
                        info.CanonicalTies += SortCanonical(ctx, keyEncoder, cards, s);
                        cards.UnstableShuffle(new Rng(r.NextUnsignedLong()));
                    }
                    else
                    {
                        dk.VerifyAgainstLive(cards);
                        int n = cards.Count;
                        int t = dk.Top.Count;
                        int tu = dk.TopUnordered.Count;
                        int b = dk.Bottom.Count;
                        int bu = dk.BottomUnordered.Count;
                        int unkStart = t + tu;
                        int unkCount = n - t - tu - bu - b;
                        // Top [0..t-1] and Bottom [n-b..n-1] are pinned in place.
                        if (tu > 1)
                        {
                            info.CanonicalTies += ResampleSlice(ctx, keyEncoder, cards, t, tu, s, r);
                        }
                        if (unkCount > 1)
                        {
                            info.CanonicalTies += ResampleSlice(ctx, keyEncoder, cards, unkStart, unkCount, s, r);
                        }
                        if (bu > 1)
                        {
                            info.CanonicalTies += ResampleSlice(ctx, keyEncoder, cards, n - b - bu, bu, s, r);
                        }
                    }
                }
                else
                {
                    if (dk == null || !dk.HasAnyConstraint)
                    {
                        cards.StableShuffle(new Rng(r.NextUnsignedLong()));
                    }
                    else
                    {
                        dk.VerifyAgainstLive(cards);
                        int n = cards.Count;
                        int t = dk.Top.Count;
                        int tu = dk.TopUnordered.Count;
                        int b = dk.Bottom.Count;
                        int bu = dk.BottomUnordered.Count;
                        int unkStart = t + tu;
                        int unkCount = n - t - tu - bu - b;
                        if (tu > 1) StableShuffleSlice(cards, t, tu, r);
                        if (unkCount > 1) StableShuffleSlice(cards, unkStart, unkCount, r);
                        if (bu > 1) StableShuffleSlice(cards, n - b - bu, bu, r);
                    }
                }
                info.CardsRedrawn += cards.Count;
            }
            foreach (PlayerRngType t in Enum.GetValues<PlayerRngType>())
            {
                ulong pSeed = r.NextUnsignedLong();
                Rng target = p.PlayerRng._rngs[t];
                ReseedInPlace(target, pSeed);
                if (t == PlayerRngType.Rewards)
                {
                    // Restore exact STS2 aliasing invariant (CardRarity._rng & PotionReward._rng === PlayerRng._rngs[Rewards])
                    s_cardRarityRngField.SetValue(p.PlayerOdds.CardRarity, target);
                    s_potionRewardRngField.SetValue(p.PlayerOdds.PotionReward, target);
                }
            }
        }
        foreach (RunRngType t in Enum.GetValues<RunRngType>())
        {
            ulong rSeed = r.NextUnsignedLong();
            Rng target = ctx.Run.Rng._rngs[t];
            ReseedInPlace(target, rSeed);
            if (t == RunRngType.UnknownMapPoint)
            {
                // Restore exact STS2 aliasing invariant (UnknownMapPoint._rng === RunRng._rngs[UnknownMapPoint])
                s_unknownMapPointRngField.SetValue(ctx.Run.Odds.UnknownMapPoint, target);
            }
        }
        if (ctx.Run.CurrentRoom is CombatRoom combatRoom && ctx.CombatManager.IsInProgress)
        {
            CombatState cs = combatRoom.CombatState;
            foreach (Creature e in cs._enemies)
            {
                if (e.Monster != null)
                {
                    e.Monster.Rng = new Rng(r.NextUnsignedLong());
                }
            }
            if (cs.Encounter != null)
            {
                cs.Encounter._rng = new Rng(r.NextUnsignedLong());
            }
        }
        if (resampleMacroState)
        {
            ulong macroSeed = r.NextUnsignedLong();
            info.MacroSeed = macroSeed;
            RerandomiseMacroState(ctx, new Rng(macroSeed), info, macroSeed);
        }
        return info;
    }

    /// <summary>
    /// Erases all non-combat hidden state (RunRngSet.Seed, PlayerRngSet.Seed, synchronizer RNGs,
    /// RelicGrabBags, unvisited RoomSet suffixes, future Acts, and active EventModel.Rng) while strictly
    /// preserving public state (current deck, relics, potions, HP, gold, current Act map, and current Act's
    /// public Boss / SecondBoss / Ancient).
    /// </summary>
    private static void RerandomiseMacroState(RunContext ctx, Rng r, Info? info, ulong macroSeed)
    {
        RunState run = ctx.Run;

        // 1. Replace get-only Seed backing fields read by EncounterModel, EventModel, StandardActMap, Rng(Player, Id)
        SetRunRngSeed(run.Rng, r.NextUnsignedLong());
        foreach (Player p in run.Players)
        {
            SetPlayerRngSeed(p.PlayerRng, r.NextUnsignedLong());
            ReshuffleRelicGrabBag(p.RelicGrabBag, r);
        }
        ReshuffleRelicGrabBag(run.SharedRelicGrabBag, r);

        // 2. Re-seed multiplayer synchronizer RNGs in-place (unconditional draws keep r aligned)
        ulong evSyncSeed = r.NextUnsignedLong();
        ulong mapSyncSeed = r.NextUnsignedLong();
        if (RunManager.Instance?.EventSynchronizer?._multiplayerOptionSelectionRng != null)
        {
            ReseedInPlace(RunManager.Instance.EventSynchronizer._multiplayerOptionSelectionRng, evSyncSeed);
        }
        if (RunManager.Instance?.MapSelectionSynchronizer?._multiplayerMapPointSelection != null)
        {
            ReseedInPlace(RunManager.Instance.MapSelectionSynchronizer._multiplayerMapPointSelection, mapSyncSeed);
        }

        // 3. Active EventRoom mutable event RNG (if inside an EventRoom)
        if (run.CurrentRoom is EventRoom er && er.LocalMutableEvent?.Rng != null)
        {
            ReseedInPlace(er.LocalMutableEvent.Rng, r.NextUnsignedLong());
        }

        // 4. Current Act: keep PUBLIC Boss, SecondBoss, Ancient, and visited prefixes; regenerate unvisited suffixes
        // strictly from the remaining weak / regular / elite GrabBags conditioned on the public visited prefix.
        bool isMultiplayer = run.Players.Count > 1;
        bool isBlitz = run.GameMode == GameMode.Blitz;
        ResampleCurrentActRoomSuffixes(run, run.Acts[run.CurrentActIndex], r, isMultiplayer, isBlitz, info);

        // 5. Future Acts (i > CurrentActIndex): exact conditional SharedAncients posterior + fresh acts/rooms/SecondBoss.
        ResampleFutureActsConditional(run, r, isMultiplayer, isBlitz);
    }

    /// <summary>
    /// Samples future Act models and SharedAncients subsets conditioned strictly on the publicly observed
    /// Ancients of acts [1 .. CurrentActIndex] using exact Bayes likelihood rejection over RunManager.GenerateRooms()'s
    /// allocation law (never reads any hidden parent _sharedAncientSubset).
    /// Matches stock Act-3 Darv probability 1/14 when Act-2 showed an exclusive ancient, 0 if Darv was already
    /// seen, and exact unconditional distribution when forking in Act 1.
    /// </summary>
    internal static void ResampleFutureActsConditional(RunState run, Rng r, bool isMultiplayer, bool isBlitz)
    {
        int curAct = run.CurrentActIndex;
        int totalActs = run.Acts.Count;
        if (curAct + 1 >= totalActs)
        {
            return;
        }
        List<ActModel> acts = run.Acts.ToList();
        List<AncientEventModel> allShared = run.UnlockState.SharedAncients
            .OrderBy(a => a.Id.Entry, StringComparer.Ordinal)
            .ToList();

        // Gather ONLY publicly observed Ancients for acts [1 .. curAct] (Act 0 never receives shared ancients).
        int nObs = Math.Max(0, curAct); // acts 1 .. curAct inclusive
        ModelId[] obsAncientId = new ModelId[nObs];
        HashSet<ModelId>[] localIds = new HashSet<ModelId>[nObs];
        int[] localCount = new int[nObs];
        double[] maxProb = new double[nObs];
        for (int idx = 0; idx < nObs; idx++)
        {
            ActModel obsAct = acts[idx + 1];
            obsAncientId[idx] = obsAct.Ancient.Id;
            HashSet<ModelId> locs = new HashSet<ModelId>();
            foreach (AncientEventModel loc in obsAct.GetUnlockedAncients(run.UnlockState))
            {
                locs.Add(loc.Id);
            }
            localIds[idx] = locs;
            localCount[idx] = Math.Max(1, locs.Count);
            bool isLocal = locs.Contains(obsAncientId[idx]);
            maxProb[idx] = 1.0 / (isLocal ? localCount[idx] : localCount[idx] + 1);
        }

        int nEligible = totalActs - 1; // acts 1 .. totalActs - 1
        List<AncientEventModel>[]? accepted = null;
        Rng allocRng = new Rng(r.NextUnsignedLong());
        List<AncientEventModel> poolBuf = new List<AncientEventModel>(allShared.Count);

        const int maxTries = 1024;
        for (int attempt = 0; attempt < maxTries; attempt++)
        {
            poolBuf.Clear();
            poolBuf.AddRange(allShared);
            poolBuf.UnstableShuffle(allocRng);

            List<AncientEventModel>[] candidate = new List<AncientEventModel>[nEligible];
            for (int a = 0; a < nEligible; a++)
            {
                int takeCount = allocRng.NextInt(poolBuf.Count + 1);
                List<AncientEventModel> sub = new List<AncientEventModel>(takeCount);
                for (int k = 0; k < takeCount; k++)
                {
                    sub.Add(poolBuf[k]);
                }
                if (takeCount > 0)
                {
                    poolBuf.RemoveRange(0, takeCount);
                }
                candidate[a] = sub;
            }

            if (nObs == 0)
            {
                accepted = candidate;
                break;
            }

            bool possible = true;
            double ratio = 1.0;
            for (int idx = 0; idx < nObs; idx++)
            {
                ModelId want = obsAncientId[idx];
                List<AncientEventModel> sub = candidate[idx];
                bool inPool = localIds[idx].Contains(want);
                if (!inPool)
                {
                    for (int k = 0; k < sub.Count; k++)
                    {
                        if (sub[k].Id == want)
                        {
                            inPool = true;
                            break;
                        }
                    }
                }
                if (!inPool)
                {
                    possible = false;
                    break;
                }
                double p = 1.0 / (localCount[idx] + sub.Count);
                ratio *= p / maxProb[idx];
            }

            if (possible && (ratio >= 1.0 || allocRng.NextDouble() < ratio))
            {
                accepted = candidate;
                break;
            }
        }

        if (accepted == null)
        {
            // Defensive fallback (unreachable for standard STS2 configurations): allocate unseen shared ancients.
            HashSet<ModelId> seen = new HashSet<ModelId>();
            for (int idx = 0; idx < nObs; idx++)
            {
                seen.Add(obsAncientId[idx]);
            }
            poolBuf.Clear();
            foreach (AncientEventModel a in allShared)
            {
                if (!seen.Contains(a.Id) && !run.VisitedEventIds.Contains(a.Id))
                {
                    poolBuf.Add(a);
                }
            }
            poolBuf.UnstableShuffle(allocRng);
            accepted = new List<AncientEventModel>[nEligible];
            for (int a = 0; a < nEligible; a++)
            {
                if (a < nObs)
                {
                    accepted[a] = new List<AncientEventModel>();
                }
                else
                {
                    int takeCount = allocRng.NextInt(poolBuf.Count + 1);
                    accepted[a] = poolBuf.Take(takeCount).ToList();
                    poolBuf.RemoveRange(0, takeCount);
                }
            }
        }

        for (int i = curAct + 1; i < totalActs; i++)
        {
            List<ActModel> choices = ModelDb.ActsByIndex[i]
                .Where(a => a.IsUnlocked(run.UnlockState))
                .OrderBy(a => a.Id.Entry, StringComparer.Ordinal)
                .ToList();
            ActModel chosen = r.NextItem(choices)!.ToMutable();
            chosen.SetSharedAncientSubset(accepted[i - 1]);
            chosen.GenerateRooms(new Rng(r.NextUnsignedLong()), run.UnlockState, isMultiplayer, isBlitz);
            if (i == totalActs - 1 && run.AscensionLevel >= (int)AscensionLevel.DoubleBoss)
            {
                List<EncounterModel> secondChoices = chosen.AllBossEncounters
                    .Where(e => e.Id != chosen.BossEncounter.Id)
                    .OrderBy(e => e.Id.Entry, StringComparer.Ordinal)
                    .ToList();
                chosen.SetSecondBossEncounter(r.NextItem(secondChoices));
            }
            acts[i] = chosen;
        }
        s_runActsProp.SetValue(run, acts);
    }

    private static void ReshuffleRelicGrabBag(RelicGrabBag bag, Rng r)
    {
        if (!bag.IsPopulated)
        {
            return;
        }
        foreach (RelicRarity rarity in bag._deques.Keys.OrderBy(k => (int)k))
        {
            List<RelicModel> deque = bag._deques[rarity];
            deque.Sort((a, b) => StringComparer.Ordinal.Compare(a.Id.Entry, b.Id.Entry));
            deque.UnstableShuffle(new Rng(r.NextUnsignedLong()));
        }
        if (bag._mpFallbackDequeue.Count > 1)
        {
            bag._mpFallbackDequeue.Sort((a, b) => StringComparer.Ordinal.Compare(a.Id.Entry, b.Id.Entry));
            bag._mpFallbackDequeue.UnstableShuffle(new Rng(r.NextUnsignedLong()));
        }
        if (bag._originalRelics != null && bag._originalRelics.Count > 1)
        {
            bag._originalRelics.Sort((a, b) => StringComparer.Ordinal.Compare(a.Id.Entry, b.Id.Entry));
        }
    }

    /// <summary>
    /// Regenerates all unvisited room suffixes of <paramref name="act"/> strictly from the publicly visited prefix
    /// (zero reads of unvisited parent encounters). Preserves exact game Weak / Regular / Elite bag state,
    /// tag-avoidance, single-remaining-candidate fallback, and bag-refill rules.
    /// </summary>
    internal static void ResampleCurrentActRoomSuffixes(RunState run, ActModel act, Rng r, bool isMultiplayer, bool isBlitz)
    {
        ResampleCurrentActRoomSuffixes(run, act, r, isMultiplayer, isBlitz, info: null);
    }

    private static void ResampleCurrentActRoomSuffixes(RunState run, ActModel act, Rng r, bool isMultiplayer, bool isBlitz, Info? info)
    {
        RoomSet cur = act.GetRoomsDebug();

        // Events: rebuild from fresh epoch-filtered event pool minus already-visited events, reset eventsVisited=0.
        ActModel freshAct = act.CanonicalInstance.ToMutable();
        freshAct.GenerateRooms(new Rng(r.NextUnsignedLong()), run.UnlockState, isMultiplayer, isBlitz);
        RoomSet fresh = freshAct.GetRoomsDebug();

        List<EventModel> remEvents = fresh.events.Where(e => !run.VisitedEventIds.Contains(e.Id)).ToList();
        if (remEvents.Count == 0)
        {
            remEvents = fresh.events.ToList();
        }
        cur.events.Clear();
        cur.events.AddRange(remEvents);
        cur.eventsVisited = 0;

        // Normal encounters: keep ONLY visited prefix [0..visited-1], discard unvisited tail immediately,
        // then draw remaining weak slots [visited..nWeak) from remaining Weak bag and regular slots [nWeak..total) from remaining Regular bag.
        int nWeak = isBlitz ? 1 : act.NumberOfWeakEncounters;
        int keepNormal = Math.Min(Math.Max(0, cur.normalEncountersVisited), cur.normalEncounters.Count);
        int totalNormal = Math.Max(act.GetNumberOfRooms(isMultiplayer), keepNormal);
        if (keepNormal < cur.normalEncounters.Count)
        {
            cur.normalEncounters.RemoveRange(keepNormal, cur.normalEncounters.Count - keepNormal);
        }
        Rng normRng = new Rng(r.NextUnsignedLong());
        EncounterModel[] weakPool = act.AllWeakEncounters.ToArray();
        EncounterModel[] regPool = act.AllRegularEncounters.ToArray();
        ResampleEncounterSegment(cur.normalEncounters, segStart: 0, segEnd: Math.Min(nWeak, totalNormal), weakPool, normRng);
        ResampleEncounterSegment(cur.normalEncounters, segStart: nWeak, segEnd: totalNormal, regPool, normRng);

        // Elite encounters: keep ONLY visited prefix [0..visited-1], discard unvisited tail immediately,
        // then draw [visited..totalElite) from remaining current-cycle Elite bag with exact refill & tag-avoidance.
        int keepElite = Math.Min(Math.Max(0, cur.eliteEncountersVisited), cur.eliteEncounters.Count);
        int totalElite = Math.Max(15, keepElite);
        if (keepElite < cur.eliteEncounters.Count)
        {
            cur.eliteEncounters.RemoveRange(keepElite, cur.eliteEncounters.Count - keepElite);
        }
        Rng eliteRng = new Rng(r.NextUnsignedLong());
        EncounterModel[] elitePool = act.AllEliteEncounters.ToArray();
        ResampleEncounterSegment(cur.eliteEncounters, segStart: 0, segEnd: totalElite, elitePool, eliteRng);

        if (info != null)
        {
            info.ActEntry = act.Id.Entry;
            info.NormalVisited = keepNormal;
            info.EliteVisited = keepElite;
            info.FirstNewNormalEncounter = keepNormal < cur.normalEncounters.Count ? cur.normalEncounters[keepNormal].Id.Entry : "";
            info.FirstNewEliteEncounter = keepElite < cur.eliteEncounters.Count ? cur.eliteEncounters[keepElite].Id.Entry : "";
        }
    }

    /// <summary>
    /// Fills <paramref name="list"/> up to <paramref name="segEnd"/> using exact STS2 v0.114.0 GrabBag +
    /// AddWithoutRepeatingTags semantics conditioned strictly on the visited entries in [<paramref name="segStart"/>, list.Count).
    /// </summary>
    private static void ResampleEncounterSegment(List<EncounterModel> list, int segStart, int segEnd, EncounterModel[] pool, Rng rng)
    {
        if (pool.Length == 0 || list.Count >= segEnd)
        {
            return;
        }
        int alreadyInSeg = Math.Max(0, list.Count - segStart);
        int usedInCycle = alreadyInSeg % pool.Length;
        GrabBag<EncounterModel> bag = new GrabBag<EncounterModel>();
        if (usedInCycle > 0)
        {
            HashSet<string> taken = new HashSet<string>(StringComparer.Ordinal);
            int cycleStart = list.Count - usedInCycle;
            for (int i = cycleStart; i < list.Count; i++)
            {
                taken.Add(list[i].Id.Entry);
            }
            for (int i = 0; i < pool.Length; i++)
            {
                if (!taken.Contains(pool[i].Id.Entry))
                {
                    bag.Add(pool[i], 1.0);
                }
            }
        }
        for (int idx = list.Count; idx < segEnd; idx++)
        {
            if (!bag.Any())
            {
                for (int i = 0; i < pool.Length; i++)
                {
                    bag.Add(pool[i], 1.0);
                }
            }
            EncounterModel? prev = list.Count > 0 ? list[list.Count - 1] : null;
            EncounterModel? chosen = bag.GrabAndRemove(rng, e => prev == null || (e.Id != prev.Id && !e.SharesTagsWith(prev)));
            if (chosen == null)
            {
                chosen = bag.GrabAndRemove(rng);
            }
            if (chosen != null)
            {
                list.Add(chosen);
            }
        }
    }

    private sealed class Keyed
    {
        public CardModel Card = null!;
        public int[] Enc = null!;
        public byte[] State = null!;
        public byte[] Vars = null!;
    }

    private static readonly List<int[]> s_keys = new List<int[]>(128);

    /// <summary>
    /// Puts <paramref name="cards"/> into the canonical order, a TOTAL order on card states: (1) the encoder's multiset
    /// content key of the card's CARDS row (schema 5.2.3: id, upgrade, costs, keywords, enchantment, affliction, printed
    /// VARS ... = what the team sees of the card), then for ties (2) the game's own serialised card state
    /// (NetFullCombatState.CardState: SerializableCard with upgrade level, enchantment and saved properties, affliction,
    /// modified energy cost, keywords), then (3) every DynamicVar of the card and of its enchantment (name, base,
    /// enchanted and preview value, just-upgraded). Cards equal on all three are indistinguishable states; the result as a
    /// sequence of states depends only on the multiset of states, never on the input order. Returns the number of such ties.
    /// </summary>
    private static readonly List<CardModel> s_sliceBuf = new List<CardModel>(64);

    private static int ResampleSlice(RunContext ctx, ObsEncoder keyEncoder, List<CardModel> cards, int start, int count, int seat, Rng r)
    {
        s_sliceBuf.Clear();
        for (int i = 0; i < count; i++)
        {
            s_sliceBuf.Add(cards[start + i]);
        }
        int ties = SortCanonical(ctx, keyEncoder, s_sliceBuf, seat);
        s_sliceBuf.UnstableShuffle(new Rng(r.NextUnsignedLong()));
        for (int i = 0; i < count; i++)
        {
            cards[start + i] = s_sliceBuf[i];
        }
        s_sliceBuf.Clear();
        return ties;
    }

    private static void StableShuffleSlice(List<CardModel> cards, int start, int count, Rng r)
    {
        s_sliceBuf.Clear();
        for (int i = 0; i < count; i++)
        {
            s_sliceBuf.Add(cards[start + i]);
        }
        s_sliceBuf.StableShuffle(new Rng(r.NextUnsignedLong()));
        for (int i = 0; i < count; i++)
        {
            cards[start + i] = s_sliceBuf[i];
        }
        s_sliceBuf.Clear();
    }

    public static int SortCanonical(RunContext ctx, ObsEncoder keyEncoder, List<CardModel> cards, int seat)
    {
        int n = cards.Count;
        if (n < 2)
        {
            return 0;
        }
        keyEncoder.DrawPileKeys(ctx, cards, seat, s_keys);
        if (s_keys.Count != n)
        {
            throw new InvalidOperationException("DrawPileKeys returned " + s_keys.Count + " keys for " + n + " cards");
        }
        Keyed[] k = new Keyed[n];
        for (int i = 0; i < n; i++)
        {
            k[i] = new Keyed { Card = cards[i], Enc = s_keys[i], State = StateBytes(cards[i]), Vars = VarBytes(cards[i]) };
        }
        // insertion sort (piles are small): stable, so the result is deterministic even for indistinguishable cards
        for (int i = 1; i < n; i++)
        {
            Keyed x = k[i];
            int j = i - 1;
            while (j >= 0 && Compare(k[j], x) > 0)
            {
                k[j + 1] = k[j];
                j--;
            }
            k[j + 1] = x;
        }
        int ties = 0;
        for (int i = 0; i < n; i++)
        {
            cards[i] = k[i].Card;
            if (i > 0 && Compare(k[i - 1], k[i]) == 0)
            {
                ties++;
            }
        }
        return ties;
    }

    private static int Compare(Keyed a, Keyed b)
    {
        int c = CompareInts(a.Enc, b.Enc);
        if (c != 0)
        {
            return c;
        }
        c = CompareBytes(a.State, b.State);
        return c != 0 ? c : CompareBytes(a.Vars, b.Vars);
    }

    /// <summary>Lexicographic; a proper prefix is smaller.</summary>
    private static int CompareInts(int[] a, int[] b)
    {
        int n = Math.Min(a.Length, b.Length);
        for (int i = 0; i < n; i++)
        {
            int c = a[i].CompareTo(b[i]);
            if (c != 0)
            {
                return c;
            }
        }
        return a.Length.CompareTo(b.Length);
    }

    private static int CompareBytes(byte[] a, byte[] b)
    {
        int c = a.AsSpan().SequenceCompareTo(b);
        return c < 0 ? -1 : c > 0 ? 1 : 0;
    }

    /// <summary>The game's serialisation of the card as the full-combat checksum sees it (NetFullCombatState.CardState).</summary>
    public static byte[] StateBytes(CardModel card)
    {
        PacketWriter w = new PacketWriter();
        w.Write(NetFullCombatState.CardState.From(card));
        w.ZeroByteRemainder();
        return w.Buffer.AsSpan(0, w.BytePosition).ToArray();
    }

    public static byte[] VarBytes(CardModel card)
    {
        List<byte> b = new List<byte>(64);
        AddVars(b, 1, card._dynamicVars);
        AddVars(b, 2, card.Enchantment?._dynamicVars);
        return b.ToArray();
    }

    private static readonly List<string> s_names = new List<string>(16);

    private static void AddVars(List<byte> b, byte tag, DynamicVarSet? set)
    {
        if (set == null)
        {
            return;
        }
        s_names.Clear();
        s_names.AddRange(set._vars.Keys);
        s_names.Sort(StringComparer.Ordinal);
        foreach (string name in s_names)
        {
            DynamicVar dv = set._vars[name];
            b.Add(tag);
            b.AddRange(Encoding.UTF8.GetBytes(name));
            b.Add(0);
            AddDecimal(b, dv.BaseValue);
            AddDecimal(b, dv.EnchantedValue);
            AddDecimal(b, dv.PreviewValue);
            b.Add(dv.WasJustUpgraded ? (byte)1 : (byte)0);
        }
    }

    private static void AddDecimal(List<byte> b, decimal d)
    {
        // the raw bits (value and scale) are state of the card: any total order on them is canonical
        foreach (int part in decimal.GetBits(d))
        {
            b.Add((byte)part);
            b.Add((byte)(part >> 8));
            b.Add((byte)(part >> 16));
            b.Add((byte)(part >> 24));
        }
    }
}
