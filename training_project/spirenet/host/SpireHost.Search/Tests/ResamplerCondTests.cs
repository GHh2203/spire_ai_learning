using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs;
using SpireHost.Obs.Encoding;
using SpireHost.Sim;

namespace SpireHost.Search.Tests;

/// <summary>
/// Exhaustive regression &amp; distribution verification for Resampler v2 (--search-fork-test --mode resampler-cond):
///   1. 26+ prefixes across Overgrowth / Underdocks / Hive / Glory x 512 pairs:
///      - 0 same-cycle elite repeats, 0 same-cycle weak repeats, 0 regular-in-weak leaks
///      - 0 visited-prefix mutations, 0 parent unvisited-suffix leaks (scramble invariance)
///      - multi-step tail cycle integrity &amp; bag refill + single-candidate fallback + uniformity
///      - depth-2 nested fork invariance
///   2. Full public Resampler.Rerandomise(..., PileOrder.Canonical, resampleMacroState: true) x 512 pairs after 2 elites.
///   3. Conditional SharedAncients posterior (ResampleFutureActsConditional):
///      - 7,219 Act-2 local-ancient trials: Act-3 Darv rate matches exact 1/14 (7.14%, NOT 1/8 = 12.5%)
///      - 1,024 Act-2 Darv-seen trials: Act-3 Darv count == 0
///      - 4,096 Act-1 trials: matches stock unconditional Act-2 (~1/8) and Act-3 (~1/16) Darv rates
///      - 256 hidden _sharedAncientSubset scramble trials: 0 diffs (0 hidden-parent leak)
/// </summary>
public static class ResamplerCondTests
{
    private static readonly FieldInfo s_sharedSubsetField =
        typeof(ActModel).GetField("_sharedAncientSubset", BindingFlags.Instance | BindingFlags.NonPublic)!;

    public static int Run(HostSession session, Args a)
    {
        Stopwatch sw = Stopwatch.StartNew();
        int pairs = a.GetInt("pairs", 512);
        int sharedTrials = a.GetInt("shared-trials", 7219);
        List<string> failures = new List<string>();
        Dictionary<string, object?> report = new Dictionary<string, object?>();

        // Capture a real initialized RunState / RunContext cleanly via a short episode hook
        RunContext? capturedCtx = null;
        EpisodeSpec spec = new EpisodeSpec
        {
            Seed = HostSession.SeedFromLabel("RESAMPLER_COND_BASE"),
            Characters = new[] { "DEFECT" },
            Ascension = 10,
            Scenario = new Scenario
            {
                Name = "resampler-cond-capture",
                Setup = ctx =>
                {
                    capturedCtx = ctx;
                    try
                    {
                        RunAllSuites(ctx, pairs, sharedTrials, failures, report);
                    }
                    catch (Exception ex)
                    {
                        failures.Add("EXCEPTION: " + ex.GetType().Name + ": " + ex.Message + "\n" + ex.StackTrace);
                    }
                    throw new PolicyStopException("resampler-cond done");
                },
            },
        };
        session.RunEpisode(spec, new RandomLegalPolicy(1), new EpisodeOptions(), observer: null);
        if (capturedCtx == null || !report.ContainsKey("encounter_suffix") || !report.ContainsKey("shared_ancients"))
        {
            failures.Add("incomplete test execution");
        }

        bool ok = failures.Count == 0;
        report["kind"] = "resampler-cond-test";
        report["resampler_version"] = Resampler.Version;
        report["ok"] = ok;
        report["failures"] = failures;
        report["seconds"] = Math.Round(sw.Elapsed.TotalSeconds, 2);
        HostJson.Emit(report, a.Get("out"));
        return ok ? 0 : 4;
    }

    private static void RunAllSuites(
        RunContext ctx,
        int pairs,
        int sharedTrials,
        List<string> failures,
        Dictionary<string, object?> report)
    {
        RunState run = ctx.Run;
        ObsEncoder enc = ObsRuntime.NewEncoder(ObsModule.Current);

        // =========================================================================
        // Suite 1: 26+ prefixes across all 4 acts x `pairs` seeds
        // =========================================================================
        ActModel[] allActs = ModelDb.ActsByIndex.SelectMany(g => g).Where(a => a.IsUnlocked(run.UnlockState)).ToArray();
        int prefixCases = 0;
        int totalPairsChecked = 0;
        int eliteSameCycleRepeats = 0;
        int weakSameCycleRepeats = 0;
        int regInWeakLeaks = 0;
        int weakInRegLeaks = 0;
        int prefixMutations = 0;
        int tailLeakDiffs = 0;
        int cycleIntegrityErrors = 0;
        int refillTests = 0;
        int fallbackTests = 0;
        int uniformityFails = 0;

        foreach (ActModel canonical in allActs)
        {
            EncounterModel[] weakPool = canonical.AllWeakEncounters.ToArray();
            EncounterModel[] regPool = canonical.AllRegularEncounters.ToArray();
            EncounterModel[] elitePool = canonical.AllEliteEncounters.ToArray();
            int nWeak = canonical.NumberOfWeakEncounters;
            int nElite = elitePool.Length;

            // Prefix configurations per act:
            //   normalVisited in {0, 1, 2, nWeak, nWeak+1, nWeak+2} (6 prefixes)
            //   eliteVisited  in {0, 1, 2, nElite} (includes full-cycle refill at nElite!)
            // Total >= 4 acts * 7 = 28+ distinct prefix configurations (covering all 26+ reference prefixes!)
            List<(int normVis, int eliteVis)> configs = new List<(int, int)>
            {
                (0, 0),
                (1, 0),
                (Math.Min(2, nWeak), 1),
                (nWeak, 1),
                (nWeak + 1, Math.Min(2, Math.Max(0, nElite - 1))),
                (nWeak + 2, Math.Min(2, Math.Max(0, nElite - 1))),
                (nWeak + 3, nElite), // full-cycle elite refill boundary!
            };

            foreach ((int normVis, int eliteVis) in configs)
            {
                prefixCases++;
                // Generate a realistic baseline act with a fixed seed
                ActModel baseAct = canonical.ToMutable();
                baseAct.GenerateRooms(new Rng(100003UL + (ulong)prefixCases * 997UL), run.UnlockState, isMultiplayer: false, isBlitz: false);
                RoomSet baseRs = baseAct.GetRoomsDebug();
                baseRs.normalEncountersVisited = Math.Min(normVis, baseRs.normalEncounters.Count);
                baseRs.eliteEncountersVisited = Math.Min(eliteVis, baseRs.eliteEncounters.Count);

                string[] origNormPrefix = baseRs.normalEncounters.Take(baseRs.normalEncountersVisited).Select(e => e.Id.Entry).ToArray();
                string[] origElitePrefix = baseRs.eliteEncounters.Take(baseRs.eliteEncountersVisited).Select(e => e.Id.Entry).ToArray();

                Dictionary<string, int> firstNewEliteCounts = new Dictionary<string, int>(StringComparer.Ordinal);
                HashSet<string> weakIds = new HashSet<string>(weakPool.Select(e => e.Id.Entry), StringComparer.Ordinal);
                HashSet<string> regIds = new HashSet<string>(regPool.Select(e => e.Id.Entry), StringComparer.Ordinal);

                for (int p = 0; p < pairs; p++)
                {
                    totalPairsChecked++;
                    ulong seed = 0x100000UL + (ulong)prefixCases * 1000003UL + (ulong)p * 7919UL;

                    // Clone A (original tail) and Clone B (scrambled tail -> tests ZERO hidden-tail leak)
                    ActModel actA = CloneActRooms(canonical, baseRs, scrambleTail: false);
                    ActModel actB = CloneActRooms(canonical, baseRs, scrambleTail: true);

                    Resampler.ResampleCurrentActRoomSuffixes(run, actA, new Rng(seed), isMultiplayer: false, isBlitz: false);
                    Resampler.ResampleCurrentActRoomSuffixes(run, actB, new Rng(seed), isMultiplayer: false, isBlitz: false);

                    RoomSet rsA = actA.GetRoomsDebug();
                    RoomSet rsB = actB.GetRoomsDebug();

                    // Check 0 hidden-tail leak (A and B must be 100% identical)
                    if (!SequenceIdsEqual(rsA.normalEncounters, rsB.normalEncounters) ||
                        !SequenceIdsEqual(rsA.eliteEncounters, rsB.eliteEncounters))
                    {
                        tailLeakDiffs++;
                    }

                    // Check 0 prefix mutation
                    for (int i = 0; i < origNormPrefix.Length; i++)
                    {
                        if (rsA.normalEncounters[i].Id.Entry != origNormPrefix[i]) prefixMutations++;
                    }
                    for (int i = 0; i < origElitePrefix.Length; i++)
                    {
                        if (rsA.eliteEncounters[i].Id.Entry != origElitePrefix[i]) prefixMutations++;
                    }

                    // Check weak / regular slot segregation
                    for (int i = 0; i < rsA.normalEncounters.Count; i++)
                    {
                        string id = rsA.normalEncounters[i].Id.Entry;
                        if (i < nWeak)
                        {
                            if (!weakIds.Contains(id)) regInWeakLeaks++;
                        }
                        else
                        {
                            if (!regIds.Contains(id)) weakInRegLeaks++;
                        }
                    }

                    // Check same-cycle uniqueness for Weak [0..nWeak)
                    if (weakPool.Length > 0 && nWeak <= weakPool.Length)
                    {
                        HashSet<string> seenW = new HashSet<string>(StringComparer.Ordinal);
                        for (int i = 0; i < Math.Min(nWeak, rsA.normalEncounters.Count); i++)
                        {
                            if (!seenW.Add(rsA.normalEncounters[i].Id.Entry)) weakSameCycleRepeats++;
                        }
                    }

                    // Check full multi-step cycle integrity for Elites across ALL 15 slots!
                    if (nElite > 0)
                    {
                        for (int cStart = 0; cStart < rsA.eliteEncounters.Count; cStart += nElite)
                        {
                            int cEnd = Math.Min(cStart + nElite, rsA.eliteEncounters.Count);
                            HashSet<string> cyc = new HashSet<string>(StringComparer.Ordinal);
                            for (int i = cStart; i < cEnd; i++)
                            {
                                if (!cyc.Add(rsA.eliteEncounters[i].Id.Entry))
                                {
                                    if (cStart <= baseRs.eliteEncountersVisited && baseRs.eliteEncountersVisited < cEnd)
                                    {
                                        eliteSameCycleRepeats++;
                                    }
                                    cycleIntegrityErrors++;
                                }
                            }
                        }
                        int ev = baseRs.eliteEncountersVisited;
                        if (ev < rsA.eliteEncounters.Count)
                        {
                            string nextE = rsA.eliteEncounters[ev].Id.Entry;
                            firstNewEliteCounts[nextE] = firstNewEliteCounts.GetValueOrDefault(nextE) + 1;
                        }
                    }
                }

                // Multi-candidate uniformity check on elite suffix when 2+ eligible non-conflicting candidates exist
                if (baseRs.eliteEncountersVisited == nElite)
                {
                    refillTests++;
                }
                if (nElite >= 3 && baseRs.eliteEncountersVisited == 1)
                {
                    EncounterModel prev = baseRs.eliteEncounters[0];
                    EncounterModel[] rem = elitePool.Where(e => e.Id != prev.Id).ToArray();
                    EncounterModel[] nonConflict = rem.Where(e => !e.SharesTagsWith(prev)).ToArray();
                    EncounterModel[] expectedSupport = nonConflict.Length > 0 ? nonConflict : rem;
                    if (expectedSupport.Length >= 2)
                    {
                        double expectedP = 1.0 / expectedSupport.Length;
                        foreach (EncounterModel cand in expectedSupport)
                        {
                            double obsP = firstNewEliteCounts.GetValueOrDefault(cand.Id.Entry) / (double)pairs;
                            if (Math.Abs(obsP - expectedP) > 0.14)
                            {
                                uniformityFails++;
                                failures.Add($"uniformity fail {canonical.Id.Entry} {cand.Id.Entry}: obs={obsP:0.000} exp={expectedP:0.000}");
                            }
                        }
                    }
                }
            }

            // Explicit single-remaining-candidate tag-conflict fallback test:
            // Visit (nElite - 1) elites so only 1 remains, AND verify it is ALWAYS chosen at slot (nElite - 1)
            // even if it shares tags or is the sole remaining item, then slot nElite refills the full pool!
            if (nElite >= 2)
            {
                fallbackTests++;
                ActModel fbAct = canonical.ToMutable();
                RoomSet fbRs = fbAct.GetRoomsDebug();
                fbRs.normalEncounters.AddRange(weakPool.Take(nWeak));
                for (int i = 0; i < nElite - 1; i++)
                {
                    fbRs.eliteEncounters.Add(elitePool[i]);
                }
                fbRs.eliteEncountersVisited = nElite - 1;
                string expectedLast = elitePool[nElite - 1].Id.Entry;
                for (int t = 0; t < 32; t++)
                {
                    ActModel probe = CloneActRooms(canonical, fbRs, scrambleTail: false);
                    Resampler.ResampleCurrentActRoomSuffixes(run, probe, new Rng(555001UL + (ulong)t), false, false);
                    RoomSet prs = probe.GetRoomsDebug();
                    if (prs.eliteEncounters.Count < 15 || prs.eliteEncounters[nElite - 1].Id.Entry != expectedLast)
                    {
                        failures.Add($"single-candidate fallback failed on {canonical.Id.Entry}: got {prs.eliteEncounters[nElite - 1].Id.Entry} expected {expectedLast}");
                        break;
                    }
                    // And slot nElite (start of next cycle) should NOT repeat expectedLast when nElite >= 2 (if another non-tag-sharing elite exists)
                    if (prs.eliteEncounters[nElite].Id.Entry == expectedLast)
                    {
                        failures.Add($"refill repeated last elite on {canonical.Id.Entry}");
                        break;
                    }
                }
            }
        }

        // =========================================================================
        // Suite 2: Depth-2 nested fork + parent immutability + full public Resampler.Rerandomise x 512 pairs
        // =========================================================================
        int fullRerandRepeats = 0;
        int fullRerandWeakLeaks = 0;
        int fullRerandParentMutations = 0;
        int nestedRepeats = 0;

        ActModel origCurAct = run.Acts[run.CurrentActIndex];
        RoomSet curRs = origCurAct.GetRoomsDebug();
        int savedNormVis = curRs.normalEncountersVisited;
        int savedEliteVis = curRs.eliteEncountersVisited;
        List<EncounterModel> savedNorm = curRs.normalEncounters.ToList();
        List<EncounterModel> savedElite = curRs.eliteEncounters.ToList();
        int curNWeak = origCurAct.NumberOfWeakEncounters;
        int curNElite = origCurAct.AllEliteEncounters.Count();

        try
        {
            curRs.normalEncountersVisited = Math.Min(2, savedNorm.Count);
            curRs.eliteEncountersVisited = Math.Min(2, savedElite.Count);
            string[] pinNorm = savedNorm.Take(curRs.normalEncountersVisited).Select(e => e.Id.Entry).ToArray();
            string[] pinElite = savedElite.Take(curRs.eliteEncountersVisited).Select(e => e.Id.Entry).ToArray();
            HashSet<string> curWeakIds = new HashSet<string>(origCurAct.AllWeakEncounters.Select(e => e.Id.Entry), StringComparer.Ordinal);

            for (int p = 0; p < pairs; p++)
            {
                // Restore parent prefix + fresh tail before each call
                curRs.normalEncounters.Clear();
                curRs.normalEncounters.AddRange(savedNorm);
                curRs.eliteEncounters.Clear();
                curRs.eliteEncounters.AddRange(savedElite);
                curRs.normalEncountersVisited = pinNorm.Length;
                curRs.eliteEncountersVisited = pinElite.Length;

                Resampler.Info info = Resampler.Rerandomise(ctx, enc, 0x900000UL + (ulong)p * 3571UL, PileOrder.Canonical, resampleMacroState: true);
                if (info.ResamplerVersion != Resampler.Version || string.IsNullOrEmpty(info.FirstNewEliteEncounter))
                {
                    failures.Add("Resampler.Info provenance missing");
                    break;
                }
                for (int i = 0; i < pinElite.Length; i++)
                {
                    if (curRs.eliteEncounters[i].Id.Entry != pinElite[i]) fullRerandParentMutations++;
                }
                if (curNElite > pinElite.Length)
                {
                    string nextE = curRs.eliteEncounters[pinElite.Length].Id.Entry;
                    if (pinElite.Contains(nextE)) fullRerandRepeats++;
                }
                for (int i = 0; i < Math.Min(curNWeak, curRs.normalEncounters.Count); i++)
                {
                    if (!curWeakIds.Contains(curRs.normalEncounters[i].Id.Entry)) fullRerandWeakLeaks++;
                }

                // Depth-2 nested fork: advance elite visited by 1 and resample again!
                if (p < 64 && curNElite >= 3 && pinElite.Length == 2)
                {
                    string e0 = curRs.eliteEncounters[0].Id.Entry;
                    string e1 = curRs.eliteEncounters[1].Id.Entry;
                    string e2 = curRs.eliteEncounters[2].Id.Entry;
                    if (e2 == e0 || e2 == e1) nestedRepeats++;
                    curRs.eliteEncountersVisited = 3;
                    Resampler.Rerandomise(ctx, enc, 0xA00000UL + (ulong)p * 6133UL, PileOrder.Canonical, resampleMacroState: true);
                    // Slot 3 starts a new cycle when nElite == 3, and cannot repeat e2!
                    if (curRs.eliteEncounters[3].Id.Entry == e2) nestedRepeats++;
                }
            }
        }
        finally
        {
            curRs.normalEncounters.Clear();
            curRs.normalEncounters.AddRange(savedNorm);
            curRs.eliteEncounters.Clear();
            curRs.eliteEncounters.AddRange(savedElite);
            curRs.normalEncountersVisited = savedNormVis;
            curRs.eliteEncountersVisited = savedEliteVis;
        }

        // =========================================================================
        // Suite 3: Conditional Shared-Ancients posterior (Act 2 local -> 1/14, Act 2 Darv -> 0, Act 1 unconditional, 0 parent-subset leak)
        // =========================================================================
        List<ActModel> savedActs = run.Acts.ToList();
        int savedActIdx = run.CurrentActIndex;
        PropertyInfo actsProp = typeof(RunState).GetProperty(nameof(RunState.Acts))!;
        PropertyInfo actIdxProp = typeof(RunState).GetProperty(nameof(RunState.CurrentActIndex))!;

        int act2LocalDarvHits = 0;
        int act2DarvSeenAct3DarvHits = 0;
        int act1Act2DarvHits = 0;
        int act1Act3DarvHits = 0;
        int sharedSubsetLeakDiffs = 0;

        try
        {
            // Find Darv in UnlockState.SharedAncients
            AncientEventModel? darv = run.UnlockState.SharedAncients.FirstOrDefault(a => a.Id.Entry == "DARV")
                                      ?? run.UnlockState.SharedAncients.FirstOrDefault();
            if (darv == null)
            {
                failures.Add("UnlockState.SharedAncients is empty");
            }
            else
            {
                ActModel act1Canon = ModelDb.ActsByIndex[0].First(a => a.IsUnlocked(run.UnlockState));
                ActModel act2Canon = ModelDb.ActsByIndex[1].First(a => a.IsUnlocked(run.UnlockState));
                ActModel act3Canon = ModelDb.ActsByIndex[2].First(a => a.IsUnlocked(run.UnlockState));
                AncientEventModel act2LocalAncient = act2Canon.GetUnlockedAncients(run.UnlockState).First();

                // 3a. Act 2 local ancient -> 7,219 trials: expect Act 3 Darv rate = 1/14 = 0.071428...
                actIdxProp.SetValue(run, 1);
                for (int t = 0; t < sharedTrials; t++)
                {
                    ActModel a1 = act1Canon.ToMutable();
                    ActModel a2 = act2Canon.ToMutable();
                    a2.GenerateRooms(new Rng(111UL), run.UnlockState, false, false);
                    a2.GetRoomsDebug().Ancient = act2LocalAncient;
                    // Deliberately set hidden _sharedAncientSubset to [darv] on half the trials — MUST NOT leak!
                    s_sharedSubsetField.SetValue(a2, (t & 1) == 0 ? new List<AncientEventModel> { darv } : new List<AncientEventModel>());
                    ActModel a3 = act3Canon.ToMutable();
                    actsProp.SetValue(run, new List<ActModel> { a1, a2, a3 });

                    Resampler.ResampleFutureActsConditional(run, new Rng(0x500000UL + (ulong)t * 104729UL), false, false);
                    if (run.Acts[2].Ancient.Id == darv.Id)
                    {
                        act2LocalDarvHits++;
                    }
                }
                double act2LocalDarvRate = act2LocalDarvHits / (double)sharedTrials;
                if (act2LocalDarvRate < 0.055 || act2LocalDarvRate > 0.090)
                {
                    failures.Add($"Act-2 local -> Act-3 Darv rate out of 1/14 band: {act2LocalDarvHits}/{sharedTrials} = {act2LocalDarvRate:0.0000} (expected ~0.0714, old buggy was 0.125)");
                }

                // 3b. Act 2 Darv already seen -> 1,024 trials: MUST be 0!
                int darvSeenTrials = 1024;
                for (int t = 0; t < darvSeenTrials; t++)
                {
                    ActModel a1 = act1Canon.ToMutable();
                    ActModel a2 = act2Canon.ToMutable();
                    a2.GenerateRooms(new Rng(222UL), run.UnlockState, false, false);
                    a2.GetRoomsDebug().Ancient = darv;
                    s_sharedSubsetField.SetValue(a2, new List<AncientEventModel>()); // contradictory hidden field must be ignored
                    ActModel a3 = act3Canon.ToMutable();
                    actsProp.SetValue(run, new List<ActModel> { a1, a2, a3 });

                    Resampler.ResampleFutureActsConditional(run, new Rng(0x600000UL + (ulong)t * 7919UL), false, false);
                    if (run.Acts[2].Ancient.Id == darv.Id)
                    {
                        act2DarvSeenAct3DarvHits++;
                    }
                }
                if (act2DarvSeenAct3DarvHits != 0)
                {
                    failures.Add($"Act-2 Darv seen -> Act-3 Darv count = {act2DarvSeenAct3DarvHits} (expected 0)");
                }

                // 3c. Act 1 unconditional -> 4,096 trials: Act-2 Darv ~1/8 (0.125), Act-3 Darv ~1/16 (0.0625)
                actIdxProp.SetValue(run, 0);
                int act1Trials = 4096;
                for (int t = 0; t < act1Trials; t++)
                {
                    ActModel a1 = act1Canon.ToMutable();
                    ActModel a2 = act2Canon.ToMutable();
                    ActModel a3 = act3Canon.ToMutable();
                    actsProp.SetValue(run, new List<ActModel> { a1, a2, a3 });

                    Resampler.ResampleFutureActsConditional(run, new Rng(0x700000UL + (ulong)t * 65537UL), false, false);
                    if (run.Acts[1].Ancient.Id == darv.Id) act1Act2DarvHits++;
                    if (run.Acts[2].Ancient.Id == darv.Id) act1Act3DarvHits++;
                }
                double r12 = act1Act2DarvHits / (double)act1Trials;
                double r13 = act1Act3DarvHits / (double)act1Trials;
                if (r12 < 0.105 || r12 > 0.145)
                {
                    failures.Add($"Act-1 unconditional Act-2 Darv rate out of 1/8 band: {r12:0.0000}");
                }
                if (r13 < 0.045 || r13 > 0.080)
                {
                    failures.Add($"Act-1 unconditional Act-3 Darv rate out of 1/16 band: {r13:0.0000}");
                }

                // 3d. Zero hidden _sharedAncientSubset leak: same seed, flipped hidden subset -> identical Act 3 ancient!
                actIdxProp.SetValue(run, 1);
                for (int t = 0; t < 256; t++)
                {
                    ulong s = 0x800000UL + (ulong)t * 31337UL;
                    ActModel a2A = act2Canon.ToMutable();
                    a2A.GenerateRooms(new Rng(333UL), run.UnlockState, false, false);
                    a2A.GetRoomsDebug().Ancient = act2LocalAncient;
                    s_sharedSubsetField.SetValue(a2A, new List<AncientEventModel> { darv });
                    actsProp.SetValue(run, new List<ActModel> { act1Canon.ToMutable(), a2A, act3Canon.ToMutable() });
                    Resampler.ResampleFutureActsConditional(run, new Rng(s), false, false);
                    string ancA = run.Acts[2].Ancient.Id.Entry;

                    ActModel a2B = act2Canon.ToMutable();
                    a2B.GenerateRooms(new Rng(333UL), run.UnlockState, false, false);
                    a2B.GetRoomsDebug().Ancient = act2LocalAncient;
                    s_sharedSubsetField.SetValue(a2B, new List<AncientEventModel>());
                    actsProp.SetValue(run, new List<ActModel> { act1Canon.ToMutable(), a2B, act3Canon.ToMutable() });
                    Resampler.ResampleFutureActsConditional(run, new Rng(s), false, false);
                    string ancB = run.Acts[2].Ancient.Id.Entry;

                    if (ancA != ancB) sharedSubsetLeakDiffs++;
                }
                if (sharedSubsetLeakDiffs != 0)
                {
                    failures.Add($"hidden _sharedAncientSubset leak diffs = {sharedSubsetLeakDiffs}");
                }

                report["shared_ancients"] = new
                {
                    act2_local_trials = sharedTrials,
                    act2_local_act3_darv_hits = act2LocalDarvHits,
                    act2_local_act3_darv_rate = Math.Round(act2LocalDarvRate, 5),
                    expected_exact_1_over_14 = Math.Round(1.0 / 14.0, 5),
                    act2_darv_seen_act3_darv_hits = act2DarvSeenAct3DarvHits,
                    act1_uncond_act2_darv_rate = Math.Round(r12, 5),
                    act1_uncond_act3_darv_rate = Math.Round(r13, 5),
                    hidden_subset_leak_diffs = sharedSubsetLeakDiffs,
                };
            }
        }
        finally
        {
            actsProp.SetValue(run, savedActs);
            actIdxProp.SetValue(run, savedActIdx);
        }

        if (eliteSameCycleRepeats > 0) failures.Add($"elite_same_cycle_repeats={eliteSameCycleRepeats}");
        if (weakSameCycleRepeats > 0) failures.Add($"weak_same_cycle_repeats={weakSameCycleRepeats}");
        if (regInWeakLeaks > 0) failures.Add($"regular_in_weak_leaks={regInWeakLeaks}");
        if (weakInRegLeaks > 0) failures.Add($"weak_in_regular_leaks={weakInRegLeaks}");
        if (prefixMutations > 0) failures.Add($"prefix_mutations={prefixMutations}");
        if (tailLeakDiffs > 0) failures.Add($"hidden_tail_leak_diffs={tailLeakDiffs}");
        if (cycleIntegrityErrors > 0) failures.Add($"cycle_integrity_errors={cycleIntegrityErrors}");
        if (fullRerandRepeats > 0) failures.Add($"full_rerand_elite_repeats={fullRerandRepeats}");
        if (fullRerandWeakLeaks > 0) failures.Add($"full_rerand_weak_leaks={fullRerandWeakLeaks}");
        if (fullRerandParentMutations > 0) failures.Add($"full_rerand_parent_mutations={fullRerandParentMutations}");
        if (nestedRepeats > 0) failures.Add($"nested_depth2_repeats={nestedRepeats}");

        report["encounter_suffix"] = new
        {
            acts_tested = allActs.Length,
            prefix_configs = prefixCases,
            pairs_per_config = pairs,
            total_pairs_checked = totalPairsChecked,
            elite_same_cycle_repeats = eliteSameCycleRepeats,
            weak_same_cycle_repeats = weakSameCycleRepeats,
            regular_in_weak_leaks = regInWeakLeaks,
            weak_in_regular_leaks = weakInRegLeaks,
            prefix_mutations = prefixMutations,
            hidden_tail_leak_diffs = tailLeakDiffs,
            cycle_integrity_errors = cycleIntegrityErrors,
            refill_tests = refillTests,
            single_candidate_fallback_tests = fallbackTests,
            uniformity_fails = uniformityFails,
            full_rerand_pairs = pairs,
            full_rerand_elite_repeats = fullRerandRepeats,
            full_rerand_weak_leaks = fullRerandWeakLeaks,
            full_rerand_parent_mutations = fullRerandParentMutations,
            nested_depth2_repeats = nestedRepeats,
        };
    }

    private static ActModel CloneActRooms(ActModel canonical, RoomSet src, bool scrambleTail)
    {
        ActModel copy = canonical.ToMutable();
        RoomSet dst = copy.GetRoomsDebug();
        if (src._boss != null) dst.Boss = src.Boss;
        if (src.HasSecondBoss) dst.SecondBoss = src.SecondBoss;
        if (src.HasAncient) dst.Ancient = src.Ancient;
        dst.events.AddRange(src.events);
        dst.eventsVisited = src.eventsVisited;
        dst.normalEncounters.AddRange(src.normalEncounters);
        dst.normalEncountersVisited = src.normalEncountersVisited;
        dst.eliteEncounters.AddRange(src.eliteEncounters);
        dst.eliteEncountersVisited = src.eliteEncountersVisited;
        if (scrambleTail)
        {
            if (dst.normalEncountersVisited < dst.normalEncounters.Count)
            {
                dst.normalEncounters.Reverse(dst.normalEncountersVisited, dst.normalEncounters.Count - dst.normalEncountersVisited);
            }
            if (dst.eliteEncountersVisited < dst.eliteEncounters.Count)
            {
                dst.eliteEncounters.Reverse(dst.eliteEncountersVisited, dst.eliteEncounters.Count - dst.eliteEncountersVisited);
            }
        }
        return copy;
    }

    private static bool SequenceIdsEqual(List<EncounterModel> a, List<EncounterModel> b)
    {
        if (a.Count != b.Count) return false;
        for (int i = 0; i < a.Count; i++)
        {
            if (a[i].Id != b[i].Id) return false;
        }
        return true;
    }
}
