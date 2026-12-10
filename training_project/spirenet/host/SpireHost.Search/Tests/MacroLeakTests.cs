using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text.Json;
using MegaCrit.Sts2.Core.Entities.Ascension;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Entities.Rngs;
using MegaCrit.Sts2.Core.Extensions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Random;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Tests;
using SpireHost.Sim;

namespace SpireHost.Search.Tests;

/// <summary>
/// Non-combat Macro Fork Fair-Play &amp; Leak Verification Suite (--search-fork-test --mode macro-leak | macro-fork-leak).
///
/// Proves across real STS2 runs (crossing rooms AND Act transitions):
///   1. SameFrame == true after Resampler.Rerandomise(..., resampleMacroState: true) at every non-combat decision;
///   2. leakA == leakB (100% bit-identical RunSignature, DeepSignature, FrameHash, and choices across the entire
///      remaining Act + Act transition) where leakA destructively scrambles ALL 6 non-combat hidden state vectors
///      (RunRngSet/PlayerRngSet streams + AbstractOdds._rng, RunRngSet.Seed/PlayerRngSet.Seed, RelicGrabBags,
///      unvisited current-Act RoomSet suffixes, future Acts, and active EventRoom.LocalMutableEvent.Rng) BEFORE
///      resampling with seed 3003, while leakB resamples the untouched truth with the same seed 3003;
///   3. rerand2 (seed 7007) genuinely diverges from leakB and from truth;
///   4. SearchExtension.CanForkAt refuses DecisionKind.Reward, Crystal, Treasure, and Event even with FlagGame,
///      refuses DecisionKind.CardReward whenever another unopened CardReward (e.g. PrayerWheel / WhiteStar) remains
///      in the active RewardsSet (allowing CardReward once no other unopened CardReward remains), refuses non-combat
///      screens without FlagGame, and allows safe non-combat screens with FlagGame.
///
/// --mode macro-leak runs on BOTH Windows and Linux (deterministic episode replay to the exact target decision);
/// --mode macro-fork-leak runs on Linux using real OS fork() children.
/// </summary>
public static class MacroLeakTests
{
    private sealed class Rec
    {
        public int Act;
        public int Floor;
        public int Kind;
        public int NActions;
        public int Chosen;
        public bool Auto;
        public ulong RunSig;
        public ulong Deep;
        public ulong Frame;
    }

    private sealed class RunTrace
    {
        public string Role = "";
        public bool ReachedFork;
        public string ForkKind = "";
        public int ForkAct;
        public int ForkFloor;
        public bool FrameEqualAfterRerand;
        public bool CrossedActBoundary;
        public int EndAct;
        public int EndFloor;
        public string? StrictViolation;
        public long GameErrors;
        public int RefusalChecksPassed;
        public int RefusalChecksFailed;
        public List<Rec> Recs = new List<Rec>();
    }

    public static int Run(HostSession session, Args a, bool useOsFork)
    {
        if (useOsFork)
        {
            string? err = ForkPrimitive.RuntimeError();
            if (err != null)
            {
                Console.Error.WriteLine("macro-fork-leak: " + err);
                return 3;
            }
            SearchCommands.RegisterGameWarmUps();
            ForkPrimitive.InitRoot();
        }

        int runs = a.GetInt("runs", 4);
        int firstRun = a.GetInt("first-run", 0);
        int ascension = a.GetInt("ascension", 10);
        int horizonDecisions = a.GetInt("horizon-decisions", 260);
        string seedBase = a.Get("seed-base", "MACROLEAK");
        string[] targetKinds = a.Get("kinds", "Map,CardReward,Shop,Rest").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        string[] lineups = a.Get("lineups", "SILENT").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        EpisodeOptions options = DriverCommands.EpisodeOptionsFrom(a);
        if (options.DebugForcedHp == 0)
        {
            options.DebugForcedHp = 9999; // ensure runs reliably survive fights and cross Act 1 -> Act 2!
        }

        ObsEncoder enc = ObsRuntime.NewEncoder(ObsModule.Current);
        List<object> results = new List<object>();
        int totalPassed = 0;
        int totalFailed = 0;
        int actTransitionsVerified = 0;
        int refusalPassedTotal = 0;
        int refusalFailedTotal = 0;
        Stopwatch wall = Stopwatch.StartNew();

        for (int i = firstRun; i < firstRun + runs; i++)
        {
            string seed = HostSession.SeedFromLabel(seedBase + ":" + i);
            string lineup = lineups[i % lineups.Length];
            string targetKind = targetKinds[i % targetKinds.Length];
            int minFloor = targetKind.Equals("Map", StringComparison.OrdinalIgnoreCase) ? 3 : 1;
            ulong prePolicySeed = 10001UL + (ulong)i * 97UL;
            ulong postPolicySeed = 424242UL + (ulong)i * 131UL;

            EpisodeSpec spec = new EpisodeSpec
            {
                Seed = seed,
                Characters = lineup.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
                Ascension = ascension,
            };

            RunTrace leakB, leakA, rerand2;
            if (useOsFork)
            {
                (leakB, leakA, rerand2) = RunOneOsFork(session, enc, spec, options, targetKind, minFloor, prePolicySeed, postPolicySeed, horizonDecisions);
            }
            else
            {
                leakB = RunOneReplay(session, enc, spec, options, "leakB", targetKind, minFloor, prePolicySeed, postPolicySeed, horizonDecisions);
                leakA = RunOneReplay(session, enc, spec, options, "leakA", targetKind, minFloor, prePolicySeed, postPolicySeed, horizonDecisions);
                rerand2 = RunOneReplay(session, enc, spec, options, "rerand2", targetKind, minFloor, prePolicySeed, postPolicySeed, horizonDecisions);
            }

            (bool abSame, int abFirstDiff, string abDiffWhat) = Compare(leakA.Recs, leakB.Recs);
            (bool r2Same, int r2FirstDiff, _) = Compare(rerand2.Recs, leakB.Recs);

            bool ok = leakB.ReachedFork
                && leakA.ReachedFork
                && rerand2.ReachedFork
                && leakB.FrameEqualAfterRerand
                && leakA.FrameEqualAfterRerand
                && rerand2.FrameEqualAfterRerand
                && abSame
                && !r2Same
                && leakB.Recs.Count >= 20
                && leakB.StrictViolation == null
                && leakA.StrictViolation == null
                && rerand2.StrictViolation == null
                && leakB.RefusalChecksFailed == 0
                && leakA.RefusalChecksFailed == 0;

            if (ok) totalPassed++;
            else totalFailed++;
            if (leakB.CrossedActBoundary && leakA.CrossedActBoundary) actTransitionsVerified++;
            refusalPassedTotal += leakB.RefusalChecksPassed;
            refusalFailedTotal += leakB.RefusalChecksFailed + leakA.RefusalChecksFailed;

            results.Add(new
            {
                run = i,
                seed,
                lineup,
                target_kind = targetKind,
                ok,
                fork_kind = leakB.ForkKind,
                fork_act = leakB.ForkAct,
                fork_floor = leakB.ForkFloor,
                end_act = leakB.EndAct,
                end_floor = leakB.EndFloor,
                crossed_act_boundary = leakB.CrossedActBoundary && leakA.CrossedActBoundary,
                same_frame_leakB = leakB.FrameEqualAfterRerand,
                same_frame_leakA = leakA.FrameEqualAfterRerand,
                same_frame_rerand2 = rerand2.FrameEqualAfterRerand,
                records = leakB.Recs.Count,
                leakA_vs_leakB_identical = abSame,
                leakA_vs_leakB_first_diff = abFirstDiff,
                leakA_vs_leakB_diff_what = abDiffWhat,
                rerand2_diverged = !r2Same,
                rerand2_first_diff = r2FirstDiff,
                refusal_checks_passed = leakB.RefusalChecksPassed,
                refusal_checks_failed = leakB.RefusalChecksFailed + leakA.RefusalChecksFailed,
                strict_violation_leakB = leakB.StrictViolation,
                strict_violation_leakA = leakA.StrictViolation,
            });
            Console.Error.WriteLine(
                $"[macro-leak] run {i} ({targetKind} @ act {leakB.ForkAct} f{leakB.ForkFloor} -> act {leakB.EndAct} f{leakB.EndFloor}): " +
                $"ok={ok} sameFrame={leakB.FrameEqualAfterRerand && leakA.FrameEqualAfterRerand} " +
                $"leakA==leakB:{abSame} (recs={leakB.Recs.Count}) rerand2_div:{!r2Same} crossedAct={leakB.CrossedActBoundary}");
        }

        var cardRewardSiblingGate = RunCardRewardSiblingGateRegression(session);
        Console.Error.WriteLine(
            $"[macro-leak] prayer-wheel card-reward gate: ok={cardRewardSiblingGate.Ok} " +
            $"pw_rewards={cardRewardSiblingGate.PrayerWheelCardRewards} " +
            $"pw_1st_can={cardRewardSiblingGate.FirstCardRewardCanFork}({cardRewardSiblingGate.FirstCardRewardReason ?? "ok"}) " +
            $"pw_2nd_can={cardRewardSiblingGate.SecondCardRewardCanFork}({cardRewardSiblingGate.SecondCardRewardReason ?? "ok"}) " +
            $"single_can={cardRewardSiblingGate.SingleCardRewardCanFork}({cardRewardSiblingGate.SingleCardRewardReason ?? "ok"}) " +
            $"no_ctx_refused={cardRewardSiblingGate.NoContextRefused}({cardRewardSiblingGate.NoContextReason ?? "ok"})");

        bool allOk = totalFailed == 0 && totalPassed == runs && refusalFailedTotal == 0 && cardRewardSiblingGate.Ok;
        HostJson.Emit(new
        {
            kind = useOsFork ? "macro-fork-leak-test" : "macro-leak-test",
            ok = allOk,
            use_os_fork = useOsFork,
            runs,
            passed = totalPassed,
            failed = totalFailed,
            act_transitions_verified = actTransitionsVerified,
            refusal_checks_passed = refusalPassedTotal,
            refusal_checks_failed = refusalFailedTotal,
            card_reward_sibling_gate = cardRewardSiblingGate,
            seconds = Math.Round(wall.Elapsed.TotalSeconds, 2),
            episodes = results,
        }, a.Get("out"));
        return allOk ? 0 : 4;
    }

    private static RunTrace RunOneReplay(
        HostSession session,
        ObsEncoder enc,
        EpisodeSpec spec,
        EpisodeOptions options,
        string role,
        string targetKind,
        int minFloor,
        ulong preSeed,
        ulong postSeed,
        int horizonDecisions)
    {
        RunTrace tr = new RunTrace { Role = role };
        StrictCounters strictAtFork = default;
        IPolicy pol = new RandomLegalPolicy(preSeed);
        bool triggered = false;
        int recordedAfter = 0;

        ReplayPolicy policy = new ReplayPolicy(d =>
        {
            RunContext ctx = d.Episode;
            CheckRefusalGates(d, tr);
            if (!triggered && MatchesNonCombatTarget(d, targetKind, minFloor))
            {
                triggered = true;
                tr.ReachedFork = true;
                tr.ForkKind = d.Kind.ToString();
                tr.ForkAct = ctx.Run.CurrentActIndex;
                tr.ForkFloor = ctx.Run.TotalFloor;
                strictAtFork = session.ReadStrict();

                byte[] before = EncodeFrame(enc, d);
                if (role == "leakA")
                {
                    ScrambleAllHiddenMacroState(ctx);
                }
                ulong resampleSeed = role == "rerand2" ? 7007UL : 3003UL;
                Resampler.Rerandomise(ctx, enc, resampleSeed, PileOrder.Canonical, resampleMacroState: true);
                byte[] after = EncodeFrame(enc, d);
                tr.FrameEqualAfterRerand = SearchExtension.SameFrame(before, after);
                pol = new RandomLegalPolicy(postSeed);
            }
            return pol.Decide(d);
        });

        ReplayObserver obs = new ReplayObserver((ctx, d, chosen, auto) =>
        {
            if (!triggered)
            {
                return;
            }
            tr.Recs.Add(MakeRec(enc, ctx, d, chosen, auto));
            tr.EndAct = ctx.Run.CurrentActIndex;
            tr.EndFloor = ctx.Run.TotalFloor;
            if (ctx.Run.CurrentActIndex > tr.ForkAct)
            {
                tr.CrossedActBoundary = true;
            }
            recordedAfter++;
            if (recordedAfter >= horizonDecisions)
            {
                throw new PolicyStopException("macro-leak horizon reached");
            }
        });

        session.RunEpisode(spec, policy, options, obs);
        if (triggered)
        {
            StrictCounters delta = session.ReadStrict() - strictAtFork;
            tr.StrictViolation = delta.FirstViolation();
            tr.GameErrors = delta.GameErrorsLogged;
        }
        return tr;
    }

    private static (RunTrace leakB, RunTrace leakA, RunTrace rerand2) RunOneOsFork(
        HostSession session,
        ObsEncoder enc,
        EpisodeSpec spec,
        EpisodeOptions options,
        string targetKind,
        int minFloor,
        ulong preSeed,
        ulong postSeed,
        int horizonDecisions)
    {
        // Linux OS-fork path: parent reaches target non-combat decision, forks 3 real child processes
        // (leakB, leakA, rerand2) via ForkPrimitive.Fork, collects JSON traces over pipes, and stops!
        RunTrace? resB = null, resA = null, resR2 = null;
        int parentRefPass = 0, parentRefFail = 0;
        IPolicy pol = new RandomLegalPolicy(preSeed);
        bool isChild = false;
        int writeFd = -1;
        RunTrace? childTrace = null;
        StrictCounters childStrict0 = default;
        int childRecs = 0;

        void FinishChildAndExit()
        {
            StrictCounters delta = session.ReadStrict() - childStrict0;
            childTrace!.StrictViolation = delta.FirstViolation();
            childTrace.GameErrors = delta.GameErrorsLogged;
            byte[] payload = JsonSerializer.SerializeToUtf8Bytes(new
            {
                role = childTrace.Role,
                reached = childTrace.ReachedFork,
                fork_kind = childTrace.ForkKind,
                fork_act = childTrace.ForkAct,
                fork_floor = childTrace.ForkFloor,
                frame_eq = childTrace.FrameEqualAfterRerand,
                crossed = childTrace.CrossedActBoundary,
                end_act = childTrace.EndAct,
                end_floor = childTrace.EndFloor,
                strict = childTrace.StrictViolation,
                errs = childTrace.GameErrors,
                recs = childTrace.Recs.Select(x => new object[] { x.Act, x.Floor, x.Kind, x.NActions, x.Chosen, x.Auto, x.RunSig.ToString(), x.Deep.ToString(), x.Frame.ToString() }).ToList(),
            });
            Libc.WriteAll(writeFd, payload);
            Libc.close(writeFd);
            Libc._exit(0);
        }

        ReplayPolicy policy = new ReplayPolicy(d =>
        {
            RunContext ctx = d.Episode;
            if (!isChild)
            {
                RunTrace tmp = new RunTrace();
                CheckRefusalGates(d, tmp);
                parentRefPass += tmp.RefusalChecksPassed;
                parentRefFail += tmp.RefusalChecksFailed;
                if (MatchesNonCombatTarget(d, targetKind, minFloor))
                {
                    byte[] before = EncodeFrame(enc, d);
                    string[] roles = { "leakB", "leakA", "rerand2" };
                    List<(string role, int pid, int fd)> kids = new List<(string, int, int)>();
                    foreach (string role in roles)
                    {
                        int[] fds = new int[2];
                        if (Libc.pipe(fds) != 0)
                        {
                            throw new InvalidOperationException("pipe failed: " + Libc.Errno);
                        }
                        int pid = ForkPrimitive.Fork(fds[1]);
                        if (pid == 0)
                        {
                            isChild = true;
                            writeFd = fds[1];
                            childStrict0 = session.ReadStrict();
                            childTrace = new RunTrace
                            {
                                Role = role,
                                ReachedFork = true,
                                ForkKind = d.Kind.ToString(),
                                ForkAct = ctx.Run.CurrentActIndex,
                                ForkFloor = ctx.Run.TotalFloor,
                            };
                            if (role == "leakA")
                            {
                                ScrambleAllHiddenMacroState(ctx);
                            }
                            ulong rSeed = role == "rerand2" ? 7007UL : 3003UL;
                            Resampler.Rerandomise(ctx, enc, rSeed, PileOrder.Canonical, resampleMacroState: true);
                            childTrace.FrameEqualAfterRerand = SearchExtension.SameFrame(before, EncodeFrame(enc, d));
                            pol = new RandomLegalPolicy(postSeed);
                            return pol.Decide(d);
                        }
                        Libc.close(fds[1]);
                        kids.Add((role, pid, fds[0]));
                    }

                    foreach ((string role, int pid, int fd) in kids)
                    {
                        RunTrace parsed = ReadChildTrace(fd, pid);
                        parsed.RefusalChecksPassed = parentRefPass;
                        parsed.RefusalChecksFailed = parentRefFail;
                        if (role == "leakB") resB = parsed;
                        else if (role == "leakA") resA = parsed;
                        else resR2 = parsed;
                    }
                    throw new PolicyStopException("macro-fork-leak parent collected all children");
                }
            }
            return pol.Decide(d);
        });

        ReplayObserver obs = new ReplayObserver((ctx, d, chosen, auto) =>
        {
            if (!isChild || childTrace == null)
            {
                return;
            }
            childTrace.Recs.Add(MakeRec(enc, ctx, d, chosen, auto));
            childTrace.EndAct = ctx.Run.CurrentActIndex;
            childTrace.EndFloor = ctx.Run.TotalFloor;
            if (ctx.Run.CurrentActIndex > childTrace.ForkAct)
            {
                childTrace.CrossedActBoundary = true;
            }
            childRecs++;
            if (childRecs >= horizonDecisions)
            {
                FinishChildAndExit();
            }
        });

        session.RunEpisode(spec, policy, options, obs);
        if (isChild)
        {
            FinishChildAndExit();
        }
        return (
            resB ?? new RunTrace { Role = "leakB", RefusalChecksPassed = parentRefPass, RefusalChecksFailed = parentRefFail },
            resA ?? new RunTrace { Role = "leakA", RefusalChecksPassed = parentRefPass, RefusalChecksFailed = parentRefFail },
            resR2 ?? new RunTrace { Role = "rerand2", RefusalChecksPassed = parentRefPass, RefusalChecksFailed = parentRefFail }
        );
    }

    private static unsafe RunTrace ReadChildTrace(int fd, int pid)
    {
        using System.IO.MemoryStream ms = new System.IO.MemoryStream();
        byte[] buf = new byte[1 << 16];
        while (true)
        {
            nint n;
            fixed (byte* p = buf)
            {
                n = Libc.read(fd, p, buf.Length);
            }
            if (n < 0 && Libc.Errno == Libc.EINTR) continue;
            if (n <= 0) break;
            ms.Write(buf, 0, (int)n);
        }
        int status;
        while (Libc.waitpid(pid, out status, 0) < 0 && Libc.Errno == Libc.EINTR) { }
        Libc.close(fd);
        using JsonDocument doc = JsonDocument.Parse(ms.ToArray());
        JsonElement root = doc.RootElement;
        RunTrace tr = new RunTrace
        {
            Role = root.GetProperty("role").GetString() ?? "",
            ReachedFork = root.GetProperty("reached").GetBoolean(),
            ForkKind = root.GetProperty("fork_kind").GetString() ?? "",
            ForkAct = root.GetProperty("fork_act").GetInt32(),
            ForkFloor = root.GetProperty("fork_floor").GetInt32(),
            FrameEqualAfterRerand = root.GetProperty("frame_eq").GetBoolean(),
            CrossedActBoundary = root.GetProperty("crossed").GetBoolean(),
            EndAct = root.GetProperty("end_act").GetInt32(),
            EndFloor = root.GetProperty("end_floor").GetInt32(),
            StrictViolation = root.GetProperty("strict").ValueKind == JsonValueKind.Null ? null : root.GetProperty("strict").GetString(),
            GameErrors = root.GetProperty("errs").GetInt64(),
        };
        foreach (JsonElement x in root.GetProperty("recs").EnumerateArray())
        {
            tr.Recs.Add(new Rec
            {
                Act = x[0].GetInt32(),
                Floor = x[1].GetInt32(),
                Kind = x[2].GetInt32(),
                NActions = x[3].GetInt32(),
                Chosen = x[4].GetInt32(),
                Auto = x[5].GetBoolean(),
                RunSig = ulong.Parse(x[6].GetString()!),
                Deep = ulong.Parse(x[7].GetString()!),
                Frame = ulong.Parse(x[8].GetString()!),
            });
        }
        return tr;
    }

    private static bool MatchesNonCombatTarget(Decision d, string targetKind, int minFloor)
    {
        RunContext ctx = d.Episode;
        if (ctx.CombatManager.IsInProgress)
        {
            return false;
        }
        if (ctx.Run.TotalFloor < minFloor)
        {
            return false;
        }
        if (!SearchExtension.CanForkAt(d, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _))
        {
            return false;
        }
        if (targetKind.Equals("any", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        return d.Kind.ToString().Equals(targetKind, StringComparison.OrdinalIgnoreCase);
    }

    private static bool HasAnyUnopenedCardReward(RunContext ctx)
    {
        var states = ctx.RunManager?.RewardsSetSynchronizer?._rewardStates;
        if (states == null)
        {
            return true;
        }
        for (int s = 0; s < states.Count; s++)
        {
            var stack = states[s].rewardsStack;
            if (stack == null)
            {
                return true;
            }
            for (int i = 0; i < stack.Count; i++)
            {
                RewardsSet? set = stack[i].set;
                if (set == null || set.Rewards == null)
                {
                    return true;
                }
                for (int j = 0; j < set.Rewards.Count; j++)
                {
                    Reward r = set.Rewards[j];
                    if (!r.SuccessfullySelected && (r is CardReward || r is LinkedRewardSet))
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    private static void CheckRefusalGates(Decision d, RunTrace tr)
    {
        RunContext ctx = d.Episode;
        bool inCombat = ctx.Run.CurrentRoom is CombatRoom && ctx.CombatManager.IsInProgress;
        if (inCombat)
        {
            return;
        }
        // 1. Outside combat WITHOUT FlagGame MUST always be refused
        bool okNoGame = !SearchExtension.CanForkAt(d, SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        if (okNoGame) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 2. Reward, Crystal, Treasure & Event MUST be refused even WITH FlagGame;
        //    CardReward is allowed WITH FlagGame iff no other unopened CardReward/LinkedRewardSet remains;
        //    CardSelect/Bundle/Confirm are refused if an active reward screen behind them has an unopened CardReward;
        //    other non-combat screens are allowed WITH FlagGame.
        bool canGame = SearchExtension.CanForkAt(d, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        bool expected;
        if (d.Kind is DecisionKind.Reward or DecisionKind.Crystal or DecisionKind.Treasure or DecisionKind.Event)
        {
            expected = false;
        }
        else if (d.Kind == DecisionKind.CardReward)
        {
            expected = SearchExtension.IsCardRewardForkSafe(d, out _);
        }
        else if (d.Kind is DecisionKind.CardSelect or DecisionKind.Bundle or DecisionKind.Confirm)
        {
            int seat = d.ActingSeat >= 0 ? d.ActingSeat : 0;
            expected = !(ctx.PendingCount > 0 && !ctx.IsMapOpen(seat) && HasAnyUnopenedCardReward(ctx));
        }
        else
        {
            expected = true;
        }
        if (canGame == expected) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 3. Explicit Crystal refusal check using a synthetic Decision(DecisionKind.Crystal, null)
        Decision synthCrystal = new Decision(DecisionKind.Crystal, null) { Episode = ctx };
        bool okCrystal = !SearchExtension.CanForkAt(synthCrystal, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        if (okCrystal) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 4. Explicit Reward refusal check using a synthetic Decision(DecisionKind.Reward, null)
        Decision synthReward = new Decision(DecisionKind.Reward, null) { Episode = ctx };
        bool okReward = !SearchExtension.CanForkAt(synthReward, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        if (okReward) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 5. Explicit Treasure refusal check using a synthetic Decision(DecisionKind.Treasure, null)
        Decision synthTreasure = new Decision(DecisionKind.Treasure, null) { Episode = ctx };
        bool okTreasure = !SearchExtension.CanForkAt(synthTreasure, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        if (okTreasure) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 6. Explicit Event refusal check using a synthetic Decision(DecisionKind.Event, null)
        Decision synthEvent = new Decision(DecisionKind.Event, null) { Episode = ctx };
        bool okEvent = !SearchExtension.CanForkAt(synthEvent, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _);
        if (okEvent) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;

        // 7. Explicit synthetic CardReward without CardRewardContext MUST fail closed
        Decision synthCardReward = new Decision(DecisionKind.CardReward, null) { Episode = ctx };
        bool okCardRewardNoCtx = !SearchExtension.CanForkAt(synthCardReward, SearchWire.FlagGame | SearchWire.FlagDieWithParent, isChild: false, isGameChild: false, forkRoom: null, out _, out string? noCtxWhy)
            && noCtxWhy == "card_reward_missing_context";
        if (okCardRewardNoCtx) tr.RefusalChecksPassed++; else tr.RefusalChecksFailed++;
    }

    private sealed class CardRewardSiblingGateReport
    {
        public bool Ok { get; set; }
        public int PrayerWheelCardRewards { get; set; }
        public int PrayerWheelOpenedCount { get; set; }
        public bool RewardScreenRefused { get; set; }
        public bool FirstCardRewardCanFork { get; set; }
        public string? FirstCardRewardReason { get; set; }
        public bool SecondCardRewardCanFork { get; set; }
        public string? SecondCardRewardReason { get; set; }
        public bool NoContextRefused { get; set; }
        public string? NoContextReason { get; set; }
        public int SingleCaseCardRewards { get; set; }
        public int SingleOpenedCount { get; set; }
        public bool SingleCardRewardCanFork { get; set; }
        public string? SingleCardRewardReason { get; set; }
        public string? Error { get; set; }
    }

    /// <summary>
    /// Dedicated regression test for Audit E P1-1:
    /// Exercises a real CombatRoom with PrayerWheel (2 pre-rolled CardRewards in the same RewardsSet)
    /// and a control CombatRoom with a single CardReward:
    ///   1. CanForkAt REFUSES forking on the first CardReward while the second CardReward is still unopened
    ///      (reason == "card_reward_unopened_sibling");
    ///   2. CanForkAt ALLOWS forking on the second CardReward after the first has been completed
    ///      (no other unopened CardReward remains);
    ///   3. CanForkAt ALLOWS forking in the single-CardReward control room;
    ///   4. CanForkAt fails closed on a CardReward missing CardRewardContext.
    /// </summary>
    private static CardRewardSiblingGateReport RunCardRewardSiblingGateRegression(HostSession session)
    {
        CardRewardSiblingGateReport rep = new CardRewardSiblingGateReport();
        const int GameFlags = SearchWire.FlagGame | SearchWire.FlagDieWithParent;

        (int initialCards, List<(bool can, string? reason)> opened, bool rewardRefused, bool noCtxRefused, string? noCtxReason, string? err) RunCase(bool withPrayerWheel)
        {
            int initCards = -1;
            List<(bool can, string? reason)> checks = new List<(bool, string?)>();
            bool rewRef = false;
            bool ncRef = false;
            string? ncReason = null;

            EpisodeSpec spec = new EpisodeSpec
            {
                Seed = HostSession.SeedFromLabel(withPrayerWheel ? "MACROLEAK_PW_GATE" : "MACROLEAK_SINGLE_GATE"),
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = withPrayerWheel ? "prayer-wheel-card-reward-gate" : "single-card-reward-gate",
                    Setup = async ctx =>
                    {
                        if (withPrayerWheel)
                        {
                            await ScenarioTools.GiveRelic(ctx, "PRAYER_WHEEL");
                        }
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", 999, ctx.LocalPlayer.Creature);
                    },
                },
            };

            ReplayPolicy policy = new ReplayPolicy(d =>
            {
                if (d.Kind == DecisionKind.Combat)
                {
                    int atk = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard && a.Target.Kind == RefKind.Creature);
                    if (atk >= 0) return atk;
                    int play = d.Actions.FindIndex(a => a.Verb == Verb.PlayCard);
                    if (play >= 0) return play;
                    int end = d.Actions.FindIndex(a => a.Verb == Verb.EndTurn);
                    return end >= 0 ? end : 0;
                }
                if (d.Kind == DecisionKind.Reward)
                {
                    if (initCards < 0 && d.Context is RewardContext rc && rc.Set != null)
                    {
                        initCards = rc.Set.Rewards.Count(r => r is CardReward && !r.SuccessfullySelected);
                        rewRef = !SearchExtension.CanForkAt(d, GameFlags, isChild: false, isGameChild: false, forkRoom: null, out _);
                    }
                    int crIdx = d.Actions.FindIndex(a => a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.Reward && a.Source.Reward is CardReward);
                    if (crIdx >= 0)
                    {
                        return crIdx;
                    }
                    throw new PolicyStopException("card-reward-gate-case-complete");
                }
                if (d.Kind == DecisionKind.CardReward)
                {
                    bool can = SearchExtension.CanForkAt(d, GameFlags, isChild: false, isGameChild: false, forkRoom: null, out _, out string? why);
                    checks.Add((can, why));
                    if (withPrayerWheel && checks.Count == 1)
                    {
                        Decision synthNoCtx = new Decision(DecisionKind.CardReward, null) { Episode = d.Episode };
                        ncRef = !SearchExtension.CanForkAt(synthNoCtx, GameFlags, isChild: false, isGameChild: false, forkRoom: null, out _, out ncReason);
                    }
                    int pick = d.Actions.FindIndex(a => a.Verb == Verb.PickOfferCard);
                    return pick >= 0 ? pick : 0;
                }
                return 0;
            });

            EpisodeOptions opt = new EpisodeOptions
            {
                AutoSingle = false,
                DebugForcedHp = 9999,
                MaxPolicyDecisions = 200,
                MaxCombatTurns = 20,
            };
            EpisodeResult res = session.RunEpisode(spec, policy, opt);
            string? err = res.Abort != null ? $"{res.Abort.Signature}: {res.Abort.Message}" : null;
            return (initCards, checks, rewRef, ncRef, ncReason, err);
        }

        var pw = RunCase(withPrayerWheel: true);
        var single = RunCase(withPrayerWheel: false);

        rep.PrayerWheelCardRewards = pw.initialCards;
        rep.PrayerWheelOpenedCount = pw.opened.Count;
        rep.RewardScreenRefused = pw.rewardRefused;
        if (pw.opened.Count >= 1)
        {
            rep.FirstCardRewardCanFork = pw.opened[0].can;
            rep.FirstCardRewardReason = pw.opened[0].reason;
        }
        if (pw.opened.Count >= 2)
        {
            rep.SecondCardRewardCanFork = pw.opened[1].can;
            rep.SecondCardRewardReason = pw.opened[1].reason;
        }
        rep.NoContextRefused = pw.noCtxRefused;
        rep.NoContextReason = pw.noCtxReason;

        rep.SingleCaseCardRewards = single.initialCards;
        rep.SingleOpenedCount = single.opened.Count;
        if (single.opened.Count >= 1)
        {
            rep.SingleCardRewardCanFork = single.opened[0].can;
            rep.SingleCardRewardReason = single.opened[0].reason;
        }
        rep.Error = pw.err ?? single.err;

        rep.Ok = rep.Error == null
            && rep.PrayerWheelCardRewards == 2
            && rep.RewardScreenRefused
            && pw.opened.Count == 2
            && !rep.FirstCardRewardCanFork
            && rep.FirstCardRewardReason == "card_reward_unopened_sibling"
            && rep.SecondCardRewardCanFork
            && rep.SecondCardRewardReason == null
            && rep.NoContextRefused
            && rep.NoContextReason == "card_reward_missing_context"
            && rep.SingleCaseCardRewards == 1
            && single.opened.Count == 1
            && rep.SingleCardRewardCanFork
            && rep.SingleCardRewardReason == null;
        return rep;
    }

    /// <summary>
    /// leakA destructive perturbation: scrambles ALL 6 non-combat hidden state vectors with unrelated data
    /// BEFORE calling Resampler.Rerandomise(..., resampleMacroState: true). If any leak remains, leakA != leakB!
    /// </summary>
    private static void ScrambleAllHiddenMacroState(RunContext ctx)
    {
        RunState run = ctx.Run;
        System.Random g = new System.Random(0x5EED1234);
        ulong NextU64() => ((ulong)(uint)g.Next() << 32) | (uint)g.Next();

        // 1. Scramble RunRngSet + PlayerRngSet streams AND AbstractOdds._rng
        foreach (RunRngType t in Enum.GetValues<RunRngType>())
        {
            Resampler.ReseedInPlace(run.Rng._rngs[t], NextU64());
        }
        Resampler.ReseedInPlace(run.Odds.UnknownMapPoint._rng, NextU64());
        Resampler.SetRunRngSeed(run.Rng, NextU64());

        foreach (Player p in run.Players)
        {
            foreach (PlayerRngType t in Enum.GetValues<PlayerRngType>())
            {
                Resampler.ReseedInPlace(p.PlayerRng._rngs[t], NextU64());
            }
            Resampler.ReseedInPlace(p.PlayerOdds.CardRarity._rng, NextU64());
            Resampler.ReseedInPlace(p.PlayerOdds.PotionReward._rng, NextU64());
            Resampler.SetPlayerRngSeed(p.PlayerRng, NextU64());
            ReverseGrabBag(p.RelicGrabBag);
        }
        ReverseGrabBag(run.SharedRelicGrabBag);

        // 2. Scramble active EventRoom mutable event RNG
        if (run.CurrentRoom is EventRoom er && er.LocalMutableEvent?.Rng != null)
        {
            Resampler.ReseedInPlace(er.LocalMutableEvent.Rng, NextU64());
        }

        // 3. Scramble current Act's UNVISITED RoomSet suffixes (leaving public Boss/SecondBoss/Ancient & visited prefix intact!)
        RoomSet curRooms = run.Acts[run.CurrentActIndex].GetRoomsDebug();
        curRooms.events.Reverse();
        curRooms.eventsVisited = Math.Min(curRooms.events.Count - 1, curRooms.eventsVisited + 3);
        ReverseSuffix(curRooms.normalEncounters, curRooms.normalEncountersVisited);
        ReverseSuffix(curRooms.eliteEncounters, curRooms.eliteEncountersVisited);

        // 4. Scramble future Acts completely with an unrelated RNG
        List<ActModel> acts = run.Acts.ToList();
        Rng badRng = new Rng(0xDEADBEEFCAFEBABEUL);
        bool isMp = run.Players.Count > 1;
        bool isBlitz = run.GameMode == GameMode.Blitz;
        for (int i = run.CurrentActIndex + 1; i < acts.Count; i++)
        {
            ActModel alt = ModelDb.ActsByIndex[i].Last(a => a.IsUnlocked(run.UnlockState)).ToMutable();
            alt.GenerateRooms(badRng, run.UnlockState, isMp, isBlitz);
            if (i == acts.Count - 1 && run.AscensionLevel >= (int)AscensionLevel.DoubleBoss)
            {
                alt.SetSecondBossEncounter(alt.AllBossEncounters.First(e => e.Id != alt.BossEncounter.Id));
            }
            acts[i] = alt;
        }
        typeof(RunState).GetProperty(nameof(RunState.Acts))!.SetValue(run, acts);
    }

    private static void ReverseGrabBag(RelicGrabBag bag)
    {
        if (!bag.IsPopulated) return;
        foreach (List<RelicModel> dq in bag._deques.Values)
        {
            dq.Reverse();
        }
        bag._mpFallbackDequeue.Reverse();
    }

    private static void ReverseSuffix<T>(List<T> list, int visited)
    {
        int start = Math.Min(visited, list.Count);
        if (list.Count - start > 1)
        {
            list.Reverse(start, list.Count - start);
        }
    }

    private static byte[] EncodeFrame(ObsEncoder enc, Decision d)
    {
        enc.EncodeDecision(d, 1, 0, 0);
        return enc.Payload.ToArray();
    }

    private static readonly int[] HeaderWordsIgnored = { SpireHost.Obs.Schema.Hd.EpisodeId, SpireHost.Obs.Schema.Hd.StepId, SpireHost.Obs.Schema.Hd.AutoSteps, SpireHost.Obs.Schema.Hd.HostUs };

    private static ulong FrameHash(byte[] f)
    {
        SigHasher h = SigHasher.Create();
        for (int i = 0; i + 3 < f.Length; i += 4)
        {
            int w = i / 4;
            if (w < SpireHost.Obs.Schema.SchemaV1.HeaderLen && Array.IndexOf(HeaderWordsIgnored, w) >= 0)
            {
                continue;
            }
            h.Add(BitConverter.ToUInt32(f, i));
        }
        h.Add(f.Length);
        return h.Finish();
    }

    private static Rec MakeRec(ObsEncoder enc, RunContext ctx, Decision d, int chosen, bool auto) => new Rec
    {
        Act = ctx.Run.CurrentActIndex,
        Floor = ctx.Run.TotalFloor,
        Kind = (int)d.Kind,
        NActions = d.Actions.Count,
        Chosen = chosen,
        Auto = auto,
        RunSig = RunSignature.Compute(ctx.Run),
        Deep = ComputeMacroDeepHash(ctx.Run),
        Frame = FrameHash(EncodeFrame(enc, d)),
    };

    /// <summary>
    /// Deterministic, process-independent deep state hash covering EVERY combat &amp; non-combat hidden state vector:
    /// RunSignature, RunRngSet.Seed, PlayerRngSet.Seed, all AbstractOdds values &amp; _rng states, all RelicGrabBag
    /// deques/fallbacks, all ActModels + RoomSets (events/normal/elite/boss/secondBoss/ancient), all cards &amp; DynamicVars
    /// in deck and combat piles, and all combat creatures + powers + Monster.NextMove.StateId (avoiding object-identity
    /// RuntimeHelpers.GetHashCode so sequential replays and OS forks are both 100% comparable).
    /// </summary>
    private static ulong ComputeMacroDeepHash(RunState run)
    {
        SigHasher h = SigHasher.Create();
        void AddDecimal(decimal d)
        {
            int[] bits = decimal.GetBits(d);
            h.Add(bits[0]);
            h.Add(bits[1]);
            h.Add(bits[2]);
            h.Add(bits[3]);
        }
        void AddRng(Rng rng)
        {
            MegaCrit.Sts2.Core.Saves.SerializableRng s = rng.ToSerializable();
            h.Add(s.counter);
            h.Add(s.state0);
            h.Add(s.state1);
            h.Add(s.state2);
            h.Add(s.state3);
        }
        void AddVars(MegaCrit.Sts2.Core.Localization.DynamicVars.DynamicVarSet? set)
        {
            if (set == null) return;
            foreach (string name in set._vars.Keys.OrderBy(k => k, StringComparer.Ordinal))
            {
                MegaCrit.Sts2.Core.Localization.DynamicVars.DynamicVar dv = set._vars[name];
                h.Add(dv.Name);
                AddDecimal(dv.BaseValue);
                AddDecimal(dv.EnchantedValue);
                AddDecimal(dv.PreviewValue);
                h.Add(dv.WasJustUpgraded ? 1 : 0);
            }
        }
        void AddCard(CardModel c)
        {
            h.Add(c.Id);
            h.Add((int)c.UpgradePreviewType);
            h.Add(c.CurrentUpgradeLevel);
            AddVars(c._dynamicVars);
            AddVars(c.Enchantment?._dynamicVars);
        }
        void AddGrabBag(RelicGrabBag bag)
        {
            h.Add(bag.IsPopulated ? 1 : 0);
            if (!bag.IsPopulated) return;
            foreach (RelicRarity rarity in bag._deques.Keys.OrderBy(k => (int)k))
            {
                h.Add((int)rarity);
                List<RelicModel> dq = bag._deques[rarity];
                h.Add(dq.Count);
                for (int i = 0; i < dq.Count; i++) h.Add(dq[i].Id);
            }
            h.Add(bag._mpFallbackDequeue.Count);
            for (int i = 0; i < bag._mpFallbackDequeue.Count; i++) h.Add(bag._mpFallbackDequeue[i].Id);
        }

        h.Add(RunSignature.Compute(run));
        h.Add(run.Rng.Seed);
        AddRng(run.Odds.UnknownMapPoint._rng);
        h.Add(BitConverter.SingleToInt32Bits(run.Odds.UnknownMapPoint.EliteOdds));
        h.Add(BitConverter.SingleToInt32Bits(run.Odds.UnknownMapPoint.MonsterOdds));
        h.Add(BitConverter.SingleToInt32Bits(run.Odds.UnknownMapPoint.ShopOdds));
        h.Add(BitConverter.SingleToInt32Bits(run.Odds.UnknownMapPoint.TreasureOdds));
        AddGrabBag(run.SharedRelicGrabBag);

        // All Acts (including future acts + current act RoomSet suffixes!)
        h.Add(run.Acts.Count);
        for (int i = 0; i < run.Acts.Count; i++)
        {
            ActModel act = run.Acts[i];
            h.Add(act.Id);
            h.Add(act.BossEncounter?.Id);
            h.Add(act.SecondBossEncounter?.Id);
            h.Add(act.Ancient?.Id);
            RoomSet rs = act.GetRoomsDebug();
            h.Add(rs.eventsVisited);
            h.Add(rs.events.Count);
            for (int j = 0; j < rs.events.Count; j++) h.Add(rs.events[j].Id);
            h.Add(rs.normalEncountersVisited);
            h.Add(rs.normalEncounters.Count);
            for (int j = 0; j < rs.normalEncounters.Count; j++) h.Add(rs.normalEncounters[j].Id);
            h.Add(rs.eliteEncountersVisited);
            h.Add(rs.eliteEncounters.Count);
            for (int j = 0; j < rs.eliteEncounters.Count; j++) h.Add(rs.eliteEncounters[j].Id);
        }

        if (run.CurrentRoom is EventRoom er && er.LocalMutableEvent?.Rng != null)
        {
            AddRng(er.LocalMutableEvent.Rng);
        }

        foreach (Player p in run.Players)
        {
            h.Add(p.PlayerRng.Seed);
            AddRng(p.PlayerOdds.CardRarity._rng);
            h.Add(BitConverter.SingleToInt32Bits(p.PlayerOdds.CardRarity.CurrentValue));
            AddRng(p.PlayerOdds.PotionReward._rng);
            h.Add(BitConverter.SingleToInt32Bits(p.PlayerOdds.PotionReward.CurrentValue));
            AddGrabBag(p.RelicGrabBag);
            foreach (CardModel c in p.Deck.Cards) AddCard(c);
            PlayerCombatState? pcs = p.PlayerCombatState;
            if (pcs != null)
            {
                foreach (var pile in pcs.AllPiles)
                {
                    h.Add(pile.Cards.Count);
                    foreach (CardModel c in pile.Cards) AddCard(c);
                }
            }
        }

        if (MegaCrit.Sts2.Core.Combat.CombatManager.Instance.IsInProgress && run.CurrentRoom is CombatRoom room)
        {
            MegaCrit.Sts2.Core.Combat.CombatState cs = room.CombatState;
            void AddCreature(MegaCrit.Sts2.Core.Entities.Creatures.Creature c)
            {
                h.Add(c.CurrentHp);
                h.Add(c.Block);
                foreach (PowerModel pw in c.Powers)
                {
                    h.Add(pw.Id);
                    h.Add(pw.Amount);
                }
                if (c.Monster != null)
                {
                    h.Add(c.Monster.NextMove?.StateId);
                    h.Add(c.Monster.NextMove?.Intents?.Count ?? -1);
                }
            }
            foreach (var c in cs._allies) AddCreature(c);
            foreach (var c in cs._enemies) AddCreature(c);
        }
        return h.Finish();
    }

    private static (bool identical, int firstDiff, string what) Compare(List<Rec> a, List<Rec> b)
    {
        int n = Math.Min(a.Count, b.Count);
        for (int i = 0; i < n; i++)
        {
            if (a[i].Act != b[i].Act || a[i].Floor != b[i].Floor) return (false, i, "act/floor");
            if (a[i].Kind != b[i].Kind || a[i].NActions != b[i].NActions || a[i].Chosen != b[i].Chosen) return (false, i, "choice");
            if (a[i].Frame != b[i].Frame) return (false, i, "frame");
            if (a[i].RunSig != b[i].RunSig) return (false, i, "runsig");
            if (a[i].Deep != b[i].Deep) return (false, i, "deep");
        }
        if (a.Count != b.Count) return (false, n, $"len {a.Count} vs {b.Count}");
        return (true, -1, "");
    }

    private sealed class ReplayPolicy : IPolicy
    {
        private readonly Func<Decision, int> _fn;
        public ReplayPolicy(Func<Decision, int> fn) => _fn = fn;
        public int Decide(Decision d) => _fn(d);
    }

    private sealed class ReplayObserver : IEpisodeObserver
    {
        private readonly Action<RunContext, Decision, int, bool> _onDec;
        public ReplayObserver(Action<RunContext, Decision, int, bool> onDec) => _onDec = onDec;
        public void OnEpisodeStart(RunContext ctx) { }
        public void OnRoomBoundary(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision d, int chosen, bool auto) => _onDec(ctx, d, chosen, auto);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }
}
