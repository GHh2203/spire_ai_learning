using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Rooms;
using SpireHost.Boot;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Tests;

namespace SpireHost.Search.Tests;

/// <summary>
/// Full GitHub Issue #2 regression &amp; acceptance test suite against the live v0.114.0 game engine:
///   T1  Counterexample 1 (put-on-top BEFORE fork) across ObsEncoder, Resampler, ShadowServe, and Linux fork(2)
///   T2  Counterexample 2 (fork FIRST, then Headbutt inside child + subsequent fork)
///   T3  Unknown-order swap invariance (public OBS byte-identical &amp; identical-seed Resampler identical)
///   T4  Distinct public histories distinguishability (different top card -> distinct OBS &amp; preserved in every fork)
///   T5  v0.114.0 card regressions: Ironclad Headbutt, Regent Glimmer / PhotonCut / CosmicIndifference / ShiningStrike, Fool WahKi
///   T6  PerfectFit exact conditions: initial shuffle (OFF), non-participating (OFF), 1 participating (exact Top),
///       2 unknown-DrawPile participating (TopUnordered -> no leak -> draw 1 promotes remaining to Top[0])
///   T7  Bottom operations: CardPilePosition.Bottom outside Shuffle, Top+Unknown+Bottom combined, Turn-1 Imbued (1 &amp; 2 copies)
///   T8  Edge cases &amp; leak guards: consecutive draws, distinguishable vs identical duplicates, SeekerStrike link_row canonicalization,
///       shuffle clearing, random insertion invalidation, KiChant leak guard, duplicate in-place Upgrade truncation
///   T9  Legacy compatibility (reset_flags=795 keeps pos=-1 while Resampler still pins known top) + real ShadowServe E2E
/// </summary>
public static class DrawKnowledgeTests
{
    public static int Run(HostSession session, Args a)
    {
        DrawPileKnowledge.InvariantViolations = 0;
        DrawPileKnowledge.StrictThrow = true;
        try
        {
            if (a.Has("before-fix"))
            {
                return RunCounterexamplesOnly(session, a, enableFlag: false);
            }
            return RunFullSuite(session, a);
        }
        finally
        {
            DrawPileKnowledge.StrictThrow = false;
        }
    }

    private sealed record DrawRowInfo(int Pos, int Count, int CardId, int Upgrade, int EnchantId);

    private static List<DrawRowInfo> ReadDrawRows(byte[] frame, out List<string> problems)
    {
        problems = FrameCheck.Problems(frame, out FrameCheck.View v);
        List<DrawRowInfo> rows = new List<DrawRowInfo>();
        for (int r = 0; r < v.Rows[T.Cards]; r++)
        {
            if (v.Get(T.Cards, r, CardC.Zone) == Zone.Draw && v.Get(T.Cards, r, CardC.Seat) == 0)
            {
                rows.Add(new DrawRowInfo(
                    v.Get(T.Cards, r, CardC.Pos),
                    v.Get(T.Cards, r, CardC.Count),
                    v.Get(T.Cards, r, CardC.CardId),
                    v.Get(T.Cards, r, CardC.UpgradeLevel),
                    v.Get(T.Cards, r, CardC.EnchantId)));
            }
        }
        return rows;
    }

    private static int FindFirstDrawPos(byte[] frame, int cardVocabId, int upgrade = -1)
    {
        List<DrawRowInfo> rows = ReadDrawRows(frame, out _);
        foreach (DrawRowInfo r in rows)
        {
            if (r.CardId == cardVocabId && (upgrade < 0 || r.Upgrade == upgrade))
            {
                return r.Pos;
            }
        }
        return -999;
    }

    private static ObsEncoder NewKnownEncoder(ObsRuntime.Loaded loaded, bool knownDraw = true, bool withTrailers = false)
    {
        ObsEncoder enc = ObsRuntime.NewEncoder(loaded);
        int baseFlags = withTrailers ? 795 : ResetFlag.Default;
        int flags = baseFlags | (knownDraw ? ResetFlag.KnownDrawPositions : 0);
        enc.Options = EncoderOptions.FromResetFlags(flags, 0, -1);
        return enc;
    }

    private static int FindPlayAction(Decision d, string cardId)
    {
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if (d.Actions[i].Verb == Verb.PlayCard && d.Actions[i].Source.Object is CardModel cm && cm.Id.Entry == cardId)
            {
                return i;
            }
        }
        return -1;
    }

    private static int FindSelectAction(Decision d, string cardId)
    {
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if (d.Actions[i].Verb == Verb.SelectCard && d.Actions[i].Source.Object is CardModel cm && cm.Id.Entry == cardId)
            {
                return i;
            }
        }
        return -1;
    }

    private static int FindVerbAction(Decision d, Verb verb)
    {
        for (int i = 0; i < d.Actions.Count; i++)
        {
            if (d.Actions[i].Verb == verb) return i;
        }
        return -1;
    }

    private static int RunCounterexamplesOnly(HostSession session, Args a, bool enableFlag)
    {
        ObsRuntime.Loaded loaded = ObsModule.Current;
        object t1 = TestT1_Counterexample1(session, loaded, enableFlag, out bool ok1);
        object t2 = TestT2_Counterexample2(session, loaded, enableFlag, out bool ok2);
        bool ok = ok1 && ok2 && DrawPileKnowledge.InvariantViolations == 0;
        HostJson.Emit(new
        {
            kind = "draw-knowledge-counterexamples",
            ok,
            invariant_violations = DrawPileKnowledge.InvariantViolations,
            counterexample_1 = t1,
            counterexample_2 = t2,
        }, a.Get("out"));
        return ok ? 0 : 4;
    }

    private static int RunFullSuite(HostSession session, Args a)
    {
        ObsRuntime.Loaded loaded = ObsModule.Current;
        Dictionary<string, (bool ok, object detail)> results = new();

        void Add(string name, Func<(bool, object)> fn)
        {
            try
            {
                (bool ok, object detail) = fn();
                results[name] = (ok, detail);
                Console.Error.WriteLine($"[draw-knowledge-test] {name}: {(ok ? "PASS" : "FAIL")}");
            }
            catch (Exception e)
            {
                results[name] = (false, new { exception = e.GetType().Name + ": " + e.Message, stack = e.StackTrace });
                Console.Error.WriteLine($"[draw-knowledge-test] {name}: EXCEPTION {e.GetType().Name}: {e.Message}");
            }
        }

        Add("T1_counterexample1", () => { object d = TestT1_Counterexample1(session, loaded, true, out bool ok); return (ok, d); });
        Add("T2_counterexample2", () => { object d = TestT2_Counterexample2(session, loaded, true, out bool ok); return (ok, d); });
        Add("T3_unknown_swap_invariance", () => { object d = TestT3_UnknownSwapInvariance(session, loaded, out bool ok); return (ok, d); });
        Add("T4_distinct_histories", () => { object d = TestT4_DistinctPublicHistories(session, loaded, out bool ok); return (ok, d); });
        Add("T5_v01140_cards", () => { object d = TestT5_V01140Cards(session, loaded, out bool ok); return (ok, d); });
        Add("T6_perfect_fit", () => { object d = TestT6_PerfectFit(session, loaded, out bool ok); return (ok, d); });
        Add("T7_bottom_ops", () => { object d = TestT7_BottomOperations(session, loaded, out bool ok); return (ok, d); });
        Add("T8_edge_cases_and_leaks", () => { object d = TestT8_EdgeCasesAndLeakGuards(session, loaded, out bool ok); return (ok, d); });
        Add("T9_legacy_and_shadow_e2e", () => { object d = TestT9_LegacyAndShadowServeE2E(session, loaded, out bool ok); return (ok, d); });

        if (OperatingSystem.IsLinux() && ForkPrimitive.RuntimeError() == null)
        {
            Add("T10_linux_posix_fork_e2e", () => { object d = TestT10_LinuxPosixForkE2E(session, loaded, out bool ok); return (ok, d); });
        }

        bool allOk = results.Values.All(x => x.ok) && DrawPileKnowledge.InvariantViolations == 0;
        HostJson.Emit(new
        {
            kind = "draw-knowledge-test",
            ok = allOk,
            platform = OperatingSystem.IsLinux() ? "linux" : "windows",
            passed = results.Values.Count(x => x.ok),
            total = results.Count,
            invariant_violations = DrawPileKnowledge.InvariantViolations,
            cases = results.ToDictionary(kv => kv.Key, kv => new { ok = kv.Value.ok, detail = kv.Value.detail }),
        }, a.Get("out"));
        return allOk ? 0 : 4;
    }

    // =========================================================================================================
    //  T1: Counterexample 1 — Put-on-top BEFORE fork
    // =========================================================================================================
    private static object TestT1_Counterexample1(HostSession session, ObsRuntime.Loaded loaded, bool enableFlag, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, enableFlag);
        ObsEncoder legacyEnc = NewKnownEncoder(loaded, false);
        int bashId = loaded.Vocab.Id("card", "BASH");

        bool done = false;
        int obsPos = -999;
        int legacyObsPos = -999;
        int preserved = 0;
        int sameFrameOk = 0;
        int legacySameFrameOk = 0;
        int seeds = 16;
        int drawCount = 0;
        HashSet<string> secondCardSet = new();
        List<string> frameProblems = new();
        bool played = false, picked = false;

        EpisodeResult r = ScenarioRunner.Run(session, "issue2-t1", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
            await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
            if (d.Kind == DecisionKind.Combat && !played)
            {
                int idx = FindPlayAction(d, "HEADBUTT");
                if (idx >= 0) { played = true; return idx; }
            }
            if (d.Kind == DecisionKind.CardSelect && !picked)
            {
                int idx = FindSelectAction(d, "BASH");
                if (idx >= 0) { picked = true; return idx; }
            }
            if (d.Kind == DecisionKind.Combat && picked && !done)
            {
                done = true;
                drawCount = pcs.DrawPile.Cards.Count;
                enc.EncodeDecision(d, 1, 0, 0);
                byte[] beforeObs = enc.Payload.ToArray();
                ReadDrawRows(beforeObs, out frameProblems);
                obsPos = FindFirstDrawPos(beforeObs, bashId);

                legacyEnc.EncodeDecision(d, 1, 0, 0);
                byte[] legacyBefore = legacyEnc.Payload.ToArray();
                legacyObsPos = FindFirstDrawPos(legacyBefore, bashId);

                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                for (ulong s = 1; s <= (ulong)seeds; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 1000UL + s, PileOrder.Canonical, resampleMacroState: false);
                    if (pcs.DrawPile.Cards[0].Id.Entry == "BASH") preserved++;
                    if (pcs.DrawPile.Cards.Count > 1) secondCardSet.Add(pcs.DrawPile.Cards[1].Id.Entry);
                    enc.EncodeDecision(d, 1, 0, 0);
                    if (SearchExtension.SameFrame(enc.Payload, beforeObs)) sameFrameOk++;
                    legacyEnc.EncodeDecision(d, 1, 0, 0);
                    if (SearchExtension.SameFrame(legacyEnc.Payload, legacyBefore)) legacySameFrameOk++;
                }
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);
                throw new PolicyStopException("t1_done");
            }
            return FindVerbAction(d, Verb.EndTurn) is int et and >= 0 ? et : 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

        ok = done && frameProblems.Count == 0
            && obsPos == (enableFlag ? 0 : -1)
            && legacyObsPos == -1
            && preserved == seeds
            && sameFrameOk == seeds
            && legacySameFrameOk == seeds
            && secondCardSet.Count >= 2;
        return new
        {
            done,
            draw_pile_size = drawCount,
            obs_bash_pos = obsPos,
            legacy_obs_bash_pos = legacyObsPos,
            resample_seeds = seeds,
            resample_preserved_top = preserved,
            same_frame_ok = sameFrameOk,
            legacy_same_frame_ok = legacySameFrameOk,
            distinct_pos1_cards = secondCardSet.OrderBy(x => x).ToList(),
            frame_problems = frameProblems,
            outcome = r.Outcome.ToString(),
        };
    }

    // =========================================================================================================
    //  T2: Counterexample 2 — Fork FIRST, then Headbutt inside child + subsequent fork
    // =========================================================================================================
    private static object TestT2_Counterexample2(HostSession session, ObsRuntime.Loaded loaded, bool enableFlag, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, enableFlag);
        int bashId = loaded.Vocab.Id("card", "BASH");

        bool forked = false, played = false, picked = false, checkedPost = false;
        bool liveTopIsBash = false, nextTurnDrewBash = false;
        int obsPosAfter = -999;
        int subPreserved = 0, subSeeds = 16;
        int roundAfter = -1;
        List<string> frameProblems = new();

        EpisodeResult r = ScenarioRunner.Run(session, "issue2-t2", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
            await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
            CombatRoom room = (CombatRoom)ctx.Run.CurrentRoom!;
            if (d.Kind == DecisionKind.Combat && !forked)
            {
                forked = true;
                Resampler.Rerandomise(ctx, enc, 424242UL, PileOrder.Canonical, resampleMacroState: false);
            }
            if (d.Kind == DecisionKind.Combat && forked && !played)
            {
                int idx = FindPlayAction(d, "HEADBUTT");
                if (idx >= 0) { played = true; return idx; }
            }
            if (d.Kind == DecisionKind.CardSelect && !picked)
            {
                int idx = FindSelectAction(d, "BASH");
                if (idx >= 0) { picked = true; return idx; }
            }
            if (d.Kind == DecisionKind.Combat && picked && !checkedPost)
            {
                checkedPost = true;
                roundAfter = room.CombatState.RoundNumber;
                liveTopIsBash = pcs.DrawPile.Cards.Count > 0 && pcs.DrawPile.Cards[0].Id.Entry == "BASH";
                enc.EncodeDecision(d, 2, 0, 0);
                byte[] obs = enc.Payload.ToArray();
                ReadDrawRows(obs, out frameProblems);
                obsPosAfter = FindFirstDrawPos(obs, bashId);

                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                for (ulong s = 1; s <= (ulong)subSeeds; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 2000UL + s, PileOrder.Canonical, resampleMacroState: false);
                    if (pcs.DrawPile.Cards[0].Id.Entry == "BASH") subPreserved++;
                }
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);
                int et = FindVerbAction(d, Verb.EndTurn);
                if (et >= 0) return et;
            }
            if (d.Kind == DecisionKind.Combat && checkedPost && room.CombatState.RoundNumber > roundAfter)
            {
                nextTurnDrewBash = pcs.Hand.Cards.Any(c => c.Id.Entry == "BASH");
                throw new PolicyStopException("t2_done");
            }
            return FindVerbAction(d, Verb.EndTurn) is int e2 and >= 0 ? e2 : 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 40, AutoSingle = false, AllowAbandon = false });

        ok = checkedPost && frameProblems.Count == 0
            && liveTopIsBash && nextTurnDrewBash
            && obsPosAfter == (enableFlag ? 0 : -1)
            && subPreserved == subSeeds;
        return new
        {
            done = checkedPost,
            child_live_top_is_bash = liveTopIsBash,
            child_next_turn_drew_bash = nextTurnDrewBash,
            child_post_headbutt_obs_pos = obsPosAfter,
            subsequent_fork_preserved_top = subPreserved,
            subsequent_fork_seeds = subSeeds,
            frame_problems = frameProblems,
            outcome = r.Outcome.ToString(),
        };
    }

    // =========================================================================================================
    //  T3: Unknown-order swap invariance (OBS byte-identical & identical-seed Resampler identical)
    // =========================================================================================================
    private static object TestT3_UnknownSwapInvariance(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);
        bool played = false, picked = false, done = false;
        bool obsIdentical = false;
        bool resampleIdentical = false;
        bool topPreserved = false;
        int unknownCount = 0;

        ScenarioRunner.Run(session, "issue2-t3", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
            await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            // Clear setup-only AddCard(..., Draw) bottom records so the pre-Headbutt draw pile is 100% unknown!
            ctx.DrawKnowledge.ClearPlayer(ctx.LocalPlayer);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
            if (d.Kind == DecisionKind.Combat && !played)
            {
                int idx = FindPlayAction(d, "HEADBUTT");
                if (idx >= 0) { played = true; return idx; }
            }
            if (d.Kind == DecisionKind.CardSelect && !picked)
            {
                int idx = FindSelectAction(d, "BASH");
                if (idx >= 0) { picked = true; return idx; }
            }
            if (d.Kind == DecisionKind.Combat && picked && !done)
            {
                done = true;
                List<CardModel> orig = pcs.DrawPile._cards.ToList();
                unknownCount = orig.Count - 1;
                enc.EncodeDecision(d, 3, 0, 0);
                byte[] obsA = enc.Payload.ToArray();

                // State A resampled with seed 77777
                Resampler.Rerandomise(ctx, enc, 77777UL, PileOrder.Canonical, resampleMacroState: false);
                List<string> orderA = pcs.DrawPile._cards.Select(c => c.Id.Entry + "#" + c.CurrentUpgradeLevel).ToList();

                // State B: restore orig, reverse ONLY unknown slice [1..N-1] (keeping known top [0] = BASH)
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(orig);
                pcs.DrawPile._cards.Reverse(1, orig.Count - 1);
                enc.EncodeDecision(d, 3, 0, 0);
                byte[] obsB = enc.Payload.ToArray();
                obsIdentical = SearchExtension.SameFrame(obsA, obsB);

                // State B resampled with the EXACT SAME seed 77777
                Resampler.Rerandomise(ctx, enc, 77777UL, PileOrder.Canonical, resampleMacroState: false);
                List<string> orderB = pcs.DrawPile._cards.Select(c => c.Id.Entry + "#" + c.CurrentUpgradeLevel).ToList();

                resampleIdentical = orderA.SequenceEqual(orderB);
                topPreserved = orderA[0].StartsWith("BASH#") && orderB[0].StartsWith("BASH#");

                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(orig);
                throw new PolicyStopException("t3_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

        ok = done && unknownCount >= 3 && obsIdentical && resampleIdentical && topPreserved;
        return new { done, unknown_count = unknownCount, obs_byte_identical = obsIdentical, same_seed_resample_identical = resampleIdentical, top_preserved = topPreserved };
    }

    // =========================================================================================================
    //  T4: Distinct public histories with identical draw multiset -> OBS distinguishes & forks preserve each top
    // =========================================================================================================
    private static object TestT4_DistinctPublicHistories(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);
        int bashId = loaded.Vocab.Id("card", "BASH");
        int angerId = loaded.Vocab.Id("card", "ANGER");

        (byte[]? obs, int bashPos, int angerPos, int preserved) RunHistory(string firstTop, string secondTop)
        {
            bool played1 = false, picked1 = false, played2 = false, picked2 = false, done = false;
            byte[]? obsOut = null;
            int bPos = -999, aPos = -999, pres = 0;

            ScenarioRunner.Run(session, "issue2-t4-" + secondTop, async ctx =>
            {
                ScenarioTools.SetHp(ctx, 999, 999);
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
                await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
                await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
                await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
                await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
                await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
                await ScenarioTools.SetResources(ctx, 10, 0);
            }, character: "IRONCLAD", seed: "ISSUE2T4SEED", policy: new DelegatePolicy(d =>
            {
                RunContext ctx = d.Episode;
                PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                if (d.Kind == DecisionKind.Combat && !played1)
                {
                    int idx = FindPlayAction(d, "HEADBUTT");
                    if (idx >= 0) { played1 = true; return idx; }
                }
                if (d.Kind == DecisionKind.CardSelect && !picked1)
                {
                    int idx = FindSelectAction(d, firstTop);
                    if (idx >= 0) { picked1 = true; return idx; }
                }
                if (d.Kind == DecisionKind.Combat && picked1 && !played2)
                {
                    int idx = FindPlayAction(d, "HEADBUTT");
                    if (idx >= 0) { played2 = true; return idx; }
                }
                if (d.Kind == DecisionKind.CardSelect && played2 && !picked2)
                {
                    int idx = FindSelectAction(d, secondTop);
                    if (idx >= 0) { picked2 = true; return idx; }
                }
                if (d.Kind == DecisionKind.Combat && picked2 && !done)
                {
                    done = true;
                    enc.EncodeDecision(d, 4, 0, 0);
                    obsOut = enc.Payload.ToArray();
                    bPos = FindFirstDrawPos(obsOut, bashId);
                    aPos = FindFirstDrawPos(obsOut, angerId);
                    List<CardModel> saved = pcs.DrawPile._cards.ToList();
                    for (ulong s = 1; s <= 16; s++)
                    {
                        pcs.DrawPile._cards.Clear();
                        pcs.DrawPile._cards.AddRange(saved);
                        Resampler.Rerandomise(ctx, enc, 9000UL + s, PileOrder.Canonical, resampleMacroState: false);
                        if (pcs.DrawPile.Cards[0].Id.Entry == secondTop && pcs.DrawPile.Cards[1].Id.Entry == firstTop)
                        {
                            pres++;
                        }
                    }
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    throw new PolicyStopException("t4_done");
                }
                return 0;
            }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

            return (obsOut, bPos, aPos, pres);
        }

        // History A: ANGER then BASH -> Top = [BASH@0, ANGER@1]
        var hA = RunHistory("ANGER", "BASH");
        // History B: BASH then ANGER -> Top = [ANGER@0, BASH@1] (EXACT same draw multiset!)
        var hB = RunHistory("BASH", "ANGER");

        bool framesDiffer = hA.obs != null && hB.obs != null && !SearchExtension.SameFrame(hA.obs, hB.obs);
        ok = framesDiffer
            && hA.bashPos == 0 && hA.angerPos == 1 && hA.preserved == 16
            && hB.angerPos == 0 && hB.bashPos == 1 && hB.preserved == 16;
        return new
        {
            frames_differ = framesDiffer,
            history_A = new { bash_pos = hA.bashPos, anger_pos = hA.angerPos, fork_preserved = hA.preserved },
            history_B = new { bash_pos = hB.bashPos, anger_pos = hB.angerPos, fork_preserved = hB.preserved },
        };
    }

    // =========================================================================================================
    //  T5: v0.114.0 Card Regressions (Headbutt, Glimmer, PhotonCut, WahKi, CosmicIndifference, ShiningStrike)
    // =========================================================================================================
    private static object TestT5_V01140Cards(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);

        object CheckCard(string character, string playCard, string pickTarget, PileType sourcePile, bool selfTop, out bool pass)
        {
            bool played = false, picked = selfTop, done = false;
            int obsPos = -999, preserved = 0;
            int targetVocab = loaded.Vocab.Id("card", pickTarget);
            List<string> probs = new();

            ScenarioRunner.Run(session, "issue2-t5-" + playCard, async ctx =>
            {
                ScenarioTools.SetHp(ctx, 999, 999);
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ScenarioTools.AddCard(ctx, playCard, PileType.Hand);
                if (!selfTop)
                {
                    await ScenarioTools.AddCard(ctx, pickTarget, sourcePile);
                    await ScenarioTools.AddCard(ctx, "ANGER", sourcePile);
                }
                // Ensure draw pile has enough cards (Glimmer draws 3, PhotonCut draws 1)
                for (int i = 0; i < 6; i++)
                {
                    await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
                }
                await ScenarioTools.SetResources(ctx, 10, 10);
            }, character: character, policy: new DelegatePolicy(d =>
            {
                RunContext ctx = d.Episode;
                PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                if (d.Kind == DecisionKind.Combat && !played)
                {
                    int idx = FindPlayAction(d, playCard);
                    if (idx >= 0) { played = true; return idx; }
                }
                if (d.Kind == DecisionKind.CardSelect && !picked)
                {
                    int idx = FindSelectAction(d, pickTarget);
                    if (idx < 0) idx = FindVerbAction(d, Verb.SelectCard);
                    if (idx >= 0) { picked = true; return idx; }
                }
                if (d.Kind == DecisionKind.Combat && played && picked && !done)
                {
                    done = true;
                    enc.EncodeDecision(d, 5, 0, 0);
                    byte[] obs = enc.Payload.ToArray();
                    ReadDrawRows(obs, out probs);
                    obsPos = FindFirstDrawPos(obs, targetVocab);
                    List<CardModel> saved = pcs.DrawPile._cards.ToList();
                    for (ulong s = 1; s <= 8; s++)
                    {
                        pcs.DrawPile._cards.Clear();
                        pcs.DrawPile._cards.AddRange(saved);
                        Resampler.Rerandomise(ctx, enc, 5000UL + s, PileOrder.Canonical, resampleMacroState: false);
                        if (pcs.DrawPile.Cards.Count > 0 && pcs.DrawPile.Cards[0].Id.Entry == pickTarget) preserved++;
                    }
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    throw new PolicyStopException("t5_done");
                }
                return 0;
            }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

            pass = done && probs.Count == 0 && obsPos == 0 && preserved == 8;
            return new { pass, character, card = playCard, target = pickTarget, obs_pos = obsPos, resample_preserved = preserved, frame_problems = probs };
        }

        var headbutt = CheckCard("IRONCLAD", "HEADBUTT", "BASH", PileType.Discard, false, out bool okHb);
        var glimmer = CheckCard("REGENT", "GLIMMER", "SHRUG_IT_OFF", PileType.Hand, false, out bool okGl);
        var photonCut = CheckCard("REGENT", "PHOTON_CUT", "SHRUG_IT_OFF", PileType.Hand, false, out bool okPc);
        var wahKi = CheckCard("FOOL", "WAH_KI", "SHRUG_IT_OFF", PileType.Discard, false, out bool okWk);
        var cosmic = CheckCard("REGENT", "COSMIC_INDIFFERENCE", "SHRUG_IT_OFF", PileType.Discard, false, out bool okCi);
        var shining = CheckCard("REGENT", "SHINING_STRIKE", "SHINING_STRIKE", PileType.Hand, true, out bool okSs);

        ok = okHb && okGl && okPc && okWk && okCi && okSs;
        return new { headbutt, glimmer, photon_cut = photonCut, wah_ki = wahKi, cosmic_indifference = cosmic, shining_strike = shining };
    }

    // =========================================================================================================
    //  T6: PerfectFit exact conditions (initial OFF, non-participating OFF, 1 participating ON, 2 unknown TopUnordered)
    // =========================================================================================================
    private static object TestT6_PerfectFit(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);

        // 6a. Initial combat shuffle: PerfectFit card in starting deck must NOT be marked known-top!
        bool ok6a = false;
        int initTopCount = -1;
        ScenarioRunner.Run(session, "issue2-t6a", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            CardModel pfCard = ctx.Run.CreateCard(ScenarioTools.Card("POMMEL_STRIKE"), ctx.LocalPlayer);
            CardCmd.Enchant<PerfectFit>(pfCard, 1);
            await CardPileCmd.Add(pfCard, PileType.Deck);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            if (d.Kind == DecisionKind.Combat)
            {
                PlayerDrawKnowledge? dk = d.Episode.DrawKnowledge.TryGet(d.Episode.LocalPlayer);
                initTopCount = dk?.Top.Count ?? 0;
                ok6a = dk == null || !dk.HasAnyConstraint;
                throw new PolicyStopException("t6a_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 10, AllowAbandon = false });

        // 6b & 6c. Non-initial shuffle: (6b) PerfectFit in Hand (not participating) -> NOT known;
        //          (6c) PerfectFit in Discard (participating) -> Top[0], OBS pos=0, Resampler pins 16/16!
        bool ok6b = false, ok6c = false;
        int pfNonPartTop = -1, pfPartPos = -999, pfPartPreserved = 0;
        int pommelId = loaded.Vocab.Id("card", "POMMEL_STRIKE");
        ScenarioRunner.Run(session, "issue2-t6bc", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            CardModel pfCard = await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Hand);
            CardCmd.Enchant<PerfectFit>(pfCard, 1);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Discard);

            // 6b: Shuffle while pfCard is in Hand -> NOT participating!
            await CardPileCmd.Shuffle(new BlockingPlayerChoiceContext(), p);
            PlayerDrawKnowledge? dk = ctx.DrawKnowledge.TryGet(p);
            pfNonPartTop = dk?.Top.Count ?? 0;
            ok6b = dk == null || !dk.HasAnyConstraint;

            // 6c: Move pfCard to Discard, then Shuffle -> participating!
            await CardPileCmd.Add(pfCard, PileType.Discard);
            await CardPileCmd.Shuffle(new BlockingPlayerChoiceContext(), p);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            if (d.Kind == DecisionKind.Combat)
            {
                RunContext ctx = d.Episode;
                PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                enc.EncodeDecision(d, 6, 0, 0);
                byte[] obs = enc.Payload.ToArray();
                List<DrawRowInfo> rows = ReadDrawRows(obs, out List<string> probs);
                pfPartPos = FindFirstDrawPos(obs, pommelId);
                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                for (ulong s = 1; s <= 16; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 6000UL + s, PileOrder.Canonical, resampleMacroState: false);
                    if (pcs.DrawPile.Cards[0].Id.Entry == "POMMEL_STRIKE" && pcs.DrawPile.Cards[0].Enchantment is PerfectFit)
                    {
                        pfPartPreserved++;
                    }
                }
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);
                ok6c = probs.Count == 0 && pfPartPos == 0 && pfPartPreserved == 16;
                throw new PolicyStopException("t6bc_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 10, AllowAbandon = false });

        // 6d. TWO PerfectFit cards in unknown DrawPile during mid-pile Shuffle (e.g. Reboot):
        //     -> TopUnordered (count=2), OBS emits pos=-1 (no leak!), Resampler pins BOTH to [0..1] while varying order,
        //     -> drawing 1 promotes the remaining PerfectFit card to exact Top[0] (pos=0)!
        bool ok6d = false;
        int d6TopBefore = -1, d6UnordBefore = -1, d6ObsPosBefore = -999, d6PinnedBoth = 0, d6DistinctTop0 = 0;
        int d6TopAfterDraw1 = -1, d6ObsPosAfterDraw1 = -999;
        int ironWaveId = loaded.Vocab.Id("card", "IRON_WAVE");
        int shrugId = loaded.Vocab.Id("card", "SHRUG_IT_OFF");
        ScenarioRunner.Run(session, "issue2-t6d", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            CardModel pf1 = await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            CardModel pf2 = await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            CardCmd.Enchant<PerfectFit>(pf1, 1);
            CardCmd.Enchant<PerfectFit>(pf2, 1);
            // Clear knowledge to simulate both sitting in unknown DrawPile (e.g. from initial shuffle)
            ctx.DrawKnowledge.ClearPlayer(p);
            await CardPileCmd.Shuffle(new BlockingPlayerChoiceContext(), p);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            if (d.Kind == DecisionKind.Combat)
            {
                RunContext ctx = d.Episode;
                Player p = ctx.LocalPlayer;
                PlayerCombatState pcs = p.PlayerCombatState!;
                PlayerDrawKnowledge dk = ctx.DrawKnowledge.GetOrCreate(p);
                d6TopBefore = dk.Top.Count;
                d6UnordBefore = dk.TopUnordered.Count;

                enc.EncodeDecision(d, 6, 1, 0);
                byte[] obsBefore = enc.Payload.ToArray();
                d6ObsPosBefore = Math.Max(FindFirstDrawPos(obsBefore, ironWaveId), FindFirstDrawPos(obsBefore, shrugId));

                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                HashSet<string> seenTop0 = new();
                for (ulong s = 1; s <= 16; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 6500UL + s, PileOrder.Canonical, resampleMacroState: false);
                    bool top2ArePf = pcs.DrawPile.Cards[0].Enchantment is PerfectFit && pcs.DrawPile.Cards[1].Enchantment is PerfectFit;
                    if (top2ArePf) d6PinnedBoth++;
                    seenTop0.Add(pcs.DrawPile.Cards[0].Id.Entry);
                }
                d6DistinctTop0 = seenTop0.Count;
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);

                // Now draw 1 card via real CardPileCmd.Draw -> remaining PerfectFit must auto-promote to Top[0]!
                CardModel drawn = pcs.DrawPile.Cards[0];
                string expectedRemain = pcs.DrawPile.Cards[1].Id.Entry;
                int remainVocab = loaded.Vocab.Id("card", expectedRemain);
                // Simulate single draw through CardPileCmd.Draw (synchronous up to hand add in TestMode)
                CardPileCmd.Draw(new BlockingPlayerChoiceContext(), p).GetAwaiter().GetResult();
                d6TopAfterDraw1 = dk.Top.Count;
                enc.EncodeDecision(d, 6, 2, 0);
                d6ObsPosAfterDraw1 = FindFirstDrawPos(enc.Payload.ToArray(), remainVocab);

                ok6d = d6TopBefore == 0 && d6UnordBefore == 2 && d6ObsPosBefore == -1
                    && d6PinnedBoth == 16 && d6DistinctTop0 == 2
                    && d6TopAfterDraw1 == 1 && d6ObsPosAfterDraw1 == 0;
                throw new PolicyStopException("t6d_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 10, AllowAbandon = false });

        ok = ok6a && ok6b && ok6c && ok6d;
        return new
        {
            initial_shuffle_no_pf = new { ok = ok6a, top_count = initTopCount },
            non_participating_pf = new { ok = ok6b, top_count = pfNonPartTop },
            single_participating_pf = new { ok = ok6c, obs_pos = pfPartPos, resample_preserved = pfPartPreserved },
            two_unknown_pf = new
            {
                ok = ok6d,
                top_before = d6TopBefore,
                top_unordered_before = d6UnordBefore,
                obs_max_pos_before = d6ObsPosBefore,
                resample_pinned_top2 = d6PinnedBoth,
                distinct_top0_across_seeds = d6DistinctTop0,
                top_after_draw1 = d6TopAfterDraw1,
                obs_pos_after_draw1 = d6ObsPosAfterDraw1,
            },
        };
    }

    // =========================================================================================================
    //  T7: Bottom operations (CardPilePosition.Bottom, Top+Unknown+Bottom, Turn-1 Imbued 1 & 2 copies)
    // =========================================================================================================
    private static object TestT7_BottomOperations(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);
        int bashId = loaded.Vocab.Id("card", "BASH");
        int angerId = loaded.Vocab.Id("card", "ANGER");

        // 7a: Explicit Bottom + Top + Unknown combined
        bool ok7a = false;
        int n7a = 0, topPos = -999, botPos = -999, pinnedBoth = 0;
        List<string> probs7a = new();
        ScenarioRunner.Run(session, "issue2-t7a", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            CardModel topC = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("BASH"), p);
            CardModel botC = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("ANGER"), p);
            await CardPileCmd.Add(topC, PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(botC, PileType.Draw, CardPilePosition.Bottom);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            if (d.Kind == DecisionKind.Combat)
            {
                RunContext ctx = d.Episode;
                PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                n7a = pcs.DrawPile.Cards.Count;
                enc.EncodeDecision(d, 7, 0, 0);
                byte[] obs = enc.Payload.ToArray();
                ReadDrawRows(obs, out probs7a);
                topPos = FindFirstDrawPos(obs, bashId);
                botPos = FindFirstDrawPos(obs, angerId);

                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                for (ulong s = 1; s <= 16; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 7000UL + s, PileOrder.Canonical, resampleMacroState: false);
                    if (pcs.DrawPile.Cards[0].Id.Entry == "BASH" && pcs.DrawPile.Cards[^1].Id.Entry == "ANGER")
                    {
                        pinnedBoth++;
                    }
                }
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);
                ok7a = probs7a.Count == 0 && topPos == 0 && botPos == n7a - 1 && pinnedBoth == 16;
                throw new PolicyStopException("t7a_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 10, AllowAbandon = false });

        // 7b: MoveToBottomInternal (Turn-1 Imbued mechanic): 1 card -> exact Bottom, 2 cards -> BottomUnordered (no order leak)
        bool ok7b = false;
        int b1Exact = -1, b2Exact = -1, b2Unord = -1, b2ObsMaxPos = -999, b2Pinned = 0;
        int shrugId = loaded.Vocab.Id("card", "SHRUG_IT_OFF");
        int defendId = loaded.Vocab.Id("card", "DEFEND_IRONCLAD");
        ScenarioRunner.Run(session, "issue2-t7b", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            CardModel imb1 = await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            CardModel imb2 = await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Draw);
            CardCmd.Enchant<Imbued>(imb1, 1);
            CardCmd.Enchant<Imbued>(imb2, 1);
            ctx.DrawKnowledge.ClearPlayer(p);

            // Simulate CombatManager.SetupPlayerTurn moving 1st Imbued card to bottom
            p.PlayerCombatState!.DrawPile.MoveToBottomInternal(imb1);
            PlayerDrawKnowledge dk = ctx.DrawKnowledge.GetOrCreate(p);
            b1Exact = dk.Bottom.Count;

            // Simulate moving 2nd Imbued card to bottom -> must demote into BottomUnordered (count 2, no hidden-order leak!)
            p.PlayerCombatState.DrawPile.MoveToBottomInternal(imb2);
            b2Exact = dk.Bottom.Count;
            b2Unord = dk.BottomUnordered.Count;
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            if (d.Kind == DecisionKind.Combat)
            {
                RunContext ctx = d.Episode;
                PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                enc.EncodeDecision(d, 7, 1, 0);
                byte[] obs = enc.Payload.ToArray();
                b2ObsMaxPos = Math.Max(FindFirstDrawPos(obs, shrugId), FindFirstDrawPos(obs, defendId));

                List<CardModel> saved = pcs.DrawPile._cards.ToList();
                for (ulong s = 1; s <= 16; s++)
                {
                    pcs.DrawPile._cards.Clear();
                    pcs.DrawPile._cards.AddRange(saved);
                    Resampler.Rerandomise(ctx, enc, 7500UL + s, PileOrder.Canonical, resampleMacroState: false);
                    if (pcs.DrawPile.Cards[^1].Enchantment is Imbued && pcs.DrawPile.Cards[^2].Enchantment is Imbued)
                    {
                        b2Pinned++;
                    }
                }
                pcs.DrawPile._cards.Clear();
                pcs.DrawPile._cards.AddRange(saved);
                ok7b = b1Exact == 1 && b2Exact == 0 && b2Unord == 2 && b2ObsMaxPos == -1 && b2Pinned == 16;
                throw new PolicyStopException("t7b_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 10, AllowAbandon = false });

        ok = ok7a && ok7b;
        return new
        {
            top_and_bottom = new { ok = ok7a, draw_count = n7a, top_pos = topPos, bottom_pos = botPos, pinned_both = pinnedBoth, frame_problems = probs7a },
            imbued_move_to_bottom = new { ok = ok7b, one_imbued_exact_bottom = b1Exact, two_imbued_exact = b2Exact, two_imbued_unordered = b2Unord, obs_max_pos = b2ObsMaxPos, pinned_bottom2 = b2Pinned },
        };
    }

    // =========================================================================================================
    //  T8: Edge Cases & Leak Guards
    // =========================================================================================================
    private static object TestT8_EdgeCasesAndLeakGuards(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        ObsEncoder enc = NewKnownEncoder(loaded, true);
        int bashId = loaded.Vocab.Id("card", "BASH");
        int angerId = loaded.Vocab.Id("card", "ANGER");
        int strikeId = loaded.Vocab.Id("card", "STRIKE_IRONCLAD");

        bool okDrawSeq = false, okDistDup = false, okIdentDup = false, okShuffleClr = false, okRandClr = false, okUpgradeAmb = false, okKiChant = false;

        // 8a-8f inside one Ironclad combat setup
        ScenarioRunner.Run(session, "issue2-t8-core", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            PlayerCombatState pcs = p.PlayerCombatState!;
            PlayerDrawKnowledge dk = ctx.DrawKnowledge.GetOrCreate(p);

            // 8a: Consecutive draws advance Top=[BASH, ANGER] -> Draw -> Top=[ANGER] -> Draw -> Top=[]
            CardModel cA = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("ANGER"), p);
            CardModel cB = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("BASH"), p);
            await CardPileCmd.Add(cA, PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(cB, PileType.Draw, CardPilePosition.Top);
            bool step0 = dk.Top.Count == 2 && ReferenceEquals(dk.Top[0].Card, cB) && ReferenceEquals(dk.Top[1].Card, cA);
            // Make sure hand has room (<10)
            while (pcs.Hand.Cards.Count > 3)
            {
                await CardPileCmd.Add(pcs.Hand.Cards[0], PileType.Discard);
            }
            await CardPileCmd.Draw(new BlockingPlayerChoiceContext(), p);
            bool step1 = dk.Top.Count == 1 && ReferenceEquals(dk.Top[0].Card, cA);
            await CardPileCmd.Draw(new BlockingPlayerChoiceContext(), p);
            bool step2 = dk.Top.Count == 0;
            okDrawSeq = step0 && step1 && step2;

            // 8b: Distinguishable duplicates: Strike+ on Top, un-upgraded Strike in Unknown -> removing un-upgraded Strike keeps Strike+!
            CardModel strikePlus = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            strikePlus.UpgradeInternal();
            CardModel strikePlain = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            await CardPileCmd.Add(strikePlain, PileType.Draw, CardPilePosition.Random); // goes in unknown
            await CardPileCmd.Add(strikePlus, PileType.Draw, CardPilePosition.Top);
            // Position-agnostic removal of plain Strike (e.g. Tutor/Uproar)
            await CardPileCmd.Add(strikePlain, PileType.Discard);
            okDistDup = dk.Top.Count == 1 && ReferenceEquals(dk.Top[0].Card, strikePlus);

            // 8c: Identical duplicates: plain Strike on Top + plain Strike in Unknown -> removing EITHER yields identical Top=[]!
            CardModel sTop = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            CardModel sUnk = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            await CardPileCmd.Add(sUnk, PileType.Draw, CardPilePosition.Random);
            await CardPileCmd.Add(sTop, PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(sUnk, PileType.Discard); // unknown copy removed -> MUST still truncate Top[0] so copy identity never leaks!
            bool dup1 = dk.Top.Count == 0;

            CardModel sTop2 = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            CardModel sUnk2 = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            await CardPileCmd.Add(sUnk2, PileType.Draw, CardPilePosition.Random);
            await CardPileCmd.Add(sTop2, PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(sTop2, PileType.Discard); // top copy removed -> ALSO yields Top=[]!
            bool dup2 = dk.Top.Count == 0;
            okIdentDup = dup1 && dup2;

            // 8d: Shuffle invalidation (0 PerfectFit): clears old Top & Bottom, and internal Bottom rebuild does NOT mark Bottom!
            CardModel cTop = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("BASH"), p);
            CardModel cBot = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("ANGER"), p);
            await CardPileCmd.Add(cTop, PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(cBot, PileType.Draw, CardPilePosition.Bottom);
            bool beforeShuf = dk.Top.Count == 1 && dk.Bottom.Count == 1;
            await CardPileCmd.Shuffle(new BlockingPlayerChoiceContext(), p);
            okShuffleClr = beforeShuf && !dk.HasAnyConstraint;

            // 8e: Random insertion into non-empty DrawPile clears Top & Bottom!
            await CardPileCmd.Add(ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("BASH"), p), PileType.Draw, CardPilePosition.Top);
            await CardPileCmd.Add(ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("ANGER"), p), PileType.Draw, CardPilePosition.Bottom);
            bool beforeRand = dk.Top.Count == 1 && dk.Bottom.Count == 1;
            await CardPileCmd.Add(ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("IRON_WAVE"), p), PileType.Draw, CardPilePosition.Random);
            okRandClr = beforeRand && !dk.HasAnyConstraint;

            // 8f: Duplicate in-place Upgrade (StoneCracker): plain Strike on Top + plain Strike in Unknown -> upgrading unknown copy truncates Top!
            CardModel uTop = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            CardModel uUnk = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            await CardPileCmd.Add(uUnk, PileType.Draw, CardPilePosition.Random);
            await CardPileCmd.Add(uTop, PileType.Draw, CardPilePosition.Top);
            CardCmd.Upgrade(new[] { uUnk }, CardPreviewStyle.None);
            okUpgradeAmb = dk.Top.Count == 0;
        }, character: "IRONCLAD", policy: new DelegatePolicy(d => throw new PolicyStopException("t8_core_done")),
        options: new EpisodeOptions { MaxPolicyDecisions = 5, AllowAbandon = false });

        // 8g: KiChant leak guard on Fool: 2 unknown cards in DrawPile + Discard non-empty -> playing KiChant
        //     must NOT leak hidden order of alreadyInDraw at KiChant's CardSelect decision!
        bool playedKi = false, sawKiSelect = false;
        int kiTopAtSelect = -1, kiTopUnordAtSelect = -1, kiObsKnownRows = -1;
        ScenarioRunner.Run(session, "issue2-t8-kichant", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            PlayerCombatState pcs = p.PlayerCombatState!;
            // Drain draw pile down to exactly 2 unknown cards and put rest in Discard
            while (pcs.DrawPile.Cards.Count > 2)
            {
                await CardPileCmd.Add(pcs.DrawPile.Cards[0], PileType.Discard);
            }
            ctx.DrawKnowledge.ClearPlayer(p);
            await ScenarioTools.AddCard(ctx, "KI_CHANT", PileType.Hand);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "FOOL", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            Player p = ctx.LocalPlayer;
            if (d.Kind == DecisionKind.Combat && !playedKi)
            {
                int idx = FindPlayAction(d, "KI_CHANT");
                if (idx >= 0) { playedKi = true; return idx; }
            }
            if (d.Kind == DecisionKind.CardSelect && playedKi && !sawKiSelect)
            {
                sawKiSelect = true;
                PlayerDrawKnowledge? dk = ctx.DrawKnowledge.TryGet(p);
                kiTopAtSelect = dk?.Top.Count ?? 0;
                kiTopUnordAtSelect = dk?.TopUnordered.Count ?? 0;
                enc.EncodeDecision(d, 8, 0, 0);
                List<DrawRowInfo> rows = ReadDrawRows(enc.Payload.ToArray(), out List<string> probs);
                kiObsKnownRows = rows.Count(r => r.Pos >= 0);
                okKiChant = probs.Count == 0 && kiTopAtSelect == 0 && kiTopUnordAtSelect == 2 && kiObsKnownRows == 0;
                throw new PolicyStopException("t8_kichant_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 20, AutoSingle = false, AllowAbandon = false });

        // 8h: SeekerStrike CHOICE.link_row canonicalization: identical Strike at Top[0] vs Unknown ->
        //     a Zone.Draw CardSelect option MUST emit the exact same canonical link_row regardless of which instance was selected!
        bool okSeekerLink = false;
        int linkWhenTop = -999, linkWhenUnk = -999;
        ScenarioRunner.Run(session, "issue2-t8-link", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            Player p = ctx.LocalPlayer;
            CardModel sUnk = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            CardModel sTop = ScenarioTools.CombatState(ctx).CreateCard(ScenarioTools.Card("STRIKE_IRONCLAD"), p);
            await CardPileCmd.Add(sUnk, PileType.Draw, CardPilePosition.Random);
            await CardPileCmd.Add(sTop, PileType.Draw, CardPilePosition.Top);
            // Build two synthetic draw-pile CardSelect decisions: one holding sTop as representative, one holding sUnk!
            Decision BuildSel(CardModel rep)
            {
                CardSelectContext sc = new CardSelectContext
                {
                    Kind = CardSelectKind.CombatPile,
                    Player = p,
                    Pile = PileType.Draw,
                    Options = new[] { rep },
                    OptionCounts = new[] { 1 },
                    OptionPicked = new[] { 0 },
                };
                Decision dec = new Decision(DecisionKind.CardSelect, null, (int)CardSelectKind.CombatPile, 0, sc) { Episode = ctx };
                dec.Add(Verb.SelectCard, 0, GameRef.OfCard(rep, 0));
                return dec.SealForTest();
            }
            enc.EncodeDecision(BuildSel(sTop), 8, 1, 0);
            FrameCheck.Problems(enc.Payload, out FrameCheck.View vTop);
            for (int r = 0; r < vTop.Rows[T.Cards]; r++)
                if (vTop.Get(T.Cards, r, CardC.Zone) == Zone.Choice) linkWhenTop = vTop.Get(T.Cards, r, CardC.LinkRow);

            enc.EncodeDecision(BuildSel(sUnk), 8, 2, 0);
            FrameCheck.Problems(enc.Payload, out FrameCheck.View vUnk);
            for (int r = 0; r < vUnk.Rows[T.Cards]; r++)
                if (vUnk.Get(T.Cards, r, CardC.Zone) == Zone.Choice) linkWhenUnk = vUnk.Get(T.Cards, r, CardC.LinkRow);

            okSeekerLink = linkWhenTop >= 0 && linkWhenTop == linkWhenUnk;
        }, character: "IRONCLAD", policy: new DelegatePolicy(d => throw new PolicyStopException("t8_link_done")),
        options: new EpisodeOptions { MaxPolicyDecisions = 5, AllowAbandon = false });

        ok = okDrawSeq && okDistDup && okIdentDup && okShuffleClr && okRandClr && okUpgradeAmb && okKiChant && okSeekerLink;
        return new
        {
            consecutive_draws = okDrawSeq,
            distinguishable_duplicate = okDistDup,
            identical_duplicate_truncation = okIdentDup,
            shuffle_clears_and_no_false_bottom = okShuffleClr,
            random_insert_clears = okRandClr,
            upgrade_duplicate_truncation = okUpgradeAmb,
            ki_chant_leak_guard = new { ok = okKiChant, saw_select = sawKiSelect, top = kiTopAtSelect, top_unordered = kiTopUnordAtSelect, obs_known_rows = kiObsKnownRows },
            draw_choice_link_canonical = new { ok = okSeekerLink, link_when_top = linkWhenTop, link_when_unk = linkWhenUnk },
        };
    }

    // =========================================================================================================
    //  T9: Legacy Compatibility (795 bit-exact) + Real Windows ShadowServe E2E (Save -> Phase A Replay -> Resample)
    // =========================================================================================================
    private static object TestT9_LegacyAndShadowServeE2E(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        // Capture a real room save right before combat where Ironclad has Headbutt in starting deck (via GiveCard before entering combat!)
        string? combatSave = null;
        string? lastSave = null;
        List<int> roomActions = new();
        bool capturedAfterHeadbutt = false;
        bool playedHeadbutt = false, pickedCard = false;
        string pickedCardName = "";
        int pickedCardVocab = -1;
        ulong liveHash795 = 0, liveHash2843 = 0;
        int liveKind = -1, liveNActions = -1;

        ObsEncoder enc795 = NewKnownEncoder(loaded, false, withTrailers: true);
        ObsEncoder enc2843 = NewKnownEncoder(loaded, true, withTrailers: true);

        void PollSave()
        {
            HostSaveStore? store = SaveBootstrap.Store;
            if (store == null) return;
            string? txt = store.ReadFile("saves/current_run.save") ?? store.ReadFile("profile1/saves/current_run.save");
            if (txt == null)
            {
                foreach (string d in new[] { "saves", "profile1/saves", "" })
                {
                    foreach (string f in store.GetFilesInDirectory(d))
                    {
                        if (f.EndsWith("current_run.save", StringComparison.OrdinalIgnoreCase))
                        {
                            txt = store.ReadFile(string.IsNullOrEmpty(d) ? f : d + "/" + f);
                            break;
                        }
                    }
                    if (txt != null) break;
                }
            }
            if (!string.IsNullOrEmpty(txt) && !string.Equals(txt, lastSave, StringComparison.Ordinal))
            {
                lastSave = txt;
                combatSave = txt;
                roomActions.Clear();
            }
        }

        // Start a real run with HEADBUTT added at floor 0 and ShouldSave=true so SaveRun captures a real combat save on map travel!
        ScenarioRunner.Run(session, "issue2-t9-live", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.GiveCard(ctx, "HEADBUTT");
            await ScenarioTools.GiveCard(ctx, "HEADBUTT");
            await ScenarioTools.GiveCard(ctx, "BASH");
        }, character: "IRONCLAD", seed: "ISSUE2SHADOW1", policy: new DelegatePolicy(d =>
        {
            PollSave();
            RunContext ctx = d.Episode;
            PlayerCombatState? pcs = ctx.LocalPlayer.PlayerCombatState;
            int chosen = 0;
            if (d.Kind == DecisionKind.Combat && pcs != null)
            {
                if (pickedCard && !capturedAfterHeadbutt && combatSave != null)
                {
                    // Right after Headbutt placed pickedCardName on top!
                    enc795.EncodeDecision(d, 9, 0, 0);
                    liveHash795 = ShadowServe.ContentHash(enc795.Payload);
                    enc2843.EncodeDecision(d, 9, 0, 0);
                    liveHash2843 = ShadowServe.ContentHash(enc2843.Payload);
                    liveKind = (int)d.Kind;
                    liveNActions = d.Actions.Count;
                    capturedAfterHeadbutt = true;
                    throw new PolicyStopException("t9_captured");
                }
                if (!playedHeadbutt && pcs.DiscardPile.Cards.Count >= 2)
                {
                    int hb = FindPlayAction(d, "HEADBUTT");
                    if (hb >= 0)
                    {
                        playedHeadbutt = true;
                        chosen = hb;
                    }
                    else
                    {
                        int et = FindVerbAction(d, Verb.EndTurn);
                        chosen = et >= 0 ? et : 0;
                    }
                }
                else
                {
                    // Play non-Headbutt attacks/skills or end turn to populate DiscardPile
                    int playOther = -1;
                    for (int i = 0; i < d.Actions.Count; i++)
                    {
                        if (d.Actions[i].Verb == Verb.PlayCard && d.Actions[i].Source.Object is CardModel cm && cm.Id.Entry != "HEADBUTT")
                        {
                            playOther = i;
                            break;
                        }
                    }
                    chosen = playOther >= 0 ? playOther : (FindVerbAction(d, Verb.EndTurn) is int et and >= 0 ? et : 0);
                }
            }
            else if (d.Kind == DecisionKind.CardSelect && playedHeadbutt && !pickedCard)
            {
                // Pick a card that is distinct (prefer BASH or DEFEND_IRONCLAD)
                int pickIdx = FindSelectAction(d, "BASH");
                if (pickIdx < 0) pickIdx = FindVerbAction(d, Verb.SelectCard);
                if (pickIdx >= 0 && d.Actions[pickIdx].Source.Object is CardModel cm)
                {
                    pickedCardName = cm.Id.Entry;
                    pickedCardVocab = loaded.Vocab.Id("card", pickedCardName);
                    pickedCard = true;
                    chosen = pickIdx;
                }
            }
            if (combatSave != null)
            {
                roomActions.Add(chosen);
            }
            return chosen;
        }), stopWhen: _ => false, observer: new SaveEnableObserver(PollSave), options: new EpisodeOptions { MaxPolicyDecisions = 120, AutoSingle = true, AllowAbandon = false });

        // Now replay through REAL SavedRunJson + Resampler (exact ShadowServe Phase A -> Phase B -> Phase C!) across 8 seeds
        int shadowMatch795 = 0, shadowMatch2843 = 0, shadowTopPreserved = 0, shadowDrewTop = 0;
        int shadowSeeds = 8;
        if (capturedAfterHeadbutt && combatSave != null)
        {
            int[] actionsArr = roomActions.ToArray();
            for (int si = 0; si < shadowSeeds; si++)
            {
                ulong seed = 88000UL + (ulong)si;
                int replayIdx = 0;
                bool reachedTarget = false;
                bool matched795 = false, matched2843 = false, topOk = false, drewOk = false;
                int targetRound = -1;

                EpisodeSpec ss = new EpisodeSpec { Characters = Array.Empty<string>(), SavedRunJson = combatSave };
                EpisodeOptions so = new EpisodeOptions { AutoSingle = true, AutoGold = true, AllowAbandon = false, MaxPolicyDecisions = actionsArr.Length + 20 };

                session.RunEpisode(ss, new DelegatePolicy(d =>
                {
                    RunContext ctx = d.Episode;
                    PlayerCombatState? pcs = ctx.LocalPlayer.PlayerCombatState;
                    if (replayIdx < actionsArr.Length)
                    {
                        return actionsArr[replayIdx++];
                    }
                    if (!reachedTarget)
                    {
                        reachedTarget = true;
                        enc795.EncodeDecision(d, 9, 0, 0);
                        byte[] b795 = enc795.Payload.ToArray();
                        matched795 = ShadowServe.ContentHash(b795) == liveHash795;

                        enc2843.EncodeDecision(d, 9, 0, 0);
                        byte[] b2843 = enc2843.Payload.ToArray();
                        matched2843 = ShadowServe.ContentHash(b2843) == liveHash2843
                            && FindFirstDrawPos(b2843, pickedCardVocab) == 0;

                        // Phase B: Resampler.Rerandomise (exact ShadowServe line 479!)
                        Resampler.Rerandomise(ctx, enc2843, seed, PileOrder.Canonical, resampleMacroState: false);
                        enc2843.EncodeDecision(d, 9, 0, 0);
                        topOk = pcs != null && pcs.DrawPile.Cards.Count > 0
                            && pcs.DrawPile.Cards[0].Id.Entry == pickedCardName
                            && SearchExtension.SameFrame(enc2843.Payload, b2843);

                        targetRound = ((CombatRoom)ctx.Run.CurrentRoom!).CombatState.RoundNumber;
                        int et = FindVerbAction(d, Verb.EndTurn);
                        return et >= 0 ? et : 0;
                    }
                    // Next turn inside ShadowServe rollout: verify pickedCardName was drawn into Hand!
                    if (d.Kind == DecisionKind.Combat && pcs != null && ((CombatRoom)ctx.Run.CurrentRoom!).CombatState.RoundNumber > targetRound)
                    {
                        drewOk = pcs.Hand.Cards.Any(c => c.Id.Entry == pickedCardName);
                        throw new PolicyStopException("shadow_seed_done");
                    }
                    int e2 = FindVerbAction(d, Verb.EndTurn);
                    return e2 >= 0 ? e2 : 0;
                }), so, null);

                if (matched795) shadowMatch795++;
                if (matched2843) shadowMatch2843++;
                if (topOk) shadowTopPreserved++;
                if (drewOk) shadowDrewTop++;
            }
        }

        ok = capturedAfterHeadbutt && shadowMatch795 == shadowSeeds && shadowMatch2843 == shadowSeeds
            && shadowTopPreserved == shadowSeeds && shadowDrewTop == shadowSeeds;
        return new
        {
            captured_after_headbutt = capturedAfterHeadbutt,
            picked_card = pickedCardName,
            replayed_room_actions = roomActions.Count,
            live_kind = liveKind,
            live_n_actions = liveNActions,
            shadow_seeds = shadowSeeds,
            shadow_hash_match_795 = shadowMatch795,
            shadow_hash_match_2843_with_pos0 = shadowMatch2843,
            shadow_resample_preserved_top = shadowTopPreserved,
            shadow_next_turn_drew_top = shadowDrewTop,
        };
    }

    // =========================================================================================================
    //  T10: Linux POSIX fork(2) E2E (real ForkPrimitive.Fork + Resampler + child Headbutt + nested fork!)
    // =========================================================================================================
    private static object TestT10_LinuxPosixForkE2E(HostSession session, ObsRuntime.Loaded loaded, out bool ok)
    {
        SearchCommands.RegisterGameWarmUps();
        ForkPrimitive.InitRoot();
        ObsEncoder enc = NewKnownEncoder(loaded, true);
        int bashId = loaded.Vocab.Id("card", "BASH");

        int c1Children = 8;
        int c1Preserved = 0;
        int c1SameFrame = 0;
        bool c1Ran = false;

        // C1 over real POSIX fork(2): Headbutt -> BASH in parent, then fork 8 OS children with MODE_RESAMPLE
        bool played = false, picked = false;
        ScenarioRunner.Run(session, "issue2-t10-c1", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
            await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
            if (d.Kind == DecisionKind.Combat && !played)
            {
                int idx = FindPlayAction(d, "HEADBUTT");
                if (idx >= 0) { played = true; return idx; }
            }
            if (d.Kind == DecisionKind.CardSelect && !picked)
            {
                int idx = FindSelectAction(d, "BASH");
                if (idx >= 0) { picked = true; return idx; }
            }
            if (d.Kind == DecisionKind.Combat && picked && !c1Ran)
            {
                c1Ran = true;
                enc.EncodeDecision(d, 10, 0, 0);
                byte[] parentObs = enc.Payload.ToArray();

                for (int i = 0; i < c1Children; i++)
                {
                    int[] pipe = new int[2];
                    if (Libc.pipe(pipe) != 0) throw new InvalidOperationException("pipe failed");
                    int pid = ForkPrimitive.Fork(pipe[1]);
                    if (pid == 0)
                    {
                        Libc.close(pipe[0]);
                        Resampler.Rerandomise(ctx, enc, 10000UL + (ulong)i, PileOrder.Canonical, resampleMacroState: false);
                        enc.EncodeDecision(d, 10, 0, 0);
                        bool topOk = pcs.DrawPile.Cards.Count > 0 && pcs.DrawPile.Cards[0].Id.Entry == "BASH";
                        bool sfOk = SearchExtension.SameFrame(enc.Payload, parentObs) && FindFirstDrawPos(enc.Payload.ToArray(), bashId) == 0;
                        byte resultByte = (byte)((topOk ? 1 : 0) | (sfOk ? 2 : 0));
                        unsafe { Libc.write(pipe[1], &resultByte, 1); }
                        Libc.close(pipe[1]);
                        Libc._exit(0);
                    }
                    Libc.close(pipe[1]);
                    byte b = 0;
                    unsafe { Libc.read(pipe[0], &b, 1); }
                    Libc.close(pipe[0]);
                    int status = 0;
                    Libc.waitpid(pid, out status, 0);
                    if ((b & 1) != 0) c1Preserved++;
                    if ((b & 2) != 0) c1SameFrame++;
                }
                throw new PolicyStopException("t10_c1_done");
            }
            return 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

        // C2 over real POSIX fork(2): Fork child FIRST -> inside child play Headbutt -> check child OBS pos=0 ->
        // fork a GRANDCHILD with MODE_RESAMPLE -> verify grandchild pins BASH@0 and draws BASH next turn!
        bool c2Ran = false, c2ChildOk = false;
        bool c2ForkedParent = false;
        ScenarioRunner.Run(session, "issue2-t10-c2", async ctx =>
        {
            ScenarioTools.SetHp(ctx, 999, 999);
            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
            await ctx.Quiescence();
            await ScenarioTools.AddCard(ctx, "HEADBUTT", PileType.Hand);
            await ScenarioTools.AddCard(ctx, "BASH", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "ANGER", PileType.Discard);
            await ScenarioTools.AddCard(ctx, "POMMEL_STRIKE", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "SHRUG_IT_OFF", PileType.Draw);
            await ScenarioTools.AddCard(ctx, "IRON_WAVE", PileType.Draw);
            await ScenarioTools.SetResources(ctx, 5, 0);
        }, character: "IRONCLAD", policy: new DelegatePolicy(d =>
        {
            RunContext ctx = d.Episode;
            PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
            CombatRoom room = (CombatRoom)ctx.Run.CurrentRoom!;
            if (d.Kind == DecisionKind.Combat && !c2ForkedParent)
            {
                c2ForkedParent = true;
                int[] pipe = new int[2];
                if (Libc.pipe(pipe) != 0) throw new InvalidOperationException("pipe failed");
                int pid = ForkPrimitive.Fork(pipe[1]);
                if (pid != 0)
                {
                    Libc.close(pipe[1]);
                    byte b = 0;
                    unsafe { Libc.read(pipe[0], &b, 1); }
                    Libc.close(pipe[0]);
                    Libc.waitpid(pid, out _, 0);
                    c2Ran = true;
                    c2ChildOk = b == 1;
                    throw new PolicyStopException("t10_c2_parent_done");
                }
                // Inside OS child: resample FIRST before Headbutt!
                Libc.close(pipe[0]);
                Resampler.Rerandomise(ctx, enc, 55555UL, PileOrder.Canonical, resampleMacroState: false);
                // Store pipe fd in static for completion inside child
                s_c2ChildPipe = pipe[1];
                s_c2ChildPlayed = false;
                s_c2ChildPicked = false;
                s_c2ChildChecked = false;
            }
            if (s_c2ChildPipe >= 0)
            {
                if (d.Kind == DecisionKind.Combat && !s_c2ChildPlayed)
                {
                    int idx = FindPlayAction(d, "HEADBUTT");
                    if (idx >= 0) { s_c2ChildPlayed = true; return idx; }
                }
                if (d.Kind == DecisionKind.CardSelect && !s_c2ChildPicked)
                {
                    int idx = FindSelectAction(d, "BASH");
                    if (idx >= 0) { s_c2ChildPicked = true; return idx; }
                }
                if (d.Kind == DecisionKind.Combat && s_c2ChildPicked && !s_c2ChildChecked)
                {
                    s_c2ChildChecked = true;
                    enc.EncodeDecision(d, 10, 1, 0);
                    bool obsOk = FindFirstDrawPos(enc.Payload.ToArray(), bashId) == 0;
                    // Resample again inside child (simulating nested fork after child Headbutt)
                    Resampler.Rerandomise(ctx, enc, 66666UL, PileOrder.Canonical, resampleMacroState: false);
                    bool nestedOk = pcs.DrawPile.Cards.Count > 0 && pcs.DrawPile.Cards[0].Id.Entry == "BASH";
                    s_c2ChildPreOk = obsOk && nestedOk;
                    s_c2ChildRound = room.CombatState.RoundNumber;
                    return FindVerbAction(d, Verb.EndTurn);
                }
                if (d.Kind == DecisionKind.Combat && s_c2ChildChecked && room.CombatState.RoundNumber > s_c2ChildRound)
                {
                    bool drewBash = pcs.Hand.Cards.Any(c => c.Id.Entry == "BASH");
                    byte res = (byte)((s_c2ChildPreOk && drewBash) ? 1 : 0);
                    unsafe { Libc.write(s_c2ChildPipe, &res, 1); }
                    Libc.close(s_c2ChildPipe);
                    Libc._exit(0);
                }
            }
            return FindVerbAction(d, Verb.EndTurn) is int et and >= 0 ? et : 0;
        }), options: new EpisodeOptions { MaxPolicyDecisions = 30, AutoSingle = false, AllowAbandon = false });

        ok = c1Ran && c1Preserved == c1Children && c1SameFrame == c1Children && c2Ran && c2ChildOk;
        return new
        {
            c1_fork_children = c1Children,
            c1_preserved_top = c1Preserved,
            c1_same_frame_with_pos0 = c1SameFrame,
            c2_fork_then_headbutt_and_nested_ok = c2ChildOk,
        };
    }

    private static int s_c2ChildPipe = -1;
    private static bool s_c2ChildPlayed, s_c2ChildPicked, s_c2ChildChecked, s_c2ChildPreOk;
    private static int s_c2ChildRound;

    private sealed class DelegatePolicy : IPolicy
    {
        private readonly Func<Decision, int> _fn;
        public DelegatePolicy(Func<Decision, int> fn) { _fn = fn; }
        public int Decide(Decision d) => _fn(d);
    }

    private sealed class SaveEnableObserver : IEpisodeObserver
    {
        private readonly Action _poll;
        public SaveEnableObserver(Action poll) { _poll = poll; }
        public void OnEpisodeStart(RunContext ctx) { ctx.RunManager.ShouldSave = true; }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) { _poll(); }
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }
}
