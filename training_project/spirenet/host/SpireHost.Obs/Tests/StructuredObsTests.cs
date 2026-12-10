using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Saves.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Regression and fairness tests for STRUCT_REF (trailer table 20, ResetFlag.StructuredRefs = 1 &lt;&lt; 12,
/// host/README.md, "Observation options") and AoE per-target VARS verification:
///   1. Wire plumbing + ProtocolServer RESET bit 12 + OFF byte-for-byte parity (N_TABLES=16, no table 20)
///   2. TheFutureOfPotions: Role=1 OptionRewardCardType (language-independent, preserves potion refs &amp; actions)
///   3. Orobas / SeaGlass: Role=2 OptionCharacter + Role=3 RelicCharacter (all 6 characters + null/unassigned)
///   4. Powers: Role=4 PowerCard for SwipePower (two enemies with distinct stolen cards, upgrades &amp; enchantments)
///      and NightmarePower (selected card, upgrades &amp; enchantments, plus null cases)
///   5. PaelsTooth: Role=5 RelicStoredCard unordered multiset across the 4 tooth-evidence combinations, mixed
///      upgrades/enchantments, AND strict fairness permutation invariance
///   6. AoE per-enemy previews: Flak Cannon emits per-target VARS when damage differs across hittable enemies
/// </summary>
public static class StructuredObsTests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private sealed class SnapshotObserver : IEpisodeObserver
    {
        public Action<RunContext, Decision>? On;

        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) => On?.Invoke(ctx, decision);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private sealed class FirstActionPolicy : IPolicy
    {
        public int Decide(Decision d) => 0;
    }

    private readonly record struct StructRefRow(int OwnerTable, int OwnerRow, int Role, int VocabId, int UpgradeLevel, int EnchantId, int Count);

    private static (byte[] off, byte[] on, FrameCheck.View vOff, FrameCheck.View vOn, List<StructRefRow> srefs, bool sideEffect, bool exactMismatch, List<string> problems)
        EncodePair(ObsRuntime.Loaded l, RunContext ctx, Decision d, int baseFlags = ResetFlag.Default)
    {
        ObsEncoder encOff = ObsRuntime.NewEncoder(l);
        encOff.Options = EncoderOptions.FromResetFlags(baseFlags & ~ResetFlag.StructuredRefs, 0, -1);

        ObsEncoder encOn = ObsRuntime.NewEncoder(l);
        encOn.Options = EncoderOptions.FromResetFlags(baseFlags | ResetFlag.StructuredRefs, 0, -1);

        ObsEncoder encRef = ObsRuntime.NewEncoder(l);
        encRef.Options = encOn.Options.Clone();
        encRef.Options.ExactGameCalls = true;

        ulong sig0 = DeepSignature.Compute(ctx.Run);
        encOff.EncodeDecision(d, 1, 0, 0);
        byte[] bOff = encOff.Payload.ToArray();
        ulong sig1 = DeepSignature.Compute(ctx.Run);

        encOn.EncodeDecision(d, 1, 0, 0);
        byte[] bOn = encOn.Payload.ToArray();
        ulong sig2 = DeepSignature.Compute(ctx.Run);

        encRef.EncodeDecision(d, 1, 0, 0);
        byte[] bRef = encRef.Payload.ToArray();

        List<string> probs = new List<string>();
        List<string> pOffList = FrameCheck.Problems(bOff, out FrameCheck.View vOff);
        foreach (string p in pOffList)
        {
            probs.Add("OFF: " + p);
        }
        List<string> pOnList = FrameCheck.Problems(bOn, out FrameCheck.View vOn);
        foreach (string p in pOnList)
        {
            probs.Add("ON: " + p);
        }

        List<StructRefRow> rows = new List<StructRefRow>();
        if (vOn.HasStructRef)
        {
            for (int r = 0; r < vOn.StructRefRows; r++)
            {
                rows.Add(new StructRefRow(
                    vOn.GetStructRef(r, StructRefC.OwnerTable),
                    vOn.GetStructRef(r, StructRefC.OwnerRow),
                    vOn.GetStructRef(r, StructRefC.Role),
                    vOn.GetStructRef(r, StructRefC.VocabId),
                    vOn.GetStructRef(r, StructRefC.UpgradeLevel),
                    vOn.GetStructRef(r, StructRefC.EnchantId),
                    vOn.GetStructRef(r, StructRefC.Count)));
            }
        }

        return (bOff, bOn, vOff, vOn, rows, sig0 != sig1 || sig1 != sig2, !EncodeChecker.SameIgnoringHostUs(bOn, bRef), probs);
    }

    private static bool SameV1Prefix(byte[] off, byte[] on, int expectedExtraTables)
    {
        // When only ResetFlag.StructuredRefs is added on top of baseFlags, bytes [0, off.Length) must match
        // identically except Hd.FrameBytes, Hd.NTables (+expectedExtraTables), and Hd.HostUs.
        if (on.Length < off.Length + SchemaV1.DirStride * 4)
        {
            return false;
        }
        if (ScriptTransport.Word(on, Hd.NTables) != ScriptTransport.Word(off, Hd.NTables) + expectedExtraTables)
        {
            return false;
        }
        for (int i = 0; i < off.Length; i++)
        {
            int w = i / 4;
            if (w == Hd.FrameBytes || w == Hd.NTables || w == Hd.HostUs)
            {
                continue;
            }
            if (off[i] != on[i])
            {
                return false;
            }
        }
        return true;
    }

    public static object Run(HostSession session, ObsRuntime.Loaded l, out bool ok)
    {
        List<string> fails = new List<string>();
        Dictionary<string, object> facts = new Dictionary<string, object>();

        void Check(bool cond, string msg)
        {
            if (!cond)
            {
                fails.Add(msg);
            }
        }

        // ---- 0. Vocab & Catalog hashes unchanged ----
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash 0x{l.Vocab.Hash:X8} != 0x{ExpectedVocabHash:X8}");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash 0x{l.CatalogHash:X8} != 0x{ExpectedCatalogHash:X8}");

        // ---- 1. ProtocolServer bit 12 (ResetFlag.StructuredRefs = 4096) ----
        {
            int ironclad = l.Vocab.Id("character", "IRONCLAD");
            int phase = 0;
            byte[]? frameOff = null, frameOn = null, frameAll = null, termOn = null;
            ScriptTransport t = new ScriptTransport(tr =>
            {
                byte[]? last = tr.Last;
                switch (phase++)
                {
                    case 0:
                        return ScriptTransport.Reset(ironclad, 0, SeedCodec.Encode("STRUCTOBS001"), flags: ResetFlag.Default);
                    case 1:
                        frameOff = last;
                        return ScriptTransport.Reset(ironclad, 0, SeedCodec.Encode("STRUCTOBS001"), flags: ResetFlag.Default | ResetFlag.StructuredRefs);
                    case 2:
                        frameOn = last;
                        return ScriptTransport.Reset(ironclad, 0, SeedCodec.Encode("STRUCTOBS001"), flags: ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc | ResetFlag.StructuredRefs, maxDecisions: 1);
                    case 3:
                        frameAll = last;
                        return ScriptTransport.Step(ScriptTransport.StepOf(last!), 0);
                    case 4:
                        termOn = last;
                        return ScriptTransport.Reset(ironclad, 0, SeedCodec.Encode("STRUCTOBS001"), flags: ResetFlag.Default | (1 << 25));
                    case 5:
                        Check(last != null && ScriptTransport.Msg(last) == MsgType.Error && ScriptTransport.GlobalOf(last, 0) == ErrorCode.BadMessage,
                            "protocol: undefined bit 25 must be rejected");
                        return ScriptTransport.Quit();
                    default:
                        return null;
                }
            });
            ProtocolServer server = new ProtocolServer(session, t, ObsRuntime.NewEncoder(l), new ServeOptions());
            Check(server.Serve() == 0, "protocol: server exited cleanly");
            Check(frameOff != null && frameOn != null && frameAll != null && termOn != null, "protocol: captured all frames");
            if (frameOff != null && frameOn != null && frameAll != null && termOn != null)
            {
                List<string> pOff = FrameCheck.Problems(frameOff, out FrameCheck.View vOff);
                List<string> pOn = FrameCheck.Problems(frameOn, out FrameCheck.View vOn);
                List<string> pAll = FrameCheck.Problems(frameAll, out FrameCheck.View vAll);
                List<string> pTerm = FrameCheck.Problems(termOn, out FrameCheck.View vTerm);
                Check(pOff.Count == 0 && !vOff.HasStructRef && vOff.H(Hd.NTables) == 16, $"protocol OFF frame invalid: {string.Join("; ", pOff)}");
                Check(pOn.Count == 0 && vOn.HasStructRef && vOn.H(Hd.NTables) == 17, $"protocol ON frame invalid: {string.Join("; ", pOn)}");
                Check(pAll.Count == 0 && vAll.HasStructRef && vAll.H(Hd.NTables) == 21, $"protocol Forecast+Calc+StructRef frame invalid: {string.Join("; ", pAll)}");
                Check(pTerm.Count == 0 && vTerm.HasStructRef && vTerm.H(Hd.NTables) == 21, $"protocol TERMINAL frame invalid: {string.Join("; ", pTerm)}");
                // Same seed + step 0: bytes [0, off.Length) must match except FrameBytes, NTables, EpisodeId, HostUs
                bool prefixMatch = frameOn.Length >= frameOff.Length + 20;
                for (int i = 0; prefixMatch && i < frameOff.Length; i++)
                {
                    int w = i / 4;
                    if (w is Hd.FrameBytes or Hd.NTables or Hd.EpisodeId or Hd.HostUs) continue;
                    prefixMatch = frameOff[i] == frameOn[i];
                }
                Check(prefixMatch, "protocol: ON frame v1 prefix differs from OFF frame");
                facts["protocol"] = new { off_tables = vOff.H(Hd.NTables), on_tables = vOn.H(Hd.NTables), all_tables = vAll.H(Hd.NTables), term_tables = vTerm.H(Hd.NTables) };
            }
        }

        // ---- 2. TheFutureOfPotions (Role=1 OptionRewardCardType) ----
        {
            bool captured = false;
            List<string> expectedTypes = new List<string>();
            List<string> gotTypes = new List<string>();
            SnapshotObserver obs = new SnapshotObserver
            {
                On = (ctx, d) =>
                {
                    if (captured || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not TheFutureOfPotions fop)
                    {
                        return;
                    }
                    captured = true;
                    var res = EncodePair(l, ctx, d, ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc);
                    Check(res.problems.Count == 0, "TheFutureOfPotions FrameCheck: " + string.Join("; ", res.problems));
                    Check(!res.sideEffect && !res.exactMismatch, "TheFutureOfPotions side effect or exact mismatch");
                    Check(SameV1Prefix(res.off, res.on, 1), "TheFutureOfPotions: ON alters v1/forecast/calc bytes");
                    List<PotionModel> potions = fop.Owner!.Potions.ToList();
                    int nOpt = Math.Min(3, potions.Count);
                    Check(nOpt == 3, $"TheFutureOfPotions expected 3 potion options, got {nOpt}");
                    List<StructRefRow> role1 = res.srefs.Where(r => r.Role == StructRefRole.OptionRewardCardType).ToList();
                    Check(role1.Count == nOpt, $"TheFutureOfPotions expected {nOpt} OptionRewardCardType rows, got {role1.Count}");
                    for (int i = 0; i < nOpt && i < role1.Count; i++)
                    {
                        CardType ct = fop._cardTypes![potions[i]];
                        string wantName = ct.ToString();
                        string gotName = l.Vocab["enum:CardType"].Entries[role1[i].VocabId];
                        expectedTypes.Add(wantName);
                        gotTypes.Add(gotName);
                        Check(role1[i].OwnerTable == T.Options && role1[i].OwnerRow == i && wantName == gotName && role1[i].UpgradeLevel == 0 && role1[i].EnchantId == 0 && role1[i].Count == 1,
                            $"TheFutureOfPotions opt {i}: want {wantName} got {gotName} row={role1[i]}");
                    }
                    // Verify potion refs & actions preserved identically
                    Check(res.vOff.Rows[T.Options] == res.vOn.Rows[T.Options] && res.vOff.Rows[T.Refs] == res.vOn.Rows[T.Refs] && res.vOff.Rows[T.Actions] == res.vOn.Rows[T.Actions],
                        "TheFutureOfPotions: option/ref/action row counts changed");
                },
            };
            EpisodeResult er = ScenarioRunner.Run(session, "struct-obs-fop", async ctx =>
            {
                // Give two identical potions + one rare potion to prove per-instance mapping works even with duplicate PotionIds
                await ScenarioTools.GivePotion(ctx, "FIRE_POTION");
                await ScenarioTools.GivePotion(ctx, "FIRE_POTION");
                await ScenarioTools.GivePotion(ctx, "DUPLICATOR");
                await ScenarioTools.JumpToEvent(ctx, "THE_FUTURE_OF_POTIONS");
            }, character: "IRONCLAD", policy: new FirstActionPolicy(), stopWhen: _ => captured,
                options: new EpisodeOptions { MaxPolicyDecisions = 20 }, observer: obs);
            Check(er.Abort == null && captured, $"TheFutureOfPotions scenario failed (abort={er.Abort?.Signature})");
            facts["future_of_potions"] = new { expected = expectedTypes, got = gotTypes };
        }

        // ---- 3. Orobas / SeaGlass (Role=2 OptionCharacter + Role=3 RelicCharacter; all 6 chars + null) ----
        {
            string[] charNames = { "FOOL", "NECROBINDER", "IRONCLAD", "REGENT", "DEFECT", "SILENT" };
            List<object> glassChecks = new List<object>();
            bool captured = false;
            SnapshotObserver obs = new SnapshotObserver
            {
                On = (ctx, d) =>
                {
                    if (captured || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not Orobas)
                    {
                        return;
                    }
                    captured = true;
                    // Build a controlled EventContext option with SeaGlass across every character + null/unassigned
                    int seaGlassRelicId = l.Vocab.Id("relic", "SEA_GLASS");
                    foreach (string? cname in charNames.Append<string?>(null))
                    {
                        SeaGlass sg = (SeaGlass)ModelDb.Relic<SeaGlass>().ToMutable();
                        if (cname != null)
                        {
                            CharacterModel cm = ScenarioTools.Find(ModelDb.AllCharacters, cname);
                            sg.CharacterId = cm.Id;
                        }
                        // Replace option 0's relic in context view only (restore afterwards!)
                        RelicModel? savedRelic = ec.Options[0].Relic;
                        ec.Options[0].Relic = sg;
                        try
                        {
                            var res = EncodePair(l, ctx, d);
                            Check(res.problems.Count == 0, $"SeaGlass({cname ?? "null"}) FrameCheck: " + string.Join("; ", res.problems));
                            Check(!res.sideEffect && !res.exactMismatch, $"SeaGlass({cname ?? "null"}) side effect or exact mismatch");
                            Check(SameV1Prefix(res.off, res.on, 1), $"SeaGlass({cname ?? "null"}) ON alters v1 bytes");
                            int optRefTable = res.vOn.Get(T.Options, 0, OptionC.RefTable);
                            int optRefRow = res.vOn.Get(T.Options, 0, OptionC.RefRow);
                            Check(optRefTable == T.Relics && res.vOn.Get(T.Relics, optRefRow, RelicC.RelicId) == seaGlassRelicId,
                                $"SeaGlass({cname ?? "null"}) relic ID not preserved");
                            List<StructRefRow> optChars = res.srefs.Where(r => r.Role == StructRefRole.OptionCharacter && r.OwnerRow == 0).ToList();
                            List<StructRefRow> relChars = res.srefs.Where(r => r.Role == StructRefRole.RelicCharacter && r.OwnerRow == optRefRow).ToList();
                            if (cname == null)
                            {
                                Check(optChars.Count == 0 && relChars.Count == 0, $"SeaGlass(null) expected 0 char refs, got opt={optChars.Count} rel={relChars.Count}");
                                glassChecks.Add(new { character = (string?)null, opt_refs = optChars.Count, rel_refs = relChars.Count });
                            }
                            else
                            {
                                int wantCharId = l.Vocab.Id("character", cname);
                                Check(optChars.Count == 1 && optChars[0].VocabId == wantCharId && optChars[0].OwnerTable == T.Options && optChars[0].Count == 1,
                                    $"SeaGlass({cname}) OptionCharacter mismatch");
                                Check(relChars.Count == 1 && relChars[0].VocabId == wantCharId && relChars[0].OwnerTable == T.Relics && relChars[0].Count == 1,
                                    $"SeaGlass({cname}) RelicCharacter mismatch");
                                glassChecks.Add(new { character = cname, opt_char = l.Vocab["character"].Entries[optChars[0].VocabId], rel_char = l.Vocab["character"].Entries[relChars[0].VocabId] });
                            }
                        }
                        finally
                        {
                            ec.Options[0].Relic = savedRelic;
                        }
                    }

                    // Also test owned SeaGlass relic row (Role=3 RelicCharacter)
                    SeaGlass owned = (SeaGlass)ModelDb.Relic<SeaGlass>().ToMutable();
                    owned._owner = ctx.LocalPlayer;
                    owned.CharacterId = ScenarioTools.Find(ModelDb.AllCharacters, "NECROBINDER").Id;
                    List<RelicModel> relics = ctx.LocalPlayer._relics;
                    relics.Add(owned);
                    try
                    {
                        var res = EncodePair(l, ctx, d);
                        Check(res.problems.Count == 0 && !res.sideEffect, "Owned SeaGlass FrameCheck/sideEffect failed");
                        int wantCharId = l.Vocab.Id("character", "NECROBINDER");
                        int ownedRelicRow = relics.Count - 1;
                        bool foundOwned = res.srefs.Any(r => r.OwnerTable == T.Relics && r.OwnerRow == ownedRelicRow && r.Role == StructRefRole.RelicCharacter && r.VocabId == wantCharId);
                        Check(foundOwned, "Owned SeaGlass missing RelicCharacter STRUCT_REF");
                    }
                    finally
                    {
                        relics.RemoveAt(relics.Count - 1);
                    }
                },
            };
            EpisodeResult er = ScenarioRunner.Run(session, "struct-obs-orobas", async ctx =>
            {
                await ScenarioTools.JumpToEvent(ctx, ModelDb.Event<Orobas>());
            }, character: "SILENT", policy: new FirstActionPolicy(), stopWhen: _ => captured,
                options: new EpisodeOptions { MaxPolicyDecisions = 20 }, observer: obs);
            Check(er.Abort == null && captured, $"Orobas/SeaGlass scenario failed (abort={er.Abort?.Signature})");

            // Also verify all 16 real seeds from glass-evidence.json on unmodified Orobas.GenerateInitialOptions()
            (string seed, string wantChar)[] glassSeeds16 =
            {
                ("KV0PL4E8WTL3", "FOOL"),
                ("8E7NEZRVHQQP", "NECROBINDER"),
                ("B618VUNPPE5U", "FOOL"),
                ("KR6EHC01SBBE", "REGENT"),
                ("LEYDEVRELSGC", "FOOL"),
                ("CRZQV6AQL8BJ", "DEFECT"),
                ("1X3C3SW2JLKH", "REGENT"),
                ("9B12TNT2833H", "IRONCLAD"),
                ("H3D8MT9KGLHX", "NECROBINDER"),
                ("6QDE82L3N22G", "IRONCLAD"),
                ("VT8P431JG6V2", "DEFECT"),
                ("71K00YF3FPJY", "IRONCLAD"),
                ("CVM7RPDPM2PZ", "IRONCLAD"),
                ("187DQA12GZ58", "NECROBINDER"),
                ("0TNLQUT5FGTX", "NECROBINDER"),
                ("48MKU2VWSYUF", "FOOL"),
            };
            int seaGlassId = l.Vocab.Id("relic", "SEA_GLASS");
            Dictionary<string, int> seedCharCounts = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach ((string gs, string wantChar) in glassSeeds16)
            {
                bool got = false;
                string? gotOptChar = null, gotRelChar = null;
                SnapshotObserver gobs = new SnapshotObserver
                {
                    On = (ctx, d) =>
                    {
                        if (got || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not Orobas)
                        {
                            return;
                        }
                        got = true;
                        var res = EncodePair(l, ctx, d);
                        Check(res.problems.Count == 0 && !res.sideEffect && !res.exactMismatch, $"SeaGlass seed {gs}: check failed");
                        Check(SameV1Prefix(res.off, res.on, 1), $"SeaGlass seed {gs}: ON alters v1 bytes");
                        int optRow = -1, relRow = -1;
                        for (int r = 0; r < res.vOn.Rows[T.Options]; r++)
                        {
                            if (res.vOn.Get(T.Options, r, OptionC.RefTable) == T.Relics)
                            {
                                int rr = res.vOn.Get(T.Options, r, OptionC.RefRow);
                                if (res.vOn.Get(T.Relics, rr, RelicC.RelicId) == seaGlassId)
                                {
                                    optRow = r;
                                    relRow = rr;
                                    break;
                                }
                            }
                        }
                        Check(optRow >= 0 && relRow >= 0, $"SeaGlass seed {gs}: SEA_GLASS option not offered");
                        if (optRow >= 0)
                        {
                            List<StructRefRow> oc = res.srefs.Where(r => r.OwnerTable == T.Options && r.OwnerRow == optRow && r.Role == StructRefRole.OptionCharacter).ToList();
                            List<StructRefRow> rc = res.srefs.Where(r => r.OwnerTable == T.Relics && r.OwnerRow == relRow && r.Role == StructRefRole.RelicCharacter).ToList();
                            Check(oc.Count == 1 && rc.Count == 1, $"SeaGlass seed {gs}: expected 1 opt + 1 rel char ref, got {oc.Count}/{rc.Count}");
                            if (oc.Count == 1) gotOptChar = l.Vocab["character"].Entries[oc[0].VocabId];
                            if (rc.Count == 1) gotRelChar = l.Vocab["character"].Entries[rc[0].VocabId];
                            Check(gotOptChar == wantChar && gotRelChar == wantChar, $"SeaGlass seed {gs}: want {wantChar}, got opt={gotOptChar} rel={gotRelChar}");
                        }
                    },
                };
                EpisodeSpec gspec = new EpisodeSpec
                {
                    Seed = gs,
                    Characters = new[] { "SILENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "struct-obs-glass-" + gs,
                        Setup = ctx => ScenarioTools.JumpToEvent(ctx, ModelDb.Event<Orobas>()),
                        StopWhen = _ => got,
                    },
                };
                EpisodeResult gr = session.RunEpisode(gspec, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 20 }, gobs);
                Check(gr.Abort == null && got, $"SeaGlass seed {gs}: run failed (abort={gr.Abort?.Signature})");
                if (gotOptChar != null)
                {
                    seedCharCounts[gotOptChar] = seedCharCounts.GetValueOrDefault(gotOptChar) + 1;
                }
            }
            Check(seedCharCounts.Count == 5, $"SeaGlass 16 seeds expected 5 distinct characters, got {seedCharCounts.Count}");
            facts["sea_glass"] = new { all_chars_plus_null = glassChecks, real_16_seeds_counts = seedCharCounts };
        }

        // ---- 4. Powers: SwipePower + NightmarePower (Role=4 PowerCard) ----
        {
            bool captured = false;
            List<object> powerFacts = new List<object>();
            SnapshotObserver obs = new SnapshotObserver
            {
                On = (ctx, d) =>
                {
                    if (captured || d.Kind != DecisionKind.Combat)
                    {
                        return;
                    }
                    captured = true;
                    CombatState cs = ScenarioTools.CombatState(ctx);
                    Player p = ctx.LocalPlayer;
                    Creature e0 = cs._enemies[0];
                    Creature e1 = cs._enemies[1];

                    static EnchantmentModel GetEnchant(string entry) =>
                        ModelDb.GetById<EnchantmentModel>(new ModelId(ModelId.SlugifyCategory<EnchantmentModel>(), entry));

                    // Enemy 0: SwipePower holding upgraded + enchanted STRIKE_SILENT (+1, SHARP)
                    CardModel card0 = cs.CreateCard(ScenarioTools.Card("STRIKE_SILENT"), p);
                    card0.UpgradeInternal();
                    EnchantmentModel sharp = GetEnchant("SHARP").ToMutable();
                    card0.EnchantInternal(sharp, 2);
                    SwipePower swipe0 = (SwipePower)ModelDb.Power<SwipePower>().ToMutable();
                    swipe0._owner = e0;
                    swipe0._amount = 1;
                    swipe0.StolenCard = card0;

                    // Enemy 1: SwipePower holding unupgraded DEFEND_SILENT (+0, no enchant)
                    CardModel card1 = cs.CreateCard(ScenarioTools.Card("DEFEND_SILENT"), p);
                    SwipePower swipe1 = (SwipePower)ModelDb.Power<SwipePower>().ToMutable();
                    swipe1._owner = e1;
                    swipe1._amount = 1;
                    swipe1.StolenCard = card1;

                    // Player: NightmarePower holding upgraded + enchanted NEUTRALIZE (+1, VIGOROUS)
                    CardModel nmCard = cs.CreateCard(ScenarioTools.Card("NEUTRALIZE"), p);
                    nmCard.UpgradeInternal();
                    EnchantmentModel vig = GetEnchant("VIGOROUS").ToMutable();
                    nmCard.EnchantInternal(vig, 3);
                    NightmarePower nm = (NightmarePower)ModelDb.Power<NightmarePower>().ToMutable();
                    nm._owner = p.Creature;
                    nm._amount = 3;
                    nm.SetSelectedCard(nmCard);

                    // Also test null SwipePower and null NightmarePower (must emit 0 rows)
                    SwipePower swipeNull = (SwipePower)ModelDb.Power<SwipePower>().ToMutable();
                    swipeNull._owner = e0;
                    swipeNull._amount = 1;
                    NightmarePower nmNull = (NightmarePower)ModelDb.Power<NightmarePower>().ToMutable();
                    nmNull._owner = p.Creature;
                    nmNull._amount = 1;

                    e0._powers.Add(swipe0);
                    e0._powers.Add(swipeNull);
                    e1._powers.Add(swipe1);
                    p.Creature._powers.Add(nm);
                    p.Creature._powers.Add(nmNull);
                    try
                    {
                        var res = EncodePair(l, ctx, d);
                        Check(res.problems.Count == 0, "Powers FrameCheck: " + string.Join("; ", res.problems));
                        Check(!res.sideEffect && !res.exactMismatch, "Powers side effect or exact mismatch");
                        Check(SameV1Prefix(res.off, res.on, 1), "Powers: ON alters v1 bytes");

                        List<StructRefRow> pcards = res.srefs.Where(r => r.Role == StructRefRole.PowerCard).ToList();
                        Check(pcards.Count == 3, $"Powers: expected exactly 3 PowerCard rows (2 Swipe + 1 Nightmare, 2 nulls omitted), got {pcards.Count}");

                        int strikeId = l.Vocab.Id("card", "STRIKE_SILENT");
                        int defendId = l.Vocab.Id("card", "DEFEND_SILENT");
                        int neutId = l.Vocab.Id("card", "NEUTRALIZE");
                        int sharpId = l.Vocab.Id("enchantment", "SHARP");
                        int vigId = l.Vocab.Id("enchantment", "VIGOROUS");
                        int swipePid = l.Vocab.Id("power", "SWIPE_POWER");
                        int nmPid = l.Vocab.Id("power", "NIGHTMARE_POWER");

                        bool hasSwipe0 = false, hasSwipe1 = false, hasNm = false;
                        foreach (StructRefRow sr in pcards)
                        {
                            int pid = res.vOn.Get(T.Powers, sr.OwnerRow, PowerC.PowerId);
                            powerFacts.Add(new
                            {
                                power = l.Vocab["power"].Entries[pid],
                                card = l.Vocab["card"].Entries[sr.VocabId],
                                upgrade = sr.UpgradeLevel,
                                enchant = l.Vocab["enchantment"].Entries[sr.EnchantId],
                                count = sr.Count,
                            });
                            if (pid == swipePid && sr.VocabId == strikeId && sr.UpgradeLevel == 1 && sr.EnchantId == sharpId && sr.Count == 1) hasSwipe0 = true;
                            if (pid == swipePid && sr.VocabId == defendId && sr.UpgradeLevel == 0 && sr.EnchantId == 0 && sr.Count == 1) hasSwipe1 = true;
                            if (pid == nmPid && sr.VocabId == neutId && sr.UpgradeLevel == 1 && sr.EnchantId == vigId && sr.Count == 1) hasNm = true;
                        }
                        Check(hasSwipe0, "SwipePower (STRIKE_SILENT+1 SHARP) missing");
                        Check(hasSwipe1, "SwipePower (DEFEND_SILENT+0) missing");
                        Check(hasNm, "NightmarePower (NEUTRALIZE+1 VIGOROUS) missing");
                    }
                    finally
                    {
                        e0._powers.Remove(swipe0);
                        e0._powers.Remove(swipeNull);
                        e1._powers.Remove(swipe1);
                        p.Creature._powers.Remove(nm);
                        p.Creature._powers.Remove(nmNull);
                        cs.RemoveCard(card0);
                        cs.RemoveCard(card1);
                        cs.RemoveCard(nmCard);
                    }
                },
            };
            EpisodeResult er = ScenarioRunner.Run(session, "struct-obs-powers", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
            }, character: "SILENT", policy: new FirstActionPolicy(), stopWhen: _ => captured,
                options: new EpisodeOptions { DebugForcedHp = 9999, MaxPolicyDecisions = 20 }, observer: obs);
            Check(er.Abort == null && captured, $"Powers scenario failed (abort={er.Abort?.Signature})");
            facts["powers"] = powerFacts;
        }

        // ---- 5. PaelsTooth (Role=5 RelicStoredCard: 4 combos + upgrades/enchants + permutation invariance) ----
        {
            bool captured = false;
            List<object> toothFacts = new List<object>();
            SnapshotObserver obs = new SnapshotObserver
            {
                On = (ctx, d) =>
                {
                    if (captured)
                    {
                        return;
                    }
                    captured = true;
                    PaelsTooth tooth = (PaelsTooth)ModelDb.Relic<PaelsTooth>().ToMutable();
                    tooth._owner = ctx.LocalPlayer;
                    List<RelicModel> relics = ctx.LocalPlayer._relics;
                    relics.Add(tooth);
                    int toothRelicRow = relics.Count - 1;
                    try
                    {
                        // Empty PaelsTooth emits 0 RelicStoredCard rows
                        var resEmpty = EncodePair(l, ctx, d);
                        Check(resEmpty.problems.Count == 0 && !resEmpty.srefs.Any(r => r.Role == StructRefRole.RelicStoredCard),
                            "Empty PaelsTooth should emit 0 RelicStoredCard rows");

                        SerializableCard Mk(string cardEntry, int upg = 0, string? enchEntry = null) => new SerializableCard
                        {
                            Id = ScenarioTools.Card(cardEntry).Id,
                            CurrentUpgradeLevel = upg,
                            Enchantment = enchEntry == null ? null : new SerializableEnchantment { Id = new ModelId(ModelId.SlugifyCategory<EnchantmentModel>(), enchEntry), Amount = 1 },
                        };

                        // The 4 combinations from tooth-evidence.json
                        (string name, SerializableCard[] cards)[] combos =
                        {
                            ("5S", new[] { Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT") }),
                            ("4S_1D", new[] { Mk("STRIKE_SILENT"), Mk("DEFEND_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT") }),
                            ("3S_2D", new[] { Mk("DEFEND_SILENT"), Mk("STRIKE_SILENT"), Mk("DEFEND_SILENT"), Mk("STRIKE_SILENT"), Mk("STRIKE_SILENT") }),
                            ("2S_3D", new[] { Mk("DEFEND_SILENT"), Mk("DEFEND_SILENT"), Mk("STRIKE_SILENT"), Mk("DEFEND_SILENT"), Mk("STRIKE_SILENT") }),
                        };

                        HashSet<string> distinctSigs = new HashSet<string>(StringComparer.Ordinal);
                        foreach ((string name, SerializableCard[] cards) in combos)
                        {
                            tooth.SerializableCards.Clear();
                            tooth.SerializableCards.AddRange(cards);
                            var resA = EncodePair(l, ctx, d);
                            Check(resA.problems.Count == 0 && !resA.sideEffect && !resA.exactMismatch, $"PaelsTooth({name}) check failed");
                            Check(SameV1Prefix(resA.off, resA.on, 1), $"PaelsTooth({name}) ON alters v1 bytes");

                            List<StructRefRow> stored = resA.srefs.Where(r => r.OwnerTable == T.Relics && r.OwnerRow == toothRelicRow && r.Role == StructRefRole.RelicStoredCard).ToList();
                            int totalCount = stored.Sum(r => r.Count);
                            Check(totalCount == 5, $"PaelsTooth({name}) total count {totalCount} != 5");
                            string sig = string.Join("|", stored.Select(r => $"{l.Vocab["card"].Entries[r.VocabId]}+{r.UpgradeLevel}#{r.EnchantId}x{r.Count}"));
                            distinctSigs.Add(sig);

                            // STRICT FAIRNESS: reverse & rotate internal stored card list -> MUST be byte-for-byte identical!
                            tooth.SerializableCards.Reverse();
                            var resRev = EncodePair(l, ctx, d);
                            Check(EncodeChecker.SameIgnoringHostUs(resA.on, resRev.on), $"PaelsTooth({name}) FAILED reverse permutation invariance!");

                            SerializableCard first = tooth.SerializableCards[0];
                            tooth.SerializableCards.RemoveAt(0);
                            tooth.SerializableCards.Add(first);
                            var resRot = EncodePair(l, ctx, d);
                            Check(EncodeChecker.SameIgnoringHostUs(resA.on, resRot.on), $"PaelsTooth({name}) FAILED rotate permutation invariance!");

                            toothFacts.Add(new { combo = name, rows = sig, perm_invariant = true });
                        }
                        Check(distinctSigs.Count == 4, $"PaelsTooth expected 4 distinct signatures for 4 combinations, got {distinctSigs.Count}");

                        // Mixed upgrades + enchantments + permutation invariance
                        SerializableCard[] mixed =
                        {
                            Mk("STRIKE_SILENT", 0, null),
                            Mk("STRIKE_SILENT", 1, null),
                            Mk("STRIKE_SILENT", 0, "SHARP"),
                            Mk("STRIKE_SILENT", 0, "SHARP"),
                            Mk("DEFEND_SILENT", 1, "NIMBLE"),
                        };
                        tooth.SerializableCards.Clear();
                        tooth.SerializableCards.AddRange(mixed);
                        var resM1 = EncodePair(l, ctx, d);
                        List<StructRefRow> mRows = resM1.srefs.Where(r => r.OwnerTable == T.Relics && r.OwnerRow == toothRelicRow && r.Role == StructRefRole.RelicStoredCard).ToList();
                        Check(resM1.problems.Count == 0 && mRows.Count == 4 && mRows.Sum(r => r.Count) == 5,
                            $"PaelsTooth(mixed) expected 4 distinct groups summing to 5, got {mRows.Count} groups sum {mRows.Sum(r => r.Count)}");

                        tooth.SerializableCards.Clear();
                        tooth.SerializableCards.AddRange(new[] { mixed[4], mixed[2], mixed[0], mixed[3], mixed[1] });
                        var resM2 = EncodePair(l, ctx, d);
                        Check(EncodeChecker.SameIgnoringHostUs(resM1.on, resM2.on), "PaelsTooth(mixed) FAILED shuffle permutation invariance!");
                    }
                    finally
                    {
                        relics.RemoveAt(relics.Count - 1);
                    }
                },
            };
            EpisodeResult er = ScenarioRunner.Run(session, "struct-obs-tooth", async ctx =>
            {
                await ScenarioTools.JumpToRoom(ctx, RoomType.RestSite);
            }, character: "SILENT", policy: new FirstActionPolicy(), stopWhen: _ => captured,
                options: new EpisodeOptions { MaxPolicyDecisions = 20 }, observer: obs);
            Check(er.Abort == null && captured, $"PaelsTooth scenario failed (abort={er.Abort?.Signature})");
            facts["paels_tooth"] = toothFacts;
        }

        // ---- 6. AoE / Multi-Target Per-Enemy Previews Verification (Flak Cannon) ----
        {
            bool captured = false;
            object? aoeFact = null;
            SnapshotObserver obs = new SnapshotObserver
            {
                On = (ctx, d) =>
                {
                    if (captured || d.Kind != DecisionKind.Combat)
                    {
                        return;
                    }
                    captured = true;
                    var res = EncodePair(l, ctx, d);
                    Check(res.problems.Count == 0, "FlakCannon FrameCheck: " + string.Join("; ", res.problems));
                    int flakId = l.Vocab.Id("card", "FLAK_CANNON");
                    int dmgVarId = l.Vocab.Id("var_name", "Damage");
                    int flakRow = -1;
                    for (int r = 0; r < res.vOn.Rows[T.Cards]; r++)
                    {
                        if (res.vOn.Get(T.Cards, r, CardC.Zone) == Zone.Hand && res.vOn.Get(T.Cards, r, CardC.CardId) == flakId)
                        {
                            flakRow = r;
                            break;
                        }
                    }
                    Check(flakRow >= 0, "FlakCannon hand row not found");
                    if (flakRow >= 0)
                    {
                        int vOff = res.vOn.Get(T.Cards, flakRow, CardC.VarOff);
                        int vCnt = res.vOn.Get(T.Cards, flakRow, CardC.VarCnt);
                        int untargetedDmg = -1;
                        List<(int targetRow, int shown)> perTarget = new List<(int, int)>();
                        for (int k = 0; k < vCnt; k++)
                        {
                            int vr = vOff + k;
                            if (res.vOn.Get(T.Vars, vr, VarC.VarId) != dmgVarId) continue;
                            int tr = res.vOn.Get(T.Vars, vr, VarC.TargetRow);
                            int sh = res.vOn.Get(T.Vars, vr, VarC.Shown);
                            if (tr == -1) untargetedDmg = sh;
                            else perTarget.Add((tr, sh));
                        }
                        // Enemy 0 has no Vulnerable (8), Enemy 1 has Vulnerable (+50% -> 12)
                        Check(untargetedDmg == 8, $"FlakCannon untargeted Damage expected 8, got {untargetedDmg}");
                        Check(perTarget.Count == 1 && perTarget[0].shown == 12,
                            $"FlakCannon expected 1 per-target VARS row (Vulnerable enemy -> 12), got [{string.Join(",", perTarget.Select(x => $"{x.targetRow}:{x.shown}"))}]");
                        aoeFact = new { untargeted_dmg = untargetedDmg, per_target_vars = perTarget.Select(x => new { target_row = x.targetRow, shown = x.shown }).ToList() };
                    }
                },
            };
            EpisodeResult er = ScenarioRunner.Run(session, "struct-obs-flak", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ScenarioTools.SetResources(ctx, 4, 0);
                await ScenarioTools.AddCard(ctx, "FLAK_CANNON", PileType.Hand, upgrades: 0);
                CombatState cs = ScenarioTools.CombatState(ctx);
                await ScenarioTools.ApplyPower(ctx, "VULNERABLE_POWER", 2, cs._enemies[1]);
            }, character: "DEFECT", policy: new FirstActionPolicy(), stopWhen: _ => captured,
                options: new EpisodeOptions { DebugForcedHp = 9999, MaxPolicyDecisions = 20 }, observer: obs);
            Check(er.Abort == null && captured, $"FlakCannon AoE scenario failed (abort={er.Abort?.Signature})");
            facts["aoe_flak_cannon"] = aoeFact ?? "missing";
        }

        ok = fails.Count == 0;
        return new { failures = fails, facts };
    }
}
