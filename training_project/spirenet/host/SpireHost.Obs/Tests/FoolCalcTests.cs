using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Regression tests for two calc fixes (v0.114.0):
///   #1 TWIN_SHOT: unprinted HitCount=2 must yield Hits=2 (x ReplayMult, and Thumbscrew +1) in FOE.DMG_REACHABLE / KILL
///      while keeping zero wire/vocab/catalog change (TWIN_SHOT wire VARS still carries Damage only).
///   #2 WAH_BLAST: Hits=1 before Cho/Ki (including Wah-only), Hits=2 (x ReplayMult, and Thumbscrew +1) per enemy after
///      playing a Cho or Ki melody card this turn.
/// </summary>
public static class FoolCalcTests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private sealed class CalcFrame
    {
        public int MelodyBits;
        public List<int> FoeOwnerRow = new List<int>();
        public List<int> FoeToKill = new List<int>();
        public List<int> FoeDmgReachable = new List<int>();
        public List<int> FoeFlags = new List<int>();
        public Dictionary<string, List<string>> HandCardVars = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        public bool DeepSideEffect;
        public bool ExactMismatch;
    }

    private sealed class ScriptedObserver : IEpisodeObserver
    {
        public Action<RunContext, Decision>? On;

        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) => On?.Invoke(ctx, decision);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private sealed class PlaySequencePolicy : IPolicy
    {
        private readonly string[] _playIds;
        private int _idx;

        public PlaySequencePolicy(params string[] playIds)
        {
            _playIds = playIds;
        }

        public int Decide(Decision d)
        {
            if (d.Kind == DecisionKind.Combat && _idx < _playIds.Length)
            {
                string want = _playIds[_idx];
                for (int i = 0; i < d.Actions.Count; i++)
                {
                    LegalAction a = d.Actions[i];
                    if (a.Verb == Verb.PlayCard && a.Source.Card.Id.Entry == want)
                    {
                        _idx++;
                        return i;
                    }
                }
            }
            for (int i = 0; i < d.Actions.Count; i++)
            {
                if (d.Actions[i].Verb == Verb.EndTurn)
                {
                    return i;
                }
            }
            return 0;
        }
    }

    private static CalcFrame EncodeAndParse(ObsRuntime.Loaded l, RunContext ctx, Decision d)
    {
        ObsEncoder enc = ObsRuntime.NewEncoder(l);
        enc.Options = EncoderOptions.FromResetFlags(ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc, 0, -1);
        ObsEncoder refEnc = ObsRuntime.NewEncoder(l);
        refEnc.Options = enc.Options.Clone();
        refEnc.Options.ExactGameCalls = true;

        ulong sig0 = DeepSignature.Compute(ctx.Run);
        enc.EncodeDecision(d, 1, 0, 0);
        byte[] b1 = enc.Payload.ToArray();
        ulong sig1 = DeepSignature.Compute(ctx.Run);

        refEnc.EncodeDecision(d, 1, 0, 0);
        byte[] bRef = refEnc.Payload.ToArray();

        CalcFrame cf = new CalcFrame
        {
            DeepSideEffect = sig0 != sig1,
            ExactMismatch = !EncodeChecker.SameIgnoringHostUs(b1, bRef),
        };

        int[] w = MemoryMarshal.Cast<byte, int>(b1).ToArray();
        int[] rows = new int[SchemaV1.NTables];
        int[] off = new int[SchemaV1.NTables];
        int endV1 = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            rows[t] = w[dir + 1];
            off[t] = w[dir + 3] / 4;
            endV1 = off[t] + rows[t] * SchemaV1.NCols[t];
        }
        int Get(int t, int r, int c) => w[off[t] + r * SchemaV1.NCols[t] + c];

        cf.MelodyBits = rows[T.Seats] > 0 ? Get(T.Seats, 0, SeatC.MelodyBits) : 0;

        // Collect untargeted wire var names per hand card id
        List<string> cardNames = l.Vocab["card"].Entries;
        List<string> varNames = l.Vocab["var_name"].Entries;
        for (int r = 0; r < rows[T.Cards]; r++)
        {
            if (Get(T.Cards, r, CardC.Zone) != Zone.Hand)
            {
                continue;
            }
            int cid = Get(T.Cards, r, CardC.CardId);
            string cname = cid >= 0 && cid < cardNames.Count ? cardNames[cid] : "?";
            int vOff = Get(T.Cards, r, CardC.VarOff);
            int vCnt = Get(T.Cards, r, CardC.VarCnt);
            List<string> vlist = new List<string>();
            for (int k = 0; k < vCnt; k++)
            {
                int vr = vOff + k;
                if (Get(T.Vars, vr, VarC.TargetRow) == -1)
                {
                    int vid = Get(T.Vars, vr, VarC.VarId);
                    string vname = vid >= 0 && vid < varNames.Count ? varNames[vid] : "?";
                    vlist.Add($"{vname}={Get(T.Vars, vr, VarC.Shown)}");
                }
            }
            cf.HandCardVars[cname] = vlist;
        }

        // Walk trailer tables (FORECAST=16, TURN=17, FOE=18, ROUTE=19)
        int pos = endV1;
        while (pos + SchemaV1.DirStride <= w.Length)
        {
            int tid = w[pos];
            int nRows = w[pos + 1];
            int nCols = w[pos + 2];
            int dataOff = w[pos + 3] / 4;
            if (tid == SchemaX1.FoeTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int ro = dataOff + r * nCols;
                    cf.FoeOwnerRow.Add(w[ro + FoeC.OwnerRow]);
                    cf.FoeToKill.Add(w[ro + FoeC.ToKill]);
                    cf.FoeDmgReachable.Add(w[ro + FoeC.DmgReachable]);
                    cf.FoeFlags.Add(w[ro + FoeC.Flags]);
                }
            }
            pos = dataOff + nRows * nCols;
        }
        return cf;
    }

    private static async Task ClearHandAsync(RunContext ctx)
    {
        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
        foreach (CardModel c in pcs.Hand.Cards.ToList())
        {
            await CardPileCmd.Add(c, PileType.Discard);
        }
    }

    private static CalcFrame RunSingleSnapshot(
        HostSession session,
        ObsRuntime.Loaded l,
        string name,
        Func<RunContext, Task> setup,
        string[]? playBeforeSnapshot = null)
    {
        CalcFrame? captured = null;
        int targetCombatDecision = playBeforeSnapshot?.Length ?? 0;
        int seenCombat = 0;
        bool stop = false;
        ScriptedObserver obs = new ScriptedObserver
        {
            On = (ctx, d) =>
            {
                if (d.Kind != DecisionKind.Combat)
                {
                    return;
                }
                if (seenCombat == targetCombatDecision && captured == null)
                {
                    captured = EncodeAndParse(l, ctx, d);
                    stop = true;
                }
                seenCombat++;
            },
        };
        EpisodeResult r = ScenarioRunner.Run(
            session,
            "obs-calc-" + name,
            setup,
            character: "FOOL",
            policy: new PlaySequencePolicy(playBeforeSnapshot ?? Array.Empty<string>()),
            stopWhen: _ => stop,
            options: new EpisodeOptions { DebugForcedHp = 9999, MaxPolicyDecisions = 40, MaxCombatTurns = 5 },
            observer: obs);
        if (r.Abort != null)
        {
            throw new InvalidOperationException($"{name} aborted: {r.Abort.Signature} {r.Abort.Message}");
        }
        return captured ?? throw new InvalidOperationException($"{name}: did not capture combat decision #{targetCombatDecision}");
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
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash {l.Vocab.Hash} (0x{l.Vocab.Hash:X8}) != expected {ExpectedVocabHash} (0x{ExpectedVocabHash:X8})");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash {l.CatalogHash} (0x{l.CatalogHash:X8}) != expected {ExpectedCatalogHash} (0x{ExpectedCatalogHash:X8})");
        facts["vocab_hash"] = $"{l.Vocab.Hash} (0x{l.Vocab.Hash:X8})";
        facts["catalog_hash"] = $"{l.CatalogHash} (0x{l.CatalogHash:X8})";

        // ---- 1a. TWIN_SHOT unupgraded (base 7 + FOOL starter Aim 6 = 13 per hit -> 13x2 = 26) + KILL at HP=26 ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-base", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 0);
                CombatState cs = ScenarioTools.CombatState(ctx);
                cs._enemies[0].SetCurrentHpInternal(26);
                cs._enemies[0].SetMaxHpInternal(26);
            });
            List<string> vars = f.HandCardVars.GetValueOrDefault("TWIN_SHOT") ?? new List<string>();
            int dmg0 = f.FoeDmgReachable[0];
            bool kill0 = (f.FoeFlags[0] & FoeFlag.Kill) != 0;
            facts["twinshot_base"] = new { wire_vars = vars, foe0_dmg_reachable = dmg0, foe0_kill = kill0, side_effect = f.DeepSideEffect, exact_mismatch = f.ExactMismatch };
            Check(vars.Count == 1 && vars[0] == "Damage=13", $"TWIN_SHOT wire VARS should be [Damage=13] only (no schema/wire change), got [{string.Join(",", vars)}]");
            Check(dmg0 == 26, $"TWIN_SHOT (13x2): expected FOE.DMG_REACHABLE=26, got {dmg0}");
            Check(kill0, $"TWIN_SHOT (13x2) vs 26 HP enemy: expected FOE.KILL=true, got {kill0}");
            Check(!f.DeepSideEffect && !f.ExactMismatch, "TWIN_SHOT base: side effect or exact mismatch");
        }

        // ---- 1b. TWIN_SHOT+ upgraded (base 10 + Aim 6 = 16 per hit -> 16x2 = 32) ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-upg", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 1);
            });
            int dmg0 = f.FoeDmgReachable[0];
            facts["twinshot_upg"] = new { wire_vars = f.HandCardVars.GetValueOrDefault("TWIN_SHOT"), foe0_dmg_reachable = dmg0 };
            Check(dmg0 == 32, $"TWIN_SHOT+ (16x2): expected FOE.DMG_REACHABLE=32, got {dmg0}");
        }

        // ---- 1c. TWIN_SHOT+ + Strength +3 -> Damage 19, DMG_REACHABLE 38 ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-dmg19", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", 3, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 1);
            });
            int dmg0 = f.FoeDmgReachable[0];
            facts["twinshot_dmg19"] = new { wire_vars = f.HandCardVars.GetValueOrDefault("TWIN_SHOT"), foe0_dmg_reachable = dmg0 };
            Check(dmg0 == 38, $"TWIN_SHOT+ with Damage=19: expected FOE.DMG_REACHABLE=38, got {dmg0}");
        }

        // ---- 1d. TWIN_SHOT + ReplayCount=1 (13 * 2 * 2 = 52) ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-replay", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                CardModel ts = await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 0);
                ts.BaseReplayCount = 1;
            });
            int dmg0 = f.FoeDmgReachable[0];
            facts["twinshot_replay"] = new { foe0_dmg_reachable = dmg0 };
            Check(dmg0 == 52, $"TWIN_SHOT with ReplayCount=1 (13*2*2): expected FOE.DMG_REACHABLE=52, got {dmg0}");
        }

        // ---- 1e. TWIN_SHOT + Thumbscrew relic (13 * 3 = 39) ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-thumbscrew", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "THUMBSCREW");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 0);
            });
            int dmg0 = f.FoeDmgReachable[0];
            facts["twinshot_thumbscrew"] = new { foe0_dmg_reachable = dmg0 };
            Check(dmg0 == 39, $"TWIN_SHOT with Thumbscrew (13*3): expected FOE.DMG_REACHABLE=39, got {dmg0}");
        }

        // ---- 1f. TWIN_SHOT with 0 arrows available -> DMG_REACHABLE=0 ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "twinshot-no-arrow", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 0);
                await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand, upgrades: 0);
            }, playBeforeSnapshot: new[] { "TWIN_SHOT" });
            int dmg0 = f.FoeDmgReachable[0];
            facts["twinshot_no_arrow"] = new { foe0_dmg_reachable = dmg0 };
            Check(dmg0 == 0, $"TWIN_SHOT with 0 arrows available: expected FOE.DMG_REACHABLE=0, got {dmg0}");
        }

        // ---- 2a. WAH_BLAST before Cho/Ki (MELODY_BITS=0): Hits=1 -> 14 on both enemies ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-none", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 0);
            });
            facts["wahblast_no_melody"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable };
            Check(f.MelodyBits == 0, $"WAH_BLAST before melody: expected MELODY_BITS=0, got {f.MelodyBits}");
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 14 && f.FoeDmgReachable[1] == 14,
                $"WAH_BLAST before melody: expected [14,14], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        // ---- 2b. WAH_BLAST after Wah-only (MELODY_BITS=1): Hits=1 -> 14 on both enemies ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-wah-only", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "WAH_HAMMER", PileType.Hand, upgrades: 0);
                await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 0);
            }, playBeforeSnapshot: new[] { "WAH_HAMMER" });
            facts["wahblast_wah_only"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable };
            Check(f.MelodyBits == 1, $"WAH_BLAST after Wah only: expected MELODY_BITS=1, got {f.MelodyBits}");
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 14 && f.FoeDmgReachable[1] == 14,
                $"WAH_BLAST after Wah only: expected [14,14], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        // ---- 2c. WAH_BLAST after Cho (MELODY_BITS=2): Hits=2 -> 28 on both enemies + KILL at HP=28 ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-after-cho", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "CHO_FIRM", PileType.Hand, upgrades: 0);
                await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 0);
                CombatState cs = ScenarioTools.CombatState(ctx);
                cs._enemies[0].SetCurrentHpInternal(28);
                cs._enemies[0].SetMaxHpInternal(28);
            }, playBeforeSnapshot: new[] { "CHO_FIRM" });
            bool kill0 = (f.FoeFlags[0] & FoeFlag.Kill) != 0;
            facts["wahblast_after_cho"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable, foe0_kill = kill0, side_effect = f.DeepSideEffect, exact_mismatch = f.ExactMismatch };
            Check(f.MelodyBits == 2, $"WAH_BLAST after Cho: expected MELODY_BITS=2, got {f.MelodyBits}");
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 28 && f.FoeDmgReachable[1] == 28,
                $"WAH_BLAST after Cho: expected [28,28], got [{string.Join(",", f.FoeDmgReachable)}]");
            Check(kill0, $"WAH_BLAST after Cho vs 28 HP enemy: expected FOE.KILL=true, got {kill0}");
            Check(!f.DeepSideEffect && !f.ExactMismatch, "WAH_BLAST after Cho: side effect or exact mismatch");
        }

        // ---- 2d. WAH_BLAST+ (18) after Ki (MELODY_BITS=4): Hits=2 -> 36 on both enemies ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-upg-after-ki", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "KI_REST", PileType.Hand, upgrades: 0);
                await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 1);
            }, playBeforeSnapshot: new[] { "KI_REST" });
            facts["wahblast_upg_after_ki"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable };
            Check(f.MelodyBits == 4, $"WAH_BLAST+ after Ki: expected MELODY_BITS=4, got {f.MelodyBits}");
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 36 && f.FoeDmgReachable[1] == 36,
                $"WAH_BLAST+ after Ki: expected [36,36], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        // ---- 2e. WAH_BLAST (14) after Cho + ReplayCount=1 -> 14 * 2 * 2 = 56 on both enemies ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-cho-replay", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "CHO_FIRM", PileType.Hand, upgrades: 0);
                CardModel wb = await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 0);
                wb.BaseReplayCount = 1;
            }, playBeforeSnapshot: new[] { "CHO_FIRM" });
            facts["wahblast_cho_replay"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable };
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 56 && f.FoeDmgReachable[1] == 56,
                $"WAH_BLAST after Cho + ReplayCount=1: expected [56,56], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        // ---- 2f. WAH_BLAST (14) after Cho + Thumbscrew -> 14 * 3 = 42 on both enemies ----
        {
            CalcFrame f = RunSingleSnapshot(session, l, "wahblast-cho-thumbscrew", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "THUMBSCREW");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 5, 0);
                await ScenarioTools.AddCard(ctx, "CHO_FIRM", PileType.Hand, upgrades: 0);
                await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand, upgrades: 0);
            }, playBeforeSnapshot: new[] { "CHO_FIRM" });
            facts["wahblast_cho_thumbscrew"] = new { melody_bits = f.MelodyBits, foe_dmg = f.FoeDmgReachable };
            Check(f.FoeDmgReachable.Count == 2 && f.FoeDmgReachable[0] == 42 && f.FoeDmgReachable[1] == 42,
                $"WAH_BLAST after Cho + Thumbscrew: expected [42,42], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        ok = fails.Count == 0;
        return new { failures = fails, facts };
    }
}
