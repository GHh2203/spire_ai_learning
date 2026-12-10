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
/// Regression tests for the Shiv calc fixes:
///   1.1 Phantom Blades: bonus counted on at most ONE Shiv (across hand Shivs, generated Shivs, and Knife Trap) while
///       wire CARDS / VARS remain unchanged (game-native per-card previews).
///   1.2 All 8 Shiv generators (Blade Dance, Cloak and Dagger, Leading Strike, Up My Sleeve, Storm of Steel,
///       Hidden Daggers, Blade of Ink, Fan of Knives) contribute n_shivs * exact per-enemy Shiv preview capped by free
///       hand slots, plus Storm of Steel hand-discard interaction.
///   1.5 Knife Trap uses the exact per-enemy Shiv preview (Weak, Vulnerable, Intangible, Phantom Blades, upgraded Shivs).
/// </summary>
public static class ShivCalcTests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private sealed class CalcFrame
    {
        public int TurnBlockReachable;
        public List<int> FoeDmgReachable = new List<int>();
        public List<int> FoeFlags = new List<int>();
        public List<(string Card, List<string> Vars)> HandCards = new List<(string, List<string>)>();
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
            cf.HandCards.Add((cname, vlist));
        }

        int pos = endV1;
        while (pos + SchemaV1.DirStride <= w.Length)
        {
            int tid = w[pos];
            int nRows = w[pos + 1];
            int nCols = w[pos + 2];
            int dataOff = w[pos + 3] / 4;
            if (tid == SchemaX1.TurnTable && nRows > 0)
            {
                cf.TurnBlockReachable = w[dataOff + TurnC.BlockReachable];
            }
            else if (tid == SchemaX1.FoeTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int ro = dataOff + r * nCols;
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

    private static CalcFrame RunSnapshot(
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
            "obs-shiv-" + name,
            setup,
            character: "SILENT",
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

        void CheckPure(CalcFrame f, string tag)
        {
            Check(!f.DeepSideEffect, $"{tag}: DeepSignature changed (side effect!)");
            Check(!f.ExactMismatch, $"{tag}: HookCache != ExactGameCalls");
        }

        // ---- 0. Vocab & Catalog hashes unchanged ----
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash {l.Vocab.Hash} != expected {ExpectedVocabHash}");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash {l.CatalogHash} != expected {ExpectedCatalogHash}");

        // ---- 1.1a Phantom Blades + 2 Shivs: wire stays 12/12, DR = 16 (not 24), KILL false at HP=20, true at HP=16 ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-2shivs", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 3, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                CombatState cs = ScenarioTools.CombatState(ctx);
                cs._enemies[0].SetCurrentHpInternal(20);
                cs._enemies[0].SetMaxHpInternal(20);
                cs._enemies[1].SetCurrentHpInternal(16);
                cs._enemies[1].SetMaxHpInternal(16);
            });
            CheckPure(f, "pb-2shivs");
            List<string> shivVars = f.HandCards.Where(x => x.Card == "SHIV").Select(x => string.Join(",", x.Vars)).ToList();
            bool kill0 = (f.FoeFlags[0] & FoeFlag.Kill) != 0;
            bool kill1 = (f.FoeFlags[1] & FoeFlag.Kill) != 0;
            facts["pb_2shivs"] = new { shiv_vars = shivVars, dr = f.FoeDmgReachable, kill0, kill1 };
            Check(shivVars.Count == 2 && shivVars[0] == "Damage=12" && shivVars[1] == "Damage=12", $"PB wire VARS must stay [Damage=12, Damage=12], got [{string.Join(";", shivVars)}]");
            Check(f.FoeDmgReachable[0] == 16 && f.FoeDmgReachable[1] == 16, $"PB 2 Shivs: expected [16,16], got [{string.Join(",", f.FoeDmgReachable)}]");
            Check(!kill0 && kill1, $"PB 2 Shivs kill flags: expected (false,true) for HP (20,16), got ({kill0},{kill1})");
        }

        // ---- 1.1b Phantom Blades after 1st Shiv played: DR drops by exact 12 (16 -> 4) ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-after-1st", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 3, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
            }, playBeforeSnapshot: new[] { "SHIV" });
            CheckPure(f, "pb-after-1st");
            facts["pb_after_1st"] = new { dr = f.FoeDmgReachable };
            Check(f.FoeDmgReachable[0] == 4, $"PB after 1st Shiv: expected 4, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.1c Phantom Blades + Weak + Vulnerable (foe0) + Intangible (foe1) ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-weak-vuln-intang", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 3, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "WEAK_POWER", 2, ctx.LocalPlayer.Creature);
                CombatState cs = ScenarioTools.CombatState(ctx);
                await ScenarioTools.ApplyPower(ctx, "VULNERABLE_POWER", 2, cs._enemies[0]);
                await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 2, cs._enemies[1]);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
            });
            CheckPure(f, "pb-weak-vuln-intang");
            // foe0: with PB = floor((4+8)*0.75*1.5)=13, without PB = floor(4*0.75*1.5)=4 -> 13+4 = 17
            // foe1: Intangible caps each Shiv to 1 -> 1+1 = 2
            facts["pb_weak_vuln_intang"] = new { dr = f.FoeDmgReachable };
            Check(f.FoeDmgReachable[0] == 17 && f.FoeDmgReachable[1] == 2,
                $"PB Weak+Vuln/Intang: expected [17,2], got [{string.Join(",", f.FoeDmgReachable)}]");
        }

        // ---- 1.1d Phantom Blades + 1 Shiv with ReplayCount=1 -> 12 + 4 = 16 ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-replay", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 3, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                CardModel sh = await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                sh.BaseReplayCount = 1;
            });
            CheckPure(f, "pb-replay");
            facts["pb_replay"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 16, $"PB 1 Shiv ReplayCount=1: expected 16, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.1e Phantom Blades + 1 Shiv + Blade Dance (1+3=4 Shivs -> 12+4+4+4 = 24) ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-shiv-plus-gen", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "BLADE_DANCE", PileType.Hand, 0);
            });
            CheckPure(f, "pb-shiv-plus-gen");
            facts["pb_shiv_plus_gen"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 24, $"PB Shiv+BladeDance: expected 24, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.1f Phantom Blades with NO Shiv in hand: Cloak and Dagger (4+8=12) beats Dash (10) at 1 energy ----
        {
            CalcFrame f = RunSnapshot(session, l, "pb-gen-vs-attack", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "CLOAK_AND_DAGGER", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "DASH", PileType.Hand, 0);
            });
            CheckPure(f, "pb-gen-vs-attack");
            facts["pb_gen_vs_attack"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 12, $"PB CloakAndDagger(12) vs Dash(10) at 1E: expected 12, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.2a Blade Dance (3 Shivs -> 12) + full hand cap (H=10 -> 1 free slot -> 4) ----
        {
            CalcFrame fFull = RunSnapshot(session, l, "bladedance-fullhand", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "BLADE_DANCE", PileType.Hand, 0);
                for (int i = 0; i < 9; i++)
                {
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                }
            });
            CheckPure(fFull, "bladedance-fullhand");
            facts["bladedance_fullhand"] = new { dr = fFull.FoeDmgReachable[0] };
            Check(fFull.FoeDmgReachable[0] == 4, $"BladeDance at H=10 (1 free slot): expected 4, got {fFull.FoeDmgReachable[0]}");
        }

        // ---- 1.2b Leading Strike (direct 3 + 2 Shivs = 11; with PB 8 -> 3 + 12 + 4 = 19) ----
        {
            CalcFrame f = RunSnapshot(session, l, "leading-strike-pb", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                await ScenarioTools.AddCard(ctx, "LEADING_STRIKE", PileType.Hand, 0);
            });
            CheckPure(f, "leading-strike-pb");
            facts["leading_strike_pb"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 19, $"LeadingStrike + PB 8: expected 19 (3+12+4), got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.2c Cloak and Dagger+ (2 Shivs -> 8, Block still 6), Up My Sleeve+ (4 Shivs -> 16), Fan of Knives (4 Shivs -> 16 both foes) ----
        {
            CalcFrame fCad = RunSnapshot(session, l, "cloak-dagger-upg", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "CLOAK_AND_DAGGER", PileType.Hand, 1);
            });
            CheckPure(fCad, "cloak-dagger-upg");
            facts["cloak_dagger_upg"] = new { dr = fCad.FoeDmgReachable[0], blk = fCad.TurnBlockReachable };
            Check(fCad.FoeDmgReachable[0] == 8 && fCad.TurnBlockReachable == 6,
                $"CloakAndDagger+: expected dr=8, blk=6, got dr={fCad.FoeDmgReachable[0]}, blk={fCad.TurnBlockReachable}");

            CalcFrame fUms = RunSnapshot(session, l, "up-my-sleeve-upg", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 2, 0);
                await ScenarioTools.AddCard(ctx, "UP_MY_SLEEVE", PileType.Hand, 1);
            });
            CheckPure(fUms, "up-my-sleeve-upg");
            facts["up_my_sleeve_upg"] = new { dr = fUms.FoeDmgReachable[0] };
            Check(fUms.FoeDmgReachable[0] == 16, $"UpMySleeve+: expected 16, got {fUms.FoeDmgReachable[0]}");

            CalcFrame fFok = RunSnapshot(session, l, "fan-of-knives", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 2, 0);
                await ScenarioTools.AddCard(ctx, "FAN_OF_KNIVES", PileType.Hand, 0);
            });
            CheckPure(fFok, "fan-of-knives");
            facts["fan_of_knives"] = new { dr = fFok.FoeDmgReachable };
            Check(fFok.FoeDmgReachable.Count == 2 && fFok.FoeDmgReachable[0] == 16 && fFok.FoeDmgReachable[1] == 16,
                $"FanOfKnives: expected [16,16], got [{string.Join(",", fFok.FoeDmgReachable)}]");
        }

        // ---- 1.2d Blade of Ink (2 Inky Shivs -> 8; with MysticLighter -> 2*(4+9)=26) ----
        {
            CalcFrame f = RunSnapshot(session, l, "blade-of-ink-lighter", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "MYSTIC_LIGHTER");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "BLADE_OF_INK", PileType.Hand, 0);
            });
            CheckPure(f, "blade-of-ink-lighter");
            facts["blade_of_ink_lighter"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 26, $"BladeOfInk + MysticLighter: expected 26, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.2e Hidden Daggers+ at full hand H=10 (discards 2 -> 3 free slots -> 2 Shiv+ = 12) ----
        {
            CalcFrame f = RunSnapshot(session, l, "hidden-daggers-fullhand", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.AddCard(ctx, "HIDDEN_DAGGERS", PileType.Hand, 1);
                for (int i = 0; i < 9; i++)
                {
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                }
            });
            CheckPure(f, "hidden-daggers-fullhand");
            facts["hidden_daggers_fullhand"] = new { dr = f.FoeDmgReachable[0] };
            Check(f.FoeDmgReachable[0] == 12, $"HiddenDaggers+ at H=10: expected 12, got {f.FoeDmgReachable[0]}");
        }

        // ---- 1.2f Storm of Steel+: discard interaction with HiddenDaggers and Slice ----
        {
            // H=5: StormOfSteel(1, unupg) + HiddenDaggers(0) + 3 Defends -> Storm alone = 4*4 = 16 (NOT 16+8=24!)
            CalcFrame f1 = RunSnapshot(session, l, "storm-vs-hd", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "STORM_OF_STEEL", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "HIDDEN_DAGGERS", PileType.Hand, 0);
                for (int i = 0; i < 3; i++)
                {
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                }
            });
            CheckPure(f1, "storm-vs-hd");
            facts["storm_vs_hd"] = new { dr = f1.FoeDmgReachable[0] };
            Check(f1.FoeDmgReachable[0] == 16, $"StormOfSteel + HiddenDaggers (H=5, 1E): expected 16, got {f1.FoeDmgReachable[0]}");

            // H=5: StormOfSteel(1, unupg) + Slice(0, 6 dmg) + 3 Defends -> Slice(6) + Storm(3*4=12) = 18!
            CalcFrame f2 = RunSnapshot(session, l, "storm-plus-slice", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "STORM_OF_STEEL", PileType.Hand, 0);
                await ScenarioTools.AddCard(ctx, "SLICE", PileType.Hand, 0);
                for (int i = 0; i < 3; i++)
                {
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                }
            });
            CheckPure(f2, "storm-plus-slice");
            facts["storm_plus_slice"] = new { dr = f2.FoeDmgReachable[0] };
            Check(f2.FoeDmgReachable[0] == 18, $"StormOfSteel + Slice (H=5, 1E): expected 18, got {f2.FoeDmgReachable[0]}");

            // StormOfSteel+ upgraded (H=5: 4 other cards -> 4 Shiv+ = 24)
            CalcFrame f3 = RunSnapshot(session, l, "storm-upg", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "STORM_OF_STEEL", PileType.Hand, 1);
                for (int i = 0; i < 4; i++)
                {
                    await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                }
            });
            CheckPure(f3, "storm-upg");
            facts["storm_upg"] = new { dr = f3.FoeDmgReachable[0] };
            Check(f3.FoeDmgReachable[0] == 24, $"StormOfSteel+ (H=5): expected 24, got {f3.FoeDmgReachable[0]}");
        }

        // ---- 1.5 Knife Trap: Weak + mixed upg/unupg exhaust, Intangible, Phantom Blades, Knife Trap+ ----
        {
            // Unupg Knife Trap, exhaust = [Shiv, Shiv, Shiv+], player Weak:
            // foe0 (normal): 2*floor(4*0.75) + floor(6*0.75) = 2*3 + 4 = 10
            // foe1 (Intangible): 3*1 = 3
            CalcFrame f1 = RunSnapshot(session, l, "knifetrap-weak-intang", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 2, 0);
                await ScenarioTools.ApplyPower(ctx, "WEAK_POWER", 2, ctx.LocalPlayer.Creature);
                CombatState cs = ScenarioTools.CombatState(ctx);
                await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 2, cs._enemies[1]);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 1);
                await ScenarioTools.AddCard(ctx, "KNIFE_TRAP", PileType.Hand, 0);
            });
            CheckPure(f1, "knifetrap-weak-intang");
            facts["knifetrap_weak_intang"] = new { dr = f1.FoeDmgReachable };
            Check(f1.FoeDmgReachable[0] == 10 && f1.FoeDmgReachable[1] == 3,
                $"KnifeTrap Weak/Intang: expected [10,3], got [{string.Join(",", f1.FoeDmgReachable)}]");

            // Upg Knife Trap+, exhaust = [Shiv, Shiv, Shiv+], foe0 Vulnerable, PB 8:
            // all 3 Shivs become Shiv+ (6): with PB = floor((6+8)*1.5)=21, no PB = floor(6*1.5)=9 -> 21 + 9 + 9 = 39!
            CalcFrame f2 = RunSnapshot(session, l, "knifetrap-upg-vuln-pb", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 2, 0);
                await ScenarioTools.ApplyPower(ctx, "PHANTOM_BLADES_POWER", 8, ctx.LocalPlayer.Creature);
                CombatState cs = ScenarioTools.CombatState(ctx);
                await ScenarioTools.ApplyPower(ctx, "VULNERABLE_POWER", 2, cs._enemies[0]);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 0);
                await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust, 1);
                await ScenarioTools.AddCard(ctx, "KNIFE_TRAP", PileType.Hand, 1);
            });
            CheckPure(f2, "knifetrap-upg-vuln-pb");
            facts["knifetrap_upg_vuln_pb"] = new { dr = f2.FoeDmgReachable[0] };
            Check(f2.FoeDmgReachable[0] == 39, $"KnifeTrap+ Vuln + PB 8 (3 shivs): expected 39 (21+9+9), got {f2.FoeDmgReachable[0]}");
        }

        ok = fails.Count == 0;
        return new { failures = fails, facts };
    }
}
