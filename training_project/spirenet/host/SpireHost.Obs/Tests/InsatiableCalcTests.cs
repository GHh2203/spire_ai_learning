using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Regression and fidelity tests for INSATIABLE_DOMINION_POWER end-of-turn damage estimation in TURN:
///   (i)   0 block (Turn 1 = 3, Turn 2 = 4) + live end-turn HP delta verification
///   (ii)  fully blocked
///   (iii) partially blocked (current block, end_block from Plating/CloakClasp, and combined with enemy incoming)
///   (iv)  damage reduction (Tungsten Rod, Intangible with 0/1 block &amp; Tungsten Rod, Buffer + settlement order before enemy attack)
///   (v)   non-Insatiable turns (zero regression)
///   (vi)  lethal flags (LethalNow vs LethalUnavoidable)
/// </summary>
public static class InsatiableCalcTests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private sealed class TurnSnapshot
    {
        public int Round;
        public int Hp;
        public int Block;
        public int Incoming;
        public int EndBlock;
        public int EndDmg;
        public int EndLoss;
        public int HpLossNow;
        public int BlockReachable;
        public int HpLossMin;
        public int Flags;
        public int InsatiableShown;
        public bool DeepSideEffect;
        public bool ExactMismatch;
    }

    private sealed class EndTurnOnlyPolicy : IPolicy
    {
        public int Decide(Decision d)
        {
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

    private sealed class ScriptedObserver : IEpisodeObserver
    {
        public Action<RunContext, Decision>? On;
        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) => On?.Invoke(ctx, decision);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) { }
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private static TurnSnapshot EncodeAndParse(ObsRuntime.Loaded l, RunContext ctx, Decision d)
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

        TurnSnapshot ts = new TurnSnapshot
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

        ts.Round = w[SchemaV1.GlobalOffsetWords + Gl.CombatRound];

        int insPwId = l.Vocab["power"].Index["INSATIABLE_DOMINION_POWER"];
        int dmgVarId = l.Vocab["var_name"].Index["Damage"];
        int playerRow = rows[T.Seats] > 0 ? Get(T.Seats, 0, SeatC.CreatureRow) : -1;
        for (int r = 0; r < rows[T.Powers]; r++)
        {
            if (Get(T.Powers, r, PowerC.OwnerRow) == playerRow && Get(T.Powers, r, PowerC.PowerId) == insPwId)
            {
                int vOff = Get(T.Powers, r, PowerC.VarOff);
                int vCnt = Get(T.Powers, r, PowerC.VarCnt);
                for (int k = 0; k < vCnt; k++)
                {
                    int vr = vOff + k;
                    if (Get(T.Vars, vr, VarC.VarId) == dmgVarId && Get(T.Vars, vr, VarC.TargetRow) == -1)
                    {
                        ts.InsatiableShown = Get(T.Vars, vr, VarC.Shown);
                        break;
                    }
                }
            }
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
                ts.Hp = w[dataOff + TurnC.Hp];
                ts.Block = w[dataOff + TurnC.Block];
                ts.Incoming = w[dataOff + TurnC.Incoming];
                ts.EndBlock = w[dataOff + TurnC.EndBlock];
                ts.EndDmg = w[dataOff + TurnC.EndDmg];
                ts.EndLoss = w[dataOff + TurnC.EndLoss];
                ts.HpLossNow = w[dataOff + TurnC.HpLossNow];
                ts.BlockReachable = w[dataOff + TurnC.BlockReachable];
                ts.HpLossMin = w[dataOff + TurnC.HpLossMin];
                ts.Flags = w[dataOff + TurnC.Flags];
            }
            pos = dataOff + nRows * nCols;
        }
        return ts;
    }

    private static async Task ClearHandAsync(RunContext ctx)
    {
        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
        foreach (CardModel c in pcs.Hand.Cards.ToList())
        {
            await CardPileCmd.Add(c, PileType.Discard);
        }
    }

    /// <summary>Captures combat snapshots across <paramref name="turnsToCapture"/> player turns (ending each turn).</summary>
    private static List<TurnSnapshot> RunTurns(
        HostSession session,
        ObsRuntime.Loaded l,
        string name,
        Func<RunContext, Task> setup,
        int turnsToCapture,
        int forcedHp = 80,
        Func<RunContext, int, Task>? perTurnBeforeEncode = null)
    {
        List<TurnSnapshot> snaps = new List<TurnSnapshot>();
        bool stop = false;
        ScriptedObserver obs = new ScriptedObserver
        {
            On = (ctx, d) =>
            {
                if (d.Kind != DecisionKind.Combat || stop)
                {
                    return;
                }
                if (perTurnBeforeEncode != null)
                {
                    perTurnBeforeEncode(ctx, snaps.Count).GetAwaiter().GetResult();
                }
                snaps.Add(EncodeAndParse(l, ctx, d));
                if (snaps.Count >= turnsToCapture)
                {
                    stop = true;
                }
            },
        };
        EpisodeResult r = ScenarioRunner.Run(
            session,
            "obs-insatiable-" + name,
            setup,
            character: "SILENT",
            policy: new EndTurnOnlyPolicy(),
            stopWhen: _ => stop,
            options: new EpisodeOptions { DebugForcedHp = forcedHp, MaxPolicyDecisions = 40, MaxCombatTurns = turnsToCapture + 2 },
            observer: obs);
        if (r.Abort != null)
        {
            throw new InvalidOperationException($"{name} aborted: {r.Abort.Signature} {r.Abort.Message}");
        }
        if (snaps.Count < turnsToCapture)
        {
            throw new InvalidOperationException($"{name}: captured {snaps.Count} < {turnsToCapture} turns");
        }
        return snaps;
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

        void CheckPure(TurnSnapshot s, string tag)
        {
            Check(!s.DeepSideEffect, $"{tag}: DeepSignature changed (side effect!)");
            Check(!s.ExactMismatch, $"{tag}: HookCache != ExactGameCalls");
        }

        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash {l.Vocab.Hash} != expected {ExpectedVocabHash}");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash {l.CatalogHash} != expected {ExpectedCatalogHash}");

        // ---- (i) 0 block across Turn 1 (shown=3) and Turn 2 (shown=4), verify actual HP delta ----
        // CULTISTS_NORMAL: Cultists incant on Round 1 (incoming=0!), then attack on Round 2.
        {
            List<TurnSnapshot> snaps = RunTurns(session, l, "zero-block", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 3, forcedHp: 80);

            TurnSnapshot r1 = snaps[0];
            TurnSnapshot r2 = snaps[1];
            TurnSnapshot r3 = snaps[2];
            CheckPure(r1, "zero-block-r1");
            CheckPure(r2, "zero-block-r2");
            int delta1 = r1.Hp - r2.Hp;
            int delta2 = r2.Hp - r3.Hp;
            facts["zero_block"] = new
            {
                r1 = new { r1.Hp, r1.Block, r1.Incoming, r1.EndDmg, r1.HpLossNow, r1.HpLossMin, r1.InsatiableShown, actual_delta = delta1 },
                r2 = new { r2.Hp, r2.Block, r2.Incoming, r2.EndDmg, r2.HpLossNow, r2.HpLossMin, r2.InsatiableShown, actual_delta = delta2 },
            };
            Check(r1.Incoming == 0 && r1.Block == 0 && r1.InsatiableShown == 3, $"zero-block r1 setup: inc={r1.Incoming} blk={r1.Block} shown={r1.InsatiableShown}");
            Check(r1.EndDmg == 3 && r1.HpLossNow == 3 && r1.HpLossMin == 3 && delta1 == 3,
                $"zero-block r1: expected endDmg=3 lossNow=3 lossMin=3 actual=3, got {r1.EndDmg}/{r1.HpLossNow}/{r1.HpLossMin}/{delta1}");
            Check(r2.InsatiableShown == 4 && r2.EndDmg == 4 && r2.HpLossNow == 4 + r2.Incoming && delta2 == r2.HpLossNow,
                $"zero-block r2: expected endDmg=4 lossNow={4 + r2.Incoming} actual={r2.HpLossNow}, got endDmg={r2.EndDmg} lossNow={r2.HpLossNow} actual={delta2}");
        }

        // ---- (ii) Fully blocked (Block=5 >= Insatiable=3 on R1, incoming=0) -> endDmg=3, hpLossNow=0, actual=0 ----
        {
            List<TurnSnapshot> snaps = RunTurns(session, l, "fully-blocked", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, 5m, ValueProp.Unpowered, null);
            }, turnsToCapture: 2, forcedHp: 80);

            TurnSnapshot r1 = snaps[0];
            TurnSnapshot r2 = snaps[1];
            CheckPure(r1, "fully-blocked");
            int delta1 = r1.Hp - r2.Hp;
            facts["fully_blocked"] = new { r1.Block, r1.Incoming, r1.EndDmg, r1.HpLossNow, r1.HpLossMin, actual_delta = delta1 };
            Check(r1.Block == 5 && r1.Incoming == 0 && r1.EndDmg == 3 && r1.HpLossNow == 0 && r1.HpLossMin == 0 && delta1 == 0,
                $"fully-blocked: expected blk=5 inc=0 endDmg=3 lossNow=0 lossMin=0 actual=0, got {r1.Block}/{r1.Incoming}/{r1.EndDmg}/{r1.HpLossNow}/{r1.HpLossMin}/{delta1}");
        }

        // ---- (iii-a) Partially blocked by current block (Block=2, Insatiable=3 -> loss=1, actual=1) ----
        // ---- (iii-b) Partially blocked by end_block (Plating=2, Block=0, Insatiable=3 -> endBlock=2, endDmg=3, loss=1, actual=1) ----
        // ---- (iii-c) Partial block with current block + end_block + enemy incoming on R2 ----
        {
            List<TurnSnapshot> sCur = RunTurns(session, l, "partial-curblock", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, 2m, ValueProp.Unpowered, null);
            }, turnsToCapture: 2, forcedHp: 80);
            CheckPure(sCur[0], "partial-curblock");
            int dCur = sCur[0].Hp - sCur[1].Hp;
            facts["partial_curblock"] = new { sCur[0].Block, sCur[0].EndDmg, sCur[0].HpLossNow, actual_delta = dCur };
            Check(sCur[0].EndDmg == 3 && sCur[0].HpLossNow == 1 && dCur == 1,
                $"partial-curblock: expected endDmg=3 lossNow=1 actual=1, got {sCur[0].EndDmg}/{sCur[0].HpLossNow}/{dCur}");

            List<TurnSnapshot> sEnd = RunTurns(session, l, "partial-endblock", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "PLATING_POWER", 2, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 3, forcedHp: 80);
            CheckPure(sEnd[0], "partial-endblock-r1");
            CheckPure(sEnd[1], "partial-endblock-r2");
            int dEnd1 = sEnd[0].Hp - sEnd[1].Hp;
            int dEnd2 = sEnd[1].Hp - sEnd[2].Hp;
            facts["partial_endblock"] = new
            {
                r1 = new { sEnd[0].Block, sEnd[0].EndBlock, sEnd[0].Incoming, sEnd[0].EndDmg, sEnd[0].HpLossNow, actual_delta = dEnd1 },
                r2 = new { sEnd[1].Block, sEnd[1].EndBlock, sEnd[1].Incoming, sEnd[1].EndDmg, sEnd[1].HpLossNow, actual_delta = dEnd2 },
            };
            Check(sEnd[0].EndBlock == 2 && sEnd[0].EndDmg == 3 && sEnd[0].HpLossNow == 1 && dEnd1 == 1,
                $"partial-endblock r1: expected eb=2 endDmg=3 lossNow=1 actual=1, got {sEnd[0].EndBlock}/{sEnd[0].EndDmg}/{sEnd[0].HpLossNow}/{dEnd1}");
            Check(sEnd[1].EndBlock == 1 && sEnd[1].EndDmg == 4 && sEnd[1].HpLossNow == Math.Max(0, 4 + sEnd[1].Incoming - 1) && dEnd2 == sEnd[1].HpLossNow,
                $"partial-endblock r2: expected eb=1 endDmg=4 lossNow={Math.Max(0, 4 + sEnd[1].Incoming - 1)} actual={sEnd[1].HpLossNow}, got {sEnd[1].EndBlock}/{sEnd[1].EndDmg}/{sEnd[1].HpLossNow}/{dEnd2}");
        }

        // ---- (iv-a) Tungsten Rod: Block=0, Insatiable=3 -> endDmg=3, hpLossNow=2, actual=2 ----
        {
            List<TurnSnapshot> snaps = RunTurns(session, l, "tungsten-rod", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "TUNGSTEN_ROD");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 2, forcedHp: 80);
            CheckPure(snaps[0], "tungsten-rod");
            int delta = snaps[0].Hp - snaps[1].Hp;
            bool reducedFlag = (snaps[0].Flags & TurnFlag.Reduced) != 0;
            facts["tungsten_rod"] = new { snaps[0].EndDmg, snaps[0].HpLossNow, reducedFlag, actual_delta = delta };
            Check(snaps[0].EndDmg == 3 && snaps[0].HpLossNow == 2 && delta == 2 && reducedFlag,
                $"tungsten-rod: expected endDmg=3 lossNow=2 actual=2 reduced=true, got {snaps[0].EndDmg}/{snaps[0].HpLossNow}/{delta}/{reducedFlag}");
        }

        // ---- (iv-b) Intangible: Block=0 -> loss=1 (actual=1); Block=1 -> loss=0 (actual=0); Intangible+TungstenRod -> loss=0 (actual=0) ----
        {
            List<TurnSnapshot> s0 = RunTurns(session, l, "intangible-blk0", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 2, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 2, forcedHp: 80);
            CheckPure(s0[0], "intangible-blk0");
            int d0 = s0[0].Hp - s0[1].Hp;
            Check(s0[0].EndDmg == 3 && s0[0].HpLossNow == 1 && d0 == 1,
                $"intangible-blk0: expected endDmg=3 lossNow=1 actual=1, got {s0[0].EndDmg}/{s0[0].HpLossNow}/{d0}");

            List<TurnSnapshot> s1 = RunTurns(session, l, "intangible-blk1", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 2, ctx.LocalPlayer.Creature);
                await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, 1m, ValueProp.Unpowered, null);
            }, turnsToCapture: 2, forcedHp: 80);
            CheckPure(s1[0], "intangible-blk1");
            int d1 = s1[0].Hp - s1[1].Hp;
            Check(s1[0].EndDmg == 3 && s1[0].HpLossNow == 0 && d1 == 0,
                $"intangible-blk1: expected endDmg=3 lossNow=0 actual=0, got {s1[0].EndDmg}/{s1[0].HpLossNow}/{d1}");

            List<TurnSnapshot> s2 = RunTurns(session, l, "intangible-tungsten", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "TUNGSTEN_ROD");
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 2, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 2, forcedHp: 80);
            CheckPure(s2[0], "intangible-tungsten");
            int d2 = s2[0].Hp - s2[1].Hp;
            facts["intangible"] = new
            {
                blk0 = new { s0[0].EndDmg, s0[0].HpLossNow, actual = d0 },
                blk1 = new { s1[0].EndDmg, s1[0].HpLossNow, actual = d1 },
                tungsten = new { s2[0].EndDmg, s2[0].HpLossNow, actual = d2 },
            };
            Check(s2[0].EndDmg == 3 && s2[0].HpLossNow == 0 && d2 == 0,
                $"intangible-tungsten: expected endDmg=3 lossNow=0 actual=0, got {s2[0].EndDmg}/{s2[0].HpLossNow}/{d2}");
        }

        // ---- (iv-c) Buffer: Insatiable consumes Buffer BEFORE enemy attack on Round 2! ----
        {
            List<TurnSnapshot> sBuf = RunTurns(session, l, "buffer-order", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 1, ctx.LocalPlayer.Creature);
            }, turnsToCapture: 3, forcedHp: 80, perTurnBeforeEncode: async (ctx, turnIdx) =>
            {
                if (turnIdx == 1)
                {
                    // Re-apply 1 Buffer at start of Round 2 (when Cultists are attacking!)
                    await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 1, ctx.LocalPlayer.Creature);
                }
            });
            CheckPure(sBuf[0], "buffer-r1");
            CheckPure(sBuf[1], "buffer-r2");
            int dBuf1 = sBuf[0].Hp - sBuf[1].Hp;
            int dBuf2 = sBuf[1].Hp - sBuf[2].Hp;
            facts["buffer_order"] = new
            {
                r1 = new { sBuf[0].Incoming, sBuf[0].EndDmg, sBuf[0].HpLossNow, actual = dBuf1 },
                r2 = new { sBuf[1].Incoming, sBuf[1].EndDmg, sBuf[1].HpLossNow, actual = dBuf2 },
            };
            // R1: incoming=0, Insatiable=3 absorbed by Buffer -> loss=0, actual=0
            Check(sBuf[0].EndDmg == 3 && sBuf[0].HpLossNow == 0 && dBuf1 == 0,
                $"buffer r1: expected endDmg=3 lossNow=0 actual=0, got {sBuf[0].EndDmg}/{sBuf[0].HpLossNow}/{dBuf1}");
            // R2: Insatiable=4 hits FIRST and consumes the 1 Buffer, then enemies hit for Incoming -> lossNow == Incoming == actual!
            Check(sBuf[1].Incoming > 0 && sBuf[1].EndDmg == 4 && sBuf[1].HpLossNow == sBuf[1].Incoming && dBuf2 == sBuf[1].HpLossNow,
                $"buffer r2 settlement order: expected inc>0 endDmg=4 lossNow=inc({sBuf[1].Incoming}) actual={sBuf[1].HpLossNow}, got inc={sBuf[1].Incoming} endDmg={sBuf[1].EndDmg} lossNow={sBuf[1].HpLossNow} actual={dBuf2}");
        }

        // ---- (v) Non-Insatiable turns: zero regression ----
        {
            List<TurnSnapshot> sNo = RunTurns(session, l, "no-insatiable", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
            }, turnsToCapture: 3, forcedHp: 80);
            CheckPure(sNo[0], "no-insatiable-r1");
            CheckPure(sNo[1], "no-insatiable-r2");
            int dNo1 = sNo[0].Hp - sNo[1].Hp;
            int dNo2 = sNo[1].Hp - sNo[2].Hp;
            facts["no_insatiable"] = new
            {
                r1 = new { sNo[0].Incoming, sNo[0].EndDmg, sNo[0].HpLossNow, actual = dNo1 },
                r2 = new { sNo[1].Incoming, sNo[1].EndDmg, sNo[1].HpLossNow, actual = dNo2 },
            };
            Check(sNo[0].EndDmg == 0 && sNo[0].HpLossNow == 0 && dNo1 == 0,
                $"no-insatiable r1: expected endDmg=0 lossNow=0 actual=0, got {sNo[0].EndDmg}/{sNo[0].HpLossNow}/{dNo1}");
            Check(sNo[1].EndDmg == 0 && sNo[1].HpLossNow == sNo[1].Incoming && dNo2 == sNo[1].Incoming,
                $"no-insatiable r2: expected endDmg=0 lossNow=inc({sNo[1].Incoming}) actual=inc, got {sNo[1].EndDmg}/{sNo[1].HpLossNow}/{dNo2}");
        }

        // ---- (vi) Lethal flags triggered by Insatiable ----
        {
            // (a) HP=3, Block=0, Insatiable=3, Defend in hand (1E -> blockReachable=5): LethalNow=true, LethalUnavoidable=false
            List<TurnSnapshot> sAvoid = RunTurns(session, l, "lethal-avoidable", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 1, 0);
                await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                ctx.LocalPlayer.Creature.SetCurrentHpInternal(3);
            }, turnsToCapture: 1, forcedHp: 80);
            TurnSnapshot sa = sAvoid[0];
            CheckPure(sa, "lethal-avoidable");
            bool aNow = (sa.Flags & TurnFlag.LethalNow) != 0;
            bool aUnav = (sa.Flags & TurnFlag.LethalUnavoidable) != 0;
            Check(sa.Hp == 3 && sa.EndDmg == 3 && sa.HpLossNow == 3 && sa.BlockReachable == 5 && sa.HpLossMin == 0 && aNow && !aUnav,
                $"lethal-avoidable: expected hp=3 endDmg=3 lossNow=3 blkR=5 lossMin=0 lethalNow=true unav=false, got hp={sa.Hp} endDmg={sa.EndDmg} lossNow={sa.HpLossNow} blkR={sa.BlockReachable} lossMin={sa.HpLossMin} now={aNow} unav={aUnav}");

            // (b) HP=3, Block=0, Insatiable=3, 0 energy -> blockReachable=0: LethalNow=true, LethalUnavoidable=true
            List<TurnSnapshot> sUnav = RunTurns(session, l, "lethal-unavoidable", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                ctx.LocalPlayer.Creature.SetCurrentHpInternal(3);
            }, turnsToCapture: 1, forcedHp: 80);
            TurnSnapshot su = sUnav[0];
            CheckPure(su, "lethal-unavoidable");
            bool uNow = (su.Flags & TurnFlag.LethalNow) != 0;
            bool uUnav = (su.Flags & TurnFlag.LethalUnavoidable) != 0;
            Check(su.Hp == 3 && su.EndDmg == 3 && su.HpLossNow == 3 && su.BlockReachable == 0 && su.HpLossMin == 3 && uNow && uUnav,
                $"lethal-unavoidable: expected hp=3 endDmg=3 lossNow=3 blkR=0 lossMin=3 lethalNow=true unav=true, got hp={su.Hp} endDmg={su.EndDmg} lossNow={su.HpLossNow} blkR={su.BlockReachable} lossMin={su.HpLossMin} now={uNow} unav={uUnav}");

            // (c) HP=4, Block=0, Insatiable=3: neither lethal flag
            List<TurnSnapshot> sSafe = RunTurns(session, l, "lethal-safe", async ctx =>
            {
                await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                await ctx.Quiescence();
                await ClearHandAsync(ctx);
                await ScenarioTools.SetResources(ctx, 0, 0);
                await ScenarioTools.ApplyPower(ctx, "INSATIABLE_DOMINION_POWER", 1, ctx.LocalPlayer.Creature);
                ctx.LocalPlayer.Creature.SetCurrentHpInternal(4);
            }, turnsToCapture: 1, forcedHp: 80);
            TurnSnapshot ss = sSafe[0];
            CheckPure(ss, "lethal-safe");
            bool safeNow = (ss.Flags & TurnFlag.LethalNow) != 0;
            bool safeUnav = (ss.Flags & TurnFlag.LethalUnavoidable) != 0;
            facts["lethal_flags"] = new
            {
                avoidable = new { sa.Hp, sa.EndDmg, sa.HpLossNow, sa.HpLossMin, lethalNow = aNow, lethalUnavoidable = aUnav },
                unavoidable = new { su.Hp, su.EndDmg, su.HpLossNow, su.HpLossMin, lethalNow = uNow, lethalUnavoidable = uUnav },
                safe = new { ss.Hp, ss.EndDmg, ss.HpLossNow, ss.HpLossMin, lethalNow = safeNow, lethalUnavoidable = safeUnav },
            };
            Check(ss.Hp == 4 && ss.EndDmg == 3 && ss.HpLossNow == 3 && !safeNow && !safeUnav,
                $"lethal-safe: expected hp=4 endDmg=3 lossNow=3 lethalNow=false unav=false, got hp={ss.Hp} endDmg={ss.EndDmg} lossNow={ss.HpLossNow} now={safeNow} unav={safeUnav}");
        }

        ok = fails.Count == 0;
        return new { failures = fails, facts };
    }
}
