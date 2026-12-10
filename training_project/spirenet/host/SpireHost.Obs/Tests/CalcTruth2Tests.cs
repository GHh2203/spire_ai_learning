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
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.ValueProps;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Unit &amp; live-execution fidelity tests for the 5 independent Calc truth-fixes (ResetFlag bits 14..18):
///   bit 14 (16384):  CalcTainted           — Infested Prism VitalSparkPower -> TaintedPower per Tainted Skill play
///   bit 15 (32768):  CalcWitheringPresence — Aeonglass WitheringPresencePower counter -> Wither EOT scaling
///   bit 16 (65536):  CalcSteamEruption     — Waterfall Giant SteamEruptionPower (FOE.GUARDED/KILL + FORECAST) &amp; ExplosivePower
///   bit 17 (131072): CalcFoolDoubleBlock   — Fool CHO_LIMBS (2x) &amp; CHO_FIRM (2x iff arrows &gt; 0)
///   bit 18 (262144): CalcFoolStretchOnce   — Fool STRETCH_POWER one-shot on next block card play only
/// Every test asserts: flag OFF == exact legacy value, other-4-flags-ON (target OFF) == exact legacy value (independence),
/// target-ON == all-5-ON == exact v0.114.0 game truth (verified against live play / end-turn HP &amp; Block deltas),
/// zero DeepSignature side effects, zero HookCache vs ExactGameCalls mismatches, zero FrameCheck problems, and
/// zero table/tensor shape changes (NTables == 27, vocab_hash &amp; catalog_hash unchanged).
/// </summary>
public static class CalcTruth2Tests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private const int Base15131 = ResetFlag.Default | ResetFlag.MapInCombat | ResetFlag.Forecast | ResetFlag.Calc
        | ResetFlag.KnownDrawPositions | ResetFlag.StructuredRefs | ResetFlag.PublicInputsV2;
    private const int All5Bits = ResetFlag.CalcTainted | ResetFlag.CalcWitheringPresence
        | ResetFlag.CalcSteamEruption | ResetFlag.CalcFoolDoubleBlock | ResetFlag.CalcFoolStretchOnce;
    private const int All5Mask = Base15131 | All5Bits; // 523035

    private sealed class TurnRow
    {
        public int Hp, Block, Incoming, EndBlock, EndDmg, EndLoss, HpLossNow, BlockReachable, HpLossMin, Flags;
        public bool LethalNow => (Flags & TurnFlag.LethalNow) != 0;
        public bool LethalUnav => (Flags & TurnFlag.LethalUnavoidable) != 0;
    }

    private sealed class FoeRow
    {
        public int OwnerRow, ToKill, DmgReachable, IncomingFrom, Flags;
        public bool Kill => (Flags & FoeFlag.Kill) != 0;
        public bool Guarded => (Flags & FoeFlag.Guarded) != 0;
    }

    private sealed class ForecastRow
    {
        public int OwnerRow, Ahead, IntentType, Hits, DmgSeat0;
    }

    private sealed class EncodedView
    {
        public byte[] Bytes = Array.Empty<byte>();
        public TurnRow Turn = new TurnRow();
        public List<FoeRow> Foes = new List<FoeRow>();
        public List<ForecastRow> Forecast = new List<ForecastRow>();
        public List<string> Problems = new List<string>();
        public int NTables;
        public bool DeepSideEffect;
        public bool ExactMismatch;
    }

    private sealed class MultiFlagSnap
    {
        public EncodedView Base = null!;      // 15131
        public EncodedView Other4 = null!;    // All5Mask ^ targetBit (verifies flag independence!)
        public EncodedView TargetOn = null!;  // Base15131 | targetBit
        public EncodedView All5 = null!;      // 523035
    }

    private sealed class ScriptedObserver : IEpisodeObserver
    {
        public Action<RunContext, Decision>? On;
        public Action<RunContext, EpisodeResult>? OnEnd;
        public void OnEpisodeStart(RunContext ctx) { }
        public void OnDecision(RunContext ctx, Decision decision, int chosen, bool auto) => On?.Invoke(ctx, decision);
        public void OnTerminalState(RunContext ctx, EpisodeResult provisional) => OnEnd?.Invoke(ctx, provisional);
        public void OnEpisodeEnd(EpisodeResult result) { }
    }

    private sealed class PlaySequencePolicy : IPolicy
    {
        private readonly string[] _playIds;
        private int _idx;
        public PlaySequencePolicy(params string[] playIds) => _playIds = playIds;

        public int Decide(Decision d)
        {
            if (d.Kind == DecisionKind.Combat && _idx < _playIds.Length)
            {
                string want = _playIds[_idx];
                for (int i = 0; i < d.Actions.Count; i++)
                {
                    LegalAction a = d.Actions[i];
                    if (a.Verb == Verb.PlayCard && a.Source.Card != null && a.Source.Card.Id.Entry == want)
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

    private static EncodedView EncodeOne(ObsRuntime.Loaded l, RunContext ctx, Decision d, int flags)
    {
        ObsEncoder enc = ObsRuntime.NewEncoder(l);
        enc.Options = EncoderOptions.FromResetFlags(flags, 0, -1);
        ObsEncoder refEnc = ObsRuntime.NewEncoder(l);
        refEnc.Options = enc.Options.Clone();
        refEnc.Options.ExactGameCalls = true;

        ulong sig0 = DeepSignature.Compute(ctx.Run);
        enc.EncodeDecision(d, 1, 0, 0);
        byte[] bytes = enc.Payload.ToArray();
        ulong sig1 = DeepSignature.Compute(ctx.Run);

        refEnc.EncodeDecision(d, 1, 0, 0);
        byte[] refBytes = refEnc.Payload.ToArray();

        List<string> problems = FrameCheck.Problems(bytes, out FrameCheck.View v);
        EncodedView ev = new EncodedView
        {
            Bytes = bytes,
            Problems = problems,
            NTables = v.H(Hd.NTables),
            DeepSideEffect = sig0 != sig1,
            ExactMismatch = !EncodeChecker.SameIgnoringHostUs(bytes, refBytes),
        };

        int[] w = MemoryMarshal.Cast<byte, int>(bytes).ToArray();
        int endV1 = SchemaV1.DataOffsetWords;
        for (int t = 0; t < SchemaV1.NTables; t++)
        {
            int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
            int nRows = w[dir + 1];
            int dataOff = w[dir + 3] / 4;
            endV1 = dataOff + nRows * SchemaV1.NCols[t];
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
                ev.Turn = new TurnRow
                {
                    Hp = w[dataOff + TurnC.Hp],
                    Block = w[dataOff + TurnC.Block],
                    Incoming = w[dataOff + TurnC.Incoming],
                    EndBlock = w[dataOff + TurnC.EndBlock],
                    EndDmg = w[dataOff + TurnC.EndDmg],
                    EndLoss = w[dataOff + TurnC.EndLoss],
                    HpLossNow = w[dataOff + TurnC.HpLossNow],
                    BlockReachable = w[dataOff + TurnC.BlockReachable],
                    HpLossMin = w[dataOff + TurnC.HpLossMin],
                    Flags = w[dataOff + TurnC.Flags],
                };
            }
            else if (tid == SchemaX1.FoeTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int off = dataOff + r * nCols;
                    ev.Foes.Add(new FoeRow
                    {
                        OwnerRow = w[off + FoeC.OwnerRow],
                        ToKill = w[off + FoeC.ToKill],
                        DmgReachable = w[off + FoeC.DmgReachable],
                        IncomingFrom = w[off + FoeC.IncomingFrom],
                        Flags = w[off + FoeC.Flags],
                    });
                }
            }
            else if (tid == SchemaX1.ForecastTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int off = dataOff + r * nCols;
                    ev.Forecast.Add(new ForecastRow
                    {
                        OwnerRow = w[off + ForecastC.OwnerRow],
                        Ahead = w[off + ForecastC.Ahead],
                        IntentType = w[off + ForecastC.IntentType],
                        Hits = w[off + ForecastC.Hits],
                        DmgSeat0 = w[off + ForecastC.DmgSeat0],
                    });
                }
            }
            pos = dataOff + nRows * nCols;
        }
        return ev;
    }

    private static MultiFlagSnap EncodeMulti(ObsRuntime.Loaded l, RunContext ctx, Decision d, int targetBit)
    {
        return new MultiFlagSnap
        {
            Base = EncodeOne(l, ctx, d, Base15131),
            Other4 = EncodeOne(l, ctx, d, All5Mask ^ targetBit),
            TargetOn = EncodeOne(l, ctx, d, Base15131 | targetBit),
            All5 = EncodeOne(l, ctx, d, All5Mask),
        };
    }

    private static async Task ClearHandAsync(RunContext ctx)
    {
        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
        foreach (CardModel c in pcs.Hand.Cards.ToList())
        {
            await CardPileCmd.Add(c, PileType.Discard);
        }
    }

    private static void ForceEnemyMove(Creature enemy, string stateId)
    {
        MonsterModel m = enemy.Monster!;
        MoveState st = (MoveState)m.MoveStateMachine!.States[stateId];
        m.SetMoveImmediate(st, forceTransition: true);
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

        void CheckClean(EncodedView ev, string tag)
        {
            Check(ev.Problems.Count == 0, $"{tag}: FrameCheck problems: {string.Join("; ", ev.Problems)}");
            Check(!ev.DeepSideEffect, $"{tag}: DeepSignature changed!");
            Check(!ev.ExactMismatch, $"{tag}: HookCache != ExactGameCalls");
        }

        void CheckMultiClean(MultiFlagSnap s, string tag, bool expectOther4SameAsBase = true)
        {
            CheckClean(s.Base, tag + "/base");
            CheckClean(s.Other4, tag + "/other4");
            CheckClean(s.TargetOn, tag + "/on");
            CheckClean(s.All5, tag + "/all5");
            Check(s.Base.NTables == 27 && s.TargetOn.NTables == 27 && s.All5.NTables == 27,
                $"{tag}: NTables changed (base={s.Base.NTables}, on={s.TargetOn.NTables}, all5={s.All5.NTables})");
            if (expectOther4SameAsBase)
            {
                Check(EncodeChecker.SameIgnoringHostUs(s.Base.Bytes, s.Other4.Bytes),
                    $"{tag}: other 4 flags leaked into target-OFF frame!");
            }
        }

        // =========================================================================
        //  0. Protocol, bit masks, hashes, zero-shape-change check
        // =========================================================================
        Check(Base15131 == 15131, $"Base15131={Base15131} != 15131");
        Check((Base15131 | ResetFlag.CalcTainted) == 31515, "mask bit 14 != 31515");
        Check((Base15131 | ResetFlag.CalcWitheringPresence) == 47899, "mask bit 15 != 47899");
        Check((Base15131 | ResetFlag.CalcSteamEruption) == 80667, "mask bit 16 != 80667");
        Check((Base15131 | ResetFlag.CalcFoolDoubleBlock) == 146203, "mask bit 17 != 146203");
        Check((Base15131 | ResetFlag.CalcFoolStretchOnce) == 277275, "mask bit 18 != 277275");
        Check(All5Mask == 523035, $"All5Mask={All5Mask} != 523035");
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash {l.Vocab.Hash} != {ExpectedVocabHash}");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash {l.CatalogHash} != {ExpectedCatalogHash}");
        {
            int fool = l.Vocab.Id("character", "FOOL");
            int[] masksToAccept = { 15131, 31515, 47899, 80667, 146203, 277275, 523035 };
            int phase = 0;
            List<byte[]> accepted = new List<byte[]>();
            ScriptTransport t = new ScriptTransport(tr =>
            {
                byte[]? last = tr.Last;
                if (phase > 0 && phase <= masksToAccept.Length)
                {
                    accepted.Add(last!);
                }
                if (phase < masksToAccept.Length)
                {
                    int m = masksToAccept[phase++];
                    return ScriptTransport.Reset(fool, 10, SeedCodec.Encode("CALC2PROTO01"), flags: m);
                }
                if (phase == masksToAccept.Length)
                {
                    phase++;
                    return ScriptTransport.Reset(fool, 10, SeedCodec.Encode("CALC2PROTO01"), flags: All5Mask | (1 << 25));
                }
                if (phase == masksToAccept.Length + 1)
                {
                    phase++;
                    Check(last != null && ScriptTransport.Msg(last) == MsgType.Error && ScriptTransport.GlobalOf(last, 0) == ErrorCode.BadMessage,
                        "protocol: undefined bit 25 must be rejected");
                    return ScriptTransport.Quit();
                }
                return null;
            });
            ProtocolServer srv = new ProtocolServer(session, t, ObsRuntime.NewEncoder(l), new ServeOptions());
            Check(srv.Serve() == 0, "protocol: clean exit");
            Check(accepted.Count == masksToAccept.Length, $"protocol: accepted {accepted.Count}/{masksToAccept.Length}");
            foreach (byte[] frame in accepted)
            {
                List<string> probs = FrameCheck.Problems(frame, out FrameCheck.View fv);
                Check(probs.Count == 0 && fv.H(Hd.NTables) == 27, $"protocol accepted frame invalid: {string.Join("; ", probs)}");
            }
            facts["protocol"] = new { masks = masksToAccept, rejected_bit = 25, n_tables = 27 };
        }

        // =========================================================================
        //  1. TAINTED (bit 14 = 16384): Infested Prism multi-hit, positive-net skill,
        //     Vulnerable multiplicative amp, Artifact blocking 1st trigger, ReplayCount=1
        // =========================================================================
        {
            // 1a: Multi-hit 6x3=18, VitalSpark=3, 2 Tainted Defends(5) -> play 0 optimal (loss=18, blkR=0, LethalUnav=1).
            // Live verification: actually play 1 Tainted Defend -> HP loss = 9x3 - 5 = 22 (not 13).
            MultiFlagSnap? snap = null;
            int hpBefore = -1, hpAfter = -1;
            int step = 0;
            bool stop = false;
            var obs = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop) return;
                    if (step == 0)
                    {
                        snap = EncodeMulti(l, ctx, d, ResetFlag.CalcTainted);
                        // Give enough HP before live play so we can observe exact delta 22
                        ScenarioTools.SetHp(ctx, 60);
                        hpBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step == 2)
                    {
                        hpAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stop = true;
                    }
                    step++;
                },
            };
            EpisodeResult r = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2TAINT01",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-tainted-multihit",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 18);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "WHIRLWIND_MOVE");
                    },
                    StopWhen = _ => stop,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs);
            Check(r.Abort == null && snap != null, $"tainted-1a aborted: {r.Abort?.Message}");
            if (snap != null)
            {
                CheckMultiClean(snap, "tainted-1a");
                // Legacy OFF: 10 block -> lossMin=8, LethalUnav=false
                Check(snap.Base.Turn.Incoming == 18 && snap.Base.Turn.HpLossNow == 18
                      && snap.Base.Turn.BlockReachable == 10 && snap.Base.Turn.HpLossMin == 8
                      && snap.Base.Turn.LethalNow && !snap.Base.Turn.LethalUnav,
                    $"tainted-1a OFF unexpected: inc={snap.Base.Turn.Incoming} blkR={snap.Base.Turn.BlockReachable} lossMin={snap.Base.Turn.HpLossMin}");
                // Truth ON: playing Defend(5) adds +9 dmg (9x3=27), so play 0 -> blkR=0, lossMin=18, LethalUnav=true
                Check(snap.TargetOn.Turn.BlockReachable == 0 && snap.TargetOn.Turn.HpLossMin == 18
                      && snap.TargetOn.Turn.LethalNow && snap.TargetOn.Turn.LethalUnav
                      && EncodeChecker.SameIgnoringHostUs(snap.TargetOn.Bytes, snap.All5.Bytes),
                    $"tainted-1a ON unexpected: blkR={snap.TargetOn.Turn.BlockReachable} lossMin={snap.TargetOn.Turn.HpLossMin} unav={snap.TargetOn.Turn.LethalUnav}");
                Check(hpBefore - hpAfter == 22, $"tainted-1a live HP delta expected 22 (9x3 - 5), got {hpBefore - hpAfter}");
            }

            // 1b: Positive-net Tainted Skill (LEG_SWEEP: 11 block vs 6x3, +3 VitalSpark -> 9x3=27 - 11 = 16 < 18, netBlock=2)
            // Live verification: play LEG_SWEEP -> HP loss = 16 (survives 18 HP!).
            MultiFlagSnap? snap1b = null;
            int hp1bBefore = -1, hp1bAfter = -1, step1b = 0;
            bool stop1b = false;
            var obs1b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1b) return;
                    if (step1b == 0)
                    {
                        snap1b = EncodeMulti(l, ctx, d, ResetFlag.CalcTainted);
                        hp1bBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step1b == 2)
                    {
                        hp1bAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stop1b = true;
                    }
                    step1b++;
                },
            };
            EpisodeResult r1b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2TAINT02",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-tainted-posnet",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 18);
                        // BACKFLIP+: 8 block? Use LEG_SWEEP (11 block, 2 cost, Skill, also applies Weak -> use BLUR+ 8 or DEFEND+ 8 or LEAP 9 or DEFLECT+ 7? Wait: LEG_SWEEP applies Weak which reduces 9->6! Use BLUR or BACKFLIP+ or DASH? No, DASH is Attack! Use FOOTWORK/DEX+3 + DEFEND(8) -> 11 block pure Skill!)
                        await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", 6, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0); // 5 + 6 = 11 block Skill
                        ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "WHIRLWIND_MOVE");
                    },
                    StopWhen = _ => stop1b,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs1b);
            Check(r1b.Abort == null && snap1b != null, $"tainted-1b aborted: {r1b.Abort?.Message}");
            if (snap1b != null)
            {
                CheckMultiClean(snap1b, "tainted-1b");
                // Defend(11) - +9 Tainted = net 2 block -> 27 - 11 = 16 loss, survives 18 HP!
                Check(snap1b.Base.Turn.BlockReachable == 11 && snap1b.Base.Turn.HpLossMin == 7,
                    $"tainted-1b OFF unexpected: blkR={snap1b.Base.Turn.BlockReachable} lossMin={snap1b.Base.Turn.HpLossMin}");
                Check(snap1b.TargetOn.Turn.BlockReachable == 2 && snap1b.TargetOn.Turn.HpLossMin == 16
                      && snap1b.TargetOn.Turn.LethalNow && !snap1b.TargetOn.Turn.LethalUnav,
                    $"tainted-1b ON unexpected: blkR={snap1b.TargetOn.Turn.BlockReachable} lossMin={snap1b.TargetOn.Turn.HpLossMin}");
                Check(hp1bBefore - hp1bAfter == 16, $"tainted-1b live HP delta expected 16, got {hp1bBefore - hp1bAfter}");
            }

            // 1c: Vulnerable + Tainted multiplicative amplification: 6x3 with Vuln(1) -> 9x3=27;
            // playing Tainted Defend(11) adds +3 additive -> floor((6+3)*1.5)=13 -> 13x3=39 (+12 > 11 block) -> loss=28 > 27!
            MultiFlagSnap? snap1c = null;
            int hp1cBefore = -1, hp1cAfter = -1, step1c = 0;
            bool stop1c = false;
            var obs1c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1c) return;
                    if (step1c == 0)
                    {
                        snap1c = EncodeMulti(l, ctx, d, ResetFlag.CalcTainted);
                        hp1cBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step1c == 2)
                    {
                        hp1cAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stop1c = true;
                    }
                    step1c++;
                },
            };
            EpisodeResult r1c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2TAINT03",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-tainted-vuln",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 60);
                        await ScenarioTools.ApplyPower(ctx, "VULNERABLE_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", 6, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0); // 11 block Skill
                        ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "WHIRLWIND_MOVE");
                    },
                    StopWhen = _ => stop1c,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs1c);
            Check(r1c.Abort == null && snap1c != null, $"tainted-1c aborted: {r1c.Abort?.Message}");
            if (snap1c != null)
            {
                CheckMultiClean(snap1c, "tainted-1c");
                Check(snap1c.TargetOn.Turn.Incoming == 27 && snap1c.TargetOn.Turn.BlockReachable == 0 && snap1c.TargetOn.Turn.HpLossMin == 27,
                    $"tainted-1c ON unexpected: inc={snap1c.TargetOn.Turn.Incoming} blkR={snap1c.TargetOn.Turn.BlockReachable} lossMin={snap1c.TargetOn.Turn.HpLossMin}");
                Check(hp1cBefore - hp1cAfter == 28, $"tainted-1c live HP delta expected 28 (13x3 - 11), got {hp1cBefore - hp1cAfter}");
            }

            // 1d: Artifact(1) absorbs 1st Tainted trigger, 2nd triggers +9 -> optimal plays 1 Defend (blkR=5, lossMin=13).
            MultiFlagSnap? snap1d = null;
            bool stop1d = false;
            var obs1d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1d) return;
                    snap1d = EncodeMulti(l, ctx, d, ResetFlag.CalcTainted);
                    stop1d = true;
                },
            };
            EpisodeResult r1d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2TAINT04",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-tainted-artifact",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 50);
                        await ScenarioTools.ApplyPower(ctx, "ARTIFACT_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "WHIRLWIND_MOVE");
                    },
                    StopWhen = _ => stop1d,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs1d);
            Check(r1d.Abort == null && snap1d != null, $"tainted-1d aborted: {r1d.Abort?.Message}");
            if (snap1d != null)
            {
                CheckMultiClean(snap1d, "tainted-1d");
                Check(snap1d.TargetOn.Turn.BlockReachable == 5 && snap1d.TargetOn.Turn.HpLossMin == 13,
                    $"tainted-1d ON expected blkR=5 lossMin=13, got blkR={snap1d.TargetOn.Turn.BlockReachable} lossMin={snap1d.TargetOn.Turn.HpLossMin}");
            }

            // 1e: ReplayCount=1 on Tainted Skill: Defend(11) x 2 = 22 block, triggers Tainted TWICE (+6 -> 12x3=36 -> +18 dmg, netBlock=4, lossMin=14).
            MultiFlagSnap? snap1e = null;
            bool stop1e = false;
            var obs1e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1e) return;
                    snap1e = EncodeMulti(l, ctx, d, ResetFlag.CalcTainted);
                    stop1e = true;
                },
            };
            EpisodeResult r1e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2TAINT05",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-tainted-replay",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 50);
                        await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", 6, ctx.LocalPlayer.Creature);
                        CardModel c = await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        c.BaseReplayCount = 1;
                        ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "WHIRLWIND_MOVE");
                    },
                    StopWhen = _ => stop1e,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs1e);
            Check(r1e.Abort == null && snap1e != null, $"tainted-1e aborted: {r1e.Abort?.Message}");
            if (snap1e != null)
            {
                CheckMultiClean(snap1e, "tainted-1e");
                Check(snap1e.Base.Turn.BlockReachable == 22 && snap1e.Base.Turn.HpLossMin == 0,
                    $"tainted-1e OFF expected blkR=22 lossMin=0, got {snap1e.Base.Turn.BlockReachable}/{snap1e.Base.Turn.HpLossMin}");
                Check(snap1e.TargetOn.Turn.BlockReachable == 4 && snap1e.TargetOn.Turn.HpLossMin == 14,
                    $"tainted-1e ON expected blkR=4 lossMin=14, got {snap1e.TargetOn.Turn.BlockReachable}/{snap1e.TargetOn.Turn.HpLossMin}");
            }
            facts["fix1_tainted"] = "verified (multihit, posnet, vuln_amp, artifact, replay + live deltas)";
        }

        // =========================================================================
        //  2. WITHERING PRESENCE (bit 15 = 32768): Aeonglass WitherUpgradeCount scaling,
        //     CardsLeft=1 (1 vs 2 cards), CardsLeft=2 stop-at-1, multi-card wrap (6 vs 7),
        //     ReplayCount=1 crossing counter, Buffer=1 EOT settlement order
        // =========================================================================
        {
            static void SetupAeonglassState(RunContext ctx, int cardsLeft, int upgradeCount)
            {
                Creature ae = ScenarioTools.CombatState(ctx)._enemies[0];
                ((Aeonglass)ae.Monster!).WitherUpgradeCount = upgradeCount;
                WitheringPresencePower wp = ae.GetPower<WitheringPresencePower>()!;
                wp.DynamicVars["CardsLeft"].BaseValue = cardsLeft;
            }

            // 2a-i: CardsLeft=1, WitherUpgradeCount=2 (nextWither=9), EbbMove=26, HP=26, 1 Defend(5) -> play 0 optimal (LethalUnav=1).
            // Live verification: playing 1 Defend at 60 HP loses 9 + 26 - 5 = 30 HP!
            MultiFlagSnap? s2a1 = null;
            int hp2a1Before = -1, hp2a1After = -1, step2a1 = 0;
            bool stop2a1 = false;
            var obs2a1 = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2a1) return;
                    if (step2a1 == 0)
                    {
                        s2a1 = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                        ScenarioTools.SetHp(ctx, 60);
                        hp2a1Before = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step2a1 == 2)
                    {
                        hp2a1After = ctx.LocalPlayer.Creature.CurrentHp;
                        stop2a1 = true;
                    }
                    step2a1++;
                },
            };
            EpisodeResult r2a1 = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH01",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-1card",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        ScenarioTools.SetHp(ctx, 26);
                        SetupAeonglassState(ctx, cardsLeft: 1, upgradeCount: 2);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stop2a1,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs2a1);
            Check(r2a1.Abort == null && s2a1 != null, $"wither-2a1 aborted: {r2a1.Abort?.Message}");
            if (s2a1 != null)
            {
                CheckMultiClean(s2a1, "wither-2a1");
                Check(s2a1.Base.Turn.Incoming == 26 && s2a1.Base.Turn.BlockReachable == 5 && s2a1.Base.Turn.HpLossMin == 21 && !s2a1.Base.Turn.LethalUnav,
                    $"wither-2a1 OFF unexpected: blkR={s2a1.Base.Turn.BlockReachable} lossMin={s2a1.Base.Turn.HpLossMin}");
                Check(s2a1.TargetOn.Turn.BlockReachable == 0 && s2a1.TargetOn.Turn.HpLossMin == 26 && s2a1.TargetOn.Turn.LethalUnav
                      && EncodeChecker.SameIgnoringHostUs(s2a1.TargetOn.Bytes, s2a1.All5.Bytes),
                    $"wither-2a1 ON unexpected: blkR={s2a1.TargetOn.Turn.BlockReachable} lossMin={s2a1.TargetOn.Turn.HpLossMin} unav={s2a1.TargetOn.Turn.LethalUnav}");
                Check(hp2a1Before - hp2a1After == 30, $"wither-2a1 live HP delta expected 30 (9 + 26 - 5), got {hp2a1Before - hp2a1After}");
            }

            // 2a-ii: CardsLeft=1, WitherUpgradeCount=2 (nextWither=9), EbbMove=26, HP=26, 2 Defends(5) -> play BOTH -> 9+26-10=25 (survives!), blkR=1.
            MultiFlagSnap? s2a2 = null;
            int hp2a2Before = -1, hp2a2After = -1, step2a2 = 0;
            bool stop2a2 = false;
            var obs2a2 = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2a2) return;
                    if (step2a2 == 0)
                    {
                        s2a2 = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                        hp2a2Before = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step2a2 == 3)
                    {
                        hp2a2After = ctx.LocalPlayer.Creature.CurrentHp;
                        stop2a2 = true;
                    }
                    step2a2++;
                },
            };
            EpisodeResult r2a2 = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH02",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-2cards",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 26);
                        SetupAeonglassState(ctx, cardsLeft: 1, upgradeCount: 2);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stop2a2,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT", "DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs2a2);
            Check(r2a2.Abort == null && s2a2 != null, $"wither-2a2 aborted: {r2a2.Abort?.Message}");
            if (s2a2 != null)
            {
                CheckMultiClean(s2a2, "wither-2a2");
                Check(s2a2.TargetOn.Turn.BlockReachable == 1 && s2a2.TargetOn.Turn.HpLossMin == 25
                      && s2a2.TargetOn.Turn.LethalNow && !s2a2.TargetOn.Turn.LethalUnav,
                    $"wither-2a2 ON expected blkR=1 lossMin=25, got blkR={s2a2.TargetOn.Turn.BlockReachable} lossMin={s2a2.TargetOn.Turn.HpLossMin}");
                Check(hp2a2Before - hp2a2After == 25, $"wither-2a2 live HP delta expected 25, got {hp2a2Before - hp2a2After}");
            }

            // 2b: CardsLeft=2, WitherUpgradeCount=2 (9), 2 Defends(5) -> stop at 1 card (0 Withers, loss=21, blkR=5)!
            MultiFlagSnap? s2b = null;
            bool stop2b = false;
            var obs2b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2b) return;
                    s2b = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                    stop2b = true;
                },
            };
            EpisodeResult r2b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH03",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-stop1",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 50);
                        SetupAeonglassState(ctx, cardsLeft: 2, upgradeCount: 2);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stop2b,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2b);
            Check(r2b.Abort == null && s2b != null, $"wither-2b aborted: {r2b.Abort?.Message}");
            if (s2b != null)
            {
                CheckMultiClean(s2b, "wither-2b");
                Check(s2b.Base.Turn.BlockReachable == 10 && s2b.Base.Turn.HpLossMin == 16,
                    $"wither-2b OFF expected blkR=10 lossMin=16, got {s2b.Base.Turn.BlockReachable}/{s2b.Base.Turn.HpLossMin}");
                Check(s2b.TargetOn.Turn.BlockReachable == 5 && s2b.TargetOn.Turn.HpLossMin == 21,
                    $"wither-2b ON expected blkR=5 lossMin=21, got {s2b.TargetOn.Turn.BlockReachable}/{s2b.TargetOn.Turn.HpLossMin}");
            }

            // 2c: Multi-card counter wrap: CardsLeft=1, WitherUpgradeCount=2 (9), 7 Defends(5), energy=7, incoming=26+14=40 (via Str+14 on Aeonglass).
            // N=6 -> K=1 Wither(9), 30 block -> loss = 9+40-30 = 19, netBlock=21.
            // N=7 -> K=2 Withers(18), 35 block -> loss = 18+40-35 = 23 > 19. Optimal stops at 6!
            MultiFlagSnap? s2c = null;
            bool stop2c = false;
            var obs2c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2c) return;
                    s2c = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                    stop2c = true;
                },
            };
            EpisodeResult r2c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH04",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-wrap",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 7, 0);
                        ScenarioTools.SetHp(ctx, 60);
                        SetupAeonglassState(ctx, cardsLeft: 1, upgradeCount: 2);
                        await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", 14, ScenarioTools.CombatState(ctx)._enemies[0]);
                        for (int i = 0; i < 7; i++)
                        {
                            await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        }
                    },
                    StopWhen = _ => stop2c,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2c);
            Check(r2c.Abort == null && s2c != null, $"wither-2c aborted: {r2c.Abort?.Message}");
            if (s2c != null)
            {
                CheckMultiClean(s2c, "wither-2c");
                Check(s2c.Base.Turn.BlockReachable == 35 && s2c.Base.Turn.HpLossMin == 5,
                    $"wither-2c OFF expected blkR=35 lossMin=5, got {s2c.Base.Turn.BlockReachable}/{s2c.Base.Turn.HpLossMin}");
                Check(s2c.TargetOn.Turn.BlockReachable == 21 && s2c.TargetOn.Turn.HpLossMin == 19,
                    $"wither-2c ON expected blkR=21 lossMin=19, got {s2c.TargetOn.Turn.BlockReachable}/{s2c.TargetOn.Turn.HpLossMin}");
            }

            // 2d: ReplayCount=1 crosses CardsLeft=2 (2 plays -> 1 Wither of 9, 10 block -> netBlock=1, lossMin=25).
            MultiFlagSnap? s2d = null;
            bool stop2d = false;
            var obs2d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2d) return;
                    s2d = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                    stop2d = true;
                },
            };
            EpisodeResult r2d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH05",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-replay",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        ScenarioTools.SetHp(ctx, 50);
                        SetupAeonglassState(ctx, cardsLeft: 2, upgradeCount: 2);
                        CardModel c = await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0);
                        c.BaseReplayCount = 1;
                    },
                    StopWhen = _ => stop2d,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2d);
            Check(r2d.Abort == null && s2d != null, $"wither-2d aborted: {r2d.Abort?.Message}");
            if (s2d != null)
            {
                CheckMultiClean(s2d, "wither-2d");
                Check(s2d.Base.Turn.BlockReachable == 10 && s2d.Base.Turn.HpLossMin == 16,
                    $"wither-2d OFF expected blkR=10 lossMin=16, got {s2d.Base.Turn.BlockReachable}/{s2d.Base.Turn.HpLossMin}");
                Check(s2d.TargetOn.Turn.BlockReachable == 1 && s2d.TargetOn.Turn.HpLossMin == 25,
                    $"wither-2d ON expected blkR=1 lossMin=25, got {s2d.TargetOn.Turn.BlockReachable}/{s2d.TargetOn.Turn.HpLossMin}");
            }

            // 2e: Buffer=1 settlement order: CardsLeft=1, nextWither=3, EbbMove=26, 1 Defend(2 via Dex=-3).
            // Play 0: Buffer eats 26 -> loss=0! Play 1: Wither(3) breaks 2 block -> 1 unblocked eats Buffer -> EbbMove hits for 26!
            MultiFlagSnap? s2e = null;
            int hp2eBefore = -1, hp2eAfter = -1, step2e = 0;
            bool stop2e = false;
            var obs2e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2e) return;
                    if (step2e == 0)
                    {
                        s2e = EncodeMulti(l, ctx, d, ResetFlag.CalcWitheringPresence);
                        hp2eBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (step2e == 2)
                    {
                        hp2eAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stop2e = true;
                    }
                    step2e++;
                },
            };
            EpisodeResult r2e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WITH06",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-wither-buffer",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "AEONGLASS_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        ScenarioTools.SetHp(ctx, 50);
                        SetupAeonglassState(ctx, cardsLeft: 1, upgradeCount: 0); // nextWither = 3
                        await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", -3, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_SILENT", PileType.Hand, upgrades: 0); // 2 block
                    },
                    StopWhen = _ => stop2e,
                },
            }, new PlaySequencePolicy("DEFEND_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 4 }, obs2e);
            Check(r2e.Abort == null && s2e != null, $"wither-2e aborted: {r2e.Abort?.Message}");
            if (s2e != null)
            {
                CheckMultiClean(s2e, "wither-2e");
                Check(s2e.TargetOn.Turn.HpLossNow == 0 && s2e.TargetOn.Turn.HpLossMin == 0 && s2e.TargetOn.Turn.BlockReachable == 0,
                    $"wither-2e ON expected loss=0 blkR=0, got loss={s2e.TargetOn.Turn.HpLossMin} blkR={s2e.TargetOn.Turn.BlockReachable}");
                Check(hp2eBefore - hp2eAfter == 26, $"wither-2e live HP delta expected 26 (Wither ate Buffer!), got {hp2eBefore - hp2eAfter}");
            }
            facts["fix2_withering_presence"] = "verified (1card_lethal, 2card_survive, stop_before_trigger, 6vs7_wrap, replay, buffer_order + live deltas)";
        }

        // =========================================================================
        //  3. STEAM ERUPTION & EXPLOSIVE (bit 16 = 65536):
        //     3a: WaterfallGiant lifecycle (alive Guarded/Kill=0 -> AboutToBlow FORECAST -> ExplodeMove lethal/non-lethal)
        //     3b: ExplosivePower (Poison kill INCOMING, Doom kill INCOMING+loss, Intangible+1 Block=0 loss)
        // =========================================================================
        {
            // 3a: Real WATERFALL_GIANT_BOSS lifecycle (A10, SteamEruptionPower = 20):
            //   Decision 0: Giant alive with SE=20 & 5 HP + Strike(6) -> FOE.GUARDED=1, FOE.KILL=0 (OFF: 0, 1). Play Strike -> drops to 0 HP!
            //   Decision 1: Giant immediately on ABOUT_TO_BLOW_MOVE (StunIntent, SE=20, HP=Infinite) -> FORECAST AHEAD=1 DmgSeat0=20 (OFF: 0). End Turn!
            //   Decision 2: Giant on EXPLODE_MOVE (DeathBlowIntent=20) -> TURN.INCOMING=20, HP_LOSS_NOW=20. End Turn -> live HP delta == 20!
            MultiFlagSnap? wgAlive = null, wgAboutToBlow = null, wgExplode = null;
            int wgHpBeforeExplode = -1, wgHpAfterExplode = -1;
            int wgStep = 0;
            bool stopWg = false;
            var obsWg = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stopWg) return;
                    if (d.Kind != DecisionKind.Combat)
                    {
                        if (wgStep >= 3)
                        {
                            wgHpAfterExplode = ctx.LocalPlayer.Creature.CurrentHp;
                            stopWg = true;
                        }
                        return;
                    }
                    if (wgStep == 0)
                    {
                        wgAlive = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                    }
                    else if (wgStep == 1)
                    {
                        wgAboutToBlow = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                    }
                    else if (wgStep == 2)
                    {
                        wgExplode = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                        wgHpBeforeExplode = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    wgStep++;
                },
                OnEnd = (ctx, _) =>
                {
                    if (!stopWg && wgStep >= 3)
                    {
                        wgHpAfterExplode = ctx.LocalPlayer.Creature.CurrentHp;
                        stopWg = true;
                    }
                },
            };
            EpisodeResult rWg = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WG00001",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-waterfall-giant",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 40);
                        Creature giant = ScenarioTools.CombatState(ctx)._enemies[0];
                        giant.SetCurrentHpInternal(5);
                        await ScenarioTools.ApplyPower(ctx, "STEAM_ERUPTION_POWER", 20, giant);
                        await ScenarioTools.AddCard(ctx, "STRIKE_SILENT", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stopWg,
                },
            }, new PlaySequencePolicy("STRIKE_SILENT"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 5 }, obsWg);
            Check(rWg.Abort == null && wgAlive != null && wgAboutToBlow != null && wgExplode != null,
                $"wg-3a incomplete/aborted: step={wgStep} abort={rWg.Abort?.Message}");

            // 3a-vuln & lethal: ABOUT_TO_BLOW_MOVE with Vulnerable(1) -> FORECAST AHEAD=1 == 30;
            // EXPLODE_MOVE at HP=20 with 0 energy -> LethalNow=1 & LethalUnav=1!
            MultiFlagSnap? wgAboutToBlowVuln = null, wgExplodeLethal = null;
            int wgVStep = 0;
            bool stopWgV = false;
            var obsWgV = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stopWgV) return;
                    if (wgVStep == 1)
                    {
                        wgAboutToBlowVuln = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                        PowerCmd.Remove<VulnerablePower>(ctx.LocalPlayer.Creature).GetAwaiter().GetResult();
                        ScenarioTools.SetHp(ctx, 20);
                    }
                    else if (wgVStep == 2)
                    {
                        wgExplodeLethal = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                        stopWgV = true;
                    }
                    wgVStep++;
                },
            };
            EpisodeResult rWgV = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2WG00002",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-waterfall-giant-vuln-lethal",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                        await ctx.Quiescence();
                        // Exhaust draw/hand so Turn 2 draws zero Defends -> cleanly tests LethalUnavoidable=1 at HP=20!
                        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                        foreach (CardModel c in pcs.AllCards.ToList())
                        {
                            await CardPileCmd.Add(c, PileType.Exhaust);
                        }
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 40);
                        await ScenarioTools.ApplyPower(ctx, "VULNERABLE_POWER", 1, ctx.LocalPlayer.Creature);
                        Creature giant = ScenarioTools.CombatState(ctx)._enemies[0];
                        giant.SetCurrentHpInternal(5);
                        await ScenarioTools.ApplyPower(ctx, "STEAM_ERUPTION_POWER", 20, giant);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stopWgV,
                },
            }, new PlaySequencePolicy("STRIKE_IRONCLAD"),
               new EpisodeOptions { MaxPolicyDecisions = 20, MaxCombatTurns = 5 }, obsWgV);
            Check(rWgV.Abort == null && wgAboutToBlowVuln != null && wgExplodeLethal != null,
                $"wg-3a-vuln incomplete/aborted: step={wgVStep} abort={rWgV.Abort?.Message}");

            if (wgAlive != null && wgAboutToBlow != null && wgAboutToBlowVuln != null && wgExplode != null && wgExplodeLethal != null)
            {
                CheckMultiClean(wgAlive, "wg-alive");
                CheckMultiClean(wgAboutToBlow, "wg-about-to-blow");
                CheckMultiClean(wgAboutToBlowVuln, "wg-about-to-blow-vuln");
                CheckMultiClean(wgExplode, "wg-explode");
                CheckMultiClean(wgExplodeLethal, "wg-explode-lethal");

                // Phase 1: alive with SE=20 & 5 HP vs Strike(6): OFF claims Kill=1,Guarded=0; ON marks Guarded=1,Kill=0!
                Check(wgAlive.Base.Foes.Count == 1 && wgAlive.Base.Foes[0].Kill && !wgAlive.Base.Foes[0].Guarded,
                    $"wg-alive OFF expected Kill=1 Guarded=0, got Kill={wgAlive.Base.Foes[0].Kill} Guarded={wgAlive.Base.Foes[0].Guarded}");
                Check(wgAlive.TargetOn.Foes.Count == 1 && !wgAlive.TargetOn.Foes[0].Kill && wgAlive.TargetOn.Foes[0].Guarded
                      && EncodeChecker.SameIgnoringHostUs(wgAlive.TargetOn.Bytes, wgAlive.All5.Bytes),
                    $"wg-alive ON expected Kill=0 Guarded=1, got Kill={wgAlive.TargetOn.Foes[0].Kill} Guarded={wgAlive.TargetOn.Foes[0].Guarded}");

                // Phase 2: ABOUT_TO_BLOW_MOVE FORECAST AHEAD=1 (EXPLODE_MOVE DeathBlowIntent):
                // OFF projects DmgSeat0 == 0 (bug!), ON projects DmgSeat0 == 20 (normal) and 30 (with Vulnerable)!
                ForecastRow? fOff1 = wgAboutToBlow.Base.Forecast.FirstOrDefault(fr => fr.Ahead == 1);
                ForecastRow? fOn1 = wgAboutToBlow.TargetOn.Forecast.FirstOrDefault(fr => fr.Ahead == 1);
                ForecastRow? fVuln1 = wgAboutToBlowVuln.TargetOn.Forecast.FirstOrDefault(fr => fr.Ahead == 1);
                Check(fOff1 != null && fOff1.DmgSeat0 == 0, $"wg-about-to-blow OFF forecast AHEAD=1 expected 0, got {fOff1?.DmgSeat0}");
                Check(fOn1 != null && fOn1.DmgSeat0 == 20 && EncodeChecker.SameIgnoringHostUs(wgAboutToBlow.TargetOn.Bytes, wgAboutToBlow.All5.Bytes),
                    $"wg-about-to-blow ON forecast AHEAD=1 expected 20, got {fOn1?.DmgSeat0}");
                Check(fVuln1 != null && fVuln1.DmgSeat0 == 30, $"wg-about-to-blow-vuln ON forecast AHEAD=1 expected 30, got {fVuln1?.DmgSeat0}");

                // Phase 3: EXPLODE_MOVE (DeathBlowIntent = 20): non-lethal (HP=40) vs lethal (HP=20, 0 energy) + live delta == 20!
                Check(wgExplode.TargetOn.Turn.Incoming == 20 && wgExplode.TargetOn.Turn.HpLossNow == 20
                      && !wgExplode.TargetOn.Turn.LethalNow && !wgExplode.TargetOn.Turn.LethalUnav,
                    $"wg-explode unexpected: inc={wgExplode.TargetOn.Turn.Incoming} lossNow={wgExplode.TargetOn.Turn.HpLossNow}");
                Check(wgExplodeLethal.TargetOn.Turn.Incoming == 20 && wgExplodeLethal.TargetOn.Turn.HpLossNow == 20
                      && wgExplodeLethal.TargetOn.Turn.HpLossMin == 20 && wgExplodeLethal.TargetOn.Turn.LethalNow && wgExplodeLethal.TargetOn.Turn.LethalUnav,
                    $"wg-explode-lethal unexpected: inc={wgExplodeLethal.TargetOn.Turn.Incoming} lossMin={wgExplodeLethal.TargetOn.Turn.HpLossMin} unav={wgExplodeLethal.TargetOn.Turn.LethalUnav}");
                Check(wgHpBeforeExplode - wgHpAfterExplode == 20, $"wg-explode live HP delta expected 20, got {wgHpBeforeExplode - wgHpAfterExplode}");
            }

            // 3b-i: ExplosivePower(7) on Doom kill (CULTISTS_NORMAL Turn 1 Incantation, HP=10, Doom=10, Explosive=7, Player HP=7):
            // Flag OFF: INCOMING=0, lossNow=0, LethalNow=0 (completely blind!). Flag ON: INCOMING=7, lossNow=7, LethalNow=1!
            // Live verification at 30 HP confirms exact 7 HP loss!
            MultiFlagSnap? sExpDoom = null;
            int expDoomBefore = -1, expDoomAfter = -1, stepExpDoom = 0;
            bool stopExpDoom = false;
            var obsExpDoom = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stopExpDoom) return;
                    if (d.Kind != DecisionKind.Combat)
                    {
                        if (stepExpDoom >= 1)
                        {
                            expDoomAfter = ctx.LocalPlayer.Creature.CurrentHp;
                            stopExpDoom = true;
                        }
                        return;
                    }
                    if (stepExpDoom == 0)
                    {
                        sExpDoom = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                        ScenarioTools.SetHp(ctx, 30);
                        expDoomBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (stepExpDoom == 1)
                    {
                        expDoomAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stopExpDoom = true;
                    }
                    stepExpDoom++;
                },
                OnEnd = (ctx, _) =>
                {
                    if (!stopExpDoom && stepExpDoom >= 1)
                    {
                        expDoomAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stopExpDoom = true;
                    }
                },
            };
            EpisodeResult rExpDoom = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2EXP0001",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-explosive-doom",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        ScenarioTools.SetHp(ctx, 7);
                        Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                        en.SetCurrentHpInternal(10);
                        await ScenarioTools.ApplyPower(ctx, "DOOM_POWER", 10, en);
                        await ScenarioTools.ApplyPower(ctx, "EXPLOSIVE_POWER", 7, en);
                    },
                    StopWhen = _ => stopExpDoom,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 3 }, obsExpDoom);
            Check(rExpDoom.Abort == null && sExpDoom != null, $"exp-doom aborted: {rExpDoom.Abort?.Message}");
            if (sExpDoom != null)
            {
                CheckMultiClean(sExpDoom, "exp-doom");
                Check(sExpDoom.Base.Turn.Incoming == 0 && sExpDoom.Base.Turn.HpLossNow == 0 && !sExpDoom.Base.Turn.LethalNow,
                    $"exp-doom OFF expected inc=0 loss=0, got inc={sExpDoom.Base.Turn.Incoming} loss={sExpDoom.Base.Turn.HpLossNow}");
                Check(sExpDoom.TargetOn.Turn.Incoming == 7 && sExpDoom.TargetOn.Turn.HpLossNow == 7 && sExpDoom.TargetOn.Turn.HpLossMin == 7
                      && sExpDoom.TargetOn.Turn.LethalNow && sExpDoom.TargetOn.Turn.LethalUnav,
                    $"exp-doom ON expected inc=7 loss=7 lethal=1, got inc={sExpDoom.TargetOn.Turn.Incoming} loss={sExpDoom.TargetOn.Turn.HpLossNow}");
                Check(expDoomBefore - expDoomAfter == 7, $"exp-doom live HP delta expected 7, got {expDoomBefore - expDoomAfter}");
            }

            // 3b-ii: ExplosivePower(7) on Poison kill + Intangible(1) + 1 Block -> Intangible caps Explosive to 1 BEFORE Block -> 0 HP loss!
            // Also verify Poison kill INCOMING == 7 (OFF: 0, ON: 7), AND verify CalcSteamEruption works standalone without PublicInputsV2/CalcTruth1126!
            MultiFlagSnap? sExpPoisIntang = null;
            EncodedView? sExpPoisStandalone = null;
            int expPBefore = -1, expPAfter = -1, stepExpP = 0;
            bool stopExpP = false;
            var obsExpP = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stopExpP) return;
                    if (d.Kind != DecisionKind.Combat)
                    {
                        if (stepExpP >= 1)
                        {
                            expPAfter = ctx.LocalPlayer.Creature.CurrentHp;
                            stopExpP = true;
                        }
                        return;
                    }
                    if (stepExpP == 0)
                    {
                        sExpPoisIntang = EncodeMulti(l, ctx, d, ResetFlag.CalcSteamEruption);
                        sExpPoisStandalone = EncodeOne(l, ctx, d, ResetFlag.Default | ResetFlag.Calc | ResetFlag.CalcSteamEruption);
                        expPBefore = ctx.LocalPlayer.Creature.CurrentHp;
                    }
                    else if (stepExpP == 1)
                    {
                        expPAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stopExpP = true;
                    }
                    stepExpP++;
                },
                OnEnd = (ctx, _) =>
                {
                    if (!stopExpP && stepExpP >= 1)
                    {
                        expPAfter = ctx.LocalPlayer.Creature.CurrentHp;
                        stopExpP = true;
                    }
                },
            };
            EpisodeResult rExpP = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2EXP0002",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-explosive-poison-intang",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        ScenarioTools.SetHp(ctx, 20);
                        await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 1, ctx.LocalPlayer.Creature);
                        await CreatureCmd.GainBlock(ctx.LocalPlayer.Creature, 1, ValueProp.Unpowered, null);
                        Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                        en.SetCurrentHpInternal(5);
                        await ScenarioTools.ApplyPower(ctx, "POISON_POWER", 5, en);
                        await ScenarioTools.ApplyPower(ctx, "EXPLOSIVE_POWER", 7, en);
                    },
                    StopWhen = _ => stopExpP,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 3 }, obsExpP);
            Check(rExpP.Abort == null && sExpPoisIntang != null && sExpPoisStandalone != null, $"exp-pois aborted: {rExpP.Abort?.Message}");
            if (sExpPoisIntang != null && sExpPoisStandalone != null)
            {
                CheckMultiClean(sExpPoisIntang, "exp-pois-intang");
                CheckClean(sExpPoisStandalone, "exp-pois-standalone");
                // OFF: Poison explosive wasn't added to INCOMING and wasn't Intangible-capped before block (7 - 1 = 6 -> cap 1 -> loss=1)
                Check(sExpPoisIntang.Base.Turn.Incoming == 0 && sExpPoisIntang.Base.Turn.HpLossNow == 1,
                    $"exp-pois OFF expected inc=0 loss=1, got inc={sExpPoisIntang.Base.Turn.Incoming} loss={sExpPoisIntang.Base.Turn.HpLossNow}");
                // ON: INCOMING=7, Intangible caps hit to 1 BEFORE 1 Block -> 0 loss!
                Check(sExpPoisIntang.TargetOn.Turn.Incoming == 7 && sExpPoisIntang.TargetOn.Turn.HpLossNow == 0,
                    $"exp-pois ON expected inc=7 loss=0, got inc={sExpPoisIntang.TargetOn.Turn.Incoming} loss={sExpPoisIntang.TargetOn.Turn.HpLossNow}");
                // Standalone (bit 16 ON without bit 12/13): STILL works!
                Check(sExpPoisStandalone.Turn.Incoming == 7 && sExpPoisStandalone.Turn.HpLossNow == 0,
                    $"exp-pois standalone expected inc=7 loss=0, got inc={sExpPoisStandalone.Turn.Incoming} loss={sExpPoisStandalone.Turn.HpLossNow}");
                Check(expPBefore - expPAfter == 0, $"exp-pois-intang live HP delta expected 0, got {expPBefore - expPAfter}");
            }
            facts["fix3_steam_eruption"] = "verified (wg_guarded_kill, wg_about_to_blow_forecast, wg_vuln_forecast, wg_explode_lethal, explosive_doom, explosive_poison_intang + live deltas)";
        }

        // =========================================================================
        //  4. FOOL CHO_FIRM & CHO_LIMBS (bit 17 = 131072):
        //     4a: CHO_LIMBS normal (10), Frail (3*2=6), Adroit(4) (5*2+4=14)
        //     4b: CHO_FIRM with 0 arrows (5) vs >=1 arrows (10) + live Block match
        // =========================================================================
        {
            // 4a: CHO_LIMBS normal + Frail + Adroit(4) + live verification
            foreach (string mode in new[] { "normal", "frail", "adroit" })
            {
                MultiFlagSnap? s4a = null;
                int liveBlock = -1, step4a = 0;
                bool stop4a = false;
                var obs4a = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop4a) return;
                        if (step4a == 0)
                        {
                            s4a = EncodeMulti(l, ctx, d, ResetFlag.CalcFoolDoubleBlock);
                        }
                        else if (step4a == 1)
                        {
                            liveBlock = ctx.LocalPlayer.Creature.Block;
                            stop4a = true;
                        }
                        step4a++;
                    },
                };
                EpisodeResult r4a = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC2CHO0001",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc2-cholimbs-" + mode,
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 3, 0);
                            if (mode == "frail")
                            {
                                await ScenarioTools.ApplyPower(ctx, "FRAIL_POWER", 1, ctx.LocalPlayer.Creature);
                            }
                            CardModel c = await ScenarioTools.AddCard(ctx, "CHO_LIMBS", PileType.Hand, upgrades: 0);
                            if (mode == "adroit")
                            {
                                CardCmd.Enchant(ModelDb.Enchantment<Adroit>().ToMutable(), c, 4m);
                            }
                        },
                        StopWhen = _ => stop4a,
                    },
                }, new PlaySequencePolicy("CHO_LIMBS"),
                   new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs4a);
                Check(r4a.Abort == null && s4a != null, $"cholimbs-{mode} aborted: {r4a.Abort?.Message}");
                if (s4a != null)
                {
                    CheckMultiClean(s4a, "cholimbs-" + mode);
                    int wantOff = mode == "frail" ? 3 : (mode == "adroit" ? 9 : 5);
                    int wantOn = mode == "frail" ? 6 : (mode == "adroit" ? 14 : 10);
                    Check(s4a.Base.Turn.BlockReachable == wantOff, $"cholimbs-{mode} OFF expected {wantOff}, got {s4a.Base.Turn.BlockReachable}");
                    Check(s4a.TargetOn.Turn.BlockReachable == wantOn && EncodeChecker.SameIgnoringHostUs(s4a.TargetOn.Bytes, s4a.All5.Bytes),
                        $"cholimbs-{mode} ON expected {wantOn}, got {s4a.TargetOn.Turn.BlockReachable}");
                    Check(liveBlock == wantOn, $"cholimbs-{mode} live block expected {wantOn}, got {liveBlock}");
                }
            }

            // 4b: CHO_FIRM with 0 arrows (5) vs >=1 arrows (10) + live verification
            foreach (bool hasArrows in new[] { false, true })
            {
                MultiFlagSnap? s4b = null;
                int liveBlock = -1, step4b = 0;
                bool stop4b = false;
                var obs4b = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop4b) return;
                        if (step4b == 0)
                        {
                            s4b = EncodeMulti(l, ctx, d, ResetFlag.CalcFoolDoubleBlock);
                        }
                        else if (step4b == 1)
                        {
                            liveBlock = ctx.LocalPlayer.Creature.Block;
                            stop4b = true;
                        }
                        step4b++;
                    },
                };
                EpisodeResult r4b = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC2CHO0002",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = hasArrows ? "calc2-chofirm-arrows" : "calc2-chofirm-noarrows",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 2, 0);
                            if (!hasArrows)
                            {
                                // Spend all available arrows so AvailableArrowCount == 0
                                while (ArrowCmd.PlayerHasAnyArrows(ctx.LocalPlayer))
                                {
                                    await ArrowCmd.TryShootArrow(ctx.LocalPlayer, new MegaCrit.Sts2.Core.GameActions.Multiplayer.ThrowingPlayerChoiceContext(), null);
                                }
                            }
                            await ScenarioTools.AddCard(ctx, "CHO_FIRM", PileType.Hand, upgrades: 0);
                        },
                        StopWhen = _ => stop4b,
                    },
                }, new PlaySequencePolicy("CHO_FIRM"),
                   new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs4b);
                Check(r4b.Abort == null && s4b != null, $"chofirm-{hasArrows} aborted: {r4b.Abort?.Message}");
                if (s4b != null)
                {
                    CheckMultiClean(s4b, hasArrows ? "chofirm-arrows" : "chofirm-noarrows");
                    int wantOn = hasArrows ? 10 : 5;
                    Check(s4b.Base.Turn.BlockReachable == 5, $"chofirm-{hasArrows} OFF expected 5, got {s4b.Base.Turn.BlockReachable}");
                    Check(s4b.TargetOn.Turn.BlockReachable == wantOn && EncodeChecker.SameIgnoringHostUs(s4b.TargetOn.Bytes, s4b.All5.Bytes),
                        $"chofirm-{hasArrows} ON expected {wantOn}, got {s4b.TargetOn.Turn.BlockReachable}");
                    Check(liveBlock == wantOn, $"chofirm-{hasArrows} live block expected {wantOn}, got {liveBlock}");
                }
            }
            facts["fix4_fool_double_block"] = "verified (cho_limbs normal/frail/adroit, cho_firm 0/1+ arrows + live block)";
        }

        // =========================================================================
        //  5. FOOL STRETCH_POWER ONE-SHOT (bit 18 = 262144):
        //     5a: 1 card (9) vs 2 cards (14 not 18) + LethalUnavoidable flip
        //     5b: Stretch(5) + Frail with 2 Defends -> 7 + 3 = 10 (not 14)
        //     5c: Stretch(4) + ReplayCount=1 -> 9 + 5 = 14 (not 18)
        //     5d: Stretch(4) + DuplicationPower(1) -> 9 + 5 = 14 (not 18)
        //     5e: Stretch(5) + negative Dex(-6) with 2 Defends -> 4 + 0 = 4 (not 8)
        //     5f: Combined bits 17+18: CHO_LIMBS + Defend + Stretch(4) -> (5+4)*2 + 5 = 23 (live match!)
        // =========================================================================
        {
            // 5a: 1 Defend vs 2 Defends with Stretch(4) + live block verification
            foreach (int nDef in new[] { 1, 2 })
            {
                MultiFlagSnap? s5a = null;
                int liveBlk = -1, step5a = 0;
                bool stop5a = false;
                var obs5a = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5a) return;
                        if (step5a == 0)
                        {
                            s5a = EncodeMulti(l, ctx, d, ResetFlag.CalcFoolStretchOnce);
                        }
                        else if (step5a == nDef)
                        {
                            liveBlk = ctx.LocalPlayer.Creature.Block;
                            stop5a = true;
                        }
                        step5a++;
                    },
                };
                EpisodeResult r5a = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC2STR0001",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = $"calc2-stretch-{nDef}def",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 2, 0);
                            ScenarioTools.SetHp(ctx, 2);
                            // STOMP_MOVE deals exact 16 damage at A10 (no SteamEruptionPower yet on Turn 1!):
                            // With 2 Defends + Stretch(4): OFF claims 18 block (survives, lossMin=0, LethalUnav=0);
                            // ON computes 14 block -> lossMin=2 == HP -> LethalUnav=1!
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            ForceEnemyMove(en, "STOMP_MOVE");
                            await ScenarioTools.ApplyPower(ctx, "STRETCH_POWER", 4, ctx.LocalPlayer.Creature);
                            for (int i = 0; i < nDef; i++)
                            {
                                await ScenarioTools.AddCard(ctx, "DEFEND_FOOL", PileType.Hand, upgrades: 0);
                            }
                        },
                        StopWhen = _ => stop5a,
                    },
                }, new PlaySequencePolicy(Enumerable.Repeat("DEFEND_FOOL", nDef).ToArray()),
                   new EpisodeOptions { MaxPolicyDecisions = 15, MaxCombatTurns = 2 }, obs5a);
                Check(r5a.Abort == null && s5a != null, $"stretch-5a-{nDef} aborted: {r5a.Abort?.Message}");
                if (s5a != null)
                {
                    CheckMultiClean(s5a, $"stretch-5a-{nDef}");
                    int wantOff = nDef == 1 ? 9 : 18;
                    int wantOn = nDef == 1 ? 9 : 14;
                    Check(s5a.Base.Turn.Incoming == 16 && s5a.Base.Turn.BlockReachable == wantOff,
                        $"stretch-5a-{nDef} OFF expected inc=16 blkR={wantOff}, got inc={s5a.Base.Turn.Incoming} blkR={s5a.Base.Turn.BlockReachable}");
                    Check(s5a.TargetOn.Turn.BlockReachable == wantOn && EncodeChecker.SameIgnoringHostUs(s5a.TargetOn.Bytes, s5a.All5.Bytes),
                        $"stretch-5a-{nDef} ON expected {wantOn}, got {s5a.TargetOn.Turn.BlockReachable}");
                    if (nDef == 2)
                    {
                        Check(s5a.Base.Turn.HpLossMin == 0 && !s5a.Base.Turn.LethalUnav,
                            $"stretch-5a-2 OFF expected lossMin=0 unav=0, got {s5a.Base.Turn.HpLossMin}/{s5a.Base.Turn.LethalUnav}");
                        Check(s5a.TargetOn.Turn.HpLossMin == 2 && s5a.TargetOn.Turn.LethalUnav,
                            $"stretch-5a-2 ON expected lossMin=2 unav=1, got {s5a.TargetOn.Turn.HpLossMin}/{s5a.TargetOn.Turn.LethalUnav}");
                    }
                    Check(liveBlk == wantOn, $"stretch-5a-{nDef} live block expected {wantOn}, got {liveBlk}");
                }
            }

            // 5b: Stretch(5) + Frail with 2 Defends(5) -> 7 + 3 = 10 (OFF: 14) + live block == 10
            // 5c: Stretch(4) + ReplayCount=1 on 1 Defend(5) -> 9 + 5 = 14 (OFF: 18) + live block == 14
            // 5d: Stretch(4) + DuplicationPower(1) on 1 Defend(5) -> 9 + 5 = 14 (OFF: 18) + live block == 14
            // 5e: Stretch(5) + Dex(-6) on 2 Defends(5) -> 4 + 0 = 4 (OFF: 8) + live block == 4
            var stretchCases = new (string name, int stretch, int frail, int dex, int dup, int nDef, int replay, int wantOff, int wantOn)[]
            {
                ("frail",  5, 1,  0, 0, 2, 0, 14, 10),
                ("replay", 4, 0,  0, 0, 1, 1, 18, 14),
                ("dup",    4, 0,  0, 1, 1, 0, 18, 14),
                ("negdex", 5, 0, -6, 0, 2, 0,  8,  4),
            };
            foreach (var tc in stretchCases)
            {
                MultiFlagSnap? s5 = null;
                int liveBlk = -1, step5 = 0;
                bool stop5 = false;
                var obs5 = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5) return;
                        if (step5 == 0)
                        {
                            s5 = EncodeMulti(l, ctx, d, ResetFlag.CalcFoolStretchOnce);
                        }
                        else if (step5 == tc.nDef)
                        {
                            liveBlk = ctx.LocalPlayer.Creature.Block;
                            stop5 = true;
                        }
                        step5++;
                    },
                };
                EpisodeResult r5 = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC2STR0002",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc2-stretch-" + tc.name,
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 3, 0);
                            if (tc.frail > 0) await ScenarioTools.ApplyPower(ctx, "FRAIL_POWER", tc.frail, ctx.LocalPlayer.Creature);
                            if (tc.dex != 0) await ScenarioTools.ApplyPower(ctx, "DEXTERITY_POWER", tc.dex, ctx.LocalPlayer.Creature);
                            if (tc.dup > 0) await ScenarioTools.ApplyPower(ctx, "DUPLICATION_POWER", tc.dup, ctx.LocalPlayer.Creature);
                            await ScenarioTools.ApplyPower(ctx, "STRETCH_POWER", tc.stretch, ctx.LocalPlayer.Creature);
                            for (int i = 0; i < tc.nDef; i++)
                            {
                                CardModel c = await ScenarioTools.AddCard(ctx, "DEFEND_FOOL", PileType.Hand, upgrades: 0);
                                if (tc.replay > 0) c.BaseReplayCount = tc.replay;
                            }
                        },
                        StopWhen = _ => stop5,
                    },
                }, new PlaySequencePolicy(Enumerable.Repeat("DEFEND_FOOL", tc.nDef).ToArray()),
                   new EpisodeOptions { MaxPolicyDecisions = 15, MaxCombatTurns = 2 }, obs5);
                Check(r5.Abort == null && s5 != null, $"stretch-{tc.name} aborted: {r5.Abort?.Message}");
                if (s5 != null)
                {
                    CheckMultiClean(s5, "stretch-" + tc.name);
                    Check(s5.Base.Turn.BlockReachable == tc.wantOff,
                        $"stretch-{tc.name} OFF expected {tc.wantOff}, got {s5.Base.Turn.BlockReachable}");
                    Check(s5.TargetOn.Turn.BlockReachable == tc.wantOn && EncodeChecker.SameIgnoringHostUs(s5.TargetOn.Bytes, s5.All5.Bytes),
                        $"stretch-{tc.name} ON expected {tc.wantOn}, got {s5.TargetOn.Turn.BlockReachable}");
                    Check(liveBlk == tc.wantOn, $"stretch-{tc.name} live block expected {tc.wantOn}, got {liveBlk}");
                }
            }

            // 5f: Combined bits 17+18: CHO_LIMBS(5x2) + DEFEND_FOOL(5) + STRETCH_POWER(4) ->
            // Playing CHO_LIMBS first: (5+4)*2 = 18, then Defend: 5 -> Total = 23!
            // Verify: Base15131=18 (9+9), bit17 only=27 (18+9), bit18 only=14 (9+5), bits17+18=23 (18+5), live play CHO_LIMBS then DEFEND == 23!
            EncodedView? cBase = null, cBit17 = null, cBit18 = null, cBoth = null;
            int liveComboBlk = -1, step5f = 0;
            bool stop5f = false;
            var obs5f = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop5f) return;
                    if (step5f == 0)
                    {
                        cBase = EncodeOne(l, ctx, d, Base15131);
                        cBit17 = EncodeOne(l, ctx, d, Base15131 | ResetFlag.CalcFoolDoubleBlock);
                        cBit18 = EncodeOne(l, ctx, d, Base15131 | ResetFlag.CalcFoolStretchOnce);
                        cBoth = EncodeOne(l, ctx, d, Base15131 | ResetFlag.CalcFoolDoubleBlock | ResetFlag.CalcFoolStretchOnce);
                    }
                    else if (step5f == 2)
                    {
                        liveComboBlk = ctx.LocalPlayer.Creature.Block;
                        stop5f = true;
                    }
                    step5f++;
                },
            };
            EpisodeResult r5f = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC2STR0003",
                Characters = new[] { "FOOL" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc2-stretch-cholimbs-combo",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 3, 0);
                        await ScenarioTools.ApplyPower(ctx, "STRETCH_POWER", 4, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "CHO_LIMBS", PileType.Hand, upgrades: 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_FOOL", PileType.Hand, upgrades: 0);
                    },
                    StopWhen = _ => stop5f,
                },
            }, new PlaySequencePolicy("CHO_LIMBS", "DEFEND_FOOL"),
               new EpisodeOptions { MaxPolicyDecisions = 15, MaxCombatTurns = 2 }, obs5f);
            Check(r5f.Abort == null && cBase != null && cBit17 != null && cBit18 != null && cBoth != null, $"stretch-5f aborted: {r5f.Abort?.Message}");
            if (cBase != null && cBit17 != null && cBit18 != null && cBoth != null)
            {
                CheckClean(cBase, "5f-base");
                CheckClean(cBit17, "5f-bit17");
                CheckClean(cBit18, "5f-bit18");
                CheckClean(cBoth, "5f-both");
                Check(cBase.Turn.BlockReachable == 18, $"5f base expected 18, got {cBase.Turn.BlockReachable}");
                Check(cBit17.Turn.BlockReachable == 27, $"5f bit17 expected 27, got {cBit17.Turn.BlockReachable}");
                Check(cBit18.Turn.BlockReachable == 14, $"5f bit18 expected 14, got {cBit18.Turn.BlockReachable}");
                Check(cBoth.Turn.BlockReachable == 23, $"5f both expected 23, got {cBoth.Turn.BlockReachable}");
                Check(liveComboBlk == 23, $"5f live block expected 23, got {liveComboBlk}");
            }

            // 5g: CHO_KI Stretch refund exemption (StretchPower = 10):
            //   - CHO_KI (base 8 + 10 = 18) + Defend (base 5 + 10 = 15) -> BLOCK_REACHABLE == 33 (NOT 23!); live play CHO_KI then Defend == 33!
            //   - CHO_KI (18) + Defend1 (15) + Defend2 (5) -> OFF claims 48 (18+15+15); ON computes 38 (18+15+5); live play == 38!
            //   - CHO_KI with ReplayCount=1 -> 18 + 18 = 36 (Stretch refunded after play 0 so play 1 also gets +10); live play == 36!
            var chokiCases = new (string name, int nDef, int replay, int wantOff, int wantOn, string[] playOrder)[]
            {
                ("choki-1def",   1, 0, 33, 33, new[] { "CHO_KI", "DEFEND_FOOL" }),
                ("choki-2def",   2, 0, 48, 38, new[] { "CHO_KI", "DEFEND_FOOL", "DEFEND_FOOL" }),
                ("choki-replay", 0, 1, 36, 36, new[] { "CHO_KI" }),
            };
            foreach (var ck in chokiCases)
            {
                MultiFlagSnap? s5g = null;
                int liveCkBlk = -1, step5g = 0;
                bool stop5g = false;
                var obs5g = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5g) return;
                        if (step5g == 0)
                        {
                            s5g = EncodeMulti(l, ctx, d, ResetFlag.CalcFoolStretchOnce);
                        }
                        else if (step5g == ck.playOrder.Length)
                        {
                            liveCkBlk = ctx.LocalPlayer.Creature.Block;
                            stop5g = true;
                        }
                        step5g++;
                    },
                };
                EpisodeResult r5g = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC2STR0004",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc2-stretch-" + ck.name,
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 4, 0);
                            await ScenarioTools.ApplyPower(ctx, "STRETCH_POWER", 10, ctx.LocalPlayer.Creature);
                            CardModel choki = await ScenarioTools.AddCard(ctx, "CHO_KI", PileType.Hand, upgrades: 0);
                            if (ck.replay > 0) choki.BaseReplayCount = ck.replay;
                            for (int i = 0; i < ck.nDef; i++)
                            {
                                await ScenarioTools.AddCard(ctx, "DEFEND_FOOL", PileType.Hand, upgrades: 0);
                            }
                        },
                        StopWhen = _ => stop5g,
                    },
                }, new PlaySequencePolicy(ck.playOrder),
                   new EpisodeOptions { MaxPolicyDecisions = 15, MaxCombatTurns = 2 }, obs5g);
                Check(r5g.Abort == null && s5g != null, $"stretch-{ck.name} aborted: {r5g.Abort?.Message}");
                if (s5g != null)
                {
                    CheckMultiClean(s5g, "stretch-" + ck.name);
                    Check(s5g.Base.Turn.BlockReachable == ck.wantOff,
                        $"stretch-{ck.name} OFF expected {ck.wantOff}, got {s5g.Base.Turn.BlockReachable}");
                    Check(s5g.TargetOn.Turn.BlockReachable == ck.wantOn && EncodeChecker.SameIgnoringHostUs(s5g.TargetOn.Bytes, s5g.All5.Bytes),
                        $"stretch-{ck.name} ON expected {ck.wantOn}, got {s5g.TargetOn.Turn.BlockReachable}");
                    Check(liveCkBlk == ck.wantOn, $"stretch-{ck.name} live block expected {ck.wantOn}, got {liveCkBlk}");
                }
            }
            facts["fix5_fool_stretch_once"] = "verified (1vs2_defends, frail, replay, dup, negdex, cholimbs_combo, choki_refund_1def/2def/replay + live block)";
        }

        ok = fails.Count == 0;
        return new { ok, fail_count = fails.Count, fails, facts };
    }
}
