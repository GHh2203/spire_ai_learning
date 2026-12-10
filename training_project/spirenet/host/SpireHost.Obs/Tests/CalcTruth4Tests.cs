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
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.Intents;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Unit &amp; fidelity tests for ResetFlag.Calc4Truth (bit 24 = 16777216):
///   0. ProtocolServer accepts 16775963 &amp; 33553179 (N_TABLES=27) and rejects undefined bit 25.
///   1. SandpitPower (TheInsatiable): unavoidable lethal, avoidable via FranticEscape (affordable vs unaffordable),
///      avoidable via FOE.KILL, safe when Amount=2, safe when dying early to StoneCalendar T7, safe with ExtraTurnPower.
///   2. EOT AoE kill incoming-damage deduction: StoneCalendar T7 (vs T6), TheBombPower(1) (vs 2), ScreamingFlagon
///      (empty vs non-empty hand), and guard preservation (Buffer/Intangible/Adaptable).
///   3. PublicV2 truth: EndTurnCanKill/NextTurnCanKill guarded by !foeGuarded &amp;&amp; Hook.ShouldDie (both with Calc ON
///      and Calc OFF fallback) on Adaptable/Buffer/Intangible/HardenedShell; LavaLamp &amp; MusicBox TriggerArmed bit.
///   4. STRUCT_REF EventLoseRelic (6) &amp; EventGainRelic (7) on RelicTrader, WuppyInTrouble, TeaMaster, and
///      ThermaeNonupeipe, with legacy REFS 100% untouched and zero DeepSignature side effects.
/// </summary>
public static class CalcTruth4Tests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private const int AllCalc3Mask = ResetFlag.Default | ResetFlag.MapInCombat | ResetFlag.Forecast | ResetFlag.Calc
        | ResetFlag.KnownDrawPositions | ResetFlag.StructuredRefs | ResetFlag.PublicInputsV2
        | ResetFlag.CalcTainted | ResetFlag.CalcWitheringPresence | ResetFlag.CalcSteamEruption
        | ResetFlag.CalcFoolDoubleBlock | ResetFlag.CalcFoolStretchOnce
        | ResetFlag.CalcReplayPowers | ResetFlag.CalcOnceModifiers
        | ResetFlag.CalcBlockAndLethalGuards | ResetFlag.CalcNecroRegentTruth | ResetFlag.CalcClassTruthMisc; // 16775963

    private const int AllCalc4Mask = AllCalc3Mask | ResetFlag.Calc4Truth; // 33553179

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

    private sealed class PubFoeRow
    {
        public int OwnerRow, EndTurnPassiveDmg, NextTurnStartDmg, StuckArrows, Flags;
        public bool EndTurnCanKill => (Flags & PubFoePassiveFlag.EndTurnCanKill) != 0;
        public bool NextTurnCanKill => (Flags & PubFoePassiveFlag.NextTurnCanKill) != 0;
        public bool DiesBeforeNow => (Flags & PubFoePassiveFlag.DiesBeforeEnemyActsNow) != 0;
    }

    private sealed class StructRefRow
    {
        public int OwnerTable, OwnerRow, Role, VocabId, UpgradeLevel, EnchantId, Count;
    }

    private sealed class EncodedView
    {
        public byte[] Bytes = Array.Empty<byte>();
        public FrameCheck.View View = null!;
        public TurnRow Turn = new TurnRow();
        public List<FoeRow> Foes = new List<FoeRow>();
        public List<PubFoeRow> PubFoes = new List<PubFoeRow>();
        public List<StructRefRow> StructRefs = new List<StructRefRow>();
        public List<string> Problems = new List<string>();
        public int NTables;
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

    private sealed class FirstActionPolicy : IPolicy
    {
        public int Decide(Decision d) => 0;
    }

    private static async Task ClearHandAsync(RunContext ctx)
    {
        PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
        foreach (CardModel c in pcs.Hand.Cards.ToList())
        {
            await CardPileCmd.RemoveFromCombat(c);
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
            View = v,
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
            else if (tid == SchemaX1.PubFoePassiveTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int off = dataOff + r * nCols;
                    ev.PubFoes.Add(new PubFoeRow
                    {
                        OwnerRow = w[off + PubFoePassiveC.OwnerRow],
                        EndTurnPassiveDmg = w[off + PubFoePassiveC.EndTurnPassiveDmg],
                        NextTurnStartDmg = w[off + PubFoePassiveC.NextTurnStartDmg],
                        StuckArrows = w[off + PubFoePassiveC.StuckArrows],
                        Flags = w[off + PubFoePassiveC.Flags],
                    });
                }
            }
            else if (tid == SchemaX1.StructRefTable)
            {
                for (int r = 0; r < nRows; r++)
                {
                    int off = dataOff + r * nCols;
                    ev.StructRefs.Add(new StructRefRow
                    {
                        OwnerTable = w[off + StructRefC.OwnerTable],
                        OwnerRow = w[off + StructRefC.OwnerRow],
                        Role = w[off + StructRefC.Role],
                        VocabId = w[off + StructRefC.VocabId],
                        UpgradeLevel = w[off + StructRefC.UpgradeLevel],
                        EnchantId = w[off + StructRefC.EnchantId],
                        Count = w[off + StructRefC.Count],
                    });
                }
            }
            pos = dataOff + nRows * nCols;
        }
        return ev;
    }

    private static bool SameLegacyRefs(FrameCheck.View a, FrameCheck.View b)
    {
        if (a.Rows[T.Refs] != b.Rows[T.Refs] || a.Rows[T.Options] != b.Rows[T.Options])
        {
            return false;
        }
        for (int r = 0; r < a.Rows[T.Refs]; r++)
        {
            for (int c = 0; c < SchemaV1.NCols[T.Refs]; c++)
            {
                if (a.Get(T.Refs, r, c) != b.Get(T.Refs, r, c))
                {
                    return false;
                }
            }
        }
        return true;
    }

    private static bool HasRelicTriggerArmed(FrameCheck.View v, int relicVocabId)
    {
        for (int r = 0; r < v.Rows[T.Relics]; r++)
        {
            if (v.Get(T.Relics, r, RelicC.Zone) == ItemZone.Owned && v.Get(T.Relics, r, RelicC.RelicId) == relicVocabId)
            {
                return (v.Get(T.Relics, r, RelicC.Flags) & RelicFlag.TriggerArmed) != 0;
            }
        }
        return false;
    }

    private static void ForceNonAttackMove(Creature enemy)
    {
        MonsterModel? mm = enemy.Monster;
        if (mm == null)
        {
            return;
        }
        MonsterMoveStateMachine? sm = mm.MoveStateMachine;
        if (sm == null)
        {
            return;
        }
        foreach (MonsterState st in sm.States.Values)
        {
            if (st is MoveState ms && !ms.Intents.Any(it => it is AttackIntent))
            {
                mm.SetMoveImmediate(ms, forceTransition: true);
                return;
            }
        }
    }

    private static void ForceAttackMove(Creature enemy)
    {
        MonsterModel? mm = enemy.Monster;
        if (mm == null)
        {
            return;
        }
        MonsterMoveStateMachine? sm = mm.MoveStateMachine;
        if (sm == null)
        {
            return;
        }
        foreach (MonsterState st in sm.States.Values)
        {
            if (st is MoveState ms && ms.Intents.Any(it => it is AttackIntent))
            {
                mm.SetMoveImmediate(ms, forceTransition: true);
                return;
            }
        }
    }

    private static void ForceMoveById(Creature enemy, string stateId)
    {
        MonsterModel? mm = enemy.Monster;
        MonsterMoveStateMachine? sm = mm?.MoveStateMachine;
        if (mm != null && sm != null && sm.States.TryGetValue(stateId, out MonsterState? st) && st is MoveState ms)
        {
            mm.SetMoveImmediate(ms, forceTransition: true);
        }
    }

    private sealed class PlayCardByIdPolicy : IPolicy
    {
        private readonly string _cardEntry;
        public PlayCardByIdPolicy(string cardEntry) => _cardEntry = cardEntry;
        public int Decide(Decision d)
        {
            for (int i = 0; i < d.Actions.Count; i++)
            {
                LegalAction act = d.Actions[i];
                if (act.Verb == Verb.PlayCard && act.Source.Card != null && act.Source.Card.Id.Entry == _cardEntry)
                {
                    return i;
                }
            }
            return 0;
        }
    }

    public static object Run(HostSession session, ObsRuntime.Loaded l, out bool ok)
    {
        List<string> failures = new List<string>();
        Dictionary<string, object> facts = new Dictionary<string, object>();
        int checks = 0;

        void Check(bool cond, string msg)
        {
            checks++;
            if (!cond)
            {
                failures.Add(msg);
            }
        }

        void CheckClean(EncodedView v, string label)
        {
            Check(v.Problems.Count == 0, $"{label}: FrameCheck: {string.Join("; ", v.Problems)}");
            Check(!v.DeepSideEffect, $"{label}: DeepSignature side effect");
            Check(!v.ExactMismatch, $"{label}: ExactGameCalls mismatch");
        }

        // =========================================================================
        //  0. Flag values, vocab/catalog hashes, and ProtocolServer acceptance
        // =========================================================================
        Check(AllCalc3Mask == 16775963, $"AllCalc3Mask={AllCalc3Mask} != 16775963");
        Check(ResetFlag.Calc4Truth == (1 << 24) && ResetFlag.Calc4Truth == 16777216, $"Calc4Truth={ResetFlag.Calc4Truth}");
        Check(AllCalc4Mask == 33553179, $"AllCalc4Mask={AllCalc4Mask} != 33553179");
        Check(l.Vocab.Hash == ExpectedVocabHash, "vocab_hash mismatch");
        Check(l.CatalogHash == ExpectedCatalogHash, "catalog_hash mismatch");
        {
            int ironclad = l.Vocab.Id("character", "IRONCLAD");
            int[] masksToAccept = { AllCalc3Mask, AllCalc4Mask };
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
                    return ScriptTransport.Reset(ironclad, 10, SeedCodec.Encode("CALC4PROTO01"), flags: masksToAccept[phase++]);
                }
                if (phase == masksToAccept.Length)
                {
                    phase++;
                    return ScriptTransport.Reset(ironclad, 10, SeedCodec.Encode("CALC4PROTO01"), flags: AllCalc4Mask | (1 << 25));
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
            facts["protocol"] = new { calc3_mask = AllCalc3Mask, calc4_mask = AllCalc4Mask, rejected_bit = 25, n_tables = 27 };
        }

        // =========================================================================
        //  1. SandpitPower (THE_INSATIABLE_BOSS) instant-kill scenarios
        // =========================================================================
        {
            // 1a: Amount=1 unavoidable (0 incoming intent, no FranticEscape, foe HP=100, hand=Defend)
            EncodedView? off1a = null, on1a = null;
            bool stop1a = false;
            var obs1a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1a) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    off1a = EncodeOne(l, ctx, d, AllCalc3Mask);
                    on1a = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop1a = true;
                },
            };
            EpisodeResult r1a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND001",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-unavoidable",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 3, 0);
                        await ScenarioTools.AddCard(ctx, "DEFEND_NECROBINDER", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1a,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1a);
            Check(r1a.Abort == null && off1a != null && on1a != null, $"sandpit-1a aborted: {r1a.Abort?.Message}");
            if (off1a != null && on1a != null)
            {
                CheckClean(off1a, "sandpit-1a-off");
                CheckClean(on1a, "sandpit-1a-on");
                Check(!off1a.Turn.LethalNow && !off1a.Turn.LethalUnav && off1a.Turn.HpLossNow == 0 && off1a.Turn.HpLossMin == 0,
                    $"sandpit-1a OFF expected non-lethal (0/0), got lossNow={off1a.Turn.HpLossNow} lossMin={off1a.Turn.HpLossMin} flags={off1a.Turn.Flags}");
                Check(on1a.Turn.LethalNow && on1a.Turn.LethalUnav && on1a.Turn.HpLossNow == on1a.Turn.Hp && on1a.Turn.HpLossMin == on1a.Turn.Hp,
                    $"sandpit-1a ON expected LethalNow & LethalUnav ({on1a.Turn.Hp}), got lossNow={on1a.Turn.HpLossNow} lossMin={on1a.Turn.HpLossMin} flags={on1a.Turn.Flags}");
            }

            // 1b: Amount=1 avoidable via affordable FranticEscape (cost 1, energy 1) vs unaffordable (energy 0)
            EncodedView? on1bAff = null, on1bUnaff = null;
            bool stop1b = false;
            var obs1b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1b) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    on1bAff = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop1b = true;
                },
            };
            EpisodeResult r1b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND002",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-escape-aff",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1b,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1b);
            Check(r1b.Abort == null && on1bAff != null, $"sandpit-1b-aff aborted: {r1b.Abort?.Message}");
            if (on1bAff != null)
            {
                CheckClean(on1bAff, "sandpit-1b-aff");
                Check(on1bAff.Turn.LethalNow && !on1bAff.Turn.LethalUnav && on1bAff.Turn.HpLossNow == on1bAff.Turn.Hp && on1bAff.Turn.HpLossMin == 0,
                    $"sandpit-1b-aff expected LethalNow=1 LethalUnav=0, got lossNow={on1bAff.Turn.HpLossNow} lossMin={on1bAff.Turn.HpLossMin} flags={on1bAff.Turn.Flags}");
            }

            bool stop1bU = false;
            var obs1bU = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1bU) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    on1bUnaff = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop1bU = true;
                },
            };
            EpisodeResult r1bU = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND003",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-escape-unaff",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1bU,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1bU);
            Check(r1bU.Abort == null && on1bUnaff != null, $"sandpit-1b-unaff aborted: {r1bU.Abort?.Message}");
            if (on1bUnaff != null)
            {
                CheckClean(on1bUnaff, "sandpit-1b-unaff");
                Check(on1bUnaff.Turn.LethalNow && on1bUnaff.Turn.LethalUnav,
                    $"sandpit-1b-unaff expected LethalNow=1 LethalUnav=1, got flags={on1bUnaff.Turn.Flags}");
            }

            // 1c: Amount=1 avoidable via FOE.KILL (foe HP=5 + Strike in hand, no FranticEscape), AND Amount=2 safe, AND ExtraTurn safe
            EncodedView? on1cKill = null, on1dAmt2 = null, on1eExtra = null;
            bool stop1c = false;
            var obs1c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1c) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(5);
                    foe.SetCurrentHpInternal(5);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    on1cKill = EncodeOne(l, ctx, d, AllCalc4Mask);

                    // Amount=2 should NOT be lethal
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    if (sp != null) sp.SetAmount(2, silent: true);
                    on1dAmt2 = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop1c = true;
                },
            };
            EpisodeResult r1c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND004",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-foekill-amt2",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1c,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1c);
            Check(r1c.Abort == null && on1cKill != null && on1dAmt2 != null, $"sandpit-1c aborted: {r1c.Abort?.Message}");
            if (on1cKill != null && on1dAmt2 != null)
            {
                CheckClean(on1cKill, "sandpit-1c-kill");
                CheckClean(on1dAmt2, "sandpit-1d-amt2");
                Check(on1cKill.Foes[0].Kill && on1cKill.Turn.LethalNow && !on1cKill.Turn.LethalUnav,
                    $"sandpit-1c-kill expected FOE.KILL=1 LethalNow=1 LethalUnav=0, got kill={on1cKill.Foes[0].Kill} flags={on1cKill.Turn.Flags}");
                Check(!on1dAmt2.Turn.LethalNow && !on1dAmt2.Turn.LethalUnav,
                    $"sandpit-1d-amt2 expected non-lethal, got flags={on1dAmt2.Turn.Flags}");
            }

            // 1e: ExtraTurnPower (skipEnemyTurn) suppresses Sandpit lethal
            bool stop1e = false;
            var obs1e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1e) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    on1eExtra = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop1e = true;
                },
            };
            EpisodeResult r1e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND005",
                Characters = new[] { "FOOL" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-extraturn",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.ApplyPower(ctx, "EXTRA_TURN_POWER", 1, ctx.LocalPlayer.Creature);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1e,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1e);
            Check(r1e.Abort == null && on1eExtra != null, $"sandpit-1e aborted: {r1e.Abort?.Message}");
            if (on1eExtra != null)
            {
                CheckClean(on1eExtra, "sandpit-1e-extra");
                Check(!on1eExtra.Turn.LethalNow && !on1eExtra.Turn.LethalUnav,
                    $"sandpit-1e-extra expected non-lethal under ExtraTurnPower, got flags={on1eExtra.Turn.Flags}");
            }

            // 1f: Sandpit Amount=1 suppressed when StoneCalendar T7 kills TheInsatiable early
            EncodedView? on1fEarly = null;
            bool stop1f = false;
            var obs1f = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1f) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceNonAttackMove(foe);
                    foe.SetMaxHpInternal(40);
                    foe.SetCurrentHpInternal(40);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        pcs.TurnNumber = 7;
                        on1fEarly = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop1f = true;
                },
            };
            EpisodeResult r1f = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND006",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-early-sc",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1f,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1f);
            Check(r1f.Abort == null && on1fEarly != null, $"sandpit-1f aborted: {r1f.Abort?.Message}");
            if (on1fEarly != null)
            {
                CheckClean(on1fEarly, "sandpit-1f-early-sc");
                Check(!on1fEarly.Turn.LethalNow && !on1fEarly.Turn.LethalUnav && on1fEarly.PubFoes[0].DiesBeforeNow,
                    $"sandpit-1f expected non-lethal & DiesBeforeNow=1, got flags={on1fEarly.Turn.Flags} pubFlags={on1fEarly.PubFoes[0].Flags}");
            }

            // 1g: SandpitPower + FranticEscape joint energy contention (Test A: 1E lethal; Test B: 2E survives; Test B2: 2E + 2 Defends -> 10 not 5)
            EncodedView? jcOff1E = null, jcOn1E = null, jcOn2E = null, jcOff2E2D = null, jcOn2E2D = null;
            bool stop1g = false;
            var obs1g = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1g) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceMoveById(foe, "LUNGING_BITE_MOVE"); // A10 base 31 - 16 Strength = exact 15 incoming dmg
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    int savedE = pcs.Energy;
                    try
                    {
                        pcs.Energy = 1;
                        jcOff1E = EncodeOne(l, ctx, d, AllCalc3Mask);
                        jcOn1E = EncodeOne(l, ctx, d, AllCalc4Mask);
                        pcs.Energy = 2;
                        jcOn2E = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.Energy = savedE;
                    }
                    stop1g = true;
                },
            };
            EpisodeResult r1g = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND007",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-joint-energy",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        ctx.LocalPlayer.Creature.SetCurrentHpInternal(12);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", -16, foe);
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1g,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1g);
            Check(r1g.Abort == null && jcOff1E != null && jcOn1E != null && jcOn2E != null, $"sandpit-1g aborted: {r1g.Abort?.Message}");
            if (jcOff1E != null && jcOn1E != null && jcOn2E != null)
            {
                CheckClean(jcOff1E, "sandpit-1g-off-1e");
                CheckClean(jcOn1E, "sandpit-1g-on-1e");
                CheckClean(jcOn2E, "sandpit-1g-on-2e");
                Check(jcOn1E.Turn.Incoming == 15 && jcOn1E.Turn.Hp == 12,
                    $"sandpit-1g setup expected incoming=15 hp=12, got inc={jcOn1E.Turn.Incoming} hp={jcOn1E.Turn.Hp}");
                Check(jcOff1E.Turn.HpLossMin == 10 && !jcOff1E.Turn.LethalUnav,
                    $"sandpit-1g OFF 1E expected lossMin=10 unav=0, got lossMin={jcOff1E.Turn.HpLossMin} flags={jcOff1E.Turn.Flags}");
                Check(jcOn1E.Turn.HpLossNow == 12 && jcOn1E.Turn.HpLossMin == 12 && jcOn1E.Turn.LethalNow && jcOn1E.Turn.LethalUnav,
                    $"sandpit-1g Test A (1E) expected lossMin=12 LethalUnav=1, got lossNow={jcOn1E.Turn.HpLossNow} lossMin={jcOn1E.Turn.HpLossMin} flags={jcOn1E.Turn.Flags}");
                Check(jcOn2E.Turn.HpLossNow == 12 && jcOn2E.Turn.HpLossMin == 10 && jcOn2E.Turn.LethalNow && !jcOn2E.Turn.LethalUnav,
                    $"sandpit-1g Test B (2E) expected lossMin=10 LethalUnav=0, got lossNow={jcOn2E.Turn.HpLossNow} lossMin={jcOn2E.Turn.HpLossMin} flags={jcOn2E.Turn.Flags}");
            }

            // 1g-b2: 2 Energy + {FranticEscape(1), Defend(1,5), Defend(1,5)} -> must reserve 1E for FE, so HpLossMin=10 (not 5!)
            // Also checks multiple FranticEscapes of different costs: {FranticEscape(2), FranticEscape(1), Defend(1,5)} at 2E -> 10 (picks cheaper FE!)
            EncodedView? jcMultiFe2E = null;
            bool stop1gb2 = false;
            var obs1gb2 = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1gb2) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceMoveById(foe, "LUNGING_BITE_MOVE");
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    jcOff2E2D = EncodeOne(l, ctx, d, AllCalc3Mask);
                    jcOn2E2D = EncodeOne(l, ctx, d, AllCalc4Mask);
                    // Now test multiple FranticEscapes with different costs (cost 2 + cost 1)
                    List<FranticEscape> fes = ctx.LocalPlayer.PlayerCombatState!.Hand.Cards.OfType<FranticEscape>().ToList();
                    if (fes.Count >= 2)
                    {
                        fes[0].EnergyCost.SetThisTurnOrUntilPlayed(2);
                        fes[1].EnergyCost.SetThisTurnOrUntilPlayed(1);
                        jcMultiFe2E = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    stop1gb2 = true;
                },
            };
            EpisodeResult r1gb2 = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND008",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-joint-2def",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        ctx.LocalPlayer.Creature.SetCurrentHpInternal(12);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", -16, foe);
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1gb2,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs1gb2);
            Check(r1gb2.Abort == null && jcOff2E2D != null && jcOn2E2D != null && jcMultiFe2E != null, $"sandpit-1gb2 aborted: {r1gb2.Abort?.Message}");
            if (jcOff2E2D != null && jcOn2E2D != null && jcMultiFe2E != null)
            {
                CheckClean(jcOff2E2D, "sandpit-1gb2-off");
                CheckClean(jcOn2E2D, "sandpit-1gb2-on");
                CheckClean(jcMultiFe2E, "sandpit-1gb2-multife");
                Check(jcOff2E2D.Turn.HpLossMin == 5 && !jcOff2E2D.Turn.LethalUnav,
                    $"sandpit-1gb2 OFF expected lossMin=5, got {jcOff2E2D.Turn.HpLossMin}");
                Check(jcOn2E2D.Turn.HpLossMin == 10 && !jcOn2E2D.Turn.LethalUnav,
                    $"sandpit-1gb2 ON expected lossMin=10 (1E reserved for FE), got {jcOn2E2D.Turn.HpLossMin} flags={jcOn2E2D.Turn.Flags}");
                Check(jcMultiFe2E.Turn.HpLossMin == 10 && !jcMultiFe2E.Turn.LethalUnav,
                    $"sandpit-1gb2 multi-FE (cost 2 + cost 1 at 2E) expected lossMin=10, got {jcMultiFe2E.Turn.HpLossMin} flags={jcMultiFe2E.Turn.Flags}");
            }

            // 1h: Test C — 0-cost FranticEscape + Defend(1, 5 blk) with 1 Energy under Normality MaxCards=2 vs MaxCards=1
            EncodedView? jcMax2On = null, jcMax1Off = null, jcMax1On = null;
            int step1h = 0;
            bool stop1h = false;
            var obs1h = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1h) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceMoveById(foe, "LUNGING_BITE_MOVE");
                    foe.SetMaxHpInternal(100);
                    foe.SetCurrentHpInternal(100);
                    SandpitPower? sp = foe.GetPower<SandpitPower>();
                    if (sp != null) sp.SetAmount(1, silent: true);
                    step1h++;
                    if (step1h == 2)
                    {
                        // 1 Inflame played -> Normality leaves MaxCards = 2 (enough for FranticEscape(0) + Defend(1))
                        jcMax2On = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    else if (step1h == 3)
                    {
                        // 2 Inflames played -> Normality leaves MaxCards = 1 (FranticEscape(0) consumes the only slot!)
                        jcMax1Off = EncodeOne(l, ctx, d, AllCalc3Mask);
                        jcMax1On = EncodeOne(l, ctx, d, AllCalc4Mask);
                        stop1h = true;
                    }
                },
            };
            EpisodeResult r1h = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4SAND009",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-sandpit-maxcards",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "THE_INSATIABLE_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        ctx.LocalPlayer.Creature.SetCurrentHpInternal(12);
                        await ScenarioTools.SetResources(ctx, 1, 0);
                        CardModel inf1 = await ScenarioTools.AddCard(ctx, "INFLAME", PileType.Hand);
                        CardModel inf2 = await ScenarioTools.AddCard(ctx, "INFLAME", PileType.Hand);
                        CardModel fe = await ScenarioTools.AddCard(ctx, "FRANTIC_ESCAPE", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "NORMALITY", PileType.Hand);
                        inf1.EnergyCost.SetThisTurnOrUntilPlayed(0);
                        inf2.EnergyCost.SetThisTurnOrUntilPlayed(0);
                        fe.EnergyCost.SetThisTurnOrUntilPlayed(0);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "STRENGTH_POWER", -16, foe);
                        if (!foe.HasPower<SandpitPower>())
                        {
                            SandpitPower sp = (SandpitPower)ModelDb.Power<SandpitPower>().ToMutable();
                            sp.Target = ctx.LocalPlayer.Creature;
                            await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), sp, foe, 1m, foe, null);
                        }
                    },
                    StopWhen = _ => stop1h,
                },
            }, new PlayCardByIdPolicy("INFLAME"), new EpisodeOptions { MaxPolicyDecisions = 6 }, obs1h);
            Check(r1h.Abort == null && jcMax2On != null && jcMax1Off != null && jcMax1On != null, $"sandpit-1h aborted: {r1h.Abort?.Message}");
            if (jcMax2On != null && jcMax1Off != null && jcMax1On != null)
            {
                CheckClean(jcMax2On, "sandpit-1h-max2-on");
                CheckClean(jcMax1Off, "sandpit-1h-max1-off");
                CheckClean(jcMax1On, "sandpit-1h-max1-on");
                Check(jcMax2On.Turn.HpLossMin == 10 && !jcMax2On.Turn.LethalUnav && jcMax2On.Turn.LethalNow,
                    $"sandpit-1h Test C (MaxCards=2) expected lossMin=10 unav=0, got lossMin={jcMax2On.Turn.HpLossMin} flags={jcMax2On.Turn.Flags}");
                Check(jcMax1Off.Turn.HpLossMin == 10 && !jcMax1Off.Turn.LethalUnav,
                    $"sandpit-1h Test C OFF (MaxCards=1) expected lossMin=10 unav=0, got lossMin={jcMax1Off.Turn.HpLossMin} flags={jcMax1Off.Turn.Flags}");
                Check(jcMax1On.Turn.HpLossMin == 12 && jcMax1On.Turn.LethalUnav && jcMax1On.Turn.LethalNow,
                    $"sandpit-1h Test C (MaxCards=1) expected lossMin=12 unav=1, got lossMin={jcMax1On.Turn.HpLossMin} flags={jcMax1On.Turn.Flags}");
            }

            facts["sandpit"] = new
            {
                unav_off = off1a?.Turn.Flags,
                unav_on = on1a?.Turn.Flags,
                escape_aff = on1bAff?.Turn.Flags,
                escape_unaff = on1bUnaff?.Turn.Flags,
                foe_kill = on1cKill?.Turn.Flags,
                amt2 = on1dAmt2?.Turn.Flags,
                extra_turn = on1eExtra?.Turn.Flags,
                early_sc_kill = on1fEarly?.Turn.Flags,
                joint_1e_loss = jcOn1E?.Turn.HpLossMin,
                joint_2e_loss = jcOn2E?.Turn.HpLossMin,
                joint_2e2d_loss = jcOn2E2D?.Turn.HpLossMin,
                maxcards2_loss = jcMax2On?.Turn.HpLossMin,
                maxcards1_loss = jcMax1On?.Turn.HpLossMin,
            };
        }

        // =========================================================================
        //  2. EOT AoE kill incoming-damage deduction (StoneCalendar T7, TheBomb(1), ScreamingFlagon) + Guards
        // =========================================================================
        {
            // 2a: StoneCalendar T6 vs T7 + Sandpit early-kill interaction
            EncodedView? scT6On = null, scT7Off = null, scT7On = null, scGuardOn = null;
            bool stop2a = false;
            var obs2a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2a) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceAttackMove(foe);
                    foe.SetMaxHpInternal(40);
                    foe.SetCurrentHpInternal(40);
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        pcs.TurnNumber = 6;
                        scT6On = EncodeOne(l, ctx, d, AllCalc4Mask);

                        pcs.TurnNumber = 7;
                        scT7Off = EncodeOne(l, ctx, d, AllCalc3Mask);
                        scT7On = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop2a = true;
                },
            };
            EpisodeResult r2a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0001",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-stone-calendar",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                    },
                    StopWhen = _ => stop2a,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2a);
            Check(r2a.Abort == null && scT6On != null && scT7Off != null && scT7On != null, $"eot-2a aborted: {r2a.Abort?.Message}");
            if (scT6On != null && scT7Off != null && scT7On != null)
            {
                CheckClean(scT6On, "eot-sc-t6");
                CheckClean(scT7Off, "eot-sc-t7-off");
                CheckClean(scT7On, "eot-sc-t7-on");
                Check(scT6On.Turn.Incoming > 0, $"eot-sc-t6 expected incoming > 0, got {scT6On.Turn.Incoming}");
                Check(scT7Off.Turn.Incoming > 0 && scT7Off.Turn.HpLossNow > 0,
                    $"eot-sc-t7 OFF expected incoming > 0, got inc={scT7Off.Turn.Incoming}");
                Check(scT7On.Turn.Incoming == 0 && scT7On.Turn.HpLossNow == 0 && scT7On.PubFoes[0].DiesBeforeNow,
                    $"eot-sc-t7 ON expected incoming=0 lossNow=0 DiesBeforeNow=1, got inc={scT7On.Turn.Incoming} loss={scT7On.Turn.HpLossNow} flags={scT7On.PubFoes[0].Flags}");
            }

            // 2b: TheBombPower(1) vs (2)
            EncodedView? bomb2On = null, bomb1Off = null, bomb1On = null;
            bool stop2b = false;
            var obs2b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2b) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceAttackMove(foe);
                    foe.SetMaxHpInternal(30);
                    foe.SetCurrentHpInternal(30);
                    TheBombPower? bp = ctx.LocalPlayer.Creature.GetPower<TheBombPower>();
                    if (bp != null)
                    {
                        bp.SetAmount(2, silent: true);
                        bomb2On = EncodeOne(l, ctx, d, AllCalc4Mask);
                        bp.SetAmount(1, silent: true);
                        bomb1Off = EncodeOne(l, ctx, d, AllCalc3Mask);
                        bomb1On = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    stop2b = true;
                },
            };
            EpisodeResult r2b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0002",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-the-bomb",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        TheBombPower bp = (TheBombPower)ModelDb.Power<TheBombPower>().ToMutable();
                        bp.SetDamage(40m);
                        await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), bp, ctx.LocalPlayer.Creature, 2m, ctx.LocalPlayer.Creature, null);
                    },
                    StopWhen = _ => stop2b,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2b);
            Check(r2b.Abort == null && bomb2On != null && bomb1Off != null && bomb1On != null, $"eot-2b aborted: {r2b.Abort?.Message}");
            if (bomb2On != null && bomb1Off != null && bomb1On != null)
            {
                CheckClean(bomb2On, "eot-bomb2");
                CheckClean(bomb1Off, "eot-bomb1-off");
                CheckClean(bomb1On, "eot-bomb1-on");
                Check(bomb2On.Turn.Incoming > 0, $"eot-bomb2 expected incoming > 0, got {bomb2On.Turn.Incoming}");
                Check(bomb1Off.Turn.Incoming > 0, $"eot-bomb1 OFF expected incoming > 0, got {bomb1Off.Turn.Incoming}");
                Check(bomb1On.Turn.Incoming == 0 && bomb1On.Turn.HpLossNow == 0 && bomb1On.PubFoes[0].DiesBeforeNow,
                    $"eot-bomb1 ON expected incoming=0 lossNow=0 DiesBeforeNow=1, got inc={bomb1On.Turn.Incoming} loss={bomb1On.Turn.HpLossNow}");
            }

            // 2c: ScreamingFlagon (non-empty hand vs empty hand)
            EncodedView? sfFullOn = null, sfEmptyOff = null, sfEmptyOn = null;
            bool stop2c = false;
            var obs2c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2c) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceAttackMove(foe);
                    foe.SetMaxHpInternal(15);
                    foe.SetCurrentHpInternal(15);
                    sfFullOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop2c = true;
                },
            };
            EpisodeResult r2c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0003",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-flagon-full",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "SCREAMING_FLAGON");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                    },
                    StopWhen = _ => stop2c,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2c);
            Check(r2c.Abort == null && sfFullOn != null, $"eot-2c-full aborted: {r2c.Abort?.Message}");
            if (sfFullOn != null)
            {
                CheckClean(sfFullOn, "eot-flagon-full");
                Check(sfFullOn.Turn.Incoming > 0, $"eot-flagon-full expected incoming > 0, got {sfFullOn.Turn.Incoming}");
            }

            bool stop2cE = false;
            var obs2cE = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2cE) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceAttackMove(foe);
                    foe.SetMaxHpInternal(15);
                    foe.SetCurrentHpInternal(15);
                    sfEmptyOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                    sfEmptyOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    stop2cE = true;
                },
            };
            EpisodeResult r2cE = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0004",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-flagon-empty",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "SCREAMING_FLAGON");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                    },
                    StopWhen = _ => stop2cE,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2cE);
            Check(r2cE.Abort == null && sfEmptyOff != null && sfEmptyOn != null, $"eot-2c-empty aborted: {r2cE.Abort?.Message}");
            if (sfEmptyOff != null && sfEmptyOn != null)
            {
                CheckClean(sfEmptyOff, "eot-flagon-empty-off");
                CheckClean(sfEmptyOn, "eot-flagon-empty-on");
                Check(sfEmptyOff.Turn.Incoming > 0, $"eot-flagon-empty OFF expected incoming > 0, got {sfEmptyOff.Turn.Incoming}");
                Check(sfEmptyOn.Turn.Incoming == 0 && sfEmptyOn.Turn.HpLossNow == 0 && sfEmptyOn.PubFoes[0].DiesBeforeNow,
                    $"eot-flagon-empty ON expected incoming=0 lossNow=0 DiesBeforeNow=1, got inc={sfEmptyOn.Turn.Incoming} loss={sfEmptyOn.Turn.HpLossNow}");
            }

            // 2d: Guarded enemy (BufferPower) MUST NOT be deducted by StoneCalendar T7
            bool stop2d = false;
            var obs2d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2d) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceAttackMove(foe);
                    foe.SetMaxHpInternal(15);
                    foe.SetCurrentHpInternal(15);
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        pcs.TurnNumber = 7;
                        scGuardOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop2d = true;
                },
            };
            EpisodeResult r2d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0005",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-stone-calendar-guarded",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 1, foe);
                    },
                    StopWhen = _ => stop2d,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2d);
            Check(r2d.Abort == null && scGuardOn != null, $"eot-2d aborted: {r2d.Abort?.Message}");
            if (scGuardOn != null)
            {
                CheckClean(scGuardOn, "eot-sc-guard");
                Check(scGuardOn.Turn.Incoming > 0 && !scGuardOn.PubFoes[0].DiesBeforeNow && !scGuardOn.PubFoes[0].EndTurnCanKill,
                    $"eot-sc-guard expected incoming>0 EndTurnCanKill=0, got inc={scGuardOn.Turn.Incoming} flags={scGuardOn.PubFoes[0].Flags}");
            }

            // 2e: WaterfallGiant + SteamEruptionPower symmetry across EOT AoE (StoneCalendar T7, TheBomb(1)) & Lightning Orb
            EncodedView? wgScOff = null, wgScOn = null, wgBombOff = null, wgBombOn = null, wgOrbOff = null, wgOrbOn = null, wgBufOn = null;
            bool stop2e = false;
            var obs2e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2e) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceMoveById(foe, "STOMP_MOVE"); // A10 16 attack dmg
                    foe.SetMaxHpInternal(30);
                    foe.SetCurrentHpInternal(30);
                    TheBombPower? bp = ctx.LocalPlayer.Creature.GetPower<TheBombPower>();
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        // (i) StoneCalendar T7 (52 AoE >= 30 HP), TheBomb at 2 (inactive)
                        if (bp != null) bp.SetAmount(2, silent: true);
                        pcs.TurnNumber = 7;
                        wgScOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                        wgScOn = EncodeOne(l, ctx, d, AllCalc4Mask);

                        // (ii) TheBomb(1) (40 AoE >= 30 HP), Turn 2 (StoneCalendar inactive)
                        pcs.TurnNumber = 2;
                        if (bp != null) bp.SetAmount(1, silent: true);
                        wgBombOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                        wgBombOn = EncodeOne(l, ctx, d, AllCalc4Mask);

                        // (iii) Lightning Orb (3 passive dmg >= 3 HP), Turn 2, TheBomb at 2 (inactive)
                        if (bp != null) bp.SetAmount(2, silent: true);
                        foe.SetMaxHpInternal(3);
                        foe.SetCurrentHpInternal(3);
                        wgOrbOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                        wgOrbOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop2e = true;
                },
            };
            EpisodeResult r2e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0006",
                Characters = new[] { "DEFECT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-waterfall-steam-eot",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "STEAM_ERUPTION_POWER", 20, foe);
                        TheBombPower bp = (TheBombPower)ModelDb.Power<TheBombPower>().ToMutable();
                        bp.SetDamage(40m);
                        await PowerCmd.Apply(new ThrowingPlayerChoiceContext(), bp, ctx.LocalPlayer.Creature, 2m, ctx.LocalPlayer.Creature, null);
                    },
                    StopWhen = _ => stop2e,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2e);
            Check(r2e.Abort == null && wgScOff != null && wgScOn != null && wgBombOff != null && wgBombOn != null && wgOrbOff != null && wgOrbOn != null,
                $"eot-2e aborted: {r2e.Abort?.Message}");
            if (wgScOff != null && wgScOn != null && wgBombOff != null && wgBombOn != null && wgOrbOff != null && wgOrbOn != null)
            {
                CheckClean(wgScOff, "eot-wg-sc-off");
                CheckClean(wgScOn, "eot-wg-sc-on");
                CheckClean(wgBombOff, "eot-wg-bomb-off");
                CheckClean(wgBombOn, "eot-wg-bomb-on");
                CheckClean(wgOrbOff, "eot-wg-orb-off");
                CheckClean(wgOrbOn, "eot-wg-orb-on");
                Check(wgScOff.Turn.Incoming == 16 && wgScOn.Turn.Incoming == 0 && wgScOn.Foes[0].IncomingFrom == 0 && wgScOn.Turn.HpLossNow == 0
                    && wgScOn.Foes[0].Guarded && !wgScOn.Foes[0].Kill && !wgScOn.PubFoes[0].EndTurnCanKill,
                    $"eot-wg-sc expected OFF inc=16, ON inc=0 Guarded=1 Kill=0 EndTurnCanKill=0; got off={wgScOff.Turn.Incoming} on={wgScOn.Turn.Incoming} fFlags={wgScOn.Foes[0].Flags} pFlags={wgScOn.PubFoes[0].Flags}");
                Check(wgBombOff.Turn.Incoming == 16 && wgBombOn.Turn.Incoming == 0 && wgBombOn.Foes[0].IncomingFrom == 0 && wgBombOn.Turn.HpLossNow == 0,
                    $"eot-wg-bomb expected OFF inc=16, ON inc=0; got off={wgBombOff.Turn.Incoming} on={wgBombOn.Turn.Incoming}");
                Check(wgOrbOff.Turn.Incoming == 0 && wgOrbOn.Turn.Incoming == 0 && wgOrbOn.Foes[0].IncomingFrom == 0 && wgOrbOn.Turn.HpLossNow == 0,
                    $"eot-wg-orb expected OFF inc=0, ON inc=0 (symmetric); got off={wgOrbOff.Turn.Incoming} on={wgOrbOn.Turn.Incoming}");
            }

            // 2e-guard: WaterfallGiant + SteamEruptionPower + BufferPower(1) MUST still NOT be zeroed by StoneCalendar T7
            bool stop2eg = false;
            var obs2eg = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2eg) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    ForceMoveById(foe, "STOMP_MOVE");
                    foe.SetMaxHpInternal(30);
                    foe.SetCurrentHpInternal(30);
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        pcs.TurnNumber = 7;
                        wgBufOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop2eg = true;
                },
            };
            EpisodeResult r2eg = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4EOA0007",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-waterfall-steam-buffer",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                        await ScenarioTools.ApplyPower(ctx, "STEAM_ERUPTION_POWER", 20, foe);
                        await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 1, foe);
                    },
                    StopWhen = _ => stop2eg,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs2eg);
            Check(r2eg.Abort == null && wgBufOn != null, $"eot-2eg aborted: {r2eg.Abort?.Message}");
            if (wgBufOn != null)
            {
                CheckClean(wgBufOn, "eot-wg-buf-on");
                Check(wgBufOn.Turn.Incoming == 16, $"eot-wg-buf expected incoming=16 (Buffer guards EOT kill), got {wgBufOn.Turn.Incoming}");
            }

            facts["eot_aoe"] = new
            {
                sc_t6_inc = scT6On?.Turn.Incoming,
                sc_t7_off_inc = scT7Off?.Turn.Incoming,
                sc_t7_on_inc = scT7On?.Turn.Incoming,
                bomb1_on_inc = bomb1On?.Turn.Incoming,
                flagon_empty_on_inc = sfEmptyOn?.Turn.Incoming,
                sc_guard_inc = scGuardOn?.Turn.Incoming,
                wg_sc_on_inc = wgScOn?.Turn.Incoming,
                wg_bomb_on_inc = wgBombOn?.Turn.Incoming,
                wg_orb_on_inc = wgOrbOn?.Turn.Incoming,
                wg_buf_on_inc = wgBufOn?.Turn.Incoming,
            };
        }

        // =========================================================================
        //  3. PublicV2 truth: EndTurnCanKill/NextTurnCanKill guard + LavaLamp/MusicBox TriggerArmed
        // =========================================================================
        {
            // 3a: Adaptable (TEST_SUBJECT_BOSS) with StoneCalendar T7 + MercuryHourglass: Calc ON and Calc OFF fallback
            EncodedView? tsOff = null, tsOn = null, tsNoCalcOn = null;
            int noCalcFlags = ResetFlag.Default | ResetFlag.StructuredRefs | ResetFlag.PublicInputsV2 | ResetFlag.Calc4Truth;
            bool stop3a = false;
            var obs3a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop3a) return;
                    PlayerCombatState pcs = ctx.LocalPlayer.PlayerCombatState!;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    foe.SetMaxHpInternal(3);
                    foe.SetCurrentHpInternal(3);
                    int savedTurn = pcs.TurnNumber;
                    try
                    {
                        pcs.TurnNumber = 7;
                        tsOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                        tsOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                        tsNoCalcOn = EncodeOne(l, ctx, d, noCalcFlags);
                    }
                    finally
                    {
                        pcs.TurnNumber = savedTurn;
                    }
                    stop3a = true;
                },
            };
            EpisodeResult r3a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4PV20001",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-pubv2-adaptable",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "STONE_CALENDAR");
                        await ScenarioTools.GiveRelic(ctx, "MERCURY_HOURGLASS");
                        await ScenarioTools.JumpToEncounter(ctx, "TEST_SUBJECT_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                    },
                    StopWhen = _ => stop3a,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs3a);
            Check(r3a.Abort == null && tsOff != null && tsOn != null && tsNoCalcOn != null, $"pubv2-3a aborted: {r3a.Abort?.Message}");
            if (tsOff != null && tsOn != null && tsNoCalcOn != null)
            {
                CheckClean(tsOff, "pubv2-ts-off");
                CheckClean(tsOn, "pubv2-ts-on");
                CheckClean(tsNoCalcOn, "pubv2-ts-nocalc-on");
                Check(tsOff.PubFoes[0].EndTurnCanKill && tsOff.PubFoes[0].NextTurnCanKill,
                    $"pubv2-ts OFF expected legacy 1/1, got flags={tsOff.PubFoes[0].Flags}");
                Check(!tsOn.PubFoes[0].EndTurnCanKill && !tsOn.PubFoes[0].NextTurnCanKill,
                    $"pubv2-ts ON expected guarded 0/0, got flags={tsOn.PubFoes[0].Flags}");
                Check(!tsNoCalcOn.PubFoes[0].EndTurnCanKill && !tsNoCalcOn.PubFoes[0].NextTurnCanKill,
                    $"pubv2-ts NoCalc ON expected guarded 0/0, got flags={tsNoCalcOn.PubFoes[0].Flags}");
            }

            // 3b: LavaLamp, MusicBox & CentennialPuzzle TriggerArmed bit
            int lavaId = l.Vocab.Id("relic", "LAVA_LAMP");
            int musicId = l.Vocab.Id("relic", "MUSIC_BOX");
            int centennialId = l.Vocab.Id("relic", "CENTENNIAL_PUZZLE");
            EncodedView? armOff = null, armOn = null, disarmedOn = null;
            bool stop3b = false;
            var obs3b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop3b) return;
                    LavaLamp ll = ctx.LocalPlayer.Relics.OfType<LavaLamp>().First();
                    MusicBox mb = ctx.LocalPlayer.Relics.OfType<MusicBox>().First();
                    CentennialPuzzle cp = ctx.LocalPlayer.Relics.OfType<CentennialPuzzle>().First();
                    armOff = EncodeOne(l, ctx, d, AllCalc3Mask);
                    armOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    ll._tookDamageThisCombat = true;
                    mb._wasUsedThisTurn = true;
                    cp._usedThisCombat = true;
                    disarmedOn = EncodeOne(l, ctx, d, AllCalc4Mask);
                    ll._tookDamageThisCombat = false;
                    mb._wasUsedThisTurn = false;
                    cp._usedThisCombat = false;
                    stop3b = true;
                },
            };
            EpisodeResult r3b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC4PV20002",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc4-pubv2-armed",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "LAVA_LAMP");
                        await ScenarioTools.GiveRelic(ctx, "MUSIC_BOX");
                        await ScenarioTools.GiveRelic(ctx, "CENTENNIAL_PUZZLE");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                    },
                    StopWhen = _ => stop3b,
                },
            }, new FirstActionPolicy(), new EpisodeOptions { MaxPolicyDecisions = 5 }, obs3b);
            Check(r3b.Abort == null && armOff != null && armOn != null && disarmedOn != null, $"pubv2-3b aborted: {r3b.Abort?.Message}");
            if (armOff != null && armOn != null && disarmedOn != null)
            {
                CheckClean(armOff, "pubv2-armed-off");
                CheckClean(armOn, "pubv2-armed-on");
                CheckClean(disarmedOn, "pubv2-disarmed-on");
                Check(!HasRelicTriggerArmed(armOff.View, lavaId) && !HasRelicTriggerArmed(armOff.View, musicId) && !HasRelicTriggerArmed(armOff.View, centennialId),
                    "pubv2-armed OFF must keep LavaLamp/MusicBox/CentennialPuzzle TriggerArmed=0");
                Check(HasRelicTriggerArmed(armOn.View, lavaId) && HasRelicTriggerArmed(armOn.View, musicId) && HasRelicTriggerArmed(armOn.View, centennialId),
                    "pubv2-armed ON must set LavaLamp/MusicBox/CentennialPuzzle TriggerArmed=1");
                Check(!HasRelicTriggerArmed(disarmedOn.View, lavaId) && !HasRelicTriggerArmed(disarmedOn.View, musicId) && !HasRelicTriggerArmed(disarmedOn.View, centennialId),
                    "pubv2-disarmed ON must clear LavaLamp/MusicBox/CentennialPuzzle TriggerArmed=0");
            }

            facts["pubv2"] = new
            {
                adaptable_off_flags = tsOff?.PubFoes[0].Flags,
                adaptable_on_flags = tsOn?.PubFoes[0].Flags,
                adaptable_nocalc_flags = tsNoCalcOn?.PubFoes[0].Flags,
                lava_armed_on = armOn != null && HasRelicTriggerArmed(armOn.View, lavaId),
                music_armed_on = armOn != null && HasRelicTriggerArmed(armOn.View, musicId),
                centennial_armed_on = armOn != null && HasRelicTriggerArmed(armOn.View, centennialId),
            };
        }

        // =========================================================================
        //  4. STRUCT_REF EventLoseRelic (6) & EventGainRelic (7)
        // =========================================================================
        {
            // 4a: RelicTrader
            int rtLoseCnt = 0, rtGainCnt = 0;
            bool stop4a = false;
            var obs4a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stop4a || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not RelicTrader rt)
                    {
                        return;
                    }
                    stop4a = true;
                    EncodedView off = EncodeOne(l, ctx, d, AllCalc3Mask);
                    EncodedView on = EncodeOne(l, ctx, d, AllCalc4Mask);
                    CheckClean(off, "rt-off");
                    CheckClean(on, "rt-on");
                    Check(SameLegacyRefs(off.View, on.View), "RelicTrader: legacy REFS altered!");
                    Check(!off.StructRefs.Any(r => r.Role == StructRefRole.EventLoseRelic || r.Role == StructRefRole.EventGainRelic),
                        "RelicTrader OFF must emit 0 EventLoseRelic/EventGainRelic rows");

                    IReadOnlyList<RelicModel> owned = rt._ownedRelics!;
                    IReadOnlyList<RelicModel> offered = rt._newRelics!;
                    int nTrades = Math.Min(3, Math.Min(owned.Count, offered.Count));
                    Check(nTrades == 3, $"RelicTrader expected 3 trade options, got {nTrades}");
                    List<StructRefRow> loseRows = on.StructRefs.Where(r => r.Role == StructRefRole.EventLoseRelic).ToList();
                    List<StructRefRow> gainRows = on.StructRefs.Where(r => r.Role == StructRefRole.EventGainRelic).ToList();
                    rtLoseCnt = loseRows.Count;
                    rtGainCnt = gainRows.Count;
                    Check(loseRows.Count == nTrades && gainRows.Count == nTrades,
                        $"RelicTrader expected {nTrades}/{nTrades} lose/gain rows, got {loseRows.Count}/{gainRows.Count}");
                    for (int i = 0; i < nTrades; i++)
                    {
                        int wantLose = l.Vocab.Model("relic", owned[i]);
                        int wantGain = l.Vocab.Model("relic", offered[i]);
                        Check(loseRows.Any(r => r.OwnerTable == T.Options && r.OwnerRow == i && r.VocabId == wantLose && r.Count == 1),
                            $"RelicTrader opt {i} missing EventLoseRelic={owned[i].Id.Entry}");
                        Check(gainRows.Any(r => r.OwnerTable == T.Options && r.OwnerRow == i && r.VocabId == wantGain && r.Count == 1),
                            $"RelicTrader opt {i} missing EventGainRelic={offered[i].Id.Entry}");
                    }
                },
            };
            EpisodeResult r4a = ScenarioRunner.Run(session, "calc4-relic-trader", async ctx =>
            {
                await ScenarioTools.GiveRelic(ctx, "ANCHOR");
                await ScenarioTools.GiveRelic(ctx, "LANTERN");
                await ScenarioTools.GiveRelic(ctx, "BAG_OF_MARBLES");
                await ScenarioTools.GiveRelic(ctx, "BAG_OF_PREPARATION");
                await ScenarioTools.GiveRelic(ctx, "BLOOD_VIAL");
                await ScenarioTools.JumpToEvent(ctx, "RELIC_TRADER");
            }, character: "IRONCLAD", policy: new FirstActionPolicy(), stopWhen: _ => stop4a,
                options: new EpisodeOptions { MaxPolicyDecisions = 10 }, observer: obs4a);
            Check(r4a.Abort == null && stop4a, $"RelicTrader scenario failed (abort={r4a.Abort?.Message})");

            // 4b: WuppyInTrouble
            int wuppyId = l.Vocab.Id("relic", "WUPPY");
            int wuppyRows = 0;
            bool stop4b = false;
            var obs4b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stop4b || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not WuppyInTrouble)
                    {
                        return;
                    }
                    stop4b = true;
                    EncodedView off = EncodeOne(l, ctx, d, AllCalc3Mask);
                    EncodedView on = EncodeOne(l, ctx, d, AllCalc4Mask);
                    CheckClean(off, "wuppy-off");
                    CheckClean(on, "wuppy-on");
                    Check(SameLegacyRefs(off.View, on.View), "WuppyInTrouble: legacy REFS altered!");
                    Check(!off.StructRefs.Any(r => r.Role == StructRefRole.EventGainRelic), "Wuppy OFF must emit 0 EventGainRelic");
                    List<StructRefRow> gains = on.StructRefs.Where(r => r.Role == StructRefRole.EventGainRelic).ToList();
                    wuppyRows = gains.Count;
                    Check(gains.Count == 2
                        && gains.Any(r => r.OwnerTable == T.Options && r.OwnerRow == 0 && r.VocabId == wuppyId)
                        && gains.Any(r => r.OwnerTable == T.Options && r.OwnerRow == 1 && r.VocabId == wuppyId)
                        && !gains.Any(r => r.OwnerRow == 2),
                        $"WuppyInTrouble expected 2 WUPPY EventGainRelic rows on opts 0 & 1, got count={gains.Count}");
                },
            };
            EpisodeResult r4b = ScenarioRunner.Run(session, "calc4-wuppy", async ctx =>
            {
                await ScenarioTools.JumpToEvent(ctx, "WUPPY_IN_TROUBLE");
            }, character: "SILENT", policy: new FirstActionPolicy(), stopWhen: _ => stop4b,
                options: new EpisodeOptions { MaxPolicyDecisions = 10 }, observer: obs4b);
            Check(r4b.Abort == null && stop4b, $"WuppyInTrouble scenario failed (abort={r4b.Abort?.Message})");

            // 4c: TeaMaster
            int boneTeaId = l.Vocab.Id("relic", "BONE_TEA");
            int emberTeaId = l.Vocab.Id("relic", "EMBER_TEA");
            int discTeaId = l.Vocab.Id("relic", "TEA_OF_DISCOURTESY");
            int teaRows = 0;
            bool stop4c = false;
            var obs4c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stop4c || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not TeaMaster)
                    {
                        return;
                    }
                    stop4c = true;
                    EncodedView off = EncodeOne(l, ctx, d, AllCalc3Mask);
                    EncodedView on = EncodeOne(l, ctx, d, AllCalc4Mask);
                    CheckClean(off, "tea-off");
                    CheckClean(on, "tea-on");
                    Check(SameLegacyRefs(off.View, on.View), "TeaMaster: legacy REFS altered!");
                    List<StructRefRow> gains = on.StructRefs.Where(r => r.Role == StructRefRole.EventGainRelic).ToList();
                    teaRows = gains.Count;
                    Check(gains.Count == 3
                        && gains.Any(r => r.OwnerRow == 0 && r.VocabId == boneTeaId)
                        && gains.Any(r => r.OwnerRow == 1 && r.VocabId == emberTeaId)
                        && gains.Any(r => r.OwnerRow == 2 && r.VocabId == discTeaId),
                        $"TeaMaster expected 3 tea EventGainRelic rows, got count={gains.Count}");
                },
            };
            EpisodeResult r4c = ScenarioRunner.Run(session, "calc4-tea-master", async ctx =>
            {
                await PlayerCmd.GainGold(200m, ctx.LocalPlayer);
                await ScenarioTools.JumpToEvent(ctx, "TEA_MASTER");
            }, character: "SILENT", policy: new FirstActionPolicy(), stopWhen: _ => stop4c,
                options: new EpisodeOptions { MaxPolicyDecisions = 10 }, observer: obs4c);
            Check(r4c.Abort == null && stop4c, $"TeaMaster scenario failed (abort={r4c.Abort?.Message})");

            // 4d: ThermaeNonupeipe (incl. DRINK_WATERS random DrinkRelic)
            int towelId = l.Vocab.Id("relic", "BATH_TOWEL");
            int robesId = l.Vocab.Id("relic", "BATH_ROBES");
            int thermaeRows = 0;
            bool stop4d = false;
            var obs4d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stop4d || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not ThermaeNonupeipe tn)
                    {
                        return;
                    }
                    stop4d = true;
                    EncodedView off = EncodeOne(l, ctx, d, AllCalc3Mask);
                    EncodedView on = EncodeOne(l, ctx, d, AllCalc4Mask);
                    CheckClean(off, "thermae-off");
                    CheckClean(on, "thermae-on");
                    Check(SameLegacyRefs(off.View, on.View), "ThermaeNonupeipe: legacy REFS altered!");
                    Check(!off.StructRefs.Any(r => r.Role == StructRefRole.EventLoseRelic || r.Role == StructRefRole.EventGainRelic),
                        "ThermaeNonupeipe OFF must emit 0 EventLoseRelic/EventGainRelic rows");
                    Check(tn._drinkRelic != null, "ThermaeNonupeipe._drinkRelic was null");
                    int drinkId = tn._drinkRelic != null ? l.Vocab.Model("relic", tn._drinkRelic) : 0;
                    List<StructRefRow> gains = on.StructRefs.Where(r => r.Role == StructRefRole.EventGainRelic).ToList();
                    thermaeRows = gains.Count;
                    Check(gains.Count == 3
                        && gains.Any(r => r.OwnerTable == T.Options && r.OwnerRow == 0 && r.VocabId == towelId && r.Count == 1)
                        && gains.Any(r => r.OwnerTable == T.Options && r.OwnerRow == 1 && r.VocabId == robesId && r.Count == 1)
                        && drinkId > 1
                        && gains.Any(r => r.OwnerTable == T.Options && r.OwnerRow == 2 && r.VocabId == drinkId && r.Count == 1),
                        $"ThermaeNonupeipe expected 3 EventGainRelic rows (BATH_TOWEL, BATH_ROBES, {tn._drinkRelic?.Id.Entry}), got count={gains.Count}");
                },
            };
            EpisodeResult r4d = ScenarioRunner.Run(session, "calc4-thermae", async ctx =>
            {
                await PlayerCmd.GainGold(200m, ctx.LocalPlayer);
                ctx.LocalPlayer.Creature.SetCurrentHpInternal(40);
                await ScenarioTools.JumpToEvent(ctx, "THERMAE_NONUPEIPE");
            }, character: "IRONCLAD", policy: new FirstActionPolicy(), stopWhen: _ => stop4d,
                options: new EpisodeOptions { MaxPolicyDecisions = 10 }, observer: obs4d);
            Check(r4d.Abort == null && stop4d, $"ThermaeNonupeipe scenario failed (abort={r4d.Abort?.Message})");

            // 4e: RanwidTheElder (RELIC option -> EventLoseRelic role 6)
            int ranwidLoseRows = 0;
            bool stop4e = false;
            var obs4e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (stop4e || d.Kind != DecisionKind.Event || d.Context is not EventContext ec || ec.Event is not RanwidTheElder)
                    {
                        return;
                    }
                    stop4e = true;
                    EncodedView off = EncodeOne(l, ctx, d, AllCalc3Mask);
                    EncodedView on = EncodeOne(l, ctx, d, AllCalc4Mask);
                    CheckClean(off, "ranwid-off");
                    CheckClean(on, "ranwid-on");
                    Check(SameLegacyRefs(off.View, on.View), "RanwidTheElder: legacy REFS altered!");
                    Check(!off.StructRefs.Any(r => r.Role == StructRefRole.EventLoseRelic || r.Role == StructRefRole.EventGainRelic),
                        "RanwidTheElder OFF must emit 0 EventLoseRelic/EventGainRelic rows");
                    EventOptionInfo? relicOpt = ec.Options.FirstOrDefault(o => o.TextKey == "RANWID_THE_ELDER.pages.INITIAL.options.RELIC");
                    RelicModel? offeredLose = relicOpt?.Models.OfType<RelicModel>().FirstOrDefault();
                    Check(relicOpt != null && offeredLose != null, "RanwidTheElder expected RELIC option with RelicModel hover tip");
                    int wantLoseId = offeredLose != null ? l.Vocab.Model("relic", offeredLose) : 0;
                    bool isOwnedTradable = offeredLose != null && ctx.LocalPlayer.Relics.Any(r => r.IsTradable && r.Id.Entry == offeredLose.Id.Entry);
                    Check(isOwnedTradable, $"RanwidTheElder lose relic {offeredLose?.Id.Entry} not among owned tradable relics");
                    List<StructRefRow> loses = on.StructRefs.Where(r => r.Role == StructRefRole.EventLoseRelic).ToList();
                    List<StructRefRow> gains = on.StructRefs.Where(r => r.Role == StructRefRole.EventGainRelic).ToList();
                    ranwidLoseRows = loses.Count;
                    Check(loses.Count == 1 && gains.Count == 0 && relicOpt != null && wantLoseId > 1
                        && loses[0].OwnerTable == T.Options && loses[0].OwnerRow == relicOpt.Index && loses[0].VocabId == wantLoseId && loses[0].Count == 1,
                        $"RanwidTheElder expected 1 EventLoseRelic on opt {relicOpt?.Index} ({offeredLose?.Id.Entry}), got loses={loses.Count} gains={gains.Count}");
                },
            };
            EpisodeResult r4e = ScenarioRunner.Run(session, "calc4-ranwid", async ctx =>
            {
                await PlayerCmd.GainGold(200m, ctx.LocalPlayer);
                await ScenarioTools.GivePotion(ctx, "FIRE_POTION");
                await ScenarioTools.GiveRelic(ctx, "ANCHOR");
                await ScenarioTools.GiveRelic(ctx, "LANTERN");
                await ScenarioTools.JumpToEvent(ctx, "RANWID_THE_ELDER");
            }, character: "IRONCLAD", policy: new FirstActionPolicy(), stopWhen: _ => stop4e,
                options: new EpisodeOptions { MaxPolicyDecisions = 10 }, observer: obs4e);
            Check(r4e.Abort == null && stop4e, $"RanwidTheElder scenario failed (abort={r4e.Abort?.Message})");

            facts["struct_refs"] = new { relic_trader_lose = rtLoseCnt, relic_trader_gain = rtGainCnt, wuppy = wuppyRows, tea_master = teaRows, thermae = thermaeRows, ranwid_lose = ranwidLoseRows };
        }

        ok = failures.Count == 0;
        return new { ok, checks, failure_count = failures.Count, failures, facts };
    }
}
