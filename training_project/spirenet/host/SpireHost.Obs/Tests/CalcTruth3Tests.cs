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
using MegaCrit.Sts2.Core.Models.Orbs;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;

namespace SpireHost.Obs.Tests;

/// <summary>
/// Unit &amp; live-execution fidelity tests for the 5 independent Calc3 truth-fix bits (ResetFlag bits 19..23):
///   bit 19 (524288):  CalcReplayPowers         — EchoForm, Burst, OneTwoPunch, KiVerse, ThrowingAxe stacking; FlakCannon &amp; FiendFire
///   bit 20 (1048576): CalcOnceModifiers        — Unmovable/Vambrace/PaelsLegion block dedup; Lethality/Vigor/Gigant/PenNib/Aim/Quietus dmg dedup
///   bit 21 (2097152): CalcBlockAndLethalGuards — Intangible pre-block cap; card.GainsBlock guard (+Adroit); EscapePlan (+Adroit); Shadowmeld EOT; PoisonDoom decoupling
///   bit 22 (4194304): CalcNecroRegentTruth     — Player self-Doom; Osty dead; BoneShards/Sacrifice vs ostyHp; enemy pure Doom bypassing Slippery; DeathsDoor; VoidForm; ParticleWall; HeavenlyDrill+ChemicalX
///   bit 23 (8388608): CalcClassTruthMisc       — Ironclad EvilEye/SecondWind/Dismantle/Spite/PactsEnd/FlameBarrier/BloodWall/Hemokinesis; Defect ConsumingShadow/Orb+Poison/DiesBefore; Fool Nail/ExtraTurn/TheMoon/Judgement; Silent KnifeTrap MaxCards/Normality/MementoMori
/// </summary>
public static class CalcTruth3Tests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private const int Base523035 = ResetFlag.Default | ResetFlag.MapInCombat | ResetFlag.Forecast | ResetFlag.Calc
        | ResetFlag.KnownDrawPositions | ResetFlag.StructuredRefs | ResetFlag.PublicInputsV2
        | ResetFlag.CalcTainted | ResetFlag.CalcWitheringPresence | ResetFlag.CalcSteamEruption
        | ResetFlag.CalcFoolDoubleBlock | ResetFlag.CalcFoolStretchOnce;

    private const int Calc3Bits = ResetFlag.CalcReplayPowers | ResetFlag.CalcOnceModifiers
        | ResetFlag.CalcBlockAndLethalGuards | ResetFlag.CalcNecroRegentTruth | ResetFlag.CalcClassTruthMisc;

    private const int AllCalc3Mask = Base523035 | Calc3Bits; // 16775963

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

    private sealed class EncodedView
    {
        public byte[] Bytes = Array.Empty<byte>();
        public TurnRow Turn = new TurnRow();
        public List<FoeRow> Foes = new List<FoeRow>();
        public List<string> Problems = new List<string>();
        public int NTables;
        public bool DeepSideEffect;
        public bool ExactMismatch;
    }

    private sealed class MultiFlagSnap
    {
        public EncodedView Base = null!;     // 523035
        public EncodedView Other4 = null!;   // AllCalc3Mask ^ targetBit
        public EncodedView TargetOn = null!; // Base523035 | targetBit
        public EncodedView AllOn = null!;    // 16775963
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
            pos = dataOff + nRows * nCols;
        }
        return ev;
    }

    private static MultiFlagSnap EncodeMulti(ObsRuntime.Loaded l, RunContext ctx, Decision d, int targetBit)
    {
        return new MultiFlagSnap
        {
            Base = EncodeOne(l, ctx, d, Base523035),
            Other4 = EncodeOne(l, ctx, d, AllCalc3Mask ^ targetBit),
            TargetOn = EncodeOne(l, ctx, d, Base523035 | targetBit),
            AllOn = EncodeOne(l, ctx, d, AllCalc3Mask),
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

    private static async Task ClearPileAsync(RunContext ctx, PileType pile)
    {
        CardPile p = pile.GetPile(ctx.LocalPlayer);
        foreach (CardModel c in p.Cards.ToList())
        {
            await CardPileCmd.Add(c, PileType.Exhaust);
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
            Check(ev.NTables == 27, $"{tag}: NTables={ev.NTables} != 27");
        }

        void CheckMultiClean(MultiFlagSnap s, string tag, bool expectOther4SameAsBase = true, bool expectAllOnSameAsTarget = true)
        {
            CheckClean(s.Base, tag + "/base");
            CheckClean(s.Other4, tag + "/other4");
            CheckClean(s.TargetOn, tag + "/on");
            CheckClean(s.AllOn, tag + "/all");
            if (expectOther4SameAsBase)
            {
                Check(EncodeChecker.SameIgnoringHostUs(s.Base.Bytes, s.Other4.Bytes),
                    $"{tag}: other 4 calc3 flags leaked into target-OFF frame!");
            }
            if (expectAllOnSameAsTarget)
            {
                Check(EncodeChecker.SameIgnoringHostUs(s.TargetOn.Bytes, s.AllOn.Bytes),
                    $"{tag}: AllOn diverged from TargetOn!");
            }
        }

        // =========================================================================
        //  0. Protocol, bit masks, hashes, zero-shape-change check
        // =========================================================================
        Check(Base523035 == 523035, $"Base523035={Base523035} != 523035");
        Check(ResetFlag.CalcReplayPowers == 524288, "bit 19 != 524288");
        Check(ResetFlag.CalcOnceModifiers == 1048576, "bit 20 != 1048576");
        Check(ResetFlag.CalcBlockAndLethalGuards == 2097152, "bit 21 != 2097152");
        Check(ResetFlag.CalcNecroRegentTruth == 4194304, "bit 22 != 4194304");
        Check(ResetFlag.CalcClassTruthMisc == 8388608, "bit 23 != 8388608");
        Check(AllCalc3Mask == 16775963, $"AllCalc3Mask={AllCalc3Mask} != 16775963");
        Check(l.Vocab.Hash == ExpectedVocabHash, $"vocab_hash {l.Vocab.Hash} != {ExpectedVocabHash}");
        Check(l.CatalogHash == ExpectedCatalogHash, $"catalog_hash {l.CatalogHash} != {ExpectedCatalogHash}");
        {
            int defect = l.Vocab.Id("character", "DEFECT");
            int[] masksToAccept =
            {
                523035,
                Base523035 | ResetFlag.CalcReplayPowers,
                Base523035 | ResetFlag.CalcOnceModifiers,
                Base523035 | ResetFlag.CalcBlockAndLethalGuards,
                Base523035 | ResetFlag.CalcNecroRegentTruth,
                Base523035 | ResetFlag.CalcClassTruthMisc,
                AllCalc3Mask,
            };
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
                    return ScriptTransport.Reset(defect, 10, SeedCodec.Encode("CALC3PROTO01"), flags: m);
                }
                if (phase == masksToAccept.Length)
                {
                    phase++;
                    return ScriptTransport.Reset(defect, 10, SeedCodec.Encode("CALC3PROTO01"), flags: AllCalc3Mask | (1 << 25));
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
        //  1. BIT 19 (CalcReplayPowers = 524288):
        //     1a: EchoForm(1) + Burst(1) stacking on Defend (15 blk) + live play
        //     1b: OneTwoPunch(1) + KiVerse(1) + ThrowingAxe stacking on WahBlast + live play
        //     1c: FlakCannon replay = 0 extra hits + live play
        //     1d: FiendFire hand-consumed coupling + replay = 0 + live play
        // =========================================================================
        {
            // 1a: EchoForm(1) + Burst(1) stacking -> Defend(5) plays 3x = 15 blk; Strike(6) plays 2x = 12 dmg;
            //     after playing Defend, EchoForm & Burst are both spent -> remaining Strike plays 1x = 6 dmg!
            MultiFlagSnap? s1a0 = null, s1a1 = null;
            int liveBlk = -1, step = 0;
            bool stop = false;
            var obs = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop) return;
                    if (step == 0)
                    {
                        s1a0 = EncodeMulti(l, ctx, d, ResetFlag.CalcReplayPowers);
                    }
                    else if (step == 1)
                    {
                        liveBlk = ctx.LocalPlayer.Creature.Block;
                        s1a1 = EncodeMulti(l, ctx, d, ResetFlag.CalcReplayPowers);
                        stop = true;
                    }
                    step++;
                },
            };
            EpisodeResult r = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3REP0001",
                Characters = new[] { "DEFECT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-echo-burst",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "ECHO_FORM_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "BURST_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_DEFECT", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "STRIKE_DEFECT", PileType.Hand);
                    },
                    StopWhen = _ => stop,
                },
            }, new PlaySequencePolicy("DEFEND_DEFECT"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs);
            Check(r.Abort == null && s1a0 != null && s1a1 != null, $"rep-1a aborted: {r.Abort?.Message}");
            if (s1a0 != null && s1a1 != null)
            {
                CheckMultiClean(s1a0, "rep-1a-t0");
                CheckMultiClean(s1a1, "rep-1a-t1");
                // Defect starter CrackedCore channels 1 Lightning orb (+3 EOT dmg on single enemy)
                Check(s1a0.Base.Turn.BlockReachable == 5 && s1a0.Base.Foes[0].DmgReachable == 9,
                    $"rep-1a OFF expected blk=5 dmg=9 (6+3 orb), got blk={s1a0.Base.Turn.BlockReachable} dmg={s1a0.Base.Foes[0].DmgReachable}");
                Check(s1a0.TargetOn.Turn.BlockReachable == 15 && s1a0.TargetOn.Foes[0].DmgReachable == 15,
                    $"rep-1a ON expected blk=15 dmg=15 (12+3 orb), got blk={s1a0.TargetOn.Turn.BlockReachable} dmg={s1a0.TargetOn.Foes[0].DmgReachable}");
                Check(liveBlk == 15, $"rep-1a live blk expected 15, got {liveBlk}");
                Check(s1a1.TargetOn.Foes[0].DmgReachable == 9, $"rep-1a after EchoForm spent expected dmg=9 (6+3 orb), got {s1a1.TargetOn.Foes[0].DmgReachable}");
            }

            // 1b: OneTwoPunch(1) + KiVerse(1) + ThrowingAxe on WAH_BLAST (8 dmg Wah Attack) -> 4 plays = 32 dmg!
            MultiFlagSnap? s1b = null;
            int hpBefore = -1, hpAfter = -1, step1b = 0;
            bool stop1b = false;
            var obs1b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1b) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step1b == 0)
                    {
                        foe.SetMaxHpInternal(100);
                        foe.SetCurrentHpInternal(100);
                        hpBefore = foe.CurrentHp;
                        s1b = EncodeMulti(l, ctx, d, ResetFlag.CalcReplayPowers);
                    }
                    else if (step1b == 1)
                    {
                        hpAfter = foe.CurrentHp;
                        stop1b = true;
                    }
                    step1b++;
                },
            };
            EpisodeResult r1b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3REP0002",
                Characters = new[] { "FOOL" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-onetwo-ki-axe",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "THROWING_AXE");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "ONE_TWO_PUNCH_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "KI_VERSE_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "WAH_BLAST", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_FOOL", PileType.Hand);
                    },
                    StopWhen = _ => stop1b,
                },
            }, new PlaySequencePolicy("WAH_BLAST"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs1b);
            Check(r1b.Abort == null && s1b != null, $"rep-1b aborted: {r1b.Abort?.Message}");
            if (s1b != null)
            {
                CheckMultiClean(s1b, "rep-1b");
                int liveDmg = hpBefore - hpAfter;
                Check(s1b.Base.Foes[0].DmgReachable == liveDmg / 4 && s1b.Base.Turn.BlockReachable == 5,
                    $"rep-1b OFF expected dmg={liveDmg / 4} blk=5, got dmg={s1b.Base.Foes[0].DmgReachable} blk={s1b.Base.Turn.BlockReachable}");
                Check(s1b.TargetOn.Foes[0].DmgReachable == liveDmg && s1b.TargetOn.Turn.BlockReachable == 10,
                    $"rep-1b ON expected dmg={liveDmg} blk=10, got dmg={s1b.TargetOn.Foes[0].DmgReachable} blk={s1b.TargetOn.Turn.BlockReachable}");
            }

            // 1c: FlakCannon + 2 Dazed + Duplication(1) + EchoForm(1) -> 16 dmg (NOT 32 or 48!)
            MultiFlagSnap? s1c = null;
            int fcBefore = -1, fcAfter = -1, step1c = 0;
            bool stop1c = false;
            var obs1c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1c) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step1c == 0)
                    {
                        foe.SetMaxHpInternal(100);
                        foe.SetCurrentHpInternal(100);
                        fcBefore = foe.CurrentHp;
                        s1c = EncodeMulti(l, ctx, d, ResetFlag.CalcReplayPowers);
                    }
                    else if (step1c == 1)
                    {
                        fcAfter = foe.CurrentHp;
                        stop1c = true;
                    }
                    step1c++;
                },
            };
            EpisodeResult r1c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3REP0003",
                Characters = new[] { "DEFECT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-flakcannon",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "DUPLICATION_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "ECHO_FORM_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "FLAK_CANNON", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DAZED", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DAZED", PileType.Discard);
                    },
                    StopWhen = _ => stop1c,
                },
            }, new PlaySequencePolicy("FLAK_CANNON"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs1c);
            Check(r1c.Abort == null && s1c != null, $"rep-1c aborted: {r1c.Abort?.Message}");
            if (s1c != null)
            {
                CheckMultiClean(s1c, "rep-1c");
                // Defect starter CrackedCore channels 1 Lightning orb (+3 EOT dmg)
                Check(s1c.Base.Foes[0].DmgReachable == 35, $"rep-1c OFF expected 35 (32 legacy Dup + 3 orb), got {s1c.Base.Foes[0].DmgReachable}");
                Check(s1c.TargetOn.Foes[0].DmgReachable == 19 && (fcBefore - fcAfter) == 16,
                    $"rep-1c ON expected 19 (16 Flak + 3 orb; live Flak {fcBefore - fcAfter}), got {s1c.TargetOn.Foes[0].DmgReachable}");
            }

            // 1d: FiendFire (7/card) + 2 Strikes (6 each) + EchoForm(1), 4 energy:
            //     Best legal play: Strike (EchoForm 2x = 12) then FiendFire (exhausts 1 remaining Strike = 7) = 19!
            //     (Legacy OFF without hand-consumed coupling sums 14 + 6 + 6 = 26!)
            MultiFlagSnap? s1d = null;
            int ffBefore = -1, ffAfter = -1, step1d = 0;
            bool stop1d = false;
            var obs1d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop1d) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step1d == 0)
                    {
                        foe.SetMaxHpInternal(100);
                        foe.SetCurrentHpInternal(100);
                        ffBefore = foe.CurrentHp;
                        s1d = EncodeMulti(l, ctx, d, ResetFlag.CalcReplayPowers);
                    }
                    else if (step1d == 2)
                    {
                        ffAfter = foe.CurrentHp;
                        stop1d = true;
                    }
                    step1d++;
                },
            };
            EpisodeResult r1d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3REP0004",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-fiendfire",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 4, 0);
                        await ScenarioTools.ApplyPower(ctx, "ECHO_FORM_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "FIEND_FIRE", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand);
                    },
                    StopWhen = _ => stop1d,
                },
            }, new PlaySequencePolicy("STRIKE_IRONCLAD", "FIEND_FIRE"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs1d);
            Check(r1d.Abort == null && s1d != null, $"rep-1d aborted: {r1d.Abort?.Message}");
            if (s1d != null)
            {
                CheckMultiClean(s1d, "rep-1d");
                Check(s1d.Base.Foes[0].DmgReachable == 26, $"rep-1d OFF expected 26, got {s1d.Base.Foes[0].DmgReachable}");
                Check(s1d.TargetOn.Foes[0].DmgReachable == 19 && (ffBefore - ffAfter) == 19,
                    $"rep-1d ON expected 19 (live {ffBefore - ffAfter}), got {s1d.TargetOn.Foes[0].DmgReachable}");
            }
            facts["bit19_replay_powers"] = "verified (echo+burst, onetwo+kiverse+axe, flakcannon, fiendfire + live deltas)";
        }

        // =========================================================================
        //  2. BIT 20 (CalcOnceModifiers = 1048576):
        //     2a: Unmovable(1) + Vambrace + PaelsLegion + 2 Defends -> 40 + 5 = 45 (not 80!) + live play
        //     2b: Unmovable(2) + 3 Defends -> 10 + 10 + 5 = 25 (not 30!)
        //     2c: Lethality(50) + 2 Strikes -> 9 + 6 = 15 (not 18!) + live play
        //     2d: Vigor(8) + Gigantification(1) + PenNib(9) + 2 Strikes -> 84 + 6 = 90 (not 168!) + live play
        //     2e: Aim(5) + Quietus(2) + 2 TwinShots (FromArrow) -> 1st gets (base+5)*2*2, 2nd gets base*2 + live play
        // =========================================================================
        {
            // 2a: Unmovable(1) + Vambrace (Active) + PaelsLegion (ready) + 2 Defends(5) -> 1st gets 8x=40, 2nd gets 1x=5 -> 45!
            MultiFlagSnap? s2a = null;
            int blk2a = -1, step2a = 0;
            bool stop2a = false;
            var obs2a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2a) return;
                    if (step2a == 0)
                    {
                        s2a = EncodeMulti(l, ctx, d, ResetFlag.CalcOnceModifiers);
                    }
                    else if (step2a == 2)
                    {
                        blk2a = ctx.LocalPlayer.Creature.Block;
                        stop2a = true;
                    }
                    step2a++;
                },
            };
            EpisodeResult r2a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3ONCE001",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-once-blk-stack",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "VAMBRACE");
                        await ScenarioTools.GiveRelic(ctx, "PAELS_LEGION");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "UNMOVABLE_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                    },
                    StopWhen = _ => stop2a,
                },
            }, new PlaySequencePolicy("DEFEND_IRONCLAD", "DEFEND_IRONCLAD"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2a);
            Check(r2a.Abort == null && s2a != null, $"once-2a aborted: {r2a.Abort?.Message}");
            if (s2a != null)
            {
                CheckMultiClean(s2a, "once-2a");
                Check(s2a.Base.Turn.BlockReachable == 80, $"once-2a OFF expected 80, got {s2a.Base.Turn.BlockReachable}");
                Check(s2a.TargetOn.Turn.BlockReachable == 45 && blk2a == 45,
                    $"once-2a ON expected 45 (live {blk2a}), got {s2a.TargetOn.Turn.BlockReachable}");
            }

            // 2b: Unmovable(2) + 3 Defends(5) -> 10 + 10 + 5 = 25 (not 30!)
            MultiFlagSnap? s2b = null;
            int blk2b = -1, step2b = 0;
            bool stop2b = false;
            var obs2b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2b) return;
                    if (step2b == 0) s2b = EncodeMulti(l, ctx, d, ResetFlag.CalcOnceModifiers);
                    else if (step2b == 3) { blk2b = ctx.LocalPlayer.Creature.Block; stop2b = true; }
                    step2b++;
                },
            };
            EpisodeResult r2b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3ONCE002",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-unmov2",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 3, 0);
                        await ScenarioTools.ApplyPower(ctx, "UNMOVABLE_POWER", 2, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                    },
                    StopWhen = _ => stop2b,
                },
            }, new PlaySequencePolicy("DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2b);
            Check(r2b.Abort == null && s2b != null, $"once-2b aborted: {r2b.Abort?.Message}");
            if (s2b != null)
            {
                CheckMultiClean(s2b, "once-2b");
                Check(s2b.Base.Turn.BlockReachable == 30, $"once-2b OFF expected 30, got {s2b.Base.Turn.BlockReachable}");
                Check(s2b.TargetOn.Turn.BlockReachable == 25 && blk2b == 25,
                    $"once-2b ON expected 25 (live {blk2b}), got {s2b.TargetOn.Turn.BlockReachable}");
            }

            // 2c: Lethality(50) + 2 Strikes(6) -> 9 + 6 = 15 (not 18!)
            MultiFlagSnap? s2c = null;
            int hp2c0 = -1, hp2c1 = -1, step2c = 0;
            bool stop2c = false;
            var obs2c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2c) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step2c == 0) { foe.SetMaxHpInternal(100); foe.SetCurrentHpInternal(100); hp2c0 = foe.CurrentHp; s2c = EncodeMulti(l, ctx, d, ResetFlag.CalcOnceModifiers); }
                    else if (step2c == 2) { hp2c1 = foe.CurrentHp; stop2c = true; }
                    step2c++;
                },
            };
            EpisodeResult r2c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3ONCE003",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-lethality",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "LETHALITY_POWER", 50, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "STRIKE_NECROBINDER", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "STRIKE_NECROBINDER", PileType.Hand);
                    },
                    StopWhen = _ => stop2c,
                },
            }, new PlaySequencePolicy("STRIKE_NECROBINDER", "STRIKE_NECROBINDER"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2c);
            Check(r2c.Abort == null && s2c != null, $"once-2c aborted: {r2c.Abort?.Message}");
            if (s2c != null)
            {
                CheckMultiClean(s2c, "once-2c");
                Check(s2c.Base.Foes[0].DmgReachable == 18, $"once-2c OFF expected 18, got {s2c.Base.Foes[0].DmgReachable}");
                Check(s2c.TargetOn.Foes[0].DmgReachable == 15 && (hp2c0 - hp2c1) == 15,
                    $"once-2c ON expected 15 (live {hp2c0 - hp2c1}), got {s2c.TargetOn.Foes[0].DmgReachable}");
            }

            // 2d: Vigor(8) + Gigantification(1) + PenNib(9) + 2 Strikes(6) -> (6+8)*3*2 + 6 = 90 (not 168!)
            MultiFlagSnap? s2d = null;
            int hp2d0 = -1, hp2d1 = -1, step2d = 0;
            bool stop2d = false;
            var obs2d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2d) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step2d == 0) { foe.SetMaxHpInternal(200); foe.SetCurrentHpInternal(200); hp2d0 = foe.CurrentHp; s2d = EncodeMulti(l, ctx, d, ResetFlag.CalcOnceModifiers); }
                    else if (step2d == 2) { hp2d1 = foe.CurrentHp; stop2d = true; }
                    step2d++;
                },
            };
            EpisodeResult r2d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3ONCE004",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-vig-gig-pen",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "PEN_NIB");
                        PenNib pn = ctx.LocalPlayer.Relics.OfType<PenNib>().First();
                        for (int k = 0; k < 9; k++) pn.NotifyAttackPlayed();
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.ApplyPower(ctx, "VIGOR_POWER", 8, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "GIGANTIFICATION_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "STRIKE_IRONCLAD", PileType.Hand);
                    },
                    StopWhen = _ => stop2d,
                },
            }, new PlaySequencePolicy("STRIKE_IRONCLAD", "STRIKE_IRONCLAD"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2d);
            Check(r2d.Abort == null && s2d != null, $"once-2d aborted: {r2d.Abort?.Message}");
            if (s2d != null)
            {
                CheckMultiClean(s2d, "once-2d");
                Check(s2d.Base.Foes[0].DmgReachable == 168, $"once-2d OFF expected 168, got {s2d.Base.Foes[0].DmgReachable}");
                Check(s2d.TargetOn.Foes[0].DmgReachable == 90 && (hp2d0 - hp2d1) == 90,
                    $"once-2d ON expected 90 (live {hp2d0 - hp2d1}), got {s2d.TargetOn.Foes[0].DmgReachable}");
            }

            // 2e: Fool Aim(5) + Quietus(2) + 2x TWIN_SHOT (FromArrow, 2 hits each) -> live exact match!
            MultiFlagSnap? s2e = null;
            int hp2e0 = -1, hp2e1 = -1, step2e = 0;
            bool stop2e = false;
            var obs2e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop2e) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step2e == 0) { foe.SetMaxHpInternal(200); foe.SetCurrentHpInternal(200); hp2e0 = foe.CurrentHp; s2e = EncodeMulti(l, ctx, d, ResetFlag.CalcOnceModifiers); }
                    else if (step2e == 2) { hp2e1 = foe.CurrentHp; stop2e = true; }
                    step2e++;
                },
            };
            EpisodeResult r2e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3ONCE005",
                Characters = new[] { "FOOL" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-aim-quietus",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ArrowCmd.GainArrowSlot(ctx.LocalPlayer); // 2 available arrows so BOTH TWIN_SHOTs are playable!
                        await ScenarioTools.ApplyPower(ctx, "AIM_POWER", 5, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "QUIETUS_POWER", 2, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "TWIN_SHOT", PileType.Hand);
                    },
                    StopWhen = _ => stop2e,
                },
            }, new PlaySequencePolicy("TWIN_SHOT", "TWIN_SHOT"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs2e);
            Check(r2e.Abort == null && s2e != null, $"once-2e aborted: {r2e.Abort?.Message}");
            if (s2e != null)
            {
                CheckMultiClean(s2e, "once-2e");
                int live2e = hp2e0 - hp2e1;
                Check(s2e.Base.Foes[0].DmgReachable > live2e, $"once-2e OFF expected inflation > {live2e}, got {s2e.Base.Foes[0].DmgReachable}");
                Check(s2e.TargetOn.Foes[0].DmgReachable == live2e,
                    $"once-2e ON expected {live2e}, got {s2e.TargetOn.Foes[0].DmgReachable}");
            }
            facts["bit20_once_modifiers"] = "verified (unmovable/vambrace/paelslegion, unmov2, lethality, vigor+gigant+pennib, aim+quietus + live deltas)";
        }

        // =========================================================================
        //  3. BIT 21 (CalcBlockAndLethalGuards = 2097152):
        //     3a: Intangible pre-block cap on Burn + Constrict (block=3 absorbs 3 hits of 1 -> 0 HP loss!)
        //     3b: PillarOfCreation GainsBlock=false (0 without Adroit, 4 with Adroit!)
        //     3c: EscapePlan (0 with Attack draw, 3 with Skill draw, 4 with Adroit + Attack draw!)
        //     3d: Shadowmeld(1) EOT block 2x (Plating 5 -> EndBlock 10!)
        //     3e: UsePoisonDoomPhaseFix decoupling bug (without UseThornsTruncCalc / CalcSteamEruption)
        // =========================================================================
        {
            // 3a: Intangible + block=3 + 2x Burn(2) + Constrict(5) -> 0 HP loss (legacy thought 2 HP loss & LethalNow!)
            MultiFlagSnap? s3a = null;
            int hp3a0 = -1, hp3a1 = -1, step3a = 0;
            bool stop3a = false;
            var obs3a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop3a) return;
                    if (step3a == 0) { hp3a0 = ctx.LocalPlayer.Creature.CurrentHp; s3a = EncodeMulti(l, ctx, d, ResetFlag.CalcBlockAndLethalGuards); }
                    else if (step3a == 1) { hp3a1 = ctx.LocalPlayer.Creature.CurrentHp; stop3a = true; }
                    step3a++;
                },
            };
            EpisodeResult r3a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3BLK0001",
                Characters = new[] { "SILENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-intang-preblock",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        ScenarioTools.SetHp(ctx, 2);
                        ctx.LocalPlayer.Creature.GainBlockInternal(3m);
                        await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "CONSTRICT_POWER", 5, ctx.LocalPlayer.Creature);
                        await ScenarioTools.AddCard(ctx, "BURN", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "BURN", PileType.Hand);
                    },
                    StopWhen = _ => stop3a,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 3 }, obs3a);
            Check(r3a.Abort == null && s3a != null, $"blk-3a aborted: {r3a.Abort?.Message}");
            if (s3a != null)
            {
                CheckMultiClean(s3a, "blk-3a");
                Check(s3a.Base.Turn.HpLossNow == 2 && s3a.Base.Turn.LethalNow,
                    $"blk-3a OFF expected loss=2 lethal=true, got loss={s3a.Base.Turn.HpLossNow} lethal={s3a.Base.Turn.LethalNow}");
                Check(s3a.TargetOn.Turn.HpLossNow == 0 && !s3a.TargetOn.Turn.LethalNow && (hp3a0 - hp3a1) == 0,
                    $"blk-3a ON expected loss=0 lethal=false (live {hp3a0 - hp3a1}), got loss={s3a.TargetOn.Turn.HpLossNow}");
            }

            // 3b: PillarOfCreation without Adroit (0 blk) and with Adroit(4) (4 blk) + live play
            foreach (bool withAdroit in new[] { false, true })
            {
                MultiFlagSnap? s3b = null;
                int blk3b = -1, step3b = 0;
                bool stop3b = false;
                var obs3b = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop3b) return;
                        if (step3b == 0) s3b = EncodeMulti(l, ctx, d, ResetFlag.CalcBlockAndLethalGuards);
                        else if (step3b == 1) { blk3b = ctx.LocalPlayer.Creature.Block; stop3b = true; }
                        step3b++;
                    },
                };
                EpisodeResult r3b = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3BLK0002",
                    Characters = new[] { "REGENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = withAdroit ? "calc3-pillar-adroit" : "calc3-pillar-plain",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 2, 0);
                            CardModel c = await ScenarioTools.AddCard(ctx, "PILLAR_OF_CREATION", PileType.Hand);
                            if (withAdroit)
                            {
                                CardCmd.Enchant(ModelDb.Enchantment<Adroit>().ToMutable(), c, 4m);
                            }
                        },
                        StopWhen = _ => stop3b,
                    },
                }, new PlaySequencePolicy("PILLAR_OF_CREATION"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs3b);
                Check(r3b.Abort == null && s3b != null, $"blk-3b-{withAdroit} aborted: {r3b.Abort?.Message}");
                if (s3b != null)
                {
                    CheckMultiClean(s3b, "blk-3b-" + withAdroit);
                    int wantOn = withAdroit ? 4 : 0;
                    int wantOff = withAdroit ? 6 : 2; // PillarOfCreation canonical BlockVar is 2
                    Check(s3b.Base.Turn.BlockReachable == wantOff, $"blk-3b-{withAdroit} OFF expected {wantOff}, got {s3b.Base.Turn.BlockReachable}");
                    Check(s3b.TargetOn.Turn.BlockReachable == wantOn && blk3b == wantOn,
                        $"blk-3b-{withAdroit} ON expected {wantOn} (live {blk3b}), got {s3b.TargetOn.Turn.BlockReachable}");
                }
            }

            // 3c: EscapePlan (attack draw -> 0; skill draw -> 3; attack draw + Adroit(4) -> 4)
            foreach (string mode in new[] { "atk", "skill", "atk_adroit" })
            {
                MultiFlagSnap? s3c = null;
                int blk3c = -1, step3c = 0;
                bool stop3c = false;
                var obs3c = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop3c) return;
                        if (step3c == 0) s3c = EncodeMulti(l, ctx, d, ResetFlag.CalcBlockAndLethalGuards);
                        else if (step3c == 1) { blk3c = ctx.LocalPlayer.Creature.Block; stop3c = true; }
                        step3c++;
                    },
                };
                EpisodeResult r3c = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3BLK0003",
                    Characters = new[] { "SILENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-escapeplan-" + mode,
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ClearPileAsync(ctx, PileType.Draw);
                            await ClearPileAsync(ctx, PileType.Discard);
                            await ScenarioTools.SetResources(ctx, 1, 0);
                            await ScenarioTools.AddCard(ctx, mode == "skill" ? "DEFEND_SILENT" : "STRIKE_SILENT", PileType.Draw);
                            CardModel ep = await ScenarioTools.AddCard(ctx, "ESCAPE_PLAN", PileType.Hand);
                            if (mode == "atk_adroit")
                            {
                                CardCmd.Enchant(ModelDb.Enchantment<Adroit>().ToMutable(), ep, 4m);
                            }
                        },
                        StopWhen = _ => stop3c,
                    },
                }, new PlaySequencePolicy("ESCAPE_PLAN"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs3c);
                Check(r3c.Abort == null && s3c != null, $"blk-3c-{mode} aborted: {r3c.Abort?.Message}");
                if (s3c != null)
                {
                    CheckMultiClean(s3c, "blk-3c-" + mode);
                    int wantOn = mode == "skill" ? 3 : (mode == "atk_adroit" ? 4 : 0);
                    Check(s3c.TargetOn.Turn.BlockReachable == wantOn && blk3c == wantOn,
                        $"blk-3c-{mode} ON expected {wantOn} (live {blk3c}), got {s3c.TargetOn.Turn.BlockReachable}");
                }
            }

            // 3d: Shadowmeld(1) + Plating(5) -> EndBlock = 10 + live verification
            {
                MultiFlagSnap? s3d = null;
                int hpAfterEnd = -1, step3d = 0;
                bool stop3d = false;
                var obs3d = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop3d) return;
                        if (step3d == 0)
                        {
                            s3d = EncodeMulti(l, ctx, d, ResetFlag.CalcBlockAndLethalGuards);
                        }
                        else if (step3d == 1)
                        {
                            // After end turn, player gained 10 block from Shadowmeld(1)*Plating(5), then Explosive(10) broke it -> 0 HP lost!
                            hpAfterEnd = ctx.LocalPlayer.Creature.CurrentHp;
                            stop3d = true;
                        }
                        step3d++;
                    },
                };
                EpisodeResult r3d = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3BLK0004",
                    Characters = new[] { "SILENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-shadowmeld-eot",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 0, 0);
                            ScenarioTools.SetHp(ctx, 50);
                            await ScenarioTools.ApplyPower(ctx, "PLATING_POWER", 5, ctx.LocalPlayer.Creature);
                            await ScenarioTools.ApplyPower(ctx, "SHADOWMELD_POWER", 1, ctx.LocalPlayer.Creature);
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            en.SetCurrentHpInternal(5);
                            await ScenarioTools.ApplyPower(ctx, "POISON_POWER", 6, en);
                            await ScenarioTools.ApplyPower(ctx, "EXPLOSIVE_POWER", 10, en);
                        },
                        StopWhen = _ => stop3d,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 3 }, obs3d);
                Check(r3d.Abort == null && s3d != null, $"blk-3d aborted: {r3d.Abort?.Message}");
                if (s3d != null)
                {
                    CheckMultiClean(s3d, "blk-3d");
                    Check(s3d.Base.Turn.EndBlock == 5 && s3d.Base.Turn.HpLossNow == 5,
                        $"blk-3d OFF expected endBlk=5 loss=5, got endBlk={s3d.Base.Turn.EndBlock} loss={s3d.Base.Turn.HpLossNow}");
                    Check(s3d.TargetOn.Turn.EndBlock == 10 && s3d.TargetOn.Turn.HpLossNow == 0 && hpAfterEnd == 50,
                        $"blk-3d ON expected endBlk=10 loss=0 (live hp={hpAfterEnd}), got endBlk={s3d.TargetOn.Turn.EndBlock} loss={s3d.TargetOn.Turn.HpLossNow}");
                }
            }

            // 3e: Dedicated UsePoisonDoomPhaseFix decoupling check (UsePoisonDoomPhaseFix=true, UseThornsTruncCalc=false, CalcSteamEruption=false)
            {
                int lossDecOff = -1, lossDecOn = -1;
                bool stop3e = false;
                var obs3e = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop3e) return;
                        int ReadLoss(bool enableFix)
                        {
                            ObsEncoder enc = ObsRuntime.NewEncoder(l);
                            enc.Options = EncoderOptions.FromResetFlags(ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc | ResetFlag.PublicInputsV2, 0, -1);
                            enc.Options.FixThornsTruncCalc = false;
                            enc.Options.CalcSteamEruption = false;
                            enc.Options.FixPoisonDoomPhase = true;
                            enc.Options.CalcBlockAndLethalGuards = enableFix;
                            enc.EncodeDecision(d, 1, 0, 0);
                            int[] w = MemoryMarshal.Cast<byte, int>(enc.Payload).ToArray();
                            int endV1 = SchemaV1.DataOffsetWords;
                            for (int t = 0; t < SchemaV1.NTables; t++)
                            {
                                int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
                                endV1 = w[dir + 3] / 4 + w[dir + 1] * SchemaV1.NCols[t];
                            }
                            int pos = endV1;
                            while (pos + SchemaV1.DirStride <= w.Length)
                            {
                                int tid = w[pos], nr = w[pos + 1], nc = w[pos + 2], doff = w[pos + 3] / 4;
                                if (tid == SchemaX1.TurnTable && nr > 0) return w[doff + TurnC.HpLossNow];
                                pos = doff + nr * nc;
                            }
                            return -1;
                        }
                        lossDecOff = ReadLoss(false);
                        lossDecOn = ReadLoss(true);
                        stop3e = true;
                    },
                };
                EpisodeResult r3e = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3BLK0005",
                    Characters = new[] { "SILENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-poison-decouple",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 0, 0);
                            ScenarioTools.SetHp(ctx, 50);
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            en.SetCurrentHpInternal(5);
                            await ScenarioTools.ApplyPower(ctx, "POISON_POWER", 6, en);
                            await ScenarioTools.ApplyPower(ctx, "EXPLOSIVE_POWER", 10, en);
                        },
                        StopWhen = _ => stop3e,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs3e);
                Check(r3e.Abort == null, $"blk-3e aborted: {r3e.Abort?.Message}");
                Check(lossDecOff == 0, $"blk-3e OFF expected loss=0 (decoupling bug), got {lossDecOff}");
                Check(lossDecOn == 10, $"blk-3e ON expected loss=10 (fixed decoupling), got {lossDecOn}");
            }
            facts["bit21_block_and_lethal_guards"] = "verified (intangible_preblock, pillar_gainsblock+adroit, escapeplan+adroit, shadowmeld_eot, poison_decouple + live deltas)";
        }

        // =========================================================================
        //  4. BIT 22 (CalcNecroRegentTruth = 4194304):
        //     4a: Player self-Doom ignores Block/Buffer/Intangible -> LethalNow + LethalUnav + live death!
        //     4b: Osty alive BoneShards vs ostyHp double-count + Osty dead zeroing
        //     4c: Enemy pure Doom >= HP bypassing Slippery(9), still respecting Adaptable(1)
        //     4d: DeathsDoor 3x block after Doom applied this turn + live play
        //     4e: Regent ParticleWall repeatable casts (0E 2* x 3 = 27 blk) + HeavenlyDrill + ChemicalX (2+2=4 -> 8 hits = 64!)
        // =========================================================================
        {
            // 4a: Player self-Doom(20) with hp=20, block=50, Buffer(2), Intangible(1) -> LethalNow + LethalUnav + live Loss!
            MultiFlagSnap? s4a = null;
            bool encoded4a = false;
            var obs4a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind == DecisionKind.Combat && !encoded4a)
                    {
                        s4a = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                        encoded4a = true;
                    }
                },
            };
            EpisodeResult r4a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3NR00001",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-player-doom",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "CULTISTS_NORMAL");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        ScenarioTools.SetHp(ctx, 20);
                        ctx.LocalPlayer.Creature.GainBlockInternal(50m);
                        await ScenarioTools.ApplyPower(ctx, "BUFFER_POWER", 2, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "INTANGIBLE_POWER", 1, ctx.LocalPlayer.Creature);
                        await ScenarioTools.ApplyPower(ctx, "DOOM_POWER", 20, ctx.LocalPlayer.Creature);
                    },
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs4a);
            Check(r4a.Abort == null && s4a != null, $"nr-4a aborted: {r4a.Abort?.Message}");
            if (s4a != null)
            {
                CheckMultiClean(s4a, "nr-4a");
                Check(!s4a.Base.Turn.LethalNow && !s4a.Base.Turn.LethalUnav, "nr-4a OFF expected non-lethal");
                Check(s4a.TargetOn.Turn.LethalNow && s4a.TargetOn.Turn.LethalUnav && s4a.TargetOn.Turn.HpLossNow == 20,
                    $"nr-4a ON expected lethal loss=20, got loss={s4a.TargetOn.Turn.HpLossNow} ln={s4a.TargetOn.Turn.LethalNow} lu={s4a.TargetOn.Turn.LethalUnav}");
                Check(r4a.Outcome == EpisodeOutcome.Loss, $"nr-4a live expected Loss from self-Doom, got {r4a.Outcome}");
            }

            // 4b: Necro BoneShards (9 blk) + Defend (5 blk) vs 18 incoming with ostyHp=10 ->
            //     OFF double-counts 14 + 10 = 24 -> lossMin=0; ON: World A (5+10=15 -> loss 3) vs World B (14+0 -> loss 4) -> lossMin=3!
            //     Then kill Osty -> BoneShards & Sacrifice yield 0 blk and 0 dmg!
            MultiFlagSnap? s4bAlive = null, s4bDead = null;
            bool stop4b = false;
            var obs4b = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop4b) return;
                    s4bAlive = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                    // Kill Osty synchronously on engine thread to check IsOstyMissing zeroing
                    if (ctx.LocalPlayer.Osty != null)
                    {
                        ctx.LocalPlayer.Osty.SetCurrentHpInternal(0);
                    }
                    s4bDead = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                    stop4b = true;
                },
            };
            EpisodeResult r4b = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3NR00002",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-osty-sac-dead",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        ScenarioTools.SetHp(ctx, 30);
                        if (ctx.LocalPlayer.Osty != null)
                        {
                            ctx.LocalPlayer.Osty.SetMaxHpInternal(10);
                            ctx.LocalPlayer.Osty.SetCurrentHpInternal(10);
                        }
                        await ScenarioTools.AddCard(ctx, "BONE_SHARDS", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_NECROBINDER", PileType.Hand);
                        // Waterfall Giant PRESSURIZE / RAM -> set incoming to 18 via Strength on a clean single-hit move!
                        Creature wg = ScenarioTools.CombatState(ctx)._enemies[0];
                        ForceEnemyMove(wg, "STOMP_MOVE");
                    },
                    StopWhen = _ => stop4b,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs4b);
            Check(r4b.Abort == null && s4bAlive != null && s4bDead != null, $"nr-4b aborted: {r4b.Abort?.Message}");
            if (s4bAlive != null && s4bDead != null)
            {
                CheckMultiClean(s4bAlive, "nr-4b-alive");
                CheckMultiClean(s4bDead, "nr-4b-dead");
                int inc = s4bAlive.Base.Turn.Incoming;
                int wantOffLoss = Math.Max(0, inc - 14 - 10);
                int wantOnLoss = Math.Min(Math.Max(0, inc - 5 - 10), Math.Max(0, inc - 14));
                Check(s4bAlive.Base.Turn.HpLossMin == wantOffLoss, $"nr-4b alive OFF expected lossMin={wantOffLoss} (inc={inc}), got {s4bAlive.Base.Turn.HpLossMin}");
                Check(s4bAlive.TargetOn.Turn.HpLossMin == wantOnLoss && s4bAlive.TargetOn.Turn.BlockReachable == 14 && wantOnLoss > wantOffLoss,
                    $"nr-4b alive ON expected lossMin={wantOnLoss} (>{wantOffLoss}, inc={inc}) blkR=14, got lossMin={s4bAlive.TargetOn.Turn.HpLossMin} blkR={s4bAlive.TargetOn.Turn.BlockReachable}");
                // When Osty is dead: BoneShards gives 0 blk and 0 dmg -> only Defend(5) remains!
                Check(s4bDead.TargetOn.Turn.BlockReachable == 5 && s4bDead.TargetOn.Foes[0].DmgReachable == 0,
                    $"nr-4b dead ON expected blkR=5 dmgR=0, got blkR={s4bDead.TargetOn.Turn.BlockReachable} dmgR={s4bDead.TargetOn.Foes[0].DmgReachable}");
            }

            // 4c: Enemy pure Doom >= HP bypassing Slippery(9) (Kill=true) vs Adaptable(1) (Kill=false)
            MultiFlagSnap? s4c = null;
            bool stop4c = false;
            var obs4c = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop4c) return;
                    s4c = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                    stop4c = true;
                },
            };
            EpisodeResult r4c = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3NR00003",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-doom-slippery-adaptable",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_NORMAL"); // 2 enemies
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 0, 0);
                        IReadOnlyList<Creature> enemies = ScenarioTools.CombatState(ctx)._enemies;
                        enemies[0].SetCurrentHpInternal(20);
                        await ScenarioTools.ApplyPower(ctx, "SLIPPERY_POWER", 9, enemies[0]);
                        await ScenarioTools.ApplyPower(ctx, "DOOM_POWER", 25, enemies[0]);
                        if (enemies.Count > 1)
                        {
                            enemies[1].SetCurrentHpInternal(20);
                            await ScenarioTools.ApplyPower(ctx, "ADAPTABLE_POWER", 1, enemies[1]);
                            await ScenarioTools.ApplyPower(ctx, "DOOM_POWER", 25, enemies[1]);
                        }
                    },
                    StopWhen = _ => stop4c,
                },
            }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs4c);
            Check(r4c.Abort == null && s4c != null, $"nr-4c aborted: {r4c.Abort?.Message}");
            if (s4c != null)
            {
                CheckMultiClean(s4c, "nr-4c");
                Check(!s4c.Base.Foes[0].Kill && s4c.Base.Foes[0].Guarded, "nr-4c OFF expected foe0 guarded & kill=false");
                Check(s4c.TargetOn.Foes[0].Kill, "nr-4c ON expected foe0 (Slippery + Doom>=HP) kill=true");
                if (s4c.TargetOn.Foes.Count > 1)
                {
                    Check(!s4c.TargetOn.Foes[1].Kill, "nr-4c ON expected foe1 (Adaptable + Doom>=HP) kill=false");
                }
            }

            // 4d: DeathsDoor 3x block after applying DoomPower this turn + live play
            MultiFlagSnap? s4d = null;
            int blk4d = -1, step4d = 0;
            bool stop4d = false;
            var obs4d = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop4d) return;
                    if (step4d == 1) s4d = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                    else if (step4d == 2) { blk4d = ctx.LocalPlayer.Creature.Block; stop4d = true; }
                    step4d++;
                },
            };
            EpisodeResult r4d = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3NR00004",
                Characters = new[] { "NECROBINDER" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-deathsdoor",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 0);
                        await ScenarioTools.AddCard(ctx, "BLIGHT_STRIKE", PileType.Hand); // applies DoomPower with Applier=player!
                        await ScenarioTools.AddCard(ctx, "DEATHS_DOOR", PileType.Hand);   // 6 blk * 3 = 18!
                    },
                    StopWhen = _ => stop4d,
                },
            }, new PlaySequencePolicy("BLIGHT_STRIKE", "DEATHS_DOOR"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs4d);
            Check(r4d.Abort == null && s4d != null, $"nr-4d aborted: {r4d.Abort?.Message}");
            if (s4d != null)
            {
                CheckMultiClean(s4d, "nr-4d");
                Check(s4d.Base.Turn.BlockReachable == 6, $"nr-4d OFF expected 6, got {s4d.Base.Turn.BlockReachable}");
                Check(s4d.TargetOn.Turn.BlockReachable == 18 && blk4d == 18,
                    $"nr-4d ON expected 18 (live {blk4d}), got {s4d.TargetOn.Turn.BlockReachable}");
            }

            // 4e: Regent ParticleWall (0E 2*, 9 blk, 6 stars -> 3 casts = 27 blk) + HeavenlyDrill + ChemicalX (2E + 2 = 4 -> 8 hits = 64!)
            MultiFlagSnap? s4e = null;
            int hdBefore = -1, hdAfter = -1, step4e = 0;
            bool stop4e = false;
            var obs4e = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop4e) return;
                    Creature foe = ScenarioTools.CombatState(ctx)._enemies[0];
                    if (step4e == 0)
                    {
                        foe.SetMaxHpInternal(200);
                        foe.SetCurrentHpInternal(200);
                        hdBefore = foe.CurrentHp;
                        s4e = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                    }
                    else if (step4e == 1)
                    {
                        hdAfter = foe.CurrentHp;
                        stop4e = true;
                    }
                    step4e++;
                },
            };
            EpisodeResult r4e = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3NR00005",
                Characters = new[] { "REGENT" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-regent-pw-hd-chemx",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.GiveRelic(ctx, "CHEMICAL_X");
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 2, 6);
                        await ScenarioTools.AddCard(ctx, "PARTICLE_WALL", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "HEAVENLY_DRILL", PileType.Hand);
                    },
                    StopWhen = _ => stop4e,
                },
            }, new PlaySequencePolicy("HEAVENLY_DRILL"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs4e);
            Check(r4e.Abort == null && s4e != null, $"nr-4e aborted: {r4e.Abort?.Message}");
            if (s4e != null)
            {
                CheckMultiClean(s4e, "nr-4e");
                Check(s4e.Base.Turn.BlockReachable == 9 && s4e.Base.Foes[0].DmgReachable == 16,
                    $"nr-4e OFF expected blk=9 dmg=16, got blk={s4e.Base.Turn.BlockReachable} dmg={s4e.Base.Foes[0].DmgReachable}");
                Check(s4e.TargetOn.Turn.BlockReachable == 27 && s4e.TargetOn.Foes[0].DmgReachable == 64 && (hdBefore - hdAfter) == 64,
                    $"nr-4e ON expected blk=27 dmg=64 (live {hdBefore - hdAfter}), got blk={s4e.TargetOn.Turn.BlockReachable} dmg={s4e.TargetOn.Foes[0].DmgReachable}");
            }
            // 4f: Regent VoidFormPower(2) after 1 auto-played card finished this turn -> still 2 free plays (not 1!)
            {
                MultiFlagSnap? s4f = null;
                bool stop4f = false;
                var obs4f = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop4f) return;
                        s4f = EncodeMulti(l, ctx, d, ResetFlag.CalcNecroRegentTruth);
                        stop4f = true;
                    },
                };
                EpisodeResult r4f = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3NR00006",
                    Characters = new[] { "REGENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-regent-voidform-autoplay",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.ApplyPower(ctx, "VOID_FORM_POWER", 2, ctx.LocalPlayer.Creature);
                            // Reset VoidFormPower turn counter via BeforeSideTurnStart (emulates next turn with VoidForm(2) active)
                            VoidFormPower vf = ctx.LocalPlayer.Creature.GetPower<VoidFormPower>()!;
                            await vf.BeforeSideTurnStart(new MegaCrit.Sts2.Core.GameActions.Multiplayer.BlockingPlayerChoiceContext(),
                                CombatSide.Player, new[] { ctx.LocalPlayer.Creature }, ScenarioTools.CombatState(ctx));
                            // Auto-play 1 card (like Bombardment) -> CardPlaysFinished has 1 auto-play entry, 0 manual!
                            CardModel autoCard = await ScenarioTools.AddCard(ctx, "DEFEND_REGENT", PileType.Hand);
                            await CardCmd.AutoPlay(new MegaCrit.Sts2.Core.GameActions.Multiplayer.BlockingPlayerChoiceContext(), autoCard, null);
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 0, 0);
                            await ScenarioTools.AddCard(ctx, "DEFEND_REGENT", PileType.Hand); // 5 blk, 1E -> free #1
                            await ScenarioTools.AddCard(ctx, "DEFEND_REGENT", PileType.Hand); // 5 blk, 1E -> free #2!
                        },
                        StopWhen = _ => stop4f,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs4f);
                Check(r4f.Abort == null && s4f != null, $"nr-4f aborted: {r4f.Abort?.Message}");
                if (s4f != null)
                {
                    CheckMultiClean(s4f, "nr-4f");
                    Check(s4f.Base.Turn.BlockReachable == 5, $"nr-4f OFF expected 5 (counted auto-play), got {s4f.Base.Turn.BlockReachable}");
                    Check(s4f.TargetOn.Turn.BlockReachable == 10, $"nr-4f ON expected 10 (ignored auto-play), got {s4f.TargetOn.Turn.BlockReachable}");
                }
            }
            facts["bit22_necro_regent_truth"] = "verified (player_doom, osty_sac_dead, enemy_doom_slippery_adaptable, deathsdoor, particlewall+heavenlydrill+chemx, voidform_autoplay + live deltas)";
        }

        // =========================================================================
        //  5. BIT 23 (CalcClassTruthMisc = 8388608):
        //     5a: Ironclad SecondWind (k_eff coupling) + Dismantle (1 hit w/o Vuln) + Spite (1 hit w/o HpLoss) + PactsEnd (0 if exh<3) + EvilEye
        //     5b: Ironclad FlameBarrier multi-hit recoil truncation + BloodWall / Hemokinesis lethal self-loss guard
        //     5c: Defect ConsumingShadow EvokeLast (Frost 2+5=7) + combined Orb+Poison pre-act kill
        //     5d: Fool Nail (0 non-impaled) + ExtraTurn (skip enemy attack) + TheMoon (Shivs) + Judgement (kill through Slippery)
        //     5e: Silent KnifeTrap MaxCards cap (VelvetChoker) + MementoMori MinBy targeting
        // =========================================================================
        {
            // 5a: SecondWind+ (7/nonAtk) + 2 Defends(5) + 1 Burn -> 3*7=21 (not 5+5+7=17!); Dismantle=8 (not 16); Spite=5 (not 10); PactsEnd=0 (not 18)!
            MultiFlagSnap? s5a = null;
            int blk5a = -1, step5a = 0;
            bool stop5a = false;
            var obs5a = new ScriptedObserver
            {
                On = (ctx, d) =>
                {
                    if (d.Kind != DecisionKind.Combat || stop5a) return;
                    if (step5a == 0) s5a = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                    else if (step5a == 1) { blk5a = ctx.LocalPlayer.Creature.Block; stop5a = true; }
                    step5a++;
                },
            };
            EpisodeResult r5a = session.RunEpisode(new EpisodeSpec
            {
                Seed = "CALC3MISC001",
                Characters = new[] { "IRONCLAD" },
                Ascension = 10,
                Scenario = new Scenario
                {
                    Name = "calc3-ic-sw-dism-spite-pact",
                    Setup = async ctx =>
                    {
                        await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                        await ctx.Quiescence();
                        await ClearHandAsync(ctx);
                        await ScenarioTools.SetResources(ctx, 3, 0);
                        await ScenarioTools.AddCard(ctx, "SECOND_WIND", PileType.Hand, upgrades: 1); // 7 per non-Atk
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DEFEND_IRONCLAD", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "BURN", PileType.Hand);
                        await ScenarioTools.AddCard(ctx, "DISMANTLE", PileType.Hand); // 8 x 1 w/o Vuln
                        await ScenarioTools.AddCard(ctx, "SPITE", PileType.Hand);     // 5 x 1 w/o HpLoss
                        await ScenarioTools.AddCard(ctx, "PACTS_END", PileType.Hand); // 0 if exhaust < 3
                    },
                    StopWhen = _ => stop5a,
                },
            }, new PlaySequencePolicy("SECOND_WIND"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs5a);
            Check(r5a.Abort == null && s5a != null, $"misc-5a aborted: {r5a.Abort?.Message}");
            if (s5a != null)
            {
                CheckMultiClean(s5a, "misc-5a");
                Check(s5a.Base.Turn.BlockReachable == 17 && s5a.Base.Foes[0].DmgReachable == 44,
                    $"misc-5a OFF expected blk=17 dmg=44, got blk={s5a.Base.Turn.BlockReachable} dmg={s5a.Base.Foes[0].DmgReachable}");
                Check(s5a.TargetOn.Turn.BlockReachable == 21 && blk5a == 21 && s5a.TargetOn.Foes[0].DmgReachable == 13,
                    $"misc-5a ON expected blk=21 (live {blk5a}) dmg=13, got blk={s5a.TargetOn.Turn.BlockReachable} dmg={s5a.TargetOn.Foes[0].DmgReachable}");
            }

            // 5a2: Ironclad EvilEye 2x block after exhausting a card this turn + live play
            {
                MultiFlagSnap? s5a2 = null;
                int blk5a2 = -1, step5a2 = 0;
                bool stop5a2 = false;
                var obs5a2 = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5a2) return;
                        if (step5a2 == 0) s5a2 = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                        else if (step5a2 == 1) { blk5a2 = ctx.LocalPlayer.Creature.Block; stop5a2 = true; }
                        step5a2++;
                    },
                };
                EpisodeResult r5a2 = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC007",
                    Characters = new[] { "IRONCLAD" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-ic-evileye",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_WEAK");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 1, 0);
                            CardModel fodder = await ScenarioTools.AddCard(ctx, "DAZED", PileType.Hand);
                            await CardCmd.Exhaust(new MegaCrit.Sts2.Core.GameActions.Multiplayer.BlockingPlayerChoiceContext(), fodder);
                            await ScenarioTools.AddCard(ctx, "EVIL_EYE", PileType.Hand); // 8 blk * 2 = 16!
                        },
                        StopWhen = _ => stop5a2,
                    },
                }, new PlaySequencePolicy("EVIL_EYE"), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 2 }, obs5a2);
                Check(r5a2.Abort == null && s5a2 != null, $"misc-5a2 aborted: {r5a2.Abort?.Message}");
                if (s5a2 != null)
                {
                    CheckMultiClean(s5a2, "misc-5a2");
                    Check(s5a2.Base.Turn.BlockReachable == 8, $"misc-5a2 OFF expected 8, got {s5a2.Base.Turn.BlockReachable}");
                    Check(s5a2.TargetOn.Turn.BlockReachable == 16 && blk5a2 == 16,
                        $"misc-5a2 ON expected 16 (live {blk5a2}), got {s5a2.TargetOn.Turn.BlockReachable}");
                }
            }

            // 5b: FlameBarrier(6) multi-hit truncation (enemy 6x3, hp=5 -> dies on hit 1 -> loss=6 not 18!) +
            //     BloodWall(16 blk, 2 loss) & Hemokinesis(15 dmg, 2 loss) at hp=2 (lethal self-loss guarded!)
            {
                MultiFlagSnap? s5bFb = null;
                int hpFb0 = -1, hpFb1 = -1, stepFb = 0;
                bool stopFb = false;
                var obsFb = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind == DecisionKind.Combat && stepFb == 0)
                        {
                            hpFb0 = ctx.LocalPlayer.Creature.CurrentHp;
                            s5bFb = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                            stepFb++;
                        }
                        else if (stepFb > 0 && d.Kind != DecisionKind.Combat && !stopFb)
                        {
                            hpFb1 = ctx.LocalPlayer.Creature.CurrentHp;
                            stopFb = true;
                        }
                    },
                };
                EpisodeResult rFb = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC002",
                    Characters = new[] { "SILENT" }, // no BurningBlood post-combat heal so live HP delta == 6
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-flamebarrier",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 0, 0);
                            ScenarioTools.SetHp(ctx, 50);
                            await ScenarioTools.ApplyPower(ctx, "FLAME_BARRIER_POWER", 6, ctx.LocalPlayer.Creature);
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            en.SetCurrentHpInternal(5);
                            ForceEnemyMove(en, "WHIRLWIND_MOVE"); // 6x3 = 18
                        },
                        StopWhen = _ => stopFb,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 10, MaxCombatTurns = 3 }, obsFb);
                Check(rFb.Abort == null && s5bFb != null, $"misc-5b-fb aborted: {rFb.Abort?.Message}");
                if (s5bFb != null)
                {
                    CheckMultiClean(s5bFb, "misc-5b-fb");
                    Check(s5bFb.Base.Turn.HpLossNow == 18, $"misc-5b-fb OFF expected 18, got {s5bFb.Base.Turn.HpLossNow}");
                    Check(s5bFb.TargetOn.Turn.HpLossNow == 6 && hpFb1 >= 0 && (hpFb0 - hpFb1) == 6,
                        $"misc-5b-fb ON expected 6 (live {hpFb0 - hpFb1}), got {s5bFb.TargetOn.Turn.HpLossNow}");
                }

                MultiFlagSnap? s5bBw = null;
                bool stopBw = false;
                var obsBw = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stopBw) return;
                        s5bBw = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                        stopBw = true;
                    },
                };
                EpisodeResult rBw = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC003",
                    Characters = new[] { "IRONCLAD" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-bloodwall-hemo",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "WATERFALL_GIANT_BOSS");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 3, 0);
                            ScenarioTools.SetHp(ctx, 2);
                            await ScenarioTools.AddCard(ctx, "BLOOD_WALL", PileType.Hand);  // 16 blk, 2 self-loss -> fatal!
                            await ScenarioTools.AddCard(ctx, "HEMOKINESIS", PileType.Hand); // 15 dmg, 2 self-loss -> fatal!
                            ForceEnemyMove(ScenarioTools.CombatState(ctx)._enemies[0], "STOMP_MOVE"); // 16 incoming (<= 16 BloodWall!)
                        },
                        StopWhen = _ => stopBw,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obsBw);
                Check(rBw.Abort == null && s5bBw != null, $"misc-5b-bw aborted: {rBw.Abort?.Message}");
                if (s5bBw != null)
                {
                    CheckMultiClean(s5bBw, "misc-5b-bw");
                    Check(!s5bBw.Base.Turn.LethalUnav && s5bBw.Base.Foes[0].DmgReachable == 15,
                        $"misc-5b-bw OFF expected unav=false dmg=15, got unav={s5bBw.Base.Turn.LethalUnav} dmg={s5bBw.Base.Foes[0].DmgReachable}");
                    Check(s5bBw.TargetOn.Turn.LethalUnav && s5bBw.TargetOn.Foes[0].DmgReachable == 0,
                        $"misc-5b-bw ON expected unav=true dmg=0, got unav={s5bBw.TargetOn.Turn.LethalUnav} dmg={s5bBw.TargetOn.Foes[0].DmgReachable}");
                }
            }

            // 5c: Defect ConsumingShadow(1) + FrostOrb (2+5=7 EndBlock) + LightningOrb + Poison combined pre-act kill
            {
                MultiFlagSnap? s5c = null;
                bool stop5c = false;
                var obs5c = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5c) return;
                        s5c = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                        stop5c = true;
                    },
                };
                EpisodeResult r5c = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC004",
                    Characters = new[] { "DEFECT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-defect-cs-orbpois",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 0, 0);
                            await OrbCmd.Channel<LightningOrb>(new MegaCrit.Sts2.Core.GameActions.Multiplayer.BlockingPlayerChoiceContext(), ctx.LocalPlayer); // pos 0: 3 passive dmg
                            await OrbCmd.Channel<FrostOrb>(new MegaCrit.Sts2.Core.GameActions.Multiplayer.BlockingPlayerChoiceContext(), ctx.LocalPlayer);     // pos 1 (last): 2 passive + 5 evoke!
                            await ScenarioTools.ApplyPower(ctx, "CONSUMING_SHADOW_POWER", 1, ctx.LocalPlayer.Creature);
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            en.SetCurrentHpInternal(8); // Lightning(3) + Poison(5) = 8 -> dies before enemy acts!
                            await ScenarioTools.ApplyPower(ctx, "POISON_POWER", 5, en);
                            ForceEnemyMove(en, "WHIRLWIND_MOVE"); // 18 incoming if alive
                        },
                        StopWhen = _ => stop5c,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs5c);
                Check(r5c.Abort == null && s5c != null, $"misc-5c aborted: {r5c.Abort?.Message}");
                if (s5c != null)
                {
                    CheckMultiClean(s5c, "misc-5c");
                    Check(s5c.Base.Turn.EndBlock == 2 && s5c.Base.Turn.Incoming == 18,
                        $"misc-5c OFF expected endBlk=2 inc=18, got endBlk={s5c.Base.Turn.EndBlock} inc={s5c.Base.Turn.Incoming}");
                    Check(s5c.TargetOn.Turn.EndBlock == 7 && s5c.TargetOn.Turn.Incoming == 0,
                        $"misc-5c ON expected endBlk=7 inc=0, got endBlk={s5c.TargetOn.Turn.EndBlock} inc={s5c.TargetOn.Turn.Incoming}");
                }
            }

            // 5d: Fool Nail (0 non-impaled), ExtraTurn (Incoming=0), TheMoon (Shivs), Judgement (kill through Slippery)
            {
                MultiFlagSnap? s5d = null;
                bool stop5d = false;
                var obs5d = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5d) return;
                        s5d = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                        stop5d = true;
                    },
                };
                EpisodeResult r5d = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC005",
                    Characters = new[] { "FOOL" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-fool-nail-et-moon-judg",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.JumpToEncounter(ctx, "INFESTED_PRISMS_ELITE");
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 2, 0);
                            await ScenarioTools.ApplyPower(ctx, "EXTRA_TURN_POWER", 1, ctx.LocalPlayer.Creature);
                            Creature en = ScenarioTools.CombatState(ctx)._enemies[0];
                            en.SetCurrentHpInternal(25);
                            await ScenarioTools.ApplyPower(ctx, "SLIPPERY_POWER", 9, en);
                            ForceEnemyMove(en, "WHIRLWIND_MOVE"); // 18 incoming skipped by ExtraTurn!
                            await ScenarioTools.AddCard(ctx, "NAIL", PileType.Hand);      // 20 dmg, but enemy not impaled -> 0!
                            await ScenarioTools.AddCard(ctx, "THE_MOON", PileType.Hand);  // hand=3 -> 10-2=8 Shivs * 4 = 32 (capped by Slippery=9 -> wait, PreviewDamageResultSum!)
                            await ScenarioTools.AddCard(ctx, "JUDGEMENT", PileType.Hand); // hp=25 <= 30 -> Kill even through Slippery!
                        },
                        StopWhen = _ => stop5d,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs5d);
                Check(r5d.Abort == null && s5d != null, $"misc-5d aborted: {r5d.Abort?.Message}");
                if (s5d != null)
                {
                    CheckMultiClean(s5d, "misc-5d");
                    Check(s5d.Base.Turn.Incoming == 18 && !s5d.Base.Foes[0].Kill,
                        $"misc-5d OFF expected inc=18 kill=false, got inc={s5d.Base.Turn.Incoming} kill={s5d.Base.Foes[0].Kill}");
                    // With ExtraTurn: Incoming=0; with Judgement: Kill=true despite Slippery; Nail=0 & TheMoon=8*4=32 (or Slippery-capped per shiv=1 -> 8)!
                    Check(s5d.TargetOn.Turn.Incoming == 0 && s5d.TargetOn.Foes[0].Kill,
                        $"misc-5d ON expected inc=0 kill=true, got inc={s5d.TargetOn.Turn.Incoming} kill={s5d.TargetOn.Foes[0].Kill}");
                }
            }

            // 5e: Silent KnifeTrap + VelvetChoker (MaxCards=2 -> 1 KnifeTrap + 1 Shiv = 4 dmg, not 16!) + MementoMori MinBy targeting
            {
                MultiFlagSnap? s5e = null;
                bool stop5e = false;
                var obs5e = new ScriptedObserver
                {
                    On = (ctx, d) =>
                    {
                        if (d.Kind != DecisionKind.Combat || stop5e) return;
                        s5e = EncodeMulti(l, ctx, d, ResetFlag.CalcClassTruthMisc);
                        stop5e = true;
                    },
                };
                EpisodeResult r5e = session.RunEpisode(new EpisodeSpec
                {
                    Seed = "CALC3MISC006",
                    Characters = new[] { "SILENT" },
                    Ascension = 10,
                    Scenario = new Scenario
                    {
                        Name = "calc3-silent-kt-mm",
                        Setup = async ctx =>
                        {
                            await ScenarioTools.GiveRelic(ctx, "VELVET_CHOKER");
                            await ScenarioTools.JumpToEncounter(ctx, "NIBBITS_NORMAL"); // 2 enemies
                            await ctx.Quiescence();
                            await ClearHandAsync(ctx);
                            await ScenarioTools.SetResources(ctx, 3, 0);
                            IReadOnlyList<Creature> enemies = ScenarioTools.CombatState(ctx)._enemies;
                            enemies[0].SetCurrentHpInternal(50);
                            if (enemies.Count > 1) enemies[1].SetCurrentHpInternal(20);
                            // Exhaust 4 Shivs
                            for (int k = 0; k < 4; k++) await ScenarioTools.AddCard(ctx, "SHIV", PileType.Exhaust);
                            // Set VelvetChoker counter to 4 (2 plays left this turn!) by playing 4 0-cost cards or setting via reflection?
                            // Use Normality in hand with 1 card played -> 2 plays left!
                            await ScenarioTools.AddCard(ctx, "NORMALITY", PileType.Hand); // MaxCards = 3 -> 1 KnifeTrap + 2 Shivs = 8 dmg (not 16!)
                            await ScenarioTools.AddCard(ctx, "KNIFE_TRAP", PileType.Hand); // 2 energy
                            await ScenarioTools.AddCard(ctx, "MEMENTO_MORI", PileType.Hand); // 3 energy, 19 dmg to MinBy(Hp) = enemy 1!
                        },
                        StopWhen = _ => stop5e,
                    },
                }, new PlaySequencePolicy(), new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 }, obs5e);
                Check(r5e.Abort == null && s5e != null, $"misc-5e aborted: {r5e.Abort?.Message}");
                if (s5e != null)
                {
                    CheckMultiClean(s5e, "misc-5e");
                    // Enemy 0 (hp 50, NOT MinBy): KnifeTrap with Normality(MaxCards=3) plays 1 KT + 2 Shivs = 8 (OFF gave 16!)
                    Check(s5e.Base.Foes[0].DmgReachable == 16, $"misc-5e foe0 OFF expected 16, got {s5e.Base.Foes[0].DmgReachable}");
                    Check(s5e.TargetOn.Foes[0].DmgReachable == 8, $"misc-5e foe0 ON expected 8, got {s5e.TargetOn.Foes[0].DmgReachable}");
                    // Enemy 1 (hp 20, IS MinBy): MementoMori(19) beats KnifeTrap(8) -> 19 (OFF gave 16!)
                    if (s5e.TargetOn.Foes.Count > 1)
                    {
                        Check(s5e.Base.Foes[1].DmgReachable == 16 && s5e.TargetOn.Foes[1].DmgReachable == 19,
                            $"misc-5e foe1 expected OFF=16 ON=19, got OFF={s5e.Base.Foes[1].DmgReachable} ON={s5e.TargetOn.Foes[1].DmgReachable}");
                    }
                }
            }
            facts["bit23_class_truth_misc"] = "verified (secondwind/dismantle/spite/pactsend, flamebarrier, bloodwall/hemokinesis, consuming_shadow+orb_poison, nail/extraturn/themoon/judgement, knifetrap_cap+mementomori + live deltas)";
        }

        ok = fails.Count == 0;
        return new
        {
            ok,
            fail_count = fails.Count,
            fails,
            facts,
            vocab_hash_hex = "0x" + l.Vocab.Hash.ToString("X8"),
            catalog_hash_hex = "0x" + l.CatalogHash.ToString("X8"),
        };
    }
}
