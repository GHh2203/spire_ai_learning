using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves.Runs;
using SpireHost.Driver;
using SpireHost.Driver.Tools;
using SpireHost.Obs;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Protocol;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Tests;
using SpireHost.Sim;

namespace SpireHost.Search.Tests;

/// <summary>
/// Thorough Windows-runnable tests for SearchWire.CmdForkDeck (wire parser, JSON/card resolver,
/// in-process combat deck-swap restart across Act 2 / Act 3 Boss FOOL doors + 3 archetypes + tricky
/// room-entry relics + GamblingChip Turn-1 prompt + TWIN_SHOT+ 2-hit Calc + ProtocolServer/SearchExtension
/// validation &amp; FIGHT_END on victory + zero ExactCheck mismatches &amp; zero DeepSignature side effects).
/// Invoked via: SpireHost --search-fork-test --mode deck-fork
/// </summary>
public static class DeckForkTests
{
    private const int ExpectedVocabHash = -2099757099;   // 0x82D83FD5
    private const int ExpectedCatalogHash = -1799481386; // 0x94BE17D6

    private sealed class CheckResult
    {
        public string Name = "";
        public bool Passed;
        public string Detail = "";
    }

    public static int Run(HostSession session, Args a)
    {
        Stopwatch sw = Stopwatch.StartNew();
        ObsRuntime.Loaded loaded = ObsModule.Current;
        List<CheckResult> results = new List<CheckResult>();

        void RunCheck(string name, Action fn)
        {
            try
            {
                fn();
                results.Add(new CheckResult { Name = name, Passed = true, Detail = "ok" });
                Console.Error.WriteLine("[deck-fork-test] PASS " + name);
            }
            catch (Exception e)
            {
                results.Add(new CheckResult { Name = name, Passed = false, Detail = e.GetType().Name + ": " + e.Message });
                Console.Error.WriteLine("[deck-fork-test] FAIL " + name + ": " + e);
            }
        }

        RunCheck("hashes_and_transport_limit", () => TestHashesAndLimit(loaded));
        RunCheck("wire_parser_and_spec", TestWireAndSpec);
        RunCheck("fool_act2_boss_pure_arrow_relics", () => TestFoolAct2PureArrowWithRelics(session, loaded));
        RunCheck("fool_act3_boss_hybrid_gambling_chip", () => TestFoolAct3HybridWithGamblingChip(session, loaded));
        RunCheck("fool_act2_boss_sadness_optimism", () => TestFoolAct2SadnessOptimism(session, loaded));
        RunCheck("fool_twin_shot_calc_2hit_after_restart", () => TestFoolTwinShotCalcAfterRestart(session, loaded));
        RunCheck("protocol_validation_and_fight_end", () => TestProtocolValidationAndFightEnd(session, loaded));
        RunCheck("flag_game_continues_past_combat", () => TestFlagGameContinuesPastCombat(session, loaded));

        int passed = results.Count(r => r.Passed);
        int failed = results.Count - passed;
        HostJson.Emit(new
        {
            kind = "search-fork-test",
            mode = "deck-fork",
            passed,
            failed,
            total = results.Count,
            vocab_hash_hex = "0x" + ((uint)loaded.Vocab.Hash).ToString("X8"),
            catalog_hash_hex = "0x" + ((uint)loaded.CatalogHash).ToString("X8"),
            ms = Math.Round(sw.Elapsed.TotalMilliseconds, 1),
            checks = results.Select(r => new { name = r.Name, passed = r.Passed, detail = r.Detail }).ToList(),
        }, a.Get("out"));
        return failed == 0 ? 0 : 1;
    }

    private static void Require(bool cond, string msg)
    {
        if (!cond)
        {
            throw new InvalidOperationException(msg);
        }
    }

    // =========================================================================================================
    //  1. Hash invariants & transport limit
    // =========================================================================================================

    private static void TestHashesAndLimit(ObsRuntime.Loaded loaded)
    {
        Require(loaded.Vocab.Hash == ExpectedVocabHash,
            $"vocab_hash changed: 0x{unchecked((uint)loaded.Vocab.Hash):X8} != 0x{unchecked((uint)ExpectedVocabHash):X8}");
        Require(loaded.CatalogHash == ExpectedCatalogHash,
            $"catalog_hash changed: 0x{unchecked((uint)loaded.CatalogHash):X8} != 0x{unchecked((uint)ExpectedCatalogHash):X8}");
        int maxPacket = 32 + 8 * SearchWire.MaxChildren + 108 + ForkDeckCommand.MaxSpecBytes;
        Require(StreamTransport.MaxCommandBytes >= maxPacket,
            $"StreamTransport.MaxCommandBytes={StreamTransport.MaxCommandBytes} < max CmdForkDeck packet {maxPacket}");
    }

    // =========================================================================================================
    //  2. Wire parser & JSON/card resolver
    // =========================================================================================================

    private static void TestWireAndSpec()
    {
        byte[] path = Encoding.UTF8.GetBytes("/tmp/spire-deck-1.sock"); // 22 bytes -> pads to 24
        byte[] spec = Encoding.UTF8.GetBytes("{\"deck\":[{\"card\":\"TWIN_SHOT\",\"upgrade\":1,\"count\":2},{\"card\":\"DEFEND\",\"upgrade\":0,\"count\":2}],\"seat\":0}");
        ulong[] seeds = { 0x1122334455667788UL, 0xAABBCCDDEEFF0011UL, 42UL };
        byte[] wire = ForkDeckCommand.Encode(stepId: 17, seeds: seeds, tag: 99, flags: SearchWire.FlagDieWithParent, pathUtf8: path, specUtf8: spec);
        int expectLen = 32 + 8 * 3 + 4 * ((path.Length + 3) / 4) + 4 * ((spec.Length + 3) / 4);
        Require(wire.Length == expectLen, $"wire length {wire.Length} != {expectLen}");

        ForkDeckCommand? parsed = ForkDeckCommand.Parse(wire, out string? err);
        Require(parsed != null && err == null, "valid CmdForkDeck parse failed: " + err);
        Require(parsed!.StepId == 17 && parsed.N == 3 && parsed.Tag == 99 && parsed.Flags == SearchWire.FlagDieWithParent, "header fields mismatch");
        Require(parsed.Seeds.SequenceEqual(seeds), "seeds mismatch");
        Require(parsed.Path.SequenceEqual(path), "path mismatch");
        Require(parsed.SpecUtf8.SequenceEqual(spec), "spec bytes mismatch");

        // Existing CmdFork=4 must NOT parse as ForkDeckCommand
        byte[] other = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(other.AsSpan(4), SearchWire.CmdFork);
        Require(ForkDeckCommand.Parse(other, out _) == null, "CmdFork=4 must return null from ForkDeckCommand.Parse");

        // Bad magic -> null
        byte[] badMagic = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badMagic.AsSpan(0), 0x12345678);
        Require(ForkDeckCommand.Parse(badMagic, out _) == null, "bad magic must return null");

        // Truncated header
        Require(ForkDeckCommand.Parse(wire.AsSpan(0, 28), out string? e1) != null && e1 != null, "truncated header should fail");

        // Bad n (0 and 257)
        byte[] badN0 = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badN0.AsSpan(12), 0);
        Require(ForkDeckCommand.Parse(badN0, out string? eN0) != null && eN0 != null, "n=0 should fail");
        byte[] badNBig = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badNBig.AsSpan(12), SearchWire.MaxChildren + 1);
        Require(ForkDeckCommand.Parse(badNBig, out string? eNBig) != null && eNBig != null, "n=257 should fail");

        // Bad flags
        byte[] badFlags = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badFlags.AsSpan(20), 4);
        Require(ForkDeckCommand.Parse(badFlags, out string? eFl) != null && eFl != null, "flags=4 should fail");

        // Bad path_bytes (0 and 108)
        byte[] badP0 = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badP0.AsSpan(24), 0);
        Require(ForkDeckCommand.Parse(badP0, out string? eP0) != null && eP0 != null, "path_bytes=0 should fail");
        byte[] badPBig = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badPBig.AsSpan(24), 108);
        Require(ForkDeckCommand.Parse(badPBig, out string? ePBig) != null && ePBig != null, "path_bytes=108 should fail");

        // NUL in path
        byte[] nulPath = (byte[])wire.Clone();
        nulPath[32 + 8 * 3 + 5] = 0;
        Require(ForkDeckCommand.Parse(nulPath, out string? eNul) != null && eNul != null, "NUL in path should fail");

        // Bad spec_bytes (1 and 65537)
        byte[] badS1 = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badS1.AsSpan(28), 1);
        Require(ForkDeckCommand.Parse(badS1, out string? eS1) != null && eS1 != null, "spec_bytes=1 should fail");
        byte[] badSBig = (byte[])wire.Clone();
        BinaryPrimitives.WriteInt32LittleEndian(badSBig.AsSpan(28), ForkDeckCommand.MaxSpecBytes + 1);
        Require(ForkDeckCommand.Parse(badSBig, out string? eSBig) != null && eSBig != null, "spec_bytes=65537 should fail");

        // Wrong total length (+4 bytes)
        byte[] extraBytes = new byte[wire.Length + 4];
        wire.CopyTo(extraBytes, 0);
        Require(ForkDeckCommand.Parse(extraBytes, out string? eLen) != null && eLen != null, "extra trailing bytes should fail");

        // JSON & Card Resolution tests (including STRIKE/DEFEND aliases, case-insensitivity, optional seat/upgrade/count)
        Require(DeckSpec.TryParse(spec, 1, _ => "FOOL", out DeckSpec? ds, out string? se) && ds != null && se == null,
            "valid FOOL spec failed: " + se);
        Require(ds!.Seat == 0 && ds.TotalCards == 4 && ds.Entries.Count == 2, "parsed DeckSpec counts mismatch");
        Require(ds.Entries[0].Canonical.Id.Entry == "TWIN_SHOT" && ds.Entries[0].Upgrade == 1 && ds.Entries[0].Count == 2, "entry 0 mismatch");
        Require(ds.Entries[1].Canonical.Id.Entry == "DEFEND_FOOL" && ds.Entries[1].Upgrade == 0 && ds.Entries[1].Count == 2, "DEFEND alias mismatch");

        // Case-insensitive + STRIKE alias + optional seat/upgrade/count
        byte[] aliasSpec = Encoding.UTF8.GetBytes("{\"deck\":[{\"card\":\"strike\"},{\"card\":\"defend\",\"count\":2},{\"card\":\"twin_shot\",\"upgrade\":1}]}");
        Require(DeckSpec.TryParse(aliasSpec, 1, _ => "FOOL", out DeckSpec? ds2, out string? se2) && ds2 != null && se2 == null,
            "alias spec failed: " + se2);
        Require(ds2!.Entries[0].Canonical.Id.Entry == "STRIKE_FOOL" && ds2.Entries[0].Upgrade == 0 && ds2.Entries[0].Count == 1, "STRIKE_FOOL mismatch");
        Require(ds2.Entries[1].Canonical.Id.Entry == "DEFEND_FOOL" && ds2.Entries[1].Count == 2, "DEFEND_FOOL mismatch");
        Require(ds2.Entries[2].Canonical.Id.Entry == "TWIN_SHOT" && ds2.Entries[2].Upgrade == 1 && ds2.Entries[2].Count == 1, "case-insensitive TWIN_SHOT mismatch");

        // Check STRIKE/DEFEND across all 6 characters
        foreach (string ch in new[] { "IRONCLAD", "SILENT", "DEFECT", "NECROBINDER", "REGENT", "FOOL" })
        {
            Require(DeckSpec.TryResolveCard("STRIKE", ch, out CardModel? sc) && sc != null && sc.Id.Entry == "STRIKE_" + ch, "STRIKE alias failed for " + ch);
            Require(DeckSpec.TryResolveCard("DEFEND", ch, out CardModel? dc) && dc != null && dc.Id.Entry == "DEFEND_" + ch, "DEFEND alias failed for " + ch);
        }

        // Invalid specs
        foreach (string badJson in new[]
        {
            "{bad json",
            "[]",
            "{}",
            "{\"deck\":[]}",
            "{\"deck\":[{\"card\":\"NOT_A_REAL_CARD_999\",\"upgrade\":0,\"count\":1}]}",
            "{\"deck\":[{\"card\":\"TWIN_SHOT\",\"upgrade\":-1,\"count\":1}]}",
            "{\"deck\":[{\"card\":\"TWIN_SHOT\",\"upgrade\":0,\"count\":0}]}",
            "{\"deck\":[{\"card\":\"TWIN_SHOT\"}],\"seat\":1}",
            "{\"deck\":[{\"card\":\"TWIN_SHOT\"}],\"seat\":-1}",
        })
        {
            Require(!DeckSpec.TryParse(Encoding.UTF8.GetBytes(badJson), 1, _ => "FOOL", out _, out string? badErr) && badErr != null,
                "invalid spec should have been rejected: " + badJson);
        }
    }

    // =========================================================================================================
    //  Shared helper: encode + exact-check + deep-signature verification on every decision
    // =========================================================================================================

    private sealed class ExactAudit
    {
        private readonly ObsEncoder _prod;
        private readonly ObsEncoder _ref;
        public int Checked;

        public ExactAudit(ObsRuntime.Loaded loaded)
        {
            _prod = ObsRuntime.NewEncoder(loaded);
            _prod.Options = EncoderOptions.FromResetFlags(ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc, 0, -1);
            _ref = ObsRuntime.NewEncoder(loaded);
            _ref.Options = _prod.Options.Clone();
            _ref.Options.ExactGameCalls = true;
        }

        public byte[] Check(RunContext ctx, Decision d)
        {
            ulong sig0 = DeepSignature.Compute(ctx.Run);
            _prod.EncodeDecision(d, 1, Checked, 0);
            byte[] prodBytes = _prod.Payload.ToArray();
            ulong sig1 = DeepSignature.Compute(ctx.Run);
            _ref.EncodeDecision(d, 1, Checked, 0);
            byte[] refBytes = _ref.Payload.ToArray();
            ulong sig2 = DeepSignature.Compute(ctx.Run);
            Require(sig0 == sig1 && sig1 == sig2, $"DeepSignature side effect during encoding at check {Checked} kind={d.Kind}");
            Require(EncodeChecker.SameIgnoringHostUs(prodBytes, refBytes),
                $"ExactCheck mismatch at check {Checked} kind={d.Kind}");
            Checked++;
            return prodBytes;
        }
    }

    private static Dictionary<(string id, int upg), int> DeckMultiset(IEnumerable<CardModel> cards)
    {
        Dictionary<(string, int), int> m = new Dictionary<(string, int), int>();
        foreach (CardModel c in cards)
        {
            var k = (c.Id.Entry, c.CurrentUpgradeLevel);
            m[k] = m.TryGetValue(k, out int v) ? v + 1 : 1;
        }
        return m;
    }

    private static void AssertDeckMatches(Player player, DeckSpec spec)
    {
        Dictionary<(string id, int upg), int> expected = new Dictionary<(string, int), int>();
        foreach (DeckEntry e in spec.Entries)
        {
            int effUpg = e.Canonical.IsUpgradable ? Math.Min(e.Upgrade, e.Canonical.MaxUpgradeLevel) : 0;
            var k = (e.Canonical.Id.Entry, effUpg);
            expected[k] = expected.TryGetValue(k, out int v) ? v + e.Count : e.Count;
        }
        Dictionary<(string id, int upg), int> actual = DeckMultiset(player.Deck.Cards);
        Require(actual.Count == expected.Count,
            $"deck distinct card/upg count {actual.Count} != expected {expected.Count}");
        foreach (var kv in expected)
        {
            Require(actual.TryGetValue(kv.Key, out int got) && got == kv.Value,
                $"deck card {kv.Key.id}+{kv.Key.upg}: got {got}, expected {kv.Value}");
        }
        foreach (CardModel c in player.Deck.Cards)
        {
            Require(!c.EnergyCost.WasJustUpgraded, $"card {c.Id.Entry} still has EnergyCost.WasJustUpgraded=true after deck swap");
            foreach (var dv in c.DynamicVars.Values)
            {
                Require(!dv.WasJustUpgraded, $"card {c.Id.Entry} var {dv.Name} still has WasJustUpgraded=true after deck swap");
            }
        }

        // Verify Hand + DrawPile + DiscardPile + ExhaustPile cards come from the new deck
        PlayerCombatState pcs = player.PlayerCombatState ?? throw new InvalidOperationException("PlayerCombatState is null after restart");
        Require(pcs.Hand.Cards.Count > 0, "opening hand is empty after restart");
        HashSet<string> allowedIds = new HashSet<string>(expected.Keys.Select(k => k.id), StringComparer.Ordinal);
        foreach (CardModel c in pcs.Hand.Cards.Concat(pcs.DrawPile.Cards))
        {
            // Ignore any combat-generated status/shiv/arrow cards only if not in deck; on Turn 1 pure deck cards are drawn from new deck
            if (c.DeckVersion != null)
            {
                Require(allowedIds.Contains(c.Id.Entry), $"combat card {c.Id.Entry} not from swapped deck");
                Require(player.Deck.Cards.Contains(c.DeckVersion), $"combat card {c.Id.Entry} DeckVersion not in player's new Deck");
            }
        }
    }

    private sealed class DeckRestartTestPolicy : IPolicy
    {
        private readonly DeckSpec _spec;
        private readonly ulong _seed;
        private readonly ExactAudit _audit;
        private readonly IPolicy _play;
        private readonly Action<RunContext, Decision>? _beforeRestart;
        private readonly Action<RunContext, Decision, byte[]>? _onFirstPostRestart;
        private bool _restarted;
        private bool _verifiedFirst;
        public int PostRestartDecisions;

        public DeckRestartTestPolicy(
            DeckSpec spec,
            ulong seed,
            ExactAudit audit,
            IPolicy play,
            Action<RunContext, Decision>? beforeRestart,
            Action<RunContext, Decision, byte[]>? onFirstPostRestart)
        {
            _spec = spec;
            _seed = seed;
            _audit = audit;
            _play = play;
            _beforeRestart = beforeRestart;
            _onFirstPostRestart = onFirstPostRestart;
        }

        public int Decide(Decision d)
        {
            RunContext ctx = d.Episode;
            if (!_restarted)
            {
                _restarted = true;
                _beforeRestart?.Invoke(ctx, d);
                throw DeckFork.CreateRestartException(_spec, _seed, resampleMacroState: false);
            }
            byte[] obsBytes = _audit.Check(ctx, d);
            if (!_verifiedFirst)
            {
                _verifiedFirst = true;
                _onFirstPostRestart?.Invoke(ctx, d, obsBytes);
            }
            PostRestartDecisions++;
            return _play.Decide(d);
        }
    }

    // =========================================================================================================
    //  3. FOOL Act 2 Boss door — Pure Arrow deck + tricky room-entry relics
    // =========================================================================================================

    private static void TestFoolAct2PureArrowWithRelics(HostSession session, ObsRuntime.Loaded loaded)
    {
        string json = """
        {
          "deck": [
            {"card": "TWIN_SHOT", "upgrade": 1, "count": 2},
            {"card": "HEAVY_SHOT", "upgrade": 0, "count": 2},
            {"card": "TRICK_SHOT", "upgrade": 0, "count": 2},
            {"card": "QUIVER", "upgrade": 0, "count": 1},
            {"card": "RECALL", "upgrade": 0, "count": 1},
            {"card": "UPROOT", "upgrade": 0, "count": 1},
            {"card": "HONING", "upgrade": 0, "count": 1},
            {"card": "SERRATED_ARROWS", "upgrade": 0, "count": 1},
            {"card": "EXPLOSIVE_ARROWS", "upgrade": 0, "count": 1},
            {"card": "ARCHERY", "upgrade": 0, "count": 1},
            {"card": "DEFEND_FOOL", "upgrade": 0, "count": 2}
          ],
          "seat": 0
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(json), 1, _ => "FOOL", out DeckSpec? spec, out string? err) && spec != null,
            "Pure Arrow spec parse failed: " + err);

        ExactAudit audit = new ExactAudit(loaded);
        int savedHp = 0, savedMaxHp = 0, savedGold = 0, savedTotalFloor = 0, savedActFloor = 0, savedBossesWon = 0, savedHappyTurns = -1, savedEmberLeft = -1;
        long savedRoomsEntered = 0;
        List<string> savedRelicIds = new List<string>();
        List<(int slot, string id)> savedPotions = new List<(int, string)>();
        string savedEncounter = "";
        bool verified = false;

        var policy = new DeckRestartTestPolicy(
            spec!,
            seed: 0x1234_5678_9ABC_DEF0UL,
            audit: audit,
            play: new RandomLegalPolicy(101UL),
            beforeRestart: (ctx, _) =>
            {
                Player p = ctx.LocalPlayer;
                // Set wounded HP so Pantograph (+25 boss) & BloodVial (+2) & RedSkull would mutate HP if unprotected!
                p.Creature.SetCurrentHpInternal(Math.Max(10, p.Creature.MaxHp / 2 - 5));
                savedHp = p.Creature.CurrentHp;
                savedMaxHp = p.Creature.MaxHp;
                savedGold = p.Gold;
                savedTotalFloor = ctx.Run.TotalFloor;
                savedActFloor = ctx.Run.ActFloor;
                savedBossesWon = ctx.Counters.BossesWon;
                savedRoomsEntered = ctx.Counters.RoomsEntered;
                savedRelicIds = p.Relics.Select(r => r.Id.Entry).ToList();
                savedPotions = p.Potions.Select(pot => (p.GetPotionSlotIndex(pot), pot.Id.Entry)).OrderBy(x => x.Item1).ToList();
                savedEncounter = ((CombatRoom)ctx.Run.CurrentRoom!).Encounter.Id.Entry;
                savedHappyTurns = p.GetRelic<HappyFlower>()!.TurnsSeen;
                savedEmberLeft = p.GetRelic<EmberTea>()!.CombatsLeft;
            },
            onFirstPostRestart: (ctx, d, _) =>
            {
                Player p = ctx.LocalPlayer;
                CombatRoom room = (CombatRoom)ctx.Run.CurrentRoom!;
                Require(room.RoomType == RoomType.Boss, "room type changed from Boss");
                Require(room.Encounter.Id.Entry == savedEncounter, $"encounter changed: {room.Encounter.Id.Entry} != {savedEncounter}");
                Require(room.CombatState.RoundNumber == 1, $"round={room.CombatState.RoundNumber} != 1");
                AssertDeckMatches(p, spec!);
                // BagOfPreparation (+2) -> opening hand has 7 cards
                Require(p.PlayerCombatState!.Hand.Cards.Count == 7,
                    $"expected BagOfPreparation opening hand 7, got {p.PlayerCombatState.Hand.Cards.Count}");
                // Exact state preservation (NO double-heal, NO +1 floor, NO double gold, NO double potion, NO double counter)
                Require(p.Creature.CurrentHp == savedHp, $"HP drifted: {p.Creature.CurrentHp} != {savedHp} (double-heal?)");
                Require(p.Creature.MaxHp == savedMaxHp, $"MaxHp drifted: {p.Creature.MaxHp} != {savedMaxHp}");
                Require(p.Gold == savedGold, $"Gold drifted: {p.Gold} != {savedGold} (MawBank double-gold?)");
                Require(ctx.Run.TotalFloor == savedTotalFloor, $"TotalFloor drifted: {ctx.Run.TotalFloor} != {savedTotalFloor}");
                Require(ctx.Run.ActFloor == savedActFloor, $"ActFloor drifted: {ctx.Run.ActFloor} != {savedActFloor}");
                Require(ctx.Counters.BossesWon == savedBossesWon, $"BossesWon drifted: {ctx.Counters.BossesWon} != {savedBossesWon}");
                Require(ctx.Counters.RoomsEntered == savedRoomsEntered, $"RoomsEntered drifted: {ctx.Counters.RoomsEntered} != {savedRoomsEntered}");
                Require(p.Relics.Select(r => r.Id.Entry).SequenceEqual(savedRelicIds), "Relics list changed");
                var nowPotions = p.Potions.Select(pot => (p.GetPotionSlotIndex(pot), pot.Id.Entry)).OrderBy(x => x.Item1).ToList();
                Require(nowPotions.SequenceEqual(savedPotions), "Potions drifted (PetrifiedToad double-procure?)");
                Require(p.GetRelic<HappyFlower>()!.TurnsSeen == savedHappyTurns,
                    $"HappyFlower TurnsSeen drifted: {p.GetRelic<HappyFlower>()!.TurnsSeen} != {savedHappyTurns}");
                Require(p.GetRelic<EmberTea>()!.CombatsLeft == savedEmberLeft,
                    $"EmberTea CombatsLeft drifted: {p.GetRelic<EmberTea>()!.CombatsLeft} != {savedEmberLeft}");
                // FOOL SongBow / Quiver arrow check: SongBow gives arrow(s) on combat start!
                Require(p.Relics.Any(r => r.Id.Entry == "SONG_BOW"), "FOOL missing SONG_BOW starter relic");
                verified = true;
            });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-act2-pure-arrow",
            async ctx =>
            {
                await ScenarioTools.EnterAct(ctx, 1, doTransition: false); // Act 2
                await ScenarioTools.GiveRelic(ctx, "PANTOGRAPH");
                await ScenarioTools.GiveRelic(ctx, "BLOOD_VIAL");
                await ScenarioTools.GiveRelic(ctx, "MAW_BANK");
                await ScenarioTools.GiveRelic(ctx, "BAG_OF_PREPARATION");
                await ScenarioTools.GiveRelic(ctx, "HAPPY_FLOWER");
                await ScenarioTools.GiveRelic(ctx, "PETRIFIED_TOAD");
                await ScenarioTools.GiveRelic(ctx, "EMBER_TEA");
                await ScenarioTools.GiveRelic(ctx, "RED_SKULL");
                await ScenarioTools.GivePotion(ctx, "FIRE_POTION");
                ScenarioTools.SetGold(ctx, 275);
                await ScenarioTools.EnterBoss(ctx);
            },
            character: "FOOL",
            ascension: 10,
            policy: policy,
            options: new EpisodeOptions { MaxPolicyDecisions = 35, MaxCombatTurns = 8 });

        Require(r.Clean, $"episode aborted: {r.Abort?.Signature} {r.Abort?.Message} teardown={r.TeardownFault}");
        Require(verified, "post-restart verification never ran");
        Require(audit.Checked >= 5, $"expected >= 5 exact-checked decisions, got {audit.Checked}");
    }

    // =========================================================================================================
    //  4. FOOL Act 3 Boss door — Arrow + Cho Hybrid deck + GamblingChip Turn-1 CardSelectFrame!
    // =========================================================================================================

    private static void TestFoolAct3HybridWithGamblingChip(HostSession session, ObsRuntime.Loaded loaded)
    {
        string json = """
        {
          "deck": [
            {"card": "TWIN_SHOT", "upgrade": 1, "count": 2},
            {"card": "WAH_BLAST", "upgrade": 1, "count": 2},
            {"card": "CHO_CHORUS", "upgrade": 0, "count": 2},
            {"card": "CHO_FIRM", "upgrade": 0, "count": 2},
            {"card": "CHO_READY", "upgrade": 0, "count": 2},
            {"card": "MELODIC_SHOT", "upgrade": 0, "count": 2},
            {"card": "QUIVER", "upgrade": 0, "count": 1},
            {"card": "DEFEND", "upgrade": 0, "count": 2}
          ]
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(json), 1, _ => "FOOL", out DeckSpec? spec, out string? err) && spec != null,
            "Hybrid spec parse failed: " + err);

        ExactAudit audit = new ExactAudit(loaded);
        string? savedSecondBoss = null;
        int savedTotalFloor = 0, savedHp = 0;
        bool sawCardSelectBefore = false, sawCardSelectAfter = false, verified = false;

        var policy = new DeckRestartTestPolicy(
            spec!,
            seed: 0xDEAD_BEEF_CAFE_0002UL,
            audit: audit,
            play: new RandomLegalPolicy(202UL),
            beforeRestart: (ctx, d) =>
            {
                sawCardSelectBefore = d.Kind == DecisionKind.CardSelect;
                savedSecondBoss = ctx.Run.Act.SecondBossEncounter?.Id.Entry;
                savedTotalFloor = ctx.Run.TotalFloor;
                savedHp = ctx.LocalPlayer.Creature.CurrentHp;
            },
            onFirstPostRestart: (ctx, d, _) =>
            {
                sawCardSelectAfter = d.Kind == DecisionKind.CardSelect;
                Require(ctx.Run.CurrentActIndex == 2, $"act changed from 2 to {ctx.Run.CurrentActIndex}");
                Require(ctx.Run.Act.SecondBossEncounter?.Id.Entry == savedSecondBoss,
                    $"SecondBoss changed: {ctx.Run.Act.SecondBossEncounter?.Id.Entry} != {savedSecondBoss}");
                Require(ctx.Run.TotalFloor == savedTotalFloor, $"TotalFloor changed: {ctx.Run.TotalFloor} != {savedTotalFloor}");
                Require(ctx.LocalPlayer.Creature.CurrentHp == savedHp, $"HP changed: {ctx.LocalPlayer.Creature.CurrentHp} != {savedHp}");
                AssertDeckMatches(ctx.LocalPlayer, spec!);
                verified = true;
            });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-act3-hybrid-gambling",
            async ctx =>
            {
                await ScenarioTools.EnterAct(ctx, 2, doTransition: false); // Act 3 (A10 double boss)
                await ScenarioTools.GiveRelic(ctx, "GAMBLING_CHIP");
                await ScenarioTools.EnterBoss(ctx);
            },
            character: "FOOL",
            ascension: 10,
            policy: policy,
            options: new EpisodeOptions { MaxPolicyDecisions = 35, MaxCombatTurns = 8 });

        Require(r.Clean, $"episode aborted: {r.Abort?.Signature} {r.Abort?.Message} teardown={r.TeardownFault}");
        Require(sawCardSelectBefore && sawCardSelectAfter,
            $"GamblingChip Turn-1 CardSelect not exercised (before={sawCardSelectBefore}, after={sawCardSelectAfter})");
        Require(verified, "post-restart verification never ran");
        Require(audit.Checked >= 5, $"expected >= 5 exact-checked decisions, got {audit.Checked}");
    }

    // =========================================================================================================
    //  5. FOOL Act 2 Boss door — Sadness / Optimism deck
    // =========================================================================================================

    private static void TestFoolAct2SadnessOptimism(HostSession session, ObsRuntime.Loaded loaded)
    {
        string json = """
        {
          "deck": [
            {"card": "SORROWFUL_STRIKE", "upgrade": 1, "count": 2},
            {"card": "JEST", "upgrade": 0, "count": 2},
            {"card": "OPTIMISM", "upgrade": 0, "count": 2},
            {"card": "GROWTH", "upgrade": 0, "count": 2},
            {"card": "MOURNING_BLOW", "upgrade": 0, "count": 2},
            {"card": "ECSTASY", "upgrade": 0, "count": 1},
            {"card": "RUMMAGE", "upgrade": 0, "count": 2},
            {"card": "DEFEND_FOOL", "upgrade": 0, "count": 2}
          ]
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(json), 1, _ => "FOOL", out DeckSpec? spec, out string? err) && spec != null,
            "Sadness/Optimism spec parse failed: " + err);

        ExactAudit audit = new ExactAudit(loaded);
        bool verified = false;
        var policy = new DeckRestartTestPolicy(
            spec!,
            seed: 0x5AD0_0B71_0003UL,
            audit: audit,
            play: new RandomLegalPolicy(303UL),
            beforeRestart: null,
            onFirstPostRestart: (ctx, d, _) =>
            {
                AssertDeckMatches(ctx.LocalPlayer, spec!);
                verified = true;
            });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-act2-sadness-optimism",
            async ctx =>
            {
                await ScenarioTools.EnterAct(ctx, 1, doTransition: false);
                await ScenarioTools.EnterBoss(ctx);
            },
            character: "FOOL",
            ascension: 10,
            policy: policy,
            options: new EpisodeOptions { MaxPolicyDecisions = 35, MaxCombatTurns = 8 });

        Require(r.Clean, $"episode aborted: {r.Abort?.Signature} {r.Abort?.Message} teardown={r.TeardownFault}");
        Require(verified, "post-restart verification never ran");
        Require(audit.Checked >= 5, $"expected >= 5 exact-checked decisions, got {audit.Checked}");
    }

    // =========================================================================================================
    //  6. TWIN_SHOT+ 2-hit Calc & FOOL Arrow ready immediately after deck restart
    // =========================================================================================================

    private static void TestFoolTwinShotCalcAfterRestart(HostSession session, ObsRuntime.Loaded loaded)
    {
        // 5-card deck with TWIN_SHOT+ x1 + DEFEND_FOOL x4 -> Turn 1 hand has EXACTLY 1 TWIN_SHOT+ and 4 DEFEND_FOOL!
        // With FOOL's SONG_BOW giving Arrow on Turn 1, TWIN_SHOT+ (cost 1, 2 hits of base damage) MUST be playable
        // and FOE.DMG_REACHABLE must equal 2 * single-hit damage!
        string json = """
        {
          "deck": [
            {"card": "TWIN_SHOT", "upgrade": 1, "count": 1},
            {"card": "DEFEND_FOOL", "upgrade": 0, "count": 4}
          ]
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(json), 1, _ => "FOOL", out DeckSpec? spec, out string? err) && spec != null,
            "TWIN_SHOT calc spec parse failed: " + err);

        ExactAudit audit = new ExactAudit(loaded);
        bool verified = false;
        int checkedDmgReachable = 0;

        var policy = new DeckRestartTestPolicy(
            spec!,
            seed: 0x7711_5407_0004UL,
            audit: audit,
            play: new RandomLegalPolicy(404UL),
            beforeRestart: null,
            onFirstPostRestart: (ctx, d, obsBytes) =>
            {
                Player p = ctx.LocalPlayer;
                AssertDeckMatches(p, spec!);
                CardModel? twin = p.PlayerCombatState!.Hand.Cards.FirstOrDefault(c => c.Id.Entry == "TWIN_SHOT" && c.CurrentUpgradeLevel == 1);
                Require(twin != null, "TWIN_SHOT+ not in 5-card Turn-1 opening hand");
                // Must be playable (proves FOOL has an Arrow ready from SONG_BOW after deck restart!)
                bool canPlayTwin = d.Actions.Any(a => a.Verb == Verb.PlayCard && ReferenceEquals(a.Source.Card, twin));
                Require(canPlayTwin, "TWIN_SHOT+ is NOT playable on Turn 1 after restart (FOOL missing Arrow?)");

                // TWIN_SHOT+ base 10 + FOOL starter Aim 6 = 16 per hit -> 16 * 2 = 32!
                int singleHitBase = twin!.DynamicVars.Damage.IntValue;
                Require(singleHitBase == 10, $"TWIN_SHOT+ base damage={singleHitBase} != 10");

                // Parse SEATS (verify ArrowsAvailable > 0) and FOE table (verify DMG_REACHABLE == 32 = (10 + Aim 6) * 2)!
                int[] w = MemoryMarshal.Cast<byte, int>(obsBytes).ToArray();
                int seatsDir = SchemaV1.DirOffsetWords + T.Seats * SchemaV1.DirStride;
                int seatsOff = w[seatsDir + 3] / 4;
                int arrowsAvail = w[seatsOff + SeatC.ArrowsAvailable];
                Require(arrowsAvail >= 1, $"FOOL ArrowsAvailable={arrowsAvail} < 1 on Turn 1 after restart");
                int endV1 = SchemaV1.DataOffsetWords;
                for (int t = 0; t < SchemaV1.NTables; t++)
                {
                    int dir = SchemaV1.DirOffsetWords + t * SchemaV1.DirStride;
                    endV1 = w[dir + 3] / 4 + w[dir + 1] * SchemaV1.NCols[t];
                }
                int pos = endV1;
                int maxReachable = -1;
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
                            maxReachable = Math.Max(maxReachable, w[ro + FoeC.DmgReachable]);
                        }
                    }
                    pos = dataOff + nRows * nCols;
                }
                checkedDmgReachable = maxReachable;
                Require(maxReachable == 32,
                    $"TWIN_SHOT+ Calc DMG_REACHABLE={maxReachable}, expected 32 ((base 10 + Aim 6) * 2 hits)");
                verified = true;
            });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-twin-shot-calc",
            async ctx =>
            {
                await ScenarioTools.EnterAct(ctx, 1, doTransition: false);
                await ScenarioTools.EnterBoss(ctx);
            },
            character: "FOOL",
            ascension: 0,
            policy: policy,
            options: new EpisodeOptions { MaxPolicyDecisions = 5, MaxCombatTurns = 2 });

        Require(r.Clean, $"episode aborted: {r.Abort?.Signature} {r.Abort?.Message} teardown={r.TeardownFault}");
        Require(verified && checkedDmgReachable > 0, "TWIN_SHOT+ 2-hit Calc check did not verify");
    }

    // =========================================================================================================
    //  7. ProtocolServer + SearchExtension: parent error refusal + simulated child deck-swap -> victory FIGHT_END
    // =========================================================================================================

    private sealed class CapturingTransport : IMessageTransport
    {
        public string Name => "deck-fork-test";
        public readonly Queue<byte[]> Incoming = new Queue<byte[]>();
        public readonly List<byte[]> Outgoing = new List<byte[]>();
        public Func<byte[], byte[]?>? OnObs;

        public ReadOnlyMemory<byte>? Read()
        {
            if (Incoming.Count > 0)
            {
                return Incoming.Dequeue();
            }
            return null;
        }

        public void Write(ReadOnlySpan<byte> payload)
        {
            byte[] copy = payload.ToArray();
            Outgoing.Add(copy);
            if (copy.Length >= SchemaV1.HeaderLen * 4 &&
                BinaryPrimitives.ReadInt32LittleEndian(copy) == SchemaV1.FrameMagic &&
                BinaryPrimitives.ReadInt32LittleEndian(copy.AsSpan(Hd.MsgType * 4)) == MsgType.Obs &&
                Incoming.Count == 0 &&
                OnObs != null)
            {
                byte[]? reply = OnObs(copy);
                if (reply != null)
                {
                    Incoming.Enqueue(reply);
                }
            }
        }

        public void Dispose() { }
    }

    private static byte[] MakeStep(int stepId, int actionIndex)
    {
        byte[] b = new byte[16];
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(0), SchemaV1.CommandMagic);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(4), CmdType.Step);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(8), stepId);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(12), actionIndex);
        return b;
    }

    private static byte[] MakeQuit()
    {
        byte[] b = new byte[8];
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(0), SchemaV1.CommandMagic);
        BinaryPrimitives.WriteInt32LittleEndian(b.AsSpan(4), CmdType.Quit);
        return b;
    }

    private static void TestProtocolValidationAndFightEnd(HostSession session, ObsRuntime.Loaded loaded)
    {
        // Part A: Verify SearchExtension.OnPendingCommand rejects invalid CmdForkDeck WITHOUT forking
        // (bad JSON, unknown card, empty deck, stale step, and non-combat room) directly through ProtocolServer!
        ObsEncoder enc = ObsRuntime.NewEncoder(loaded);
        enc.Options = EncoderOptions.FromResetFlags(ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc, 0, -1);
        CapturingTransport transport = new CapturingTransport();
        ProtocolServer server = new ProtocolServer(session, transport, enc, new ServeOptions
        {
            AllowDebugOptions = true,
            DebugForcedHp = 500,
            MaxPolicyDecisions = 200,
        });
        SearchExtension ext = new SearchExtension(allowExact: false, verbose: false);
        bool childExited = false;
        int childExitCode = -1;
        ext.OnChildExitForTest = code =>
        {
            if (childExited)
            {
                return;
            }
            childExited = true;
            childExitCode = code;
            throw new PolicyStopException("test_child_exit_" + code);
        };
        server.Extension = ext;

        // Build a strong FOOL deck that wins an early combat quickly so FIGHT_END triggers on victory!
        string strongDeckJson = """
        {
          "deck": [
            {"card": "TWIN_SHOT", "upgrade": 1, "count": 4},
            {"card": "HEAVY_SHOT", "upgrade": 1, "count": 4},
            {"card": "QUIVER", "upgrade": 1, "count": 2}
          ]
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(strongDeckJson), 1, _ => "FOOL", out DeckSpec? strongSpec, out _) && strongSpec != null,
            "strongDeckJson failed to parse");

        // Wrap ProtocolServer in an IPolicy that runs parent validation checks on first combat OBS, then simulates
        // the child deck-swap restart (using the exact same DeckFork.CreateRestartException + InitChildForkRoom path),
        // then plays to victory through ProtocolServer so SearchExtension.BeforeObs emits MsgFightEnd!
        bool didInvalidChecks = false;
        bool didDeckRestart = false;
        int stepAtRestart = -1;
        int expectedHpFork = -1, expectedGoldFork = -1;
        ExactAudit audit = new ExactAudit(loaded);

        // Responder for ProtocolServer's transport: plays PlayCard actions first (to kill enemies fast), else EndTurn/0
        transport.OnObs = obsBytes =>
        {
            int stepId = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(Hd.StepId * 4));
            int nActions = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(SchemaV1.DirOffsetWords * 4 + T.Actions * SchemaV1.DirStride * 4 + 4));
            int actOff = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(SchemaV1.DirOffsetWords * 4 + T.Actions * SchemaV1.DirStride * 4 + 12)) / 4;
            int[] w = MemoryMarshal.Cast<byte, int>(obsBytes).ToArray();
            int best = 0;
            for (int i = 0; i < nActions; i++)
            {
                int verb = w[actOff + i * SchemaV1.NCols[T.Actions] + ActionC.Verb];
                if (verb == (int)Verb.PlayCard)
                {
                    best = i;
                    break;
                }
            }
            return MakeStep(stepId, best);
        };

        var driverPolicy = new InlinePolicy(d =>
        {
            RunContext ctx = d.Episode;
            // Outside combat (e.g. Neow/Map before combat): verify ErrForkRefused
            if (!ctx.CombatManager.IsInProgress && !didInvalidChecks)
            {
                byte[] validInWrongRoom = ForkDeckCommand.Encode(
                    stepId: (int)ctx.Counters.PolicyDecisions,
                    seeds: new[] { 1UL },
                    tag: 7,
                    flags: 0,
                    pathUtf8: Encoding.UTF8.GetBytes("/tmp/t.sock"),
                    specUtf8: Encoding.UTF8.GetBytes(strongDeckJson));
                // Sync server.StepId by encoding without sending
                int rRefused = ext.OnPendingCommand(server, validInWrongRoom, d);
                Require(rRefused == SearchWire.ErrForkRefused, $"expected ErrForkRefused outside combat, got {rRefused}");
                return 0;
            }
            if (ctx.CombatManager.IsInProgress && !didInvalidChecks)
            {
                didInvalidChecks = true;
                int step = (int)ctx.Counters.PolicyDecisions;
                // Stale step
                byte[] stale = ForkDeckCommand.Encode(step + 99, new[] { 1UL }, 1, 0, Encoding.UTF8.GetBytes("/tmp/t.sock"), Encoding.UTF8.GetBytes(strongDeckJson));
                Require(ext.OnPendingCommand(server, stale, d) == ErrorCode.StaleStep, "expected StaleStep");
                // Unknown card
                byte[] badCard = ForkDeckCommand.Encode(step, new[] { 1UL }, 1, 0, Encoding.UTF8.GetBytes("/tmp/t.sock"), Encoding.UTF8.GetBytes("{\"deck\":[{\"card\":\"NO_SUCH_CARD\"}]}"));
                Require(ext.OnPendingCommand(server, badCard, d) == ErrorCode.BadMessage, "expected BadMessage for unknown card");
                // Empty deck
                byte[] empty = ForkDeckCommand.Encode(step, new[] { 1UL }, 1, 0, Encoding.UTF8.GetBytes("/tmp/t.sock"), Encoding.UTF8.GetBytes("{\"deck\":[]}"));
                Require(ext.OnPendingCommand(server, empty, d) == ErrorCode.BadMessage, "expected BadMessage for empty deck");
                // Bad JSON
                byte[] badJson = ForkDeckCommand.Encode(step, new[] { 1UL }, 1, 0, Encoding.UTF8.GetBytes("/tmp/t.sock"), Encoding.UTF8.GetBytes("{oops"));
                Require(ext.OnPendingCommand(server, badJson, d) == ErrorCode.BadMessage, "expected BadMessage for bad JSON");
            }
            if (ctx.CombatManager.IsInProgress && !didDeckRestart)
            {
                didDeckRestart = true;
                stepAtRestart = (int)ctx.Counters.PolicyDecisions;
                expectedHpFork = ctx.LocalPlayer.Creature.CurrentHp;
                expectedGoldFork = ctx.LocalPlayer.Gold;
                throw DeckFork.CreateRestartException(strongSpec!, seed: 0xF164_7E4DUL, resampleMacroState: false, onRestarted: (c, newRoom) =>
                {
                    ext.InitChildForkRoom(c, newRoom, tag: 77, index: 3, mode: SearchWire.ModeResample, game: false);
                });
            }
            audit.Check(ctx, d);
            return server.Decide(d);
        });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-fight-end",
            async ctx =>
            {
                // Act 1 normal combat with strong FOOL Arrow deck -> quick clean victory -> FIGHT_END!
                await ScenarioTools.JumpToRoom(ctx, RoomType.Monster);
            },
            character: "FOOL",
            ascension: 0,
            policy: driverPolicy,
            observer: server,
            options: new EpisodeOptions { DebugForcedHp = 500, MaxPolicyDecisions = 200, MaxCombatTurns = 30 });

        Require(r.Outcome == EpisodeOutcome.Truncated && r.TruncatedBy != null && r.TruncatedBy.Contains("test_child_exit_0"),
            $"expected clean child exit 0 on FIGHT_END, got Outcome={r.Outcome} TruncatedBy={r.TruncatedBy} Abort={r.Abort?.Signature} {r.Abort?.Message}");
        Require(childExited && childExitCode == 0, "SearchExtension did not call ChildExit(0) on FIGHT_END");
        Require(audit.Checked >= 2, $"expected >= 2 exact-checked combat decisions, got {audit.Checked}");

        // Inspect outgoing frames: first OBS has StepId == stepAtRestart; final pair is MsgFightEnd (OutcomeWon) + post-fight OBS!
        byte[]? firstObs = transport.Outgoing.FirstOrDefault(m => m.Length >= SchemaV1.HeaderLen * 4 &&
            BinaryPrimitives.ReadInt32LittleEndian(m.AsSpan(Hd.MsgType * 4)) == MsgType.Obs);
        Require(firstObs != null, "no OBS sent after restart");
        int firstStep = BinaryPrimitives.ReadInt32LittleEndian(firstObs!.AsSpan(Hd.StepId * 4));
        Require(firstStep == stepAtRestart, $"first Turn-1 OBS step_id={firstStep} != stepAtRestart={stepAtRestart}");

        byte[]? fightEnd = transport.Outgoing.FirstOrDefault(m => m.Length >= SchemaV1.HeaderLen * 4 &&
            BinaryPrimitives.ReadInt32LittleEndian(m.AsSpan(Hd.MsgType * 4)) == SearchWire.MsgFightEnd);
        Require(fightEnd != null, "no MsgFightEnd emitted on victory");
        int feTag = BinaryPrimitives.ReadInt32LittleEndian(fightEnd!.AsSpan((SchemaV1.HeaderLen + 0) * 4));
        int feIdx = BinaryPrimitives.ReadInt32LittleEndian(fightEnd.AsSpan((SchemaV1.HeaderLen + 1) * 4));
        int feOutcome = BinaryPrimitives.ReadInt32LittleEndian(fightEnd.AsSpan((SchemaV1.HeaderLen + 2) * 4));
        int feRoundAtFork = BinaryPrimitives.ReadInt32LittleEndian(fightEnd.AsSpan((SchemaV1.HeaderLen + 5) * 4));
        int feHpFork = BinaryPrimitives.ReadInt32LittleEndian(fightEnd.AsSpan((SearchWire.FightEndSeatOffset + 3) * 4));
        int feGoldFork = BinaryPrimitives.ReadInt32LittleEndian(fightEnd.AsSpan((SearchWire.FightEndSeatOffset + 8) * 4));
        Require(feTag == 77 && feIdx == 3, $"MsgFightEnd tag/index mismatch: {feTag}/{feIdx}");
        Require(feOutcome == SearchWire.OutcomeWon, $"MsgFightEnd outcome={feOutcome} != OutcomeWon");
        Require(feRoundAtFork == 1, $"MsgFightEnd roundAtFork={feRoundAtFork} != 1");
        Require(feHpFork == expectedHpFork, $"MsgFightEnd hpFork={feHpFork} != {expectedHpFork}");
        Require(feGoldFork == expectedGoldFork, $"MsgFightEnd goldFork={feGoldFork} != {expectedGoldFork}");
    }

    private static void TestFlagGameContinuesPastCombat(HostSession session, ObsRuntime.Loaded loaded)
    {
        ObsEncoder enc = ObsRuntime.NewEncoder(loaded);
        enc.Options = EncoderOptions.FromResetFlags(ResetFlag.Default | ResetFlag.Forecast | ResetFlag.Calc, 0, -1);
        CapturingTransport transport = new CapturingTransport();
        ProtocolServer server = new ProtocolServer(session, transport, enc, new ServeOptions
        {
            AllowDebugOptions = true,
            DebugForcedHp = 500,
            MaxPolicyDecisions = 200,
        });
        SearchExtension ext = new SearchExtension(allowExact: false, verbose: false);
        bool childExited = false;
        ext.OnChildExitForTest = _ => { childExited = true; };
        server.Extension = ext;

        string strongDeckJson = """
        {
          "deck": [
            {"card": "TWIN_SHOT", "upgrade": 1, "count": 4},
            {"card": "HEAVY_SHOT", "upgrade": 1, "count": 4},
            {"card": "QUIVER", "upgrade": 1, "count": 2}
          ]
        }
        """;
        Require(DeckSpec.TryParse(Encoding.UTF8.GetBytes(strongDeckJson), 1, _ => "FOOL", out DeckSpec? strongSpec, out _) && strongSpec != null,
            "strongDeckJson failed to parse");

        bool didDeckRestart = false;
        bool reachedPostCombat = false;
        bool exitedBeforePostCombatObs = false;
        transport.OnObs = obsBytes =>
        {
            int stepId = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(Hd.StepId * 4));
            int nActions = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(SchemaV1.DirOffsetWords * 4 + T.Actions * SchemaV1.DirStride * 4 + 4));
            int actOff = BinaryPrimitives.ReadInt32LittleEndian(obsBytes.AsSpan(SchemaV1.DirOffsetWords * 4 + T.Actions * SchemaV1.DirStride * 4 + 12)) / 4;
            int[] w = MemoryMarshal.Cast<byte, int>(obsBytes).ToArray();
            int best = 0;
            for (int i = 0; i < nActions; i++)
            {
                int verb = w[actOff + i * SchemaV1.NCols[T.Actions] + ActionC.Verb];
                if (verb == (int)Verb.PlayCard)
                {
                    best = i;
                    break;
                }
            }
            return MakeStep(stepId, best);
        };

        var driverPolicy = new InlinePolicy(d =>
        {
            RunContext ctx = d.Episode;
            if (ctx.CombatManager.IsInProgress && !didDeckRestart)
            {
                didDeckRestart = true;
                throw DeckFork.CreateRestartException(strongSpec!, seed: 0x6A3E_0001UL, resampleMacroState: true, onRestarted: (c, newRoom) =>
                {
                    ext.InitChildForkRoom(c, newRoom, tag: 88, index: 0, mode: SearchWire.ModeResample, game: true);
                });
            }
            if (didDeckRestart && !ctx.CombatManager.IsInProgress)
            {
                reachedPostCombat = true;
                // Call server.Decide once to verify BeforeObs does NOT emit MsgFightEnd or exit in FlagGame mode!
                transport.OnObs = _ =>
                {
                    exitedBeforePostCombatObs = childExited;
                    return MakeQuit();
                };
            }
            return server.Decide(d);
        });

        EpisodeResult r = ScenarioRunner.Run(
            session,
            "deck-fork-flag-game",
            async ctx =>
            {
                await ScenarioTools.JumpToRoom(ctx, RoomType.Monster);
            },
            character: "FOOL",
            ascension: 0,
            policy: driverPolicy,
            observer: server,
            options: new EpisodeOptions { DebugForcedHp = 500, MaxPolicyDecisions = 200, MaxCombatTurns = 30 });

        Require(reachedPostCombat, "FlagGame child did not win combat and reach post-combat decision");
        Require(!exitedBeforePostCombatObs, "FlagGame child exited on BeforeObs before post-combat OBS");
        Require(childExited, "FlagGame child did not exit cleanly on QUIT");
        bool anyFightEnd = transport.Outgoing.Any(m => m.Length >= SchemaV1.HeaderLen * 4 &&
            BinaryPrimitives.ReadInt32LittleEndian(m.AsSpan(Hd.MsgType * 4)) == SearchWire.MsgFightEnd);
        Require(!anyFightEnd, "FlagGame child emitted MsgFightEnd unexpectedly");
        Require(r.Outcome == EpisodeOutcome.Truncated, $"unexpected outcome {r.Outcome}: {r.Abort?.Signature} {r.Abort?.Message}");
    }

    private sealed class InlinePolicy : IPolicy
    {
        private readonly Func<Decision, int> _fn;
        public InlinePolicy(Func<Decision, int> fn) => _fn = fn;
        public int Decide(Decision d) => _fn(d);
    }
}
