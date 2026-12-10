using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Threading.Tasks;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Entities.Relics;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves.Runs;
using SpireHost.Driver;
using SpireHost.Obs.Schema;

namespace SpireHost.Search;

/// <summary>
/// A parsed FORK_DECK command (SearchWire.CmdForkDeck = 5):
///   Word 0 (off 0):  SchemaV1.CommandMagic (0x53545343)
///   Word 1 (off 4):  5 (SearchWire.CmdForkDeck)
///   Word 2 (off 8):  step_id
///   Word 3 (off 12): n (1..SearchWire.MaxChildren)
///   Word 4 (off 16): tag
///   Word 5 (off 20): flags (FlagGame=1, FlagDieWithParent=2)
///   Word 6 (off 24): path_bytes (1..107, UTF-8 AF_UNIX path, no NUL bytes)
///   Word 7 (off 28): spec_bytes (2..65536, UTF-8 JSON bytes)
///   [32 .. 32 + 8*n):                                n little-endian uint64 seeds
///   [32 + 8*n .. + align4(path_bytes)):              path bytes (zero-padded to 4-byte boundary)
///   [32 + 8*n + align4(path_bytes) .. + align4(spec_bytes)): spec_json UTF-8 bytes (zero-padded to 4-byte boundary)
/// </summary>
public sealed class ForkDeckCommand
{
    public const int MinSpecBytes = 2;
    public const int MaxSpecBytes = 65536;

    public int StepId, N, Tag, Flags;
    public ulong[] Seeds = Array.Empty<ulong>();
    public byte[] Path = Array.Empty<byte>();
    public byte[] SpecUtf8 = Array.Empty<byte>();

    private static int Word(ReadOnlySpan<byte> p, int w) => BinaryPrimitives.ReadInt32LittleEndian(p.Slice(w * 4));

    private static int Align4(int len) => 4 * ((len + 3) / 4);

    /// <summary>null = not a FORK_DECK; otherwise the command, or <paramref name="error"/> set when malformed.</summary>
    public static ForkDeckCommand? Parse(ReadOnlySpan<byte> p, out string? error)
    {
        error = null;
        if (p.Length < 8 || Word(p, 0) != SchemaV1.CommandMagic || Word(p, 1) != SearchWire.CmdForkDeck)
        {
            return null;
        }
        ForkDeckCommand c = new ForkDeckCommand();
        if (p.Length < 32)
        {
            error = "FORK_DECK of " + p.Length + " bytes";
            return c;
        }
        c.StepId = Word(p, 2);
        c.N = Word(p, 3);
        c.Tag = Word(p, 4);
        c.Flags = Word(p, 5);
        int pathBytes = Word(p, 6);
        int specBytes = Word(p, 7);
        if (c.N < 1 || c.N > SearchWire.MaxChildren)
        {
            error = "FORK_DECK n=" + c.N;
            return c;
        }
        if ((c.Flags & ~SearchWire.KnownFlags) != 0)
        {
            error = "FORK_DECK flags=" + c.Flags;
            return c;
        }
        if (pathBytes < 1 || pathBytes > 107)
        {
            error = "FORK_DECK path_bytes=" + pathBytes;
            return c;
        }
        if (specBytes < MinSpecBytes || specBytes > MaxSpecBytes)
        {
            error = "FORK_DECK spec_bytes=" + specBytes;
            return c;
        }
        int pathOffset = 32 + 8 * c.N;
        int pathPadded = Align4(pathBytes);
        int specOffset = pathOffset + pathPadded;
        int specPadded = Align4(specBytes);
        int expect = specOffset + specPadded;
        if (p.Length != expect)
        {
            error = "FORK_DECK of " + p.Length + " bytes, expected " + expect;
            return c;
        }
        c.Seeds = new ulong[c.N];
        for (int i = 0; i < c.N; i++)
        {
            c.Seeds[i] = BinaryPrimitives.ReadUInt64LittleEndian(p.Slice(32 + 8 * i));
        }
        c.Path = p.Slice(pathOffset, pathBytes).ToArray();
        if (Array.IndexOf(c.Path, (byte)0) >= 0)
        {
            error = "FORK_DECK socket path contains a NUL byte";
            return c;
        }
        c.SpecUtf8 = p.Slice(specOffset, specBytes).ToArray();
        return c;
    }

    /// <summary>Encodes a FORK_DECK command matching the exact wire layout (used by tests).</summary>
    public static byte[] Encode(int stepId, ulong[] seeds, int tag, int flags, byte[] pathUtf8, byte[] specUtf8)
    {
        int n = seeds.Length;
        int pathOffset = 32 + 8 * n;
        int pathPadded = Align4(pathUtf8.Length);
        int specOffset = pathOffset + pathPadded;
        int specPadded = Align4(specUtf8.Length);
        byte[] buf = new byte[specOffset + specPadded];
        Span<byte> s = buf;
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(0), SchemaV1.CommandMagic);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(4), SearchWire.CmdForkDeck);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(8), stepId);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(12), n);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(16), tag);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(20), flags);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(24), pathUtf8.Length);
        BinaryPrimitives.WriteInt32LittleEndian(s.Slice(28), specUtf8.Length);
        for (int i = 0; i < n; i++)
        {
            BinaryPrimitives.WriteUInt64LittleEndian(s.Slice(32 + 8 * i), seeds[i]);
        }
        pathUtf8.CopyTo(s.Slice(pathOffset));
        specUtf8.CopyTo(s.Slice(specOffset));
        return buf;
    }
}

public readonly struct DeckEntry
{
    public readonly CardModel Canonical;
    public readonly int Upgrade;
    public readonly int Count;

    public DeckEntry(CardModel canonical, int upgrade, int count)
    {
        Canonical = canonical;
        Upgrade = upgrade;
        Count = count;
    }
}

/// <summary>Validated and card-resolved deck replacement spec (parsed in the parent BEFORE forking).</summary>
public sealed class DeckSpec
{
    public const int MaxTotalCards = 500;
    public const int MaxUpgradeLevel = 100;

    public int Seat { get; }
    public IReadOnlyList<DeckEntry> Entries { get; }
    public int TotalCards { get; }

    public DeckSpec(int seat, List<DeckEntry> entries, int totalCards)
    {
        Seat = seat;
        Entries = entries;
        TotalCards = totalCards;
    }

    private static Dictionary<string, CardModel>? s_cardsByEntry;

    public static Dictionary<string, CardModel> CardsByEntry()
    {
        if (s_cardsByEntry != null)
        {
            return s_cardsByEntry;
        }
        Dictionary<string, CardModel> map = new Dictionary<string, CardModel>(StringComparer.OrdinalIgnoreCase);
        foreach (CardModel card in ModelDb.AllCards)
        {
            map.TryAdd(card.Id.Entry, card);
        }
        s_cardsByEntry = map;
        return map;
    }

    public static bool TryResolveCard(string rawName, string charEntry, out CardModel? canonical)
    {
        canonical = null;
        if (string.IsNullOrWhiteSpace(rawName))
        {
            return false;
        }
        string trimmed = rawName.Trim();
        string key;
        if (trimmed.Equals("STRIKE", StringComparison.OrdinalIgnoreCase))
        {
            key = "STRIKE_" + charEntry;
        }
        else if (trimmed.Equals("DEFEND", StringComparison.OrdinalIgnoreCase))
        {
            key = "DEFEND_" + charEntry;
        }
        else
        {
            key = trimmed;
        }
        return CardsByEntry().TryGetValue(key, out canonical);
    }

    public static bool TryParse(ReadOnlySpan<byte> specUtf8, RunContext ctx, out DeckSpec? spec, out string? error)
    {
        return TryParse(specUtf8, ctx.SeatCount, s => ctx.Run.Players[s].Character.Id.Entry, out spec, out error);
    }

    public static bool TryParse(
        ReadOnlySpan<byte> specUtf8,
        int seatCount,
        Func<int, string> charEntryOfSeat,
        out DeckSpec? spec,
        out string? error)
    {
        spec = null;
        error = null;
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(specUtf8.ToArray());
        }
        catch (JsonException e)
        {
            error = "FORK_DECK invalid JSON: " + e.Message;
            return false;
        }
        using (doc)
        {
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
            {
                error = "FORK_DECK spec root must be a JSON object";
                return false;
            }
            int seat = 0;
            if (root.TryGetProperty("seat", out JsonElement seatEl) && seatEl.ValueKind != JsonValueKind.Null)
            {
                if (seatEl.ValueKind != JsonValueKind.Number || !seatEl.TryGetInt32(out seat))
                {
                    error = "FORK_DECK seat must be an integer";
                    return false;
                }
                if (seat < 0 || seat >= seatCount)
                {
                    error = "FORK_DECK seat=" + seat + " out of range (seats=" + seatCount + ")";
                    return false;
                }
            }
            if (!root.TryGetProperty("deck", out JsonElement deckEl) || deckEl.ValueKind != JsonValueKind.Array)
            {
                error = "FORK_DECK missing or non-array 'deck'";
                return false;
            }
            string charEntry = charEntryOfSeat(seat);
            List<DeckEntry> entries = new List<DeckEntry>(deckEl.GetArrayLength());
            int totalCards = 0;
            int idx = 0;
            foreach (JsonElement item in deckEl.EnumerateArray())
            {
                if (item.ValueKind != JsonValueKind.Object)
                {
                    error = "FORK_DECK deck[" + idx + "] must be an object";
                    return false;
                }
                if (!item.TryGetProperty("card", out JsonElement cardEl) || cardEl.ValueKind != JsonValueKind.String)
                {
                    error = "FORK_DECK deck[" + idx + "] missing string 'card'";
                    return false;
                }
                string? rawCard = cardEl.GetString();
                if (string.IsNullOrWhiteSpace(rawCard))
                {
                    error = "FORK_DECK deck[" + idx + "] empty 'card'";
                    return false;
                }
                int upgrade = 0;
                if (item.TryGetProperty("upgrade", out JsonElement upgEl) && upgEl.ValueKind != JsonValueKind.Null)
                {
                    if (upgEl.ValueKind != JsonValueKind.Number || !upgEl.TryGetInt32(out upgrade) || upgrade < 0 || upgrade > MaxUpgradeLevel)
                    {
                        error = "FORK_DECK deck[" + idx + "] invalid 'upgrade'";
                        return false;
                    }
                }
                int count = 1;
                if (item.TryGetProperty("count", out JsonElement cntEl) && cntEl.ValueKind != JsonValueKind.Null)
                {
                    if (cntEl.ValueKind != JsonValueKind.Number || !cntEl.TryGetInt32(out count) || count < 1)
                    {
                        error = "FORK_DECK deck[" + idx + "] invalid 'count'";
                        return false;
                    }
                }
                if (!TryResolveCard(rawCard, charEntry, out CardModel? canonical) || canonical == null)
                {
                    error = "FORK_DECK unknown card '" + rawCard + "' (character " + charEntry + ")";
                    return false;
                }
                totalCards += count;
                if (totalCards > MaxTotalCards)
                {
                    error = "FORK_DECK deck size exceeds " + MaxTotalCards;
                    return false;
                }
                entries.Add(new DeckEntry(canonical, upgrade, count));
                idx++;
            }
            if (totalCards == 0)
            {
                error = "FORK_DECK deck is empty";
                return false;
            }
            spec = new DeckSpec(seat, entries, totalCards);
            return true;
        }
    }
}

/// <summary>
/// Clean in-place combat restart with a swapped deck and fresh child RNG seed (for SearchWire.CmdForkDeck).
/// Preserves exact HP, MaxHp, Gold, Potions, Relics (resetting combat-only state without double-healing or
/// double-counting), Act, TotalFloor, BossesWon, SecondBoss, and Encounter while firing all genuine combat-start
/// hooks on the new deck.
/// </summary>
public static class DeckFork
{
    private sealed class RelicSnap
    {
        public SerializableRelic Ser = null!;
        public int StackCount;
        public bool IsMelted;
        public int? HappyFlowerTurnsSeen;
        public int? HappyFlowerThresh;
        public int? TeaCombatsLeft;
    }

    private sealed class PlayerSnap
    {
        public int Hp;
        public int MaxHp;
        public int Gold;
        public int MaxPotions;
        public List<SerializablePotion> Potions = new List<SerializablePotion>();
        public List<RelicSnap> Relics = new List<RelicSnap>();
    }

    /// <summary>
    /// Creates a <see cref="RestartCombatException"/> that unwinds to <see cref="RunDriver"/>, cleanly restarts the
    /// active combat with <paramref name="spec"/> and <paramref name="seed"/>, settles Turn 1, restores persistent
    /// room-entry stats (preventing double-heals/gold/potions/tea-charges), and invokes <paramref name="onRestarted"/>.
    /// </summary>
    public static RestartCombatException CreateRestartException(
        DeckSpec spec,
        ulong seed,
        bool resampleMacroState,
        Action<RunContext, CombatRoom>? onRestarted = null)
    {
        List<PlayerSnap> playerSnaps = new List<PlayerSnap>();
        CombatRoom? newRoom = null;
        int savedNextRoomId = 0;

        async Task RestartAsync(RunContext ctx)
        {
            RunState run = ctx.Run;
            if (run.CurrentRoom is not CombatRoom oldRoom)
            {
                throw new InvalidOperationException("DeckFork requires an active CombatRoom.");
            }
            int oldRoundNumber = Math.Max(1, oldRoom.CombatState.RoundNumber);
            int? savedRoomId = oldRoom.Id;
            savedNextRoomId = run.NextRoomId;
            EncounterModel canonicalEncounter = oldRoom.Encounter.CanonicalInstance;
            float savedGoldProportion = oldRoom.GoldProportion;
            bool savedShouldResume = oldRoom.ShouldResumeParentEventAfterCombat;
            ModelId? savedParentEventId = oldRoom.ParentEventId;
            List<(Player player, List<Reward> rewards)> savedExtraRewards = new List<(Player, List<Reward>)>();
            foreach (KeyValuePair<Player, List<Reward>> kv in oldRoom.ExtraRewards)
            {
                savedExtraRewards.Add((kv.Key, kv.Value.ToList()));
            }

            // 1. Snapshot persistent player state before tearing down the active combat.
            playerSnaps.Clear();
            foreach (Player p in run.Players)
            {
                PlayerSnap snap = new PlayerSnap
                {
                    Hp = p.Creature.CurrentHp,
                    MaxHp = p.Creature.MaxHp,
                    Gold = p.Gold,
                    MaxPotions = p.MaxPotionCount,
                    Potions = p.Potions.Select(pot => pot.ToSerializable(p.GetPotionSlotIndex(pot))).ToList(),
                };
                foreach (RelicModel r in p.Relics)
                {
                    RelicSnap rs = new RelicSnap
                    {
                        Ser = r.ToSerializable(),
                        StackCount = r.StackCount,
                        IsMelted = r.IsMelted,
                    };
                    if (r is HappyFlower hf)
                    {
                        rs.HappyFlowerTurnsSeen = hf.TurnsSeen;
                        rs.HappyFlowerThresh = hf.DynamicVars["Turns"].IntValue;
                    }
                    else if (r is FakeHappyFlower fhf)
                    {
                        rs.HappyFlowerTurnsSeen = fhf.TurnsSeen;
                        rs.HappyFlowerThresh = fhf.DynamicVars["Turns"].IntValue;
                    }
                    if (r is EmberTea et)
                    {
                        rs.TeaCombatsLeft = et.CombatsLeft;
                    }
                    else if (r is BoneTea bt)
                    {
                        rs.TeaCombatsLeft = bt.CombatsLeft;
                    }
                    else if (r is TeaOfDiscourtesy td)
                    {
                        rs.TeaCombatsLeft = td.CombatsLeft;
                    }
                    snap.Relics.Add(rs);
                }
                playerSnaps.Add(snap);
            }

            // 2. Cleanly tear down the active combat and wait for the cancelled turn loop & timers to finish.
            run.PopCurrentRoom();
            await oldRoom.Exit(run); // calls CombatManager.Instance.Reset(graceful: true)
            foreach (Player p in run.Players)
            {
                if (p.PlayerCombatState != null)
                {
                    foreach (CardModel c in p.PlayerCombatState.AllCards.ToList())
                    {
                        if (run.ContainsCard(c) && !p.Deck.Cards.Contains(c))
                        {
                            run.RemoveCard(c);
                        }
                    }
                }
                p.AfterCombatEnd();
            }
            ctx.CombatManager.PlayerActionsDisabled = false;

            await ctx.Quiescence();
            if (ctx.CombatManager._turnLoopTask != null && !ctx.CombatManager._turnLoopTask.IsCompleted)
            {
                // Safety valve if an abandoned mid-StartTurn prompt left the old turn loop parked.
                ctx.CombatManager._turnLoopTask = null;
            }

            // 3. Replace Player.Deck cleanly without triggering AfterCardRemovedFromDeck / AfterCardAddedToDeck.
            Player target = run.Players[spec.Seat];
            List<CardModel> oldDeck = target.Deck.Cards.ToList();
            target.Deck.Clear(silent: true);
            foreach (CardModel oldCard in oldDeck)
            {
                run.RemoveCard(oldCard);
            }
            int floorAdded = Math.Max(1, run.TotalFloor);
            foreach (DeckEntry entry in spec.Entries)
            {
                for (int k = 0; k < entry.Count; k++)
                {
                    CardModel card = run.CreateCard(entry.Canonical, target);
                    card.FloorAddedToDeck = floorAdded;
                    for (int u = 0; u < entry.Upgrade && card.IsUpgradable; u++)
                    {
                        card.UpgradeInternal();
                        card.FinalizeUpgradeInternal();
                    }
                    target.Deck.AddInternal(card, -1, silent: true);
                }
            }

            // 4. Rebuild every relic from its serialized state to zero combat-only private fields cleanly.
            for (int s = 0; s < run.Players.Count; s++)
            {
                Player p = run.Players[s];
                foreach (RelicModel oldRelic in p.Relics.ToList())
                {
                    p.RemoveRelicInternal(oldRelic, silent: true);
                }
                foreach (RelicSnap rs in playerSnaps[s].Relics)
                {
                    RelicModel fresh = RelicModel.FromSerializable(rs.Ser);
                    if (rs.StackCount != fresh.StackCount)
                    {
                        fresh.StackCount = rs.StackCount;
                    }
                    if (rs.IsMelted)
                    {
                        fresh.IsMelted = true;
                        fresh.Status = RelicStatus.Disabled;
                    }
                    if (rs.HappyFlowerTurnsSeen.HasValue && rs.HappyFlowerThresh.HasValue && rs.HappyFlowerThresh.Value > 0)
                    {
                        int thresh = rs.HappyFlowerThresh.Value;
                        int rolledBack = ((rs.HappyFlowerTurnsSeen.Value - oldRoundNumber) % thresh + thresh) % thresh;
                        if (fresh is HappyFlower hf)
                        {
                            hf.TurnsSeen = rolledBack;
                        }
                        else if (fresh is FakeHappyFlower fhf)
                        {
                            fhf.TurnsSeen = rolledBack;
                        }
                    }
                    p.AddRelicInternal(fresh, -1, silent: true);
                }
            }

            // 5. Re-seed run, player, and (if FlagGame) macro RNGs cleanly from the child seed.
            Resampler.ReseedForDeckRestart(ctx, seed, resampleMacroState);

            // 6. Enter a fresh CombatRoom for the exact same Encounter without incrementing floor/history/room counters.
            run.CurrentMapPointHistoryEntry?.Rooms.LastOrDefault()?.MonsterIds.Clear();
            if (savedRoomId.HasValue)
            {
                run.NextRoomId = savedRoomId.Value;
            }
            EncounterModel freshEncounter = canonicalEncounter.ToMutable();
            newRoom = new CombatRoom(freshEncounter, run)
            {
                ShouldResumeParentEventAfterCombat = savedShouldResume,
                ParentEventId = savedParentEventId,
            };
            newRoom.GoldProportion = savedGoldProportion;
            foreach ((Player rp, List<Reward> rewards) in savedExtraRewards)
            {
                foreach (Reward rw in rewards)
                {
                    newRoom.AddExtraReward(rp, rw);
                }
            }
            ctx.RunManager.ActionExecutor.Pause();
            run.PushRoom(newRoom);
            await Hook.BeforeRoomEntered(run, newRoom);
            await newRoom.Enter(run, isRestoringRoomStackBase: false);
            run.NextRoomId = savedNextRoomId;
            ctx.RunManager.RunLocationTargetedBuffer.OnLocationChanged(run.RunLocation);
        }

        async Task AfterSettledAsync(RunContext ctx)
        {
            RunState run = ctx.Run;
            for (int s = 0; s < run.Players.Count; s++)
            {
                Player p = run.Players[s];
                PlayerSnap snap = playerSnaps[s];
                bool hpChanged = p.Creature.MaxHp != snap.MaxHp || p.Creature.CurrentHp != snap.Hp;
                if (p.Creature.MaxHp != snap.MaxHp)
                {
                    p.Creature.SetMaxHpInternal(snap.MaxHp);
                }
                if (p.Creature.CurrentHp != snap.Hp)
                {
                    p.Creature.SetCurrentHpInternal(snap.Hp);
                }
                if (hpChanged)
                {
                    if (p.GetRelic<RedSkull>() is RedSkull rs)
                    {
                        await rs.AfterCurrentHpChanged(p.Creature, 0m);
                    }
                    if (p.GetRelic<MeatOnTheBone>() is MeatOnTheBone motb)
                    {
                        await motb.BeforeCombatStart();
                    }
                }
                if (p.Gold != snap.Gold)
                {
                    p.Gold = snap.Gold;
                }
                if (!PotionsMatch(p, snap.MaxPotions, snap.Potions))
                {
                    foreach (PotionModel cur in p.Potions.ToList())
                    {
                        p.DiscardPotionInternal(cur, silent: true);
                    }
                    if (p.MaxPotionCount != snap.MaxPotions)
                    {
                        p.SetMaxPotionCountInternal(snap.MaxPotions);
                    }
                    foreach (SerializablePotion sp in snap.Potions)
                    {
                        p.AddPotionInternal(PotionModel.FromSerializable(sp), sp.SlotIndex, silent: true);
                    }
                }
                for (int ri = 0; ri < snap.Relics.Count && ri < p.Relics.Count; ri++)
                {
                    int? savedLeft = snap.Relics[ri].TeaCombatsLeft;
                    if (!savedLeft.HasValue)
                    {
                        continue;
                    }
                    RelicModel r = p.Relics[ri];
                    if (r is EmberTea et && et.CombatsLeft != savedLeft.Value)
                    {
                        et.CombatsLeft = savedLeft.Value;
                    }
                    else if (r is BoneTea bt && bt.CombatsLeft != savedLeft.Value)
                    {
                        bt.CombatsLeft = savedLeft.Value;
                    }
                    else if (r is TeaOfDiscourtesy td && td.CombatsLeft != savedLeft.Value)
                    {
                        td.CombatsLeft = savedLeft.Value;
                    }
                }
            }
            onRestarted?.Invoke(ctx, newRoom!);
        }

        return new RestartCombatException(RestartAsync, AfterSettledAsync);
    }

    private static bool PotionsMatch(Player p, int expectedMax, List<SerializablePotion> expected)
    {
        if (p.MaxPotionCount != expectedMax)
        {
            return false;
        }
        int curCount = p.Potions.Count();
        if (curCount != expected.Count)
        {
            return false;
        }
        foreach (SerializablePotion sp in expected)
        {
            if (sp.SlotIndex < 0 || sp.SlotIndex >= p.MaxPotionCount)
            {
                return false;
            }
            PotionModel? actual = p.GetPotionAtSlotIndex(sp.SlotIndex);
            if (actual == null || actual.Id != sp.Id)
            {
                return false;
            }
        }
        return true;
    }
}
