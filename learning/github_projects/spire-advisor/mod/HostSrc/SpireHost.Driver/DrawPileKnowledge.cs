using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;

namespace SpireHost.Driver;

/// <summary>One publicly tracked card slot in a player's draw pile.</summary>
public readonly struct KnownDrawSlot
{
    public readonly CardModel Card;
    public readonly ulong PublicClassHash;

    public KnownDrawSlot(CardModel card, ulong publicClassHash)
    {
        Card = card;
        PublicClassHash = publicClassHash;
    }
}

/// <summary>
/// Per-player public knowledge of a combat draw pile (GitHub Issue #2).
///
/// The draw pile of length N is partitioned into five contiguous slices matching exact pile order [0 .. N-1]:
///   [ Top (0..T-1) | TopUnordered (T..T+TU-1) | Unknown (T+TU..N-B-BU-1) | BottomUnordered (N-B-BU..N-B-1) | Bottom (N-B..N-1) ]
///
/// - Top: exact known prefix from index 0 (next draw) downward.
/// - TopUnordered: publicly known set occupying [T .. T+TU-1] whose relative order came from hidden state
///   (e.g., Turn-1 Innate overflow > 10, >=2 PerfectFit cards from unknown DrawPile, or KiChant restoring >=2 unknown cards).
///   Collapses automatically into Top when TU == 1.
/// - BottomUnordered: publicly known set occupying [N-B-BU .. N-B-1] in hidden relative order (e.g., >=2 Imbued on Turn 1).
///   Collapses automatically into Bottom when BU == 1.
/// - Bottom: exact known suffix in top-to-bottom order (Bottom[j] == index N - B + j; Bottom[^1] == very bottom N - 1).
///
/// Fair-play guarantee: every update depends strictly on publicly observable game events and public card properties,
/// never on hidden draw-pile order, hidden RNG, or hidden instance identity among identical copies.
/// </summary>
public sealed class PlayerDrawKnowledge
{
    public readonly List<KnownDrawSlot> Top = new List<KnownDrawSlot>(8);
    public readonly List<KnownDrawSlot> TopUnordered = new List<KnownDrawSlot>(4);
    public readonly List<KnownDrawSlot> BottomUnordered = new List<KnownDrawSlot>(4);
    public readonly List<KnownDrawSlot> Bottom = new List<KnownDrawSlot>(4);

    // Shuffle coordination (synchronous ModifyShuffleOrder -> CardPileCmd.Add rebuild)
    internal List<CardModel>? PendingShuffleList;
    internal List<KnownDrawSlot>? PendingShuffleTop;
    internal List<KnownDrawSlot>? PendingShuffleTopUnordered;
    internal bool PreShuffleAllExactTop;

    // Lightweight diagnostic cause counters (informational / measurement only; never read by encoder)
    public int TopEvents;
    public int BottomEvents;
    public int PerfectFitShuffleEvents;
    public int ShuffleClears;
    public int RandomInsertClears;
    public int AmbiguousTruncations;

    public bool HasAnyConstraint => Top.Count > 0 || TopUnordered.Count > 0 || BottomUnordered.Count > 0 || Bottom.Count > 0;

    public bool HasExactPositions => Top.Count > 0 || Bottom.Count > 0;

    public void ClearAll()
    {
        Top.Clear();
        TopUnordered.Clear();
        BottomUnordered.Clear();
        Bottom.Clear();
    }

    public void ClearPendingShuffle()
    {
        PendingShuffleList = null;
        PendingShuffleTop = null;
        PendingShuffleTopUnordered = null;
    }

    public void OnInitialShuffle()
    {
        ClearAll();
        ClearPendingShuffle();
        PreShuffleAllExactTop = false;
    }

    public void NormalizeUnordered()
    {
        if (TopUnordered.Count == 1)
        {
            Top.Add(TopUnordered[0]);
            TopUnordered.Clear();
        }
        if (BottomUnordered.Count == 1)
        {
            Bottom.Insert(0, BottomUnordered[0]);
            BottomUnordered.Clear();
        }
    }

    public void OnAddTop(CardModel card)
    {
        RemoveReferenceOnly(card);
        Top.Insert(0, new KnownDrawSlot(card, DrawPileKnowledge.ComputePublicClassHash(card)));
        TopEvents++;
    }

    public void OnAddBottom(CardModel card)
    {
        RemoveReferenceOnly(card);
        Bottom.Add(new KnownDrawSlot(card, DrawPileKnowledge.ComputePublicClassHash(card)));
        BottomEvents++;
    }

    public void OnAddRandom()
    {
        if (HasAnyConstraint)
        {
            RandomInsertClears++;
        }
        ClearAll();
    }

    /// <summary>
    /// Turn-1 Innate (CardPile.MoveToTopInternal): CombatManager.SetupPlayerTurn iterates hidden initial-shuffle
    /// order. A single Innate card collapses to exact Top[0]; >=2 stay in TopUnordered so hidden order is never leaked.
    /// </summary>
    public void OnMoveToTop(CardModel card)
    {
        RemoveReferenceOnly(card);
        if (Top.Count > 0)
        {
            TopUnordered.AddRange(Top);
            Top.Clear();
        }
        TopUnordered.Add(new KnownDrawSlot(card, DrawPileKnowledge.ComputePublicClassHash(card)));
        NormalizeUnordered();
    }

    /// <summary>
    /// Turn-1 Imbued (CardPile.MoveToBottomInternal): CombatManager.SetupPlayerTurn iterates hidden initial-shuffle
    /// order. A single Imbued card collapses to exact Bottom[^1]; >=2 stay in BottomUnordered so hidden order is never leaked.
    /// </summary>
    public void OnMoveToBottom(CardModel card)
    {
        RemoveReferenceOnly(card);
        if (Bottom.Count > 0)
        {
            BottomUnordered.AddRange(Bottom);
            Bottom.Clear();
        }
        BottomUnordered.Add(new KnownDrawSlot(card, DrawPileKnowledge.ComputePublicClassHash(card)));
        BottomEvents++;
        NormalizeUnordered();
    }

    /// <summary>
    /// Known pop from index 0 (CardPileCmd.Draw / AutoPlayFromDrawPile(..., Top)).
    /// </summary>
    public void OnPopTop(CardModel card, IReadOnlyList<CardModel> liveCardsBeforeRemove)
    {
        int n = liveCardsBeforeRemove.Count;
        if (Top.Count > 0)
        {
            if (ReferenceEquals(Top[0].Card, card))
            {
                Top.RemoveAt(0);
                NormalizeUnordered();
                return;
            }
            // Should never happen unless an unhooked mutation desynced the pile
            OnInvariantMismatch();
            return;
        }
        if (TopUnordered.Count > 0)
        {
            int idx = IndexOfRef(TopUnordered, card);
            if (idx >= 0)
            {
                TopUnordered.RemoveAt(idx);
                NormalizeUnordered();
                return;
            }
            OnInvariantMismatch();
            return;
        }
        int unknownCount = n - BottomUnordered.Count - Bottom.Count;
        if (unknownCount > 0)
        {
            // Popped from Unknown middle; BottomUnordered and Bottom are untouched.
            return;
        }
        if (BottomUnordered.Count > 0)
        {
            int idx = IndexOfRef(BottomUnordered, card);
            if (idx >= 0)
            {
                BottomUnordered.RemoveAt(idx);
                NormalizeUnordered();
                return;
            }
            OnInvariantMismatch();
            return;
        }
        if (Bottom.Count > 0)
        {
            if (ReferenceEquals(Bottom[0].Card, card))
            {
                Bottom.RemoveAt(0);
                return;
            }
            OnInvariantMismatch();
        }
    }

    /// <summary>
    /// Known pop from index N-1 (CardPileCmd.AutoPlayFromDrawPile(..., Bottom)).
    /// </summary>
    public void OnPopBottom(CardModel card, IReadOnlyList<CardModel> liveCardsBeforeRemove)
    {
        int n = liveCardsBeforeRemove.Count;
        if (Bottom.Count > 0)
        {
            int last = Bottom.Count - 1;
            if (ReferenceEquals(Bottom[last].Card, card))
            {
                Bottom.RemoveAt(last);
                NormalizeUnordered();
                return;
            }
            OnInvariantMismatch();
            return;
        }
        if (BottomUnordered.Count > 0)
        {
            int idx = IndexOfRef(BottomUnordered, card);
            if (idx >= 0)
            {
                BottomUnordered.RemoveAt(idx);
                NormalizeUnordered();
                return;
            }
            OnInvariantMismatch();
            return;
        }
        int unknownCount = n - Top.Count - TopUnordered.Count;
        if (unknownCount > 0)
        {
            return;
        }
        if (TopUnordered.Count > 0)
        {
            int idx = IndexOfRef(TopUnordered, card);
            if (idx >= 0)
            {
                TopUnordered.RemoveAt(idx);
                NormalizeUnordered();
                return;
            }
            OnInvariantMismatch();
            return;
        }
        if (Top.Count > 0)
        {
            int last = Top.Count - 1;
            if (ReferenceEquals(Top[last].Card, card))
            {
                Top.RemoveAt(last);
                return;
            }
            OnInvariantMismatch();
        }
    }

    /// <summary>
    /// Position-agnostic removal from DrawPile (Tutor, Wish, SeekerStrike, Uproar, Catastrophe, AutoPlayRandom,
    /// Turn-1 Imbued autoplay, Clear, etc.). Enforces strict duplicate-ambiguity safety so hidden copy selection
    /// never leaks into public knowledge.
    /// </summary>
    public void OnRemoveAgnostic(CardModel card, IReadOnlyList<CardModel> liveCardsBeforeRemove)
    {
        if (!HasAnyConstraint)
        {
            return;
        }
        ulong hash = DrawPileKnowledge.ComputePublicClassHash(card);
        bool anyKnownHasHash = HasHashInKnown(hash) || ContainsRef(card);
        if (!anyKnownHasHash)
        {
            return;
        }
        int totalMatches = 0;
        for (int i = 0; i < liveCardsBeforeRemove.Count; i++)
        {
            if (DrawPileKnowledge.ComputePublicClassHash(liveCardsBeforeRemove[i]) == hash)
            {
                totalMatches++;
            }
        }
        if (totalMatches <= 1)
        {
            // Uniquely identified in the draw pile: remove cleanly without disturbing any other slot!
            RemoveReferenceOnly(card);
            NormalizeUnordered();
            return;
        }
        // Ambiguous duplicate: truncate affected known side(s) purely as a function of public hash.
        TruncateAmbiguous(hash);
        // Safety: if card's live hash somehow drifted from its slot's recorded hash, ensure card is gone too.
        RemoveReferenceOnly(card);
        NormalizeUnordered();
    }

    /// <summary>
    /// Conservative public-only truncation when a position-agnostic removal or in-place mutation affects a public
    /// card class with >=2 copies in DrawPile. Both outcomes (known copy hit vs unknown copy hit) yield the exact
    /// same remaining public knowledge -> zero hidden-RNG / hidden-order leak!
    /// </summary>
    public void TruncateAmbiguous(ulong hash)
    {
        bool changed = false;

        int firstTop = -1;
        for (int i = 0; i < Top.Count; i++)
        {
            if (Top[i].PublicClassHash == hash || DrawPileKnowledge.ComputePublicClassHash(Top[i].Card) == hash)
            {
                firstTop = i;
                break;
            }
        }
        if (firstTop >= 0)
        {
            Top.RemoveRange(firstTop, Top.Count - firstTop);
            TopUnordered.Clear();
            changed = true;
        }
        else if (ListHasHash(TopUnordered, hash))
        {
            TopUnordered.Clear();
            changed = true;
        }

        int lastBot = -1;
        for (int i = Bottom.Count - 1; i >= 0; i--)
        {
            if (Bottom[i].PublicClassHash == hash || DrawPileKnowledge.ComputePublicClassHash(Bottom[i].Card) == hash)
            {
                lastBot = i;
                break;
            }
        }
        if (lastBot >= 0)
        {
            Bottom.RemoveRange(0, lastBot + 1);
            BottomUnordered.Clear();
            changed = true;
        }
        else if (ListHasHash(BottomUnordered, hash))
        {
            BottomUnordered.Clear();
            changed = true;
        }

        if (changed)
        {
            AmbiguousTruncations++;
        }
    }

    public bool ReplaceInPlace(CardModel original, CardModel replacement)
    {
        ulong newHash = DrawPileKnowledge.ComputePublicClassHash(replacement);
        if (ReplaceRef(Top, original, replacement, newHash)) return true;
        if (ReplaceRef(TopUnordered, original, replacement, newHash)) return true;
        if (ReplaceRef(BottomUnordered, original, replacement, newHash)) return true;
        if (ReplaceRef(Bottom, original, replacement, newHash)) return true;
        return false;
    }

    public void RefreshHash(CardModel card)
    {
        ulong h = DrawPileKnowledge.ComputePublicClassHash(card);
        RefreshRef(Top, card, h);
        RefreshRef(TopUnordered, card, h);
        RefreshRef(BottomUnordered, card, h);
        RefreshRef(Bottom, card, h);
    }

    /// <summary>
    /// Handles CardCmd.Preview(CardModel) on a draw-pile card (e.g. HiddenGem increasing BaseReplayCount in-place).
    /// </summary>
    public void OnUnexpectedInPlacePreview(CardModel card, IReadOnlyList<CardModel> liveCards)
    {
        if (!HasAnyConstraint)
        {
            return;
        }
        ulong curHash = DrawPileKnowledge.ComputePublicClassHash(card);
        if (TryGetRecordedHash(card, out ulong oldHash))
        {
            if (oldHash != curHash)
            {
                bool anotherHasOld = false;
                for (int i = 0; i < liveCards.Count; i++)
                {
                    if (!ReferenceEquals(liveCards[i], card) && DrawPileKnowledge.ComputePublicClassHash(liveCards[i]) == oldHash)
                    {
                        anotherHasOld = true;
                        break;
                    }
                }
                if (anotherHasOld)
                {
                    TruncateAmbiguous(oldHash);
                }
                else
                {
                    RefreshHash(card);
                }
            }
            return;
        }
        // Card is in Unknown: check if it now differs from a known slot only by replay count (HiddenGem on unknown twin)
        if (card.BaseReplayCount > 0)
        {
            CheckReplayTwinAmbiguity(Top, card);
            CheckReplayTwinAmbiguity(TopUnordered, card);
            CheckReplayTwinAmbiguity(BottomUnordered, card);
            CheckReplayTwinAmbiguity(Bottom, card);
        }
    }

    private void CheckReplayTwinAmbiguity(List<KnownDrawSlot> slots, CardModel mutatedUnknown)
    {
        for (int i = 0; i < slots.Count; i++)
        {
            CardModel s = slots[i].Card;
            if (s.Id == mutatedUnknown.Id && s.CurrentUpgradeLevel == mutatedUnknown.CurrentUpgradeLevel
                && s.Enchantment?.Id == mutatedUnknown.Enchantment?.Id && s.BaseReplayCount < mutatedUnknown.BaseReplayCount)
            {
                TruncateAmbiguous(slots[i].PublicClassHash);
                return;
            }
        }
    }

    public bool RemoveReferenceOnly(CardModel card)
    {
        bool removed = false;
        int idx = IndexOfRef(Top, card);
        if (idx >= 0) { Top.RemoveAt(idx); removed = true; }
        idx = IndexOfRef(TopUnordered, card);
        if (idx >= 0) { TopUnordered.RemoveAt(idx); removed = true; }
        idx = IndexOfRef(BottomUnordered, card);
        if (idx >= 0) { BottomUnordered.RemoveAt(idx); removed = true; }
        idx = IndexOfRef(Bottom, card);
        if (idx >= 0) { Bottom.RemoveAt(idx); removed = true; }
        return removed;
    }

    public bool ContainsRef(CardModel card)
    {
        return IndexOfRef(Top, card) >= 0 || IndexOfRef(TopUnordered, card) >= 0
            || IndexOfRef(BottomUnordered, card) >= 0 || IndexOfRef(Bottom, card) >= 0;
    }

    public bool HasHashInKnown(ulong hash)
    {
        return ListHasHash(Top, hash) || ListHasHash(TopUnordered, hash)
            || ListHasHash(BottomUnordered, hash) || ListHasHash(Bottom, hash);
    }

    /// <summary>
    /// Verifies all five region invariants against the live draw pile before encoding or resampling.
    /// Also catches any unexpected in-place card mutations (reconciling conservatively without leaking).
    /// </summary>
    public bool VerifyAgainstLive(IReadOnlyList<CardModel> liveCards)
    {
        if (!HasAnyConstraint)
        {
            return true;
        }
        NormalizeUnordered();
        int n = liveCards.Count;
        int t = Top.Count;
        int tu = TopUnordered.Count;
        int bu = BottomUnordered.Count;
        int b = Bottom.Count;
        if (t + tu + bu + b > n)
        {
            OnInvariantMismatch();
            return false;
        }
        for (int i = 0; i < t; i++)
        {
            if (!ReferenceEquals(liveCards[i], Top[i].Card))
            {
                OnInvariantMismatch();
                return false;
            }
        }
        for (int j = 0; j < b; j++)
        {
            if (!ReferenceEquals(liveCards[n - b + j], Bottom[j].Card))
            {
                OnInvariantMismatch();
                return false;
            }
        }
        if (tu > 0 && !SliceIsPermutation(liveCards, t, tu, TopUnordered))
        {
            OnInvariantMismatch();
            return false;
        }
        if (bu > 0 && !SliceIsPermutation(liveCards, n - b - bu, bu, BottomUnordered))
        {
            OnInvariantMismatch();
            return false;
        }
        // Check for any unhooked in-place hash drift on tracked slots
        ReconcileDriftedHashes(liveCards);
        return true;
    }

    private void ReconcileDriftedHashes(IReadOnlyList<CardModel> liveCards)
    {
        ReconcileList(Top, liveCards);
        ReconcileList(TopUnordered, liveCards);
        ReconcileList(BottomUnordered, liveCards);
        ReconcileList(Bottom, liveCards);
    }

    private void ReconcileList(List<KnownDrawSlot> slots, IReadOnlyList<CardModel> liveCards)
    {
        for (int i = 0; i < slots.Count; i++)
        {
            KnownDrawSlot slot = slots[i];
            ulong cur = DrawPileKnowledge.ComputePublicClassHash(slot.Card);
            if (cur == slot.PublicClassHash)
            {
                continue;
            }
            bool anotherHadOld = false;
            for (int k = 0; k < liveCards.Count; k++)
            {
                if (!ReferenceEquals(liveCards[k], slot.Card) && DrawPileKnowledge.ComputePublicClassHash(liveCards[k]) == slot.PublicClassHash)
                {
                    anotherHadOld = true;
                    break;
                }
            }
            if (anotherHadOld)
            {
                TruncateAmbiguous(slot.PublicClassHash);
                return;
            }
            slots[i] = new KnownDrawSlot(slot.Card, cur);
        }
    }

    private void OnInvariantMismatch()
    {
        DrawPileKnowledge.InvariantViolations++;
        ClearAll();
        if (DrawPileKnowledge.StrictThrow)
        {
            throw new InvalidOperationException("DrawPileKnowledge invariant mismatch against live DrawPile.");
        }
    }

    private bool TryGetRecordedHash(CardModel card, out ulong hash)
    {
        int i = IndexOfRef(Top, card);
        if (i >= 0) { hash = Top[i].PublicClassHash; return true; }
        i = IndexOfRef(TopUnordered, card);
        if (i >= 0) { hash = TopUnordered[i].PublicClassHash; return true; }
        i = IndexOfRef(BottomUnordered, card);
        if (i >= 0) { hash = BottomUnordered[i].PublicClassHash; return true; }
        i = IndexOfRef(Bottom, card);
        if (i >= 0) { hash = Bottom[i].PublicClassHash; return true; }
        hash = 0;
        return false;
    }

    private static bool SliceIsPermutation(IReadOnlyList<CardModel> liveCards, int start, int count, List<KnownDrawSlot> expected)
    {
        if (expected.Count != count) return false;
        for (int i = 0; i < count; i++)
        {
            CardModel c = liveCards[start + i];
            bool found = false;
            for (int j = 0; j < count; j++)
            {
                if (ReferenceEquals(expected[j].Card, c))
                {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    }

    private static int IndexOfRef(List<KnownDrawSlot> list, CardModel card)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (ReferenceEquals(list[i].Card, card)) return i;
        }
        return -1;
    }

    private static bool ListHasHash(List<KnownDrawSlot> list, ulong hash)
    {
        for (int i = 0; i < list.Count; i++)
        {
            if (list[i].PublicClassHash == hash || DrawPileKnowledge.ComputePublicClassHash(list[i].Card) == hash)
            {
                return true;
            }
        }
        return false;
    }

    private static bool ReplaceRef(List<KnownDrawSlot> list, CardModel original, CardModel replacement, ulong newHash)
    {
        int idx = IndexOfRef(list, original);
        if (idx < 0) return false;
        list[idx] = new KnownDrawSlot(replacement, newHash);
        return true;
    }

    private static void RefreshRef(List<KnownDrawSlot> list, CardModel card, ulong newHash)
    {
        int idx = IndexOfRef(list, card);
        if (idx >= 0)
        {
            list[idx] = new KnownDrawSlot(card, newHash);
        }
    }
}

/// <summary>
/// Episode-scoped map from Player to <see cref="PlayerDrawKnowledge"/>. Owned by <see cref="RunContext"/>
/// and shared identically by the observation encoder, Linux fork SearchExtension, and Windows ShadowServe.
/// </summary>
public sealed class DrawPileKnowledge
{
    private readonly Dictionary<Player, PlayerDrawKnowledge> _byPlayer =
        new Dictionary<Player, PlayerDrawKnowledge>(ReferenceEqualityComparer.Instance);

    /// <summary>Total invariant violations observed in this process (must stay 0 in all selftests).</summary>
    public static long InvariantViolations;

    /// <summary>Test-only switch: throw immediately on any invariant mismatch.</summary>
    public static bool StrictThrow;

    public PlayerDrawKnowledge GetOrCreate(Player player)
    {
        if (!_byPlayer.TryGetValue(player, out PlayerDrawKnowledge? k))
        {
            k = new PlayerDrawKnowledge();
            _byPlayer[player] = k;
        }
        return k;
    }

    public PlayerDrawKnowledge? TryGet(Player player)
    {
        return _byPlayer.TryGetValue(player, out PlayerDrawKnowledge? k) ? k : null;
    }

    public void Clear()
    {
        _byPlayer.Clear();
    }

    public void ClearPlayer(Player player)
    {
        if (_byPlayer.TryGetValue(player, out PlayerDrawKnowledge? k))
        {
            k.OnInitialShuffle();
        }
    }

    [ThreadStatic]
    private static List<string>? s_varNames;

    /// <summary>
    /// Deterministic 64-bit FNV-1a hash over every publicly visible face property of a card in DrawPile.
    /// Matches CardClassKey / PublicCardKey: never reads pile index, creation order, or hidden fields.
    /// </summary>
    public static ulong ComputePublicClassHash(CardModel card)
    {
        const ulong offset = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;
        ulong h = offset;

        static ulong MixInt(ulong acc, int v)
        {
            acc ^= (uint)v;
            acc *= prime;
            return acc;
        }

        static ulong MixString(ulong acc, string? s)
        {
            if (s == null)
            {
                return MixInt(acc, -1);
            }
            acc = MixInt(acc, s.Length);
            for (int i = 0; i < s.Length; i++)
            {
                acc ^= s[i];
                acc *= prime;
            }
            return acc;
        }

        static ulong MixDecimal(ulong acc, decimal d)
        {
            int[] bits = decimal.GetBits(d);
            acc = MixInt(acc, bits[0]);
            acc = MixInt(acc, bits[1]);
            acc = MixInt(acc, bits[2]);
            acc = MixInt(acc, bits[3]);
            return acc;
        }

        static ulong MixVars(ulong acc, DynamicVarSet? set)
        {
            if (set == null || set.Count == 0)
            {
                return MixInt(acc, 0);
            }
            List<string> names = s_varNames ??= new List<string>(16);
            names.Clear();
            foreach (string k in set.Keys)
            {
                names.Add(k);
            }
            names.Sort(StringComparer.Ordinal);
            acc = MixInt(acc, names.Count);
            for (int i = 0; i < names.Count; i++)
            {
                string key = names[i];
                acc = MixString(acc, key);
                acc = MixDecimal(acc, set[key].BaseValue);
            }
            return acc;
        }

        h = MixInt(h, (int)card.Rarity);
        h = MixString(h, card.Id.Category);
        h = MixString(h, card.Id.Entry);
        h = MixInt(h, card.CurrentUpgradeLevel);

        EnchantmentModel? en = card.Enchantment;
        if (en != null)
        {
            h = MixInt(h, 1);
            h = MixString(h, en.Id.Entry);
            h = MixInt(h, en.Amount);
            h = MixInt(h, (int)en.Status);
            h = MixVars(h, en.DynamicVars);
        }
        else
        {
            h = MixInt(h, 0);
        }

        AfflictionModel? af = card.Affliction;
        if (af != null)
        {
            h = MixInt(h, 1);
            h = MixString(h, af.Id.Entry);
            h = MixInt(h, af.Amount);
        }
        else
        {
            h = MixInt(h, 0);
        }

        CardEnergyCost ec = card.EnergyCost;
        h = MixInt(h, ec.CostsX ? 1 : 0);
        if (!ec.CostsX)
        {
            h = MixInt(h, ec.GetWithModifiers(CostModifiers.All));
            h = MixInt(h, ec.GetResolved());
        }
        h = MixInt(h, ec.WasJustUpgraded ? 1 : 0);

        h = MixInt(h, card.HasStarCostX ? 1 : 0);
        if (!card.HasStarCostX)
        {
            h = MixInt(h, card.GetStarCostWithModifiers());
        }
        h = MixInt(h, card.WasStarCostJustUpgraded ? 1 : 0);

        h = MixInt(h, card.BaseReplayCount);
        h = MixInt(h, card.GetEnchantedReplayCount());

        int kw = 0;
        foreach (CardKeyword k in card.Keywords)
        {
            kw |= 1 << (int)k;
        }
        if (card.ShouldRetainThisTurn) kw |= 1 << (int)CardKeyword.Retain;
        if (card.IsSlyThisTurn) kw |= 1 << (int)CardKeyword.Sly;
        h = MixInt(h, kw);

        h = MixVars(h, card.DynamicVars);
        return h;
    }
}
