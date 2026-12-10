using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Threading;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Enchantments;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Random;
using SpireHost.Patches;

namespace SpireHost.Driver;

/// <summary>
/// Read-only Harmony Instrumentation patches maintaining per-player <see cref="DrawPileKnowledge"/> from
/// publicly observable game events (GitHub Issue #2). Zero Behaviour patches: never alters any game argument,
/// return value, RNG stream, or game state.
///
/// Async command boundaries use <see cref="AsyncLocal{T}"/> so ExecutionContext flows cleanly across awaits
/// without any async-Postfix timing bugs, while actual knowledge mutations run in synchronous void CardPile hooks.
/// </summary>
internal static class DrawPileKnowledgePatches
{
    private enum DrawOpKind
    {
        None = 0,
        AddTop,
        AddBottom,
        AddRandom,
        ShuffleRebuild,
        DrawLoop,
        DrawRemoveTop,
        AutoPlayLoop,
        AutoPlayRemoveTop,
        AutoPlayRemoveBottom,
        AutoPlayRemoveRandom,
        Transform,
    }

    private sealed class TransformEntry
    {
        public CardModel Original = null!;
        public Player Owner = null!;
        public bool KeepInPlace;
    }

    private sealed class DrawOpContext
    {
        public DrawOpKind Kind;
        public Player? Player;
        public CardPile? TargetPile;
        public CardPilePosition AutoPlayPosition;
        public bool SkipVisuals;
        public bool Armed;
        public bool Consumed;

        // ShuffleRebuild state
        public int ExpectedValidCount;
        public int AddedCount;
        public List<KnownDrawSlot>? PendingTop;
        public List<KnownDrawSlot>? PendingTopUnordered;
        public HashSet<CardModel>? AddedSet;

        // KiChant / same-pile Top move state (oldPile == DrawPile && position == Top && skipVisuals)
        public bool IsSamePileTopMove;
        public bool SamePileAllExact;
        public int SamePileRemaining;
        public bool ClearedTopForUnordered;

        // Transform state
        public List<TransformEntry>? Transforms;
    }

    private readonly struct UpgradeSnapshot
    {
        public readonly CardModel Card;
        public readonly Player Owner;
        public readonly ulong PreHash;
        public readonly int PreMatches;

        public UpgradeSnapshot(CardModel card, Player owner, ulong preHash, int preMatches)
        {
            Card = card;
            Owner = owner;
            PreHash = preHash;
            PreMatches = preMatches;
        }
    }

    private static readonly AsyncLocal<DrawOpContext?> _op = new AsyncLocal<DrawOpContext?>();
    private static bool _installed;

    public static void ResetTransientState()
    {
        _op.Value = null;
    }

    public static void Install()
    {
        if (_installed)
        {
            return;
        }
        _installed = true;

        PatchRegistry.Postfix(
            "draw-knowledge-randomize",
            AccessTools.Method(typeof(CardPile), nameof(CardPile.RandomizeOrderInternal),
                new[] { typeof(Player), typeof(Rng), typeof(ICombatState) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(RandomizeOrderPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: clears per-player DrawPileKnowledge on initial combat shuffle (CardPile.RandomizeOrderInternal, isInitialShuffle=true; PerfectFit does not fire). No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-modify-shuffle",
            AccessTools.Method(typeof(Hook), nameof(Hook.ModifyShuffleOrder),
                new[] { typeof(ICombatState), typeof(Player), typeof(List<CardModel>), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ModifyShuffleOrderPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ModifyShuffleOrderPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: observes non-initial Hook.ModifyShuffleOrder to record publicly known PerfectFit top-of-deck placement without leaking hidden relative order among >=2 unknown DrawPile PerfectFit cards. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-add",
            AccessTools.Method(typeof(CardPileCmd), nameof(CardPileCmd.Add),
                new[] { typeof(IEnumerable<CardModel>), typeof(CardPile), typeof(CardPilePosition), typeof(AbstractModel), typeof(bool), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(CmdAddPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(CmdAddPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: scopes AsyncLocal draw-pile operation kind (AddTop/AddBottom/AddRandom/ShuffleRebuild/DrawRemoveTop/AutoPlayRemove) across CardPileCmd.Add so CardPile.AddInternal/RemoveInternal distinguish public placements from Shuffle's internal Bottom rebuild and KiChant's restore. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-draw",
            AccessTools.Method(typeof(CardPileCmd), "DrawInternal",
                new[] { typeof(PlayerChoiceContext), typeof(decimal), typeof(Player), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(DrawInternalPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(DrawInternalPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: marks AsyncLocal DrawLoop scope on CardPileCmd.DrawInternal so draws from index 0 advance known top slots. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-after-drawn",
            AccessTools.Method(typeof(Hook), nameof(Hook.AfterCardDrawn),
                new[] { typeof(ICombatState), typeof(PlayerChoiceContext), typeof(CardModel), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ClearOpPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ClearOpPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: resets AsyncLocal draw operation scope inside Hook.AfterCardDrawn so nested draw-pile effects triggered by draw hooks never inherit DrawLoop. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-autoplay-draw",
            AccessTools.Method(typeof(CardPileCmd), nameof(CardPileCmd.AutoPlayFromDrawPile),
                new[] { typeof(PlayerChoiceContext), typeof(Player), typeof(int), typeof(CardPilePosition), typeof(bool), typeof(Action<CardModel>) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(AutoPlayFromDrawPilePrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(AutoPlayFromDrawPilePostfix)),
            PatchCategory.Instrumentation,
            "Read-only: marks AsyncLocal AutoPlayLoop scope (Top/Bottom/Random) on CardPileCmd.AutoPlayFromDrawPile so Mayhem/Havoc/DistilledChaos advance known positions accurately. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-autoplay-clear",
            AccessTools.Method(typeof(CardCmd), nameof(CardCmd.AutoPlay),
                new[] { typeof(PlayerChoiceContext), typeof(CardModel), typeof(Creature), typeof(AutoPlayType), typeof(bool), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ClearOpPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(ClearOpPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: resets AsyncLocal draw operation scope inside CardCmd.AutoPlay so effects inside an auto-played card's OnPlay never inherit AutoPlayLoop. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-transform",
            AccessTools.Method(typeof(CardCmd), nameof(CardCmd.Transform),
                new[] { typeof(IEnumerable<CardTransformation>), typeof(Rng), typeof(CardPreviewStyle) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(TransformPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(TransformPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: tracks in-place DrawPile card transforms (CardCmd.Transform) with duplicate-ambiguity safety so uniquely identified known slots update in-place and ambiguous duplicates truncate safely. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-pile-add",
            AccessTools.Method(typeof(CardPile), nameof(CardPile.AddInternal),
                new[] { typeof(CardModel), typeof(int), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(PileAddPrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(PileAddPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: updates PlayerDrawKnowledge synchronously on CardPile.AddInternal for PileType.Draw according to active DrawOpContext (Top, Bottom, Random invalidation, ShuffleRebuild commit, Transform in-place). No game state or RNG is touched.");

        PatchRegistry.Prefix(
            "draw-knowledge-pile-remove",
            AccessTools.Method(typeof(CardPile), nameof(CardPile.RemoveInternal),
                new[] { typeof(CardModel), typeof(bool) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(PileRemovePrefix)),
            PatchCategory.Instrumentation,
            "Read-only: updates PlayerDrawKnowledge synchronously before CardPile.RemoveInternal for PileType.Draw (Top/Bottom pops vs duplicate-ambiguity safe agnostic removal). No game state or RNG is touched.");

        PatchRegistry.Postfix(
            "draw-knowledge-move-top",
            AccessTools.Method(typeof(CardPile), nameof(CardPile.MoveToTopInternal),
                new[] { typeof(CardModel) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(MoveToTopPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: records Turn-1 Innate MoveToTopInternal into TopUnordered (collapsing to Top when count == 1) without leaking hidden initial-shuffle order. No game state or RNG is touched.");

        PatchRegistry.Postfix(
            "draw-knowledge-move-bottom",
            AccessTools.Method(typeof(CardPile), nameof(CardPile.MoveToBottomInternal),
                new[] { typeof(CardModel) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(MoveToBottomPostfix)),
            PatchCategory.Instrumentation,
            "Read-only: records Turn-1 Imbued MoveToBottomInternal into BottomUnordered (collapsing to Bottom when count == 1) without leaking hidden initial-shuffle order. No game state or RNG is touched.");

        PatchRegistry.PrefixPostfix(
            "draw-knowledge-upgrade",
            AccessTools.Method(typeof(CardCmd), nameof(CardCmd.Upgrade),
                new[] { typeof(IEnumerable<CardModel>), typeof(CardPreviewStyle) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(UpgradePrefix)),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(UpgradePostfix)),
            PatchCategory.Instrumentation,
            "Read-only: tracks in-place DrawPile upgrades (CardCmd.Upgrade, e.g. StoneCracker) so unique known slots refresh their PublicClassHash and ambiguous duplicates truncate conservatively. No game state or RNG is touched.");

        PatchRegistry.Prefix(
            "draw-knowledge-preview",
            AccessTools.Method(typeof(CardCmd), nameof(CardCmd.Preview),
                new[] { typeof(CardModel), typeof(float), typeof(CardPreviewStyle) }),
            PatchRegistry.M(typeof(DrawPileKnowledgePatches), nameof(PreviewPrefix)),
            PatchCategory.Instrumentation,
            "Read-only: inspects CardCmd.Preview(CardModel) on DrawPile cards (e.g. HiddenGem replay mutations) to refresh unique hashes or conservatively truncate ambiguous twins. No game state or RNG is touched.");
    }

    private static RunContext? CurrentCtx() => HostSession.Current?.CurrentEpisode;

    // -----------------------------------------------------------------------------------------------------
    //  1. Initial combat shuffle (CardPile.RandomizeOrderInternal)
    // -----------------------------------------------------------------------------------------------------

    private static void RandomizeOrderPostfix(CardPile __instance, Player player)
    {
        if (__instance.Type != PileType.Draw || player == null)
        {
            return;
        }
        CurrentCtx()?.DrawKnowledge.ClearPlayer(player);
    }

    // -----------------------------------------------------------------------------------------------------
    //  2. Non-initial shuffle + PerfectFit (Hook.ModifyShuffleOrder)
    // -----------------------------------------------------------------------------------------------------

    private sealed class ShufflePreState
    {
        public PlayerDrawKnowledge Knowledge = null!;
        public HashSet<CardModel> DiscardSet = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        public HashSet<CardModel> DrawExactTop = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        public HashSet<CardModel> DrawExactBottom = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
        public HashSet<CardModel> DrawHidden = new HashSet<CardModel>(ReferenceEqualityComparer.Instance);
    }

    private static void ModifyShuffleOrderPrefix(Player player, List<CardModel> cards, bool isInitialShuffle, out ShufflePreState? __state)
    {
        __state = null;
        if (isInitialShuffle || player == null || cards == null)
        {
            return;
        }
        RunContext? ctx = CurrentCtx();
        if (ctx == null)
        {
            return;
        }
        PlayerCombatState? pcs = player.PlayerCombatState;
        if (pcs == null)
        {
            return;
        }
        PlayerDrawKnowledge k = ctx.DrawKnowledge.GetOrCreate(player);
        IReadOnlyList<CardModel> preDraw = pcs.DrawPile.Cards;
        k.VerifyAgainstLive(preDraw);
        k.PreShuffleAllExactTop = k.Top.Count == preDraw.Count;

        ShufflePreState st = new ShufflePreState { Knowledge = k };
        foreach (CardModel c in pcs.DiscardPile.Cards)
        {
            st.DiscardSet.Add(c);
        }
        for (int i = 0; i < k.Top.Count; i++)
        {
            st.DrawExactTop.Add(k.Top[i].Card);
        }
        for (int i = 0; i < k.Bottom.Count; i++)
        {
            st.DrawExactBottom.Add(k.Bottom[i].Card);
        }
        for (int i = 0; i < preDraw.Count; i++)
        {
            CardModel c = preDraw[i];
            if (!st.DrawExactTop.Contains(c) && !st.DrawExactBottom.Contains(c))
            {
                st.DrawHidden.Add(c);
            }
        }
        __state = st;
    }

    private static void ModifyShuffleOrderPostfix(Player player, List<CardModel> cards, bool isInitialShuffle, ShufflePreState? __state)
    {
        if (isInitialShuffle || __state == null || cards == null)
        {
            return;
        }
        PlayerDrawKnowledge k = __state.Knowledge;
        k.ClearPendingShuffle();

        // Count participating PerfectFit cards placed at the front of cards[0 .. pfCount-1]
        int pfCount = 0;
        for (int i = 0; i < cards.Count; i++)
        {
            if (cards[i].Enchantment is PerfectFit)
            {
                pfCount++;
            }
        }

        // Verify all participating PerfectFit cards actually sit at cards[0 .. pfCount-1]
        int leadingPf = 0;
        while (leadingPf < pfCount && leadingPf < cards.Count && cards[leadingPf].Enchantment is PerfectFit)
        {
            leadingPf++;
        }

        List<KnownDrawSlot>? pendingTop = null;
        List<KnownDrawSlot>? pendingTopUnordered = null;

        if (leadingPf == 1)
        {
            pendingTop = new List<KnownDrawSlot>(1)
            {
                new KnownDrawSlot(cards[0], DrawPileKnowledge.ComputePublicClassHash(cards[0])),
            };
        }
        else if (leadingPf >= 2)
        {
            // Count how many participating PerfectFit cards came from hidden DrawPile order.
            int hiddenPfCount = 0;
            int firstHiddenIdx = -1;
            int lastHiddenIdx = -1;
            for (int i = 0; i < leadingPf; i++)
            {
                if (__state.DrawHidden.Contains(cards[i]))
                {
                    hiddenPfCount++;
                    if (firstHiddenIdx < 0) firstHiddenIdx = i;
                    lastHiddenIdx = i;
                }
            }

            if (hiddenPfCount <= 1)
            {
                // Every card in cards[0..leadingPf-1] has a 100% publicly determined exact position!
                pendingTop = new List<KnownDrawSlot>(leadingPf);
                for (int i = 0; i < leadingPf; i++)
                {
                    pendingTop.Add(new KnownDrawSlot(cards[i], DrawPileKnowledge.ComputePublicClassHash(cards[i])));
                }
            }
            else
            {
                // >=2 PerfectFit cards from DrawPile's hidden region: exact prefix before firstHiddenIdx,
                // unordered block across [firstHiddenIdx .. lastHiddenIdx] so hidden order never leaks!
                if (firstHiddenIdx > 0)
                {
                    pendingTop = new List<KnownDrawSlot>(firstHiddenIdx);
                    for (int i = 0; i < firstHiddenIdx; i++)
                    {
                        pendingTop.Add(new KnownDrawSlot(cards[i], DrawPileKnowledge.ComputePublicClassHash(cards[i])));
                    }
                }
                pendingTopUnordered = new List<KnownDrawSlot>(lastHiddenIdx - firstHiddenIdx + 1);
                for (int i = firstHiddenIdx; i <= lastHiddenIdx; i++)
                {
                    pendingTopUnordered.Add(new KnownDrawSlot(cards[i], DrawPileKnowledge.ComputePublicClassHash(cards[i])));
                }
            }
        }

        k.PendingShuffleList = cards;
        k.PendingShuffleTop = pendingTop;
        k.PendingShuffleTopUnordered = pendingTopUnordered;
    }

    // -----------------------------------------------------------------------------------------------------
    //  3. Async operation scopes (CardPileCmd.Add, DrawInternal, AutoPlayFromDrawPile, AfterCardDrawn, AutoPlay)
    // -----------------------------------------------------------------------------------------------------

    private static void CmdAddPrefix(
        ref IEnumerable<CardModel> cards,
        CardPile newPile,
        CardPilePosition position,
        bool skipVisuals,
        out DrawOpContext? __state)
    {
        DrawOpContext? prev = _op.Value;
        __state = prev;

        RunContext? ctx = CurrentCtx();
        if (ctx == null || newPile == null || cards == null)
        {
            return;
        }

        if (newPile.Type == PileType.Draw)
        {
            // Materialize deferred LINQ / iterator sequences once via ref before iterating so any
            // side effects or RNG draws inside a lazy Select(...) are never executed twice.
            if (cards is not ICollection<CardModel> and not IReadOnlyCollection<CardModel>)
            {
                cards = cards.ToArray();
            }
            // Determine owning player from first card (if any) without mutating anything.
            Player? owner = null;
            int validCount = 0;
            int fromSameDrawCount = 0;
            foreach (CardModel c in cards)
            {
                owner ??= c.Owner;
                if (!c.HasBeenRemovedFromState && c.Owner != null && !c.Owner.Creature.IsDead
                    && (!c.IsInCombat || c.Owner.Creature.CombatState != null))
                {
                    validCount++;
                    if (ReferenceEquals(c.Pile, newPile))
                    {
                        fromSameDrawCount++;
                    }
                }
            }
            if (owner == null || validCount == 0)
            {
                return;
            }
            PlayerDrawKnowledge k = ctx.DrawKnowledge.GetOrCreate(owner);
            if (ReferenceEquals(cards, k.PendingShuffleList))
            {
                DrawOpContext shuffleOp = new DrawOpContext
                {
                    Kind = DrawOpKind.ShuffleRebuild,
                    Player = owner,
                    TargetPile = newPile,
                    ExpectedValidCount = validCount,
                    PendingTop = k.PendingShuffleTop,
                    PendingTopUnordered = k.PendingShuffleTopUnordered,
                    AddedSet = new HashSet<CardModel>(ReferenceEqualityComparer.Instance),
                };
                k.ClearAll();
                k.ClearPendingShuffle();
                k.ShuffleClears++;
                _op.Value = shuffleOp;
                return;
            }

            DrawOpKind kind = position switch
            {
                CardPilePosition.Top => DrawOpKind.AddTop,
                CardPilePosition.Bottom => DrawOpKind.AddBottom,
                CardPilePosition.Random => DrawOpKind.AddRandom,
                _ => DrawOpKind.AddRandom,
            };
            DrawOpContext addOp = new DrawOpContext
            {
                Kind = kind,
                Player = owner,
                TargetPile = newPile,
                SkipVisuals = skipVisuals,
            };
            if (kind == DrawOpKind.AddTop && skipVisuals && fromSameDrawCount > 0)
            {
                // KiChant restore: oldPile == DrawPile && position == Top && skipVisuals == true
                addOp.IsSamePileTopMove = true;
                addOp.SamePileRemaining = fromSameDrawCount;
                addOp.SamePileAllExact = fromSameDrawCount <= 1 || k.PreShuffleAllExactTop;
            }
            _op.Value = addOp;
            return;
        }

        if (newPile.Type == PileType.Hand && prev != null && prev.Kind == DrawOpKind.DrawLoop)
        {
            _op.Value = new DrawOpContext
            {
                Kind = DrawOpKind.DrawRemoveTop,
                Player = prev.Player,
                TargetPile = newPile,
                Armed = true,
            };
            return;
        }

        if (newPile.Type == PileType.Play && prev != null && prev.Kind == DrawOpKind.AutoPlayLoop)
        {
            DrawOpKind apKind = prev.AutoPlayPosition switch
            {
                CardPilePosition.Top => DrawOpKind.AutoPlayRemoveTop,
                CardPilePosition.Bottom => DrawOpKind.AutoPlayRemoveBottom,
                _ => DrawOpKind.AutoPlayRemoveRandom,
            };
            _op.Value = new DrawOpContext
            {
                Kind = apKind,
                Player = prev.Player,
                TargetPile = newPile,
                Armed = true,
            };
            return;
        }

        // Any other Add (e.g. moving a card to Discard/Exhaust/Hand outside DrawLoop) clears active draw/autoplay op
        _op.Value = null;
    }

    private static void CmdAddPostfix(DrawOpContext? __state)
    {
        _op.Value = __state;
    }

    private static void DrawInternalPrefix(Player player, out DrawOpContext? __state)
    {
        __state = _op.Value;
        _op.Value = new DrawOpContext { Kind = DrawOpKind.DrawLoop, Player = player };
    }

    private static void DrawInternalPostfix(DrawOpContext? __state)
    {
        _op.Value = __state;
    }

    private static void AutoPlayFromDrawPilePrefix(Player player, CardPilePosition position, out DrawOpContext? __state)
    {
        __state = _op.Value;
        _op.Value = new DrawOpContext
        {
            Kind = DrawOpKind.AutoPlayLoop,
            Player = player,
            AutoPlayPosition = position,
        };
    }

    private static void AutoPlayFromDrawPilePostfix(DrawOpContext? __state)
    {
        _op.Value = __state;
    }

    private static void ClearOpPrefix(out DrawOpContext? __state)
    {
        __state = _op.Value;
        _op.Value = null;
    }

    private static void ClearOpPostfix(DrawOpContext? __state)
    {
        _op.Value = __state;
    }

    // -----------------------------------------------------------------------------------------------------
    //  4. Transform (CardCmd.Transform)
    // -----------------------------------------------------------------------------------------------------

    private static void TransformPrefix(ref IEnumerable<CardTransformation> transformations, out DrawOpContext? __state)
    {
        __state = _op.Value;
        RunContext? ctx = CurrentCtx();
        // DrawPileKnowledge only tracks in-combat DrawPile slots. Skip out-of-combat deck transforms
        // (e.g. Pandora's Box passes a lazy Select(...) calling PlayerRng.Transformations) and
        // materialize deferred IEnumerables once via ref before iterating so RNG is never drawn twice.
        if (ctx == null || transformations == null
            || CombatManager.Instance?.IsInProgress != true
            || CombatManager.Instance.IsEnding)
        {
            return;
        }
        if (transformations is not ICollection<CardTransformation> and not IReadOnlyCollection<CardTransformation>)
        {
            transformations = transformations.ToArray();
        }
        List<TransformEntry>? entries = null;
        foreach (CardTransformation t in transformations)
        {
            CardModel orig = t.Original;
            if (orig?.Pile?.Type != PileType.Draw || orig.Owner == null)
            {
                continue;
            }
            PlayerDrawKnowledge k = ctx.DrawKnowledge.GetOrCreate(orig.Owner);
            IReadOnlyList<CardModel> live = orig.Pile.Cards;
            ulong hash = DrawPileKnowledge.ComputePublicClassHash(orig);
            int matches = 0;
            for (int i = 0; i < live.Count; i++)
            {
                if (DrawPileKnowledge.ComputePublicClassHash(live[i]) == hash)
                {
                    matches++;
                }
            }
            bool keepInPlace = false;
            if (k.HasHashInKnown(hash) || k.ContainsRef(orig))
            {
                if (matches <= 1 && k.ContainsRef(orig))
                {
                    keepInPlace = true;
                }
                else
                {
                    // Ambiguous duplicate transformed: truncate conservatively right now
                    k.TruncateAmbiguous(hash);
                }
            }
            entries ??= new List<TransformEntry>(2);
            entries.Add(new TransformEntry { Original = orig, Owner = orig.Owner, KeepInPlace = keepInPlace });
        }
        if (entries != null)
        {
            _op.Value = new DrawOpContext { Kind = DrawOpKind.Transform, Transforms = entries };
        }
    }

    private static void TransformPostfix(DrawOpContext? __state)
    {
        _op.Value = __state;
    }

    // -----------------------------------------------------------------------------------------------------
    //  5. Synchronous leaf hooks on CardPile (AddInternal, RemoveInternal, MoveToTopInternal, MoveToBottomInternal)
    // -----------------------------------------------------------------------------------------------------

    private static void PileAddPrefix(CardPile __instance, CardModel card, out int __state)
    {
        __state = __instance.Cards.Count;
    }

    private static void PileAddPostfix(CardPile __instance, CardModel card, int index, int __state)
    {
        if (__instance.Type != PileType.Draw || card?.Owner == null)
        {
            return;
        }
        RunContext? ctx = CurrentCtx();
        if (ctx == null)
        {
            return;
        }
        PlayerDrawKnowledge k = ctx.DrawKnowledge.GetOrCreate(card.Owner);
        DrawOpContext? op = _op.Value;

        if (op == null)
        {
            // Direct AddInternal outside CardPileCmd.Add (e.g. Player.PopulateCombatState before RandomizeOrderInternal)
            return;
        }

        switch (op.Kind)
        {
            case DrawOpKind.ShuffleRebuild:
                if (op.Consumed)
                {
                    return;
                }
                op.AddedSet!.Add(card);
                op.AddedCount++;
                if (op.AddedCount >= op.ExpectedValidCount)
                {
                    op.Consumed = true;
                    CommitShuffleRebuild(k, __instance.Cards, op);
                }
                break;

            case DrawOpKind.AddTop:
                if (op.IsSamePileTopMove)
                {
                    if (op.SamePileAllExact)
                    {
                        k.OnAddTop(card);
                    }
                    else
                    {
                        if (!op.ClearedTopForUnordered)
                        {
                            // Prior exact Top cards (e.g. PerfectFit from discard) are pushed behind this unordered block.
                            k.Top.Clear();
                            op.ClearedTopForUnordered = true;
                        }
                        k.RemoveReferenceOnly(card);
                        k.TopUnordered.Add(new KnownDrawSlot(card, DrawPileKnowledge.ComputePublicClassHash(card)));
                    }
                    op.SamePileRemaining--;
                    if (op.SamePileRemaining <= 0)
                    {
                        k.NormalizeUnordered();
                    }
                }
                else
                {
                    k.OnAddTop(card);
                }
                break;

            case DrawOpKind.AddBottom:
                k.OnAddBottom(card);
                break;

            case DrawOpKind.AddRandom:
                k.OnAddRandom();
                break;

            case DrawOpKind.Transform:
                if (op.Transforms != null)
                {
                    // Find the first queued TransformEntry for this owner (Transform sorts by pile index ascending)
                    for (int i = 0; i < op.Transforms.Count; i++)
                    {
                        TransformEntry te = op.Transforms[i];
                        if (ReferenceEquals(te.Owner, card.Owner))
                        {
                            op.Transforms.RemoveAt(i);
                            if (te.KeepInPlace)
                            {
                                k.ReplaceInPlace(te.Original, card);
                            }
                            break;
                        }
                    }
                }
                break;
        }
    }

    private static void CommitShuffleRebuild(PlayerDrawKnowledge k, IReadOnlyList<CardModel> liveCards, DrawOpContext op)
    {
        int cursor = 0;
        if (op.PendingTop != null)
        {
            for (int i = 0; i < op.PendingTop.Count; i++)
            {
                KnownDrawSlot slot = op.PendingTop[i];
                if (cursor < liveCards.Count && ReferenceEquals(liveCards[cursor], slot.Card))
                {
                    k.Top.Add(slot);
                    cursor++;
                }
            }
        }
        if (op.PendingTopUnordered != null && op.PendingTopUnordered.Count > 0)
        {
            int count = op.PendingTopUnordered.Count;
            if (cursor + count <= liveCards.Count)
            {
                bool allMatch = true;
                for (int i = 0; i < count; i++)
                {
                    if (!op.AddedSet!.Contains(op.PendingTopUnordered[i].Card))
                    {
                        allMatch = false;
                        break;
                    }
                }
                if (allMatch)
                {
                    k.TopUnordered.AddRange(op.PendingTopUnordered);
                }
            }
        }
        k.NormalizeUnordered();
        if (k.Top.Count > 0 || k.TopUnordered.Count > 0)
        {
            k.PerfectFitShuffleEvents++;
        }
    }

    private static void PileRemovePrefix(CardPile __instance, CardModel card)
    {
        if (__instance.Type != PileType.Draw || card?.Owner == null)
        {
            return;
        }
        RunContext? ctx = CurrentCtx();
        if (ctx == null)
        {
            return;
        }
        PlayerDrawKnowledge? k = ctx.DrawKnowledge.TryGet(card.Owner);
        if (k == null || !k.HasAnyConstraint)
        {
            return;
        }
        DrawOpContext? op = _op.Value;
        if (op != null)
        {
            switch (op.Kind)
            {
                case DrawOpKind.ShuffleRebuild when !op.Consumed:
                    return;

                case DrawOpKind.AddTop when op.IsSamePileTopMove:
                    k.RemoveReferenceOnly(card);
                    return;

                case DrawOpKind.AddTop or DrawOpKind.AddBottom or DrawOpKind.AddRandom when ReferenceEquals(op.TargetPile, __instance):
                    k.RemoveReferenceOnly(card);
                    return;

                case DrawOpKind.DrawRemoveTop when op.Armed && ReferenceEquals(op.Player, card.Owner):
                    op.Armed = false;
                    k.OnPopTop(card, __instance.Cards);
                    return;

                case DrawOpKind.AutoPlayRemoveTop when op.Armed && ReferenceEquals(op.Player, card.Owner):
                    op.Armed = false;
                    k.OnPopTop(card, __instance.Cards);
                    return;

                case DrawOpKind.AutoPlayRemoveBottom when op.Armed && ReferenceEquals(op.Player, card.Owner):
                    op.Armed = false;
                    k.OnPopBottom(card, __instance.Cards);
                    return;

                case DrawOpKind.AutoPlayRemoveRandom when op.Armed && ReferenceEquals(op.Player, card.Owner):
                    op.Armed = false;
                    k.OnRemoveAgnostic(card, __instance.Cards);
                    return;

                case DrawOpKind.Transform when op.Transforms != null:
                    // KeepInPlace slots stay until PileAddPostfix replaces them; ambiguous ones were already truncated.
                    for (int i = 0; i < op.Transforms.Count; i++)
                    {
                        if (ReferenceEquals(op.Transforms[i].Original, card))
                        {
                            return;
                        }
                    }
                    break;
            }
        }
        // Position-agnostic removal (Tutor, Wish, SeekerStrike, Uproar, Catastrophe, Turn-1 Imbued autoplay, Clear, etc.)
        k.OnRemoveAgnostic(card, __instance.Cards);
    }

    private static void MoveToTopPostfix(CardPile __instance, CardModel card)
    {
        if (__instance.Type != PileType.Draw || card?.Owner == null)
        {
            return;
        }
        CurrentCtx()?.DrawKnowledge.GetOrCreate(card.Owner).OnMoveToTop(card);
    }

    private static void MoveToBottomPostfix(CardPile __instance, CardModel card)
    {
        if (__instance.Type != PileType.Draw || card?.Owner == null)
        {
            return;
        }
        CurrentCtx()?.DrawKnowledge.GetOrCreate(card.Owner).OnMoveToBottom(card);
    }

    // -----------------------------------------------------------------------------------------------------
    //  6. In-place mutations in DrawPile (CardCmd.Upgrade & CardCmd.Preview)
    // -----------------------------------------------------------------------------------------------------

    private static void UpgradePrefix(ref IEnumerable<CardModel> cards, out List<UpgradeSnapshot>? __state)
    {
        __state = null;
        RunContext? ctx = CurrentCtx();
        if (ctx == null || cards == null
            || CombatManager.Instance?.IsInProgress != true
            || CombatManager.Instance.IsEnding)
        {
            return;
        }
        if (cards is not ICollection<CardModel> and not IReadOnlyCollection<CardModel>)
        {
            cards = cards.ToArray();
        }
        foreach (CardModel c in cards)
        {
            if (c == null || !c.IsUpgradable || c.Pile?.Type != PileType.Draw || c.Owner == null)
            {
                continue;
            }
            PlayerDrawKnowledge? k = ctx.DrawKnowledge.TryGet(c.Owner);
            if (k == null || !k.HasAnyConstraint)
            {
                continue;
            }
            ulong h = DrawPileKnowledge.ComputePublicClassHash(c);
            IReadOnlyList<CardModel> live = c.Pile.Cards;
            int matches = 0;
            for (int i = 0; i < live.Count; i++)
            {
                if (DrawPileKnowledge.ComputePublicClassHash(live[i]) == h)
                {
                    matches++;
                }
            }
            __state ??= new List<UpgradeSnapshot>(2);
            __state.Add(new UpgradeSnapshot(c, c.Owner, h, matches));
        }
    }

    private static void UpgradePostfix(List<UpgradeSnapshot>? __state)
    {
        if (__state == null)
        {
            return;
        }
        RunContext? ctx = CurrentCtx();
        if (ctx == null)
        {
            return;
        }
        for (int i = 0; i < __state.Count; i++)
        {
            UpgradeSnapshot snap = __state[i];
            PlayerDrawKnowledge? k = ctx.DrawKnowledge.TryGet(snap.Owner);
            if (k == null || !k.HasAnyConstraint)
            {
                continue;
            }
            if (snap.PreMatches > 1)
            {
                k.TruncateAmbiguous(snap.PreHash);
            }
            else
            {
                k.RefreshHash(snap.Card);
            }
        }
    }

    private static void PreviewPrefix(CardModel card)
    {
        if (card?.Pile?.Type != PileType.Draw || card.Owner == null)
        {
            return;
        }
        RunContext? ctx = CurrentCtx();
        if (ctx == null)
        {
            return;
        }
        PlayerDrawKnowledge? k = ctx.DrawKnowledge.TryGet(card.Owner);
        if (k == null || !k.HasAnyConstraint)
        {
            return;
        }
        k.OnUnexpectedInPlacePreview(card, card.Pile.Cards);
    }
}
