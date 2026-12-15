using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;
using Godot;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SpireAdvisor.Multiplayer;

public enum BotInteractionMode
{
    /// <summary>1. 安静纯享：仅使用强化学习静默打牌，零气泡、零聊天</summary>
    Silent = 1,

    /// <summary>2. 零成本本地快捷战术信号：不调 LLM，由本地 RL 胜率与最优动作生成简短气泡</summary>
    LocalTacticalSignal = 2,

    /// <summary>3. 酒馆角色卡陪玩：绑定独立 SillyTavern 角色卡（支持跨局记忆、单聊与全队顺序接话）</summary>
    TavernPersona = 3,
}

public enum HumanTakeoverMode
{
    /// <summary>手动打牌（仅展示 RL 胜率分析与 Top-K 高亮）</summary>
    Manual = 0,

    /// <summary>半自动托管（仅自动代打战斗出牌；遇到选牌奖励/商店/火堆/事件自动停手交还玩家）</summary>
    SemiAutoCombatOnly = 1,

    /// <summary>全自动托管（战斗、路线、抓牌、商店、事件全程自动推进）</summary>
    FullAuto = 2,
}

public enum TeamPriorityMode
{
    /// <summary>尊重真人优先：地图与共享事件先等待真人投票并跟随，宝箱房先等真人挑完遗物</summary>
    RespectHumanFirst = 0,

    /// <summary>AI 独立算全队最优：所有 AI 座位直接按 RL 最高胜率即时决策</summary>
    AiTeamOptimal = 1,
}

public sealed class VirtualBotSlot
{
    [JsonPropertyName("bot_net_id")] public ulong BotNetId { get; set; }
    [JsonPropertyName("display_name")] public string DisplayName { get; set; } = "AI 搭子";
    [JsonPropertyName("character_entry")] public string CharacterEntry { get; set; } = "DEFECT"; // IRONCLAD | SILENT | DEFECT | NECROBINDER | REGENT | RANDOM
    [JsonPropertyName("interaction_mode")] public BotInteractionMode InteractionMode { get; set; } = BotInteractionMode.TavernPersona;
    [JsonPropertyName("tavern_card_id")] public string TavernCardId { get; set; } = "builtin_echo_defect";
    [JsonPropertyName("voice_id")] public string VoiceId { get; set; } = "zh_female_tsundere";
    [JsonPropertyName("public_avatar")] public string PublicAvatar { get; set; } = "";
    [JsonPropertyName("public_style")] public string PublicStyle { get; set; } = "";
    [JsonPropertyName("avatar_png_b64")] public string AvatarPngB64 { get; set; } = "";

    // Runtime transient telemetry (not serialized to disk)
    [JsonIgnore] public double LastPwin = 0.5;
    [JsonIgnore] public string LastBestActionLabel = "";
    [JsonIgnore] public CardModel? PlannedCard;
    [JsonIgnore] public Creature? PlannedTarget;
    [JsonIgnore] public double AimExpireAtSec;
}

/// <summary>Live card-drag or Bot pre-play aiming pointer displayed across all teammates' screens.</summary>
public sealed class LiveAimPointer
{
    public int Seat;
    public string CardTitle = "";
    public int HandIndex = -1;
    public int HandCount = -1;
    public string CardKey = "";
    public string CostText = "";
    public int CardTypeColor; // 0 = Attack(Red), 1 = Skill(Blue), 2 = Power(Gold), 3 = Potion/Other(Purple)
    public int TargetCreatureOrdinal = -1; // index into CombatState.Creatures, or -1 if using normalized screen pos / untargeted
    public float NormX = -1f;
    public float NormY = -1f;
    public bool IsBotPreview;
    public double ExpireAtSec;
}

/// <summary>
/// Central registry for 1..4 virtual AI teammates, per-seat colors, queued virtual potions, and live aiming pointers.
/// Virtual NetIds reside strictly in internal prefix 0x53504D41_54450000UL ("SPMATE\0\0") and never touch Steamworks APIs.
/// </summary>
public static class VirtualBotRegistry
{
    public const ulong VirtualIdPrefixMask = 0xFFFFFFFF_FFFF0000UL;
    public const ulong VirtualIdPrefixValue = 0x53504D41_54450000UL;

    public static readonly string[] SupportedCharacterEntries =
    {
        "IRONCLAD",
        "SILENT",
        "DEFECT",
        "NECROBINDER",
        "REGENT",
        "RANDOM",
    };

    private static readonly object s_lock = new object();
    private static readonly List<VirtualBotSlot> s_bots = new List<VirtualBotSlot>(4);
    private static readonly HashSet<PotionModel> s_queuedVirtualPotions = new HashSet<PotionModel>(ReferenceEqualityComparer.Instance);
    private static readonly LiveAimPointer?[] s_aimPointers = new LiveAimPointer?[4];

    public static event Action? RosterChanged;

    public static bool IsVirtualBotNetId(ulong netId) =>
        (netId & VirtualIdPrefixMask) == VirtualIdPrefixValue && (netId & 0xFFFFUL) is >= 1 and <= 8;

    public static Color GetSeatColor(int seat) => seat switch
    {
        0 => new Color(0.95f, 0.42f, 0.38f, 1.0f), // 1P Coral Red
        1 => new Color(0.32f, 0.75f, 1.00f, 1.0f), // 2P Sky Blue
        2 => new Color(1.00f, 0.80f, 0.26f, 1.0f), // 3P Amber Gold
        3 => new Color(0.76f, 0.48f, 1.00f, 1.0f), // 4P Violet Purple
        _ => new Color(0.75f, 0.82f, 0.90f, 1.0f),
    };

    public static string GetCharacterChineseName(string? entry) => (entry ?? "").Trim().ToUpperInvariant() switch
    {
        "IRONCLAD" => "铁甲战士",
        "SILENT" => "静默猎手",
        "DEFECT" => "故障机器人",
        "NECROBINDER" => "亡灵契约师",
        "REGENT" => "王权统帅",
        "RANDOM" => "随机职业",
        _ => string.IsNullOrWhiteSpace(entry) ? "未知职业" : entry!,
    };

    public static IReadOnlyList<VirtualBotSlot> GetBotsSnapshot()
    {
        lock (s_lock)
        {
            return s_bots.ToArray();
        }
    }

    public static int Count
    {
        get { lock (s_lock) return s_bots.Count; }
    }

    public static VirtualBotSlot? GetByNetId(ulong netId)
    {
        lock (s_lock)
        {
            for (int i = 0; i < s_bots.Count; i++)
            {
                if (s_bots[i].BotNetId == netId) return s_bots[i];
            }
            return null;
        }
    }

    public static VirtualBotSlot? GetBotForSeat(RunState? run, int seat)
    {
        if (run == null || seat < 0 || seat >= run.Players.Count) return null;
        return GetByNetId(run.Players[seat].NetId);
    }

    public static bool IsBotSeat(RunState? run, int seat) =>
        run != null && seat >= 0 && seat < run.Players.Count && IsVirtualBotNetId(run.Players[seat].NetId);

    public static string GetSeatDisplayName(RunState? run, int seat)
    {
        if (run == null || seat < 0 || seat >= run.Players.Count) return $"{seat + 1}P";
        Player p = run.Players[seat];
        VirtualBotSlot? bot = GetByNetId(p.NetId);
        if (bot != null) return bot.DisplayName;
        try
        {
            string n = MegaCrit.Sts2.Core.Platform.PlatformUtil.GetPlayerName(
                RunManager.Instance?.NetService?.Platform ?? MegaCrit.Sts2.Core.Platform.PlatformType.None,
                p.NetId);
            if (!string.IsNullOrWhiteSpace(n)) return n;
        }
        catch { }
        return $"玩家 {seat + 1}P";
    }

    public static VirtualBotSlot AddOrCreateNextBot(
        string? displayName = null,
        string characterEntry = "DEFECT",
        BotInteractionMode mode = BotInteractionMode.TavernPersona,
        string tavernCardId = "builtin_echo_defect",
        string voiceId = "zh_female_tsundere",
        string avatarB64 = "")
    {
        VirtualBotSlot created;
        lock (s_lock)
        {
            ulong nextIndex = 1;
            while (s_bots.Exists(b => b.BotNetId == (VirtualIdPrefixValue | nextIndex)) && nextIndex <= 4)
            {
                nextIndex++;
            }
            ulong id = VirtualIdPrefixValue | nextIndex;
            string defaultName = nextIndex switch
            {
                1 => "艾可",
                2 => "卡恩",
                3 => "薇尔",
                _ => "奥蕾莉亚",
            };
            string defaultCard = nextIndex switch
            {
                1 => "builtin_echo_defect",
                2 => "builtin_kahn_ironclad",
                3 => "builtin_vale_silent",
                _ => "builtin_aurelia_regent",
            };
            string defaultChar = nextIndex switch
            {
                1 => "DEFECT",
                2 => "IRONCLAD",
                3 => "SILENT",
                _ => "REGENT",
            };
            string defaultVoice = nextIndex switch
            {
                1 => "zh_female_tsundere",
                2 => "zh_male_steady",
                3 => "zh_female_cool",
                _ => "zh_female_noble",
            };
            created = new VirtualBotSlot
            {
                BotNetId = id,
                DisplayName = string.IsNullOrWhiteSpace(displayName) ? defaultName : displayName!.Trim(),
                CharacterEntry = string.IsNullOrWhiteSpace(characterEntry) ? defaultChar : characterEntry.Trim().ToUpperInvariant(),
                InteractionMode = mode,
                TavernCardId = mode == BotInteractionMode.Silent ? "" : string.IsNullOrWhiteSpace(tavernCardId) ? defaultCard : tavernCardId,
                VoiceId = mode == BotInteractionMode.Silent ? "" : string.IsNullOrWhiteSpace(voiceId) ? defaultVoice : voiceId,
                AvatarPngB64 = avatarB64 ?? "",
            };
            s_bots.Add(created);
        }
        RosterChanged?.Invoke();
        return created;
    }

    public static bool InUse(string cardId, ulong except) =>
        cardId.Length > 0 && System.Linq.Enumerable.Any(GetBotsSnapshot(), b => b.BotNetId != except
            && b.InteractionMode == BotInteractionMode.TavernPersona && b.TavernCardId == cardId);

    public static VirtualBotSlot? Configure(ulong id, string hero, string card, string name)
    {
        if (!VirtualLobbyInjector.CanEditBots() || Array.IndexOf(SupportedCharacterEntries, hero) < 0 ||
            InUse(card, id) || (card != "" && string.IsNullOrWhiteSpace(name))) return null;
        var mode = card == "" ? BotInteractionMode.Silent : BotInteractionMode.TavernPersona;
        string display = card == "" ? GetCharacterChineseName(hero) + " Bot" : name;
        if (id == 0)
        {
            if (!VirtualLobbyInjector.CanAddBot()) return null;
            return AddOrCreateNextBot(display, hero, mode, card, "");
        }
        var slot = GetByNetId(id);
        if (slot == null) return null;
        slot.CharacterEntry = hero;
        slot.DisplayName = display;
        slot.InteractionMode = mode;
        if (slot.TavernCardId != card) { slot.AvatarPngB64 = ""; slot.VoiceId = ""; slot.PublicAvatar = slot.PublicStyle = ""; }
        slot.TavernCardId = card;
        NotifyRosterUpdated();
        return slot;
    }

    public static bool RemoveBot(ulong botNetId)
    {
        bool removed;
        lock (s_lock)
        {
            removed = s_bots.RemoveAll(b => b.BotNetId == botNetId) > 0;
        }
        if (removed) RosterChanged?.Invoke();
        return removed;
    }

    public static void ClearAllBots()
    {
        lock (s_lock)
        {
            s_bots.Clear();
            s_queuedVirtualPotions.Clear();
            Array.Clear(s_aimPointers);
        }
        RosterChanged?.Invoke();
    }

    public static void ReplaceRoster(IEnumerable<VirtualBotSlot> slots)
    {
        lock (s_lock)
        {
            s_bots.Clear();
            foreach (VirtualBotSlot s in slots)
            {
                if (IsVirtualBotNetId(s.BotNetId) && s_bots.Count < 4)
                {
                    s_bots.Add(s);
                }
            }
        }
        RosterChanged?.Invoke();
    }

    public static void NotifyRosterUpdated() => RosterChanged?.Invoke();

    // ---- Virtual seat potion queue flag ----

    public static void MarkPotionQueued(PotionModel potion)
    {
        lock (s_lock) s_queuedVirtualPotions.Add(potion);
    }

    public static bool IsPotionQueued(PotionModel potion)
    {
        lock (s_lock)
        {
            if (!s_queuedVirtualPotions.Contains(potion)) return false;
            if (potion.HasBeenRemovedFromState || potion._owner == null || potion._owner.GetPotionSlotIndex(potion) < 0)
            {
                s_queuedVirtualPotions.Remove(potion);
                return false;
            }
            return true;
        }
    }

    // ---- Live Card Aiming Pointers (Human Drag + Bot Pre-Play) ----

    public static void SetAimPointer(int seat, LiveAimPointer? ptr)
    {
        if ((uint)seat >= 4u) return;
        lock (s_lock)
        {
            s_aimPointers[seat] = ptr;
        }
    }

    public static LiveAimPointer? GetAimPointer(int seat, double nowSec)
    {
        if ((uint)seat >= 4u) return null;
        lock (s_lock)
        {
            LiveAimPointer? p = s_aimPointers[seat];
            if (p != null && nowSec > p.ExpireAtSec)
            {
                s_aimPointers[seat] = null;
                return null;
            }
            return p;
        }
    }
}
