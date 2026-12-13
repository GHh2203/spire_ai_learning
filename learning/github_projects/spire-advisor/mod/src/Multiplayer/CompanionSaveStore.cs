using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Text.Json.Serialization;
using MegaCrit.Sts2.Core.Runs;

namespace SpireAdvisor.Multiplayer;

public sealed class CompanionSaveData
{
    [JsonPropertyName("total_floor")] public int TotalFloor { get; set; }
    [JsonPropertyName("act_index")] public int ActIndex { get; set; }
    [JsonPropertyName("ascension")] public int Ascension { get; set; }
    [JsonPropertyName("player_count")] public int PlayerCount { get; set; }
    [JsonPropertyName("saved_at_utc")] public string SavedAtUtc { get; set; } = "";
    [JsonPropertyName("bots")] public List<VirtualBotSlot> Bots { get; set; } = new List<VirtualBotSlot>();
    [JsonPropertyName("recent_chat_lines")] public List<string> RecentChatLines { get; set; } = new List<string>();
}

/// <summary>
/// Persists virtual AI teammate roster, SillyTavern persona bindings, and recent run chat lines alongside
/// mid-run saves (stored in SpireAdvisor's DataDir so vanilla save files and Steam Cloud hashes stay 100% untouched).
/// When the player clicks Continue Run, matching virtual Bot NetIds are restored automatically.
/// </summary>
public static class CompanionSaveStore
{
    private static readonly JsonSerializerOptions JsonOpts = new JsonSerializerOptions { WriteIndented = true };

    private static string SaveFilePath =>
        Path.Combine(string.IsNullOrEmpty(Entry.DataDir) ? "." : Entry.DataDir, "SpireMate.run_companion.json");

    public static void SaveForActiveRun(RunState? run, IReadOnlyList<string>? recentChatLines = null)
    {
        if (run == null) return;
        IReadOnlyList<VirtualBotSlot> bots = VirtualBotRegistry.GetBotsSnapshot();
        if (bots.Count == 0) return;

        try
        {
            CompanionSaveData data = new CompanionSaveData
            {
                TotalFloor = run.TotalFloor,
                ActIndex = run.CurrentActIndex,
                Ascension = run.AscensionLevel,
                PlayerCount = run.Players.Count,
                SavedAtUtc = DateTime.UtcNow.ToString("O"),
                Bots = new List<VirtualBotSlot>(bots),
            };
            if (recentChatLines != null)
            {
                int start = Math.Max(0, recentChatLines.Count - 20);
                for (int i = start; i < recentChatLines.Count; i++)
                {
                    data.RecentChatLines.Add(recentChatLines[i]);
                }
            }
            string path = SaveFilePath;
            string? dir = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            string tmp = path + ".tmp";
            File.WriteAllText(tmp, JsonSerializer.Serialize(data, JsonOpts));
            File.Move(tmp, path, overwrite: true);
        }
        catch (Exception e)
        {
            Log.Warn("CompanionSaveStore save skipped: " + e.Message);
        }
    }

    public static CompanionSaveData? TryRestoreForRun(RunState? run)
    {
        if (run == null) return null;
        bool hasAnyVirtualId = false;
        for (int i = 0; i < run.Players.Count; i++)
        {
            if (VirtualBotRegistry.IsVirtualBotNetId(run.Players[i].NetId))
            {
                hasAnyVirtualId = true;
                break;
            }
        }
        if (!hasAnyVirtualId) return null;
        if (VirtualBotRegistry.Count > 0) return null; // already populated

        string path = SaveFilePath;
        if (!File.Exists(path)) return null;
        try
        {
            CompanionSaveData? loaded = JsonSerializer.Deserialize<CompanionSaveData>(File.ReadAllText(path));
            if (loaded != null && loaded.Bots.Count > 0)
            {
                VirtualBotRegistry.ReplaceRoster(loaded.Bots);
                Log.Info($"CompanionSaveStore restored {loaded.Bots.Count} virtual AI teammate(s) for resumed run");
                return loaded;
            }
        }
        catch (Exception e)
        {
            Log.Warn("CompanionSaveStore restore failed: " + e.Message);
        }
        return null;
    }

    public static CompanionSaveData? TryRestoreForLoadedLobby(IReadOnlyList<MegaCrit.Sts2.Core.Saves.Runs.SerializablePlayer>? players)
    {
        if (players == null) return null;
        bool hasAnyVirtualId = false;
        for (int i = 0; i < players.Count; i++)
        {
            if (VirtualBotRegistry.IsVirtualBotNetId(players[i].NetId))
            {
                hasAnyVirtualId = true;
                break;
            }
        }
        if (!hasAnyVirtualId || VirtualBotRegistry.Count > 0) return null;
        string path = SaveFilePath;
        if (!File.Exists(path)) return null;
        try
        {
            CompanionSaveData? loaded = JsonSerializer.Deserialize<CompanionSaveData>(File.ReadAllText(path));
            if (loaded != null && loaded.Bots.Count > 0)
            {
                VirtualBotRegistry.ReplaceRoster(loaded.Bots);
                Log.Info($"CompanionSaveStore restored {loaded.Bots.Count} virtual AI teammate(s) for LoadRunLobby");
                return loaded;
            }
        }
        catch (Exception e)
        {
            Log.Warn("CompanionSaveStore lobby restore failed: " + e.Message);
        }
        return null;
    }

    public static void ClearActiveRunSave()
    {
        try
        {
            string path = SaveFilePath;
            if (File.Exists(path)) File.Delete(path);
        }
        catch { }
    }
}
