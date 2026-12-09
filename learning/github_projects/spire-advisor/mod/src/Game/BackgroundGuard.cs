using System;
using System.Collections.Generic;
using System.Reflection;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Nodes;

namespace SpireAdvisor.Game;

/// <summary>
/// Optional background keep-alive guard: when active (only while Auto-Play is running and background_keep_alive is true),
/// prevents STS2's NBackgroundModeHandler from throttling FPS and NMuteInBackgroundHandler from muting game audio when
/// the game window loses focus. Never mutates SettingsSave or PrefsSave on disk.
/// </summary>
public static class BackgroundGuard
{
    public static int PatchCount { get; private set; }
    public static bool Active { get; private set; }

    private static readonly List<WeakReference<NBackgroundModeHandler>> BgHandlers = new();
    private static readonly List<WeakReference<NMuteInBackgroundHandler>> MuteHandlers = new();

    private static readonly MethodInfo? ExitBgMethod = AccessTools.Method(typeof(NBackgroundModeHandler), "ExitBackgroundMode");
    private static readonly MethodInfo? UnmuteMethod = AccessTools.Method(typeof(NMuteInBackgroundHandler), "Unmute");

    public static void Install(Harmony h)
    {
        int n = 0;
        try
        {
            MethodInfo? enterBg = AccessTools.Method(typeof(NBackgroundModeHandler), "EnterBackgroundMode");
            if (enterBg != null)
            {
                h.Patch(enterBg, prefix: new HarmonyMethod(typeof(BackgroundGuard), nameof(OnEnterBackgroundMode)));
                n++;
            }
        }
        catch (Exception e)
        {
            Log.Warn("BackgroundGuard EnterBackgroundMode patch failed: " + e.Message);
        }
        try
        {
            MethodInfo? mute = AccessTools.Method(typeof(NMuteInBackgroundHandler), "Mute");
            if (mute != null)
            {
                h.Patch(mute, prefix: new HarmonyMethod(typeof(BackgroundGuard), nameof(OnMuteInBackground)));
                n++;
            }
        }
        catch (Exception e)
        {
            Log.Warn("BackgroundGuard Mute patch failed: " + e.Message);
        }
        PatchCount = n;
    }

    public static void SetActive(bool active)
    {
        if (Active == active)
        {
            return;
        }
        Active = active;
        Log.Info($"background guard -> {(active ? "ON (full FPS + audio kept in background)" : "OFF (vanilla focus behavior)")}");
        if (active)
        {
            RestoreForegroundStateNow();
        }
    }

    private static bool OnEnterBackgroundMode(NBackgroundModeHandler __instance)
    {
        Track(BgHandlers, __instance);
        return !Active;
    }

    private static bool OnMuteInBackground(NMuteInBackgroundHandler __instance)
    {
        Track(MuteHandlers, __instance);
        return !Active;
    }

    public static void RestoreForegroundStateNow()
    {
        try
        {
            Node? searchRoot = (Engine.GetMainLoop() as SceneTree)?.Root;
            if (searchRoot == null && NGame.Instance != null && GodotObject.IsInstanceValid(NGame.Instance))
            {
                searchRoot = NGame.Instance;
            }
            if (searchRoot != null && GodotObject.IsInstanceValid(searchRoot))
            {
                foreach (NBackgroundModeHandler h in Assist.FindAll<NBackgroundModeHandler>(searchRoot))
                {
                    Track(BgHandlers, h);
                }
                foreach (NMuteInBackgroundHandler m in Assist.FindAll<NMuteInBackgroundHandler>(searchRoot))
                {
                    Track(MuteHandlers, m);
                }
            }

            if (ExitBgMethod != null)
            {
                foreach (NBackgroundModeHandler h in LiveInstances(BgHandlers))
                {
                    try { ExitBgMethod.Invoke(h, null); } catch { }
                }
            }
            if (UnmuteMethod != null)
            {
                foreach (NMuteInBackgroundHandler m in LiveInstances(MuteHandlers))
                {
                    try { UnmuteMethod.Invoke(m, null); } catch { }
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("background guard restore failed: " + e.Message);
        }
    }

    private static void Track<T>(List<WeakReference<T>> list, T instance) where T : GodotObject
    {
        for (int i = list.Count - 1; i >= 0; i--)
        {
            if (!list[i].TryGetTarget(out T? existing) || !GodotObject.IsInstanceValid(existing))
            {
                list.RemoveAt(i);
            }
            else if (ReferenceEquals(existing, instance))
            {
                return;
            }
        }
        list.Add(new WeakReference<T>(instance));
    }

    private static List<T> LiveInstances<T>(List<WeakReference<T>> list) where T : GodotObject
    {
        List<T> result = new();
        for (int i = list.Count - 1; i >= 0; i--)
        {
            if (list[i].TryGetTarget(out T? inst) && GodotObject.IsInstanceValid(inst))
            {
                result.Add(inst);
            }
            else
            {
                list.RemoveAt(i);
            }
        }
        return result;
    }
}
