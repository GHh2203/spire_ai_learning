using System;
using System.IO;

namespace SpireAdvisor;

/// <summary>The mod's own log file (user data dir/SpireAdvisor/advisor.log) and the game's console.</summary>
public static class Log
{
    private static readonly object _lock = new();
    private static StreamWriter? _w;

    public static string Dir = "";

    public static void Open(string dir)
    {
        lock (_lock)
        {
            try
            {
                Dir = dir;
                Directory.CreateDirectory(dir);
                _w?.Dispose();
                _w = new StreamWriter(Path.Combine(dir, "advisor.log"), append: true) { AutoFlush = true };
            }
            catch (Exception e)
            {
                try { Console.WriteLine("[SpireAdvisor] ERROR Log.Open failed: " + e.Message); } catch { }
            }
        }
    }

    public static void Info(string s) => Write("INFO", s);

    public static void Warn(string s) => Write("WARN", s);

    public static void Error(string s) => Write("ERROR", s);

    private static void Write(string level, string s)
    {
        string line = DateTime.Now.ToString("HH:mm:ss.fff") + " " + level + " " + s;
        lock (_lock)
        {
            try
            {
                _w?.WriteLine(line);
            }
            catch
            {
                // Never crash a main or background thread due to file I/O contention.
            }
            try
            {
                Console.WriteLine("[SpireAdvisor] " + line);
            }
            catch
            {
                // Ignore console errors.
            }
        }
    }
}
