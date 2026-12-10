using System;
using System.IO;
using System.Runtime.InteropServices;
using System.Text.Json;
using SpireHost.Boot;

namespace SpireHost.Driver;

/// <summary>
/// Opt-in, 100% read-only per-episode JSONL telemetry writer (--dread-telemetry FILE).
/// On Linux (x64/arm64), opens the target directly with POSIX O_WRONLY|O_CREAT|O_APPEND|O_CLOEXEC,
/// serializes concurrent multi-process writers with flock(LOCK_EX), and writes the full UTF-8 line
/// before unlocking and closing. (.NET's FileStream(FileMode.Append) omits O_APPEND on Linux and
/// relies on userspace lseek(SEEK_END), which races across concurrent host processes.)
/// </summary>
public static class DreadTelemetry
{
    private static readonly JsonSerializerOptions s_compact = new JsonSerializerOptions { WriteIndented = false };

    // Linux asm-generic / x86_64 / arm64 constants (Linux x86_64 / arm64).
    private const int LinuxOWronly = 0x1;
    private const int LinuxOCreat = 0x40;
    private const int LinuxOAppend = 0x400;
    private const int LinuxOCloexec = 0x80000;
    private const int LinuxMode0666 = 0x1B6;
    private const int LinuxLockEx = 2;
    private const int LinuxLockUn = 8;
    private const int LinuxEintr = 4;

    [DllImport("libc", EntryPoint = "open", SetLastError = true)]
    private static extern int LinuxOpen([MarshalAs(UnmanagedType.LPUTF8Str)] string pathname, int flags, int mode);

    [DllImport("libc", EntryPoint = "flock", SetLastError = true)]
    private static extern int LinuxFlock(int fd, int operation);

    [DllImport("libc", EntryPoint = "write", SetLastError = true)]
    private static extern nint LinuxWrite(int fd, IntPtr buf, nuint count);

    [DllImport("libc", EntryPoint = "close", SetLastError = true)]
    private static extern int LinuxClose(int fd);

    private static void AppendLinuxAtomic(string full, byte[] line)
    {
        int fd = -1;
        bool locked = false;
        GCHandle pin = default;
        try
        {
            while (true)
            {
                fd = LinuxOpen(full, LinuxOWronly | LinuxOCreat | LinuxOAppend | LinuxOCloexec, LinuxMode0666);
                if (fd >= 0)
                {
                    break;
                }
                int err = Marshal.GetLastPInvokeError();
                if (err == LinuxEintr)
                {
                    continue;
                }
                throw new IOException($"open(O_APPEND) failed for {full} with errno={err}");
            }

            while (true)
            {
                if (LinuxFlock(fd, LinuxLockEx) == 0)
                {
                    locked = true;
                    break;
                }
                int err = Marshal.GetLastPInvokeError();
                if (err == LinuxEintr)
                {
                    continue;
                }
                throw new IOException($"flock(LOCK_EX) failed for {full} with errno={err}");
            }

            pin = GCHandle.Alloc(line, GCHandleType.Pinned);
            IntPtr basePtr = pin.AddrOfPinnedObject();
            int written = 0;
            while (written < line.Length)
            {
                nint n = LinuxWrite(fd, IntPtr.Add(basePtr, written), (nuint)(line.Length - written));
                if (n > 0)
                {
                    written += (int)n;
                    continue;
                }
                int err = Marshal.GetLastPInvokeError();
                if (n < 0 && err == LinuxEintr)
                {
                    continue;
                }
                throw new IOException($"write() failed for {full} (ret={n}, errno={err}) after {written}/{line.Length} bytes");
            }
        }
        finally
        {
            if (pin.IsAllocated)
            {
                pin.Free();
            }
            if (locked && fd >= 0)
            {
                _ = LinuxFlock(fd, LinuxLockUn);
            }
            if (fd >= 0)
            {
                _ = LinuxClose(fd);
            }
        }
    }

    public static void AppendJsonLineAtomic(string? path, object payload, string tag = "telemetry")
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }
        try
        {
            string full = Path.GetFullPath(path);
            string? dir = Path.GetDirectoryName(full);
            if (!string.IsNullOrEmpty(dir))
            {
                Directory.CreateDirectory(dir);
            }
            byte[] json = JsonSerializer.SerializeToUtf8Bytes(payload, s_compact);
            byte[] line = new byte[json.Length + 1];
            Buffer.BlockCopy(json, 0, line, 0, json.Length);
            line[json.Length] = (byte)'\n';
            if (OperatingSystem.IsLinux() && (RuntimeInformation.ProcessArchitecture is Architecture.X64 or Architecture.Arm64))
            {
                AppendLinuxAtomic(full, line);
            }
            else
            {
                using FileStream fs = new FileStream(full, FileMode.Append, FileAccess.Write, FileShare.ReadWrite);
                fs.Write(line, 0, line.Length);
            }
        }
        catch (Exception e)
        {
            HostLog.Error(tag + " write failed (" + path + "): " + e.Message);
        }
    }

    public static void Append(string? path, int episodeId, EpisodeResult result)
    {
        if (string.IsNullOrEmpty(path))
        {
            return;
        }
        bool isLoss = result.Outcome == EpisodeOutcome.Loss;
        AppendJsonLineAtomic(path, new
        {
            episode_id = episodeId,
            seed = result.Seed,
            characters = result.Characters,
            dread = result.Dread,
            ascension = result.Ascension,
            result = result.Outcome.ToString(),
            floor = result.TotalFloor,
            act_reached = result.ActIndex + 1,
            boss3_reached = result.Boss3Reached,
            death_floor = isLoss ? result.TotalFloor : (int?)null,
            death_room = isLoss ? result.FinalRoom : null,
            killer = isLoss ? result.Killer : null,
            domains = result.ActDomains,
            policy_decisions = result.Counters.PolicyDecisions,
        }, "dread-telemetry");
    }
}
