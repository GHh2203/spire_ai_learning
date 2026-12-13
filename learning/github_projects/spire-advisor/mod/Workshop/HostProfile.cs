namespace SpireHost.Engine;

// The optional native CPU profiler is for the training host only.
internal static class HostProfile
{
    public static readonly bool On = false;
    public static string[] EncNames = System.Array.Empty<string>();
    public static void EncLapStart() { }
    public static void EncLap(int section) { }
}
