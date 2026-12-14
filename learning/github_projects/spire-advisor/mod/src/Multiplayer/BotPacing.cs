namespace SpireAdvisor.Multiplayer;

// Keep a single decision budget when other seats continuously change the observation.
internal sealed class BotPacing
{
    private double _started, _ready;
    public double Begin(double now, bool sameDecision, int delay)
    {
        if (!sameDecision) { _started = now; _ready = now + delay; }
        return _ready;
    }
    public bool Expired(double now, double requested) => now - requested >= 1400;
    public bool Starved(double now) => now - _started >= 2400;
    public static bool CanVote(int sentGen, int sentFloor, double retryAt, int gen, int floor, double now)
        => sentGen != gen || sentFloor != floor || now >= retryAt;
}
