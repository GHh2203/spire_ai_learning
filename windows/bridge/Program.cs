using System.Text.Json.Nodes;
using SpireAdvisor.Net;

// Keep stdout reserved for the test protocol even if SpireAdvisor emits a log line.
var wire = Console.Out;
Console.SetOut(Console.Error);
using var client = new AdvisorClient("127.0.0.1", int.Parse(args[0]));
if (!SpinWait.SpinUntil(() => client.Connected, 15000))
    throw new TimeoutException("AdvisorClient handshake: " + client.Status);
var generation = client.ConnectGeneration;
wire.WriteLine(client.Hello!.ToJsonString());
long serial = 0;
while (Console.ReadLine() is string line)
{
    var packet = JsonNode.Parse(line)!.AsObject();
    var pending = new Dictionary<int, long>();
    foreach (var item in packet["requests"]!.AsArray())
    {
        var req = new Request {
            Serial = ++serial, Header = item!["header"]!.AsObject(),
            Frame = Convert.FromBase64String(item["frame"]!.GetValue<string>())
        };
        int seat = req.Header["seat"]!.GetValue<int>();
        pending.Add(seat, serial);
        if (seat == 0) client.Post(req);
        else client.PostSeat(seat, req);
    }
    var replies = new JsonObject();
    var until = Environment.TickCount64 + 30000;
    while (pending.Count > 0)
    {
        if (client.ConnectGeneration != generation || !client.Connected)
            throw new IOException("Unexpected reconnect: " + client.Status);
        if (Environment.TickCount64 > until) throw new TimeoutException("Timed out awaiting response");
        foreach (var seat in pending.Keys.ToArray())
        {
            long got;
            var reply = seat == 0 ? client.TakeReply(out got) : client.TakeSeatReply(seat, out got);
            if (reply == null) continue;
            if (got != pending[seat]) throw new IOException("Wrong response serial");
            if (reply["ok"]!.GetValue<bool>() && reply["seat"]!.GetValue<int>() != seat)
                throw new IOException("Wrong response seat");
            replies[seat.ToString()] = reply;
            pending.Remove(seat);
        }
        if (pending.Count > 0) Thread.Sleep(1);
    }
    wire.WriteLine(replies.ToJsonString());
}
