using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;

namespace SpireAdvisor.Net;

/// <summary>An inference request for advisor_server.py: JSON header + OBS frame bytes.</summary>
public sealed class Request
{
    public JsonObject Header = new JsonObject();
    public byte[] Frame = Array.Empty<byte>();
    public long Serial;
}

/// <summary>
/// Asynchronous TCP client for advisor_server.py, owned by one background thread so the game's main thread
/// never blocks on network I/O. New requests supersede unsent older ones; dropped or refused connections
/// retry automatically and increment <see cref="ConnectGeneration"/> on every fresh handshake.
/// </summary>
public sealed class AdvisorClient : IDisposable
{
    private readonly string _host;
    private readonly int _port;
    private readonly Thread _thread;
    private readonly object _lock = new object();
    private readonly AutoResetEvent _wake = new AutoResetEvent(false);
    private readonly AutoResetEvent _reconnectWake = new AutoResetEvent(false);
    private readonly CancellationTokenSource _disposeCts = new CancellationTokenSource();
    private TcpClient? _activeTcp;
    private Request? _pending;
    private JsonObject? _reply;
    private long _replySerial;
    private readonly Request?[] _seatPending = new Request?[4];
    private readonly JsonObject?[] _seatReplies = new JsonObject?[4];
    private readonly long[] _seatReplySerials = new long[4];
    private int _rrSeatCursor;
    private bool _preferSeat;
    private readonly Queue<(JsonObject Reply, Action<JsonObject> Callback)> _rpcCallbacks = new Queue<(JsonObject, Action<JsonObject>)>();
    private readonly Queue<Request> _controlQueue = new Queue<Request>();
    private readonly Queue<(long Serial, JsonObject Reply)> _controlReplies = new Queue<(long, JsonObject)>();
    private volatile JsonObject? _hello;
    private int _connectGeneration;
    private volatile bool _stop;
    private int _disposed;

    public volatile bool Connected;
    public int ConnectGeneration => Volatile.Read(ref _connectGeneration);
    public volatile string Status = "";
    public JsonObject? Hello
    {
        get => _hello;
        private set => _hello = value;
    }

    public AdvisorClient(string host, int port)
    {
        _host = host;
        _port = port;
        _thread = new Thread(Run) { IsBackground = true, Name = "SpireAdvisor.net" };
        _thread.Start();
    }

    public void Post(Request r)
    {
        if (_stop) return;
        lock (_lock)
        {
            _pending = r;
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>Posts an RL inference request for remote/virtual seat 0..3 without clobbering the local player's request.</summary>
    public void PostSeat(int seat, Request r)
    {
        if (_stop || (uint)seat >= 4u) return;
        lock (_lock)
        {
            _seatPending[seat] = r;
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    public JsonObject? TakeSeatReply(int seat, out long serial)
    {
        serial = 0;
        if ((uint)seat >= 4u) return null;
        lock (_lock)
        {
            JsonObject? r = _seatReplies[seat];
            serial = _seatReplySerials[seat];
            _seatReplies[seat] = null;
            return r;
        }
    }

    /// <summary>
    /// Executes a SpireMate LLM / Tavern / Voice RPC on a separate short-lived TCP connection to advisor_server.py
    /// so multi-second LLM / STT / TTS calls never stall 30ms RL combat inference. Callback is drained on the main thread.
    /// </summary>
    public void PostSpireMateRpc(JsonObject header, byte[]? payload, Action<JsonObject> onMainThreadReply, int? localPort = null)
    {
        if (header["op"]?.GetValue<string>() == "spmt_private_chat" && localPort == null)
            throw new InvalidOperationException("Private chat requires a local companion port.");
        if (_stop) return;
        byte[] body = payload ?? Array.Empty<byte>();
        System.Threading.Tasks.Task.Run(() =>
        {
            JsonObject result;
            try
            {
                using TcpClient rpcTcp = new TcpClient { NoDelay = true };
                if (localPort.HasValue) rpcTcp.Connect(System.Net.IPAddress.Loopback, localPort.Value);
                else rpcTcp.Connect(_host.Trim(), _port);
                using NetworkStream ns = rpcTcp.GetStream();
                ns.ReadTimeout = 45000;
                ns.WriteTimeout = 15000;
                result = Exchange(ns, header, body);
            }
            catch (Exception ex)
            {
                result = new JsonObject
                {
                    ["ok"] = false,
                    ["error"] = ex.Message,
                };
            }
            lock (_lock)
            {
                if (!_stop && _rpcCallbacks.Count < 64)
                {
                    _rpcCallbacks.Enqueue((result, onMainThreadReply));
                }
            }
        });
    }

    /// <summary>Drains completed SpireMate RPC callbacks on the Godot main thread.</summary>
    public void PumpSpireMateCallbacks()
    {
        while (true)
        {
            (JsonObject Reply, Action<JsonObject> Callback) item;
            lock (_lock)
            {
                if (_rpcCallbacks.Count == 0) return;
                item = _rpcCallbacks.Dequeue();
            }
            try
            {
                item.Callback(item.Reply);
            }
            catch (Exception e)
            {
                Log.Warn("SpireMate RPC callback error: " + e.Message);
            }
        }
    }

    /// <summary>Queues a control request (list_models / select_model) that is never superseded by inference frames.</summary>
    public void PostControl(Request r)
    {
        if (_stop) return;
        lock (_lock)
        {
            if (_controlQueue.Count < 16)
            {
                _controlQueue.Enqueue(r);
            }
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>Signals the client to exit reconnect backoff early and attempt reconnecting immediately.</summary>
    public void WakeReconnect()
    {
        if (_stop) return;
        try { _reconnectWake.Set(); } catch (ObjectDisposedException) { }
    }

    /// <summary>The newest reply not taken yet, with the serial of its request.</summary>
    public JsonObject? TakeReply(out long serial)
    {
        lock (_lock)
        {
            JsonObject? r = _reply;
            serial = _replySerial;
            _reply = null;
            return r;
        }
    }

    /// <summary>Dequeues the next control reply (list_models / select_model), or null when empty.</summary>
    public JsonObject? TakeControlReply(out long serial)
    {
        lock (_lock)
        {
            if (_controlReplies.Count == 0)
            {
                serial = 0;
                return null;
            }
            var item = _controlReplies.Dequeue();
            serial = item.Serial;
            return item.Reply;
        }
    }

    private void Run()
    {
        while (!_stop)
        {
            try
            {
                if (string.IsNullOrWhiteSpace(_host) || _port <= 0 || _port > 65535)
                {
                    throw new InvalidDataException($"invalid server endpoint '{_host}:{_port}'");
                }

                using TcpClient tcp = new TcpClient { NoDelay = true };
                lock (_lock)
                {
                    if (_stop) break;
                    _activeTcp = tcp;
                }
                try
                {
                    using CancellationTokenSource connectCts = CancellationTokenSource.CreateLinkedTokenSource(_disposeCts.Token);
                    connectCts.CancelAfter(5000);
                    tcp.ConnectAsync(_host.Trim(), _port, connectCts.Token).AsTask().GetAwaiter().GetResult();

                    using NetworkStream s = tcp.GetStream();
                    s.ReadTimeout = 90000;
                    s.WriteTimeout = 10000;

                    JsonObject helloReq = new JsonObject
                    {
                        ["op"] = "hello",
                        ["client"] = "SpireAdvisor/" + Entry.Version,
                    };
                    JsonObject hello = Exchange(s, helloReq, Array.Empty<byte>());

                    // Discard stale pre-connect inference and control requests so CheckReconnect() always
                    // applies Hello's reset_flags and re-syncs saved model selection cleanly.
                    lock (_lock)
                    {
                        _pending = null;
                        _reply = null;
                        Array.Clear(_seatPending);
                        Array.Clear(_seatReplies);
                        _controlQueue.Clear();
                        _controlReplies.Clear();
                    }

                    // Publish Hello and Connected BEFORE incrementing ConnectGeneration (full memory barrier)
                    // so main-thread observers never see a new generation while Connected is still false.
                    Hello = hello;
                    Status = "";
                    Connected = true;
                    Interlocked.Increment(ref _connectGeneration);

                    while (!_stop)
                    {
                        Request? r = null;
                        bool isControl = false;
                        int targetSeatSlot = -1;
                        lock (_lock)
                        {
                            if (_controlQueue.Count > 0)
                            {
                                r = _controlQueue.Dequeue();
                                isControl = true;
                            }
                            else if (_pending != null && (!_preferSeat || !Array.Exists(_seatPending, seat => seat != null)))
                            {
                                _preferSeat = true;
                                r = _pending;
                                _pending = null;
                            }
                            else
                            {
                                for (int k = 0; k < 4; k++)
                                {
                                    int sIdx = (_rrSeatCursor + k) & 3;
                                    if (_seatPending[sIdx] != null)
                                    {
                                        r = _seatPending[sIdx];
                                        _seatPending[sIdx] = null;
                                        targetSeatSlot = sIdx;
                                        _preferSeat = false;
                                        _rrSeatCursor = (sIdx + 1) & 3;
                                        break;
                                    }
                                }
                            }
                        }
                        if (r == null)
                        {
                            if (tcp.Client.Poll(0, SelectMode.SelectRead) && tcp.Client.Available == 0)
                            {
                                throw new IOException("server closed idle connection");
                            }
                            _wake.WaitOne(250);
                            continue;
                        }
                        JsonObject reply = Exchange(s, r.Header, r.Frame);
                        lock (_lock)
                        {
                            if (isControl)
                            {
                                _controlReplies.Enqueue((r.Serial, reply));
                            }
                            else if (targetSeatSlot >= 0)
                            {
                                _seatReplies[targetSeatSlot] = reply;
                                _seatReplySerials[targetSeatSlot] = r.Serial;
                            }
                            else
                            {
                                _reply = reply;
                                _replySerial = r.Serial;
                            }
                        }
                    }
                }
                finally
                {
                    lock (_lock)
                    {
                        if (ReferenceEquals(_activeTcp, tcp))
                        {
                            _activeTcp = null;
                        }
                    }
                }
            }
            catch (Exception e) when (e is IOException or SocketException or JsonException or InvalidDataException or ObjectDisposedException or OperationCanceledException)
            {
                Connected = false;
                if (_stop) break;
                Status = e is OperationCanceledException ? "connection timed out" : e.Message;
                WaitBackoff(3000);
            }
            catch (Exception e)
            {
                Connected = false;
                if (_stop) break;
                Log.Error("advisor client unexpected error: " + e);
                Status = e.Message;
                WaitBackoff(3000);
            }
        }
        Connected = false;
    }

    private void WaitBackoff(int ms)
    {
        if (_stop) return;
        try { _reconnectWake.WaitOne(ms); } catch (ObjectDisposedException) { }
    }

    private static JsonObject Exchange(NetworkStream s, JsonObject header, byte[] frame)
    {
        byte[] json = Encoding.UTF8.GetBytes(header.ToJsonString());
        byte[] msg = new byte[8 + json.Length + frame.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(0, 4), (uint)(4 + json.Length + frame.Length));
        BinaryPrimitives.WriteUInt32LittleEndian(msg.AsSpan(4, 4), (uint)json.Length);
        json.CopyTo(msg, 8);
        frame.CopyTo(msg, 8 + json.Length);
        s.Write(msg);
        byte[] len = ReadExactly(s, 4);
        int n = (int)BinaryPrimitives.ReadUInt32LittleEndian(len);
        if (n <= 0 || n > 64 << 20)
        {
            throw new InvalidDataException("bad reply length " + n);
        }
        JsonNode? node = JsonNode.Parse(ReadExactly(s, n));
        return node as JsonObject ?? throw new InvalidDataException("reply is not a JSON object");
    }

    private static byte[] ReadExactly(NetworkStream s, int n)
    {
        byte[] b = new byte[n];
        int got = 0;
        while (got < n)
        {
            int k = s.Read(b, got, n - got);
            if (k <= 0)
            {
                throw new IOException("server closed the connection");
            }
            got += k;
        }
        return b;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        _stop = true;
        try { _disposeCts.Cancel(); } catch { }
        TcpClient? tcp;
        lock (_lock)
        {
            tcp = _activeTcp;
        }
        try { tcp?.Close(); } catch { }
        try { _wake.Set(); } catch { }
        try { _reconnectWake.Set(); } catch { }

        bool joined = false;
        try
        {
            if (Thread.CurrentThread != _thread && _thread.IsAlive)
            {
                joined = _thread.Join(2000);
            }
            else
            {
                joined = !_thread.IsAlive;
            }
        }
        catch { }

        if (joined)
        {
            try { _wake.Dispose(); } catch { }
            try { _reconnectWake.Dispose(); } catch { }
            try { _disposeCts.Dispose(); } catch { }
        }
    }
}
