using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Nodes;
using Godot;
using HarmonyLib;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Runs;

namespace SpireAdvisor.Multiplayer;

/// <summary>
/// Host-centric SpireMate network relay ("SPMT" magic-prefixed packets over NetHost / NetClient).
/// Synchronizes across all modded human players without touching vanilla NetMessageBus message IDs:
///   1. Bot roster & SillyTavern persona metadata;
///   2. Group / targeted chat messages & Bot sequential replies;
///   3. Live 15Hz card-drag & Bot pre-play aiming pointers;
///   4. Python-free teammate RL inference relay (Client -> Host Python -> Client).
/// </summary>
public static class SpmtNetRelay
{
    // 4-byte packet magic: "SPMT" (0x544D5053 little-endian). Vanilla NetMessageBus type IDs are small uint16s, so 0x544D5053 never collides.
    public const uint PacketMagic = 0x544D5053u;

    private static readonly Queue<(ulong SenderId, JsonObject Header, byte[] Payload)> s_incoming =
        new Queue<(ulong, JsonObject, byte[])>();
    private static readonly object s_queueLock = new object();

    public static event Action<ulong, JsonObject, byte[]>? PacketReceivedOnMainThread;

    public static bool IsHostOrSolo
    {
        get
        {
            INetGameService? net = VirtualLobbyInjector.CurrentLobby?.NetService ?? RunManager.Instance?.NetService;
            return net == null || net.Type != NetGameType.Client;
        }
    }

    public static int HumanSeat(ulong sender)
    {
        if (VirtualBotRegistry.IsVirtualBotNetId(sender)) return -1;
        var run = RunManager.Instance?.DebugOnlyGetState();
        if (run != null)
        {
            for (int i = 0; i < run.Players.Count; i++)
                if (run.Players[i].NetId == sender) return i;
            return -1;
        }
        return VirtualLobbyInjector.CurrentLobby?.Players.FindIndex(x => x.id == sender) ?? -1;
    }

    public static bool IsConnectedMultiplayerClient =>
        RunManager.Instance?.NetService is NetClientGameService { IsConnected: true };

    public static void Install(Harmony h)
    {
        var hostRecv = AccessTools.Method(
            typeof(NetHostGameService),
            nameof(NetHostGameService.OnPacketReceived),
            new[] { typeof(ulong), typeof(byte[]), typeof(NetTransferMode), typeof(int) });
        if (hostRecv != null)
        {
            h.Patch(hostRecv, prefix: new HarmonyMethod(typeof(SpmtNetRelay), nameof(OnHostPacketReceivedPrefix)));
        }

        var clientRecv = AccessTools.Method(
            typeof(NetClientGameService),
            nameof(NetClientGameService.OnPacketReceived),
            new[] { typeof(ulong), typeof(byte[]), typeof(NetTransferMode), typeof(int) });
        if (clientRecv != null)
        {
            h.Patch(clientRecv, prefix: new HarmonyMethod(typeof(SpmtNetRelay), nameof(OnClientPacketReceivedPrefix)));
        }
    }

    private static bool TryInterceptRawPacket(ulong senderId, byte[]? packetBytes)
    {
        if (packetBytes == null || packetBytes.Length < 8) return false;
        if (BinaryPrimitives.ReadUInt32LittleEndian(packetBytes.AsSpan(0, 4)) != PacketMagic) return false;

        int jsonLen = (int)BinaryPrimitives.ReadUInt32LittleEndian(packetBytes.AsSpan(4, 4));
        if (jsonLen <= 0 || 8 + jsonLen > packetBytes.Length) return true; // malformed SPMT packet: swallow safely
        try
        {
            string jsonText = Encoding.UTF8.GetString(packetBytes, 8, jsonLen);
            if (JsonNode.Parse(jsonText) is JsonObject hdr)
            {
                int rest = packetBytes.Length - 8 - jsonLen;
                byte[] payload = rest > 0 ? packetBytes.AsSpan(8 + jsonLen, rest).ToArray() : Array.Empty<byte>();
                lock (s_queueLock)
                {
                    if (s_incoming.Count < 128)
                    {
                        s_incoming.Enqueue((senderId, hdr, payload));
                    }
                }
            }
        }
        catch (Exception e)
        {
            Log.Warn("SpmtNetRelay decode error: " + e.Message);
        }
        return true;
    }

    private static bool OnHostPacketReceivedPrefix(ulong senderId, byte[] packetBytes) =>
        !TryInterceptRawPacket(senderId, packetBytes);

    private static bool OnClientPacketReceivedPrefix(ulong senderId, byte[] packetBytes) =>
        !TryInterceptRawPacket(senderId, packetBytes);

    public static byte[] PackMessage(JsonObject header, byte[]? payload = null)
    {
        byte[] jb = Encoding.UTF8.GetBytes(header.ToJsonString());
        byte[] extra = payload ?? Array.Empty<byte>();
        byte[] buf = new byte[8 + jb.Length + extra.Length];
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(0, 4), PacketMagic);
        BinaryPrimitives.WriteUInt32LittleEndian(buf.AsSpan(4, 4), (uint)jb.Length);
        jb.CopyTo(buf, 8);
        if (extra.Length > 0) extra.CopyTo(buf, 8 + jb.Length);
        return buf;
    }

    /// <summary>Broadcasts an SPMT packet from the Host to all real connected human clients (never sends to virtual Bot IDs).</summary>
    public static void BroadcastFromHost(
        JsonObject header,
        byte[]? payload = null,
        NetTransferMode mode = NetTransferMode.Reliable,
        ulong excludePeerId = 0)
    {
        if ((VirtualLobbyInjector.CurrentLobby?.NetService ?? RunManager.Instance?.NetService) is not NetHostGameService hostSvc || !hostSvc.IsConnected || hostSvc.NetHost == null)
        {
            return;
        }
        byte[] bytes = PackMessage(header, payload);
        foreach (ulong peerId in hostSvc.NetHost.ConnectedPeerIds)
        {
            if (peerId == excludePeerId || VirtualBotRegistry.IsVirtualBotNetId(peerId)) continue;
            try
            {
                hostSvc.NetHost.SendMessageToClient(peerId, bytes, bytes.Length, mode, 0);
            }
            catch (Exception e)
            {
                Log.Warn($"SpmtNetRelay send to client {peerId} failed: {e.Message}");
            }
        }
    }

    public static void SendToClientFromHost(
        ulong peerId,
        JsonObject header,
        byte[]? payload = null,
        NetTransferMode mode = NetTransferMode.Reliable)
    {
        if (VirtualBotRegistry.IsVirtualBotNetId(peerId)) return;
        if ((VirtualLobbyInjector.CurrentLobby?.NetService ?? RunManager.Instance?.NetService) is not NetHostGameService hostSvc || !hostSvc.IsConnected || hostSvc.NetHost == null)
        {
            return;
        }
        byte[] bytes = PackMessage(header, payload);
        try
        {
            hostSvc.NetHost.SendMessageToClient(peerId, bytes, bytes.Length, mode, 0);
        }
        catch (Exception e)
        {
            Log.Warn($"SpmtNetRelay targeted send to {peerId} failed: {e.Message}");
        }
    }

    public static void SendToHostFromClient(
        JsonObject header,
        byte[]? payload = null,
        NetTransferMode mode = NetTransferMode.Reliable)
    {
        if ((VirtualLobbyInjector.CurrentLobby?.NetService ?? RunManager.Instance?.NetService) is not NetClientGameService cliSvc || !cliSvc.IsConnected || cliSvc.NetClient == null)
        {
            return;
        }
        byte[] bytes = PackMessage(header, payload);
        try
        {
            cliSvc.NetClient.SendMessageToHost(bytes, bytes.Length, mode, 0);
        }
        catch (Exception e)
        {
            Log.Warn("SpmtNetRelay send to host failed: " + e.Message);
        }
    }

    /// <summary>Drains all received SPMT packets on the Godot main thread.</summary>
    public static void PumpMainThread()
    {
        while (true)
        {
            (ulong SenderId, JsonObject Header, byte[] Payload) pkt;
            lock (s_queueLock)
            {
                if (s_incoming.Count == 0) break;
                pkt = s_incoming.Dequeue();
            }
            try
            {
                HandleCorePacket(pkt.SenderId, pkt.Header, pkt.Payload);
                PacketReceivedOnMainThread?.Invoke(pkt.SenderId, pkt.Header, pkt.Payload);
            }
            catch (Exception e)
            {
                Log.Warn("SpmtNetRelay handler error: " + e.Message);
            }
        }
    }

    private static void HandleCorePacket(ulong senderId, JsonObject hdr, byte[] payload)
    {
        string kind = hdr["spmt"]?.GetValue<string>() ?? "";
        switch (kind)
        {
            case "aim":
            {
                int seat = hdr["seat"]?.GetValue<int>() ?? -1;
                if (IsHostOrSolo) {
                    seat = HumanSeat(senderId);
                    if(seat<0)return;
                    hdr["seat"]=seat;
                    hdr["bot"]=false;
                }
                bool clear = hdr["clear"]?.GetValue<bool>() ?? false;
                if ((uint)seat >= 4u) return;
                if (clear)
                {
                    VirtualBotRegistry.SetAimPointer(seat, null);
                }
                else
                {
                    double nowSec = Time.GetTicksMsec() / 1000.0;
                    VirtualBotRegistry.SetAimPointer(seat, new LiveAimPointer
                    {
                        Seat = seat,
                        HandCount = hdr["handCount"]?.GetValue<int>() ?? -1,
                        HandIndex = hdr["handIndex"]?.GetValue<int>() ?? -1,
                        CardKey = hdr["cardKey"]?.GetValue<string>() ?? "",
                        CardTitle = hdr["title"]?.GetValue<string>() ?? "",
                        CostText = hdr["cost"]?.GetValue<string>() ?? "",
                        CardTypeColor = hdr["ctype"]?.GetValue<int>() ?? 0,
                        TargetCreatureOrdinal = hdr["tgt"]?.GetValue<int>() ?? -1,
                        NormX = hdr["nx"]?.GetValue<float>() ?? -1f,
                        NormY = hdr["ny"]?.GetValue<float>() ?? -1f,
                        IsBotPreview = hdr["bot"]?.GetValue<bool>() ?? false,
                        ExpireAtSec = nowSec + 0.45,
                    });
                }
                // Host re-broadcasts client aiming pointers to other human peers
                if (IsHostOrSolo && !VirtualBotRegistry.IsVirtualBotNetId(senderId))
                {
                    BroadcastFromHost(hdr, null, NetTransferMode.Unreliable, excludePeerId: senderId);
                }
                break;
            }
            case "roster":
            {
                if (!IsHostOrSolo && hdr["bots"] is JsonArray arr)
                {
                    List<VirtualBotSlot> synced = new List<VirtualBotSlot>();
                    foreach (JsonNode? item in arr)
                    {
                        if (item is JsonObject bo)
                        {
                            ulong bid = bo["id"]?.GetValue<ulong>() ?? 0UL;
                            if (!VirtualBotRegistry.IsVirtualBotNetId(bid)) continue;
                            synced.Add(new VirtualBotSlot
                            {
                                BotNetId = bid,
                                DisplayName = bo["name"]?.GetValue<string>() ?? "AI 搭子",
                                CharacterEntry = bo["char"]?.GetValue<string>() ?? "DEFECT",
                                InteractionMode = (BotInteractionMode)(bo["mode"]?.GetValue<int>() ?? 3),
                                TavernCardId = "",
                                PublicAvatar = bo["art"]?.GetValue<string>() ?? "",
                                PublicStyle = bo["style"]?.GetValue<string>() ?? "",
                                VoiceId = bo["voice"]?.GetValue<string>() ?? "default_female",
                            });
                        }
                    }
                    VirtualBotRegistry.ReplaceRoster(synced);
                    VirtualLobbyInjector.ApplyGuestHeroes(synced);
                }
                break;
            }
        }
    }

    public static void BroadcastBotRosterFromHost()
    {
        if (!IsHostOrSolo) return;
        JsonArray arr = new JsonArray();
        foreach (VirtualBotSlot b in VirtualBotRegistry.GetBotsSnapshot())
        {
            arr.Add(new JsonObject
            {
                ["id"] = b.BotNetId,
                ["name"] = b.DisplayName,
                ["art"] = b.PublicAvatar,
                ["style"] = b.PublicStyle,
                ["char"] = b.CharacterEntry,
                ["mode"] = (int)b.InteractionMode,
                ["voice"] = b.VoiceId,
            });
        }
        BroadcastFromHost(new JsonObject
        {
            ["spmt"] = "roster",
            ["bots"] = arr,
        });
    }
}
