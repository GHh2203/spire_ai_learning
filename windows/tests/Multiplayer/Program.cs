// Offline regression tests against the compiled Workshop client and the game's managed assemblies.
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Multiplayer;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game;
using MegaCrit.Sts2.Core.Multiplayer.Messages.Game.Sync;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using SpireAdvisor.Game;
using SpireAdvisor.Decisions;
using SpireAdvisor.Multiplayer;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Cards;
using MegaCrit.Sts2.Core.Runs;
using SpireHost.Driver;

public partial class Program : Godot.Node
{
    public override void _Ready()
    {
        try
        {
            Run();
            GetTree().Quit(Environment.ExitCode);
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            GetTree().Quit(1);
        }
    }

    private static void Run()
    {
        const BindingFlags Hidden = BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static;
        static T Empty<T>() => (T)RuntimeHelpers.GetUninitializedObject(typeof(T));
        static void Check(bool ok, string scenario)
        {
            Console.WriteLine((ok ? "PASS " : "FAIL ") + scenario);
            if (!ok) Environment.ExitCode = 1;
        }

        var local = Empty<Player>();
        var remote = Empty<Player>();
        var open = (IList)typeof(SelectionCapture).GetField("_open", Hidden)!.GetValue(null)!;
        var scanner = Empty<Scanner>();
        var fallbackPick=typeof(VirtualBotDriver).GetMethod("PickActionIndex",Hidden)!;
        var turn=new Decision(DecisionKind.Combat,null);
        turn.Add(Verb.EndTurn,1);
        turn.Add(Verb.UsePotion,1);
        turn.Add(Verb.PlayCard,1);
        int Choose(string? json=null,bool pending=false) => (int)fallbackPick.Invoke(null,new object?[]{
            turn,json==null?null:System.Text.Json.Nodes.JsonNode.Parse(json),pending})!;
        Check(Choose()==2,"offline seat plays a legal card instead of ending immediately");
        Check(Choose(null,true)==-1,"wait for a pending inference");
        Check(Choose("""{"ok":true,"actions":[{"row":0}]}""")==0,"model may end the turn");
        Check(Choose("""{"ok":true,"actions":[{"row":77},{"row":0,"banned":true}]}""")==2,
            "invalid and banned rows cannot force end turn");
        turn.Actions.RemoveAt(2);
        Check(Choose()==0,"timeout does not spend a potion");
        var pace=typeof(VirtualBotDriver).Assembly.GetType("SpireAdvisor.Multiplayer.BotPacing")!;
        var timer=Activator.CreateInstance(pace,true)!;
        double Begin(double now,bool same)=>(double)pace.GetMethod("Begin",Hidden)!.Invoke(timer,new object[]{now,same,40})!;
        Check(Begin(100,false)==140 && Begin(160,true)==140 && Begin(200,false)==240,
            "state changes do not extend the same action delay");
        var tray=typeof(SpireAdvisor.Ui.TeammateHandAndPointerOverlay);
        var slot=tray.GetMethod("Slot",Hidden)!;
        foreach(int count in new[]{1,2,3,4,5,6,7,8,9,10,11,12,18}){
            bool pass=true;float previous=-float.MaxValue;
            for(int i=0;i<count;i++){
                var (pos,angle)=((Godot.Vector2,float))slot.Invoke(null,new object[]{count,i})!;
                pass&=float.IsFinite(angle)&&pos.IsFinite()&&pos.X>previous;
                previous=pos.X;
                if(count<=10){
                    pass&=pos.IsEqualApprox(MegaCrit.Sts2.Core.Helpers.HandPosHelper.GetPosition(count,i));
                    pass&=Math.Abs(Godot.Mathf.RadToDeg(angle)-MegaCrit.Sts2.Core.Helpers.HandPosHelper.GetAngle(count,i))<.001;
                }
            }
            Check(pass,$"spectator layout {count} cards");
        }

        var build = typeof(Scanner).GetMethod("BuildDecision", Hidden)!;
        var find = typeof(SelectionCapture).GetMethod("TopFor", Hidden);
        SelectionPrompt? For(Player player) => (SelectionPrompt?)(find == null
            ? typeof(SelectionCapture).GetMethod("Top", Hidden)!.Invoke(null, null)
            : find.Invoke(null, new object[] { player }));

        TaskCompletionSource Push(Player owner)
        {
            var pending = new TaskCompletionSource();
            open.Add(new SelectionPrompt { Player = owner, Task = pending.Task });
            return pending;
        }

        var first = Push(local);
        var other = Push(remote);
        var result = new ScanResult();
        build.Invoke(scanner, new object?[] { null, null, local, 0, result });
        Check(result.Note == "selection screen opening", "scanner waits for the local UI even if a teammate chose later");
        Check(For(local)?.Task == first.Task && For(remote)?.Task == other.Task, "independent simultaneous selections");
        var nested = Push(local);
        Check(For(local)?.Task == nested.Task && For(remote)?.Task == other.Task, "nested local choice does not hide Bot choice");
        nested.SetResult();
        Check(For(local)?.Task == first.Task, "closing nested selection restores outer selection");
        first.SetResult();
        for (int i = 0; i < 1000; i++) For(local);
        Check(For(local) == null && For(remote)?.Task == other.Task, "stalled remote choice never blocks local decisions");
        other.SetCanceled();
        Check(For(remote) == null && open.Count == 0, "canceled prompts pruned");
        Push(local);
        SelectionCapture.PruneForRun(null);
        Check(open.Count == 0, "unloading clears stale selection state");
        if (find == null)
        {
            Console.WriteLine("Legacy global prompt lookup. Stopping after the baseline selection checks.");
            return;
        }

        var run = Empty<RunState>();
        typeof(Player).GetField("_runState", Hidden)!.SetValue(local, run);
        var cards = Enumerable.Range(0, 8).Select(_ => (CardModel)Empty<StrikeIronclad>()).ToList();
        object prefs = Empty<CardSelectorPrefs>();
        foreach (var prop in new[] { "MinSelect", "MaxSelect" })
            typeof(CardSelectorPrefs).GetField($"<{prop}>k__BackingField", Hidden)!.SetValue(prefs, 2);
        var grid = new SelectionPrompt
        {
            Player = local, Kind = CardSelectKind.SimpleGridRewards,
            Entry = CardSelectEntry.SimpleGridForRewards, InnerEntry = CardSelectEntry.SimpleGridForRewards,
            GivenResults = cards.Select(c => new CardCreationResult(c)).ToList(),
            HasPrefs = true, Prefs = (CardSelectorPrefs)prefs, ExpectMin = 2, ExpectMax = 2
        };
        var scope = new SelectionScope { Created = true, Prompt = grid };
        typeof(SelectionCapture).GetMethod("Post", Hidden)!.Invoke(null, new object[] { new TaskCompletionSource().Task, scope });
        Push(remote);
        Check(For(local) == grid, "cheese reward grid remains visible during remote prompt");
        var selection = new CardSelectBuilder(grid, null!, null!, 0);
        var decision = new Decision();
        selection.Build(decision, Array.Empty<CardModel>(), 0);
        Check(decision.Actions.Count == 8 && decision.Actions.All(a => a.Verb == Verb.SelectCard), "8 legal initial picks");
        selection.Build(decision, cards.Take(1).ToList(), 0);
        Check(decision.Actions.Count == 7 && decision.Actions.All(a => a.Source.Card != cards[0]), "7 remaining picks, no duplicates");
        selection.Build(decision, cards.Take(2).ToList(), 0);
        Check(decision.Actions.Count == 1 && decision.Actions[0].Verb == Verb.ConfirmSelection, "confirm after 2 picks");
        typeof(RunState).GetField("<ActFloor>k__BackingField", Hidden)!.SetValue(run, 1);
        Check(For(local) == null, "stale choice removed on next floor");
        SelectionCapture.Clear();

        var auto = Empty<AutoPlay>();
        auto.Enabled = true;
        var enter = typeof(AutoPlay).GetMethod("EnterLocation", Hidden)!;
        var failures = typeof(AutoPlay).GetField("_consecutiveFailures", Hidden)!;
        enter.Invoke(auto, new object[] { 0, 1, 5L });
        failures.SetValue(auto, 4);
        enter.Invoke(auto, new object[] { 0, 1, 6L });
        Check((int)failures.GetValue(auto)! == 4, "same-room retry protection retained");
        enter.Invoke(auto, new object[] { 1, 1, 7L });
        Check(auto.Enabled && (int)failures.GetValue(auto)! == 0, "new act resets retry counter and retains autoplay");
        auto.Enabled = false;
        enter.Invoke(auto, new object[] { 2, 1, 8L });
        Check(!auto.Enabled, "manual stays manual on act change");

        Player MakePlayer(int hp)
        {
            var p = Empty<Player>();
            var body = Empty<Creature>();
            typeof(Creature).GetField("_currentHp", Hidden)!.SetValue(body, hp);
            typeof(Creature).GetField("_maxHp", Hidden)!.SetValue(body, 80);
            typeof(Player).GetField("<Creature>k__BackingField", Hidden)!.SetValue(p, body);
            return p;
        }
        var party = new[] { MakePlayer(20), MakePlayer(0), MakePlayer(80), MakePlayer(15) };
        var mend = typeof(RoomDecisions).GetMethod("MendTarget", Hidden)!;
        object? Target(int seat) => mend.Invoke(null, new object[] { party, party[0], seat });
        Check(Target(0) == null && Target(1) == null && Target(2) == null, "exclude self, dead and full-health allies");
        Check(ReferenceEquals(Target(3), party[3]) && Target(-1) == null && Target(4) == null, "Mend resolves the injured teammate by seat");

        // Use the real game dispatcher/serializer. Only the transport is a test double.
        var dispatch = typeof(VirtualLobbyInjector).GetMethod("DispatchBotMessage", Hidden);
        if (dispatch == null)
        {
            Check(false, "virtual peer forwarding not installed");
            return;
        }
        // Headless process: no external mods, Steam client or save system are initialized.
        typeof(MegaCrit.Sts2.Core.Modding.ModManager).GetProperty("State", Hidden)!
            .SetValue(null, MegaCrit.Sts2.Core.Modding.ModManagerState.Initialized);
        MegaCrit.Sts2.Core.Modding.AssemblyInfo.Init();
        MegaCrit.Sts2.Core.Multiplayer.Serialization.MessageTypes.Initialize();
        var host = new NetHostGameService(default);
        var transport = new LoopbackHost(host);
        typeof(NetHostGameService).GetField("_netHost", Hidden)!.SetValue(host, transport);
        var peers = (List<NetClientData>)typeof(NetHostGameService).GetField("_connectedPeers", Hidden)!.GetValue(host)!;
        const ulong bot = 0x53504D41_54450001UL;
        foreach (ulong id in new ulong[] { 2, 3, 4, bot })
            peers.Add(new NetClientData { peerId = id, readyForBroadcasting = id != 4 });
        var clients = new Dictionary<ulong, NetClientGameService>();
        var received = new List<(ulong id, ulong sender, uint choice, ulong? target)>();
        var rest = new List<(ulong id, ulong sender, uint index)>();
        foreach (ulong id in new ulong[] { 2, 3 })
        {
            var guest = new NetClientGameService(default);
            guest.RegisterMessageHandler<PlayerChoiceMessage>((m, sender) =>
                received.Add((id, sender, m.choiceId, m.result.playerId)));
            guest.RegisterMessageHandler<OptionIndexChosenMessage>((m, sender) =>
                rest.Add((id, sender, m.optionIndex)));
            clients.Add(id, guest);
        }
        void Flush()
        {
            foreach (var packet in transport.Sent)
                ((INetHandler)clients[packet.id]).OnPacketReceived(host.NetId, packet.bytes, packet.mode, packet.channel);
            transport.Sent.Clear();
        }
        var delivered = new List<ulong>();
        host.RegisterMessageHandler<OptionIndexChosenMessage>((msg, sender) => delivered.Add(sender));
        host.RegisterMessageHandler<PlayerChoiceMessage>((msg, sender) => delivered.Add(sender));
        host.RegisterMessageHandler<RequestEnqueueActionMessage>((msg, sender) => delivered.Add(sender));
        var option = new OptionIndexChosenMessage
        {
            type = OptionIndexType.RestSite, optionIndex = 2, location = new RunLocation(0, null, 1)
        };
        dispatch.Invoke(null, new object[] { host, option, bot });
        Flush();
        Check(rest.SequenceEqual(new[] { (2UL, bot, 2U), (3UL, bot, 2U) }), "both real client handlers receive the Bot rest action");
        Check(delivered.SequenceEqual(new[] { bot }), "host receives one rest action");
        delivered.Clear();
        var pick = new PlayerChoiceMessage { choiceId = 7, result = PlayerChoiceResult.FromPlayerId(3).ToNetData() };
        dispatch.Invoke(null, new object[] { host, pick, bot });
        Check(delivered.SequenceEqual(new[] { bot }), "host receives exactly one choice with Bot identity");
        Check(transport.Sent.Select(x => x.id).SequenceEqual(new ulong[] { 2, 3 }), "only ready guests receive the Bot choice");
        Check(transport.Sent.All(p => p.channel == pick.Mode.ToChannelId()), "game transfer channel preserved");
        Flush();
        Check(received.Select(m => m.id).SequenceEqual(new ulong[] { 2, 3 }) &&
            received.All(m => m.sender == bot && m.choice == 7 && m.target == 3),
            "both client handlers decode Bot sender, choice ID and heal target");
        dispatch.Invoke(null, new object[] { host, new RequestEnqueueActionMessage(), bot });
        Check(delivered.Count == 2 && transport.Sent.Count == 0, "enqueue request stays host-only");

        // Reproduce the stall: host callback alone cannot release either guest's remote-choice task.
        var netIds = new ulong[] { 1, 2, 3, bot };
        for (int i = 0; i < party.Length; i++)
            typeof(Player).GetField("<NetId>k__BackingField", Hidden)!.SetValue(party[i], netIds[i]);
        typeof(RunState).GetField("_players", Hidden)!.SetValue(run, party.ToList());
        var botPlayer = party[3];
        using var left = new PlayerChoiceSynchronizer(clients[2], run);
        using var right = new PlayerChoiceSynchronizer(clients[3], run);
        var idLeft = left.ReserveChoiceId(botPlayer);
        var idRight = right.ReserveChoiceId(botPlayer);
        var waitingA = left.WaitForRemoteChoice(botPlayer, idLeft);
        var waitingB = right.WaitForRemoteChoice(botPlayer, idRight);
        var encode = typeof(VirtualBotDriver).GetMethod("EncodePromptChoiceResult", Hidden)!;
        var twoCards = (PlayerChoiceResult)encode.Invoke(null, new object[]
            { grid, cards, new List<CardModel> { cards[2], cards[6] } })!;
        dispatch.Invoke(null, new object[] { host, new PlayerChoiceMessage
            { choiceId = idLeft, result = twoCards.ToNetData() }, bot });
        Check(!waitingA.IsCompleted && !waitingB.IsCompleted, "host-only delivery leaves both remote card choices pending");
        Flush();
        Check(waitingA.IsCompletedSuccessfully && waitingB.IsCompletedSuccessfully &&
            waitingA.Result.AsIndexes().SequenceEqual(new[] { 2, 6 }) &&
            waitingB.Result.AsIndexes().SequenceEqual(new[] { 2, 6 }), "both clients resume with identical 2-of-8 card choices");
        var healA = left.WaitForRemoteChoice(botPlayer, left.ReserveChoiceId(botPlayer));
        var healId = right.ReserveChoiceId(botPlayer);
        dispatch.Invoke(null, new object[] { host, new PlayerChoiceMessage
            { choiceId = healId, result = PlayerChoiceResult.FromPlayerId(3).ToNetData() }, bot });
        Flush();
        var healB = right.WaitForRemoteChoice(botPlayer, healId);
        Check(healA.IsCompletedSuccessfully && healB.IsCompletedSuccessfully &&
            healA.Result.AsPlayerId() == 3 && healB.Result.AsPlayerId() == 3, "heal resolves before and after guest begins waiting");
    }
}

sealed class LoopbackHost(INetHostHandler owner) : NetHost(owner)
{
    public List<(ulong id, byte[] bytes, NetTransferMode mode, int channel)> Sent { get; } = new();
    public override bool IsConnected => true;
    public override ulong NetId => 1;
    public override IEnumerable<ulong> ConnectedPeerIds => new ulong[] { 2, 3, 4 };
    public override void SendMessageToClient(ulong id, byte[] data, int count, NetTransferMode mode, int channel)
        => Sent.Add((id, data[..count], mode, channel));
    public override void Update() { }
    public override string GetRawLobbyIdentifier() => "offline";
    public override void SetHostIsClosed(bool closed) => throw new NotSupportedException();
    public override void SendMessageToAll(byte[] data, int count, NetTransferMode mode, int channel) => throw new NotSupportedException();
    public override void DisconnectClient(ulong id, NetError error, bool force, string? reason) => throw new NotSupportedException();
    public override void StopHost(NetError error, bool force) => throw new NotSupportedException();
}
