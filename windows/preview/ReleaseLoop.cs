using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using System.Threading.Tasks;
using System.Text.Json.Nodes;
using Godot;

// Isolated native Godot smoke test: no Steam, live save, network peers or real provider.
public partial class Main
{
    // Exercise the real game barrier and slot lookup, with no Steam connection or save.
    private static void CheckMerchantExit(Type injector)
    {
        var ack = injector.GetMethod("BeforeLocalMerchantExitedPostfix", BindingFlags.Static | BindingFlags.NonPublic)!;
        var merchant = ack.GetParameters()[0].ParameterType;
        var game = merchant.Assembly;
        var runType = game.GetType("MegaCrit.Sts2.Core.Runs.RunState", true)!;
        var playerType = game.GetType("MegaCrit.Sts2.Core.Entities.Players.Player", true)!;
        const BindingFlags flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        object Blank(Type t) => System.Runtime.CompilerServices.RuntimeHelpers.GetUninitializedObject(t);
        object ListFor(Type t) => Activator.CreateInstance(typeof(System.Collections.Generic.List<>).MakeGenericType(t))!;
        for (int humans = 1; humans <= 4; humans++)
        {
            var run = Blank(runType);
            var sync = Blank(merchant);
            var players = (System.Collections.IList)ListFor(playerType);
            var leaving = merchant.GetField("_playersLeaving", flags)!;
            var gate = leaving.FieldType.GetGenericArguments()[0];
            var gates = (System.Collections.IList)ListFor(gate);
            for (int i = 0; i < 4; i++)
            {
                var player = Blank(playerType);
                ulong net = i < humans ? 20UL + (ulong)i : 0x53504d4154450000UL + (ulong)i;
                playerType.GetField("<NetId>k__BackingField", flags)!.SetValue(player, net);
                players.Add(player);
                gates.Add(Activator.CreateInstance(gate));
            }
            runType.GetField("_players", flags)!.SetValue(run, players);
            merchant.GetField("_runState", flags)!.SetValue(sync, run);
            leaving.SetValue(sync, gates);
            void Human(int i) => merchant.GetMethod("MarkPlayerLeaving", flags)!.Invoke(sync, new object[]{20UL + (ulong)i});
            Human(0);
            var all = (Task)merchant.GetMethod("WaitForAllPlayersLeaving", flags)!.Invoke(sync, null)!;
            if (all.IsCompleted) throw new Exception("Barrier exited prematurely");
            ack.Invoke(null, new[] { sync });
            ack.Invoke(null, new[] { sync });
            for (int i = 1; i < 4; i++)
            {
                bool ready = ((Task)gate.GetProperty("Task")!.GetValue(gates[i])!).IsCompletedSuccessfully;
                if (ready != (i >= humans)) throw new Exception("Merchant acknowledgement on wrong seat");
            }
            if (humans > 1 && all.IsCompleted) throw new Exception("Skipped real player");
            for (int i = 1; i < humans; i++) Human(i);
            if (!all.IsCompletedSuccessfully) throw new Exception("Merchant barrier stuck");
            GD.Print($"MERCHANT_EXIT_OK humans={humans} bots={4-humans}");
        }
    }

    private async Task CheckReleaseLoop()
    {
        string Env(string key) => System.Environment.GetEnvironmentVariable(key) ?? throw new Exception(key);
        string qa = Env("SPIREMATE_QA");
        var loader = AssemblyLoadContext.GetLoadContext(typeof(Main).Assembly)!;
        Assembly? Resolve(AssemblyLoadContext ctx, AssemblyName name)
        {
            var path = Path.Combine(qa, "game", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        }
        loader.Resolving += Resolve;
        try
        {
            string assembly = Env("SPIREMATE_TEST_DLL");
            var dll = loader.LoadFromAssemblyPath(assembly);
            string gameVocab = dll.GetName().Name == "SpireMate"
                ? Path.Combine(Path.GetDirectoryName(assembly)!, "vocab") : Path.Combine(qa, "vocab");
            Type Mod(string name) => dll.GetType("SpireAdvisor." + name, true)!;
            var harmony = loader.LoadFromAssemblyName(new AssemblyName("0Harmony"));
            var patcher = Activator.CreateInstance(harmony.GetType("HarmonyLib.Harmony", true)!, "spiremate.qa")!;
            foreach (string name in new[] { "Game.SelectionCapture", "Game.IntentTracker", "Game.PreviewCloneGuard",
                "Game.AsyncActivityTracker", "Game.DrawKnowledgeTracker", "Game.InputLog", "Game.BackgroundGuard",
                "Multiplayer.SpmtNetRelay", "Multiplayer.VirtualLobbyInjector", "Multiplayer.VirtualBotDriver" })
            {
                var method = name.EndsWith("VirtualBotDriver") ? "InstallPatches" : "Install";
                Mod(name).GetMethod(method, BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!
                    .Invoke(null, new[] { patcher });
                GD.Print("PATCH_INSTALL_OK " + name);
            }
            if (!(bool)Mod("Game.DrawKnowledgeTracker").GetProperty("IsFullyInstalled")!.GetValue(null)!)
                throw new Exception("Draw tracker incomplete");
            if (dll.GetName().Name == "SpireMate" &&
                dll.GetType("SpireHost.Boot.GameAssemblies")?.GetMethod("Install") != null)
                throw new Exception("Workshop client must not contain the training host assembly loader");
            CheckMerchantExit(Mod("Multiplayer.VirtualLobbyInjector"));
            CheckOfflineChoice(dll);
            ProbeCardLookup(Mod("Ui.TeammateHandAndPointerOverlay"), Mod("Game.Assist"));
            var cfg = Activator.CreateInstance(Mod("Config"))!;
            void Set(string name, object value) => cfg.GetType().GetProperty(name)!.SetValue(cfg, value);
            Set("AutoManageServer", false);
            Set("ServerPort", int.Parse(Env("SPIREMATE_QA_BATTLE")));
            Set("CompanionPort", int.Parse(Env("SPIREMATE_QA_PRIVATE")));
            var frames = Activator.CreateInstance(Mod("Advisor.FrameSource"), gameVocab, "v0.115.0")!;
            using var loop = (IDisposable)Activator.CreateInstance(Mod("Advisor.AdvisorLoop"), cfg,
                Path.Combine(qa, "sandbox.config.json"), frames, this, null)!;
            object Field(string name) => loop.GetType().GetField(name, BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(loop)!;
            var client = Field("_client");
            var sidebar = Field("_chatSidebar");
            var panel = FindChild("SpireMateChatSidebar", true, false)!.FindChild("MateDock", true, false);
            var feed = panel.FindChild("Feed", true, false).GetChild(0);
            var input = (LineEdit)panel.FindChild("Message", true, false);
            var send = (Button)panel.FindChild("Send", true, false);
            var picker = (OptionButton)panel.FindChild("Partner", true, false);
            var pump = client.GetType().GetMethod("PumpSpireMateCallbacks")!;
            var start = Time.GetTicksMsec();
            async Task WaitFor(Func<bool> ok)
            {
                while (!ok())
                {
                    if (Time.GetTicksMsec() - start > 25000) throw new TimeoutException("Release Loop RPC");
                    await ToSignal(GetTree(), SceneTree.SignalName.ProcessFrame);
                    pump.Invoke(client, null);
                }
            }
            await WaitFor(() => (bool)client.GetType().GetField("Connected")!.GetValue(client)! && picker.ItemCount == 5);
            loop.GetType().GetMethod("CheckReconnect", BindingFlags.Instance | BindingFlags.NonPublic)!.Invoke(loop, null);
            var hello = (JsonObject)client.GetType().GetProperty("Hello")!.GetValue(client)!;
            var encoder = frames.GetType();
            uint vocab = (uint)encoder.GetProperty("VocabHash")!.GetValue(frames)!;
            int catalog = (int)encoder.GetField("CatalogHash")!.GetValue(frames)!;
            int flags = (int)encoder.GetProperty("EffectiveResetFlags")!.GetValue(frames)!;
            GD.Print($"LOOP_HANDSHAKE vocab={vocab:X8} catalog={catalog:X8} flags={flags}");
            // The service advertises the training checkpoint's vocabulary. Game OBS
            // uses the compatible append-only v0.115 export checked by the harness.
            var trained = Activator.CreateInstance(encoder, Env("SPIREMATE_TRAINING_VOCAB"), "v0.114.0")!;
            if (vocab != 0xCD900ADD || catalog != 0x40C9ACB6
                || unchecked((int)(uint)encoder.GetProperty("VocabHash")!.GetValue(trained)!) != hello["vocab_hash"]!.GetValue<int>()
                || (int)encoder.GetField("CatalogHash")!.GetValue(trained)! != hello["catalog_hash"]!.GetValue<int>()
                || flags != hello["reset_flags"]!.GetValue<int>())
                throw new Exception("FrameSource incompatible with H100 service");
            GD.Print("LOOP_CONNECTED_OK");
            var privateOptions = (Button)panel.FindChild("ChatPartner", true, false);
            var setup = (Button)panel.FindChild("PrivateHelp", true, false);
            await WaitFor(() => setup.Visible && setup.Text.Contains("未配置"));
            input.Text = "QA_PRIVATE";
            send.EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => input.Text == "QA_PRIVATE" && setup.Text.Contains("未送达"));
            setup.EmitSignal(Button.SignalName.Pressed);
            var modelName = (LineEdit)panel.FindChild("PrivateModel", true, false);
            await WaitFor(() => modelName.Text.Length > 0);
            ((LineEdit)panel.FindChild("PrivateUrl", true, false)).Text = Env("SPIREMATE_QA_HTTP");
            modelName.Text = "qa-local-private";
            ((Button)panel.FindChild("SavePrivate", true, false)).EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => panel.FindChildren("*", "Label", true, false).OfType<Label>().Any(l => l.Text.Contains("已保存私聊")));
            ((Button)panel.FindChild("TestPrivate", true, false)).EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => panel.FindChildren("*", "Label", true, false).OfType<Label>().Any(l => l.Text.Contains("测试成功")));
            if (setup.Visible || input.Text != "QA_PRIVATE") throw new Exception("Private draft lost during setup");
            GD.Print("LOOP_PRIVATE_SETUP_OK");
            var profile = (Button)panel.FindChild("Profile",true,false);
            profile.EmitSignal(Button.SignalName.Pressed);
            var note = (LineEdit)panel.FindChild("BondNote",true,false);
            var saveNote = (Button)panel.FindChild("SaveNote",true,false);
            await WaitFor(() => !saveNote.Disabled && note.Editable);
            note.Text = "PRIVATE_ROLE_FACT";
            saveNote.EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => !saveNote.Disabled && note.Editable);
            profile.EmitSignal(Button.SignalName.Pressed);
            profile.EmitSignal(Button.SignalName.Pressed);
            note = (LineEdit)panel.FindChild("BondNote",true,false);
            await WaitFor(() => note.Text == "PRIVATE_ROLE_FACT");
            GD.Print("LOOP_PRIVATE_MEMORY_OK");
            privateOptions.EmitSignal(Button.SignalName.Pressed);
            GD.Print("LOOP_SETTINGS_OK");
            input.Text = "QA_PRIVATE";
            send.EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => feed.FindChildren("*", "Label", true, false).OfType<Label>().Any(l => l.Text == "QA_REPLY"));
            var saved = (System.Collections.IEnumerable)sidebar.GetType().GetProperty("RecentChatHistory")!.GetValue(sidebar)!;
            if (saved.Cast<object>().Any()) throw new Exception("private message in public history");
            if (((Button)panel.FindChild("Public", true, false)).IsVisibleInTree())
                throw new Exception("public channel visible in solo");
            GD.Print("LOOP_PRIVATE_OK");
            var registry = Mod("Multiplayer.VirtualBotRegistry");
            void Press(string button) => ((Button)panel.FindChild(button,true,false)).EmitSignal(Button.SignalName.Pressed);
            int BotCount() => (int)registry.GetProperty("Count")!.GetValue(null)!;
            JsonArray Speakers() => (JsonArray)sidebar.GetType().GetMethod("BuildActiveBotsJson",
                BindingFlags.NonPublic | BindingFlags.Static)!.Invoke(null, new object?[] { null })!;
            if (BotCount() != 0) throw new Exception("private chat created a battle seat");
            Press("Squad");
            var persona = (OptionButton)panel.FindChild("Persona",true,false);
            await WaitFor(() => persona.ItemCount == 6);
            Press("ApplySeat");
            if (BotCount()!=1 || Speakers().Count != 0) throw new Exception("silent bot spoke");
            persona.Select(1); persona.EmitSignal(OptionButton.SignalName.ItemSelected,1L);
            Press("ApplySeat");
            if (BotCount()!=1 || Speakers().Count!=1) throw new Exception("bind created an extra seat");
            var first = Speakers()[0]!["card_id"]!.GetValue<string>();
            if (registry.GetMethod("Configure")!.Invoke(null, new object[] { 0UL, "DEFECT", first, "duplicate" }) != null)
                throw new Exception("duplicate persona accepted");
            GD.Print("LOOP_BIND_OK");
            var tick = sidebar.GetType().GetMethod("Tick", BindingFlags.Instance | BindingFlags.NonPublic)!;
            var link = Activator.CreateInstance(tick.GetParameters()[2].ParameterType);
            void Advance() => tick.Invoke(sidebar, new object?[] { 0.016, new Rect2(), link });
            Advance();
            var team = (Button)panel.FindChild("Public", true, false);
            if (!team.Visible) throw new Exception("missing team channel with bot");
            team.EmitSignal(Button.SignalName.Pressed);
            input.Text = "QA_PUBLIC";
            send.EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() =>
            {
                Advance();
                return feed.FindChildren("*", "Label", true, false).OfType<Label>().Any(l => l.Text == "QA_TEAM_REPLY");
            });
            string history = string.Join("\n", saved.Cast<string>());
            if (!history.Contains("QA_PUBLIC") || !history.Contains("QA_TEAM_REPLY")
                || history.Contains("QA_PRIVATE") || history.Contains("QA_REPLY"))
                throw new Exception("public history mix-up");
            GD.Print("LOOP_PUBLIC_OK");
            for (int i = 0; i < 2; ++i) { Press("Add"); Press("ApplySeat"); }
            if (Speakers().Count != 1 || registry.GetMethod("Configure")!.Invoke(null,
                    new object[] { 0UL, "DEFECT", "", "" }) != null) throw new Exception("seat cap");
            for (int i = 0; i < 20; ++i) Advance();
            if ((int)Mod("Multiplayer.VirtualBotRegistry").GetProperty("Count")!.GetValue(null)! != 3 ||
                !((Button)panel.FindChild("Add", true, false)).Disabled)
                throw new Exception("three bot limit");
            GD.Print("LOOP_THREE_BOTS_OK");
            Press("Slot0");
            persona.Select(0); persona.EmitSignal(OptionButton.SignalName.ItemSelected,0L);
            Press("ApplySeat");
            if (Speakers().Count != 0 || BotCount()!=3) throw new Exception("unbind");
            Press("RemoveSeat");
            if (BotCount()!=2) throw new Exception("remove");
            GD.Print("LOOP_UNBIND_OK");
        }
        finally { loader.Resolving -= Resolve; }
    }

    private static void CheckOfflineChoice(Assembly dll)
    {
        var decision = Activator.CreateInstance(dll.GetType("SpireHost.Driver.Decision", true)!)!;
        var actions = (System.Collections.IList)decision.GetType().GetField("Actions")!.GetValue(decision)!;
        var actionType = dll.GetType("SpireHost.Driver.LegalAction", true)!;
        var verb = actionType.GetField("Verb")!;
        foreach (string name in new[] { "DiscardPotion", "PlayCard", "EndTurn" })
        {
            var row = Activator.CreateInstance(actionType)!;
            verb.SetValue(row, Enum.Parse(verb.FieldType, name));
            actions.Add(row);
        }
        var pick = dll.GetType("SpireAdvisor.Multiplayer.VirtualBotDriver", true)!
            .GetMethod("PickActionIndex", BindingFlags.NonPublic | BindingFlags.Static)!;
        int Pick(bool connected) => (int)pick.Invoke(null, new object?[] { decision, null, connected })!;
        if (Pick(false) != 1 || Pick(true) != -1)
            throw new Exception("Unexpected offline fallback or premature action while waiting");
        GD.Print("FALLBACK_OK offline=first_non_discard online=wait");
    }

    // Isolate the old full-tree search and the new hand lookup on a synthetic idle scene.
    // No live NRun, network, rendering or inference time is included.
    private static void ProbeCardLookup(Type overlay, Type assist)
    {
        var current = overlay.GetMethod("CurrentCardPlay", BindingFlags.Static | BindingFlags.NonPublic)!;
        var walk = assist.GetMethod("FindAll")!.MakeGenericMethod(current.ReturnType);
        var hand = (Node)Activator.CreateInstance(current.GetParameters()[0].ParameterType)!;
        var root = new Node();
        try
        {
            root.AddChild(hand);
            for (int i = 0; i < 40; i++)
            {
                var group = new Node();
                root.AddChild(group);
                for (int j = 0; j < 49; j++) group.AddChild(new Node());
            }
            object[] handArg = { hand }, rootArg = { root };
            if (current.Invoke(null, handArg) != null || ((System.Collections.IList)walk.Invoke(null, rootArg)!).Count != 0)
                throw new Exception("Unexpected play in idle scene");
            void Measure(string name, MethodInfo method, object[] args, int repeats)
            {
                var samples = new double[60];
                for (int n = 0; n < 65; n++)
                {
                    var start = System.Diagnostics.Stopwatch.GetTimestamp();
                    for (int j = 0; j < repeats; j++) method.Invoke(null, args);
                    if (n >= 5) samples[n - 5] = System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMicroseconds / repeats;
                }
                Array.Sort(samples);
                GD.Print($"DRAG_LOOKUP {name} nodes=2002 median_us={samples[29]:F3} p95_us={samples[56]:F3}");
            }
            Measure("tree", walk, rootArg, 1);
            Measure("hand", current, handArg, 1000);
        }
        finally { root.Free(); }
    }
}
