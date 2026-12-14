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
            privateOptions.EmitSignal(Button.SignalName.Pressed);
            var modelName = (LineEdit)panel.FindChild("PrivateModel", true, false);
            await WaitFor(() => modelName.Text.Length > 0);
            modelName.Text = "qa-local-private";
            ((Button)panel.FindChild("SavePrivate", true, false)).EmitSignal(Button.SignalName.Pressed);
            await WaitFor(() => panel.FindChildren("*", "Label", true, false).OfType<Label>().Any(l => l.Text.Contains("已保存私聊")));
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
            var add = Mod("Multiplayer.VirtualBotRegistry").GetMethod("AddOrCreateNextBot")!;
            add.Invoke(null, add.GetParameters().Select(p => p.DefaultValue).ToArray());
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
            for (int i = 0; i < 2; ++i)
                add.Invoke(null, add.GetParameters().Select(p => p.DefaultValue).ToArray());
            for (int i = 0; i < 20; ++i) Advance();
            if ((int)Mod("Multiplayer.VirtualBotRegistry").GetProperty("Count")!.GetValue(null)! != 3 ||
                !((Button)panel.FindChild("Add", true, false)).Disabled)
                throw new Exception("three bot limit");
            GD.Print("LOOP_THREE_BOTS_OK");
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
