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
        }
        finally { loader.Resolving -= Resolve; }
    }
}
