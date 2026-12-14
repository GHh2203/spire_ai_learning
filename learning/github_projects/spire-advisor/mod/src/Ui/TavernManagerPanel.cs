using System;
using System.Collections.Generic;
using System.Text.Json.Nodes;
using Godot;
using SpireAdvisor.Multiplayer;
using SpireAdvisor.Net;

namespace SpireAdvisor.Ui;

/// <summary>
/// Host Visual Manager for:
///   1. Adding / Configuring 1..3 Virtual AI Teammates (Character + 3-Tier Interaction Mode + Tavern Card Binding + Lobby Sync);
///   2. Team Priority Switch (`尊重真人优先` vs `AI 独立算全队最优`);
///   3. Visual SillyTavern Card Library (Built-in + Search + Import `.png`/`.json`/Folder + Avatar Preview + Cross-Run Bond Memory Viewer);
///   4. Optional LLM API & Voice Configuration (Zero-Key safe: works without API key in pure RL / local tactical signal modes).
/// Uses ONLY plain built-in Godot engine nodes (zero Node subclassing).
/// </summary>
public sealed class TavernManagerPanel
{
    private readonly Config _cfg;
    private readonly string _configPath;
    private readonly AdvisorClient _client;
    private readonly float _scale;

    private readonly CanvasLayer _layer;
    private readonly PanelContainer _panel;
    private readonly Label _toastLabel;
    private readonly VBoxContainer _botRowsBox;
    private readonly Button _priorityHumanBtn;
    private readonly Button _priorityAiBtn;

    // Tavern card library widgets
    private readonly LineEdit _searchEdit;
    private readonly LineEdit _importPathEdit;
    private readonly VBoxContainer _cardsListBox;
    private ulong _bindingTargetBotId;

    // Optional LLM API config widgets
    private readonly LineEdit _apiBaseEdit;
    private readonly LineEdit _apiKeyEdit;
    private readonly LineEdit _apiModelEdit;
    private readonly CheckBox _loreCheck;
    private readonly Label _llmStateBadge;

    public bool Visible => _layer.Visible;

    public Action? ConfigChanged;

    public TavernManagerPanel(Node root, Config cfg, string configPath, AdvisorClient client, float scale)
    {
        _cfg = cfg;
        _configPath = configPath;
        _client = client;
        _scale = scale;

        _layer = new CanvasLayer { Layer = 96, Name = "SpireMateTavernManager", Visible = false };
        root.AddChild(_layer);

        // Dim backdrop
        ColorRect backdrop = new ColorRect
        {
            Color = new Color(0f, 0f, 0f, 0.55f),
            AnchorRight = 1f,
            AnchorBottom = 1f,
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        _layer.AddChild(backdrop);

        StyleBoxFlat boxStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.055f, 0.068f, 0.092f, 0.97f),
            BorderColor = Hud.Gold,
            ShadowColor = new Color(0f, 0f, 0f, 0.65f),
            ShadowSize = (int)(14 * scale),
        };
        boxStyle.SetBorderWidthAll(Math.Max(2, (int)(2 * scale)));
        boxStyle.SetCornerRadiusAll((int)(12 * scale));
        boxStyle.SetContentMarginAll(16 * scale);

        _panel = new PanelContainer
        {
            CustomMinimumSize = new Vector2(880 * scale, 640 * scale),
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        _panel.AddThemeStyleboxOverride("panel", boxStyle);
        _layer.AddChild(_panel);

        VBoxContainer main = new VBoxContainer();
        main.AddThemeConstantOverride("separation", (int)(10 * scale));
        _panel.AddChild(main);

        // ---- Title Bar ----
        HBoxContainer titleRow = new HBoxContainer();
        titleRow.AddThemeConstantOverride("separation", (int)(10 * scale));
        main.AddChild(titleRow);

        Label title = MakeLabel("队伍角色库与聊天模型", 17, Hud.Gold, bold: true);
        title.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        titleRow.AddChild(title);

        _llmStateBadge = MakeLabel("纯 RL 模式（可选填 LLM Key 解锁酒馆对话）", 12, Hud.Mid, bold: true);
        titleRow.AddChild(_llmStateBadge);

        Button closeBtn = MakeButton("✕ 关闭", () => Hide());
        titleRow.AddChild(closeBtn);

        _toastLabel = MakeLabel("", 12, Hud.Good, bold: false);
        main.AddChild(_toastLabel);

        // ---- Scrollable Body ----
        ScrollContainer scroll = new ScrollContainer
        {
            CustomMinimumSize = new Vector2(840 * scale, 540 * scale),
            SizeFlagsVertical = Control.SizeFlags.ExpandFill,
            HorizontalScrollMode = ScrollContainer.ScrollMode.Disabled,
        };
        main.AddChild(scroll);

        VBoxContainer body = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
        };
        body.AddThemeConstantOverride("separation", (int)(12 * scale));
        scroll.AddChild(body);

        // =========================================================================
        // SECTION 1: Virtual AI Teammates (1..4 Bots) & Team Priority
        // =========================================================================
        PanelContainer sec1 = MakeSectionCard(body, "战斗席位");
        VBoxContainer s1v = (VBoxContainer)sec1.GetChild(0);

        HBoxContainer prioRow = new HBoxContainer();
        prioRow.AddThemeConstantOverride("separation", (int)(8 * scale));
        s1v.AddChild(prioRow);
        prioRow.AddChild(MakeLabel("团队决策优先级：", 13, Hud.Cream, bold: true));

        _priorityHumanBtn = MakeButton("👤 尊重真人优先（路线/事件跟随真人，宝箱礼让真人先挑）", () =>
        {
            _cfg.TeamPriorityMode = (int)TeamPriorityMode.RespectHumanFirst;
            _cfg.Save(_configPath);
            RefreshPriorityButtons();
            ConfigChanged?.Invoke();
        });
        _priorityAiBtn = MakeButton("🧠 AI 独立算全队最优（所有 AI 按最高胜率自主投票）", () =>
        {
            _cfg.TeamPriorityMode = (int)TeamPriorityMode.AiTeamOptimal;
            _cfg.Save(_configPath);
            RefreshPriorityButtons();
            ConfigChanged?.Invoke();
        });
        prioRow.AddChild(_priorityHumanBtn);
        prioRow.AddChild(_priorityAiBtn);

        HBoxContainer addRow = new HBoxContainer();
        addRow.AddThemeConstantOverride("separation", (int)(8 * scale));
        s1v.AddChild(addRow);

        addRow.AddChild(MakeButton("＋ 故障机器人（不发言）", () =>
        {
            if (!VirtualLobbyInjector.CanAddBot())
            {
                ShowToast("仅开局前可添加，队伍上限 4 席", isWarn: true);
                return;
            }
            VirtualBotSlot? added = VirtualBotRegistry.Configure(0, "DEFECT", "", "");
            if (added == null) return;
            _bindingTargetBotId = added.BotNetId;
            TrySyncLobbyWithFeedback();
            RebuildBotRows();
        }));

        addRow.AddChild(MakeButton("🔄 同步到选人大厅", () => TrySyncLobbyWithFeedback()));

        addRow.AddChild(MakeButton("🗑️ 清空全部AI 队友", () =>
        {
            if (!AllowRosterEdit()) return;
            VirtualBotRegistry.ClearAllBots();
            VirtualLobbyInjector.SyncBotsIntoActiveLobby();
            RebuildBotRows();
            ShowToast("已清空所有 AI 队友");
        }));

        _botRowsBox = new VBoxContainer();
        _botRowsBox.AddThemeConstantOverride("separation", (int)(6 * scale));
        s1v.AddChild(_botRowsBox);

        // =========================================================================
        // SECTION 2: Visual SillyTavern V2 Card Library & Memory Manager
        // =========================================================================
        PanelContainer sec2 = MakeSectionCard(body, "队伍角色 · 单独导入 PNG 或 JSON");
        VBoxContainer s2v = (VBoxContainer)sec2.GetChild(0);

        HBoxContainer searchRow = new HBoxContainer();
        searchRow.AddThemeConstantOverride("separation", (int)(8 * scale));
        s2v.AddChild(searchRow);

        _searchEdit = MakeLineEdit("输入角色名 / 性格标签 / 职业搜索（留空显示全部）…", 320);
        _searchEdit.TextSubmitted += _ => FetchCardsFromServer();
        searchRow.AddChild(_searchEdit);
        searchRow.AddChild(MakeButton("🔍 搜索角色卡", FetchCardsFromServer));

        HBoxContainer importRow = new HBoxContainer();
        importRow.AddThemeConstantOverride("separation", (int)(8 * scale));
        s2v.AddChild(importRow);

        _importPathEdit = MakeLineEdit("粘贴本地酒馆角色卡 .png / .json 文件路径，或角色卡文件夹路径…", 460);
        importRow.AddChild(_importPathEdit);
        importRow.AddChild(MakeButton("📂 导入文件/文件夹", ImportCardFromPathInput));

        _cardsListBox = new VBoxContainer();
        _cardsListBox.AddThemeConstantOverride("separation", (int)(6 * scale));
        s2v.AddChild(_cardsListBox);

        // =========================================================================
        // SECTION 3: Optional LLM & Voice API Settings
        // =========================================================================
        PanelContainer sec3 = MakeSectionCard(body, "队伍聊天模型 · 伙伴模型请在「聊天设置」中配置");
        VBoxContainer s3v = (VBoxContainer)sec3.GetChild(0);

        _apiBaseEdit = MakeLineEdit("https://api.deepseek.com/v1", 310);
        _apiModelEdit = MakeLineEdit("deepseek-chat", 200);

        HBoxContainer presetRow = new HBoxContainer();
        presetRow.AddThemeConstantOverride("separation", (int)(6 * scale));
        s3v.AddChild(presetRow);
        presetRow.AddChild(MakeLabel("一键预设：", 12, Hud.Muted, bold: false));
        presetRow.AddChild(MakeButton("DeepSeek", () =>
        {
            _apiBaseEdit.Text = "https://api.deepseek.com/v1";
            _apiModelEdit.Text = "deepseek-chat";
        }));
        presetRow.AddChild(MakeButton("SiliconFlow", () =>
        {
            _apiBaseEdit.Text = "https://api.siliconflow.cn/v1";
            _apiModelEdit.Text = "deepseek-ai/DeepSeek-V3";
        }));
        presetRow.AddChild(MakeButton("OpenAI", () =>
        {
            _apiBaseEdit.Text = "https://api.openai.com/v1";
            _apiModelEdit.Text = "gpt-4o-mini";
        }));
        presetRow.AddChild(MakeButton("本地 Ollama (免Key)", () =>
        {
            _apiBaseEdit.Text = "http://127.0.0.1:11434/v1";
            _apiModelEdit.Text = "qwen2.5:7b";
        }));

        HBoxContainer apiRow1 = new HBoxContainer();
        apiRow1.AddThemeConstantOverride("separation", (int)(8 * scale));
        s3v.AddChild(apiRow1);
        apiRow1.AddChild(MakeLabel("API 地址：", 12, Hud.Cream, bold: false));
        apiRow1.AddChild(_apiBaseEdit);
        apiRow1.AddChild(MakeLabel("模型名：", 12, Hud.Cream, bold: false));
        apiRow1.AddChild(_apiModelEdit);

        HBoxContainer apiRow2 = new HBoxContainer();
        apiRow2.AddThemeConstantOverride("separation", (int)(8 * scale));
        s3v.AddChild(apiRow2);
        apiRow2.AddChild(MakeLabel("API Key：", 12, Hud.Cream, bold: false));
        _apiKeyEdit = MakeLineEdit("sk-...（可选填；本地存储在您自己电脑，不会上传他处）", 380);
        _apiKeyEdit.Secret = true;
        apiRow2.AddChild(_apiKeyEdit);

        _loreCheck = new CheckBox
        {
            Text = "为异世界角色卡自动补充《杀戮尖塔2》常识",
            ButtonPressed = true,
            FocusMode = Control.FocusModeEnum.None,
        };
        if (Hud.BodyFont != null) _loreCheck.AddThemeFontOverride("font", Hud.BodyFont);
        _loreCheck.AddThemeFontSizeOverride("font_size", (int)(12 * scale));
        apiRow2.AddChild(_loreCheck);

        apiRow2.AddChild(MakeButton("💾 保存 API 设置", SaveApiConfigToServer));

        VirtualBotRegistry.RosterChanged += RebuildBotRows;
        RefreshPriorityButtons();
        RebuildBotRows();
    }

    public bool IsInputFocused() =>
        Visible && (_searchEdit.HasFocus() || _importPathEdit.HasFocus() || _apiBaseEdit.HasFocus() || _apiKeyEdit.HasFocus() || _apiModelEdit.HasFocus());

    public void Toggle()
    {
        if (Visible) Hide();
        else Open();
    }

    public void Open()
    {
        if (!SpmtNetRelay.IsHostOrSolo)
        {
            return;
        }
        CenterPanel();
        _layer.Visible = true;
        RebuildBotRows();
        FetchStatusFromServer();
        FetchCardsFromServer();
    }

    public void Detach() => VirtualBotRegistry.RosterChanged -= RebuildBotRows;

    public void Hide()
    {
        _layer.Visible = false;
    }

    private void CenterPanel()
    {
        Viewport? vp = _layer.GetViewport();
        Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
        Vector2 sz = new Vector2(880 * _scale, 640 * _scale);
        _panel.Position = new Vector2(Math.Max(20f, (vpSize.X - sz.X) * 0.5f), Math.Max(20f, (vpSize.Y - sz.Y) * 0.5f));
    }

    private void RefreshPriorityButtons()
    {
        bool humanFirst = _cfg.TeamPriorityMode == (int)TeamPriorityMode.RespectHumanFirst;
        _priorityHumanBtn.Modulate = humanFirst ? new Color(0.65f, 1.0f, 0.72f) : new Color(0.75f, 0.75f, 0.75f);
        _priorityAiBtn.Modulate = !humanFirst ? new Color(0.65f, 1.0f, 0.72f) : new Color(0.75f, 0.75f, 0.75f);
    }

    private bool AllowRosterEdit()
    {
        if (VirtualLobbyInjector.CanEditBots()) return true;
        ShowToast("仅房主可在开局前调整我的队伍", true);
        return false;
    }

    private void TrySyncLobbyWithFeedback()
    {
        if (!AllowRosterEdit()) return;
        if (VirtualLobbyInjector.EnsureMultiplayerHostLobby(out string err))
        {
            if (VirtualLobbyInjector.SyncBotsIntoActiveLobby())
            {
                ShowToast($"已将 {VirtualBotRegistry.Count} 名AI 队友同步至选人大厅！");
                return;
            }
        }
        ShowToast($"已保存AI 队友编队（提示：{err}）", isWarn: false);
    }

    private void RebuildBotRows()
    {
        foreach (Node child in _botRowsBox.GetChildren())
        {
            child.QueueFree();
        }
        IReadOnlyList<VirtualBotSlot> bots = VirtualBotRegistry.GetBotsSnapshot();
        if (bots.Count == 0)
        {
            _botRowsBox.AddChild(MakeLabel("暂无 AI 队友。请在「设置 → AI 队友」中选择职业并添加。", 12, Hud.Muted, bold: false));
            return;
        }
        if (VirtualBotRegistry.GetByNetId(_bindingTargetBotId) == null && bots.Count > 0)
        {
            _bindingTargetBotId = bots[0].BotNetId;
        }

        for (int i = 0; i < bots.Count; i++)
        {
            VirtualBotSlot bot = bots[i];
            int seatPreview = i + 1;
            Color seatCol = VirtualBotRegistry.GetSeatColor(seatPreview);

            HBoxContainer row = new HBoxContainer();
            row.AddThemeConstantOverride("separation", (int)(6 * _scale));
            _botRowsBox.AddChild(row);

            bool isSelectedForCard = _bindingTargetBotId == bot.BotNetId;
            Label seatTag = MakeLabel($"{(isSelectedForCard ? "▶ " : "")}队友 {i + 1} · {MateDock.TeamName(bot.CharacterEntry,bot.DisplayName,bot.InteractionMode==BotInteractionMode.TavernPersona)}", 13, seatCol, bold: true);
            seatTag.CustomMinimumSize = new Vector2(150 * _scale, 0);
            row.AddChild(seatTag);

            // Character cycler (5 classes + RANDOM)
            string charCn = VirtualBotRegistry.GetCharacterChineseName(bot.CharacterEntry);
            row.AddChild(MakeButton($"职业: {charCn}", () =>
            {
                if (!AllowRosterEdit()) return;
                int idx = Array.IndexOf(VirtualBotRegistry.SupportedCharacterEntries, bot.CharacterEntry);
                bot.CharacterEntry = VirtualBotRegistry.SupportedCharacterEntries[(idx + 1) % VirtualBotRegistry.SupportedCharacterEntries.Length];
                VirtualLobbyInjector.SyncBotsIntoActiveLobby();
                VirtualBotRegistry.NotifyRosterUpdated();
            }));

            // 3-Tier Interaction Mode cycler
            string modeLabel = bot.InteractionMode switch
            {
                BotInteractionMode.Silent => "不发言",
                BotInteractionMode.LocalTacticalSignal => "战术信号",
                _ => "角色陪玩",
            };
            row.AddChild(MakeButton(modeLabel, () =>
            {
                if (!AllowRosterEdit()) return;
                int next = ((int)bot.InteractionMode % 3) + 1;
                if (next == 3 && (bot.TavernCardId == "" || VirtualBotRegistry.InUse(bot.TavernCardId, bot.BotNetId)))
                    next = (int)BotInteractionMode.Silent;
                bot.InteractionMode = (BotInteractionMode)next;
                SpmtNetRelay.BroadcastBotRosterFromHost();
                VirtualBotRegistry.NotifyRosterUpdated();
            }));

            row.AddChild(MakeButton(isSelectedForCard ? $"当前选中" : "选择队友", () =>
            {
                _bindingTargetBotId = bot.BotNetId;
                RebuildBotRows();
                ShowToast($"已在下方卡库选中为「{bot.DisplayName}」绑定酒馆角色卡");
            }));

            row.AddChild(MakeButton("移除", () =>
            {
                if (!AllowRosterEdit()) return;
                VirtualBotRegistry.RemoveBot(bot.BotNetId);
                VirtualLobbyInjector.SyncBotsIntoActiveLobby();
                RebuildBotRows();
            }));
        }
    }

    private void FetchStatusFromServer()
    {
        JsonObject req = new JsonObject { ["op"] = "spmt_status", ["id"] = 9001 };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (!(reply["ok"]?.GetValue<bool>() ?? false)) return;
            if (reply["companion"] is JsonObject comp)
            {
                _apiBaseEdit.Text = comp["api_base_url"]?.GetValue<string>() ?? _apiBaseEdit.Text;
                _apiModelEdit.Text = comp["model"]?.GetValue<string>() ?? _apiModelEdit.Text;
                _loreCheck.ButtonPressed = comp["inject_sts2_lore"]?.GetValue<bool>() ?? true;
                bool en = comp["llm_enabled"]?.GetValue<bool>() ?? false;
                string masked = comp["api_key_masked"]?.GetValue<string>() ?? "";
                if (!string.IsNullOrEmpty(masked) && string.IsNullOrEmpty(_apiKeyEdit.Text))
                {
                    _apiKeyEdit.PlaceholderText = $"已保存 Key ({masked})";
                }
                _llmStateBadge.Text = en ? "✅ LLM 酒馆陪玩已就绪" : "⚡ 纯 RL + 本地战术信号模式（未配 Key）";
                _llmStateBadge.AddThemeColorOverride("font_color", en ? Hud.Good : Hud.Mid);
            }
        });
    }

    private void SaveApiConfigToServer()
    {
        JsonObject compPatch = new JsonObject
        {
            ["api_base_url"] = _apiBaseEdit.Text.Trim(),
            ["model"] = _apiModelEdit.Text.Trim(),
            ["inject_sts2_lore"] = _loreCheck.ButtonPressed,
        };
        if (!string.IsNullOrWhiteSpace(_apiKeyEdit.Text))
        {
            compPatch["api_key"] = _apiKeyEdit.Text.Trim();
        }
        JsonObject req = new JsonObject
        {
            ["op"] = "spmt_config",
            ["id"] = 9002,
            ["companion"] = compPatch,
        };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (reply["ok"]?.GetValue<bool>() ?? false)
            {
                _apiKeyEdit.Text = "";
                ShowToast("已保存 LLM 与酒馆陪玩配置！");
                FetchStatusFromServer();
            }
            else
            {
                ShowToast("保存失败: " + (reply["error"]?.GetValue<string>() ?? "连接本地服务端失败"), isWarn: true);
            }
        });
    }

    private void FetchCardsFromServer()
    {
        JsonObject req = new JsonObject
        {
            ["op"] = "spmt_list_cards",
            ["id"] = 9003,
            ["query"] = _searchEdit.Text.Trim(),
            ["include_avatar"] = true,
        };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            foreach (Node c in _cardsListBox.GetChildren()) c.QueueFree();
            if (!(reply["ok"]?.GetValue<bool>() ?? false) || reply["cards"] is not JsonArray arr)
            {
                _cardsListBox.AddChild(MakeLabel("正在等待本地 Python 服务就绪以加载酒馆角色卡库…", 12, Hud.Muted, bold: false));
                return;
            }
            if (arr.Count == 0)
            {
                _cardsListBox.AddChild(MakeLabel("未找到匹配的角色卡", 12, Hud.Muted, bold: false));
                return;
            }

            foreach (JsonNode? node in arr)
            {
                if (node is not JsonObject co) continue;
                string cardId = co["card_id"]?.GetValue<string>() ?? "";
                string name = co["name"]?.GetValue<string>() ?? "未命名";
                string tagline = co["tagline"]?.GetValue<string>() ?? "";
                string prefChar = co["preferred_character"]?.GetValue<string>() ?? "AUTO";
                string voiceId = co["voice_id"]?.GetValue<string>() ?? "default_female";
                int runs = co["runs_together"]?.GetValue<int>() ?? 0;
                int wins = co["wins_together"]?.GetValue<int>() ?? 0;
                string bond = co["bond_summary"]?.GetValue<string>() ?? "";
                string avatarB64 = co["avatar_png_b64"]?.GetValue<string>() ?? "";

                HBoxContainer itemRow = new HBoxContainer();
                itemRow.AddThemeConstantOverride("separation", (int)(10 * _scale));
                _cardsListBox.AddChild(itemRow);

                // Optional PNG Portrait Thumbnail
                if (!string.IsNullOrEmpty(avatarB64))
                {
                    try
                    {
                        byte[] pngBytes = Convert.FromBase64String(avatarB64);
                        Image img = new Image();
                        if (img.LoadPngFromBuffer(pngBytes) == Error.Ok)
                        {
                            TextureRect tr = new TextureRect
                            {
                                Texture = ImageTexture.CreateFromImage(img),
                                CustomMinimumSize = new Vector2(44 * _scale, 44 * _scale),
                                ExpandMode = TextureRect.ExpandModeEnum.IgnoreSize,
                                StretchMode = TextureRect.StretchModeEnum.KeepAspectCovered,
                            };
                            itemRow.AddChild(tr);
                        }
                    }
                    catch { }
                }

                VBoxContainer infoCol = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                string bondBadge = runs > 0 ? $"  |  💞 并肩 {runs} 局 (胜 {wins} 局)" : "";
                infoCol.AddChild(MakeLabel($"🎴 {name}  [{VirtualBotRegistry.GetCharacterChineseName(prefChar)}]{bondBadge}", 13, Hud.Cream, bold: true));
                string subLine = string.IsNullOrEmpty(bond) ? tagline : $"{tagline}\n记忆摘要：{bond}";
                Label subLbl = MakeLabel(subLine, 11, Hud.Muted, bold: false);
                subLbl.AutowrapMode = TextServer.AutowrapMode.WordSmart;
                infoCol.AddChild(subLbl);
                itemRow.AddChild(infoCol);

                itemRow.AddChild(MakeButton("设为队友的聊天角色", () =>
                {
                    if (!AllowRosterEdit()) return;
                    VirtualBotSlot? bot = VirtualBotRegistry.GetByNetId(_bindingTargetBotId);
                    if (bot == null) { ShowToast("请先选择一位 AI 队友", true); return; }
                    if (VirtualBotRegistry.InUse(cardId, bot.BotNetId)) { ShowToast("这个角色已经入队", true); return; }
                    bot.DisplayName = name;
                    bot.TavernCardId = cardId;
                    bot.VoiceId = voiceId;
                    bot.AvatarPngB64 = avatarB64;
                    bot.InteractionMode = BotInteractionMode.TavernPersona;
                    VirtualBotRegistry.NotifyRosterUpdated();
                    VirtualLobbyInjector.SyncBotsIntoActiveLobby();
                    ShowToast($"已将角色卡「{name}」绑定至 AI 队友！");
                }));

                if (runs > 0 || !string.IsNullOrEmpty(bond))
                {
                    itemRow.AddChild(MakeButton("清空记忆", () =>
                    {
                        JsonObject mReq = new JsonObject
                        {
                            ["op"] = "spmt_memory",
                            ["id"] = 9005,
                            ["card_id"] = cardId,
                            ["action"] = "clear",
                        };
                        _client.PostSpireMateRpc(mReq, null, _ =>
                        {
                            ShowToast($"已清空「{name}」的跨局记忆");
                            FetchCardsFromServer();
                        });
                    }));
                }
            }
        });
    }

    private void ImportCardFromPathInput()
    {
        string p = _importPathEdit.Text.Trim().Trim('"');
        if (string.IsNullOrEmpty(p))
        {
            ShowToast("请先输入本地 .png / .json 角色卡路径或文件夹路径", isWarn: true);
            return;
        }
        bool isDir = System.IO.Directory.Exists(p);
        JsonObject req = new JsonObject
        {
            ["op"] = "spmt_import_card",
            ["id"] = 9004,
            [isDir ? "folder" : "path"] = p,
        };
        _client.PostSpireMateRpc(req, null, reply =>
        {
            if (reply["ok"]?.GetValue<bool>() ?? false)
            {
                _importPathEdit.Text = "";
                ShowToast("🎉 酒馆角色卡导入成功！");
                FetchCardsFromServer();
            }
            else
            {
                ShowToast("导入失败: " + (reply["error"]?.GetValue<string>() ?? "路径无效或非酒馆卡格式"), isWarn: true);
            }
        });
    }

    private PanelContainer MakeSectionCard(VBoxContainer parent, string heading)
    {
        StyleBoxFlat st = new StyleBoxFlat
        {
            BgColor = new Color(0.085f, 0.10f, 0.135f, 0.92f),
            BorderColor = new Color(Hud.GoldDim, 0.65f),
        };
        st.SetBorderWidthAll(1);
        st.SetCornerRadiusAll((int)(8 * _scale));
        st.SetContentMarginAll(12 * _scale);

        PanelContainer pc = new PanelContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        pc.AddThemeStyleboxOverride("panel", st);
        parent.AddChild(pc);

        VBoxContainer v = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        v.AddThemeConstantOverride("separation", (int)(8 * _scale));
        pc.AddChild(v);
        v.AddChild(MakeLabel(heading, 14, Hud.Gold, bold: true));
        return pc;
    }

    private Label MakeLabel(string text, int size, Color color, bool bold)
    {
        Label l = new Label { Text = text };
        Font? f = bold ? (Hud.BoldFont ?? Hud.BodyFont) : Hud.BodyFont;
        if (f != null) l.AddThemeFontOverride("font", f);
        l.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(size * _scale)));
        l.AddThemeColorOverride("font_color", color);
        return l;
    }

    private Button MakeButton(string text, Action onClick)
    {
        Button b = new Button
        {
            Text = " " + text + " ",
            FocusMode = Control.FocusModeEnum.None,
        };
        if (Hud.BodyFont != null) b.AddThemeFontOverride("font", Hud.BodyFont);
        b.AddThemeFontSizeOverride("font_size", Math.Max(11, (int)(12 * _scale)));
        b.Pressed += () => { if (SpmtNetRelay.IsHostOrSolo) onClick(); else Hide(); };
        return b;
    }

    private LineEdit MakeLineEdit(string placeholder, float minWidth)
    {
        LineEdit e = new LineEdit
        {
            PlaceholderText = placeholder,
            CustomMinimumSize = new Vector2(minWidth * _scale, 30 * _scale),
        };
        if (Hud.BodyFont != null) e.AddThemeFontOverride("font", Hud.BodyFont);
        e.AddThemeFontSizeOverride("font_size", Math.Max(11, (int)(12 * _scale)));
        return e;
    }

    private void ShowToast(string msg, bool isWarn = false)
    {
        _toastLabel.Text = msg;
        _toastLabel.AddThemeColorOverride("font_color", isWarn ? Hud.Mid : Hud.Good);
    }
}
