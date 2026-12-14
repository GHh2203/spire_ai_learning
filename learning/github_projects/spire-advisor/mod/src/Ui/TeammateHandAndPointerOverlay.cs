using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Localization.DynamicVars;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Multiplayer.Transport;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Multiplayer;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;
using SpireAdvisor.Game;
using SpireAdvisor.Multiplayer;

namespace SpireAdvisor.Ui;

/// <summary>
/// In-combat Teammate & AI Bot Hand Viewer + Live Colored Bezier Card-Play Aiming Pointers.
/// Uses ONLY plain built-in Godot nodes (zero Node subclassing).
///
/// Interaction & Layout Rules:
/// 1. Click-to-Toggle (no accidental hover popups):
///    - Click a teammate/Bot's top-left portrait OR their standing character model in combat -> opens their live hand;
///    - Click the same teammate/Bot again (or `[×]`) -> hides the hand panel;
///    - Click a different teammate/Bot -> switches immediately to that teammate/Bot.
///    - Standing character clicks are guarded by `IsLocalPlayerBusyTargeting()` so playing an ally-targeted card
///      or throwing a potion at a teammate is NEVER intercepted!
/// 2. Alive vs. Dead Zero-Overlap Adaptive Positioning:
///    - Local player ALIVE (bottom card slot has player's own hand): compact card strip anchored in the upper safe zone
///      (`Y = 104 * scale`, well above bottom 70% hand fan), auto-fading (`alpha = 0.25`) if local player drags a card.
///    - Local player DEAD in combat (bottom card slot is empty): takes over the vacant bottom-center hand tray
///      with large first-person spectator cards (`[👁 阵亡观战：2P · 角色名]`).
/// 3. Dual Linked Visual Spectator Markers:
///    - Seat-colored header on the card bar + matching highlight ring & `👁 查看中` badge on BOTH the inspected
///      teammate's top-left portrait AND their standing character model on the battlefield.
/// 4. Live Colored Bezier Targeting Arrows & Card Badges:
///    - Draws smooth quadratic Bezier curves + arrowheads + floating `[2P ▸ 牌名(费)]` badges for both real human
///      teammates dragging cards and Virtual AI Bots during their pre-play pacing window.
/// </summary>
public sealed class TeammateHandAndPointerOverlay
{
    private const int MaxCardSlots = 12;
    private const int BezierSegments = 20;

    private sealed class CardSlotUi
    {
        public PanelContainer Box = null!;
        public StyleBoxFlat Style = null!;
        public Label Header = null!;
        public Label Title = null!;
        public Label Stats = null!;
    }

    private sealed class PointerUi
    {
        public Line2D Curve = null!;
        public Polygon2D ArrowHead = null!;
        public PanelContainer BadgeBox = null!;
        public StyleBoxFlat BadgeStyle = null!;
        public Label BadgeLabel = null!;
    }

    private readonly Config _cfg;
    private readonly float _scale;
    private readonly CanvasLayer _layer;

    // Hand viewer UI
    private readonly PanelContainer _handPanel;
    private readonly StyleBoxFlat _handPanelStyle;
    private readonly Label _handTitleLabel;
    private readonly Label _handMetaLabel;
    private readonly Button _closeBtn;
    private readonly HBoxContainer _cardsRow;
    private readonly List<CardSlotUi> _cardSlots = new List<CardSlotUi>(MaxCardSlots);

    // Linked spectator highlight frames (0 = top-left avatar, 1 = standing creature model)
    private readonly Panel[] _spectatorFrames = new Panel[2];
    private readonly StyleBoxFlat[] _spectatorFrameStyles = new StyleBoxFlat[2];
    private readonly Label _spectatorCreatureTag;

    // 4-seat Bezier aiming pointers
    private readonly PointerUi[] _pointers = new PointerUi[4];

    private int _inspectedSeat = -1;
    private bool _deadAutoDismissed;
    private bool _wasLocalDead;
    private bool _prevMouseLeftDown;
    private double _nextDragBroadcastSec;
    private bool _sentDragActive;

    public TeammateHandAndPointerOverlay(Node root, Config cfg, float scale)
    {
        _cfg = cfg;
        _scale = scale;
        _layer = new CanvasLayer { Layer = 88, Name = "SpireMateHandAndPointers" };
        root.AddChild(_layer);

        // 1. Build Bezier Aiming Pointers (seats 0..3)
        for (int s = 0; s < 4; s++)
        {
            Color c = VirtualBotRegistry.GetSeatColor(s);
            Line2D line = new Line2D
            {
                Width = 3.5f * scale,
                DefaultColor = new Color(c.R, c.G, c.B, 0.88f),
                BeginCapMode = Line2D.LineCapMode.Round,
                EndCapMode = Line2D.LineCapMode.Round,
                JointMode = Line2D.LineJointMode.Round,
                Visible = false,
            };
            _layer.AddChild(line);

            Polygon2D head = new Polygon2D
            {
                Color = new Color(c.R, c.G, c.B, 0.95f),
                Polygon = new[]
                {
                    new Vector2(0, 0),
                    new Vector2(-14 * scale, -7 * scale),
                    new Vector2(-11 * scale, 0),
                    new Vector2(-14 * scale, 7 * scale),
                },
                Visible = false,
            };
            _layer.AddChild(head);

            StyleBoxFlat bStyle = new StyleBoxFlat
            {
                BgColor = new Color(0.06f, 0.08f, 0.11f, 0.92f),
                BorderColor = c,
            };
            bStyle.SetBorderWidthAll(Math.Max(1, (int)(2 * scale)));
            bStyle.SetCornerRadiusAll((int)(6 * scale));
            bStyle.SetContentMarginAll(6 * scale);

            PanelContainer bBox = new PanelContainer
            {
                MouseFilter = Control.MouseFilterEnum.Ignore,
                Visible = false,
            };
            bBox.AddThemeStyleboxOverride("panel", bStyle);
            Label bLbl = MakeLabel(13, Hud.Cream, bold: true);
            bBox.AddChild(bLbl);
            _layer.AddChild(bBox);

            _pointers[s] = new PointerUi
            {
                Curve = line,
                ArrowHead = head,
                BadgeBox = bBox,
                BadgeStyle = bStyle,
                BadgeLabel = bLbl,
            };
        }

        // 2. Build Linked Spectator Highlight Rings (Avatar + Standing Character)
        for (int i = 0; i < 2; i++)
        {
            StyleBoxFlat st = new StyleBoxFlat
            {
                BgColor = new Color(1f, 1f, 1f, 0.04f),
                BorderColor = Hud.Gold,
            };
            st.SetBorderWidthAll(Math.Max(2, (int)(2.5f * scale)));
            st.SetCornerRadiusAll((int)(10 * scale));
            Panel p = new Panel
            {
                MouseFilter = Control.MouseFilterEnum.Ignore,
                Visible = false,
            };
            p.AddThemeStyleboxOverride("panel", st);
            _layer.AddChild(p);
            _spectatorFrames[i] = p;
            _spectatorFrameStyles[i] = st;
        }
        _spectatorCreatureTag = MakeLabel(12, Hud.Cream, bold: true);
        _spectatorCreatureTag.Visible = false;
        _layer.AddChild(_spectatorCreatureTag);

        // 3. Build Teammate Hand Panel
        _handPanelStyle = new StyleBoxFlat
        {
            BgColor = new Color(0.05f, 0.065f, 0.09f, 0.90f),
            BorderColor = Hud.Gold,
            ShadowColor = new Color(0f, 0f, 0f, 0.50f),
            ShadowSize = (int)(10 * scale),
        };
        _handPanelStyle.SetBorderWidthAll(Math.Max(2, (int)(2 * scale)));
        _handPanelStyle.SetCornerRadiusAll((int)(10 * scale));
        _handPanelStyle.SetContentMarginAll(10 * scale);

        _handPanel = new PanelContainer
        {
            Name = "SpireMateTeammateHand",
            MouseFilter = Control.MouseFilterEnum.Pass,
            Visible = false,
        };
        _handPanel.AddThemeStyleboxOverride("panel", _handPanelStyle);
        _layer.AddChild(_handPanel);

        VBoxContainer outer = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        outer.AddThemeConstantOverride("separation", (int)(6 * scale));
        _handPanel.AddChild(outer);

        HBoxContainer hdrRow = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        hdrRow.AddThemeConstantOverride("separation", (int)(10 * scale));
        outer.AddChild(hdrRow);

        _handTitleLabel = MakeLabel(14, Hud.Cream, bold: true);
        hdrRow.AddChild(_handTitleLabel);

        _handMetaLabel = MakeLabel(12, Hud.Muted, bold: false);
        _handMetaLabel.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        hdrRow.AddChild(_handMetaLabel);

        _closeBtn = new Button
        {
            Text = " × 收起 ",
            FocusMode = Control.FocusModeEnum.None,
            MouseFilter = Control.MouseFilterEnum.Stop,
        };
        if (Hud.BodyFont != null) _closeBtn.AddThemeFontOverride("font", Hud.BodyFont);
        _closeBtn.AddThemeFontSizeOverride("font_size", (int)(12 * scale));
        _closeBtn.Pressed += () =>
        {
            _inspectedSeat = -1;
            if (_wasLocalDead) _deadAutoDismissed = true;
            HideHandViewer();
        };
        hdrRow.AddChild(_closeBtn);

        _cardsRow = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        _cardsRow.AddThemeConstantOverride("separation", (int)(6 * scale));
        outer.AddChild(_cardsRow);

        for (int i = 0; i < MaxCardSlots; i++)
        {
            StyleBoxFlat cs = new StyleBoxFlat
            {
                BgColor = new Color(0.10f, 0.12f, 0.16f, 0.95f),
                BorderColor = new Color(0.45f, 0.50f, 0.60f, 0.9f),
            };
            cs.SetBorderWidthAll(Math.Max(1, (int)(2 * scale)));
            cs.SetCornerRadiusAll((int)(7 * scale));
            cs.SetContentMarginAll(7 * scale);

            PanelContainer cardBox = new PanelContainer
            {
                CustomMinimumSize = new Vector2(108 * scale, 96 * scale),
                MouseFilter = Control.MouseFilterEnum.Pass,
                Visible = false,
            };
            cardBox.AddThemeStyleboxOverride("panel", cs);

            VBoxContainer cv = new VBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            cv.AddThemeConstantOverride("separation", (int)(3 * scale));
            cardBox.AddChild(cv);

            Label chdr = MakeLabel(11, Hud.Gold, bold: true);
            Label ctitle = MakeLabel(13, Hud.Cream, bold: true);
            ctitle.AutowrapMode = TextServer.AutowrapMode.WordSmart;
            Label cstats = MakeLabel(11, new Color(0.78f, 0.85f, 0.92f), bold: false);
            cstats.AutowrapMode = TextServer.AutowrapMode.WordSmart;

            cv.AddChild(chdr);
            cv.AddChild(ctitle);
            cv.AddChild(cstats);
            _cardsRow.AddChild(cardBox);

            _cardSlots.Add(new CardSlotUi
            {
                Box = cardBox,
                Style = cs,
                Header = chdr,
                Title = ctitle,
                Stats = cstats,
            });
        }
    }

    public void Update()
    {
        RunManager? rm = RunManager.Instance;
        RunState? run = rm?.DebugOnlyGetState();
        CombatManager? cm = CombatManager.Instance;
        if (rm == null || run == null || cm == null || !cm.IsInProgress || run.Players.Count <= 1 || NRun.Instance == null)
        {
            _inspectedSeat = -1;
            _deadAutoDismissed = false;
            _wasLocalDead = false;
            HideAll();
            return;
        }

        int localSeat = Scanner.ResolveLocalSeat(run);
        Player localPlayer = run.Players[localSeat];
        bool localDead = localPlayer.Creature.IsDead;
        if (localDead != _wasLocalDead)
        {
            _wasLocalDead = localDead;
            if (!localDead) _deadAutoDismissed = false;
        }

        // If local player died and bottom card tray is empty, auto-open first living teammate unless manually closed!
        if (localDead && _inspectedSeat < 0 && !_deadAutoDismissed)
        {
            for (int s = 0; s < run.Players.Count; s++)
            {
                if (s != localSeat && !run.Players[s].Creature.IsDead)
                {
                    _inspectedSeat = s;
                    break;
                }
            }
        }

        bool localBusyDragging = DetectAndBroadcastLocalCardDrag(run, localSeat);
        HandleTeammateClickToggle(run, localSeat, localBusyDragging);
        RenderHandViewer(run, localSeat, localDead, localBusyDragging);
        RenderAimPointers(run, localSeat);
    }

    private void HandleTeammateClickToggle(RunState run, int localSeat, bool localBusyDragging)
    {
        bool leftDown = Input.IsMouseButtonPressed(MouseButton.Left);
        bool justPressed = leftDown && !_prevMouseLeftDown;
        _prevMouseLeftDown = leftDown;
        if (!justPressed) return;

        // Ignore clicks if settings/capstone modal is open
        if (NModalContainer.Instance?.OpenModal != null) return;

        Viewport? vp = _layer.GetViewport();
        if (vp == null) return;
        Vector2 mousePos = vp.GetMousePosition();

        // Don't re-toggle if user clicked the hand panel's own close button
        if (_handPanel.Visible && _closeBtn.GetGlobalRect().HasPoint(mousePos))
        {
            return;
        }

        // 1) Check click on top-left Multiplayer Player Portrait (NMultiplayerPlayerState)
        int clickedSeat = FindClickedPortraitSeat(run, mousePos);

        // 2) Empty-Hand Guarded click on standing NCreature character model in combat!
        if (clickedSeat < 0 && !localBusyDragging && !IsLocalPlayerBusyTargeting())
        {
            clickedSeat = FindClickedStandingAllySeat(run, localSeat, mousePos);
        }

        if (clickedSeat >= 0 && clickedSeat != localSeat && clickedSeat < run.Players.Count)
        {
            if (_inspectedSeat == clickedSeat)
            {
                // Click again -> disappear!
                _inspectedSeat = -1;
                if (_wasLocalDead) _deadAutoDismissed = true;
            }
            else
            {
                _inspectedSeat = clickedSeat;
                _deadAutoDismissed = false;
            }
        }
    }

    private static bool IsLocalPlayerBusyTargeting()
    {
        try
        {
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && GodotObject.IsInstanceValid(hand) && hand.IsInCardSelection)
            {
                return true;
            }
            NRun? nrun = NRun.Instance;
            if (nrun != null && GodotObject.IsInstanceValid(nrun))
            {
                if (CurrentCardPlay(hand) != null) return true;
                NTargetManager? tm = nrun.GlobalUi?.TargetManager;
                if (tm != null && GodotObject.IsInstanceValid(tm) && tm.Visible)
                {
                    // Check if TargetManager is actively targeting a potion/card
                    if (tm.IsProcessingInput()) return true;
                }
            }
        }
        catch { }
        return false;
    }

    private static int FindClickedPortraitSeat(RunState run, Vector2 mousePos)
    {
        NRun? nrun = NRun.Instance;
        Control? container = nrun?.GlobalUi?.MultiplayerPlayerContainer;
        if (container == null || !GodotObject.IsInstanceValid(container)) return -1;

        foreach (NMultiplayerPlayerState stateNode in Assist.FindAll<NMultiplayerPlayerState>(container))
        {
            if (!GodotObject.IsInstanceValid(stateNode) || !stateNode.IsVisibleInTree() || stateNode.Player == null)
            {
                continue;
            }
            Control hit = (Control?)stateNode.Hitbox ?? stateNode;
            if (ScreenRect(hit).HasPoint(mousePos))
            {
                return run.GetPlayerSlotIndex(stateNode.Player);
            }
        }
        return -1;
    }

    private static int FindClickedStandingAllySeat(RunState run, int localSeat, Vector2 mousePos)
    {
        NCombatRoom? combat = NCombatRoom.Instance;
        if (combat == null || !GodotObject.IsInstanceValid(combat)) return -1;

        for (int s = 0; s < run.Players.Count; s++)
        {
            if (s == localSeat) continue;
            NCreature? cNode = combat.GetCreatureNode(run.Players[s].Creature);
            Control? hit = cNode != null && GodotObject.IsInstanceValid(cNode) ? cNode.Hitbox : null;
            if (hit != null && GodotObject.IsInstanceValid(hit) && hit.IsVisibleInTree() && ScreenRect(hit).HasPoint(mousePos))
            {
                return s;
            }
        }
        return -1;
    }

    // The hand owns the active drag. Walking the entire NRun tree every frame
    // used to allocate a list and visit every child even when no card was held.
    private static NCardPlay? CurrentCardPlay(NPlayerHand? hand)
    {
        if (!GodotObject.IsInstanceValid(hand)) return null;
        NCardPlay? play = hand!._currentCardPlay;
        return GodotObject.IsInstanceValid(play) && play!.IsInsideTree() && play.Card != null ? play : null;
    }

    private bool DetectAndBroadcastLocalCardDrag(RunState run, int localSeat)
    {
        NRun? nrun = NRun.Instance;
        if (nrun == null || !GodotObject.IsInstanceValid(nrun)) return false;

        NCardPlay? activePlay = CurrentCardPlay(NPlayerHand.Instance);

        double nowSec = Time.GetTicksMsec() / 1000.0;
        if (activePlay?.Card == null)
        {
            if (_sentDragActive)
            {
                _sentDragActive = false;
                JsonObject clr = new JsonObject
                {
                    ["spmt"] = "aim",
                    ["seat"] = localSeat,
                    ["clear"] = true,
                };
                if (SpmtNetRelay.IsHostOrSolo) SpmtNetRelay.BroadcastFromHost(clr, null, NetTransferMode.Unreliable);
                else SpmtNetRelay.SendToHostFromClient(clr, null, NetTransferMode.Unreliable);
            }
            return false;
        }

        if (!_cfg.ShareCardPointer || nowSec < _nextDragBroadcastSec) return true;
        _nextDragBroadcastSec = nowSec + 0.065; // ~15 Hz
        _sentDragActive = true;

        CardModel card = activePlay.Card;
        Viewport? vp = _layer.GetViewport();
        Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
        Vector2 mPos = vp?.GetMousePosition() ?? (vpSize * 0.5f);

        int hoveredCreatureOrd = FindHoveredCreatureOrdinal(mPos);
        string title = card.Title + (card.IsUpgraded ? "+" : "");
        string cost = card.EnergyCost.CostsX ? "X费" : $"{Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.All))}费";
        int ctype = card.Type switch
        {
            CardType.Attack => 0,
            CardType.Skill => 1,
            CardType.Power => 2,
            _ => 3,
        };

        JsonObject pkt = new JsonObject
        {
            ["spmt"] = "aim",
            ["seat"] = localSeat,
            ["title"] = title,
            ["cost"] = cost,
            ["ctype"] = ctype,
            ["tgt"] = hoveredCreatureOrd,
            ["nx"] = Math.Clamp(mPos.X / Math.Max(1f, vpSize.X), 0f, 1f),
            ["ny"] = Math.Clamp(mPos.Y / Math.Max(1f, vpSize.Y), 0f, 1f),
            ["bot"] = false,
        };
        if (SpmtNetRelay.IsHostOrSolo) SpmtNetRelay.BroadcastFromHost(pkt, null, NetTransferMode.Unreliable);
        else SpmtNetRelay.SendToHostFromClient(pkt, null, NetTransferMode.Unreliable);
        return true;
    }

    private static int FindHoveredCreatureOrdinal(Vector2 mousePos)
    {
        NCombatRoom? combat = NCombatRoom.Instance;
        CombatState? cs = CombatManager.Instance?.DebugOnlyGetState();
        if (combat == null || !GodotObject.IsInstanceValid(combat) || cs == null) return -1;

        IReadOnlyList<Creature> all = cs.Creatures;
        for (int i = 0; i < all.Count; i++)
        {
            if (all[i].IsDead) continue;
            Control? hit = combat.GetCreatureNode(all[i])?.Hitbox;
            if (hit != null && GodotObject.IsInstanceValid(hit) && ScreenRect(hit).HasPoint(mousePos))
            {
                return i;
            }
        }
        return -1;
    }

    private void RenderHandViewer(RunState run, int localSeat, bool localDead, bool localBusyDragging)
    {
        if (_inspectedSeat < 0 || _inspectedSeat >= run.Players.Count || _inspectedSeat == localSeat)
        {
            HideHandViewer();
            return;
        }

        Player target = run.Players[_inspectedSeat];
        PlayerCombatState? pcs = target.PlayerCombatState;
        if (pcs == null)
        {
            HideHandViewer();
            return;
        }

        Color seatColor = VirtualBotRegistry.GetSeatColor(_inspectedSeat);
        VirtualBotSlot? bot = VirtualBotRegistry.GetBotForSeat(run, _inspectedSeat);
        string seatName = VirtualBotRegistry.GetSeatDisplayName(run, _inspectedSeat);
        string charCn = VirtualBotRegistry.GetCharacterChineseName(target.Character?.Id.Entry);
        string roleTag = bot != null ? "🤖 AI" : "👤 队友";
        string modePrefix = localDead ? "👁 阵亡观战中" : "👁 正在查看";

        _handPanelStyle.BorderColor = seatColor;
        _handTitleLabel.AddThemeColorOverride("font_color", seatColor);
        _handTitleLabel.Text = $"{modePrefix}：{_inspectedSeat + 1}P · {seatName} [{roleTag}·{charCn}]";
        _handMetaLabel.Text = target.Creature.IsDead
            ? "（该角色本场已阵亡）"
            : $"⚡ 能量 {pcs.Energy}/{pcs.MaxEnergy}   |   手牌 {pcs.Hand.Cards.Count}   |   抽牌堆 {pcs.DrawPile.Cards.Count}   |   弃牌堆 {pcs.DiscardPile.Cards.Count}";

        IReadOnlyList<CardModel> hand = pcs.Hand.Cards;
        float cardW = (localDead ? 132f : 110f) * _scale;
        float cardH = (localDead ? 124f : 96f) * _scale;

        for (int i = 0; i < MaxCardSlots; i++)
        {
            CardSlotUi slot = _cardSlots[i];
            if (i >= hand.Count)
            {
                slot.Box.Visible = false;
                continue;
            }
            CardModel card = hand[i];
            slot.Box.CustomMinimumSize = new Vector2(cardW, cardH);
            bool isBotPlanned = bot?.PlannedCard != null && ReferenceEquals(bot.PlannedCard, card);

            Color typeBorder = card.Type switch
            {
                CardType.Attack => new Color(0.92f, 0.36f, 0.32f, 0.95f),
                CardType.Skill => new Color(0.32f, 0.68f, 0.96f, 0.95f),
                CardType.Power => new Color(0.95f, 0.78f, 0.28f, 0.95f),
                _ => new Color(0.55f, 0.55f, 0.62f, 0.90f),
            };
            slot.Style.BorderColor = isBotPlanned ? new Color(1f, 0.88f, 0.30f, 1f) : typeBorder;
            slot.Style.BgColor = isBotPlanned
                ? new Color(0.18f, 0.16f, 0.08f, 0.96f)
                : new Color(0.09f, 0.11f, 0.15f, 0.94f);

            string costStr = card.EnergyCost.CostsX
                ? "X费"
                : $"{Math.Max(0, card.EnergyCost.GetWithModifiers(CostModifiers.All))}费";
            string typeCn = card.Type switch
            {
                CardType.Attack => "攻击",
                CardType.Skill => "技能",
                CardType.Power => "能力",
                CardType.Status => "状态",
                CardType.Curse => "诅咒",
                _ => "卡牌",
            };
            slot.Header.Text = isBotPlanned ? $"⚡{costStr} · ★AI拟出" : $"⚡{costStr} · {typeCn}";
            slot.Header.AddThemeColorOverride("font_color", isBotPlanned ? new Color(1f, 0.90f, 0.35f) : typeBorder);

            slot.Title.Text = card.Title + (card.IsUpgraded ? "+" : "");
            slot.Title.AddThemeColorOverride("font_color", card.IsUpgraded ? Hud.Good : Hud.Cream);

            slot.Stats.Text = ExtractCardLiveNumbers(card);
            slot.Box.TooltipText = SafeCardTooltip(card);
            slot.Box.Visible = true;
        }

        // Empty-hand message placeholder
        if (hand.Count == 0)
        {
            CardSlotUi s0 = _cardSlots[0];
            s0.Box.CustomMinimumSize = new Vector2(200 * _scale, 64 * _scale);
            s0.Style.BorderColor = new Color(seatColor, 0.4f);
            s0.Header.Text = "空手牌";
            s0.Title.Text = target.Creature.IsDead ? "角色已阵亡" : "当前手牌已打空";
            s0.Stats.Text = "";
            s0.Box.Visible = true;
        }

        _handPanel.Visible = true;
        _handPanel.ResetSize();

        // Adaptive anti-overlap positioning:
        // - ALIVE: Upper safe strip (Y = 102 * scale, strictly <= 66% viewport height), translucent & click-through while local player drags!
        // - DEAD: Takes over the vacant bottom-center card slot!
        Viewport? vp = _layer.GetViewport();
        Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
        Vector2 pSize = _handPanel.Size;
        float centeredX = Math.Clamp((vpSize.X - pSize.X) * 0.5f, 18f * _scale, Math.Max(18f * _scale, vpSize.X - pSize.X - 340f * _scale));

        if (localDead)
        {
            float bottomY = Math.Max(120f, vpSize.Y - pSize.Y - 26f * _scale);
            _handPanel.Position = new Vector2(centeredX, bottomY);
            _handPanel.Modulate = Colors.White;
            _handPanel.MouseFilter = Control.MouseFilterEnum.Pass;
        }
        else
        {
            float safeTopY = Math.Min(102f * _scale, vpSize.Y * 0.66f - pSize.Y);
            _handPanel.Position = new Vector2(centeredX, Math.Max(68f * _scale, safeTopY));
            _handPanel.Modulate = localBusyDragging ? new Color(1f, 1f, 1f, 0.25f) : Colors.White;
            _handPanel.MouseFilter = localBusyDragging ? Control.MouseFilterEnum.Ignore : Control.MouseFilterEnum.Pass;
        }

        UpdateLinkedSpectatorHighlights(target, seatColor, _inspectedSeat, seatName);
    }

    private void UpdateLinkedSpectatorHighlights(Player target, Color seatColor, int seat, string seatName)
    {
        // Frame 0: Top-left portrait
        Control? portraitHit = FindPortraitControl(target);
        if (portraitHit != null)
        {
            Rect2 r = ScreenRect(portraitHit).Grow(4f * _scale);
            _spectatorFrameStyles[0].BorderColor = seatColor;
            _spectatorFrames[0].Position = r.Position;
            _spectatorFrames[0].Size = r.Size;
            _spectatorFrames[0].Visible = true;
        }
        else
        {
            _spectatorFrames[0].Visible = false;
        }

        // Frame 1: Standing NCreature model in combat
        Control? creatureHit = NCombatRoom.Instance != null && GodotObject.IsInstanceValid(NCombatRoom.Instance)
            ? NCombatRoom.Instance.GetCreatureNode(target.Creature)?.Hitbox
            : null;
        if (creatureHit != null && GodotObject.IsInstanceValid(creatureHit) && creatureHit.IsVisibleInTree())
        {
            Rect2 cr = ScreenRect(creatureHit).Grow(4f * _scale);
            _spectatorFrameStyles[1].BorderColor = seatColor;
            _spectatorFrames[1].Position = cr.Position;
            _spectatorFrames[1].Size = cr.Size;
            _spectatorFrames[1].Visible = true;

            _spectatorCreatureTag.Text = $"👁 正在看 {seat + 1}P·{seatName} 的手牌";
            _spectatorCreatureTag.AddThemeColorOverride("font_color", seatColor);
            _spectatorCreatureTag.Position = new Vector2(cr.Position.X, cr.End.Y + 4f * _scale);
            _spectatorCreatureTag.Visible = true;
        }
        else
        {
            _spectatorFrames[1].Visible = false;
            _spectatorCreatureTag.Visible = false;
        }
    }

    private void RenderAimPointers(RunState run, int localSeat)
    {
        if (!_cfg.ShowTeammatePointers)
        {
            for (int s = 0; s < 4; s++) HidePointer(s);
            return;
        }

        double nowSec = Time.GetTicksMsec() / 1000.0;
        Viewport? vp = _layer.GetViewport();
        Vector2 vpSize = vp?.GetVisibleRect().Size ?? new Vector2(1920, 1080);
        CombatState? cs = CombatManager.Instance?.DebugOnlyGetState();
        NCombatRoom? combat = NCombatRoom.Instance;

        for (int s = 0; s < 4; s++)
        {
            if (s == localSeat || s >= run.Players.Count)
            {
                HidePointer(s);
                continue;
            }
            LiveAimPointer? aim = VirtualBotRegistry.GetAimPointer(s, nowSec);
            if (aim == null || string.IsNullOrEmpty(aim.CardTitle))
            {
                HidePointer(s);
                continue;
            }

            Player srcPlayer = run.Players[s];
            Vector2 startPos = ResolveSeatOriginScreenPos(srcPlayer, combat, s);
            Vector2 endPos = ResolveAimTargetScreenPos(aim, cs, combat, vpSize, startPos);

            PointerUi ui = _pointers[s];
            Vector2 mid = (startPos + endPos) * 0.5f;
            float lift = Math.Clamp(startPos.DistanceTo(endPos) * 0.28f, 45f * _scale, 150f * _scale);
            Vector2 ctrl = new Vector2(mid.X, Math.Min(startPos.Y, endPos.Y) - lift);

            Vector2[] pts = new Vector2[BezierSegments + 1];
            for (int k = 0; k <= BezierSegments; k++)
            {
                float t = k / (float)BezierSegments;
                float u = 1f - t;
                pts[k] = u * u * startPos + 2f * u * t * ctrl + t * t * endPos;
            }
            ui.Curve.Points = pts;
            ui.Curve.Visible = true;

            Vector2 tangent = (pts[BezierSegments] - pts[BezierSegments - 1]).Normalized();
            ui.ArrowHead.Position = endPos;
            ui.ArrowHead.Rotation = tangent.Angle();
            ui.ArrowHead.Visible = true;

            string seatName = VirtualBotRegistry.GetSeatDisplayName(run, s);
            string costPart = string.IsNullOrEmpty(aim.CostText) ? "" : $" ({aim.CostText})";
            string prefix = aim.IsBotPreview ? $"🤖 {s + 1}P·{seatName} 拟出" : $"🎯 {s + 1}P·{seatName}";
            ui.BadgeLabel.Text = $"{prefix} ▸ [{aim.CardTitle}{costPart}]";
            Vector2 apex = pts[BezierSegments / 2];
            ui.BadgeBox.Position = apex - new Vector2(70f * _scale, 34f * _scale);
            ui.BadgeBox.Visible = true;
        }
    }

    private static Vector2 ResolveSeatOriginScreenPos(Player player, NCombatRoom? combat, int seat)
    {
        if (combat != null && GodotObject.IsInstanceValid(combat))
        {
            Control? hit = combat.GetCreatureNode(player.Creature)?.Hitbox;
            if (hit != null && GodotObject.IsInstanceValid(hit) && hit.IsVisibleInTree())
            {
                Rect2 r = ScreenRect(hit);
                return new Vector2(r.Position.X + r.Size.X * 0.65f, r.Position.Y + r.Size.Y * 0.35f);
            }
        }
        Control? pHit = FindPortraitControl(player);
        if (pHit != null)
        {
            Rect2 pr = ScreenRect(pHit);
            return pr.GetCenter();
        }
        return new Vector2(120f, 180f + seat * 80f);
    }

    private static Vector2 ResolveAimTargetScreenPos(
        LiveAimPointer aim,
        CombatState? cs,
        NCombatRoom? combat,
        Vector2 vpSize,
        Vector2 fallbackOrigin)
    {
        if (aim.TargetCreatureOrdinal >= 0 && cs != null && aim.TargetCreatureOrdinal < cs.Creatures.Count && combat != null && GodotObject.IsInstanceValid(combat))
        {
            Control? hit = combat.GetCreatureNode(cs.Creatures[aim.TargetCreatureOrdinal])?.Hitbox;
            if (hit != null && GodotObject.IsInstanceValid(hit))
            {
                return ScreenRect(hit).GetCenter();
            }
        }
        if (aim.NormX >= 0f && aim.NormY >= 0f)
        {
            return new Vector2(aim.NormX * vpSize.X, aim.NormY * vpSize.Y);
        }
        // Untargeted card (e.g. AOE / self block / power): aim cleanly toward center arena
        return new Vector2(Math.Max(fallbackOrigin.X + 220f, vpSize.X * 0.54f), vpSize.Y * 0.42f);
    }

    private static Control? FindPortraitControl(Player target)
    {
        Control? container = NRun.Instance?.GlobalUi?.MultiplayerPlayerContainer;
        if (container == null || !GodotObject.IsInstanceValid(container)) return null;
        foreach (NMultiplayerPlayerState st in Assist.FindAll<NMultiplayerPlayerState>(container))
        {
            if (GodotObject.IsInstanceValid(st) && ReferenceEquals(st.Player, target))
            {
                return (Control?)st.Hitbox ?? st;
            }
        }
        return null;
    }

    private static string ExtractCardLiveNumbers(CardModel card)
    {
        try
        {
            List<string> parts = new List<string>(3);
            foreach (KeyValuePair<string, DynamicVar> kv in card.DynamicVars)
            {
                decimal val = kv.Value.PreviewValue;
                string k = kv.Key;
                if (k.Contains("Damage", StringComparison.OrdinalIgnoreCase))
                    parts.Add($"攻{(int)val}");
                else if (k.Contains("Block", StringComparison.OrdinalIgnoreCase))
                    parts.Add($"盾{(int)val}");
                else if (parts.Count < 2 && val > 0)
                    parts.Add($"{k}:{(int)val}");
            }
            return parts.Count > 0 ? string.Join(" · ", parts) : "";
        }
        catch
        {
            return "";
        }
    }

    private static string SafeCardTooltip(CardModel card)
    {
        try
        {
            string desc = card.GetDescriptionForPile(PileType.Hand) ?? "";
            // Strip Godot BBCode tags for clean plain tooltip
            desc = System.Text.RegularExpressions.Regex.Replace(desc, @"\[/?[^\]]+\]", "");
            return $"{card.Title}{(card.IsUpgraded ? "+" : "")}\n{desc}".Trim();
        }
        catch
        {
            return card.Title;
        }
    }

    private static Rect2 ScreenRect(Control c) => c.GetGlobalTransformWithCanvas() * new Rect2(Vector2.Zero, c.Size);

    private Label MakeLabel(int fontSize, Color color, bool bold)
    {
        Label l = new Label { MouseFilter = Control.MouseFilterEnum.Ignore };
        Font? f = bold ? (Hud.BoldFont ?? Hud.BodyFont) : Hud.BodyFont;
        if (f != null) l.AddThemeFontOverride("font", f);
        l.AddThemeFontSizeOverride("font_size", Math.Max(10, (int)(fontSize * _scale)));
        l.AddThemeColorOverride("font_color", color);
        return l;
    }

    private void HideHandViewer()
    {
        _handPanel.Visible = false;
        _spectatorFrames[0].Visible = false;
        _spectatorFrames[1].Visible = false;
        _spectatorCreatureTag.Visible = false;
    }

    private void HidePointer(int seat)
    {
        PointerUi p = _pointers[seat];
        p.Curve.Visible = false;
        p.ArrowHead.Visible = false;
        p.BadgeBox.Visible = false;
    }

    private void HideAll()
    {
        HideHandViewer();
        for (int s = 0; s < 4; s++) HidePointer(s);
    }
}
