using System;
using System.Collections.Generic;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Pooling;
using System.Text.Json.Nodes;
using Godot;
using InputEvent = Godot.InputEvent;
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

/// <summary>Native card visuals only. Never create a second playable hand or reparent a player's cards.</summary>
public sealed class TeammateHandAndPointerOverlay
{
    private readonly Config _cfg;
    private readonly float _scale;
    private readonly CanvasLayer _layer;
    private readonly Control _tray;
    private readonly Label _caption, _target;
    private readonly Button _close;
    private readonly Panel _ring;
    private readonly StyleBoxFlat _outline;
    private int _inspectedSeat=-1;
    private bool _deadAutoDismissed, _wasLocalDead;
    private bool _blocked;
    private Rect2 _companion,_hud;
    private Vector2? _pointer;
    private static TeammateHandAndPointerOverlay? _active;
    internal static void Install(HarmonyLib.Harmony harmony){
        var input=HarmonyLib.AccessTools.Method(typeof(NGame),"_Input",new[]{typeof(InputEvent)});
        harmony.Patch(input,prefix:new HarmonyLib.HarmonyMethod(typeof(TeammateHandAndPointerOverlay),nameof(OnInput)));
    }
    private static bool OnInput(InputEvent __0){
        if(_active==null||_active._combat==null)return true;
        if(__0 is InputEventMouse motion)_active._pointer=motion.Position;
        if(__0 is not InputEventMouseButton{ButtonIndex:MouseButton.Left,Pressed:true} &&
           __0 is not InputEventKey{Keycode:Key.Escape,Pressed:true,Echo:false})return true;
        try{
            if(!_active.HandleInput(__0))return true;
            _active._layer.GetViewport().SetInputAsHandled();
            return false;
        }catch(Exception ex){
            GD.PushWarning("[SpireMate] inspect input: "+ex.Message);
            return true;
        }
    }
    private static bool Covered()=>NModalContainer.Instance?.OpenModal!=null ||
        NRun.Instance?.GlobalUi?.Overlays?.ScreenCount>0;
    private bool HandleInput(InputEvent ev){
        if(_blocked||Covered()||IsLocalPlayerBusyTargeting()||CombatManager.Instance?.IsInProgress!=true)return false;
        if(ev is InputEventKey){
            if(!_tray.Visible)return false;
            Close();return true;
        }
        var mouse=((InputEventMouseButton)ev).Position;
        if(_companion.HasPoint(mouse)||_hud.HasPoint(mouse)||(_close.IsVisibleInTree()&&_close.GetGlobalRect().HasPoint(mouse)))return false;
        var run=RunManager.Instance?.DebugOnlyGetState();
        if(run==null)return false;
        int local=Scanner.ResolveLocalSeat(run);
        int clicked=FindClickedPortraitSeat(run,mouse);
        if(clicked==-2)return false; // leave the native nameplate and its detail window alone
        if(clicked<0)clicked=FindClickedStandingAllySeat(run,local,mouse);
        if(clicked<0||clicked>=run.Players.Count||clicked==local||run.Players[clicked].Creature.IsDead)return false;
        if(clicked==_inspectedSeat)Close();
        else{_inspectedSeat=clicked;_deadAutoDismissed=false;}
        return true;
    }
    private double _nextDragBroadcastSec;
    private bool _sentDragActive;
    private Player? _subject;
    private CombatState? _combat;
    private readonly List<Preview> _cards=new();
    private readonly List<Preview> _ordered=new();
    private Preview? _hover;
    private ulong _nextStats, _hoverAt, _lastTick;
    private int _resourceHash;
    private bool _refresh;
    private sealed class Preview {
        internal readonly CardModel Model;
        internal readonly NCard View;
        internal Vector2 Center;
        internal Vector2 Size;
        internal float Angle;
        internal int Fingerprint;
        internal bool Fresh=true;
        private readonly List<(Control Node, Control.MouseFilterEnum Mouse, Control.FocusModeEnum Focus)> _input=new();
        internal Preview(CardModel model,NCard view) {
            Model=model;
            View=view;
            DisableInput(view);
        }
        // NCard nodes are pooled. Return every changed control with its original input settings.
        private void DisableInput(Node node) {
            if(node is Control c && (c.MouseFilter!=Control.MouseFilterEnum.Ignore || c.FocusMode!=Control.FocusModeEnum.None)) {
                _input.Add((c,c.MouseFilter,c.FocusMode));
                c.MouseFilter=Control.MouseFilterEnum.Ignore;
                c.FocusMode=Control.FocusModeEnum.None;
            }
            foreach(Node child in node.GetChildren()) DisableInput(child);
        }
        internal void RestoreInput() {
            foreach(var (control,mouse,focus) in _input) {
                if(!GodotObject.IsInstanceValid(control))continue;
                control.MouseFilter=mouse;
                control.FocusMode=focus;
            }
            _input.Clear();
        }
        internal bool Under(Vector2 point) {
            var local=(point-Center).Rotated(-Angle);
            return Mathf.Abs(local.X)<Size.X*.5f && Mathf.Abs(local.Y)<Size.Y*.5f;
        }
    }
    internal static int HandIndex(Player player,CardModel model){
        var cards=player.PlayerCombatState?.Hand.Cards;
        if(cards!=null)for(int i=0;i<cards.Count;i++)
            if(ReferenceEquals(cards[i],model))return i;
        return -1;
    }

    public TeammateHandAndPointerOverlay(Node root, Config cfg, float scale)
    {
        _cfg=cfg; _scale=scale; _active=this;
        _layer=new CanvasLayer {Layer=88, Name="SpireMateHandAndPointers"};
        root.AddChild(_layer);
        _tray=new Control{Name="SpireMateTeammateHand",MouseFilter=Control.MouseFilterEnum.Ignore,Visible=false};
        _layer.AddChild(_tray);
        _caption=MakeLabel(18,Hud.Cream,true);
        _caption.Name="Watching";_caption.ZIndex=200;
        _caption.TextOverrunBehavior=TextServer.OverrunBehavior.TrimEllipsis;
        _caption.ClipText=true;_caption.HorizontalAlignment=HorizontalAlignment.Center;
        _target=MakeLabel(16,Hud.Gold,true);
        _target.Name="CurrentTarget";_target.ZIndex=201;
        foreach(var label in new[]{_caption,_target}){
            label.AddThemeConstantOverride("outline_size",5);
            label.AddThemeColorOverride("font_outline_color",new Color("120e13"));
            _tray.AddChild(label);
        }
        _close=new Button{Name="CloseSpectator", Text="×", Flat=true,ZIndex=202,
            FocusMode=Control.FocusModeEnum.None, TooltipText="收起队友手牌"};
        _close.Pressed+=Close;_tray.AddChild(_close);
        _outline=new StyleBoxFlat{BgColor=Colors.Transparent, BorderColor=Hud.Gold};
        _outline.SetCornerRadiusAll(25);_outline.SetBorderWidthAll(2);
        _ring=new Panel{MouseFilter=Control.MouseFilterEnum.Ignore};
        _ring.AddThemeStyleboxOverride("panel",_outline);_tray.AddChild(_ring);
    }
    private void Close(){
        _inspectedSeat=-1;
        _deadAutoDismissed=_wasLocalDead;
        Hide();
    }
    private static void Recycle(Preview p){
        if(!GodotObject.IsInstanceValid(p.View))return;
        p.View.Visible=false;
        p.View.GetParent()?.RemoveChild(p.View);
        p.RestoreInput();
        p.View.Position=Vector2.Zero;
        p.View.Scale=Vector2.One;p.View.Rotation=0;p.View.Modulate=Colors.White;p.View.ZIndex=0;
        NodePool.Free(p.View);
    }
    private void Hide(){
        _tray.Visible=false;
        _hover=null; _subject=null;_target.Visible=false;
        foreach(var p in _cards)Recycle(p);
        _cards.Clear();_ordered.Clear();
    }
    internal void Dispose(){
        if(ReferenceEquals(_active,this))_active=null;
        if(GodotObject.IsInstanceValid(_layer)){
            Hide();_layer.QueueFree();
        }
    }
    public void Update(Rect2 companion,Rect2 hud,bool blocked)
    {
        var run=RunManager.Instance?.DebugOnlyGetState();
        var manager=CombatManager.Instance;
        var combat=manager?.DebugOnlyGetState();
        _blocked=blocked;_companion=companion;_hud=hud;
        if(run==null||combat==null||manager?.IsInProgress!=true||run.Players.Count<=1||NRun.Instance==null){
            if(_combat!=null)Hide();
            _inspectedSeat=-1;_combat=null;_wasLocalDead=_deadAutoDismissed=false;
            _sentDragActive=false;_pointer=null;
            return;
        }
        if(!ReferenceEquals(_combat,combat)){
            Hide();_combat=combat;_inspectedSeat=-1;_deadAutoDismissed=false;
        }
        int local=Scanner.ResolveLocalSeat(run);
        if((uint)local>=run.Players.Count || run.Players[local].NetId!=MegaCrit.Sts2.Core.Context.LocalContext.NetId){
            Hide();return;
        }
        bool dead=run.Players[local].Creature.IsDead;
        if(dead!=_wasLocalDead){
            _deadAutoDismissed=false;
            _refresh=true;
            if(!dead)_inspectedSeat=-1;
            _wasLocalDead=dead;
        }
        bool Valid(int s)=>s>=0&&s<run.Players.Count&&s!=local&&!run.Players[s].Creature.IsDead;
        if(!Valid(_inspectedSeat)){
            _inspectedSeat=-1;
            if(dead&&!_deadAutoDismissed)
                for(int i=0;i<run.Players.Count;i++)if(Valid(i)){_inspectedSeat=i;break;}
        }
        var vp=_layer.GetViewport();
        var mouse=_pointer??vp.GetMousePosition();
        bool busy=DetectAndBroadcastLocalCardDrag(run,local)||IsLocalPlayerBusyTargeting();
        if(_inspectedSeat>=0&&Covered()){_tray.Visible=false;return;}
        if(!Valid(_inspectedSeat)){if(_subject!=null)Hide();return;}
        var player=run.Players[_inspectedSeat];
        if(player.PlayerCombatState==null){Hide();return;}
        if(!ReferenceEquals(_subject,player)){Hide();_subject=player;_refresh=true;}
        _tray.Visible=true;
        _close.MouseFilter=busy||blocked?Control.MouseFilterEnum.Ignore:Control.MouseFilterEnum.Stop;
        _tray.Modulate=busy?new Color(1,1,1,.14f):Colors.White;
        bool canHover=!busy&&!blocked&&!companion.HasPoint(mouse)&&!hud.HasPoint(mouse);
        Render(run,player,combat,dead,vp.GetVisibleRect().Size,companion,hud,mouse,canHover);
    }

    // Match identical-looking cards by model instance, not title. Reordering never creates a second copy.
    private void Bind(IReadOnlyList<CardModel> hand) {
        bool same=_cards.Count==hand.Count;
        for(int i=0;same&&i<hand.Count;i++)same=ReferenceEquals(hand[i],_cards[i].Model);
        if(same)return;
        _ordered.Clear();
        foreach(var model in hand){
            Preview? match=null;
            for(int i=0;i<_cards.Count;i++)if(ReferenceEquals(_cards[i].Model,model)){
                match=_cards[i];_cards.RemoveAt(i);break;
            }
            if(match==null){
                var view=NCard.Create(model)!;
                _tray.AddChild(view);
                view.Visible=false;
                match=new Preview(model,view);
            }
            _ordered.Add(match);
        }
        foreach(var old in _cards)Recycle(old);
        _cards.Clear();_cards.AddRange(_ordered);_ordered.Clear();
        _hover=null;_refresh=true;
    }
    // The game provides indexed transforms through 10 cards. Interpolate only for larger modded hands.
    private static (Vector2 Pos,float Angle) Slot(int count,int index){
        int n=Math.Min(count,10);
        float x=count>n?(n-1f)*index/(count-1):index;
        int a=(int)x, b=Math.Min(a+1,n-1);
        return (HandPosHelper.GetPosition(n,a).Lerp(HandPosHelper.GetPosition(n,b),x-a),
            Mathf.DegToRad(Mathf.Lerp(HandPosHelper.GetAngle(n,a),HandPosHelper.GetAngle(n,b),x-a)));
    }
    private static int StateKey(CardModel card){
        var hash=new HashCode();
        hash.Add(card.CurrentUpgradeLevel);
        hash.Add(card.EnergyCost.CostsX);
        hash.Add(card.CurrentStarCost);
        if(!card.EnergyCost.CostsX)hash.Add(card.EnergyCost.GetWithModifiers(CostModifiers.All));
        foreach(var item in card.DynamicVars)hash.Add(item.Value.BaseValue);
        return hash.ToHashCode();
    }
    private static void LeaveSpace(ref float left,ref float right,Rect2 rect,float top,float bottom){
        if(!rect.HasArea()||rect.End.Y<top||rect.Position.Y>bottom||rect.End.X<=left||rect.Position.X>=right)return;
        if(rect.Position.X-left>right-rect.End.X){
            if(rect.Position.X-left>360)right=rect.Position.X-12;
        }else if(right-rect.End.X>360)left=rect.End.X+12;
    }
    private void Render(RunState run, Player player, CombatState combat,bool dead,Vector2 viewport,
        Rect2 companion,Rect2 hud,Vector2 mouse,bool canHover){
        var state=player.PlayerCombatState!;
        Bind(state.Hand.Cards);
        int n=_cards.Count;
        ulong now=Time.GetTicksMsec();
        var color=VirtualBotRegistry.GetSeatColor(_inspectedSeat);
        bool changed=_refresh || now>=_nextStats;
        if(changed){
            _nextStats=now+110;
            string who=VirtualBotRegistry.GetSeatDisplayName(run,_inspectedSeat);
            string mode=dead?"观战":"手牌";
            string count=n==0?"暂无手牌":$"{n} 张";
            _caption.Text=$"{mode}   ·   {_inspectedSeat+1}P  {who}    {count}    能量 {state.Energy}/{state.MaxEnergy}";
            if(dead)
                _caption.Text += $"    抽牌 {state.DrawPile.Cards.Count}    弃牌 {state.DiscardPile.Cards.Count}    消耗 {state.ExhaustPile.Cards.Count}";
            _caption.AddThemeColorOverride("font_color",color.Lerp(Hud.Cream,.62f));
            var hit=FindPortraitControl(player);
            _ring.Visible=hit!=null;
            if(hit!=null){
                var bounds=ScreenRect(hit).Grow(1);
                _ring.Position=bounds.Position;_ring.Size=bounds.Size;
                _outline.BorderColor=new Color(color,.8f);
            }
        }
        float unit=Math.Min(viewport.X/1920f,viewport.Y/1080f);
        float left=dead?12:Math.Min(viewport.X*.22f,320*unit),right=viewport.X-12;
        float top=dead?viewport.Y-420*unit:86*unit,bottom=dead?viewport.Y:420*unit;
        LeaveSpace(ref left,ref right,companion,top,bottom);
        LeaveSpace(ref left,ref right,hud,top,bottom);
        float span=Math.Max(1,right-left);
        float handScale=n==0?1:HandPosHelper.GetScale(Math.Min(10,n)).X;
        float extent=n==0?170:Math.Abs(Slot(n,0).Pos.X)+195*handScale;
        float factor=Math.Min(unit*(dead?1f:.59f),span/(extent*2));
        float center=Mathf.Clamp(viewport.X*.5f,left+extent*factor,Math.Max(left+extent*factor,right-extent*factor));
        float anchor=dead?viewport.Y:unit*141+(50+211*handScale)*factor;
        float labelY=dead?viewport.Y-(50+211*handScale)*factor-58*unit:90*unit;
        float width=Math.Max(1,Math.Min((dead?720:410)*_scale,span-40));
        _caption.Size=new Vector2(width,36*unit);
        _caption.Position=new Vector2(center-width*.5f,labelY).Round();
        _close.Position=new Vector2(center+width*.5f,labelY-2).Round();
        _close.Size=new Vector2(32,32)*_scale;
        if(n==0){_caption.Visible=_close.Visible=true;_target.Visible=false;_refresh=false;return;}

        int active=-1;
        var intent=_cfg.ShowTeammatePointers?VirtualBotRegistry.GetAimPointer(_inspectedSeat,now/1000.0):null;
        if(intent!=null && intent.HandCount==n && (uint)intent.HandIndex<n && _cards[intent.HandIndex].Model.Id.Entry==intent.CardKey)
            active=intent.HandIndex;
        _target.Visible=false;
        Preview? hover=null;
        for(int i=0;i<n;i++){
            var preview=_cards[i];
            var slot=Slot(n,i);
            preview.Center=new Vector2(center,anchor)+slot.Pos*factor;
            preview.Size=new Vector2(300,422)*handScale*factor;
            preview.Angle=slot.Angle;
            if(canHover&&preview.Under(mouse))hover=preview;
        }
        if(_hover!=hover){_hover=hover;_hoverAt=now;}
        bool focusing=hover!=null&&now-_hoverAt>=105;
        // Keep the full-size card clear of the spectator nameplate.
        _caption.Visible=_close.Visible=!focusing;
        int resource=HashCode.Combine(state.Energy,player.Creature.CurrentHp,player.Creature.Block,n);
        float smoothing=1-Mathf.Exp(-.021f*Math.Min(now-_lastTick,100));
        _lastTick=now;
        for(int i=0;i<n;i++){
            var p=_cards[i];var view=p.View;
            bool focus=focusing&&hover==p;
            if(changed||focus&&view.ZIndex!=150){
                int key=StateKey(p.Model);
                if(p.Fresh||key!=p.Fingerprint||resource!=_resourceHash||focus&&view.ZIndex!=150){
                    view.UpdateVisuals(PileType.Hand,CardPreviewMode.Normal);
                    p.Fingerprint=key;
                }
            }
            var pos=p.Center;
            float angle=p.Angle,scale=factor*handScale;
            if(focus){
                angle=0; scale=Math.Min(1.14f*unit,span/306f);
                pos.Y=dead?viewport.Y-231*scale:Math.Max(pos.Y,top+226*scale);
                pos.X=Mathf.Clamp(pos.X,left+150*scale,Math.Max(left+150*scale,right-150*scale));
            }else if(active==i){
                pos.Y-=21*unit;
            }
            float mix=p.Fresh?1:smoothing;
            view.Position=view.Position.Lerp(pos,mix);
            view.Rotation=Mathf.LerpAngle(view.Rotation,angle,mix);
            view.Scale=view.Scale.Lerp(Vector2.One*scale,mix);
            view.ZIndex=focus?150:active==i?120:i;
            view.Modulate=dead||focus||active==i?Colors.White:new Color(.90f,.96f,1,.69f);
            view.Visible=true;p.Fresh=false;
            if(active==i&&intent!=null&&(uint)intent.TargetCreatureOrdinal<combat.Creatures.Count){
                var target=combat.Creatures[intent.TargetCreatureOrdinal];
                if(!target.IsDead){
                    _target.Text="› "+target.Name;
                    _target.ResetSize();
                    _target.Position=new Vector2(pos.X-_target.Size.X*.5f,dead?Math.Min(pos.Y-212*scale-30,labelY-32*unit):pos.Y+213*scale).Round();
                    _target.Visible=true;
                }
            }
        }
        _refresh=false;
        if(changed)_resourceHash=resource;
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
                    if (tm._completionSource is { Task.IsCompleted:false }) return true;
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
                var icon=stateNode.GetNodeOrNull<Control>("CharacterIcon");
                var bounds=icon!=null?ScreenRect(icon).Grow(6):new Rect2(ScreenRect(hit).Position,new Vector2(65,64));
                return bounds.HasPoint(mousePos)?run.GetPlayerSlotIndex(stateNode.Player):-2;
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
            ["handCount"] = run.Players[localSeat].PlayerCombatState?.Hand.Cards.Count ?? -1,
            ["handIndex"] = HandIndex(run.Players[localSeat], card),
            ["cardKey"] = card.Id.Entry,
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

    private static Control? FindPortraitControl(Player target)
    {
        Control? container = NRun.Instance?.GlobalUi?.MultiplayerPlayerContainer;
        if (container == null || !GodotObject.IsInstanceValid(container)) return null;
        foreach (NMultiplayerPlayerState st in Assist.FindAll<NMultiplayerPlayerState>(container))
        {
            if (GodotObject.IsInstanceValid(st) && ReferenceEquals(st.Player, target))
            {
                return st.GetNodeOrNull<Control>("CharacterIcon") ?? (Control?)st.Hitbox ?? st;
            }
        }
        return null;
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

}
