using System;
using Godot;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    private enum Page { Chat, Menu, Partner, Model, Squad, Options, Control }
    private Page _page;
    private HBoxContainer _quick=null!;
    private int _savedCaret;
    private void ToggleSkin(Button b,bool on){
        _t.Paint(b,false,Jade);
        b.Alignment=HorizontalAlignment.Left;
        b.AddThemeStyleboxOverride("normal",_t.Box(on?Tea:Sand,Colors.Transparent,15,14,9));
        b.AddThemeColorOverride("font_color",on?Jade:Paper);
        b.SetMeta("is_on",on);
        if(!b.HasMeta("switch_ready")){
            b.SetMeta("switch_ready",true);
            b.Draw+=()=>{
                bool yes=b.GetMeta("is_on").AsBool();
                var origin=new Vector2(b.Size.X-_t.Px(57),b.Size.Y*.5f);
                var rect=new Rect2(origin-_t.Size(0,12),_t.Size(43,24));
                b.DrawStyleBox(_t.Box(yes?Jade:new Color("b9afb0"),Colors.Transparent,12,0,0),rect);
                b.DrawCircle(origin+_t.Size(yes?31:12,0),9*_t.S,Surface,true,-1,true);
            };
        }
        b.QueueRedraw();
    }
    private VBoxContainer _chat = null!, _menu = null!, _identity=null!, _partnerTools=null!;
    private ScrollContainer _book=null!;
    private Button _barTavern=null!, _teamLibrary=null!, _startChat=null!;
    private Button _gear=null!,_back=null!,_portraitButton=null!;
    private Label _title=null!,_teamTitle=null!,_emptyCaption=null!;
    private Control _empty=null!;
    private HBoxContainer _pickHere=null!;
    private bool _resumeInput,_resumeStrip;
    public int LocalSeat {get;set;}=-1;

    private VBoxContainer Column(Control parent,int gap=10){
        var box=new VBoxContainer {SizeFlagsHorizontal=Control.SizeFlags.ExpandFill};
        box.AddThemeConstantOverride("separation",_t.Px(gap));parent.AddChild(box);
        return box;
    }
    private Label Heading(Control parent,string label){
        return _t.Text(parent,label,17,Mist,true);
    }
    private static void Flex(Control parent,bool vertical=false){
        var f=new Control{MouseFilter=Control.MouseFilterEnum.Ignore};
        if(vertical)f.SizeFlagsVertical=Control.SizeFlags.ExpandFill;else f.SizeFlagsHorizontal=Control.SizeFlags.ExpandFill;
        parent.AddChild(f);
    }
    private Control Glyph(Control parent,string icon,float width,Color color){
        var c=new Control{CustomMinimumSize=_t.Size(width,width),MouseFilter=Control.MouseFilterEnum.Ignore,
            SizeFlagsVertical=Control.SizeFlags.ShrinkCenter};
        parent.AddChild(c);
        c.Draw+=()=>{
            float k=width*_t.S/32;
            Vector2 V(float x,float y)=>new Vector2(x*k,y*k);
            void Line(float x,float y,float u,float v,float w=2.4f){
                c.DrawLine(V(x,y),V(u,v),color,w*k,true);
                c.DrawCircle(V(x,y),k*w*.5f,color);c.DrawCircle(V(u,v),k*w*.5f,color);
            }
            void Ring(float x,float y,float r)=>c.DrawArc(V(x,y),r*k,0,Mathf.Tau,40,color,2.3f*k,true);
            void Dot(float x,float y,float r)=>c.DrawCircle(V(x,y),r*k,color,true,-1,true);
            switch(icon){
                case "dots": Dot(6,16,2.6f);Dot(16,16,2.6f);Dot(26,16,2.6f);break;
                case "back": Line(20,6,10,16);Line(10,16,20,26);break;
                case "next": Line(12,7,21,16);Line(21,16,12,25);break;
                case "close": Line(7,7,25,25);Line(7,25,25,7);break;
                case "gear": Ring(16,16,9.5f);Ring(16,16,3.6f);
                    for(int i=0;i<8;i++){
                        var dir=Vector2.Right.Rotated(i*Mathf.Pi/4);
                        c.DrawLine(V(16,16)+dir*9*k,V(16,16)+dir*13.4f*k,color,4*k,true);
                    }break;
                case "heart":
                    var points=new Vector2[60];
                    for(int i=0;i<60;i++){
                        float a=i*Mathf.Tau/60, s=Mathf.Sin(a);
                        points[i]=V(16+13*s*s*s,15-.81f*(13*Mathf.Cos(a)-5*Mathf.Cos(2*a)-2*Mathf.Cos(3*a)-Mathf.Cos(4*a)));
                    }
                    c.DrawColoredPolygon(points,color);break;
                case "key": Ring(21,11,7);Dot(23,9,1.5f);Line(16,16,5,27,3);Line(7,25,10,28,3);Line(11,21,14,24,3);break;
                case "bot": Line(16,4,16,9);Dot(16,4,2.4f);
                    c.DrawStyleBox(_t.Box(Colors.Transparent,color,width*.19f,0,0),new Rect2(V(4,9),V(24,17)));
                    Line(11,16,11,19,3);Line(21,16,21,19,3);Line(2,15,2,20);Line(30,15,30,20);break;
                case "tune":
                    Line(4,10,10,10);Ring(14,10,4);Line(18,10,28,10);
                    Line(4,22,15,22);Ring(19,22,4);Line(23,22,28,22);break;
                case "bolt":Line(6,16,26,16);Line(16,6,16,26);break;
                case "star":
                    c.DrawColoredPolygon(new[]{V(16,1),V(20,12),V(30,16),V(20,20),V(16,31),V(12,20),V(2,16),V(12,12)},color);break;
            }
        };return c;
    }
    private Button IconButton(Control parent,string name,string icon,string hint,Action callback){
        var b=_t.ActionButton(parent,name,"",callback);b.TooltipText=hint;
        b.CustomMinimumSize=_t.Size(46,46);b.SizeFlagsVertical=Control.SizeFlags.ShrinkCenter;
        foreach(string st in new[]{"normal","hover","pressed"})
            b.AddThemeStyleboxOverride(st,_t.Box(st=="normal"?Sand:Tea,Colors.Transparent,23,0,0));
        Glyph(b,icon,25,Paper).Position=_t.Size(10.5f,10.5f);
        return b;
    }
    private Button Entry(Control parent,string name,string icon,string title,string note,Color tint,Action go){
        var b=_t.ActionButton(parent,name,"",go,true);
        b.CustomMinimumSize=_t.Size(0,84);
        b.AddThemeStyleboxOverride("normal",_t.Box(Surface,Rim,20,0,0));
        b.AddThemeStyleboxOverride("hover",_t.Box(Surface.Lerp(tint,.06f),tint,20,0,0));
        var box=new HBoxContainer{MouseFilter=Control.MouseFilterEnum.Ignore};
        b.AddChild(box);box.SetAnchorsAndOffsetsPreset(Control.LayoutPreset.FullRect);
        box.OffsetLeft=_t.Px(14);box.OffsetRight=-_t.Px(16);
        box.AddThemeConstantOverride("separation",_t.Px(15));
        var medallion=new PanelContainer{CustomMinimumSize=_t.Size(54,54),SizeFlagsVertical=Control.SizeFlags.ShrinkCenter,MouseFilter=Control.MouseFilterEnum.Ignore};
        medallion.AddThemeStyleboxOverride("panel",_t.Box(Surface.Lerp(tint,.14f),Colors.Transparent,27,11,11));
        box.AddChild(medallion);Glyph(medallion,icon,32,tint);
        var words=Column(box,2);words.MouseFilter=Control.MouseFilterEnum.Ignore;words.SizeFlagsVertical=Control.SizeFlags.ShrinkCenter;
        _t.Text(words,title,22,Paper,true,true);
        _t.Text(words,note,17,Mist,false,true);
        Glyph(box,"next",19,Mist);
        return b;
    }
    private void SetPage(Page page){
        if(page==Page.Squad&&!_host.Visible)return;
        if(_page==Page.Chat && page!=Page.Chat){
            _resumeInput=_input.HasFocus();
            _editing=false;_input.ReleaseFocus();
        }
        if(_page==Page.Partner&&page!=Page.Partner){CloseEditor();CloseProfile();_picker.Reparent(_pickHere,false);}
        if(page!=Page.Model && page!=Page.Partner)ClosePersonal();
        _page=page;
        _quick.Visible=false;
        float tall=page switch{Page.Menu=>_host.Visible?610:516,Page.Model=>696,Page.Options=>550,Page.Control=>394,
            Page.Partner=>697,Page.Squad=>648,_=>662};
        Panel.CustomMinimumSize=_t.Size(496,tall);
        Panel.ResetSize();
        bool chat=page==Page.Chat;
        _chat.Visible=chat;_book.Visible=!chat;
        _title.Visible=_back.Visible=!chat;
        _barTavern.Visible=_gear.Visible=_identity.Visible=_avatar.Visible=chat;
        _title.Text=page switch{ Page.Menu=>"设置",Page.Partner=>"酒馆",Page.Model=>"聊天设置",Page.Control=>"我的托管",
            Page.Options=>"显示与记忆",Page.Squad=>"AI 队友",_=>""};
        _menu.Visible=page==Page.Menu;
        _options.Visible=page==Page.Options;
        _control.Visible=page==Page.Control;
        if(page!=Page.Squad){_fromPartner=false;_inviting="";}
        _squad.Visible=page==Page.Squad;
        _personal.Visible=page==Page.Partner||page==Page.Model;
        _partnerTools.Visible=page==Page.Partner;
        _credentials.Visible=page==Page.Model;
        _book.ScrollVertical=0;
        if(page==Page.Partner){
            Switch(_card);_picker.Reparent(_partnerTools,false);_partnerTools.MoveChild(_picker,1);
            PrivateHint("个人角色卡仅你可见，聊天不占队伍名额。");InviteState();
        }
        if(page==Page.Model){
            PrivateHint("正在读取本机设置…");
            PrivateStatusRequested?.Invoke();
        }
        if(page==Page.Squad){
            EditSeat(_canAdd || _members.Count == 0 ? 0 : _members[0].Id);
            if(_fromPartner)PrepareInvite(false);
            TeamCardsRequested?.Invoke();
        }
        if(chat&&_resumeInput){
            _resumeInput=false;
            Callable.From(()=>{if(GodotObject.IsInstanceValid(_input)&&_input.IsVisibleInTree())_input.GrabFocus();}).CallDeferred();
        }
    }
    private void EmptyState(Control well){
        var center=new CenterContainer{Name="EmptyConversation",MouseFilter=Control.MouseFilterEnum.Ignore};
        _empty=center;well.AddChild(center);
        var content=Column(center,9);content.SizeFlagsHorizontal=Control.SizeFlags.ShrinkCenter;
        content.MouseFilter=Control.MouseFilterEnum.Ignore;
        var art=new Control{CustomMinimumSize=_t.Size(146,100),SizeFlagsHorizontal=Control.SizeFlags.ShrinkCenter,MouseFilter=Control.MouseFilterEnum.Ignore};
        content.AddChild(art);
        art.Draw+=()=>{
            Vector2 P(float x,float y)=>_t.Size(x,y);
            art.DrawCircle(P(73,50),48*_t.S,new Color("f5e6d7"),true,-1,true);
            art.DrawStyleBox(_t.Box(Surface,new Color("d8ad90"),10,0,0),new Rect2(P(33,30),P(80,54)));
            var seam=new Color("deb698");
            art.DrawLine(P(34,37),P(73,63),seam,2*_t.S,true);
            art.DrawLine(P(112,37),P(73,63),seam,2*_t.S,true);
            art.DrawLine(P(34,78),P(61,56),seam,2*_t.S,true);
            art.DrawLine(P(112,78),P(85,56),seam,2*_t.S,true);
        };
        Glyph(art,"heart",26,new Color("ec8585")).Position=_t.Size(60,46);
        Glyph(art,"star",23,new Color("d8a155")).Position=_t.Size(105,9);
        Glyph(art,"star",15,new Color("d8a155")).Position=_t.Size(10,63);
        _emptyCaption=_t.Text(content,"聊点什么吧",19,Mist,wrap:true);
        _emptyCaption.CustomMinimumSize=_t.Size(325,0);
        _emptyCaption.HorizontalAlignment=HorizontalAlignment.Center;
    }
    private void Tabs(){
        foreach(Button b in new[]{_privateTab,_publicTab}){
            bool on=b==_privateTab?Private:!Private;
            _t.Paint(b,false,Jade);
            if(on)_t.Solid(b,Jade);
            else b.AddThemeStyleboxOverride("normal",_t.Box(Sand,Colors.Transparent,17,8,6));
            b.AddThemeColorOverride("font_color",on?Ink:Mist);
        }
        _teamTitle.Visible=!Private;
        Audience();
        _quick.Visible=false;
        _emptyCaption.Text=Private?(_greetings.TryGetValue(Channel,out var intro)?intro:"和伙伴打个招呼吧"):"和队友打个招呼吧";
        _empty.Visible=_messages.GetChildCount()==0;
    }
    private void ChatLine(int seat,string name,string target,string body){
        _empty.Visible=false;
        bool mine=seat>=0&&(Private||seat==LocalSeat);
        var row=_t.Row(_messages,9);
        row.SizeFlagsHorizontal=Control.SizeFlags.ExpandFill;
        var profile=Private?null:SpireAdvisor.Multiplayer.VirtualBotRegistry.GetBotForSeat(
            MegaCrit.Sts2.Core.Runs.RunManager.Instance?.DebugOnlyGetState(),seat);
        if(mine)Flex(row);
        else if(seat<0)Art(row,ArtName(_card),43,43);
        else if(profile!=null&&Array.IndexOf(Portraits,profile.PublicAvatar)>=0){
            var avatar=Art(row,profile.PublicAvatar,43,43);
            avatar.MouseFilter=Control.MouseFilterEnum.Pass;
            avatar.TooltipText=profile.DisplayName+" · "+profile.PublicStyle;
        }
        else{
            var badge=new PanelContainer{CustomMinimumSize=_t.Size(40,40),SizeFlagsVertical=Control.SizeFlags.ShrinkBegin};
            badge.AddThemeStyleboxOverride("panel",_t.Box(Surface.Lerp(Seat(seat),.12f),Colors.Transparent,20,2,0));
            row.AddChild(badge);
            var num=_t.Text(badge,$"{seat+1}P",16,Seat(seat),true);
            num.HorizontalAlignment=HorizontalAlignment.Center;
        }
        var stack=Column(row,4);
        stack.SizeFlagsHorizontal=Control.SizeFlags.ShrinkBegin;
        string clean=name.Replace("🤖","").Trim();
        if(clean.StartsWith($"{seat+1}P ")||clean.StartsWith($"{seat+1}P·"))clean=clean.Substring(3).Trim();
        if(!Private||name=="伙伴提示"){
            if(mine)clean="我";
            var author=_t.Text(stack,(clean+"  "+target).Trim(),16,seat<0?Lilac:Seat(seat),true,true);
            var font=author.GetThemeFont("font");
            float widthNeeded=font.GetStringSize(author.Text,fontSize:author.GetThemeFontSize("font_size")).X;
            author.CustomMinimumSize=new Vector2(Math.Min(_t.Px(300),widthNeeded+_t.Px(8)),_t.Px(25));
            author.HorizontalAlignment=mine?HorizontalAlignment.Right:HorizontalAlignment.Left;
            author.TooltipText=author.Text;
        }
        var bubble=new PanelContainer();
        var card=_t.Box(mine?new Color("cceadf"):Surface,Colors.Transparent,17,15,10);
        if(mine)card.CornerRadiusTopRight=_t.Px(4);else card.CornerRadiusTopLeft=_t.Px(4);
        bubble.AddThemeStyleboxOverride("panel",card);stack.AddChild(bubble);
        var label=_t.Text(bubble,body,20,Paper);
        float width=Math.Min(label.GetMinimumSize().X+_t.Px(2),_t.Px(300));
        label.CustomMinimumSize=new Vector2(Math.Max(_t.Px(16),width),0);
        label.AutowrapMode=TextServer.AutowrapMode.WordSmart;
        if(!mine)Flex(row);
        Trim();
    }
}
