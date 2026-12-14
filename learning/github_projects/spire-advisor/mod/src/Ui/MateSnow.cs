using Godot;
using System;
using static SpireAdvisor.Ui.MateChatTheme;
namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    // All poses use the existing CanvasLayer. The seat stays fixed when the doll moves.
    private Texture2D? _seated, _patted, _raised, _rest, _curious;
    private readonly Texture2D?[] _steps=new Texture2D?[4];
    private Node2D _contact=null!;
    private float _lastD;
    private ulong _poseAt;
    private PanelContainer _strip=null!, _tip=null!;
    private Label _words=null!;
    private LineEdit _line=null!;
    private bool _compact=false, _active, _snowTried;
    private ulong _expires;
    private int _size=1;
    private Polygon2D _arrow=null!;
    private string _draft="";
    private string _clip="";
    private bool _sleep, _holdUsed, _held;
    private ulong _downAt, _walkAt, _patUntil, _waveUntil, _renderAt;
    private string _reaction="Wave";
    private int _priority;
    private ulong _activity,_started;
    private Vector2 _pointer;
    private bool _wasPressed;
    private Node2D _spark=null!;
    private string _symbol="";
    private readonly System.Collections.Generic.List<Node2D> _parts=new();
    private void ActiveNow(){_activity=Time.GetTicksMsec();}
    internal void ResetSnowEvents(){
        _eventBubble=false;_expires=0;StopFace();_teamBounds=default;_refreshTeamAt=0;
        _sleep=false;_waveUntil=_patUntil=_walkAt=0;_priority=0;ActiveNow();
    }
    internal void React(string name,ulong ms,int priority){
        if(!_active)return;
        ulong now=Time.GetTicksMsec();
        if(priority<4 && (_sleep||_held||_walkAt!=0))return;
        if(now<_waveUntil && (priority<_priority||(_reaction==name&&priority<4)))return;
        ActiveNow();_sleep=false;_priority=priority;_reaction=name;
        _started=now;_waveUntil=now+ms;
        if(_clip==name)_poseAt=now;
    }
    internal void ChatMood(string key,string? mood){
        if(!_compact||!Private||Channel!=key||key!=MainCard)return;
        var clip=mood switch {
            "shy"=>"Shy","happy"=>"Joy","curious"=>"Curious",
            "worried"=>"Worry","sad"=>"Sad",_=>"Wave"
        };
        React(clip,clip=="Wave"?1200ul:clip is "Worry" or "Joy"?1800ul:2000ul,4);
    }
    private void AddShape(Vector2[] path,string color,Vector2 pos,float scale,float stroke=0){
        Node2D node;
        if(stroke>0)node=new Line2D{Points=path,Width=stroke,DefaultColor=new Color(color),Antialiased=true,
            BeginCapMode=Line2D.LineCapMode.Round,EndCapMode=Line2D.LineCapMode.Round,JointMode=Line2D.LineJointMode.Round};
        else node=new Polygon2D{Polygon=path,Color=new Color(color),Antialiased=true};
        node.Position=pos;node.Scale=Vector2.One*scale;_spark.AddChild(node);_parts.Add(node);
    }
    private void MakeMark(string clip){
        _symbol=clip;
        foreach(var node in _parts)node.QueueFree();
        _parts.Clear();
        Vector2[] star={new(0,-12),new(3,-3),new(10,0),new(3,3),new(0,12),new(-3,3),new(-10,0),new(-3,-3)};
        Vector2[] heart={new(0,-5),new(4,-9),new(9,-9),new(12,-6),new(12,-1),new(10,3),new(0,12),new(-10,3),new(-12,-1),new(-12,-6),new(-9,-9),new(-4,-9)};
        if(clip is "Shy" or "Pat"){
            AddShape(heart,"fff3dd",Vector2.Zero,1.18f);
            AddShape(heart,"fa7389",Vector2.Zero,1);
            AddShape(star,"fff8ed",new(-6,-4),.27f);
        }else if(clip=="Curious"){
            Vector2[] line={new(-7,-6),new(-6,-9),new(-3,-11),new(2,-11),new(6,-9),new(7,-5),new(5,-2),new(0,1),new(0,4)};
            AddShape(line,"66443e",Vector2.Zero,1,7);
            AddShape(line,"fff0ae",Vector2.Zero,1,4.4f);
            AddShape(new Vector2[]{new(0,10),new(0,11)},"fff0ae",Vector2.Zero,1,5);
        }else if(clip is "Worry" or "Sad"){
            Vector2[] drop={new(0,-12),new(6,0),new(6,5),new(4,8),new(0,9),new(-4,8),new(-6,5),new(-6,0)};
            AddShape(drop,"fff4dc",Vector2.Zero,1.18f);AddShape(drop,"76cfea",Vector2.Zero,1);
            AddShape(new Vector2[]{new(-3,2),new(-2,5)},"ffffff",Vector2.Zero,1,2.5f);
        }else if(clip is "Joy" or "Rare" or "Victory"){
            AddShape(star,"fff5d5",Vector2.Zero,1.28f);AddShape(star,"ffc347",Vector2.Zero,1);
            AddShape(star,"fff3a8",new(-16,-11),.49f);
            if(clip!="Joy")AddShape(star,"ffbd8b",new(14,10),.55f);
        }else if(clip=="Doze"){
            AddShape(new Vector2[]{new(-6,-6),new(5,-6),new(-5,6),new(6,6)},"f2e9ff",Vector2.Zero,1,3.3f);
        }
    }
    private void Mark(string clip,float d,ulong now){
        if(clip=="Sleep")clip="Doze";
        if(_symbol!=clip)MakeMark(clip);
        _spark.Visible=_parts.Count!=0;
        if(!_spark.Visible)return;
        float u=clip=="Doze"?(now-_activity)%4000/4000f:
            clip=="Pat"?1-Mathf.Clamp((float)(_patUntil-now)/1000f,0,1):
            (float)(now-_started)/Math.Max(1f,(float)(_waveUntil-_started));
        float amp=Mathf.SmoothStep(0,.16f,u)*Mathf.SmoothStep(0,.22f,1-u);
        float side=Pill.Position.X<Pill.GetViewportRect().Size.X*.5f?-1:1;
        _spark.Position=new Vector2(d*(.5f+.318f*side),Math.Max(-Pill.Position.Y+.13f*d,d*((clip=="Doze"?.37f:.165f)-.105f*u)));
        _spark.Scale=Vector2.One*(d/156f)*(.78f+.2f*Mathf.Sin(Mathf.Pi*u));
        _spark.Rotation=side*(.18f+.11f*Mathf.Sin(u*Mathf.Tau));
        _spark.Modulate=new Color(1,1,1,amp);
    }
    private void PetGesture(InputEvent ev){
        if(!_active || ev is not InputEventMouseButton b)return;
        ActiveNow();_waveUntil=0;
        if(b.ButtonIndex==MouseButton.Left){
            _held=b.Pressed;
            if(_held){
                _holdUsed=false; _downAt=Time.GetTicksMsec();
                if(_walkAt!=0){ _walkAt=0; _petPosition=Pill.Position; }
            }else if(_petMoved){_patUntil=Time.GetTicksMsec()+960;}
            return;
        }
        if(!b.Pressed)return;
        if(b.ButtonIndex==MouseButton.Middle){
            if(!_held&&_walkAt==0){
                _sleep=false;
                if(!_compact){ SelectChat(MainCard); _compact=true; }
                _expires=0;_walkAt=Time.GetTicksMsec();
            }
            Pill.AcceptEvent();
        }else if(b.ButtonIndex==MouseButton.Right)_walkAt=0;
    }
    private void ResetGestures(){
        ActiveNow();_spark.Visible=false;StopFace();_refreshTeamAt=0;
        _held=_moving=_holdUsed=false;
        _walkAt=_waveUntil=_patUntil=_renderAt=0;
        _clip="";_lastD=0;
        _pet.Rotation=0;_pet.Position=Vector2.Zero;_pet.FlipH=false;
        _pet.Scale=Vector2.One;_contact.Visible=false;
    }
    private void AnimateSnow(Vector2 home,float d,bool left){
        ulong now=Time.GetTicksMsec();
        var mouse=Pill.GetViewport().GetMousePosition();
        bool pressed=Input.IsAnythingPressed();
        bool edge=pressed&&!_wasPressed;_wasPressed=pressed;
        if(mouse.DistanceSquaredTo(_pointer)>4 || edge || _held || (_strip.Visible && _line.HasFocus() && _line.Text.Length!=0)){
            _activity=now;_pointer=mouse;
        }
        bool drag=_held&&_petMoved;
        if(drag){_sleep=false;_walkAt=0;}
        else if(_held&&!_holdUsed&&now-_downAt>=580){
            _holdUsed=true; _sleep=!_sleep;
            _patUntil=_sleep?0:now+950;_waveUntil=0;
        }
        float facing=0, stride=0;
        if(_walkAt!=0&&(!_strip.Visible||_tip.Visible||now-_walkAt>=4800))_walkAt=0;
        if(_walkAt!=0){
            float u=(now-_walkAt)/4800f;
            float v=Math.Min(u,1-u)*2;
            const float ramp=.125f;
            float along=(v<ramp?v*v/(2*ramp):v>1-ramp?1-ramp-(1-v)*(1-v)/(2*ramp):v-ramp/2)/(1-ramp);
            float sign=left?1:-1;
            float dest=left?_strip.Position.X+_strip.Size.X-d:_strip.Position.X;
            float lift=Mathf.SmoothStep(0,.115f,Math.Min(u,1-u));
            Pill.Position=new Vector2(Mathf.Lerp(home.X,dest,along),Math.Max(7,home.Y-lift*d*.18f)).Round();
            facing=u<.5f?sign:-sign;
            stride=along*4;
        }
        string clip=drag?"Lift":_sleep?"Sleep":_walkAt!=0?"Walk":
            now<_waveUntil?_reaction:now<_patUntil?"Pat":now-_activity>=75000?"Doze":"Idle";
        if(Speaking(now) && !drag && !_sleep && _walkAt==0 && !_held && _priority==4 && now<_waveUntil)clip="Wave";
        bool changed=clip!=_clip;
        if(changed){_poseAt=now;_clip=clip;}
        ulong step=Speaking(now)?24ul:clip=="Idle"||clip=="Sleep"?66ul:32ul;
        if(!changed&&d==_lastD&&now-_renderAt<step)return;
        _lastD=d;_renderAt=now;
        Mark(clip,d,now);
        float t=(now-_poseAt)*.001f;
        float wave=Mathf.Sin(t*Mathf.Tau*.34f);
        float turn=left?1:-1;
        float bob=0, offsetX=0, angle=0, zoom=.939f;
        bool mirror=false;
        Texture2D? pose=_seated;
        float beat=clip=="Pat"?Mathf.Clamp(1-(float)(_patUntil-now)/1000,0,1):
            now<_waveUntil?Mathf.Clamp((float)(now-_started)/Math.Max(1f,(float)(_waveUntil-_started)),0,1):0;
        float ease=Mathf.Sin(beat*Mathf.Pi);
        switch(clip){
            case "Walk":
                // Four distinct contact and passing poses, locked to distance along the ledge.
                int k=((int)Mathf.Floor(stride*4))%4;
                if(facing<0)k=(4-k)%4;
                pose=_steps[k];mirror=facing<0;zoom=.976f;
                // Normalized foot heights for the four 627px cells, after scaling around the seat.
                float sole=k switch {0=>.963f,1=>.968f,2=>.975f,_=>.982f};
                offsetX=(mirror?-1:1)*(k%2==1?.016f:-.016f);
                float ledge=(_strip.Position.Y-Pill.Position.Y)/d;
                bob=ledge-sole+.009f-.009f*Mathf.Abs(Mathf.Sin(stride*Mathf.Tau));
                break;
            case "Sleep": case "Doze":
                pose=_rest;mirror=left;zoom=.994f;
                bob=-.039f+.004f*wave;angle=.013f*wave*turn;
                break;
            case "Lift":
                pose=_raised;angle=.088f*Mathf.Sin(t*7);bob=.014f*Mathf.Sin(t*4);
                break;
            case "Pat": case "Shy":
                pose=_patted;angle=-.086f*ease;bob=.026f*ease;
                break;
            case "Joy": case "Victory": case "Rare":
                pose=_patted;
                bob=-.057f*ease*Mathf.Abs(Mathf.Sin(beat*2*Mathf.Pi));
                angle=.086f*ease*Mathf.Sin(beat*Mathf.Tau);
                break;
            case "Worry": case "Sad":
                pose=_curious;angle=.049f*ease*Mathf.Sin(t*14);bob=.022f*ease;
                break;
            case "Curious":pose=_curious;mirror=left;angle=turn*.048f*ease;bob=-.012f*ease;break;
            case "Wave":angle=.084f*ease*Mathf.Sin(t*10);break;
            default:angle=.022f*wave;bob=.005f*wave;break;
        }
        if(MainCard!=DefaultCard){
            string art=ArtName(MainCard);
            if(art.StartsWith("mini") && (pose==_patted || (clip=="Wave"&&_reaction=="Joy")))
                art="yay!"+art[4];
            pose=Texture(art);
            if(clip=="Walk")bob-=.047f*Mathf.Abs(Mathf.Sin(stride*Mathf.Tau));
        }
        var displayed=pose??_seated;
        if(_pet.Texture!=displayed)_pet.Texture=displayed;
        _pet.FlipH=mirror;
        FaceFrame(displayed==_seated,d,now);
        _pet.PivotOffset=new Vector2(.5f,.751f)*d;
        _pet.Scale=Vector2.One*zoom;
        _pet.Rotation=angle;
        _pet.Position=new Vector2(offsetX*d,bob*d);
        _contact.Visible=_strip.Visible && clip!="Lift";
        _contact.Position=new Vector2(.5f*d,_strip.Position.Y-Pill.Position.Y+.014f*d);
        _contact.Scale=new Vector2(clip=="Walk"?.219f:clip is "Sleep" or "Doze"?.443f:.328f,.042f)*d;
        _contact.Modulate=new Color(1,1,1,Mathf.Clamp(1+6*bob,.28f,1));
    }
    private void SyncWhisper(){
        if(!_active||!_compact||!_strip.Visible||!Private||Channel!=MainCard)return;
        if(_line.Text!=_draft){_draft=_line.Text;_input.Text=_draft;}
        else if(_input.Text!=_draft){_draft=_input.Text;_line.Text=_draft;}
    }
    private void SetupSnow(Node layer)
    {
        var cream=new Color("fff9effb");
        var ink=new Color("463b47");
        _strip=new PanelContainer{Name="SnowBar",Visible=false};
        var style=_t.Box(cream,new Color("f2dcc3"),33,12,7);
        style.ShadowColor=new Color("170e234d");style.ShadowSize=_t.Px(10);
        _strip.AddThemeStyleboxOverride("panel",style);
        layer.AddChild(_strip);
        var row=_t.Row(_strip,6);
        _line=new LineEdit{Name="Whisper",PlaceholderText="和艾可聊聊…",MaxLength=500,
            CustomMinimumSize=_t.Size(241,46),KeepEditingOnTextSubmit=true};
        foreach(string k in new[]{"normal","focus"}) _line.AddThemeStyleboxOverride(k,_t.Box(Colors.Transparent,Colors.Transparent,8,9,1));
        _line.AddThemeColorOverride("font_color",ink);
        _line.AddThemeColorOverride("caret_color",ink);
        _line.AddThemeColorOverride("font_placeholder_color",new Color("887c82"));
        _t.FontFor(_line,21);row.AddChild(_line);
        _line.TextSubmitted+=_=>SnowSend();
        _line.TextChanged+=_=>{ActiveNow();SyncWhisper();};
        _line.FocusExited+=SyncWhisper;
        var more=_t.ActionButton(row,"SnowMore","",()=>OpenRequested?.Invoke(true),false,19);
        more.CustomMinimumSize=_t.Size(44,46);
        var dots=Glyph(more,"dots",28,ink);dots.Position=_t.Size(8,9);
        more.TooltipText="展开聊天 · F4";
        var send=_t.ActionButton(row,"SnowSend","发送",SnowSend,false,19);
        foreach(var k in new[]{"normal","focus","pressed","hover"}){
            more.AddThemeStyleboxOverride(k,_t.Box(Colors.Transparent,Colors.Transparent,12,6,0));
            send.AddThemeStyleboxOverride(k,_t.Box(new Color(k=="hover"?"307f72":"19645e"),Colors.Transparent,26,15,3));
            foreach(var b in new[]{more,send}) b.AddThemeColorOverride(k=="normal"?"font_color":"font_"+k+"_color",b==more?ink:cream);
        }
        _tip=new PanelContainer{Name="SnowReply",Visible=false,MouseFilter=Control.MouseFilterEnum.Ignore};
        var speech=_t.Box(cream,Colors.Transparent,24,19,12);
        speech.ShadowColor=new Color("170f2d45");speech.ShadowSize=_t.Px(9);
        _tip.AddThemeStyleboxOverride("panel",speech);
        layer.AddChild(_tip);
        _arrow=new Polygon2D{Color=cream,Polygon=new[]{new Vector2(-3,-9),new Vector2(12,0),new Vector2(-3,9)}};
        _tip.AddChild(_arrow);
        _words=_t.Text(_tip,"",21,ink);
        _words.MouseFilter=Control.MouseFilterEnum.Ignore;
        SetupFace();
        _contact=new Node2D{Name="SeatShadow"};
        _contact.Draw+=()=>{
            for(int j=1;j<=6;j++)_contact.DrawCircle(Vector2.Zero,j/6f,new Color(.25f,.095f,.12f,.047f));
        };
        Pill.AddChild(_contact);Pill.MoveChild(_contact,_pet.GetIndex());
        _spark=new Node2D{Name="SnowSpark",Visible=false};Pill.AddChild(_spark);
        layer.MoveChild(Pill,-1);
        Pill.AddThemeStyleboxOverride("hover",new StyleBoxEmpty());
        Pill.AddThemeStyleboxOverride("pressed",new StyleBoxEmpty());
        _pet.MouseFilter=Control.MouseFilterEnum.Ignore;
        Pill.GuiInput+=PetGesture;
        Pill.GuiInput+=ev=>{
            if(!_active||ev is not InputEventMouseButton {Pressed:true} b)return;
            if(b.ButtonIndex==MouseButton.Right){
                _size=(_size+1)%3;
                _petPosition=null;
            }else return;
            Pill.AcceptEvent();
        };
    }
    private void SnowClick(){
        if(_petMoved||_holdUsed)return;
        _walkAt=0;_sleep=false;_patUntil=Time.GetTicksMsec()+990;
        SyncWhisper();
        if(!_active){SelectChat(MainCard);OpenRequested?.Invoke(true);return;}
        if(!_compact) SelectChat(MainCard);
        _compact=!_compact;
        if(!_compact){_resumeStrip=false;_line.ReleaseFocus();_expires=0;}
    }
    private void SnowSend(){
        if(!_active||!_compact||!Private||Channel!=MainCard||_line.Text.Trim().Length==0)return;
        _input.Text=_line.Text;Submit();_line.Text=_draft=_input.Text;
        if(_line.IsVisibleInTree())_line.GrabFocus();
    }
    private void SnowReply(string key,int seat,string text){
        if(seat>=0||key!=MainCard||!_active||!_compact||key!=Channel)return;

        _eventBubble=false;Bubble(text);
    }
    private void Bubble(string text){
        var s=text.Replace('\n',' ').Replace('\r',' ').Trim();
        var chars=System.Globalization.StringInfo.ParseCombiningCharacters(s);
        if(chars.Length>32)s=s.Substring(0,chars[31])+"…";
        _words.Text=s;_words.TooltipText="";
        _words.AutowrapMode=TextServer.AutowrapMode.Off;
        _words.CustomMinimumSize=Vector2.Zero;
        // Measure visible text, independent of the first layout of the hidden panel.
        Font font=_words.GetThemeFont("font");
        int size=_words.GetThemeFontSize("font_size");
        float width=_t.Px(355);
        float Measure(string value)=>font.GetStringSize(value,HorizontalAlignment.Left,-1,size).X;
        if(Measure(s)>width){
            var breaks=System.Globalization.StringInfo.ParseCombiningCharacters(s);
            int cut=0;
            foreach(int offset in breaks){
                if(offset==0)continue;
                if(Measure(s[..offset])>width)break;
                if(cut==0||!"，。！？；：、）》】”’…,.!?;:)]".Contains(s[offset]))cut=offset;
            }
            if(cut>0){
                string tail=s[cut..].TrimStart();
                if(Measure(tail)>width){
                    var ends=System.Globalization.StringInfo.ParseCombiningCharacters(tail);
                    for(int i=ends.Length-1;i>=0;i--){
                        var clipped=tail[..ends[i]]+"…";
                        if(Measure(clipped)<=width){tail=clipped;break;}
                    }
                }
                _words.Text=s[..cut].TrimEnd()+"\n"+tail;
            }
        }
        _tip.ResetSize();var now=Time.GetTicksMsec();_expires=now+9000;
        StartSpeech(_words.Text,now);
    }
    private void LoadSnow(){
        _snowTried=true;
        _seated=Texture("snow");
        var sheet=Texture("snowActions");
        var steps=Texture("snowSteps");
        static Texture2D? Frame(Texture2D? tex,int x,int y,int w,int h){
            if(tex==null || x+w>tex.GetWidth() || y+h>tex.GetHeight())return null;
            return new AtlasTexture{Atlas=tex,Region=new Rect2(x,y,w,h),FilterClip=true};
        }
        _patted=Frame(sheet,0,0,627,627);
        _raised=Frame(sheet,627,0,627,627);
        _rest=Frame(sheet,577,738,656,418);
        _curious=Frame(sheet,10,627,570,627);
        for(int i=0;i<4;i++)_steps[i]=Frame(steps,(i%2)*627,(i/2)*627,627,627);
        GD.Print("[Snow] R16 tavern / actions=",sheet!=null," / walk=",steps!=null);
    }
    private void SnowLayout(bool playing,Vector2 viewport,Rect2 hud){
        bool use=playing&&!Panel.Visible&&MainCard.Length>0;
        if(use&&!_snowTried)LoadSnow();
        if(use&&_seated==null)use=false;
        if(use!=_active){
            _active=use;ResetGestures();
            if(use){
                if(_compact)SelectChat(MainCard);
                _pet.Texture=Texture(ArtName(MainCard));
                Pill.TooltipText="点按伙伴聊天 · 长按睡醒 · 中键散步\n拖动移位 · 右键大小 · F4 展开";
            }else{
                _line.ReleaseFocus();_expires=0;
                Pill.CustomMinimumSize=_pet.CustomMinimumSize=_t.Size(106,106);Pill.ResetSize();_pet.Size=Pill.Size;
                ShowCompanionArt(Private?_card:MainCard,MainCard);
            }
        }
        bool prior=_strip.Visible;
        _strip.Visible=use&&_compact&&Private&&Channel==MainCard;
        if(_strip.Visible && _line.PlaceholderText!=$"和{ShortName(MainName)}聊聊…")
            _line.PlaceholderText=$"和{ShortName(MainName)}聊聊…";
        _tip.Visible=use&&(_strip.Visible||_eventBubble)&&_expires>Time.GetTicksMsec();
        if(!use)return;
        if(!prior&&_strip.Visible){
            _line.Text=_draft=_input.Text;
            if(_resumeStrip){_line.GrabFocus();_line.CaretColumn=_savedCaret;}
            _resumeStrip=false;
        }
        SyncWhisper();
        float d=(_size==0?120:_size==1?156:192)*_t.S;
        _pet.CustomMinimumSize=Vector2.One*d;
        Pill.CustomMinimumSize=new Vector2(d,_strip.Visible?d*.75f:d);
        Pill.Size=Pill.CustomMinimumSize;_pet.Size=Vector2.One*d;Pill.Scale=Vector2.One;
        var edge=_t.Size(24,24);
        float y=Math.Max(_t.Px(135),viewport.Y*.15f);
        var pos=new Vector2(viewport.X-edge.X-d,y);
        if(hud.HasArea()&&new Rect2(pos-_t.Size(380,42),_t.Size(390,102)+Pill.Size).Intersects(hud))
            pos.Y=hud.End.Y+_t.Px(10);
        pos=(_petPosition??pos).Clamp(new Vector2(8,8),viewport-Vector2.One*(d+9));
        var shell=(StyleBoxFlat)_strip.GetThemeStylebox("panel");
        bool left=pos.X<viewport.X*.5f;
        float pad=d*.74f;
        shell.ContentMarginLeft=left?pad:12*_t.S;shell.ContentMarginRight=left?12*_t.S:pad;
        var bar=_strip.GetCombinedMinimumSize();_strip.Size=bar;
        if(_strip.Visible)pos.Y=Math.Min(pos.Y,viewport.Y-bar.Y-d*.76f-10);
        pos=KeepRosterClear(pos,d,bar,viewport,left);
        Pill.Position=pos.Round();
        float barX=left?pos.X+8:pos.X+d-bar.X-8;
        _strip.Position=new Vector2(Mathf.Clamp(barX,8,viewport.X-bar.X-8),pos.Y+d*.76f).Round();
        AnimateSnow(pos,d,left);
        if(_tip.Visible){
            var sz=_tip.Size;
            float tx=left?pos.X+d*.97f:pos.X-sz.X+d*.03f;
            _arrow.Position=new Vector2(left?0:sz.X,sz.Y*.5f);_arrow.Scale=new Vector2(left?-1:1,1);
            float ty=pos.Y+d*.32f-sz.Y*.5f;
            _tip.Position=new Vector2(tx,ty).Clamp(Vector2.One*7,viewport-sz-Vector2.One*7).Round();
        }
    }
}
