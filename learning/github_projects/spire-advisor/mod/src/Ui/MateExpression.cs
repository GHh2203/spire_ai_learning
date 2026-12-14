using Godot;
using System;
using System.Globalization;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Multiplayer;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using SpireAdvisor.Game;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    // Two registered cels. Draw only the features that differ, in the seated sprite's coordinates.
    private Node2D _lids=null!, _lips=null!;
    private ulong _blinkDue, _blinkEnd, _talkStart, _talkEnd;
    private readonly ushort[] _syllableEnd=new ushort[32];
    private readonly bool[] _pause=new bool[32];
    private int _syllables;
    private void SetupFace(){
        var cel=Texture("snowBlink");
        Node2D Layer(string name,params Rect2[] cuts){
            var art=new Node2D{Name=name,Visible=false,TextureFilter=CanvasItem.TextureFilterEnum.LinearWithMipmaps};
            _pet.AddChild(art);
            art.Draw+=()=>{
                if(cel==null)return;
                foreach(var r in cuts)art.DrawTextureRectRegion(cel,r,r);
            };
            return art;
        }
        _lids=Layer("AikoBlink",new Rect2(415,420,180,153),new Rect2(663,377,158,156));
        _lips=Layer("AikoSmile",new Rect2(595,528,103,84));
    }
    private void StopFace(){
        _lids.Visible=_lips.Visible=false;
        _blinkDue=_blinkEnd=_talkStart=_talkEnd=0;
        _syllables=0;
    }
    private void StartSpeech(string text,ulong now){
        _syllables=0;
        int length=0;
        var groups=StringInfo.GetTextElementEnumerator(text);
        while(_syllables<_syllableEnd.Length && groups.MoveNext()){
            char first=text[groups.ElementIndex];
            bool pause=char.IsPunctuation(first)||char.IsWhiteSpace(first)||first=='…';
            length+=pause?238:(_syllables%3==0?185:155);
            _pause[_syllables]=pause;
            _syllableEnd[_syllables++]=(ushort)length;
        }
        // Give the emotion pose a short beat, then animate the reply without an audio dependency.
        _talkStart=now+760;
        _talkEnd=_talkStart+(ulong)length;
    }
    private bool Speaking(ulong now)=>_tip.Visible&&now>=_talkStart&&now<_talkEnd;
    private bool MouthOpen(ulong now){
        if(!Speaking(now))return false;
        ulong age=now-_talkStart;
        for(int i=0;i<_syllables;i++){
            if(age>=_syllableEnd[i])continue;
            return !_pause[i] && _syllableEnd[i]-age>67;
        }
        return false;
    }
    private void FaceFrame(bool seated,float d,ulong now){
        if(!seated){_lids.Visible=_lips.Visible=false;return;}
        if(_blinkDue==0)_blinkDue=now+1700;
        if(now>=_blinkDue){
            _blinkEnd=now+152;
            _blinkDue=now+(ulong)Random.Shared.Next(2800,5400);
        }
        var scale=Vector2.One*(d/1254f);
        if(_lips.Scale!=scale)_lids.Scale=_lips.Scale=scale;
        _lids.Visible=now<_blinkEnd;
        _lips.Visible=!MouthOpen(now);
    }

    // The list container extends down the entire screen. Reserve only visible player rows.
    private Rect2 _teamBounds;
    private ulong _refreshTeamAt;
    private Vector2 _teamViewport;
    private Rect2 TeamArea(Vector2 viewport){
        ulong now=Time.GetTicksMsec();
        if(now<_refreshTeamAt&&_teamViewport==viewport)return _teamBounds;
        _refreshTeamAt=now+260;
        _teamViewport=viewport;
        _teamBounds=default;
        var run=NRun.Instance;
        if(run==null||!GodotObject.IsInstanceValid(run))return default;
        var roster=run.GlobalUi?.MultiplayerPlayerContainer;
        if(roster==null||!GodotObject.IsInstanceValid(roster)||!roster.IsVisibleInTree())return default;
        foreach(var row in Assist.FindAll<NMultiplayerPlayerState>(roster)){
            if(!row.IsVisibleInTree()||row.Player==null)continue;
            Rect2 box=row.GetGlobalTransformWithCanvas()*new Rect2(Vector2.Zero,row.Size);
            if(!box.HasArea())continue;
            _teamBounds=_teamBounds.HasArea()?_teamBounds.Merge(box):box;
        }
        if(_teamBounds.HasArea())_teamBounds=_teamBounds.Grow(_t.Px(17));
        return _teamBounds;
    }
    private Vector2 KeepRosterClear(Vector2 pos,float d,Vector2 bar,Vector2 viewport,bool left){
        if(_moving || pos.X>viewport.X*.5f+d)return pos;
        var team=TeamArea(viewport);
        if(!team.HasArea())return pos;
        float w=_strip.Visible?Math.Max(bar.X+8,d+_t.Px(410)):d;
        float h=_strip.Visible?Math.Max(d,d*.76f+bar.Y):d;
        float lift=d*.21f;
        var box=new Rect2(left?pos.X:pos.X+d-w,pos.Y-lift,w,h+lift);
        if(!box.Intersects(team))return pos;
        float below=team.End.Y+lift, above=team.Position.Y-h;
        if(below+h<viewport.Y-9){
            pos.Y=below;
        }else if(above>_t.Px(96)+lift){
            pos.Y=above;
        }else if(team.End.X+w<viewport.X-9){
            pos.X=team.End.X+(left?0:w-d);
        }
        return pos;
    }
}
