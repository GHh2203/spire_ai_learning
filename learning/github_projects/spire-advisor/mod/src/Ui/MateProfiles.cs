using Godot;
using System;
using System.Text.Json.Nodes;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    private readonly System.Collections.Generic.Dictionary<string,string> _greetings=new();
    internal void SetGreetings(JsonArray cards){
        _greetings.Clear();
        foreach(var card in cards){
            if(card?["card_id"]?.GetValue<string>() is string id &&
               card?["greeting"]?.GetValue<string>() is string line && !string.IsNullOrWhiteSpace(line))
                _greetings[id]=line;
        }
    }
    private VBoxContainer _editor=null!;
    private LineEdit _alias=null!, _roleFile=null!;
    private Label _source=null!, _moments=null!;
    private Button _clearBond=null!, _autoTalk=null!, _bondSwitch=null!;
    private int _revision;
    private ulong _confirmUntil;
    private bool _eventBubble;
    internal event Action<string,string,string,int>? ProfileEdit;
    internal event Action? ReactionsChanged;
    internal void SetReactions(bool active){
        ToggleSkin(_autoTalk,active);
        if(!active && _eventBubble)_expires=0;
    }
    private void CloseEditor(){
        _revision++;
        if(_editor==null)return;
        _editor.Visible=false;
        _roleFile.Clear();_alias.Clear();
    }
    private void Edit(string action,string value=""){
        if(!Private || Partner.Length==0){PrivateHint("请先选择伙伴");return;}
        ProfileEdit?.Invoke(Channel,action,value,++_revision);
    }
    private void BuildEditor(Control parent,Func<Control,string,string,LineEdit> field){
        _t.ActionButton(parent,"EditPartner","改名与性格",()=>{
            if(_editor.Visible){CloseEditor();return;}
            CloseProfile();
            _editor.Visible=true;
            _alias.Text=ShortName(Partner);
            _source.Text="正在读取设定…";
            Edit("get");
        },true,17);
        _editor=Column(_partnerTools,9);
        _editor.Visible=false;
        var row=_t.Row(_editor);
        _alias=field(row,"PartnerName","伙伴名字");
        _alias.MaxLength=16;
        _t.ActionButton(row,"SaveName","保存名字",()=>Edit("rename",_alias.Text.Trim()),false,17);
        _source=_t.Text(_editor,"",16,Jade,wrap:true);
        var samples=_t.Row(_editor);
        var presets=new OptionButton{Name="Persona",FitToLongestItem=false,ClipText=true,
            SizeFlagsHorizontal=Control.SizeFlags.ExpandFill};
        _t.FontFor(presets,17,true);_t.Paint(presets,false,Lilac);
        foreach(var label in new[]{"艾力 · 嘴硬心软","绯夏 · 热情鼓励","青柚 · 冷静分析","月白 · 温柔倾听"})
            presets.AddItem(label);
        samples.AddChild(presets);
        _t.ActionButton(samples,"UsePreset","套用示例",()=>Edit("preset",
            new[]{"aili","feixia","qingyou","yuebai"}[presets.Selected]),false,17);
        var fromFile=_t.Row(_editor);
        _roleFile=field(fromFile,"RoleFile","酒馆 JSON / PNG 路径");
        _t.ActionButton(fromFile,"ApplyRole","应用人设",()=>Edit("apply",_roleFile.Text.Trim().Trim('"')),false,17);
        _t.Text(_editor,"替换性格与台词，保留名字、外观和记忆。",15,Mist,wrap:true);
        _t.ActionButton(_editor,"RestoreRole","恢复初始性格",()=>Edit("restore"),true,16);
    }
    internal void ProfileResult(string id,int version,string action,JsonObject result){
        if(id!=Channel||version!=_revision||_page!=Page.Partner)return;
        if(result["ok"]?.GetValue<bool>()!=true){
            PrivateHint(result["error"]?.GetValue<string>() switch{
                "invalid_name"=>"请用 1–16 个汉字、字母或数字",
                "name_taken"=>"名字已被使用，请换一个",
                _=>"操作失败，请检查角色卡和伙伴服务版本"
            });
            if(action=="get")_source.Text="暂时无法读取人设";
            return;
        }
        if(action=="forget"){
            SetHighlights(result["memory"]?["recent_highlights"] as JsonArray);
            PrivateHint("已删除选中的一条记忆");
            return;
        }
        if(action=="clear"){
            ReadOrSaveNote(null); PrivateHint("已清空这位伙伴的长期记忆");return;
        }
        string style=result["style"]?.GetValue<string>()??"";
        string line=result["greeting"]?.GetValue<string>()??"";
        _source.Text="人设 · "+result["source"]+"   "+style.Split('。')[0];
        if(_source.Text.Length>34)_source.Text="人设 · "+result["source"]+"   （悬停查看详情）";
        _source.TooltipText=style+"\n"+line;
        if(action!="get"){
            _alias.Text=result["name"]?.GetValue<string>()??ShortName(Partner);
            _roleFile.Clear();
            PrivateHint(action=="rename"?"名字已保存，陪伴档案仍在":"已更新性格 · "+_alias.Text);
        }
    }
    private OptionButton _history=null!;
    private Button _forget=null!;
    private HBoxContainer _historyRow=null!;
    private ulong _armedUntil;
    private void ResetForget(){
        _armedUntil=0;
        _forget.Text="忘记这条";
        if(_history.Selected>=0)_history.TooltipText=_history.GetItemText(_history.Selected);
    }
    private void SetHighlights(JsonArray? recent){
        _history.Clear();
        if(recent!=null)for(int i=recent.Count-1;i>=0;i--){
            string item=recent[i]?.GetValue<string>()??"";
            if(item.Length>0)_history.AddItem(item);
        }
        _historyRow.Visible=_history.ItemCount>0;
        _moments.Text=_historyRow.Visible?$"共同经历  ·  {_history.ItemCount} 条":"还没有共同经历";
        if(_historyRow.Visible)_history.Select(0);
        ResetForget();
    }
    private void BuildMemory(){
        _bondSwitch=_t.ActionButton(_profile,"BondMemory","长期记忆",()=>MemoryRequested?.Invoke(),true,16);
        _moments=_t.Text(_profile,"",16,Paper,wrap:true);
        _historyRow=_t.Row(_profile);
        _history=new OptionButton{Name="MemoryItem",FitToLongestItem=false,ClipText=true,
            SizeFlagsHorizontal=Control.SizeFlags.ExpandFill,CustomMinimumSize=_t.Size(0,44)};
        _t.FontFor(_history,16);
        _t.Paint(_history,false,Jade);
        _historyRow.AddChild(_history);
        _history.ItemSelected+=_=>ResetForget();
        _forget=_t.ActionButton(_historyRow,"ForgetItem","忘记这条",()=>{
            if(_history.Selected<0||!_profile.Visible||!Private||!_note.Editable)return;
            if(Time.GetTicksMsec()>=_armedUntil){
                _confirmUntil=0;_clearBond.Text="清空这位伙伴的记忆";
                _armedUntil=Time.GetTicksMsec()+5000;
                _forget.Text="确认忘记";
                var stamp=_armedUntil;
                _forget.GetTree().CreateTimer(5).Timeout+=()=>{
                    if(GodotObject.IsInstanceValid(_forget)&&stamp==_armedUntil)ResetForget();
                };
                return;
            }
            ResetForget();
            _noteGeneration++;
            Edit("forget",_history.GetItemText(_history.Selected));
        },true,15);
        SetHighlights(null);
        _t.Text(_profile,"聊天时发送「记住：…」可留下心愿。",15,Mist,wrap:true);
        _clearBond=_t.ActionButton(_profile,"ClearBond","清空这位伙伴的记忆",()=>{
            ResetForget();
            if(Time.GetTicksMsec()>=_confirmUntil){
                _confirmUntil=Time.GetTicksMsec()+5000;
                _clearBond.Text="再次点击清空 · 5 秒内有效";
                var until=_confirmUntil;
                _clearBond.GetTree().CreateTimer(5).Timeout+=()=>{
                    if(GodotObject.IsInstanceValid(_clearBond)&&_confirmUntil==until)
                        _clearBond.Text="清空这位伙伴的记忆";
                };
                return;
            }
            _confirmUntil=0;_clearBond.Text="清空这位伙伴的记忆";Edit("clear");
        },true,16);
    }
    internal void Proactive(string id,string text){
        if(MainCard!=id||!_active||_sleep||_held||_compact||_walkAt!=0||text.Length==0)return;
        if(!_eventBubble&&_expires>Time.GetTicksMsec())return;
        _eventBubble=true;
        Bubble(text);
        _expires=Time.GetTicksMsec()+4400;
    }
}

public sealed partial class ChatSidebarPanel
{
    private void BindProfiles(){
        _view.SetReactions(_cfg.EventBubbles);
        _view.ReactionsChanged+=()=>{
            _cfg.EventBubbles=!_cfg.EventBubbles;
            _view.SetReactions(_cfg.EventBubbles);SavePreferences();
        };
        _view.ProfileEdit+=(id,action,value,version)=>{
            var req=new JsonObject{
                ["op"]=action is "clear" or "forget"?"spmt_memory":"spmt_profile",
                ["id"]=++_rpcIdCounter,["card_id"]=id,["action"]=action=="preset"?"apply":action
            };
            if(action=="forget")req["highlight"]=value;
            if(action=="rename")req["name"]=value;
            if(action=="preset")req["preset"]=value;
            if(action=="apply")req["path"]=value;
            _client.PostSpireMateRpc(req,null,reply=>{
                if(_disposed)return;
                _view.ProfileResult(id,version,action,reply);
                if(reply["ok"]?.GetValue<bool>()!=true||action=="get"||action=="clear"||action=="forget")return;
                if(action=="rename"&&id==_cfg.MainCardId){
                    _cfg.ShareCompanionName=false;SavePreferences();
                }
                LoadCards(true);
            },_cfg.CompanionPort);
        };
    }
    private ulong _nextLine;
    private int _lastRank,_eventIndex;
    private void Encounter(string kind){
        if(_snowRun==null||_owner==null)return;
        int rank=kind switch{"Down"=>6,"Rare"=>5,"Low"=>4,"Victory"=>3,"Heal"=>2,_=>1};
        if(_cfg.EventBubbles)
            _view.React(kind switch{"Down"=>"Sad","Low"=>"Worry","Heal"=>"Joy",_=>kind},2200,rank>=3?3:2);
        var now=Time.GetTicksMsec();
        if((!_cfg.EventBubbles&&!_cfg.MainMemoryEnabled)||(now<_nextLine&&rank<=_lastRank))return;
        _nextLine=now+14000;_lastRank=rank;
        int index=++_eventIndex;
        string id=_view.MainCard;
        var req=new JsonObject{["op"]="spmt_profile",["action"]="event",["id"]=++_rpcIdCounter,
            ["card_id"]=id,["event"]=kind,["floor"]=_snowRun.TotalFloor,["memory_enabled"]=_cfg.MainMemoryEnabled};
        _client.PostSpireMateRpc(req,null,reply=>{
            if(_disposed||index!=_eventIndex||!_cfg.EventBubbles||Time.GetTicksMsec()>now+2600)return;
            if(reply["text"]?.GetValue<string>() is string line)_view.Proactive(id,line);
        },_cfg.CompanionPort);
    }
}
