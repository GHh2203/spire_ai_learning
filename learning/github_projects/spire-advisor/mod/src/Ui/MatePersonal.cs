using System;
using System.IO;
using System.Collections.Generic;
using Godot;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    private TextureRect _portrait = null!, _pet = null!;
    private TextureRect _avatar = null!;
    private readonly System.Collections.Generic.Dictionary<string, Texture2D> _art = new();
    private static string ArtName(string id) => id switch
    {
        "builtin_kahn_ironclad" => "xing",
        "builtin_vale_silent" => "lily",
        "builtin_morgan_necro" => "moon",
        "mate_feixia"=>"mini0", "mate_qingyou"=>"mini1", "mate_yuebai"=>"mini2",
        DefaultCard => "snow",
        _ => "card-" + id
    };
    private void ShowCompanionArt(string active, string primary)
    {
        var current = ArtName(active);
        _avatar.Texture = Texture(current);
        if (!_active) _pet.Texture = Texture(ArtName(primary));
        _portrait.Texture = current.StartsWith("card-",StringComparison.Ordinal)
            ? _art.GetValueOrDefault(current) : Texture(current == "snow" ? "portrait" : current.StartsWith("mini") ? "bust"+current[4] : current);
    }
    private bool _showPortrait = false, _petMoved, _moving, _editing;
    private Vector2? _petPosition;
    private Vector2 _petStart, _petOrigin;
    private VBoxContainer _options = null!, _personal = null!;
    private Button _teamSettings = null!, _battle = null!;
    private LineEdit _url = null!, _token = null!, _model = null!, _path = null!;
    private Label _privateHint = null!;
    private string _savedUrl = "";
    private bool _hadKey, _settingsDirty;
    private Button _privateHelp = null!, _testPrivate = null!;
    public event Action? PrivateTestRequested;
    public void PrivateIssue(string text)
    {
        _privateHelp.Text = text;
        _privateHelp.Visible = Private && !_credentials.Visible && text.Length > 0;
    }
    private void OpenPrivateSetup()=>SetPage(Page.Model);
    public void PrivateTestResult(string result, bool busy)
    {
        _testPrivate.Disabled = busy;
        _testPrivate.Text = busy ? "正在测试…" : "测试连接";
        PrivateHint(result);
    }
    public event Action? PrivateStatusRequested;
    public event Action<string>? ImportRequested;
    public event Action<string,string,string?>? PrivateSaveRequested;

    private TextureRect Art(Node parent, string name, float width, float height)
    {
        var tex = new TextureRect { Name = name, CustomMinimumSize = _t.Size(width, height),
            ExpandMode = TextureRect.ExpandModeEnum.IgnoreSize, StretchMode = TextureRect.StretchModeEnum.KeepAspectCentered,
            MouseFilter = Control.MouseFilterEnum.Ignore, SizeFlagsVertical = Control.SizeFlags.ShrinkBegin };
        tex.TextureFilter = CanvasItem.TextureFilterEnum.LinearWithMipmaps;
        parent.AddChild(tex);
        tex.Texture = Texture(name);
        return tex;
    }
    // Keep private card art in this session only. Never send it through the team channel.
    public void RememberCardArt(string id,string? encoded)
    {
        var key=ArtName(id);
        if(!key.StartsWith("card-",StringComparison.Ordinal))return;
        _art.Remove(key);
        if(string.IsNullOrEmpty(encoded)||encoded.Length>2097152)return;
        try {
            var bytes=Convert.FromBase64String(encoded);
            if(bytes.Length<33 || !bytes.AsSpan(0,8).SequenceEqual(new byte[]{137,80,78,71,13,10,26,10}))return;
            static uint Dim(byte[] data,int at)=>System.Buffers.Binary.BinaryPrimitives.ReadUInt32BigEndian(data.AsSpan(at,4));
            if(Dim(bytes,16) is 0 or >2048 || Dim(bytes,20) is 0 or >2048)return;
            using var im=new Image();
            if(im.LoadPngFromBuffer(bytes)!=Error.Ok)return;
            if(Math.Max(im.GetWidth(),im.GetHeight())>512){
                float k=512f/Math.Max(im.GetWidth(),im.GetHeight());
                im.Resize(Math.Max(1,(int)(im.GetWidth()*k)),Math.Max(1,(int)(im.GetHeight()*k)));
            }
            im.GenerateMipmaps();
            _art[key]=ImageTexture.CreateFromImage(im);
        } catch(FormatException) { }
    }
    private Texture2D? Texture(string name)
    {
        if (_art.TryGetValue(name, out var cached)) return cached;
        if(name.Length==5 && name[4] is >= '0' and <= '2' && (name.StartsWith("mini")||name.StartsWith("bust")||name.StartsWith("yay!"))){
            int i=name[4]-'0';
            bool tall=name.StartsWith("bust");
            var sheet=Texture(tall?"trio":"minis");
            if(sheet==null)return null;
            Rect2 frame=tall ? i switch{0=>new Rect2(0,0,504,1024),1=>new Rect2(510,0,518,1024),_=>new Rect2(1031,0,505,1024)}
                :new Rect2(i*512,name.StartsWith("yay!")?512:0,512,512);
            return _art[name]=new AtlasTexture{Atlas=sheet,Region=frame,FilterClip=true};
        }
        if(name.StartsWith("card-",StringComparison.Ordinal)){
            if(_art.TryGetValue("cardIcon",out var icon))return icon;
            using var marker=new Image();
            const string svg="<svg xmlns='http://www.w3.org/2000/svg' width='192' height='192' viewBox='0 0 96 96'><circle cx='48' cy='48' r='45' fill='#35605f'/><circle cx='48' cy='48' r='39' stroke='#f3ce8c' stroke-width='2' fill='none'/><path d='M46 17Q49 43 73 47Q49 51 46 77Q42 51 19 47Q42 43 46 17' fill='#fff1c5'/><circle cx='66' cy='28' r='4' fill='#ff9994'/></svg>";
            if(marker.LoadSvgFromString(svg)!=Error.Ok)return null;
            marker.GenerateMipmaps();
            return _art["cardIcon"]=ImageTexture.CreateFromImage(marker);
        }
        using var stream = typeof(MateDock).Assembly.GetManifestResourceStream("SpireMate." + name + ".png");
        if (stream == null) return null;
        using var buf = new MemoryStream();
        stream.CopyTo(buf);
        using var im = new Image();
        if (im.LoadPngFromBuffer(buf.ToArray()) != Error.Ok) return null;
        im.GenerateMipmaps();
        return _art[name] = ImageTexture.CreateFromImage(im);
    }

    private void MovePet(InputEvent ev)
    {
        if (ev is InputEventMouseButton { ButtonIndex: MouseButton.Left } b)
        {
            _moving = b.Pressed;
            if (!_moving) return;
            _petMoved = false;
            _petOrigin = Pill.Position;
            _petStart = b.GlobalPosition;
        }
        if (_moving && ev is InputEventMouseMotion m)
        {
            var delta = m.GlobalPosition - _petStart;
            if (delta.Length() > 4) _petMoved = true;
            if (_petMoved) _petPosition = _petOrigin + delta;
        }
    }

    private void PlacePortrait(Control c, Vector2 size, Vector2 viewport, Rect2 hud, float fit)
    {
        _portrait.Visible = Panel.Visible && _page==Page.Chat && _showPortrait && _portrait.Texture != null;
        if (!_portrait.Visible) return;
        _portrait.Scale = Vector2.One * fit;
        Vector2 area = _portrait.Size * fit;
        float x = c.Position.X - area.X + 8;
        if (x < 0) x = c.Position.X + size.X - 8;
        Vector2 pos = new(x, Math.Max(4, c.Position.Y + size.Y - area.Y));
        var bounds = new Rect2(pos, area);
        _portrait.Visible = bounds.End.X < viewport.X && (!hud.HasArea() || !bounds.Intersects(hud));
        _portrait.Position = pos.Round();
    }

    private void TogglePortrait(){
        _showPortrait=!_showPortrait;
        ToggleSkin(_portraitButton,_showPortrait);
    }
    private void ClosePersonal()
    {
        CloseEditor();CloseProfile();
        _token.Clear();
        _settingsDirty = false;
        _path.Clear();
        _personal.Visible = false;
        _credentials.Visible = false;
    }

    private VBoxContainer _profile = null!;
    private Label _record = null!;
    private LineEdit _note = null!;
    private Func<LineEdit> _newNote = null!;
    private Button _saveNote = null!;
    private int _noteGeneration;
    public event Action<string, int, string?>? NoteRequested;
    private void CloseProfile()
    {
        if (!_profile.Visible) return;
        _confirmUntil=0;_revision++;
        _clearBond.Text="清空这位伙伴的记忆";
        _moments.Text="";
        _profile.Visible = false;
        _noteGeneration++;
        // Do not carry the previous character's undo buffer into another editor.
        var row = _note.GetParent();
        _note.Text = "";
        row.RemoveChild(_note);
        _note.QueueFree();
        _note = _newNote();
        row.MoveChild(_note, 0);
        _record.Text = "";
    }

    private void ReadOrSaveNote(string? note)
    {
        if (!_personal.Visible || !_profile.Visible || !Private || Partner.Length == 0) return;
        _saveNote.Disabled = true;
        _note.Editable = false;
        _record.Text = note == null ? "正在读取…" : "正在保存…";
        NoteRequested?.Invoke(Channel, ++_noteGeneration, note);
    }

    public void ShowNote(string id, int generation, string? note, bool saved, string recent)
    {
        if (!_profile.Visible || generation != _noteGeneration || id != Channel || !Private) return;
        if (note == null)
        {
            _record.Text = "未能连接伙伴服务，关闭档案后重试";
            _note.Editable = saved;
            _saveNote.Disabled = !saved;
            return;
        }
        _moments.Text=recent.Length==0?"还没有共同经历":"最近的共同经历\n"+recent;
        _note.Text = note;
        _note.Editable = true;
        _saveNote.Disabled = false;
        _record.Text = (saved ? "已保存 · " : "") + ShortName(Partner) + "的聊天偏好";
    }
    public void PrivateHint(string text) {
        _privateHint.Text=text;_privateHint.TooltipText=text;
        bool warning=text.Contains("失败")||text.Contains("请")||text.Contains("未连接")||text.Contains("未能")||text.Contains("还需");
        _privateHint.AddThemeColorOverride("font_color",warning?Alert:Jade);
    }
    public void PersonalStatus(string url, string model, bool hasKey, bool ready)
    {
        if (_page!=Page.Model || _settingsDirty) return;
        _token.Clear();
        _settingsDirty = false;
        _hadKey = hasKey;
        _savedUrl = url;
        _url.Text = url;
        _model.Text = model;
        _token.PlaceholderText = hasKey ? "已保存密钥 · 留空保留" : "API Key · 本地免密可留空";
        PrivateHint(ready ? "已读取配置，可测试连接" : "请填写伙伴聊天模型信息");
    }
    private VBoxContainer _credentials = null!;
    private void BuildPersonal(Control stack)
    {
        _portrait = Art(Panel.GetParent(), "portrait", 244, 366);
        _portrait.Size = _portrait.CustomMinimumSize;
        _personal = new VBoxContainer { Name = "PrivateSettings", Visible = false };
        stack.AddChild(_personal);
        _personal.AddThemeConstantOverride("separation",_t.Px(12));
        _privateHint = _t.Text(_personal, "", 17, Jade, false, true);
        _privateHint.ClipText = true;
        LineEdit Field(Control parent, string name, string hint)
        {
            var line = new LineEdit { Name = name, PlaceholderText = hint, ContextMenuEnabled = true,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, CustomMinimumSize = _t.Size(0, 49) };
            _t.FieldSkin(line);
            parent.AddChild(line);
            return line;
        }
        _partnerTools=Column(_personal,12);
        Heading(_partnerTools,"我的伙伴");
        var actions=_t.Row(_partnerTools);
        _startChat=_t.ActionButton(actions,"StartChat","开始聊天",()=>{
            if(Partner.Length==0){PrivateHint("请先连接本机伙伴服务，再选择角色。");return;}
            SetPage(Page.Chat);
            _input.GrabFocus();
        },true,18);
        _t.Solid(_startChat,Jade);
        _t.ActionButton(actions,"ChatSetup","聊天设置",()=>SetPage(Page.Model),true,17);
        var main=_t.Row(_partnerTools);
        BuildEditor(main,Field);
        _pin = _t.ActionButton(main, "Pin", "设为默认", SetMain, true);
        _pin.TooltipText = "进入新房间时默认和这位伙伴聊天";
        _t.ActionButton(main, "Profile", "陪伴档案", () =>
        {
            CloseEditor();
            if (_profile.Visible) { CloseProfile(); return; }
            if (Partner.Length == 0) { PrivateHint("请先连接伙伴服务并选择角色"); return; }
            _credentials.Visible = false;
            _token.Clear();
            _profile.Visible = true;
            ReadOrSaveNote(null);
        }, true);
        _join = _t.ActionButton(_partnerTools,"InvitePartner","邀请一起爬塔",InvitePartner,true,18);
        _join.TooltipText="添加一位独立出牌的 AI 队友，占用一个队伍名额";
        _joinInfo=_t.Text(_partnerTools,"",16,Mist,wrap:true);
        _profile = new VBoxContainer { Name = "ProfilePanel", Visible = false };
        _partnerTools.AddChild(_profile);
        _profile.AddThemeConstantOverride("separation",_t.Px(9));
        _record = _t.Text(_profile, "", 12, Lilac, false, true);
        _record.ClipText = true;
        var noteRow = _t.Row(_profile);
        _newNote = () =>
        {
            var note = Field(noteRow, "BondNote", "如：喜欢稳妥路线，称呼我为队长");
            note.MaxLength = 500;
            return note;
        };
        _note = _newNote();
        _saveNote = _t.ActionButton(noteRow, "SaveNote", "保存", () => ReadOrSaveNote(_note.Text));
        BuildMemory();
        _t.Rule(_partnerTools);
        var importTitle=_t.Row(_partnerTools);_t.Text(importTitle,"新建伙伴",18,Paper,true,true);
        _t.ActionButton(importTitle,"Reload","刷新列表",()=>ReloadRequested?.Invoke(),false,16);
        var row = _t.Row(_partnerTools);
        _path = Field(row, "CardPath", "粘贴 PNG / JSON 文件路径");
        _t.ActionButton(row, "Import", "导入为新伙伴", () => ImportRequested?.Invoke(_path.Text.Trim().Trim('"')));
        _teamLibrary=_t.ActionButton(_partnerTools,"TeamLibrary","队伍酒馆  ·  管理全队的角色与模型",()=>TavernRequested?.Invoke(),true,16);
        _teamLibrary.TooltipText="仅房主可管理。队伍角色需要单独导入。";
        _partnerTools.MoveChild(_join,_partnerTools.GetChildCount()-1);
        _partnerTools.MoveChild(_joinInfo,_partnerTools.GetChildCount()-1);
        _credentials = new VBoxContainer { Visible = false, Name = "Credentials" };
        _credentials.VisibilityChanged += () =>
        {
            if (_privateHelp != null && GodotObject.IsInstanceValid(_privateHelp))
                _privateHelp.Visible = Private && !_credentials.Visible && _privateHelp.Text.Length > 0;
        };
        _personal.AddChild(_credentials);
        _credentials.AddThemeConstantOverride("separation",_t.Px(11));
        Heading(_credentials,"伙伴模型地址   ·   OpenAI 兼容");
        _url = Field(_credentials, "PrivateUrl", "https://…/v1");
        Heading(_credentials,"模型名称");
        _model = Field(_credentials, "PrivateModel", "服务商提供的模型 ID");
        Heading(_credentials,"API Key");
        _token = Field(_credentials, "PrivateKey", "API Key");
        _token.Secret = true;
        _url.TextChanged+=_=>{
            _settingsDirty=true;
            if(_hadKey&&_url.Text.Trim().TrimEnd('/')!=_savedUrl.TrimEnd('/')){
                _token.PlaceholderText="地址已变更，请重新填写密钥";
                PrivateHint("新地址不会沿用已保存的密钥");
            }else _token.PlaceholderText=_hadKey?"已保存密钥 · 留空保留":"API Key · 本地免密可留空";
        };
        _model.TextChanged += _ => _settingsDirty = true;
        _token.TextChanged += _ => _settingsDirty = true;
        _t.Text(_credentials,"密钥以明文保存在本机。\n消息、局面和启用的记忆会发给所选服务。",16,Mist,wrap:true);
        var buttons = _t.Row(_credentials);
        _t.ActionButton(buttons, "RefreshPrivate", "重新连接", () => PrivateStatusRequested?.Invoke(), true);
        _testPrivate = _t.ActionButton(buttons, "TestPrivate", "测试连接", () =>
        {
            if (_settingsDirty) { PrivateHint("请先保存设置，再测试连接。"); return; }
            PrivateTestRequested?.Invoke();
        }, true);
        _testPrivate.TooltipText = "使用已保存的配置发送一句测试问候，不附带局面和记忆";
        var save=_t.ActionButton(buttons, "SavePrivate", "保存设置", () =>
        {
            string url = _url.Text.Trim().TrimEnd('/');
            if (!Uri.TryCreate(url, UriKind.Absolute, out var address) ||
                !(address.Scheme == "https" || (address.Scheme == "http" && address.IsLoopback)) ||
                address.UserInfo.Length != 0 || string.IsNullOrWhiteSpace(_model.Text))
            { PrivateHint("请填写 HTTPS 或本机地址及模型名"); return; }
            string? token = _token.Text.Trim();
            if (token == "" && _hadKey && url == _savedUrl.TrimEnd('/')) token = null;
            _token.Clear();
            _settingsDirty = false;
            PrivateHint("正在保存伙伴聊天设置…");
            PrivateSaveRequested?.Invoke(url, _model.Text.Trim(), token);
        }, true);
        _t.Solid(save,Jade);
        foreach(Control el in buttons.GetChildren())el.CustomMinimumSize=_t.Size(0,49);
    }
}
