using System;
using System.IO;
using Godot;
using static SpireAdvisor.Ui.MateTheme;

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
        _ => "snow"
    };
    private void ShowCompanionArt(string active, string primary)
    {
        var current = ArtName(active);
        _avatar.Texture = Texture(current);
        _pet.Texture = Texture(ArtName(primary));
        _portrait.Texture = Texture(current == "snow" ? "portrait" : current);
    }
    private bool _showPortrait = true, _petMoved, _moving, _editing;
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
    private void OpenPrivateSetup()
    {
        if (!_personal.Visible) TogglePersonal();
        CloseProfile();
        _credentials.Visible = true;
    }
    public void PrivateTestResult(string result, bool busy)
    {
        _testPrivate.Disabled = busy;
        _testPrivate.Text = busy ? "正在测试…" : "测试私聊";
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
    private Texture2D? Texture(string name)
    {
        if (_art.TryGetValue(name, out var cached)) return cached;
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
        _portrait.Visible = Panel.Visible && _showPortrait && _portrait.Texture != null;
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

    private void TogglePortrait() => _showPortrait = !_showPortrait;
    private void ToggleOptions() { _squad.Visible = false; ClosePersonal(); _options.Visible = !_options.Visible; }
    private void ClosePersonal()
    {
        CloseProfile();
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

    public void ShowNote(string id, int generation, string? note, bool saved)
    {
        if (!_profile.Visible || generation != _noteGeneration || id != Channel || !Private) return;
        if (note == null)
        {
            _record.Text = "未能连接私聊服务，关闭档案后重试";
            _note.Editable = saved;
            _saveNote.Disabled = !saved;
            return;
        }
        _note.Text = note;
        _note.Editable = true;
        _saveNote.Disabled = false;
        _record.Text = (saved ? "已保存 · " : "") + Partner + " 的私聊偏好";
    }
    private void TogglePersonal()
    {
        if (_personal.Visible) { ClosePersonal(); return; }
        _squad.Visible = false;
        Switch(_card);
        _options.Visible = false;
        _personal.Visible = true;
        PrivateHint("连接本机私聊服务…");
        PrivateStatusRequested?.Invoke();
    }
    public void PrivateHint(string text) { _privateHint.Text = text; _privateHint.TooltipText = text; }
    public void PersonalStatus(string url, string model, bool hasKey, bool ready)
    {
        if (!_personal.Visible || _settingsDirty) return;
        _token.Clear();
        _settingsDirty = false;
        _hadKey = hasKey;
        _savedUrl = url;
        _url.Text = url;
        _model.Text = model;
        _token.PlaceholderText = hasKey ? "已保存密钥 · 留空保留" : "API Key · 本地免密可留空";
        PrivateHint(ready ? "已读取私聊配置 · 可测试模型" : "请配置私聊模型 · 公共 API 单独保存");
    }
    private VBoxContainer _credentials = null!;
    private void BuildPersonal(Control stack)
    {
        _portrait = Art(Panel.GetParent(), "portrait", 208, 260);
        _portrait.Size = _portrait.CustomMinimumSize;
        _personal = new VBoxContainer { Name = "PrivateSettings", Visible = false };
        stack.AddChild(_personal);
        _privateHint = _t.Text(_personal, "", 12, Lilac, true, true);
        _privateHint.ClipText = true;
        LineEdit Field(Control parent, string name, string hint)
        {
            var line = new LineEdit { Name = name, PlaceholderText = hint, ContextMenuEnabled = true,
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, CustomMinimumSize = _t.Size(0, 30) };
            _t.FontFor(line, 13);
            line.AddThemeStyleboxOverride("normal", _t.Box(Ink, new Color("58486f"), 8));
            line.AddThemeColorOverride("font_color", Paper);
            line.AddThemeColorOverride("font_placeholder_color", Mist);
            parent.AddChild(line);
            return line;
        }
        var main = _t.Row(_personal);
        _pin = _t.ActionButton(main, "Pin", "设为主伙伴", SetMain, true);
        _pin.TooltipText = "主伙伴会在新房间和桌宠私聊中默认出现，不占战斗席位";
        _t.ActionButton(main, "Profile", "陪伴档案", () =>
        {
            if (_profile.Visible) { CloseProfile(); return; }
            if (Partner.Length == 0) { PrivateHint("请先连接私聊服务并选择角色"); return; }
            _credentials.Visible = false;
            _token.Clear();
            _profile.Visible = true;
            ReadOrSaveNote(null);
        }, true);
        _t.ActionButton(main, "PrivatePrefs", "私聊模型", () =>
        {
            CloseProfile();
            _credentials.Visible = !_credentials.Visible;
            if (!_credentials.Visible) _token.Clear();
        }, true);
        _profile = new VBoxContainer { Name = "ProfilePanel", Visible = false };
        _personal.AddChild(_profile);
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
        _t.Text(_profile, "仅用于这位伙伴的私聊。关闭长期记忆后不带入新提示词。", 11, Mist, wrap: true);
        var row = _t.Row(_personal);
        _path = Field(row, "CardPath", "角色卡路径 · PNG / JSON");
        _t.ActionButton(row, "Import", "导入角色", () => ImportRequested?.Invoke(_path.Text.Trim().Trim('"')));
        _credentials = new VBoxContainer { Visible = false, Name = "Credentials" };
        _credentials.VisibilityChanged += () =>
        {
            if (_privateHelp != null && GodotObject.IsInstanceValid(_privateHelp))
                _privateHelp.Visible = Private && !_credentials.Visible && _privateHelp.Text.Length > 0;
        };
        _personal.AddChild(_credentials);
        _url = Field(_credentials, "PrivateUrl", "API 地址 · OpenAI 兼容");
        _model = Field(_credentials, "PrivateModel", "模型名");
        _token = Field(_credentials, "PrivateKey", "API Key");
        _token.Secret = true;
        _url.TextChanged += _ => _settingsDirty = true;
        _model.TextChanged += _ => _settingsDirty = true;
        _token.TextChanged += _ => _settingsDirty = true;
        _t.Text(_credentials, "密钥明文保存在本机，消息与局面会发往所选服务。", 11, Mist);
        var buttons = _t.Row(_credentials);
        _t.ActionButton(buttons, "RefreshPrivate", "重新连接", () => PrivateStatusRequested?.Invoke(), true);
        _testPrivate = _t.ActionButton(buttons, "TestPrivate", "测试私聊", () =>
        {
            if (_settingsDirty) { PrivateHint("请先保存设置，再测试私聊。"); return; }
            PrivateTestRequested?.Invoke();
        }, true);
        _testPrivate.TooltipText = "使用已保存的配置发送一句测试问候，不附带局面和记忆";
        _t.ActionButton(buttons, "SavePrivate", "保存设置", () =>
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
            PrivateHint("正在保存私聊设置…");
            PrivateSaveRequested?.Invoke(url, _model.Text.Trim(), token);
        }, true);
    }
}
