using System;
using System.IO;
using Godot;
using static SpireAdvisor.Ui.MateTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    private TextureRect _portrait = null!, _pet = null!;
    private Texture2D? _snow;
    private bool _showPortrait = true, _petMoved, _moving, _editing;
    private Vector2? _petPosition;
    private Vector2 _petStart, _petOrigin;
    private VBoxContainer _options = null!, _personal = null!;
    private Button _teamSettings = null!, _battle = null!;
    public void BattleAvailability(bool allowed, bool playing, int count)
    {
        _battle.Disabled = !allowed;
        _battle.Text = playing ? $"战斗 Bot · {count} 名" : allowed ? "＋ 战斗 Bot" : "战斗席已满";
        _battle.TooltipText = playing ? "请在开局前添加战斗 Bot" : "仅房主可添加，每个 Bot 占一席";
    }
    private LineEdit _url = null!, _token = null!, _model = null!, _path = null!;
    private Label _privateHint = null!;
    private string _savedUrl = "";
    private bool _hadKey;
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
        if (name == "snow" && _snow != null) tex.Texture = _snow;
        else
        {
            using var stream = typeof(MateDock).Assembly.GetManifestResourceStream("SpireMate." + name + ".png");
            if (stream == null) return tex;
            using var buf = new MemoryStream();
            stream.CopyTo(buf);
            using var im = new Image();
            if (im.LoadPngFromBuffer(buf.ToArray()) != Error.Ok) return tex;
            im.GenerateMipmaps();
            tex.Texture = ImageTexture.CreateFromImage(im);
            if (name == "snow") _snow = tex.Texture;
        }
        return tex;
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
    private void ToggleOptions() { ClosePersonal(); _options.Visible = !_options.Visible; }
    private void ClosePersonal() { _token.Clear(); _personal.Visible = false; }
    private void TogglePersonal()
    {
        if (_personal.Visible) { ClosePersonal(); return; }
        Switch(_card);
        _options.Visible = false;
        _personal.Visible = true;
        PrivateHint("连接本机私聊服务…");
        PrivateStatusRequested?.Invoke();
    }
    public void PrivateHint(string text) { _privateHint.Text = text; _privateHint.TooltipText = text; }
    public void PersonalStatus(string url, string model, bool hasKey, bool ready)
    {
        if (!_personal.Visible) return;
        _hadKey = hasKey;
        _savedUrl = url;
        _url.Text = url;
        _model.Text = model;
        _token.PlaceholderText = hasKey ? "已保存密钥 · 留空保留" : "API Key · 本地免密可留空";
        PrivateHint(ready ? "已连接 · 仅用于本机私聊" : "已连接 · 请配置私聊模型");
    }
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
        var row = _t.Row(_personal);
        _path = Field(row, "CardPath", "角色卡路径 · PNG / JSON");
        _t.ActionButton(row, "Import", "导入角色", () => ImportRequested?.Invoke(_path.Text.Trim().Trim('"')));
        _url = Field(_personal, "PrivateUrl", "API 地址 · OpenAI 兼容");
        _model = Field(_personal, "PrivateModel", "模型名");
        _token = Field(_personal, "PrivateKey", "API Key");
        _token.Secret = true;
        _t.Text(_personal, "密钥明文保存在本机，消息与局面会发往所选服务。", 11, Mist);
        var buttons = _t.Row(_personal);
        _t.ActionButton(buttons, "RefreshPrivate", "重新连接", () => PrivateStatusRequested?.Invoke(), true);
        _t.ActionButton(buttons, "SavePrivate", "保存私聊设置", () =>
        {
            string url = _url.Text.Trim().TrimEnd('/');
            if (!Uri.TryCreate(url, UriKind.Absolute, out var address) ||
                !(address.Scheme == "https" || (address.Scheme == "http" && address.IsLoopback)) ||
                address.UserInfo.Length != 0 || string.IsNullOrWhiteSpace(_model.Text))
            { PrivateHint("请填写 HTTPS 或本机地址及模型名"); return; }
            string? token = _token.Text.Trim();
            if (token == "" && _hadKey && url == _savedUrl.TrimEnd('/')) token = null;
            _token.Clear();
            PrivateSaveRequested?.Invoke(url, _model.Text.Trim(), token);
        }, true);
    }
}
