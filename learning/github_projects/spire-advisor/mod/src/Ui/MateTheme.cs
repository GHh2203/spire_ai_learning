using System;
using Godot;

namespace SpireAdvisor.Ui;

// Shared only by the Godot view and the standalone desktop preview. Uses stock
// controls throughout so the mod doesn't need a Godot script assembly loader.
internal sealed class MateTheme
{
    public static readonly Color Ink = new("101828"), Surface = new("1b2940"), Rim = new("384b62"),
        Gold = new("f5d59a"), Jade = new("76e3c4"), Paper = new("eff4fc"), Mist = new("a6b9d1"),
        Alert = new("ffa28a"), Blue = new("92c7ff"), Lilac = new("c2acff");
    public static Color Seat(int seat) => seat switch { 0 => Gold, 1 => Jade, 2 => Lilac, 3 => Blue, _ => Mist };
    public readonly float S;
    public MateTheme(float s) => S = s;
    public int Px(float n) => Math.Max(1, Mathf.RoundToInt(n * S));
    public Vector2 Size(float w, float h) => new(w * S, h * S);

    public StyleBoxFlat Box(Color bg, Color edge, float radius = 7, float x = 8, float y = 5)
    {
        var box = new StyleBoxFlat
        {
            BgColor = bg,
            BorderColor = edge,
            ContentMarginLeft = x * S,
            ContentMarginRight = x * S,
            ContentMarginTop = y * S,
            ContentMarginBottom = y * S
        };
        if (edge.A > 0) box.SetBorderWidthAll(Px(1));
        box.SetCornerRadiusAll(Px(radius));
        return box;
    }
    public StyleBoxFlat Shell()
    {
        var box = Box(new Color("101928f9"), new Color("647387"), 15, 15, 14);
        box.ShadowColor = new Color(0.01f, 0.02f, 0.05f, 0.38f);
        box.ShadowSize = Px(14);
        box.ShadowOffset = Size(0, 5);
        return box;
    }
    public void FontFor(Control c, int n, bool bold = false)
    {
        Font? f = bold ? Hud.BoldFont ?? Hud.BodyFont : Hud.BodyFont;
        if (f != null) c.AddThemeFontOverride("font", f);
        c.AddThemeFontSizeOverride("font_size", Px(n));
    }
    public Label Text(Node parent, string caption, int size, Color color, bool bold = false, bool fill = false, bool wrap = false)
    {
        var label = new Label
        {
            Text = caption,
            VerticalAlignment = VerticalAlignment.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        if (wrap) label.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        FontFor(label, size, bold);
        label.AddThemeColorOverride("font_color", color);
        if (fill)
        {
            label.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            label.ClipText = true;
            label.TextOverrunBehavior = TextServer.OverrunBehavior.TrimEllipsis;
        }
        parent.AddChild(label);
        return label;
    }
    public void Paint(Button b, bool on, Color accent)
    {
        b.AddThemeStyleboxOverride("normal", on ? Box(Surface.Lerp(accent, .16f), new Color(accent, .65f)) : Box(Surface, new Color(Rim, .72f)));
        b.AddThemeStyleboxOverride("hover", Box(Surface.Lerp(accent, .22f), accent));
        b.AddThemeStyleboxOverride("pressed", Box(Surface.Lerp(accent, .34f), accent));
        b.AddThemeStyleboxOverride("disabled", Box(new Color(Surface, .45f), new Color(Rim, .45f)));
        b.AddThemeColorOverride("font_color", on ? accent : Paper);
        b.AddThemeColorOverride("font_hover_color", accent);
        b.AddThemeColorOverride("font_pressed_color", Paper);
        b.AddThemeColorOverride("font_disabled_color", Mist);
    }
    public Button ActionButton(Control parent, string name, string caption, Action action, bool fill = false, int size = 13)
    {
        var b = new Button
        {
            Name = name,
            Text = caption,
            FocusMode = Control.FocusModeEnum.None,
            CustomMinimumSize = Size(0, 30),
            MouseDefaultCursorShape = Control.CursorShape.PointingHand
        };
        if (fill) { b.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill; b.ClipText = true; }
        FontFor(b, size);
        Paint(b, false, Jade);
        b.Pressed += action;
        parent.AddChild(b);
        return b;
    }
    public HBoxContainer Row(Control parent, int gap = 6)
    {
        var h = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
        h.AddThemeConstantOverride("separation", Px(gap));
        parent.AddChild(h);
        return h;
    }
    public void Rule(Control parent)
    {
        parent.AddChild(new ColorRect { Color = Rim, CustomMinimumSize = Size(0, 1), MouseFilter = Control.MouseFilterEnum.Ignore });
    }
    // Draw at native UI scale, without a texture dependency in the game package.
    public void Kitten(Control parent, float width)
    {
        var face = new Control {
            CustomMinimumSize = Size(width, width), MouseFilter = Control.MouseFilterEnum.Ignore,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter
        };
        parent.AddChild(face);
        face.Draw += () =>
        {
            float k = width * S / 40;
            Vector2 P(float x, float y) => new(x * k, y * k);
            Color cream = new("fff0e6"), pink = new("ff99b4"), plum = new("462d50");
            void Circle(float x, float y, float r, Color c) => face.DrawCircle(P(x, y), r * k, c, true, -1, true);
            void Triangle(Vector2 a, Vector2 b, Vector2 c, Color tint) =>
                face.DrawColoredPolygon(new[] { a, b, c }, tint);
            Circle(20, 21, 18, new Color("70588c"));
            for (int side = -1; side <= 1; side += 2)
            {
                Triangle(P(20 + 15*side, 18), P(20 + 13*side, 3), P(20 + 3*side, 12), cream);
                Triangle(P(20 + 13*side, 15), P(20 + 12*side, 7), P(20 + 7*side, 13), pink);
            }
            Circle(20, 21, 12.5f, cream);
            Circle(13, 23, 9, cream);
            Circle(27, 23, 9, cream);
            for (int side = -1; side <= 1; side += 2)
            {
                float x = 20 + 6.5f * side;
                Circle(x, 21, 2.55f, plum);
                Circle(x - .6f, 20, .85f, Colors.White);
                Circle(20 + 10*side, 25, 2.2f, pink);
                face.DrawArc(P(20 + 1.6f*side, 24), 1.7f*k, 0, Mathf.Pi, 10, plum, 1.25f*k, true);
            }
            Circle(20, 23.5f, 1.3f, pink);
            face.DrawColoredPolygon(new[] { P(30, 6), P(32, 11), P(37, 13), P(32, 15),
                P(30, 20), P(28, 15), P(23, 13), P(28, 11) }, Gold);
        };
    }

    public void Emblem(Control parent, Color accent)
    {
        var frame = new Control
        {
            CustomMinimumSize = Size(28, 28),
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            MouseFilter = Control.MouseFilterEnum.Ignore
        };
        parent.AddChild(frame);
        foreach (int side in new[] { 18, 12, 6 })
        {
            var gem = new Panel
            {
                Size = Size(side, side),
                PivotOffset = Size(side / 2f, side / 2f),
                Position = Size(14 - side / 2f, 14 - side / 2f),
                RotationDegrees = 45,
                MouseFilter = Control.MouseFilterEnum.Ignore
            };
            gem.AddThemeStyleboxOverride("panel", Box(side == 6 ? accent : Ink, side == 12 ? new Color(accent, .45f) : accent, 2, 0, 0));
            frame.AddChild(gem);
        }
    }
}
