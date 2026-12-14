using System;
using Godot;

namespace SpireAdvisor.Ui;

// Shared only by the Godot view and the standalone desktop preview. Uses stock
// controls throughout so the mod doesn't need a Godot script assembly loader.
internal sealed class MateChatTheme
{
    public static readonly Color Ink = new("fff9ef"), Surface = new("fffcf6"), Rim = new("e5dacc"),
        Gold = new("a76622"), Jade = new("196c62"), Paper = new("403b43"), Mist = new("746b70"),
        Alert = new("b54545"), Blue = new("34658a"), Lilac = new("945473"),
        Tea = new("e1f2e9"), Blush = new("f9e0df"), Sand = new("f3ebdf");
    public static Color Seat(int seat) => seat switch { 0 => Gold, 1 => Jade, 2 => Lilac, 3 => Blue, _ => Mist };
    public readonly float S;
    public MateChatTheme(float s) => S = s;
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
        var box = Box(Ink, new Color("efdbc6"), 29, 21, 20);
        box.ShadowColor = new Color(0.01f, 0.02f, 0.05f, 0.38f);
        box.ShadowSize = Px(19);
        box.ShadowOffset = Size(0, 5);
        return box;
    }
    public void FontFor(Control c, int n, bool bold = false)
    {
        Font? f = bold ? Hud.BoldFont ?? Hud.BodyFont : Hud.BodyFont;
        if (f != null) c.AddThemeFontOverride("font", f);
        c.AddThemeFontSizeOverride("font_size", Px(Math.Max(16,n)));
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
        Color soft=Surface.Lerp(accent,.115f);
        b.AddThemeStyleboxOverride("normal",Box(on?soft:Surface,on?new Color(accent,.45f):Rim,14,11,7));
        b.AddThemeStyleboxOverride("hover",Box(Surface.Lerp(accent,.16f),accent,14,11,7));
        b.AddThemeStyleboxOverride("pressed",Box(Surface.Lerp(accent,.23f),accent,14,11,7));
        b.AddThemeStyleboxOverride("disabled",Box(Sand,Colors.Transparent,14,11,7));
        b.AddThemeStyleboxOverride("focus",new StyleBoxEmpty());
        b.AddThemeColorOverride("font_color", on ? accent : Paper);
        b.AddThemeColorOverride("font_hover_color",accent);
        b.AddThemeColorOverride("font_pressed_color",accent);
        b.AddThemeColorOverride("font_disabled_color",Mist);
        if(b is OptionButton opt){
            opt.AddThemeColorOverride("font_hover_pressed_color",Jade);
            opt.AddThemeConstantOverride("arrow_margin",Px(12));
            var pop=opt.GetPopup();
            pop.AddThemeStyleboxOverride("panel",Box(Ink,Rim,16,9,9));
            pop.AddThemeStyleboxOverride("hover",Box(Tea,Colors.Transparent,9,5,6));
            pop.AddThemeColorOverride("font_color",Paper);
            pop.AddThemeColorOverride("font_hover_color",Jade);
            pop.AddThemeColorOverride("font_disabled_color",Mist);
            pop.AddThemeConstantOverride("v_separation",Px(14));
            pop.AddThemeFontSizeOverride("font_size",Px(18));
            if(Hud.BodyFont!=null)pop.AddThemeFontOverride("font",Hud.BodyFont);
        }
    }
    public void Solid(Button b, Color color){
        foreach(string state in new[]{"normal","hover","pressed","hover_pressed"}){
            var bg=state=="normal"?color:color.Lerp(state=="hover"?Colors.White:Colors.Black,.12f);
            b.AddThemeStyleboxOverride(state,Box(bg,Colors.Transparent,18,15,8));
            b.AddThemeColorOverride(state=="normal"?"font_color":"font_"+state+"_color",Ink);
        }
    }
    public void FieldSkin(LineEdit field,int size=19){
        FontFor(field,size);
        field.AddThemeStyleboxOverride("normal",Box(Surface,Rim,15,14,8));
        field.AddThemeStyleboxOverride("focus",Box(Colors.Transparent,Jade,15,14,8));
        field.AddThemeStyleboxOverride("read_only",Box(Sand,Rim,15,14,8));
        field.AddThemeColorOverride("font_color",Paper);
        field.AddThemeColorOverride("font_placeholder_color",Mist);
        field.AddThemeColorOverride("caret_color",Jade);
        field.AddThemeColorOverride("selection_color",new Color("95d1c5"));
        field.AddThemeColorOverride("font_selected_color",Paper);
        field.AddThemeColorOverride("clear_button_color",Mist);
    }
    public Button ActionButton(Control parent, string name, string caption, Action action, bool fill = false, int size = 13)
    {
        var b = new Button
        {
            Name = name,
            Text = caption,
            FocusMode = Control.FocusModeEnum.None,
            CustomMinimumSize = Size(0, 42),
            MouseDefaultCursorShape = Control.CursorShape.PointingHand
        };
        if (fill) { b.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill; b.ClipText = true; }
        FontFor(b, Math.Max(17,size));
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
}
