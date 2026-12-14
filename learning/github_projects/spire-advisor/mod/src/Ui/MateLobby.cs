using System;
using Godot;
using static SpireAdvisor.Ui.MateChatTheme;

namespace SpireAdvisor.Ui;

internal sealed partial class MateDock
{
    // Separate canvas child so the host can assemble a team with chat collapsed.
    private PanelContainer _lobby = null!;
    private VBoxContainer _choices = null!;
    private Label _capacity = null!, _lobbyError = null!, _pickTitle = null!;
    private Button _invite = null!;
    private readonly Button[] _lobbySeats = new Button[3];
    private ulong _change;
    private bool _lobbyLocked;
    private int _humans = 1;
    public event Action<ulong, string>? LobbyPickRequested;

    private void BuildLobby(Node layer)
    {
        _lobby = new PanelContainer { Name = "LobbyBots", Visible = false,
            CustomMinimumSize = _t.Size(402, 0), MouseFilter = Control.MouseFilterEnum.Stop };
        _lobby.AddThemeStyleboxOverride("panel", _t.Box(Ink, Rim, 15, 12, 10));
        _lobby.MinimumSizeChanged += _lobby.ResetSize;
        layer.AddChild(_lobby);
        var box = new VBoxContainer();
        box.AddThemeConstantOverride("separation", _t.Px(7));
        _lobby.AddChild(box);
        var top = _t.Row(box);
        _t.Text(top, "队伍", 15, Paper, true);
        _capacity = _t.Text(top, "", 13, Lilac, true, true);
        _invite = _t.ActionButton(top, "LobbyAdd", "＋ 添加 AI 队友", () => PickLobbySeat(0), false, 14);
        _t.Paint(_invite, true, Jade);
        var seats = _t.Row(box);
        for (int i = 0; i < _lobbySeats.Length; i++)
        {
            int index = i;
            _lobbySeats[i] = _t.ActionButton(seats, "LobbySeat" + i, "", () =>
            {
                if (index < _members.Count) PickLobbySeat(_members[index].Id);
            }, true, 12);
        }
        _choices = new VBoxContainer { Name = "LobbyHeroes", Visible = false };
        box.AddChild(_choices);
        _t.Rule(_choices);
        var head = _t.Row(_choices);
        _pickTitle = _t.Text(head, "", 13, Mist, false, true);
        var remove = _t.ActionButton(head, "LobbyRemove", "移除", () =>
        {
            if (!_lobby.Visible || !_choices.Visible || _lobbyLocked || _change == 0) return;
            _choices.Visible = false;
            RemoveRequested?.Invoke(_change);
        }, false, 12);
        _t.Paint(remove, false, Alert);
        _t.ActionButton(head, "LobbyCancel", "取消", () => _choices.Visible = false, false, 12);
        for (int row = 0; row < 2; row++)
        {
            var line = _t.Row(_choices, 5);
            for (int col = 0; col < 3; col++)
            {
                int i = row * 3 + col;
                var btn = _t.ActionButton(line, "LobbyHero" + i, HeroNames[i], () =>
                {
                    if (!_lobby.Visible || !_choices.Visible || _lobbyLocked || (_change == 0 && !_canAdd)) return;
                    _choices.Visible = false;
                    LobbyPickRequested?.Invoke(_change, Heroes[i]);
                }, true);
                btn.CustomMinimumSize = _t.Size(96, 36);
                _t.Paint(btn, true, i == 5 ? Gold : i % 2 == 0 ? Lilac : Jade);
            }
        }
        _lobbyError = _t.Text(box, "", 12, Alert, wrap: true);
        LobbyError("");
        RefreshLobby();
    }

    private void PickLobbySeat(ulong id)
    {
        if (!_lobby.Visible || _lobbyLocked || (id == 0 && !_canAdd)) return;
        LobbyError("");
        _choices.Visible = !_choices.Visible || _change != id;
        _change = id;
        _pickTitle.Text = id == 0 ? "选职业即加入，默认不发言" : "选择新职业";
        ((Button)_choices.FindChild("LobbyRemove", true, false)).Visible = id != 0;
    }

    public void LobbyError(string text)
    {
        _lobbyError.Text = text;
        _lobbyError.Visible = text.Length > 0;
    }

    public void SetLobby(bool hostLobby, bool locked = false)
    {
        if (_lobby.Visible == hostLobby && locked == _lobbyLocked) return;
        _lobby.Visible = hostLobby;
        _lobbyLocked = locked;
        InviteState();
        if(_page==Page.Squad)ExplainSeat();
        _choices.Visible = false;
        LobbyError("");
        RefreshLobby();
    }

    private void RefreshLobby()
    {
        _capacity.Text = $"{_humans + _members.Count} / 4";
        _invite.Disabled = _lobbyLocked || !_canAdd;
        _invite.Text = _lobbyLocked ? "已准备" : _canAdd ? "＋ 添加 AI 队友" : "队伍已满";
        if (_lobbyLocked || (_change == 0 ? !_canAdd : !_members.Exists(x => x.Id == _change)))
            _choices.Visible = false;
        for (int i = 0; i < _lobbySeats.Length; i++)
        {
            var b = _lobbySeats[i];
            b.Visible = i < _members.Count;
            if (!b.Visible) continue;
            b.Disabled = _lobbyLocked;
            var seat = _members[i];
            int h = Array.IndexOf(Heroes, seat.Hero);
            b.Text = _members.Count==1?SeatName(seat):
                seat.Card.Length>0?ShortName(seat.Name):h < 0 ? seat.Name : HeroNames[h];
            b.TextOverrunBehavior=TextServer.OverrunBehavior.TrimEllipsis;
            b.TooltipText = SeatName(seat) + " · 换职业或移除";
        }
    }

    private void PlaceLobby(Vector2 viewport, bool demo)
    {
        if (!_lobby.Visible) return;
        var fit = Math.Min(1f, Math.Min((viewport.X - 20) / Math.Max(1, _lobby.Size.X),
            (viewport.Y - 20) / Math.Max(1, _lobby.Size.Y)));
        _lobby.Scale = Vector2.One * Math.Max(.1f, fit);
        _lobby.Position = new Vector2((viewport.X - _lobby.Size.X * fit) / 2, demo ? 135 : 12).Round();
    }
}
