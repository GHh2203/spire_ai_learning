using System.Collections.Generic;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SpireAdvisor.Decisions;

namespace SpireAdvisor.Ui;

public sealed partial class ChatSidebarPanel
{
    private CombatManager? _snowManager;
    private RunState? _snowRun;
    private Player? _owner;
    private int _lastHp;
    private readonly HashSet<CardModel> _rare=new();
    private double _nextDeckCheck;
    private void SnowWon(CombatRoom room)
    {
        if(_disposed || _snowRun==null || !ReferenceEquals(_snowRun.CurrentRoom,room))return;
        Encounter("Victory");
    }
    private void ObserveSnow(RunState? run,double delta)
    {
        var manager=run==null ? null : CombatManager.Instance;
        if(!ReferenceEquals(manager,_snowManager)){
            if(_snowManager!=null)_snowManager.CombatWon-=SnowWon;
            _snowManager=manager;
            if(manager!=null)manager.CombatWon+=SnowWon;
        }
        Player? local=null;
        if(run!=null && run.Players.Count>0){
            var seat=Scanner.ResolveLocalSeat(run);
            if(seat>=0 && seat<run.Players.Count) local=run.Players[seat];
            if(run.Players.Count>1 && local?.NetId!=MegaCrit.Sts2.Core.Context.LocalContext.NetId)local=null;
        }
        bool changed=!ReferenceEquals(local,_owner)||!ReferenceEquals(run,_snowRun);
        if(changed){
            _owner=local;_snowRun=run;_rare.Clear();_nextDeckCheck=0;
            _nextLine=0;_eventIndex++;_view.ResetSnowEvents();
        }
        if(local==null)return;
        var hp=local.Creature.CurrentHp;
        if(!changed && _lastHp>hp && manager?.IsInProgress==true)
            Encounter(hp<=0||local.Creature.IsDead?"Down":hp*4<=local.Creature.MaxHp?"Low":"Worry");
        else if(!changed&&hp>_lastHp)Encounter("Heal");
        _lastHp=hp;
        _nextDeckCheck-=delta;
        if(_nextDeckCheck>0)return;
        _nextDeckCheck=.25;
        var cards=local.Deck.Cards;
        bool gained=false;
        foreach(CardModel card in cards)
            if(card.Rarity==CardRarity.Rare && _rare.Add(card))gained=true;
        // Remove stale references only after a card leaves the permanent deck.
        if(_rare.Count>0)_rare.RemoveWhere(c=>!System.Linq.Enumerable.Contains(cards,c)||c.Rarity!=CardRarity.Rare);
        if(gained && !changed)Encounter("Rare");
    }
}
