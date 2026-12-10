"""Comprehensive tests for DISCARD_POTION fixes and zero-gated ClassMech (cards/potions/all 5 classes)."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from spire.actor import TorchPolicy
from spire.class_mech import (
    C_DARK,
    C_DOOM,
    C_FOOL_SHOOT,
    C_FOOL_WAH,
    C_FORGE,
    C_FROST,
    C_OSTY_ATK,
    C_SHIV_PAYOFF,
    C_SOVEREIGN_BLADE,
    P_HEAL_REVIVE,
    P_UTILITY_RARE,
    parse_card_mech,
    parse_potion_mech,
)
from spire.class_mech_migration import ADDED, migrate_class_mech_optimizer, migrate_class_mech_weights
from spire.cycle import CycleBan, is_dominated_potion_discard
from spire.distributions import (
    batch_choice_keys,
    choice_uniform_probs,
    choice_uniform_probs_numpy,
    legal_uniform_log_probs,
    sample_choice_keys,
    uniform_cross_entropy,
)
from spire.learner import Learner, PPOConfig, _param_groups
from spire.model import OUTPUT_KEYS, ModelConfig, SpireNet, model_config_dict
from spire.proto import parse_frame
from spire.schema import (
    ActionCol,
    ArrowCol,
    CardCol,
    CreatureCol,
    CreatureKind,
    G,
    HandFlag,
    ItemZone,
    Kind,
    OptionCol,
    OptionKind,
    OrbCol,
    PotionCol,
    PotionFlag,
    PowerCol,
    RelicCol,
    SeatCol,
    Table,
    VarCol,
    Verb,
    Zone,
    reset_flags_for,
)
from spire.synth import FrameBuilder, FrameGen
from spire.tokenize import Ent, Sample, Tokenizer, TokenizerConfig
from spire.vocab import Catalog, Vocab

TINY = ModelConfig(d_model=32, n_layers=1, n_heads=4, d_ff=64, d_id=16, d_cond=16, d_static=32)


# --------------------------------------------------------------------------- 1. DISCARD_POTION uniform-KL & exploration exclusion


def _rest_with_potions_sample(tok: Tokenizer) -> Sample:
    """REST screen: HEAL, SMITH, plus 3 DISCARD_POTION slots."""
    raw = np.zeros((10, tok.width), np.int16)
    rel = np.full((10, 3), -1, np.int16)
    vslot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)
    raw[5:7, vslot] = int(Verb.CHOOSE_OPTION)
    raw[7:10, vslot] = int(Verb.DISCARD_POTION)
    rel[5:, 0] = [0, 1, 2, 3, 4]
    rel[5:, 2] = [0, 0, 0, 0, 0]
    types = np.full(10, int(Ent.ACTION), np.int8)
    types[:5] = int(Ent.SEAT)
    return Sample(types, raw, rel, np.empty((0, 3), np.int16), np.zeros(6, np.int16), (5, 0, 0, 5))


def test_exclude_discard_potion_uniform_matches_actor_and_learner(vocab: Vocab) -> None:
    tok = Tokenizer(vocab)
    sample = _rest_with_potions_sample(tok)
    batch = tok.collate([sample])
    vslot = tok.layout.slot(Ent.ACTION, ActionCol.VERB)

    # Off: all 5 choices get 0.2 each
    k_off = batch_choice_keys(batch, vslot, exclude_discard_potion=False)
    ref_off = choice_uniform_probs(batch["act_mask"], k_off)
    torch.testing.assert_close(ref_off[0, :5], torch.full((5,), 0.2))

    # On: HEAL & SMITH get 0.5 each; all 3 DISCARD_POTION slots get 0.0
    k_on = batch_choice_keys(batch, vslot, exclude_discard_potion=True)
    ref_on = choice_uniform_probs(batch["act_mask"], k_on)
    torch.testing.assert_close(ref_on[0, :5], torch.tensor([0.5, 0.5, 0.0, 0.0, 0.0]))

    # Host NumPy matches device PyTorch exactly
    hk_on = sample_choice_keys([sample], vslot, batch["act_mask"].shape[1], exclude_discard_potion=True)
    href_on = choice_uniform_probs_numpy(batch["act_mask"].numpy(), hk_on)
    np.testing.assert_allclose(ref_on.numpy(), href_on, atol=1e-7)

    # Log-probs & gradients stay exact & finite even when reference == 0 at legal DISCARD_POTION
    z = torch.tensor([[1.0, 0.5, -2.0, -2.5, -3.0]], requires_grad=True)
    eps = torch.tensor([0.2])
    ref5 = ref_on[:, :5]
    logp = legal_uniform_log_probs(z, eps, ref5)
    probs = logp.exp()
    torch.testing.assert_close(probs.sum(-1), torch.tensor([1.0]), atol=1e-6, rtol=0)
    base_p = z.detach().softmax(-1)
    torch.testing.assert_close(probs, 0.8 * base_p + 0.2 * ref5, atol=1e-6, rtol=1e-5)

    # Gradients through both legal_uniform_log_probs and uniform_cross_entropy are finite & exact
    g_lp, = torch.autograd.grad(logp[0, 2], z, retain_graph=True)
    assert torch.isfinite(g_lp).all()
    g_ce, = torch.autograd.grad(uniform_cross_entropy(z, ref5).sum(), z)
    assert torch.isfinite(g_ce).all()
    torch.testing.assert_close(g_ce, base_p - ref5, atol=1e-6, rtol=1e-5)
    # Gradient on DISCARD_POTION logits is >= 0 (never pulls policy toward discarding)
    assert (g_ce[0, 2:] >= 0).all()

    # Actor _sample matches PyTorch legal_uniform_log_probs with zero warnings
    policy = TorchPolicy(SpireNet(tok.layout, TINY), tok, seed=7, use_graphs=False,
                         exclude_discard_potion_uniform=True)
    a, lp_actor, _ = policy._sample(z.detach().numpy(), eps.numpy(), hk_on[:, :5])
    np.testing.assert_allclose(lp_actor[0], logp.detach().numpy()[0, a[0]], atol=1e-6)

    # Edge case: if ONLY DISCARD_POTION actions are legal, gracefully falls back to uniform over them
    only_disc_legal = torch.tensor([[False, False, True, True, False]])
    ref_fb = choice_uniform_probs(only_disc_legal, k_on[:, :5])
    torch.testing.assert_close(ref_fb, torch.tensor([[0.0, 0.0, 0.5, 0.5, 0.0]]))


# --------------------------------------------------------------------------- 2. Dominated DISCARD_POTION masking in CycleBan


def _make_potion_frame(kind: Kind, slots: int, owned: int, *, offer_potion: bool = False, in_combat: bool = False,
                       relic_ids: tuple[int, ...] = (), include_use_potion: bool = False) -> bytes:
    b = FrameBuilder()
    b.glob[G.KIND] = int(kind)
    b.glob[G.N_SEATS] = 1
    b.glob[G.ACTING_SEAT] = 0
    b.glob[G.IN_COMBAT] = 1 if in_combat else 0
    srow = b.new_rows(int(Table.SEATS), 1)[0]
    srow[SeatCol.SEAT] = 0
    srow[SeatCol.POTION_SLOTS] = slots
    srow[SeatCol.ALIVE] = 1
    srow[SeatCol.PRIVATE_VISIBLE] = 1
    srow[SeatCol.HP] = 50
    srow[SeatCol.MAX_HP] = 70
    b.extend(Table.SEATS, [srow])

    if relic_ids:
        rels = []
        for idx, rid in enumerate(relic_ids):
            r = b.new_rows(int(Table.RELICS), 1)[0]
            r[RelicCol.SEAT] = 0
            r[RelicCol.ZONE] = int(ItemZone.OWNED)
            r[RelicCol.POS] = idx
            r[RelicCol.RELIC_ID] = rid
            rels.append(r)
        b.extend(Table.RELICS, rels)

    pots = []
    for i in range(owned):
        p = b.new_rows(int(Table.POTIONS), 1)[0]
        p[PotionCol.SEAT] = 0
        p[PotionCol.ZONE] = int(ItemZone.OWNED)
        p[PotionCol.SLOT] = i
        p[PotionCol.POTION_ID] = 2 + i
        p[PotionCol.FLAGS] = int(PotionFlag.DISCARDABLE | (PotionFlag.USABLE if include_use_potion else 0))
        pots.append(p)
    if offer_potion:
        p = b.new_rows(int(Table.POTIONS), 1)[0]
        p[PotionCol.SEAT] = -1
        p[PotionCol.ZONE] = int(ItemZone.OFFER)
        p[PotionCol.SLOT] = -1
        p[PotionCol.POTION_ID] = 5
        pots.append(p)
    if pots:
        b.extend(Table.POTIONS, pots)

    acts = []
    # 1 primary non-discard action
    a0 = b.new_rows(int(Table.ACTIONS), 1)[0]
    a0[ActionCol.VERB] = int(Verb.END_TURN if in_combat else Verb.PROCEED)
    a0[ActionCol.SEAT] = 0
    a0[ActionCol.SRC_TABLE] = -1
    a0[ActionCol.SRC_ROW] = -1
    a0[ActionCol.TGT_ROW] = -1
    acts.append(a0)
    if include_use_potion and owned > 0:
        au = b.new_rows(int(Table.ACTIONS), 1)[0]
        au[ActionCol.VERB] = int(Verb.USE_POTION)
        au[ActionCol.SEAT] = 0
        au[ActionCol.SRC_TABLE] = int(Table.POTIONS)
        au[ActionCol.SRC_ROW] = 0
        au[ActionCol.TGT_ROW] = -1
        acts.append(au)
    for i in range(owned):
        ad = b.new_rows(int(Table.ACTIONS), 1)[0]
        ad[ActionCol.VERB] = int(Verb.DISCARD_POTION)
        ad[ActionCol.SEAT] = 0
        ad[ActionCol.SRC_TABLE] = int(Table.POTIONS)
        ad[ActionCol.SRC_ROW] = i
        ad[ActionCol.TGT_ROW] = -1
        acts.append(ad)
    b.extend(Table.ACTIONS, acts)
    return b.build()


def test_cycle_ban_masks_only_dominated_potion_discards(vocab: Vocab) -> None:
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, mask_dominated_potion_discard=True))
    net = SpireNet(tok.layout, TINY).eval()

    # REST with full slots -> dominated (REST cannot yield a potion)
    f_rest_full = parse_frame(_make_potion_frame(Kind.REST, slots=2, owned=2))
    assert is_dominated_potion_discard(f_rest_full)
    cb = CycleBan(vocab, mask_dominated_potion_discard=True)
    s = tok.encode(f_rest_full)
    cb.observe(f_rest_full, s)
    disc_rows = tuple(int(i) for i in np.flatnonzero(f_rest_full.actions[:, ActionCol.VERB] == Verb.DISCARD_POTION))
    keep_rows = tuple(int(i) for i in np.flatnonzero(f_rest_full.actions[:, ActionCol.VERB] != Verb.DISCARD_POTION))
    assert cb.active_bans == disc_rows and len(disc_rows) == 2 and len(keep_rows) == 1
    with torch.no_grad():
        logits = net(tok.collate([s]))["logits"][0]
    assert all(torch.isfinite(logits[i]) for i in keep_rows)
    assert all(not torch.isfinite(logits[i]) for i in disc_rows)

    # COMBAT with empty slot -> dominated (owned 1 < slots 2)
    f_cbt_open = parse_frame(_make_potion_frame(Kind.COMBAT, slots=2, owned=1, in_combat=True))
    assert is_dominated_potion_discard(f_cbt_open)
    cb2 = CycleBan(vocab, mask_dominated_potion_discard=True)
    s2 = tok.encode(f_cbt_open)
    cb2.observe(f_cbt_open, s2)
    disc_cbt = tuple(int(i) for i in np.flatnonzero(f_cbt_open.actions[:, ActionCol.VERB] == Verb.DISCARD_POTION))
    assert cb2.active_bans == disc_cbt and len(disc_cbt) == 1

    # COMBAT with full slots -> ALLOWED (Alchemize / Entropic Brew)
    f_cbt_full = parse_frame(_make_potion_frame(Kind.COMBAT, slots=2, owned=2, in_combat=True))
    assert not is_dominated_potion_discard(f_cbt_full)
    cb3 = CycleBan(vocab, mask_dominated_potion_discard=True)
    s3 = tok.encode(f_cbt_full)
    cb3.observe(f_cbt_full, s3)
    assert cb3.active_bans == ()

    # REWARD full slots without potion offer -> dominated; WITH potion offer -> ALLOWED
    assert is_dominated_potion_discard(parse_frame(_make_potion_frame(Kind.REWARD, slots=2, owned=2, offer_potion=False)))
    assert not is_dominated_potion_discard(parse_frame(_make_potion_frame(Kind.REWARD, slots=2, owned=2, offer_potion=True)))

    # EVENT open slot -> dominated; EVENT full slots -> ALLOWED
    assert is_dominated_potion_discard(parse_frame(_make_potion_frame(Kind.EVENT, slots=3, owned=2)))
    assert not is_dominated_potion_discard(parse_frame(_make_potion_frame(Kind.EVENT, slots=3, owned=3)))

    # FOUL_POTION thrown at Merchant in SHOP is Verb.USE_POTION -> NEVER masked even when DISCARD_POTION is masked!
    f_shop_foul = parse_frame(_make_potion_frame(Kind.SHOP, slots=2, owned=1, offer_potion=False, include_use_potion=True))
    cb_shop = CycleBan(vocab, mask_dominated_potion_discard=True)
    s_shop = tok.encode(f_shop_foul)
    cb_shop.observe(f_shop_foul, s_shop)
    use_rows = tuple(int(i) for i in np.flatnonzero(f_shop_foul.actions[:, ActionCol.VERB] == Verb.USE_POTION))
    disc_shop_rows = tuple(int(i) for i in np.flatnonzero(f_shop_foul.actions[:, ActionCol.VERB] == Verb.DISCARD_POTION))
    assert cb_shop.active_bans == disc_shop_rows and all(u not in cb_shop.active_bans for u in use_rows)

    # Exempt relics: BELT_BUCKLE / DELICATE_FROND / PETRIFIED_TOAD always exempt; TINY_MAILBOX exempt at REST
    f_rest_belt = parse_frame(_make_potion_frame(Kind.REST, slots=3, owned=1, relic_ids=(42,)))
    assert not is_dominated_potion_discard(f_rest_belt, exempt_always=frozenset({42}))
    assert not is_dominated_potion_discard(f_rest_belt, exempt_rest=frozenset({42}))
    f_map_mailbox = parse_frame(_make_potion_frame(Kind.MAP, slots=3, owned=1, relic_ids=(42,)))
    assert is_dominated_potion_discard(f_map_mailbox, exempt_rest=frozenset({42}))

    # CycleBan.fork preserves mask_dominated_potion_discard
    cb3.record(f_cbt_full, 0)
    forked = cb3.fork()
    assert forked.mask_dominated_potion_discard is True

    # Regression: 6 dominated potions must NEVER evict a true cycle-loop ban out of CYCLE_BAN_SLOTS
    # or push len(banned) == n_actions (triggering all_banned and breaking loop protection).
    f_rew6 = parse_frame(_make_potion_frame(Kind.REWARD, slots=6, owned=6, offer_potion=False))
    cb_loop = CycleBan(vocab, mask_dominated_potion_discard=True)
    non_disc = int(np.flatnonzero(f_rew6.actions[:, ActionCol.VERB] != Verb.DISCARD_POTION)[0])
    s_a = tok.encode(f_rew6)
    cb_loop.observe(f_rew6, s_a)
    cb_loop.record(f_rew6, non_disc)
    # Return to the exact same state -> closes a cycle on non_disc!
    s_b = tok.encode(f_rew6)
    st_b = cb_loop.observe(f_rew6, s_b)
    assert non_disc in cb_loop.active_bans, "cycle-loop ban was evicted by potion bans!"
    assert not st_b.all_banned and len(cb_loop.active_bans) == 6  # 1 cycle ban + 5 potion bans (<= n_actions-1)


# --------------------------------------------------------------------------- 3. Zero-gated ClassMech & lossless migration


def test_parse_card_and_potion_mech_semantics() -> None:
    kt = parse_card_mech("KNIFE_TRAP", {"vars": {"CalculatedShivs": {"base": 0}}, "text": "Play every Shiv in your Exhaust Pile."})
    assert kt[C_SHIV_PAYOFF] == 1.0

    sb = parse_card_mech("SOVEREIGN_BLADE", {"vars": {"Damage": {"base": 10}, "HitCount": {"base": 1}}, "text": "Deal damage."})
    assert sb[C_SOVEREIGN_BLADE] == 1.0

    osty = parse_card_mech("UNLEASH", {"tags": ["OstyAttack"], "vars": {"OstyDamage": {"base": 6}}, "text": "Osty deals damage."})
    assert osty[C_OSTY_ATK] == 1.0

    doom = parse_card_mech("END_OF_DAYS", {"vars": {"DoomPower": {"base": 29}}, "text": "Apply Doom to ALL enemies."})
    assert doom[C_DOOM] == 1.0

    forge = parse_card_mech("THE_SMITH", {"vars": {"Forge": {"base": 30}}, "star_cost": 4, "text": "Forge 30."})
    assert forge[C_FORGE] == 1.0

    fool_card = parse_card_mech("MELODIC_SHOT", {"tags": ["Shoot", "Wah"], "vars": {"CalculatedHits": {"base": 1}}, "text": "[gold]Shoot[/gold] an arrow."})
    assert fool_card[C_FOOL_SHOOT] == 1.0 and fool_card[C_FOOL_WAH] == 1.0

    frost = parse_card_mech("CHILL", {"vars": {}, "text": "Channel 1 Frost for each enemy."})
    assert frost[C_FROST] == 1.0

    dark = parse_card_mech("DARKNESS", {"vars": {}, "text": "Channel 1 Dark orb."})
    assert dark[C_DARK] == 1.0

    fairy = parse_potion_mech("FAIRY_IN_A_BOTTLE", {"rarity": "Rare", "vars": {}})
    assert fairy[P_HEAL_REVIVE] == 1.0 and fairy[P_UTILITY_RARE] == 1.0

    # Regression: previously 0-bit potions + FOUL_POTION shop gold utility
    for pnm, rec in (
        ("AMBERGRIS", {"rarity": "Uncommon", "vars": {"HealPercent": {"base": 50}}}),
        ("KINGS_COURAGE", {"rarity": "Uncommon", "vars": {"Forge": {"base": 15}}}),
        ("POWDERED_DEMISE", {"rarity": "Uncommon", "vars": {"Demise": {"base": 9}}}),
        ("PRECISION_POTION", {"rarity": "Uncommon", "vars": {"AimPower": {"base": 3}}}),
        ("STABLE_SERUM", {"rarity": "Uncommon", "vars": {"Repeat": {"base": 1}}}),
        ("FOUL_POTION", {"rarity": "Event", "vars": {"Damage": {"base": 12}, "Gold": {"base": 100}}}),
    ):
        pv = parse_potion_mech(pnm, rec)
        assert float(pv.sum()) >= 1.0, f"{pnm} still all-zero!"
    assert parse_potion_mech("AMBERGRIS", {"vars": {"HealPercent": {"base": 50}}})[P_HEAL_REVIVE] == 1.0
    assert parse_potion_mech("FOUL_POTION", {"vars": {"Damage": {"base": 12}, "Gold": {"base": 100}}})[P_UTILITY_RARE] == 1.0


def test_removal_rule_excludes_paels_tooth() -> None:
    from spire.removal import is_removal_prompt
    from spire.schema import CardSelectSub

    b = FrameBuilder()
    b.glob[G.KIND] = int(Kind.CARD_SELECT)
    b.glob[G.KIND_SUB] = int(CardSelectSub.DECK_REMOVAL)
    b.glob[G.IN_COMBAT] = 0
    b.glob[G.N_SEATS] = 1
    b.glob[G.SEL_MAX] = 1
    assert is_removal_prompt(parse_frame(b.build()))
    b.glob[G.SEL_MAX] = 2
    assert is_removal_prompt(parse_frame(b.build()))
    # PaelsTooth removes 5 upgradable cards and returns them UPGRADED -> must NOT be hijacked by RemovalRule!
    b.glob[G.SEL_MAX] = 5
    assert not is_removal_prompt(parse_frame(b.build()))


def test_moe_char_to_expert_no_collision_on_real_vocab() -> None:
    scratch = Path(__file__).resolve().parents[2] / "host" / "vocab"
    if not (scratch / "catalog.json").exists():
        return
    vocab = Vocab.load(scratch / "vocab.json")
    catalog = Catalog.load(scratch / "catalog.json", vocab)
    tok = Tokenizer(vocab)
    cfg = replace(TINY, char_experts=8, char_expert_ff=32)
    net = SpireNet(tok.layout, cfg, catalog)
    real_chars = ("DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT")
    mapped = [int(net._char_to_expert[vocab.id("character", c)].item()) for c in real_chars]
    assert len(set(mapped)) == len(real_chars), f"character experts collided: {dict(zip(real_chars, mapped))}"
    assert all(0 <= m < 8 for m in mapped)


def test_class_mech_zero_diff_migration_and_gradients(vocab: Vocab, catalog: Catalog, gen: FrameGen) -> None:
    tok = Tokenizer(vocab, TokenizerConfig(public_history=True, cycle_ban=True, forecast=True, calc=True))
    cfg_old = replace(TINY, seat_symmetry=True)
    cfg_new = replace(TINY, seat_symmetry=True, class_mech=True)
    assert "class_mech" not in model_config_dict(cfg_old)
    assert model_config_dict(cfg_new)["class_mech"] is True

    torch.manual_seed(0)
    old = SpireNet(tok.layout, cfg_old, catalog).eval()
    new = SpireNet(tok.layout, cfg_new, catalog).eval()
    new.load_state_dict(migrate_class_mech_weights(old.state_dict(), new))

    rng = np.random.default_rng(77)
    samples = []
    for _ in range(12):
        ctx = gen.random_ctx(rng, 1, size="typical")
        ctx.reset_flags = reset_flags_for(True, ctx.reset_flags, calc=True)
        samples.append(tok.encode(parse_frame(gen.frame(rng, int(Kind.COMBAT), ctx, size="typical"))))
    batch = tok.collate(samples)

    # Exact 0.0 forward delta at migration
    with torch.no_grad():
        o1, o2 = old(batch), new(batch)
    for k in OUTPUT_KEYS:
        f = torch.isfinite(o1[k])
        assert torch.equal(f, torch.isfinite(o2[k]))
        assert torch.equal(o1[k][f], o2[k][f]), k

    # Step-1 full-strength finite gradients flow directly into all 6 output projections (no zero-gate saddle!)
    new.train()
    out = new(batch)
    loss = out["logits"][torch.isfinite(out["logits"])].sum() + out["value"].sum()
    loss.backward()
    for name, p in new.named_parameters():
        if name in ADDED:
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
    assert new.class_mech is not None
    for pk in ("var_in", "creature_in", "card_in", "potion_in", "global_in", "global_post"):
        g = getattr(new.class_mech, pk).weight.grad
        assert g is not None and torch.isfinite(g).all() and float(g.abs().max()) > 0.0, pk

    # Optimizer migration preserves old Adam steps & moments and zeroes new ones
    opt_old = torch.optim.AdamW(_param_groups(old, 0.01))
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    opt_old.step()
    opt_new = torch.optim.AdamW(_param_groups(new, 0.01))
    migrated_opt = migrate_class_mech_optimizer(opt_old.state_dict(), new, opt_new)
    opt_new.load_state_dict(migrated_opt)
    names = {id(p): n for n, p in new.named_parameters()}
    for p, st in opt_new.state.items():
        if names[id(p)] in ADDED:
            assert float(st["step"].item()) == 0.0
            assert torch.count_nonzero(st["exp_avg"]) == 0
        else:
            assert float(st["step"].item()) == 1.0
