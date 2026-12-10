# Training notes

[中文](TRAINING.zh-CN.md)

This file describes how the released models were trained: the system, the lineage of each model and
the settings of the final runs. The run configurations themselves are in `py/configs/runs/`.

## System

```
           ┌──────────────── actor process (×16–32) ────────────────┐
 SpireHost │ 50–60 host processes ── frames ──► tokenizer ──► batched│
 (C#)      │      ▲                              GPU inference (EMA)│
           │      └──────────── actions ◄───────────────────────────┘
           └─────────────── segments (256 steps) ──► shared-memory ring
                                                         │
                                         learner (PPO, 1–4 GPUs) ──► weights ──► actors
                                                         ▲
                       ExIt teacher workers (search) ──► label shards
```

- **Host.** One SpireHost process plays one game at a time and answers RESET / STEP requests over stdio
  with binary frames. `actor.reset_flags = 795` selects what a frame contains: `AUTO_SINGLE` (decisions
  with one legal action are taken automatically), `MAP_IN_COMBAT`, `UPGRADE_PREVIEWS`,
  `TARGET_PREVIEWS`, `FORECAST` and `CALC`. The lines with the observation options of 2026-11-28 (below)
  use `6939` = 795 + `KNOWN_DRAW_POSITIONS` (2048) + `STRUCTURED_REFS` (4096). The `HIDDEN`
  flag (draw order) exists only for experiments with a privileged critic and is refused unless the host is
  started with `--training-hidden`; no released model used it.
- **Actors.** Each actor process owns 50–60 hosts, tokenizes their frames and runs CUDA-graphed bf16
  inference on the EMA weights in batches. Exploration is mixed into the behaviour policy at strategic
  decision kinds (`ppo.exploration_by_kind`: kind 1 map, 5 card reward, 6 event, 7 shop, 8 rest) and
  the learner corrects for it exactly. In fights the behaviour policy samples at
  `ppo.combat_temperature`; the temperature is stored per step and the learner uses the stored value.
- **Learner.** PPO, one epoch over each 77,824-sample iteration, minibatch 8,192, bf16 autocast,
  `torch.compile` and CUDA graphs. `learner.replica_device` adds data-parallel replicas (one for the 4M
  lines and the v2.0 19M lines, three for the v1.1 FOOL 19M line). Samples older than `max_staleness`
  updates are dropped. Decisions where the policy is already confident (`p > confident_tau`) are
  subsampled to `confident_keep`, except for the strategic kinds in `confident_exempt_kinds`.
- **Throughput.** On 4× RTX 5090 (2 learner + 2 actor GPUs, ~180 cores): 55–70 k samples/s for the 4M
  network, ~32 k samples/s for the 19M network. 4 learner + 4 actor GPUs gave ~1.7× for 19M.

## Objective

- Reward per episode: +0.01 per floor, +0.02 per elite, +0.1 per boss, +1 for a win, −0.1 for a death,
  plus an HP term (`hp_coef` 0.1). Discount 0.9998 per decision for the reward, γ = 1 in GAE. With
  `ppo.shaping_fade_updates` the floor / elite / boss terms are scaled down linearly to
  `ppo.shaping_end_scale` (0.25 in the v2.0 19M lines).
- GAE with λ = 0.99, computed separately for combat and out-of-combat decisions (`gae.macro_micro`) and
  stitched across segment boundaries.
- Value head: a scalar in the v1.1 lines. With `model.value_bins = 51` the value is a distribution over 51
  bins on [−0.5, 2.5] trained on Gaussian-smoothed targets (`value_sigma` 0.05, HL-Gauss);
  `spire/hlgauss_migration.py` converts a scalar-head checkpoint.
- Auxiliary heads on the shared trunk: win probability (`aux_win`), floors reached and HP lost
  (`aux_floors`, `aux_hp`).
- Entropy bonus with larger coefficients at the strategic kinds (`ent_coef_by_kind`), a KL-driven
  learning-rate brake (`kl_lr_target`) and a hard KL stop (`target_kl`).

## Techniques used by the released lines

- **Ascension curriculum** (`py/scripts/solo_curriculum.py`): every 20 minutes the highest ascension
  with at least 200 recent games and a sampled win rate of at least 15 % becomes a\*; the next games are
  drawn 30 % at a\*+1, 20 % at a\*+2, 20 % at a\*, 10 % at a\*−1, 10 % at A10 and 10 % below. The final
  A10 lines train on A10 only.
- **Kickstart distillation** (`ppo.kickstart`, `spire/kickstart.py`): a trained 4M teacher is distilled
  into a freshly initialised 19M student, first with the student imitating the teacher's policy and value
  while the teacher acts (phase 0), then with the student acting and the teacher term faded out
  (phase 1). This took the SILENT 19M network to the 4M teacher's level in about 0.2 B samples. With
  `fade_updates` the teacher term stays constant until the file `runs/<run>/KICK_RELEASE` appears and
  then fades linearly over that many updates; `smooth` mixes a share of the uniform distribution into the
  teacher's policy at the listed decision kinds.
- **ExIt** (`spire/exit_teacher.py`, `spire/exit_buffer.py`): teacher workers play their own games, fork
  the game at chosen decisions and evaluate each candidate action over many worlds in which hidden
  information (draw-pile order, future room/event/reward RNG and grab bags) is re-sampled and never read,
  while already-public/generated contents of the current room remain fixed (out-of-combat search refuses
  screens with unrevealed pre-rolled contents such as events, treasures, reward screens, crystals, and
  card rewards when another unopened card reward exists in the same room). Where the best candidate beats
  the network's choice by a margin, the candidates and their search scores are written to a label bank.
  The learner adds a cross-entropy term toward a Boltzmann target over those candidates
  (`ppo.exit_coef`, `exit_soft_beta`), weighted by recency and capped once the policy agrees. On paired
  seeds, combat search beat the raw FOOL network by 2.6 points and the SILENT network by about 0;
  out-of-combat search gave no measurable gain and was switched off.
- **Mechanism encoders** (`model.relic_mech`, `model.class_mech`, `model.tactical_mech`;
  `spire/relic_mech.py`, `spire/class_mech.py`, `spire/tactical_mech.py`): additional inputs computed
  from tables the frame already has - exact small-integer buckets for counters and card variables, relic
  trigger thresholds, per-class state (orbs, Osty and Doom, arrows and melodies, stars, shivs), power and
  event-option tags, the full-hit forecast damage and a 16-step path computation over the act map. Their
  tags are parsed from `catalog.json` and from the English localisation table
  (`host/game/fair-localization-eng.json`, or the file named by `SPIREHOST_LOCALIZATION`) when the model
  is built, so a model with these switches needs the same two files at inference. Every module enters
  through zero-initialised weights; `spire/relic_mech_migration.py`, `class_mech_migration.py` and
  `tactical_mech_migration.py` add one to an existing checkpoint without changing its outputs.
- **Observation options of 2026-11-28.** Three switches, off by default so that older checkpoints see
  what they were trained on:
  - `tokenizer.known_draw_positions` (reset flag 2048): draw-pile cards whose top or bottom position is
    public knowledge are sent as single cards with their position; all other draw-pile cards stay merged
    without order.
  - `tokenizer.structured_obs` + `model.structured_obs` (reset flag 4096, frame table 20,
    `spire/structured_obs.py`): references between entities that the frame did not express before - the
    card type of a card-reward option, the character of an option or relic, the card a power or relic
    holds - plus the binding of a multi-target card's per-enemy preview values to their targets and the
    grouping of forecast rows by enemy, step and candidate move. `spire/structured_obs_migration.py`
    adds the module to a checkpoint with unchanged outputs.
  - `tokenizer.mask_reward_relic_before_card` (reward-order mask): on a reward screen that offers one of
    the relics that act on cards as they are added (`REWARD_RELIC_BEFORE_CARD_NAMES` in
    `spire/cycle.py`), the card reward is masked until that relic has been taken.
  `tokenizer.mask_dominated_potion_discard` masks discarding a potion where another action is available
  and discarding has no use.
- **Plans** (`ppo.plans`, `spire/plans.py`): a plan file (`py/configs/*_plans_*.json`, `*_ban_*.json`)
  names card groups of a character through the mechanic groups found in `catalog.json`
  (`spire/mechanics.py`) plus explicit includes and excludes. An episode starts plan-free with
  probability `p_free` and under a drawn plan otherwise; `p_pivot` and the floor range
  `[pivot_floor_min, pivot_floor_max]` set how often and where an episode changes plan. A plan of mode
  `ban` masks taking its cards at card rewards and in the shop; the network reads the plan id through
  `model.plan_slots` (trained at `plan_lr_mult` times the learning rate). During training, row `0`
  (`plan_id == 0`, the free/unconditioned plan) of all three plan embedding tables (`plan_cond_emb`,
  `plan_global_emb`, `plan_post_emb`) is detached (`plan_is_free`) so it receives zero gradient and
  remains anchored at its initialised baseline while non-free plan rows (`1..plan_slots`) train as
  offsets from free play; inference outputs are unchanged. The FOOL line `S44f` starts
  28 % of its episodes under a plan that bans the melody cards
  (`py/configs/fool_ban_melody_v01140.json`).
- **Random card bans** (`random_ban`, `spire/random_ban.py`): in a share `p_episode` of the episodes a
  uniformly random `ban_frac` of the character's draftable cards is masked at card rewards and in the
  shop for the whole episode; with `model.random_ban_input` the network is given the banned set. The
  REGENT line `S47` uses `p_episode` 0.2 and `ban_frac` 0.3.
- **Hard-case replay** (`hard_case`, `spire/hard_case.py`): a share `p_hard` of the episodes is not a
  fresh seed but a replay - the seed of a recently lost training game (`seed_replay`), a mid-run
  snapshot of a recently lost game taken at a safe out-of-combat decision and continued with hidden
  information (draw-pile order, future room/event/reward RNG and grab bags) re-sampled while
  already-public/generated contents of the current room remain fixed (`midrun_fork`, needs a `--search`
  host; screens with unrevealed pre-rolled contents such as events, treasures, reward screens, crystals,
  and card rewards when another unopened card reward exists in the same room are refused), or a snapshot
  of a won game whose deck and
  relics are rare among recent games (`rare_fork_prob`). Panel seeds are never replayed, and the win rate
  of fresh-seed games is tracked separately from the replays. Used by `S35v3` and `S44f`.
- **The Dread switch.** A host started with `--dread` (`py/configs/hosts/linux_dread.toml`) plays every
  episode as a Dread run (the game's Dread mode, ascension 10). The line `S54` trains on such hosts; the
  panels `eval/panels/*-a10-dread1000.json` are for evaluation on such hosts.

## Recipe of the v2.0 lines

1. **4M line.** PPO at A10 on the 4M network at a constant learning rate (`S47`: 1.4e-4,
   `kl_lr_target` 0.01). It runs until its gain over nine hours, taken between means of three consecutive
   panel readings, drops below one point.
2. **Distillation into the 19M network.** The 4M network is the kickstart teacher of the 19M network, with
   the student acting (`phase` 1, `pi_coef` 1.0, `v_coef` 0.5, teacher policy smoothed at events with
   `smooth = [[6, 0.05]]`) and two learner cards (`learner.device` and `learner.replica_device`). The
   teacher term keeps its full weight until the release file is written and then fades over 1,200 updates
   (`fade_updates`).
3. **19M line.** PPO continues at a constant learning rate of 3e-5 with the KL brake (`kl_lr_target`
   0.004, `target_kl` 0.03).

## Lineage of the released models

All lines descend from one network trained from scratch with PPO on all six characters at A0 (one to four
seats), then specialised per character with the ascension curriculum.

Models of v1.1 (game v0.113.1):

| Release | Line | Path |
|---|---|---|
| `silent-19m` (v58071) | SILENT | 4M curriculum line → `S25` 4M PPO at A10 (14.5 B samples; 810 / 1,000 = 81.0 % on a separate sealed panel) → `S34` kickstart into 19M → `S35` PPO + ExIt (4.53 B samples on the 19M network) |
| `fool-19m` (v40096) | FOOL | `S31` 4M (15.3 B samples) → `S37` kickstart into 19M → `S38` PPO + ExIt with a 4-GPU learner (3.13 B samples on the 19M network) |
| `defect-4m` (v250992) | DEFECT | 4M curriculum line → `S39` PPO at A10 (17.9 B samples in total) |
| `ironclad-4m` (v216143) | IRONCLAD | 4M curriculum line → `S36` PPO + ExIt at A10 (15.2 B samples in total) |

Models of v2.0 (game v0.114.0):

| Release | Line | Path |
|---|---|---|
| `silent-19m` (v126177) | SILENT | the v1.1 19M line continued on v0.114.0 with the distributional value head and the mechanism encoders (`S35v3`): PPO + ExIt; 9.83 B samples on the 19M network |
| `defect-19m` (v9025) | DEFECT | 4M line continued on v0.114.0, its last 2,700 updates with hard-case replay (teacher: 873 / 1,000 on the dev panel) → kickstart into 19M and PPO (`S48`); 0.70 B samples on the 19M network |
| `ironclad-4m` (v295149) | IRONCLAD | the v1.1 4M line continued on v0.114.0 with PPO at A10 (`S36v2`); 21.39 B samples in total |
| `fool-19m` (v132911) | FOOL | the v1.1 19M line continued through the v0.114.0 rework with the value head and the mechanism encoders, PPO with the ban-melody plan (`S44f`); 10.36 B samples on the 19M network |

The teacher's reading is a single 1,000-game reading on the dev panel taken during training.

Each released file is a checkpoint taken part-way along its line, and all of them were taken before the lines
switched to the observation options of 2026-11-28 (they use `reset_flags` 795). The run configurations below are
the latest ones of the lines. The settings in force at a checkpoint are stored in the file itself: `config` holds
the PPO settings, `extra` the model and tokenizer configuration.

Lines of v2.0 (game v0.114.0), by run configuration:

| Configuration | Character | What the line is |
|---|---|---|
| `S36v2-ironclad-4m-v01140` | IRONCLAD | 4M network, PPO at A10 (settings as `S47` without card bans, `reset_flags` 795) |
| `S47-regent-4m-v01140` | REGENT | 4M network, PPO at A10 with random card bans; observation options of 2026-11-28 |
| `S48-defect-19m-kick-v01140` | DEFECT | 19M network of the recipe above (steps 2 and 3); mechanism encoders, observation options of 2026-11-28 |
| `S49-ironclad-19m-kick-v01140` | IRONCLAD | as `S48` |
| `S50-necro-19m-kick-v01140` | NECROBINDER | as `S48` |
| `S35v3-silent-hlgauss-wide-mech-v01140` | SILENT | 19M network with the distributional value head and the mechanism encoders; PPO + ExIt + hard-case replay |
| `S44f-fool-banmelody` | FOOL | 19M network with mechanism encoders and the observation options of 2026-11-28; PPO with the ban-melody plan and hard-case replay |
| `S54-silent-19m-dread-v01140` | SILENT (Dread) | 19M network trained on `--dread` hosts |

## Final settings

| | S35 silent-19m | S38 fool-19m | S39 defect-4m | S36 ironclad-4m | S25 silent-4m |
|---|---|---|---|---|---|
| model | 19m | 19m | 4m | 4m | 4m |
| learning rate | 2.2e-5 | 2.2e-5 | 1.4e-4 | 9e-5 | 7.5e-5 |
| minibatch | 8,192 | 8,192 | 8,192 | 8,192 | 4,096 |
| entropy (base / strategic kinds) | 0.0035 / 0.02 | 0.0035 / 0.02 | 0.006 / 0.03 | 0.004 / 0.015 | 0.01 / 0.03 |
| EMA decay | 0.997 | 0.997 | 0.998 | 0.998 | 0.998 |
| weight decay | 1e-4 | 1e-4 | 0 | 0 | 0 |
| aux win weight | 0.25 | 0.25 | 0.1 | 0.1 | 0.1 |
| ExIt coefficient | 0.05 | 0.04 | – | 0.08 | – |
| actors × hosts | 16 × 60 | 32 × 50 | 24 × 60 | 24 × 60 | 25 × 60 |
| learner GPUs | 2 | 4 | 2 | 2 | 2 |
| host launch spec | linux_lowmem | linux_lowmem | linux | linux | linux |

The v2.0 lines (all: minibatch 8,192, `target_kl` 0.03, 2 learner GPUs, 60 hosts per actor):

| | S47 regent-4m | S48 defect-19m | S49 ironclad-19m | S50 necro-19m | S35v3 silent-19m | S44f fool-19m | S54 silent-19m dread |
|---|---|---|---|---|---|---|---|
| model | 4m | 19m | 19m | 19m | 19m | 19m | 19m |
| learning rate | 1.4e-4 | 3e-5 | 3e-5 | 3e-5 | 1.5e-5 ¹ | 4e-5 ¹ | 3e-5 |
| `kl_lr_target` | 0.01 | 0.004 | 0.004 | 0.004 | 0.004 | 0.006 | 0.004 |
| entropy (base / strategic kinds) | 0.006 / 0.03 | 0.0028 / 0.03 | 0.0028 / 0.03 | 0.0028 / 0.03 | 0.0022 / 0.03 | 0.0028 / 0.035 | 0.0022 / 0.03 |
| EMA decay | 0.998 | 0.9985 | 0.9985 | 0.9985 | 0.9985 | 0.9985 | 0.9985 |
| weight decay | 0 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| aux win weight | 0.1 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| combat temperature | 1.0 | 0.85 | 0.85 | 0.85 | 0.8 | 0.85 | 0.85 |
| value head | scalar | 51 bins | 51 bins | 51 bins | 51 bins | 51 bins | 51 bins |
| mechanism encoders | – | yes | yes | yes | yes | yes | yes |
| `reset_flags` | 6939 | 6939 | 6939 | 6939 | 795 | 6939 | 6939 |
| ExIt coefficient | – | – | – | – | 0.035 | – | – |
| plans / bans | random ban 0.2 × 0.3 | – | – | – | – | ban-melody plan, `p_free` 0.72 | – |
| hard-case replay | – | – | – | – | `p_hard` 0.5 | `p_hard` 0.5 | – |
| actors | 24 | 16 | 10 | 12 | 16 | 22 | 18 |
| host launch spec | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_dread |

¹ Written in the configuration as `lr` × `min_lr_frac` with a 200-update linear ramp
(`lr_schedule = "linear"`, `warmup_updates`, `total_updates`): the learning rate was changed during the run.

A run configuration records the kickstart coefficients but not the teacher: `ppo.kickstart.teacher` is the
path of the teacher checkpoint and is empty in the published files.

## Evaluation practice

- Report greedy play of the EMA weights on a fixed seed panel with the Wilson interval. 300 games carry a
  standard error of about 2.3 points and 1,000 games about 1.3 points; differences smaller than that are
  noise.
- Compare two models or two settings on the same seeds and count the games each one wins that the other
  loses (`games.jsonl` has one line per seed).
- Greedy play is not bit-for-bit repeatable on a GPU: bf16 near-ties flip a few percent of games between
  runs of the same weights. Treat a single reading as one sample.
- Never tune on a panel you report as held out. `eval/panels/` has three 1,000-seed A10 panels per
  character: `*-a10-dev1000.json` was used to monitor training and is reported as such;
  `*-a10-blind1000.json` holds seeds that are in no dev panel; `*-a10-dread1000.json` holds seeds for
  Dread runs and is played on a host started with `--dread`.
