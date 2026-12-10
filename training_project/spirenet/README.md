# SpireNet

[中文](README.zh-CN.md)

SpireNet is a reinforcement-learning agent for *Slay the Spire 2*. It plays Ascension 10, including the
act-3 double boss, from the information a human player can see. The policy is an entity transformer trained
with asynchronous PPO on a headless host that runs the unmodified game code. `v2.1` releases 19M-class EMA
weights for all six characters.

This repository contains the host, the complete training and evaluation code, the configurations of the
training lines and the seed panels used to measure them. Weights are attached to the GitHub
release.

> SpireNet is an independent project. It is not affiliated with or endorsed by Mega Crit. The repository
> contains no game files, game code or game text. Running it requires your own copy of the game.

## Results (`v2.1` on game `v0.114.0`)

Raw network, greedy, EMA weights, no search at play time, standard Ascension 10 (`free` card choice).
All six checkpoints are 19M-class EMA models slimmed with `py/scripts/slim_checkpoint.py`; checksums are in
`models/SHA256SUMS` and full metadata in `models/manifest.json`.

| Character | Checkpoint | Parameters | Version | Evaluation panel | Win rate |
|---|---|---:|---:|---|---:|
| Ironclad | `IRONCLAD-S49-v41954-ema.pt` | 19.4 M | `v41954` | Dev + Blind (1,752 / 2,000) | **87.60 %** |
| Silent | `SILENT-S35v3-v133333-ema.pt` | 18.5 M | `v133333` | Independent retest (8,986 / 10,000) | **89.86 %** |
| Defect | `DEFECT-S48-v31332-ema.pt` | 19.0 M | `v31332` | Dev + Blind (1,808 / 2,000) | **90.40 %** |
| Regent | `REGENT-S58-v8515-ema.pt` | 19.4 M | `v8515` | Dev panel (868 / 1,000) | **86.80 %** |
| Necrobinder | `NECROBINDER-S50-v43692-ema.pt` | 19.4 M | `v43692` | Dev + Blind (1,633 / 2,000) | **81.65 %** |
| Fool | `FOOL-S44f-v186154-ema.pt` | 19.5 M | `v186154` | Dev + Blind (1,452 / 2,000) | **72.60 %** |

- On the same dev + blind protocol, the released Necrobinder checkpoint is **1.75 percentage points** below
  mainline (**83.40 %**, 1,668 / 2,000), and the released Fool checkpoint is **2.40 percentage points** below
  mainline (**75.00 %**, 1,500 / 2,000).
- Each checkpoint declares its observation flags (`795` for Silent, `6939` for Defect, `15131` for Ironclad /
  Regent / Necrobinder / Fool) and architecture flags automatically; nothing has to be set by hand.
- The dev panels were used to monitor training. The seeds of the blind panels are in no dev panel; those
  panels are newer and were read less often. No game from either panel was ever used as training data.
- A 1,000-game reading has a binomial standard error of about 1.0–1.4 points. Greedy play is not bit-for-bit
  repeatable on a GPU (near-ties in bf16, batch composition); compare models on paired seeds and over more
  than one run.
- Dread mode: the host supports `--dread` and the Dread panels of all characters are included; no Dread
  weights are released yet.
- Previous releases: [`v2.0`](https://github.com/YuuLuo/spirenet/releases/tag/v2.0) (game v0.114.0, four
  characters) and [`v1.1`](https://github.com/YuuLuo/spirenet/releases/tag/v1.1) (game v0.113.1, four
  characters).

## What changed in `v2.1`

- **All six characters released (19M-class EMA)**: adds Regent (`86.80 %`) and Necrobinder (`81.65 %`) and
  upgrades Ironclad (`87.60 %`), Defect (`90.40 %`), Fool (`72.60 %`), and Silent (`89.86 %` on 10,000 games).
- **PublicInputsV2 (`reset_flags` bit 13 / `15131`)**: adds six public observation trailer tables (Tables
  21–26: card metadata, extra card rows, power metadata, foe extra state, map node info, parent menu context)
  with strict read-only leak tests (`obs --selftest` 21/21 passing) and native C tokenizer v9.
- **Calc2 / Calc3 (`16775963`) & Calc4 (`33553179`) host truth fixes**: refines turn/lethal/block summaries
  (including `SandpitPower` / `TheInsatiable`, `StoneCalendar`, `TheBombPower`, `ScreamingFlagon`,
  `WitheringPresence`, `SteamEruption`, Fool double-block/stretch, Necrobinder/Regent mechanics) and adds
  event relic `STRUCT_REF` roles 6 & 7 (`EVENT_LOSE_RELIC` / `EVENT_GAIN_RELIC`).
- **Model & rules modules**: adds `fool_mech`, `crystal_mech` (Crystal Sphere minigame), `class_deck_mech`,
  conditional resampler v2, Batch 0/1/2 `CycleBan` rules, and checkpoint `actor_reset_flags` persistence.

## How it works

**Host.** `host/` is SpireHost, a .NET 9 program that loads the game's own `sts2.dll` and drives a run
headless and deterministically. Its Harmony patches replace only the engine around the rules (no
rendering, a virtual clock, an in-memory profile, input injection); none changes game behaviour, and each
one is listed with its purpose in `host/FIDELITY.md`.
For each decision the host sends a compact binary frame of tables (cards, creatures, powers, intents,
relics, potions, map, legal actions, ...). Each training actor runs 60 host processes.

**Information.** The acting policy sees only what the screen shows. Draw-pile order, seeds, RNG state and
unrevealed rooms are never sent. Rule knowledge a player can learn is allowed: the host adds a forecast of
each enemy's next moves computed from the enemy's public move pattern (for random patterns, the set of
possible moves, never the roll) and turn summaries (`FORECAST` / `CALC` tables). Draw-pile positions the
player does know (a card they put on top, for example) are sent; the rest of the order stays hidden. The
host has leak tests that change hidden state piece by piece and check that the observation does not move.

**Model.** Every table row becomes a token: learned id embeddings, small MLPs over static catalog features,
symlog-scaled numbers, and pooling of attached rows (powers onto their owner, edges onto map nodes). A
pre-norm transformer without positional encoding processes the tokens. All layer norms are conditioned on
character, ascension and seat count. A pointer head scores every legal action from its source, target and
global tokens. Value (a distribution over 51 bins), win probability, floors reached and HP are auxiliary
heads on the same trunk. Mechanism encoders parse the effects of relics, cards and powers from the catalog
and localization text into features and are attached with zero initialisation. Presets: `4m` (d 224,
4 layers) and `19m` (d 384, 8 layers).

**Training.** Actors run batched, CUDA-graphed bf16 inference on EMA weights; the learner runs PPO on
one or more GPUs. Features of the training lines:

- dense reward (floor +0.01, elite +0.02, boss +0.1, win +1, death −0.1, HP term), GAE with separate
  λ for combat and out-of-combat decisions;
- exploration mixed into the behaviour policy at strategic decision kinds (map, card reward, shop, rest,
  event), with exact importance accounting in the learner;
- an ascension curriculum (`py/scripts/solo_curriculum.py`) that raises the ascension when the sampled
  win rate at the current one reaches 15 %;
- **small first, then large**: the 4M network trains at a constant learning rate; once its gain over nine
  hours drops below one point, **kickstart distillation** carries it into the 19M network (two learner
  GPUs, the teacher term fades out), which then continues PPO at a constant learning rate;
- **random card bans and ban plans**: in a share of the games some cards, or a whole family of cards, are
  banned, and the network is told which;
- **hard-case replay**: lost seeds are replayed at a fixed share;
- **ExIt**: search workers replay positions with re-sampled hidden information (draw-pile order, future
  room/event/reward RNG and grab bags are re-drawn, never read; already-public/generated contents of the
  current room remain fixed, and out-of-combat search refuses screens with unrevealed pre-rolled contents
  such as events, treasures, reward screens, crystals, and card rewards when another unopened card reward
  exists in the same room) and add policy targets where search beats the network by a margin (used by the
  Silent line).

More detail, including every hyperparameter and the lineage of each released model, is in
[docs/TRAINING.md](docs/TRAINING.md).

## Repository layout

```
host/                 SpireHost (C#, .NET 9): engine driver, observation encoder, protocol, fork server
host/tools/           prepare_game_dir.py, Publicizer
host/vocab/vocab.json the id space of the released models (names only; catalog.json is generated locally)
py/spire/             the Python package: tokenizer, model, actor, learner, PPO, ExIt, evaluation
py/configs/           host launch specs (hosts/), released run configs (runs/), ban plans, removal-ratings.json
py/scripts/           curriculum, checkpoint slimming, benchmarks, migrations
py/tests/             unit and integration tests
eval/panels/          seed panels: dev, blind and Dread, 1,000 seeds each per character
models/               manifest and checksums of the weights
docs/                 training notes
```

## Getting started

### Requirements

- Windows 10/11 x64 or Linux x64 (WSL2 works; build and evaluation were checked from a fresh clone on
  Windows 10 and on Ubuntu 22.04 under WSL2). Training was done on Linux, evaluation works on both. Search
  and ExIt workers need Linux (the fork server uses `fork(2)`).
- .NET 9 SDK.
- Python 3.11+, PyTorch 2.7+ with CUDA, NumPy. An NVIDIA GPU (one is enough for evaluation).
- *Slay the Spire 2* **v0.114.0** (`sts2.dll` SHA256
  `ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d`). The host refuses any other build.
  For game **v0.113.1**, check out tag `v1.1` (`git checkout v1.1`). If your installation is on a different
  version, Steam's depot download can fetch the matching build.

### 1–3. Build the host from your game

`host/README.md` ("Build") describes every step and what it checks. From the repository root:

```
# Windows (PowerShell)
python host\tools\prepare_game_dir.py "<install>"
powershell -ExecutionPolicy Bypass -File host\make-publicized.ps1
dotnet build host\SpireHost\SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
host\out\bin\SpireHost\release\SpireHost.exe --export-vocab host\out\vocab-export --merge host\vocab\vocab.json
copy host\out\vocab-export\catalog.json host\vocab\
dotnet build host\SpireHost\SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false

# Linux
python3 host/tools/prepare_game_dir.py "<install>"
bash host/make-publicized.sh
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
host/out/bin/SpireHost/release/SpireHost --export-vocab host/out/vocab-export --merge host/vocab/vocab.json
cp host/out/vocab-export/catalog.json host/vocab/
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
```

`<install>` is the game directory that contains `SlayTheSpire2.pck` (Steam: Manage → Browse local files).

1. `prepare_game_dir.py` copies the game's managed assemblies and `release_info.json` into `host/game/`
   and assembles the English localization tables from the game's `.pck` into the bundle the host reads.
   It checks the `sts2.dll` and bundle hashes before writing anything.
2. `make-publicized` makes a compile-time reference of `sts2.dll`; it is never loaded at run time.
3. `--export-vocab` writes `catalog.json` (static card, relic and monster data, including card text)
   from your game. It must print vocab hash `0x82D83FD5`, catalog hash `0x94BE17D6` and an empty
   `merge_report`; weights refuse other hashes. The second build copies the catalog next to the executable.

The launch specs in `py/configs/` start the build in `host/out/bin/SpireHost/release/`. A rebuild replaces
those files, so for long training runs make an immutable dist (`make-dist`, see `host/README.md`) and point
the launch spec at it.

### 4. Python environment

```
python -m venv .venv
.venv/bin/pip install -r py/requirements.txt     # Windows: .venv\Scripts\pip install -r py\requirements.txt
python py/native/build.py                         # optional C kernels (gcc on Linux, MSVC on Windows)
```

Install the PyTorch build that matches your CUDA version first if pip would pick a CPU build. All
commands run from `py/` (`python -m spire.<module>`); nothing needs to be installed as a package. The C
kernels only make tokenization faster; without them the NumPy path gives identical results.

### 5. Download the weights

Download the `*-ema.pt` files from the GitHub release into `checkpoints/` and verify them against
`models/SHA256SUMS`. They contain only the EMA weights used for play (`ema`), the model and tokenizer
configuration (`extra`), the training counters and the PPO configuration. The `v2.0` weights run as they are.

To run the `v1.1` (game v0.113.1) weights on this host, migrate them once to the append-only v0.114.0
vocabulary (no tensor is resized; all existing ids and weights stay bit-identical). From the repository root:

```
git show v1.1:host/vocab/vocab.json > host/out/vocab-v01131.json

# run from py/
python -B scripts/migrate_vocab.py \
  --in ../checkpoints/silent-19m-ema.pt \
  --out ../checkpoints/silent-19m-v11-v01140-ema.pt \
  --old-vocab ../host/out/vocab-v01131.json \
  --new-vocab ../host/vocab/vocab.json \
  --new-catalog ../host/vocab/catalog.json \
  --removal-ratings configs/removal-ratings.json
```

(On Windows PowerShell, use `` ` `` for line continuation and `cmd /c "git show v1.1:host/vocab/vocab.json > host\out\vocab-v01131.json"` so the output stays UTF-8 without BOM.)

### Evaluate

From `py/` (Windows uses `configs/real_host.toml`, Linux `configs/hosts/linux.toml`):

```
python -B -m spire.habit_eval --checkpoint ../checkpoints/silent-19m-ema.pt \
  --host-config configs/real_host.toml --panel ../eval/panels/SILENT-a10-dev1000.json \
  --habit baseline --commit-select on --removal-rule configs/removal-ratings.json --rules-mode free \
  --envs 16 --gamelog-games 0 --out ../eval/results/silent-19m
```

`summary.json` has the win rate with its interval, floors and failures; `games.jsonl` has one line per
game. On one RTX 5090 with 16 environments, 1,000 games take about 10 minutes (4M) to 20 minutes (19M), measured on machines that were training at the same time.

- The **Fool** weights have a plan input; for natural games add
  `--plan-fixed 0 --plans-file configs/fool_ban_melody_v01140.json`.
- **Dread mode**: use the launch spec `configs/hosts/linux_dread.toml` and the panel
  `<CHARACTER>-a10-dread1000.json`. A Dread panel played on a normal host measures normal Ascension 10.
- If the Python code and the host's `host/game/` are not in the same repository directory (for example
  with a `make-dist` deployment), set `SPIREHOST_GAME_DIR` for the Python process: models with mechanism
  encoders read the localization tables from it and stop with an error when they are missing.

### Train

From `py/`:

```
python -B -m spire.train --config configs/runs/S25-silent-4m-ppo.json
python -B scripts/solo_curriculum.py S25-silent-v2a      # in a second shell: the ascension curriculum
```

- Adjust `actor.devices`, `actor.actors`, `hosts.envs_per_actor`, `learner.device` and
  `learner.replica_device` to your machine. The released configs were run on 4× RTX 5090 with
  ~180 CPU cores and ~300 GB RAM (about 55–70 k samples per second for the 4M network, about 25 k for the
  19M network).
- `configs/runs/` holds the latest configuration of each training line. They describe how the models were
  trained; all of them continued from earlier checkpoints (lineage in [docs/TRAINING.md](docs/TRAINING.md)).
  The released weights are earlier checkpoints of these lines; the settings in force at that point are
  stored in the weight file (`config`, `extra`). `S25-silent-4m-ppo.json` is plain PPO and the simplest
  starting point; set `episodes.lineup_ascensions` to A0 and let the curriculum raise it.
- The configurations keep their kickstart coefficients, but the teacher path (`ppo.kickstart.teacher`) is
  empty; to repeat a distillation, point it at a 4M checkpoint of your own.
- ExIt (`ppo.exit_coef` > 0) needs teacher workers (`python -m spire.exit_teacher`, Linux) writing into
  `ppo.exit_dir`. With `exit_coef` 0 the learner is plain PPO.
- Run `python -m spire.dashboard --run ../runs/<name>` for an HTML dashboard of a run.

### Tests

```
cd py && python -m pytest -q
```

Tests that need a built host, a generated catalog or the native engine skip when those are absent.

## Not included

- Game files, decompiled code and game text.
- The native fast engine (a Rust re-implementation of the game rules used for faster search); it is
  derived from the game's code and therefore not published. Everything here runs on the original game
  code through SpireHost.
- Practice tooling that is still experimental (random card exploration, constructed-deck practice). The
  training code keeps its configuration fields and replaces the implementation with placeholders
  (`py/spire/unreleased.py`); none of the released lines has these features switched on.
- Full training checkpoints with optimizer state, and the lab notebook of the experiments (code comments
  and host documents sometimes cite its `notes/...` files).

## License

MIT, see [LICENSE](LICENSE). *Slay the Spire 2* and its content belong to Mega Crit.
