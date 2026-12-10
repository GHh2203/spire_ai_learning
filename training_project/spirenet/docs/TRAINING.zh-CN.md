# 训练说明

[English](TRAINING.md)

本文说明已发布模型是如何训练出来的：系统结构、每个模型的来历，以及最终训练阶段的设置。训练配置本身在
`py/configs/runs/` 中。

## 系统

```
           ┌──────────────── actor 进程（16–32 个）─────────────────┐
 SpireHost │ 50–60 个宿主进程 ── 帧 ──► tokenizer ──► 批量 GPU 推理  │
 (C#)      │      ▲                                    （EMA 权重）  │
           │      └──────────── 动作 ◄──────────────────────────────┘
           └─────────────── 片段（256 步）──► 共享内存环形缓冲
                                                         │
                                         学习器（PPO，1–4 张 GPU）──► 权重 ──► actor
                                                         ▲
                              ExIt 搜索老师进程 ──► 标签分片
```

- **宿主。** 一个 SpireHost 进程一次打一局，通过 stdio 以二进制帧响应 RESET / STEP 请求。
  `actor.reset_flags = 795` 决定帧里包含什么：`AUTO_SINGLE`（只有一个合法动作时自动执行）、`MAP_IN_COMBAT`、
  `UPGRADE_PREVIEWS`、`TARGET_PREVIEWS`、`FORECAST` 和 `CALC`。使用 2026-11-28 观测选项（见下文）的训练线用
  `6939` = 795 + `KNOWN_DRAW_POSITIONS`（2048）+ `STRUCTURED_REFS`（4096）。`HIDDEN`（抽牌顺序）只用于特权
  critic 实验，宿主不带 `--training-hidden` 启动时会拒绝它；已发布的模型都没有使用。
- **actor。** 每个 actor 进程带 50–60 个宿主，把它们的帧 tokenize 后，用 EMA 权重做 CUDA graph、bf16 的批量推理。
  在战略性决策上把探索混入行为策略（`ppo.exploration_by_kind`：1 地图、5 选牌奖励、6 事件、7 商店、8 营火），
  学习器对此做精确修正。战斗中行为策略按 `ppo.combat_temperature` 的温度采样；温度逐步记录，学习器使用记录下来的值。
- **学习器。** PPO，每次迭代 77,824 个样本、跑 1 个 epoch，minibatch 8,192，bf16 autocast、`torch.compile`
  和 CUDA graph。`learner.replica_device` 增加数据并行副本（4M 线和 v2.0 的 19M 线一个，v1.1 的 FOOL 19M 线三个）。
  超过 `max_staleness` 次更新的旧样本会被丢弃。策略已经很确定（`p > confident_tau`）的决策按 `confident_keep`
  抽样保留，`confident_exempt_kinds` 中的战略性决策除外。
- **吞吐。** 4× RTX 5090（2 张学习 + 2 张推理，约 180 个 CPU 核）：4M 网络每秒 5.5–7 万样本，19M 网络约 3.2 万。
  19M 用 4 张学习 + 4 张推理时约为 1.7 倍。

## 目标函数

- 每局奖励：每层 +0.01，每个精英 +0.02，每个 Boss +0.1，胜利 +1，死亡 −0.1，外加血量项（`hp_coef` 0.1）。
  奖励按每个决策 0.9998 折扣，GAE 中 γ = 1。设置 `ppo.shaping_fade_updates` 后，层数 / 精英 / Boss 三项线性缩小到
  `ppo.shaping_end_scale`（v2.0 的 19M 线为 0.25）。
- GAE 的 λ = 0.99，战斗内与战斗外决策分开计算（`gae.macro_micro`），并跨片段边界拼接。
- 价值头：v1.1 的训练线是标量。`model.value_bins = 51` 时，价值是 [−0.5, 2.5] 上 51 个区间的分布，用高斯平滑后的
  目标训练（`value_sigma` 0.05，HL-Gauss）；`spire/hlgauss_migration.py` 把标量价值头的权重文件转换过来。
- 共享主干上的辅助头：胜率（`aux_win`）、到达层数和损失血量（`aux_floors`、`aux_hp`）。
- 熵奖励在战略性决策上用更大的系数（`ent_coef_by_kind`），另有按 KL 调节学习率的刹车（`kl_lr_target`）和 KL 硬上限（`target_kl`）。

## 已发布训练线用到的方法

- **进阶课程**（`py/scripts/solo_curriculum.py`）：每 20 分钟，把近期至少 200 局、采样胜率至少 15% 的最高进阶记为 a\*；
  之后的对局 30% 在 a\*+1，20% 在 a\*+2，20% 在 a\*，10% 在 a\*−1，10% 在 A10，其余 10% 分给更低的进阶。
  最终的 A10 训练线只打 A10。
- **kickstart 蒸馏**（`ppo.kickstart`、`spire/kickstart.py`）：把训练好的 4M 老师蒸馏进随机初始化的 19M 学生。
  先由老师出牌、学生模仿老师的策略和价值（phase 0），再由学生出牌、老师项逐步撤掉（phase 1）。静默的 19M 网络
  用约 2 亿样本达到了 4M 老师的水平。设置 `fade_updates` 时，老师项保持不变，直到文件 `runs/<run>/KICK_RELEASE`
  出现，之后在这么多次更新内线性撤掉；`smooth` 在列出的决策类型上给老师的策略混入一份均匀分布。
- **ExIt**（`spire/exit_teacher.py`、`spire/exit_buffer.py`）：老师进程自己打局，在选定的决策点分叉游戏，
  在许多个"世界"中评估每个候选动作；这些世界里的隐藏信息（抽牌顺序、未来房间 / 事件 / 奖励随机数和遗物池等）
  都会重新抽样、从不读取真实值，而当前房间已公开 / 已生成的内容保持不变（战斗外搜索会拒绝含未揭示预生成内容的界面，
  如事件、宝箱、奖励列表、水晶球，以及同房间内尚有其他未打开选牌奖励时的选牌界面）。
  最佳候选明显优于网络的选择时，把候选动作和搜索分数写进标签库。学习器对这些候选的 Boltzmann 目标加一个交叉熵项
  （`ppo.exit_coef`、`exit_soft_beta`），按新旧加权，策略认同后不再施加梯度。同种子配对测量下，战斗搜索比 FOOL
  的纯网络高 2.6 个百分点，比静默的纯网络约高 0；战斗外的搜索没有可测的提升，已经关闭。
- **机制编码器**（`model.relic_mech`、`model.class_mech`、`model.tactical_mech`；`spire/relic_mech.py`、
  `spire/class_mech.py`、`spire/tactical_mech.py`）：由帧里已有的表计算出的附加输入——计数器和卡牌变量的精确小整数
  分桶、遗物的触发阈值、各角色的专属状态（充能球、Osty 与 Doom、箭与旋律、星、小刀）、能力和事件选项的标签、
  按全部段数计算的预告伤害，以及在本幕地图上做 16 步的路径计算。这些标签在构建模型时从 `catalog.json` 和英文
  本地化表（`host/game/fair-localization-eng.json`，或环境变量 `SPIREHOST_LOCALIZATION` 指定的文件）解析出来，
  所以打开这些开关的模型在推理时需要同样的两个文件。每个模块都经由零初始化的权重接入；
  `spire/relic_mech_migration.py`、`class_mech_migration.py`、`tactical_mech_migration.py` 把模块加进已有的
  权重文件而不改变其输出。
- **2026-11-28 的观测选项。** 三个开关，默认关闭，旧的权重文件看到的仍是它训练时的输入：
  - `tokenizer.known_draw_positions`（reset flag 2048）：抽牌堆中顶部或底部位置已公开的牌，作为单张牌连同位置发送；
    其余的抽牌堆牌仍然不带顺序地合并。
  - `tokenizer.structured_obs` + `model.structured_obs`（reset flag 4096，帧的 20 号表，
    `spire/structured_obs.py`）：帧里以前没有表达的实体间引用——选牌奖励选项的卡牌类型、选项或遗物所属的角色、
    能力或遗物持有的牌——以及群体牌对每个敌人的预览数值与其目标的绑定、预告行按敌人、步数和候选招式的分组。
    `spire/structured_obs_migration.py` 把该模块加进权重文件而不改变输出。
  - `tokenizer.mask_reward_relic_before_card`（奖励顺序掩码）：奖励界面上有"在获得卡牌时生效"的遗物
    （`spire/cycle.py` 中的 `REWARD_RELIC_BEFORE_CARD_NAMES`）时，先屏蔽卡牌奖励，直到该遗物被拿走。
  `tokenizer.mask_dominated_potion_discard` 在还有其他动作可选、丢弃又没有用处时屏蔽丢弃药水。
- **计划（plans）**（`ppo.plans`、`spire/plans.py`）：计划文件（`py/configs/*_plans_*.json`、`*_ban_*.json`）
  用 `catalog.json` 中发现的机制分组（`spire/mechanics.py`）加上显式的包含 / 排除列表，给出一个角色的若干组牌。
  一局以概率 `p_free` 不带计划开始，否则抽取一个计划；`p_pivot` 和楼层范围 `[pivot_floor_min, pivot_floor_max]`
  决定一局中更换计划的频率和位置。`ban` 模式的计划在选牌奖励和商店里屏蔽拿取该计划的牌；网络通过
  `model.plan_slots` 读取计划编号（这部分参数的学习率乘以 `plan_lr_mult`）。训练时，三个计划嵌入表
  （`plan_cond_emb`、`plan_global_emb`、`plan_post_emb`）的第 `0` 行（`plan_id == 0`，不带计划的自由方案）
  通过 `plan_is_free` 做 `detach`，梯度恒为零，使其锚定在初始化基线，只让非自由方案行（`1..plan_slots`）
  作为相对自由对局的偏移来训练；推理前向输出不变。FOOL 线 `S44f` 有 28% 的对局在
  禁用旋律牌的计划下开始（`py/configs/fool_ban_melody_v01140.json`）。
- **随机禁牌**（`random_ban`、`spire/random_ban.py`）：占比 `p_episode` 的对局中，从该角色可抓的牌里均匀随机抽出
  `ban_frac` 的比例，整局在选牌奖励和商店里屏蔽；`model.random_ban_input` 打开时，网络会得到被禁的牌集合。
  Regent 线 `S47` 用 `p_episode` 0.2、`ban_frac` 0.3。
- **困难局重放**（`hard_case`、`spire/hard_case.py`）：占比 `p_hard` 的对局不是新种子，而是重放——最近输掉的训练局
  的种子（`seed_replay`），最近输掉的对局在安全的战斗外决策点留下的中途快照、重新抽样隐藏信息（抽牌顺序、未来
  房间 / 事件 / 奖励随机数和遗物池等；当前房间已公开 / 已生成的内容保持不变，且拒绝事件、宝箱、奖励列表、水晶球
  及同房间尚有其他未打开选牌奖励时的选牌界面）后继续打（`midrun_fork`，需要 `--search` 宿主），或者牌组和遗物
  在近期对局中少见的获胜局的快照（`rare_fork_prob`）。
  评测种子集里的种子从不重放，新种子对局的胜率与重放局分开统计。`S35v3` 和 `S44f` 使用。
- **Dread 开关。** 带 `--dread` 启动的宿主（`py/configs/hosts/linux_dread.toml`）把每一局都作为 Dread 局来打
  （游戏的 Dread 模式，进阶 10）。`S54` 线在这样的宿主上训练；`eval/panels/*-a10-dread1000.json` 用于在这样的
  宿主上评测。

## v2.0 训练线的流程

1. **4M 线。** 4M 网络在 A10 上做 PPO，学习率恒定（`S47`：1.4e-4，`kl_lr_target` 0.01）。一直训练到它 9 小时的
   提升（取连续三次种子集读数的均值之差）低于 1 个百分点。
2. **蒸馏进 19M 网络。** 4M 网络作为 19M 网络的 kickstart 老师，由学生出牌（`phase` 1，`pi_coef` 1.0，
   `v_coef` 0.5，事件决策上用 `smooth = [[6, 0.05]]` 平滑老师的策略），学习器用两张卡（`learner.device` 和
   `learner.replica_device`）。老师项保持全额，直到写入释放文件，之后在 1,200 次更新内撤掉（`fade_updates`）。
3. **19M 线。** 以恒定学习率 3e-5 继续 PPO，带 KL 刹车（`kl_lr_target` 0.004，`target_kl` 0.03）。

## 已发布模型的来历

所有训练线都源自同一个从零开始、用 PPO 在 A0 下同时训练全部六个角色（1–4 个座位）的网络，之后用进阶课程分别专精到各个角色。

v1.1 的模型（游戏 v0.113.1）：

| 发布 | 角色 | 路径 |
|---|---|---|
| `silent-19m`（v58071） | 静默猎手 | 4M 课程线 → `S25` 4M 在 A10 上纯 PPO（145 亿样本；在另一个封存的 1,000 种子集上 810/1,000 = 81.0%）→ `S34` kickstart 蒸馏到 19M → `S35` PPO + ExIt（19M 网络 45.3 亿样本） |
| `fool-19m`（v40096） | 愚者 | `S31` 4M（153 亿样本）→ `S37` kickstart 蒸馏到 19M → `S38` PPO + ExIt，4 卡学习器（19M 网络 31.3 亿样本） |
| `defect-4m`（v250992） | 故障机器人 | 4M 课程线 → `S39` 在 A10 上 PPO（累计 179 亿样本） |
| `ironclad-4m`（v216143） | 铁甲战士 | 4M 课程线 → `S36` 在 A10 上 PPO + ExIt（累计 152 亿样本） |

v2.0 的模型（游戏 v0.114.0）：

| 发布 | 角色 | 路径 |
|---|---|---|
| `silent-19m`（v126177） | 静默猎手 | v1.1 的 19M 线在 v0.114.0 上续训，换上分布式价值头和机制编码器（`S35v3`）：PPO + ExIt；19M 网络 98.3 亿样本 |
| `defect-19m`（v9025） | 故障机器人 | 4M 线在 v0.114.0 上续训，最后 2,700 次更新带难例重放（老师：常用面板 873 / 1,000）→ kickstart 蒸馏到 19M 后 PPO（`S48`）；19M 网络 7.0 亿样本 |
| `ironclad-4m`（v295149） | 铁甲战士 | v1.1 的 4M 线在 v0.114.0 上续训，A10 上 PPO（`S36v2`）；累计 213.9 亿样本 |
| `fool-19m`（v132911） | 愚者 | v1.1 的 19M 线经过 v0.114.0 的重做后续训，带价值头和机制编码器，PPO 加禁旋律计划（`S44f`）；19M 网络 103.6 亿样本 |

老师的读数是训练期间在常用面板上的单次 1,000 局读数。

每个发布文件都是所在训练线中途的一个检查点，取的时间都早于各线切换到 2026-11-28 观测选项（它们使用 `reset_flags`
795）。下面列出的训练配置是各条线最新的配置。检查点当时生效的设置记录在文件自身里：`config` 是 PPO 设置，
`extra` 是模型和 tokenizer 配置。

v2.0 的训练线（游戏 v0.114.0），按训练配置列出：

| 配置 | 角色 | 这条线是什么 |
|---|---|---|
| `S36v2-ironclad-4m-v01140` | 铁甲战士 | 4M 网络，在 A10 上 PPO（设置同 `S47`，不带禁牌，`reset_flags` 795） |
| `S47-regent-4m-v01140` | Regent | 4M 网络，在 A10 上 PPO，带随机禁牌；2026-11-28 的观测选项 |
| `S48-defect-19m-kick-v01140` | 故障机器人 | 上述流程（第 2、3 步）的 19M 网络；机制编码器，2026-11-28 的观测选项 |
| `S49-ironclad-19m-kick-v01140` | 铁甲战士 | 同 `S48` |
| `S50-necro-19m-kick-v01140` | Necrobinder | 同 `S48` |
| `S35v3-silent-hlgauss-wide-mech-v01140` | 静默猎手 | 19M 网络，分布式价值头和机制编码器；PPO + ExIt + 困难局重放 |
| `S44f-fool-banmelody` | 愚者 | 19M 网络，机制编码器和 2026-11-28 的观测选项；PPO，带禁旋律计划和困难局重放 |
| `S54-silent-19m-dread-v01140` | 静默猎手（Dread） | 在 `--dread` 宿主上训练的 19M 网络 |

## 最终设置

| | S35 silent-19m | S38 fool-19m | S39 defect-4m | S36 ironclad-4m | S25 silent-4m |
|---|---|---|---|---|---|
| 模型 | 19m | 19m | 4m | 4m | 4m |
| 学习率 | 2.2e-5 | 2.2e-5 | 1.4e-4 | 9e-5 | 7.5e-5 |
| minibatch | 8,192 | 8,192 | 8,192 | 8,192 | 4,096 |
| 熵系数（基础 / 战略性决策） | 0.0035 / 0.02 | 0.0035 / 0.02 | 0.006 / 0.03 | 0.004 / 0.015 | 0.01 / 0.03 |
| EMA 衰减 | 0.997 | 0.997 | 0.998 | 0.998 | 0.998 |
| 权重衰减 | 1e-4 | 1e-4 | 0 | 0 | 0 |
| 胜率辅助头权重 | 0.25 | 0.25 | 0.1 | 0.1 | 0.1 |
| ExIt 系数 | 0.05 | 0.04 | – | 0.08 | – |
| actor × 宿主 | 16 × 60 | 32 × 50 | 24 × 60 | 24 × 60 | 25 × 60 |
| 学习器 GPU | 2 | 4 | 2 | 2 | 2 |
| 宿主启动配置 | linux_lowmem | linux_lowmem | linux | linux | linux |

v2.0 的训练线（全部：minibatch 8,192，`target_kl` 0.03，2 张学习器 GPU，每个 actor 60 个宿主）：

| | S47 regent-4m | S48 defect-19m | S49 ironclad-19m | S50 necro-19m | S35v3 silent-19m | S44f fool-19m | S54 silent-19m dread |
|---|---|---|---|---|---|---|---|
| 模型 | 4m | 19m | 19m | 19m | 19m | 19m | 19m |
| 学习率 | 1.4e-4 | 3e-5 | 3e-5 | 3e-5 | 1.5e-5 ¹ | 4e-5 ¹ | 3e-5 |
| `kl_lr_target` | 0.01 | 0.004 | 0.004 | 0.004 | 0.004 | 0.006 | 0.004 |
| 熵系数（基础 / 战略性决策） | 0.006 / 0.03 | 0.0028 / 0.03 | 0.0028 / 0.03 | 0.0028 / 0.03 | 0.0022 / 0.03 | 0.0028 / 0.035 | 0.0022 / 0.03 |
| EMA 衰减 | 0.998 | 0.9985 | 0.9985 | 0.9985 | 0.9985 | 0.9985 | 0.9985 |
| 权重衰减 | 0 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 |
| 胜率辅助头权重 | 0.1 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 | 0.25 |
| 战斗温度 | 1.0 | 0.85 | 0.85 | 0.85 | 0.8 | 0.85 | 0.85 |
| 价值头 | 标量 | 51 区间 | 51 区间 | 51 区间 | 51 区间 | 51 区间 | 51 区间 |
| 机制编码器 | – | 有 | 有 | 有 | 有 | 有 | 有 |
| `reset_flags` | 6939 | 6939 | 6939 | 6939 | 795 | 6939 | 6939 |
| ExIt 系数 | – | – | – | – | 0.035 | – | – |
| 计划 / 禁牌 | 随机禁牌 0.2 × 0.3 | – | – | – | – | 禁旋律计划，`p_free` 0.72 | – |
| 困难局重放 | – | – | – | – | `p_hard` 0.5 | `p_hard` 0.5 | – |
| actor 数 | 24 | 16 | 10 | 12 | 16 | 22 | 18 |
| 宿主启动配置 | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_lowmem | linux_dread |

¹ 配置里写成 `lr` × `min_lr_frac`，带 200 次更新的线性过渡（`lr_schedule = "linear"`、`warmup_updates`、
`total_updates`）：学习率是在训练中途改的。

训练配置记录 kickstart 的系数，但不记录老师：`ppo.kickstart.teacher` 是老师权重文件的路径，在发布的文件里为空。

## 评测方法

- 报告 EMA 权重在固定种子集上的贪心对局结果，并给出 Wilson 区间。300 局的标准误约 2.3 个百分点，1,000 局约 1.3 个百分点；
  小于这个量级的差异就是噪声。
- 比较两个模型或两种设置时，用同一批种子，并统计"一方赢、另一方输"的局数（`games.jsonl` 每个种子一行）。
- GPU 上的贪心对局不能逐位复现：bf16 下的近似平局会让同一权重的两次运行之间有百分之几的对局翻转。单次读数只能当一个样本。
- 不要在你要报告为"留出集"的种子集上调参。`eval/panels/` 中每个角色有三个 1,000 种子的 A10 种子集：
  `*-a10-dev1000.json` 在训练期间用于监测，本文也是按这个身份报告的；`*-a10-blind1000.json` 的种子不在任何 dev
  种子集里；`*-a10-dread1000.json` 是 Dread 局用的种子，在带 `--dread` 启动的宿主上打。
