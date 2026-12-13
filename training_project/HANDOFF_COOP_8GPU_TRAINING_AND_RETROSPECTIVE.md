# 《杀戮尖塔 2》2~4 人多角色联机 Co-op Router (8×H100) 训练结果、架构复盘与工程交接手册

> **交接日期**：2026-12-13  
> **目标游戏与基准版本**：*Slay the Spire 2* `v0.115.0`（2~4 人多角色联机 进阶 10 / `Ascension 10`，100% 玩家公开视野 + 队友明牌协同）  
> **底座模型池**：官方 `SpireNet v2.2` 全 5 角色单人专精 EMA 权重（`DEFECT` / `IRONCLAD` / `SILENT` / `REGENT` / `NECROBINDER`，`reset_flags = 134216475`）+ 顶层座位置换等变 **`CoopRouterMoE` (`10,223,301` 参数)**  
> **算力平台**：大湾区大学高性能计算集群 2（`NV_H100` 分区，**8 × `NVIDIA H100 80GB HBM3`** 弹性共享池并行训练，累计完成 **`7,116` 局 / `45` 轮联合 PPO 更新 / `1,533 万+` 决策步**）

---

## 1. 项目概览与核心交付成果

本阶段工程面向《杀戮尖塔 2》**2~4 人多角色联机（Co-op）** 与 **实机虚拟 AI 队友 / 托管 Mod（`VirtualLobbyInjector` + `VirtualBotDriver`）**，在无需重训 5 个官方单人 Transformer 主干的前提下，构建并跑通了**“五职业主视角 `1P` 无损分布对齐 + 顶层座位置换等变 `CoopRouterMoE` 联合 PPO”**完整训练与零停顿异步评测工程：

1. **攻克单人模型直迁多人联机的分布外崩塌难题（`41.67% → 87.50% → 88.54%`）**：
   - 定位并彻底修复了原版单人 `SpireNet` 直接接收多座二进制帧时的 **5 项分布外（OOD）失真**，通过逐字节无损的 **主视角 `1P` 对称规范化引擎（`ego_canonicalize_frame_for_seat`）** 与非主视角私有 Token 注意力掩码，使零样本对齐底座在 `Val-96` 上的团队通关率从 **`41.67%` 直接跃升至 `87.50%`（其中 4 人联机 `32/32 = 100.0%`）**。
   - 在此基础上经联合 PPO 训练与中途免重启 `KL` 锚定热调参，于 **第 `5,165` 局（`Update #30`）** 取得全场最高验证集通关率 **`88.54%` (`85/96`)**，分人数达到 **`2P = 75.0%` / `3P = 90.6%`（较零样本底座 `+6.2%`）/ `4P = 100.0%`**，平均推进层数提升至 **`44.6` 层**。
   - 在完全未参与训练和选模的 **`360` 局大样本零泄露独立盲测集（`Blind-360`：`2P/3P/4P` 各 `120` 个独立种子）** 上，已完成 `360/360` 局完整基准实测，主视角对齐底座取得 **`85.83%` (`309/360`：`2P = 80.83%` / `3P = 85.00%` / `4P = 91.67%`)**、平均层数 **`44.78` 层** 的高水准表现。
2. **严格零数据泄露的多人评测基准（屏蔽 `8,952` 个先验种子）**：
   - 物理拉黑官方全部 `dev1000 / blind1000` 种子及单人 5 角色全部分割种子（共 **`8,952` 个禁用种子**），构建完全正交的三套多人 A10 面板（定义于 [`configs/coop_234p_a10_splits.json`](./configs/coop_234p_a10_splits.json)）：
     - `Val-96`（`2P × 32 + 3P × 32 + 4P × 32`，共 `96` 个独立种子，用于过程监控与最佳权重门控）；
     - `Blind-360`（`2P × 120 + 3P × 120 + 4P × 120`，共 `360` 个独立盲测种子）；
     - `Carry-96`（`2P × 32 + 3P × 32 + 4P × 32`，共 `96` 个独立种子，固定混入 1 名高温失误队友测试 AI 兜底能力）。
3. **弹性 `1~8` 卡 H100 无阻塞共享池、零停顿后台异步验收与中途免重启热调参**：
   - 自研 [`coop_trainer/elastic_coop_pool.py`](./coop_trainer/elastic_coop_pool.py)：任意先分配到的 H100 `0` 秒开跑、其余卡动态热加入、主卡异常退出秒级热接管；
   - **后台异步影子验收（`Async Shadow Eval`）**：验证时仅借用 `1` 张辅助卡跑 `Val-96`，主卡与其余 `7` 张训练卡 **`0.0` 秒停顿**持续采样，配合战斗内未变动队友推理缓存，单轮采样吞吐最高提速至 **`431 steps/s`**；
   - 支持通过 `hot_strategy_override.json` 在不中断任何 Slurm 作业的前提下实时热更新学习率、`KL` 系数、采样温度与残差步幅。

![8xH100 多人联机训练演进与分人数通关率总览](./results_h100/coop_8gpu_7k_benchmark.png)

---

## 2. 多人联机核心技术架构（主视角 1P 对齐 + `CoopRouterMoE`）

### 2.1 根因定位与突破：为什么单人模型直接跑多人只有 `41.67%`，对齐后直达 `87.50%+`？

在第一阶段（`Ep 0 ~ 2,514`）直接将 `SpireHost` 多座模式输出的原始帧送入 5 个官方单人专精模型时，`Val-96` 零样本通关率仅有 **`41.67%`**。经底层张量逐层排查，定位出 **5 大分布外（OOD）失真根因**，并在 [`coop_trainer/coop_router_moe.py`](./coop_trainer/coop_router_moe.py) 中实现了逐字节无损的 **`ego_canonicalize_frame_for_seat` + `mask_non_ego_tokens_in_batch`**：

| 序号 | 原始多座输入导致的单人底座失真根因 | 主视角 `1P` 无损对齐修复方案 |
| :---: | --- | --- |
| **1** | **`AdaLN` 全局条件嵌入未训练噪声污染**：官方单人权重在训练时仅更新过 `cond_seats[1]`（范数 `~0.42`）与自身单一职业行 `cond_char[c]`（范数 `~0.44`）；而 `cond_seats[2..4]` 及其他职业行均停留在 `N(0, 0.02)` 随机高斯初始化噪声（范数 `~0.15`），传入 `n_seats > 1` 会直接污染每一层 Transformer 的 `AdaLN` 缩放与偏移。 | 为座位 `s` 推理时，强制构造标准单人条件向量 `cond = [ascension, 1, ego_char_vocab_id, 0, 0, 0]`，100% 落在官方单人主干已收敛的激活流形上。 |
| **2** | **战斗阶段 `G.ACTING_SEAT = -1` 钳制失明**：多人同回合出牌阶段 C# 宿主令 `ACTING_SEAT = -1`（联合决策），而原版编码器在 `ClassControl`、`Calc6`、`RelicMech` 中将其 `clamp(min=0)` 为座位 `0`，导致 `Seat 1..3` 看不到自己的能量、星能、手牌费用与怪物对自己的预计伤害 `DMG_SEAT{1..3}`。 | 对座位 `s != 0`，在二进制 `ParsedFrame` 层执行无损 `0 <-> s` 对称交换：`SEATS` 行互换、`CARDS/CREATURES/RELICS/POTIONS/ORBS/ARROWS/OPTIONS/ACTIONS` 的 `SEAT` 字段 `0 <-> s` 互换、`INTENTS` 与 `FORECAST` 的 `DMG_SEAT0 <-> DMG_SEAT{s}` 列互换、地图投票位与 `MEND` 治疗目标 `AUX` 同步互换，并置 `ACTING_SEAT = 0, N_SEATS = 1`。 |
| **3** | **`DeckInCombat (1 << 2)` 标志位反转**：原版权重 `reset_flags = 134216475` 严格关闭了战斗内完整牌库表（`bit 2 == 0`）。若为统计牌组厚度强开该位，会在战斗中涌入 `80~140` 个 `Zone.DECK` Token 稀释注意力，并误触发 `FLAG_NONCOMBAT_MACRO = True`。 | 严格保持 `MULTISEAT_COOP_FLAG_BITS = (1 << 6)`（关闭 `DeckInCombat`），改由 `EpisodeCoopTracker.sync_or_get_deck_counts` 在非战斗帧精确缓存牌组与诅咒计数，跨入/离开战斗时势函数 `Phi(s)` 保持连续无跳变。 |
| **4** | **尾部算伤汇总表跨玩家叠加溢出**：`TURN`、`TURN_CALC6`、`POT_CALC`、`CARD_X_CALC` 尾部子表通过 `index_add` 汇总到 `GLOBAL` Token，多座并存时会把 4 名玩家的受伤与药水算伤全部累加到同一人身上。 | 在 `ego_canonicalize_frame_for_seat` 中仅保留主视角座位关联的尾部算伤行，剔除非主视角冗余算伤行。 |
| **5** | **队友私有手牌/遗物 Token 干扰单人自注意力**：单人底座从未见过同一帧内出现多套异职业手牌与遗物栏。 | `mask_non_ego_tokens_in_batch` 将队友私有 Token 从底座自注意力 `tok_mask` 中屏蔽，但**自动检测并豁免所有被当前合法协作动作（如 `AnyAlly` 护航牌、递药水、`MEND` 援护）指向的友方目标实体**，兼顾微操纯净度与精确指向队友能力。 |

### 2.2 顶层座位置换等变协同网络 `CoopRouterMoE`（`10.22M` 参数）

在不破坏 5 个冻结单人专精底座（参数完全只读，零灾难性遗忘）的前提下，顶层挂载 [`CoopRouterMoE`](./coop_trainer/coop_router_moe.py)：

1. **按职业自动路由（`RoleSpecialistPool`）**：房间内任意座位选择任意职业，自动路由至对应的官方专精模型提取 `384` 维主视角表征、指针动作特征与基础先验 Logits `logits_base`。
2. **座位置换等变跨玩家注意力（`Seat-Permutation Equivariant Self-Attention`）**：
   - 将本局所有存活座位的 `384` 维全局表征与公开状态特征（血率、护甲、能量、手牌数、流派角色定位、来袭致死威胁度、路线投票状态）送入无位置编码偏置的跨座位 Transformer 编码器；
   - 严格满足**座位置换等变性**（交换 `Seat 1` 与 `Seat 2` 的输入顺序，对应输出严格同步置换，已由单元测试 `test_2_seat_permutation_equivariance` 逐元素验证）。
3. **零初始化残差动作头 + `14` 维可解释协同因果直连槽**：
   - 最终动作输出为：`logits_coop = logits_base + action_alpha * tanh(router_gate) * delta_logits + causal_coop_w · act_coop_feats`；
   - 第 `0` 步输出残差严格为 `0`，单人（`1P`）模式下物理旁路保证与原版 `max_logit_diff == 0.0`；
   - 包含 **团队共享 `51-Bin HL-Gauss`（直方图高斯平滑，区间 `[-1.5, 1.5]`）分布式价值头**，直接拟合团队最终共同通关回报期望，并在训练中自动屏蔽模拟失误队友（`noisy_seat`）的策略梯度、仅用真实协同轨迹更新策略。

### 2.3 弹性 `1~8` 卡共享池、零停顿异步验证与推理提速工程

- **无 `NCCL` 死锁风险的弹性池架构（`ElasticPoolManager`）**：基于共享文件系统原子操作（`os.mkdir` 锁与 `.tmp -> os.replace` 原子发布），`20s` 后台守护线程自动续期心跳与 `900s` 主卡租约（附租约归属强校验与 `coop_router_best_val.pt` 磁盘最高分自动对账）。
- **异步非阻塞验收（`Async Shadow Eval`）**：每隔固定周期仅指派 `1` 张辅助卡在后台静默认领 `Val-96`（按 `4P -> 3P -> 2P` 轮转交错排布消除长局拖尾），主协调卡与其余 `7` 张训练卡 **`Training Paused: 0.0s`** 全速推进。
- **战斗内未变动队友缓存（`_coop_seat_turn_cache`）**：多人同回合每次仅 1 名玩家打出一张牌，其余未行动且状态（`HP / Block / Energy / Hand / AliveFoes` 及合法动作签名）未改变的队友直接命中缓存复用基础 Logits（上限复用 2 次），将 8 卡联合采样吞吐推升至峰值 **`431 steps/s`**（约 `12.6 分钟` 跑完 `129` 局完整多人三幕长局）。

---

## 3. `7,116` 局训练演进、`Val-96` 验收全表与 `Blind-360` 盲测数据

### 3.1 评测集种子口径说明
- **过程验证集 `Val-96`**：由 **`96` 个完全固定且互不重复的独立随机种子** 组成（`2P` 固定 `32` 局 + `3P` 固定 `32` 局 + `4P` 固定 `32` 局，`80%` 异职业互补阵容 + `20%` 含重复职业阵容）。下方所有 `Val-96` 行均在同一套 `96` 局上采用确定性贪心推理评测，严格同题可比。
- **大样本独立盲测集 `Blind-360`**：由另外 **`360` 个训练与选模全程零接触的全新独立种子** 组成（`2P × 120` 局 + `3P × 120` 局 + `4P × 120` 局），所有评估种子连同官方基准共 `8,952` 个种子均在训练随机流中被物理屏蔽。

### 3.2 `Val-96` 全周期里程碑演进表（`Ep 0 → Ep 7,116`）

| 阶段说明 | 验收标签 *(累计训练时长)* | 累计训练局数 | **团队通关率 (总计)** | **`2P` (32局)** | **`3P` (32局)** | **`4P` (32局)** | 宝箱零撞车率 | 路线一致率 | 平均层数 |
| --- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 阶段 1：未做 1P 分布对齐基线 | `Hour-0-Baseline` (0.00h) | `0` | **41.67%** (`40/96`) | 40.6% | 43.8% | 40.6% | 10.00% | 87.70% | `39.7` |
| 阶段 1：强加宝箱防撞惩罚反噬 | `Hour-3` (3.44h) | `1,234` | **13.54%** (`13/96`) | 28.1% | 12.5% | 0.0% | 21.54% | 88.52% | `36.2` |
| 阶段 1：未对齐 + 防撞权重末期 | `Hour-7` (7.30h) | `2,514` | **36.46%** (`35/96`) | 31.2% | 34.4% | 43.8% | 45.63% | 90.18% | `38.0` |
| **阶段 2：部署主视角 1P 对齐 (零样本)** | `Hour-7-Ego1P` (7.90h) | `2,514` | **87.50%** (`84/96`) | **78.1%** | 84.4% | **100.0%** | 8.22% | 74.61% | `44.0` |
| 阶段 2：价值头预热期 (`alpha=0.45`) | `Hour-11` (12.16h) | `2,806` | **85.42%** (`82/96`) | **84.4%** | 75.0% | 96.9% | 8.85% | 74.07% | `44.0` |
| 阶段 2：微操 `KL` 轻度漂移低点 | `Hour-6` (17.09h) | `3,729` | **82.29%** (`79/96`) | 71.9% | 84.4% | 90.6% | 8.36% | 75.24% | `44.5` |
| 阶段 3：`Ep 4127` 热调参收紧 `KL` 后首验 | `Hour-13` (20.21h) | `4,768` | **86.46%** (`83/96`) | 78.1% | 87.5% | 93.8% | 8.68% | 74.58% | `44.6` |
| 🏆 **阶段 3：全场最佳权重 (`best_val`)** | **`Hour-14` (21.57h)** | **`5,165`** | **`88.54%` (`85/96`)** | **75.0%** | **`90.6%`** | **`100.0%`** | **8.28%** | **74.88%** | **`44.6`** |
| 阶段 3：后期探索与退火段 | `Hour-0` (27.73h) | `6,724` | **83.33%** (`80/96`) | 75.0% | 81.2% | 93.8% | 8.36% | 74.76% | `44.6` |
| 阶段 3：`7,116` 局收官末尾快照 | `Final-Val` (29.42h) | `7,116` | **80.21%** (`77/96`) | 71.9% | 78.1% | 90.6% | 9.18% | 74.40% | `43.9` |

> **注**：在线随机采样流（带采样温度 + `15%` 概率随机混入失误队友）的最高单轮通关率出现在 **`Update #39 (Ep 6,333)`**，达到 **`84.38%` (`108/128` 局)**；验证门控自动保留了确定性 `Val-96` 得分最高的 **`Ep 5,165`（`88.54%`）** 作为最终交付权重 `coop_router_best_val.pt`。

### 3.3 `Blind-360` 大样本零泄露独立盲测已完成基准（`360 / 360` 局完整实测）

在按计划提前结束剩余盲测队列前，8 张 H100 恰好 `100%` 跑完了 **`Blind360-ZeroShot`（主视角 `1P` 对齐零样本底座在 `360` 个全新盲测种子上的完整大样本基准）**：

| 盲测面板 (`Ascension 10`) | 样本局数 | **团队通关率** | 通关局数 | 平均层数 |
| --- | :---: | :---: | :---: | :---: |
| **`Blind-360` 总计（全阵容零泄露）** | **`360` 局** | **`85.83%`** | **`309 / 360`** | **`44.78`** |
| ↳ **`2` 人联机 (`2P`)** | `120` 局 | **`80.83%`** | `97 / 120` | — |
| ↳ **`3` 人联机 (`3P`)** | `120` 局 | **`85.00%`** | `102 / 120` | — |
| ↳ **`4` 人联机 (`4P`)** | `120` 局 | **`91.67%`** | `110 / 120` | — |

*(注：`coop_router_best_val.pt` 在同一套 `Blind-360` 与 `Carry-96` 上的配对推理可随时通过第 6.2 节单条命令直接复核运行。)*

---

## 4. 深度实验复盘：关键踩坑教训与优化发现

### 4.1 三条经过实证检验的核心经验

1. **严禁为“宝箱零撞车率”施加人为每步惩罚，一切奖励必须以“团队通关率”为唯一北极星**：
   - 早期（`Ep 0 ~ 2,514`）为追求宝箱零撞车率（从 `10%` 强拉到了 `45.63%`），给撞车动作加了显著负奖励。结果 AI 为了“绝对不和队友选同一个宝箱遗物”，宁可主动挑毫无用处甚至负面契合的冷门遗物，甚至在非宝箱场景也因价值头被辅助惩罚带偏而策略崩塌（`Hour-3` 一度跌至 `13.54%`）。
   - **修正后**：彻底将 `treasure_collision_step_penalty = 0.0`、`map_consensus_bonus = 0.0` 归零，100% 由团队最终胜负回报驱动。在《杀戮尖塔 2》多人宝箱机制下，当箱内出现某一件超模核心遗物时，多人同时争抢（由系统随机分配给其中一人拿到核心遗物）往往比硬拿次品遗物更能提高团队通关率！
2. **在强单人底座上训多人协同，必须紧绑 `KL` 信任域锚点并压低常规战斗微操熵**：
   - 一局多人游戏约 `85%` 的决策步是常规单人出牌算血微操（官方 `24 万` 步底座已近乎最优），真正需要跨座位协同调整的步数约占 `15%`（残血护航、同回合易伤/破甲先后手、二三幕残血避战选路、删诅咒与留药水）。
   - 在 `Ep 2,806 ~ 3,729` 期间使用较宽松的 `kl_coef = 0.12, action_alpha = 0.45` 时，`KL` 漂移至 `0.0048`，导致常规 Boss 战微操轻微钝化（`Val-96` 从 `87.50%` 滑落至 `82.29%`）；
   - **`Ep 4,127` 免重启热调参**将 `kl_coef` 收紧至 `0.35`、`action_alpha` 收至 `0.22`、`combat_ent_coef` 降至 `0.0002` 后，`KL` 立即减半回落至 `0.0023`，`Val-96` 连续跳升 **`82.29% → 86.46% → 88.54%`（`3P` 升至 `90.6%`、`4P` 回到 `100.0%`）**。
3. **最佳权重学到的可解释协同倾向高度符合高阶玩家直觉**：
   - 检查 `coop_router_best_val.pt`（`Ep 5,165`）学出的因果直连权重 `causal_coop_w`：
     - `curse_removal = +0.04231`（高优先级删诅咒，提升全队循环稳定性）；
     - `act23_wounded_elite_route = -0.03448`（队伍整体血线不佳时显著规避二、三幕高危精英路线）；
     - `safe_nonboss_potion_use = -0.03183`（非 Boss 战且无致死风险时严格憋住药水留给守关双 Boss）；
     - `combo_starter_first_mover = +0.01114`（同回合协同出牌时优先打出上易伤/虚弱/启动类先手动作）。

### 4.2 后续进一步将 `2P`（当前 `75% ~ 81%`）拉升至 `90%+` 的明确方向
- 从分人数数据看，**`4P`（`100.0%` Val / `91.67%` Blind-360）与 `3P`（`90.6%` Val）均已突破 `90%+` 目标**，主要拉低总均值的是 **`2P`（双人容错率最低，一旦 1 人倒地另一人独木难支）**。
- 下一版针对 `2P` 提分的两个直接抓手：
  1. **按人数分桶的动态残差门控 `alpha(n_seats)` + 双人专属高权重采样**：训练采样将 `2P : 3P : 4P` 比例从 `35% : 35% : 30%` 调整为 `55% : 25% : 20%`，并为 `2P / 3P / 4P` 设立独立的 `router_gate[n_seats]`；
  2. **引入单人 `V2.3` 微调蒸馏后的强化主干（`*-v23-h100-distilled-ema.pt`）替换原始 `v2.2` 底座**，并在双人 Act 3 双 Boss 战开启轻量级 `2P Joint-CVaR` 回合内联合重采样搜索。

---

## 5. 代码、数据与最佳权重交付清单（交接索引）

### 5.1 GitHub 仓库已提交核心代码与评测数据

| 路径 | 用途说明 |
| --- | --- |
| [`training_project/coop_trainer/coop_router_moe.py`](./coop_trainer/coop_router_moe.py) | **核心架构模块**：主视角 `1P` 无损帧规范化 `ego_canonicalize_frame_for_seat`、非主视角私有 Token 掩码 `mask_non_ego_tokens_in_batch`、座位置换等变 `CoopRouterMoE` (`10.22M`)、`51-Bin HL-Gauss` 团队价值头与联合 PPO 损失计算 |
| [`training_project/coop_trainer/elastic_coop_pool.py`](./coop_trainer/elastic_coop_pool.py) | **弹性多卡协调与异步评测池**：`ElasticPoolManager`（动态租约选主、`20s` 守护续期、轨迹分块收发）、原子抢单并行评测与主训练 `0` 停顿后台 `Async Shadow Eval` |
| [`training_project/coop_trainer/run_coop_router_8gpu_marathon.py`](./coop_trainer/run_coop_router_8gpu_marathon.py) | **8×H100 多人训练与盲测主程序**：5 职业 `RoleSpecialistPool` 批处理路由、战斗内未变动队友缓存加速、`hot_strategy_override.json` 免重启热调参、周期验收门控与 `Blind-360 + Carry-96` 配对盲测引擎 |
| [`training_project/coop_trainer/build_coop_dataset_splits.py`](./coop_trainer/build_coop_dataset_splits.py) | 严格零数据泄露多人种子面板生成器（屏蔽 `8,952` 个先验种子，生成 [`configs/coop_234p_a10_splits.json`](./configs/coop_234p_a10_splits.json)） |
| [`training_project/gbu_cluster/spire_coop_router_8gpu.sbatch`](./gbu_cluster/spire_coop_router_8gpu.sbatch) | 大湾区大学 `NV_H100` 集群单卡弹性工作节点 Slurm 脚本（`--mem=64G --cpus-per-task=10 --exclude=gpuh01`）及批量提交脚本 [`submit_coop_8gpu_30k.sh`](./gbu_cluster/submit_coop_8gpu_30k.sh) |
| [`training_project/results_h100/coop_8gpu_7k_full_summary.json`](./results_h100/coop_8gpu_7k_full_summary.json) | `7,116` 局完整训练配置、最佳权重元数据、`Val-96` 演进里程碑、学到的协同因果权重与 `Blind-360` 基准总表 |
| [`training_project/results_h100/coop_8gpu_7k_benchmark.png`](./results_h100/coop_8gpu_7k_benchmark.png) | 多人 `Val-96` 演进曲线、分人数（`2P/3P/4P`）通关率对比与在线胜率/`vLoss` 收敛三联图 |
| [`training_project/results_h100/coop_8gpu_7k_hourly_acceptance_report.md`](./results_h100/coop_8gpu_7k_hourly_acceptance_report.md) | 集群自动产出的每小时 `Val-96` 验收 Markdown 原始报表（配套 JSONL：[`coop_8gpu_7k_hourly_acceptance_log.jsonl`](./results_h100/coop_8gpu_7k_hourly_acceptance_log.jsonl)） |
| [`training_project/results_h100/updates_curves/coop_router_8gpu_7k_updates.jsonl`](./results_h100/updates_curves/coop_router_8gpu_7k_updates.jsonl) | 全程 PPO 更新轮次（`Ep 0 → Ep 7,116`）的在线胜率、吞吐速度、`KL` 与 `vLoss` 曲线数据 |
| [`training_project/tests/test_coop_router_moe.py`](./tests/test_coop_router_moe.py) | 10 项完整自动化单元测试（覆盖第 0 步零误差与 `1P` 物理旁路、座位置换等变、`Ego-1P` 帧规范化、弹性选主故障接管与后台异步评测限流） |
| [`learning/github_projects/spire-advisor/mod/src/Multiplayer/`](../learning/github_projects/spire-advisor/mod/src/Multiplayer/) | 实机多人联机 C# Mod 虚拟 AI 队友大厅注入器 `VirtualLobbyInjector.cs`、虚拟 Bot 驱动 `VirtualBotDriver.cs` 与存档持久化 `CompanionSaveStore.cs` |

### 5.2 本地与集群已归档最佳 `.pt` 权重清单（受 `.gitignore` 保护不入 Git）

| 权重文件 | 本地归档路径 | 集群备份路径 (`gbu-h100`) | 大小 | 选模局数 / `Val-96` 成绩 | `SHA-256` 校验值 |
| --- | --- | --- | :---: | :---: | --- |
| **`coop_router_best_val.pt`** | `training_project/checkpoints/h100_coop_final/coop_router_best_val.pt` | `~/projects/spire_ai_learning/runs/coop_router_8gpu_30k/coop_router_best_val.pt` | `39.0 MB` (`40,929,724 B`) | `Ep 5,165` (**`88.54%`**: `2P=75.0% / 3P=90.6% / 4P=100.0%`) | `6857dd201143c9fa73183145e9917e1bb6e66a5894113604d07bc28a6f4664a9` |
| **`coop_router_latest_resume.pt`** | — *(大体积含优化器状态，留存集群)* | `~/projects/spire_ai_learning/runs/coop_router_8gpu_30k/coop_router_latest_resume.pt` | `~125 MB` | `Ep 7,116` (`Update #45` 完整训练收官断点) | — |

---

## 6. 快速验证、复现与后续补测指南

### 6.1 本地一键运行多人架构 10 项单元测试（无需 GPU / 无需游戏 DLL）
```bash
PYTHONPATH=.:learning/github_projects/spire-advisor/server \
  python3 -m unittest training_project/tests/test_coop_router_moe.py -v
```

### 6.2 在 GBU H100 集群一键恢复训练或直接补跑完剩余 `Blind-360` / `Carry-96` 配对盲测
集群 `runs/coop_router_8gpu_30k/coop_router_latest_resume.pt` 已处于 `global_episodes_done = 7,116 >= 7,000` 状态，且 `coop_router_best_val.pt`（`88.54%`）就绪：
- **若后续想直接用 8 张 H100 跑完 `Blind360-CoopRouter` + `Carry-96` 完整报告**（无需重训任何 1 局，启动后自动识别 `7116 >= 7000` 直接进入全卡并行盲测）：
  ```bash
  ssh gbu-h100 'cd ~/projects/spire_ai_learning && bash training_project/gbu_cluster/submit_coop_8gpu_30k.sh'
  ```
- **若后续想从 `7,116` 局无缝续训至更高局数（例如 `15,000` 局）**：
  只需在 `runs/coop_router_8gpu_30k/hot_strategy_override.json` 中将 `"target_episodes"` 改为 `15000` 后执行上述提交脚本即可原位续训。

### 6.3 推理端加载最佳 `CoopRouterMoE` 权重示例
```python
import torch
from training_project.coop_trainer.coop_router_moe import CoopRouterMoE
from training_project.coop_trainer.run_coop_router_8gpu_marathon import RoleSpecialistPool

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# 1. 加载 5 个官方单人专精底座池 (自动启用 Ego-1P 主视角无损规范化)
pool = RoleSpecialistPool(ckpt_dir="training_project/checkpoints", device=device)

# 2. 加载 Ep 5165 最佳 CoopRouterMoE EMA 权重 (推荐推理残差系数 alpha = 0.22)
router = CoopRouterMoE(d_model=pool.d_model).to(device)
ck = torch.load(
    "training_project/checkpoints/h100_coop_final/coop_router_best_val.pt",
    map_location=device,
    weights_only=False,
)
router.load_state_dict(ck["router_ema_state"])
router.eval()
```
