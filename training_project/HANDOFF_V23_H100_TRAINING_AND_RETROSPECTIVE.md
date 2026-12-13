# 《杀戮尖塔 2》V2.3 全 5 角色 H100 深度微调、盲测复盘与工程交接手册

> **交接日期**：2026-12-13  
> **目标游戏与基准版本**：*Slay the Spire 2* `v0.115.0`（标准单人 进阶 10 / `Ascension 10`，100% 玩家公开视野 Fair-Play）  
> **底座模型**：官方最新发布 [`SpireNet v2.2`](https://github.com/YuuLuo/spirenet/releases/tag/v2.2)（`1207` 专精控制架构 EMA 权重，`reset_flags = 134216475`）  
> **算力平台**：大湾区大学高性能计算集群 2（`NV_H100` 分区，5 × `NVIDIA H100 80GB HBM3` 并行专精训练，累计训练 **`32,398` 局**）

---

## 1. 项目概览与核心完成事项

本阶段工程在 `SpireAdvisor v1.9.0` / `SpireNet v2.2` 最新推理与编码底座之上，完成了**全 5 个核心官方角色（`DEFECT`、`IRONCLAD`、`SILENT`、`REGENT`、`NECROBINDER`）**的端到端强化学习微调、在线搜索蒸馏、严格零数据泄露盲测以及独立实机 Mod 权重导出：

1. **严格零数据泄露的数据集与随机种子隔离**：
   - 将官方 `eval/panels/` 下全角色全部 **`8,400` 个基准种子**（`dev1000 + blind1000`）外加本工程各角色划分的 `210` 种子（`80 Train / 50 Val / 80 Blind Test`，两两交集为 `0`）全部物理列入随机训练禁用表（`UnlimitedFreshSeedStream`）。
   - 训练全程仅使用实时生成的全新 12 位随机种子（`82%` 全新随机种子 + `18%` 训练中途自发掘败局难例池 `hard_loss_ring` 重放），**`Test-80` 盲测集在训练与选模阶段零接触**。
2. **两阶段累计 `32,398` 局 H100 深度训练与里程碑盲测对比**：
   - **Stage-1（`~8h`，约 `1,760 ~ 2,284` 局/角色）**与 **Stage-2（累计 `24h` 训练窗，收官 `5,602 ~ 7,040` 局/角色）**均完成同种子配对盲测归档。
3. **100% 兼容实机 `SpireAdvisor` Mod 的独立 `.pt` 权重导出**：
   - 通过顶层 Transformer 微解冻与在线 `ExIt` 搜索蒸馏，将策略改进直接写回原版 `SpireNet` 主干参数结构，导出可通过 `torch.load(..., weights_only=True)` 直接热加载的 `<CHAR>-v23-h100-distilled-ema.pt`。

![5角色零泄露盲测对比与总览](./results_h100/v23_h100_5chars_benchmark.png)

---

## 2. 三大技术支柱架构说明（特征提取 · 神经网络 · 强化学习）

### 2.1 特征提取层（`extract_v23_step_features`）
在原版 `SpireNet` 的 34 张二进制公开观测表（含 `PublicInputsV2`、`Calc5`、`Calc6` 算伤预演与职业专属控制表）基础上，显式构建了三组高层宏观与因果特征（代码见 [`v2_trainer/v23_macro_shaped_adapter.py`](./v2_trainer/v23_macro_shaped_adapter.py)）：

- **40 维全局/当局宏观特征 `macro_ctx`**：
  - `[0..23]`：层数进度、幕数、当前血率、最大生命、对数金币、真实牌组厚度、升级率、距 Boss 紧迫度、诅咒压力、药水槽饱满度、超出动态上限 `K_eff` 的膨胀度、核心成长组件数、当前决策场景类型、底座 `P(Win)` 以及 **5 大流派锚点软归属概率 `arch_probs`**；
  - `[24..35]`：**本幕守关 Boss 身份 12 维精确独热编码**（直接读取 `G.BOSS_ENCOUNTER` 与 A10 第三幕双 Boss `G.SECOND_BOSS_ENCOUNTER`，覆盖全部 12 个 STS2 官方守关 Boss）；
  - `[36..37]`：**近期战损趋势**（`EpisodeTrendTracker` 追踪近 3 层净血量斜率 `hp_delta_3fl` 与战斗均损指数移动平均 `combat_loss_ema`，并在 `fork` 搜索时完整快照克隆保证前缀等价）；
  - `[38..39]`：**当前位置前方整幕最大可达火堆数与商店数**。
- **12 维回合内微操态势 `micro_evt`**：战斗标志、回合数、当前能量、手牌数、护甲、怪物总血量威胁度、存活敌人数、当前血率、预计来袭净伤害比、Boss 紧迫度、底座 `P(Win)` 及**濒死危机豁免标志 `is_lethal_crisis`**。
- **28 维逐合法动作特征 `act_feats`**：
  - `[0..17]`：底座策略先验概率、相对对数概率差、Top-1 指示位、动作动词类型、卡牌升级/费用、与当前流派的协同增益 `syn`、扣除同名冗余后的净协同度、以及 **`Verb.TRAVEL` 选路步的整幕地图 DAG 前瞻（`compute_map_dag_lookahead` 精确动态规划求每个候选节点到 Boss 前的可达火堆上限、商店上限、必经精英下限）**；
  - `[18..27]`：**10 维可解释因果风险/收益直连槽 `CAUSAL_FEATURE_NAMES`**（重度诅咒获取、普通诅咒获取、删诅咒、非 Boss 安全血量耗药、Boss 前补药、超上限冗余抓牌、超上限跳过抓牌、二三幕残血闯精英、带诅咒/高金币/缺药水选商店路线、残血/持续掉血选多火堆路线）。

### 2.2 神经网络架构（主干高层微解冻 + 双时钟记忆残差适配器）
1. **`SpireNet` 主干高层微解冻（`configure_trunk_top_unfreeze`）**：
   - `DEFECT` 为 `12` 层 Transformer（`27.86M` 参数），其余 4 个角色为 `8` 层 Transformer（`20.35M ~ 20.43M` 参数），`d_model = 384`。
   - 冻结底层词表 Embedding 与前序特征提取层，仅解冻**顶层 2 个 Transformer Block + 最终归一化层 + 指针动作头 (`pointer_head`) 与胜率/价值辅助头**（每角色解冻 `4,800,822` 参数，主干学习率 `1.0e-5`，2,000 局后自动温和衰减 `×0.55`）。
   - 同时保留一份完全冻结的原版 `teacher_net` 作为 KL 散度信任域锚点，防止长程微调灾难性遗忘。
2. **`V23MacroShapedAdapter` 双时钟适配器**：
   - 包含仅在宏观决策步更新的 `macro_gru`、每步更新的 `micro_gru`、`Predict-then-Act` 下一步状态预测头 `future_head`，以及零初始化的动作残差头与 10 维因果线性直连层（第 0 步与官方原版输出逐比特严格一致 `max_logit_diff == 0.0`）。

### 2.3 强化学习、势函数塑形与在线 `ExIt` 搜索蒸馏
1. **五项宏观势函数奖励塑形（`V23RewardShapingConfig`）**：
   - **分级诅咒势函数**：重度诅咒（`NORMALITY`、`REGRET`、`GREED` 等）`-0.12`，普通诅咒 `-0.045`；多诅咒或幕末（`act_floor >= 12`）`×1.5` 放大；商店/事件删诅咒通过势函数差值自动返还正向奖励。
   - **Boss 前留药水势函数 + 濒死豁免**：幕末与第三幕双 Boss 前持有药水赋予高势能；非 Boss 战安全血量喝药扣分，但**濒死危机（`HP < 30%` 或当回合预计战后血量 `<= 16 HP`）完全免罚（`0` 扣分）**。
   - **`K = 35` 精简通关平方奖 + 动态软上限 `K_eff`**：仅在通关（`WIN`）时按 `+0.006 * min(12, max(0, 35 - d))^2` 奖励精简牌组；局中按过牌引擎与核心成长组件数动态浮动 `K_eff ∈ [33, 39]`，并对非可堆叠核心牌（豁免 `CLAW`、`ANGER`、`BLADE_DANCE`、`SOVEREIGN_BLADE`、`SOUL` 等）的 `>=3` 张重复抓取施加惩罚。
   - **仅保留第一幕（Act 1）精英击杀奖励（`+0.025`）**，第二、三幕精英额外奖励严格设为 `0.0`。
   - **温和战损与辅助系数**：`hp_coef = 0.025`，`vf_coef = 0.08`，`fut_coef = 0.08`，`kl_coef = 0.035`。
2. **分场景非退火探索熵**：
   - 构筑/选路/商店/事件宏观步保持常驻高探索熵 **`macro_ent_coef = 0.018`（全程不退火）**，持续探索多元流派抓牌；
   - 战斗出牌微操步保持稳健低熵 **`combat_ent_coef = 0.004`**，避免精细算血回合手滑。
3. **在线 Linux `fork(2)` `Boss-CVaR` 专家迭代蒸馏（`Online ExIt`）**：
   - 训练中自动捕获 Boss 战高压危机前缀，每隔 3 轮 PPO 更新启动平行宇宙 `MODE_RESAMPLE` 重采样搜索（最大化最差 `50%` 抽牌宇宙的条件风险价值 `CVaR`），将搜索得到的保底最优动作分布通过交叉熵（`exit_distill_coef = 0.25`）实时蒸馏进主干顶层与适配器（5 角色累计采集 **`1,871` 条** Boss 危机搜索样本，发现并蒸馏 **`92` 次** 关键翻盘纠偏动作）。

---

## 3. 全 5 角色训练与零泄露盲测完整客观数据

### 3.1 口径与统计严谨性说明
- **训练滚动胜率（`roll100`）≠ 评测胜率**：训练流采用高熵随机抽样探索（非 `argmax` 最优动作），且固定掺入 `18%` 历史败局难例重放（`hard_loss_ring`），因此训练日志中的滚动胜率（`82% ~ 95%`）天然低于贪心推理胜率。
- **同种子同口径评测**：下方评测全部采用确定性贪心推理（无探索噪声），在同一套零泄露 `Val-50`（每角色 50 局，共 250 局）与 `Test-80`（每角色 80 局，共 400 局）面板上与官方 `SpireNet v2.2` 原版权重逐局配对测试。
- **样本量客观边界**：单角色 `80` 局盲测的二项标准误差约为 `±2.5% ~ 3.5%`（5 角色 `400` 局总面板标准误差约 `±1.2%`）。在 `400` 局纯网络无搜索配对盲测中，Stage-2 模型共**新救活官方败局 `20` 局、回退 `11` 局（净增 `+9` 局，`91.25% → 93.50%`）**，单侧精确 McNemar 检验 `p = 0.0748`（呈正向提升趋势，若需 `<1%` 窄置信区间，后续可在官方 `5 × 1,000` 局 `blind1000` 全量面板上做千局级终测）。

### 3.2 五角色 `Val-50` 与 `Test-80` 阶段演进总表

| 角色 | 收官训练局数 *(唯一新种子 / 难例翻盘)* | `Val-50` 验证集 *(官方 `v2.2` → Stage-2)* | `Test-80` 官方 `v2.2` 纯网络 (`Arm A`) | `Test-80` Stage-1 (~2.2k 局) 纯网络 / +搜索 | **`Test-80` Stage-2 (~7k 局收官) 纯网络 (`Arm B`)** | **`Test-80` Stage-2 + `Boss-CVaR` (`Arm C`)** | Stage-2 纯网络 vs 官方逐局配对 *(救活 / 回退 / 净增)* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SILENT`** (静默猎手) | `5,602` *(4,660 / 518)* | `49/50` → **`49/50`** (`98.0%`) | `73/80` (`91.25%`) | `75/80` / `75/80` (`93.75%`) | **`76/80` (`95.00%`)** | **`76/80` (`95.00%`)** | 救活 `4` / 回退 `1` (**`+3` 局**) |
| **`DEFECT`** (故障机器人) | `6,976` *(5,781 / 646)* | `47/50` → **`50/50`** (`100%`) | `74/80` (`92.50%`) | `77/80` / `77/80` (`96.25%`) | **`76/80` (`95.00%`)** | **`76/80` (`95.00%`)** | 救活 `4` / 回退 `2` (**`+2` 局**) |
| **`REGENT`** (储君) | `6,265` *(5,163 / 592)* | `50/50` → **`49/50`** (`98.0%`) | `74/80` (`92.50%`) | `78/80` / `78/80` (`97.50%`) | **`76/80` (`95.00%`)** | **`76/80` (`95.00%`)** | 救活 `4` / 回退 `2` (**`+2` 局**) |
| **`NECROBINDER`** (亡灵契约师) | `6,515` *(5,407 / 538)* | `42/50` → **`49/50`** (`98.0%`) | `70/80` (`87.50%`) | `72/80` / `72/80` (`90.00%`) | **`73/80` (`91.25%`)** | **`73/80` (`91.25%`)** | 救活 `5` / 回退 `2` (**`+3` 局**) |
| **`IRONCLAD`** (铁甲战士) | `7,040` *(5,777 / 635)* | `47/50` → **`50/50`** (`100%`) | `74/80` (`92.50%`) | `70/80` / `74/80` (`87.5%/92.5%`) | **`73/80` (`91.25%`)** | **`73/80` (`91.25%`)** | 救活 `3` / 回退 `4` (**`-1` 局**) |
| **5 角色合计** | **`32,398` 局** | `235/250` (`94.00%`) → **`247/250` (`98.80%`)** | **`365/400` (`91.25%`)** | `372/400` (`93.00%`) / `376/400` (`94.00%`) | **`374/400` (`93.50%`)** | **`374/400` (`93.50%`)** | **救活 `20` / 回退 `11` (`+9` 局)** |

---

## 4. 深度实验复盘：有效经验与战士（`IRONCLAD`）指标冲突分析

### 4.1 已验证非常有效的三项设计
1. **在线 `ExIt` 搜索蒸馏成功把“慢思考”内化进了“0ms 纯网络直推”**：
   - 在 Stage-1（`~2,200` 局）时，纯网络 `Arm B` 为 `372/400`，需要外挂 `Arm C` 在线 `Boss-CVaR` 搜索才能提到 `376/400`（`+4` 局差值）；
   - 到 Stage-2（`~7,000` 局、累计蒸馏 `1,871` 条 Boss 危机搜索样本）后，**纯网络 `Arm B` 直接升至 `374/400`，与外挂在线搜索的 `Arm C`（`374/400`）完全持平**——说明推理时无需开启耗时的多进程搜索，单靠导出的 `.pt` 纯网络即可获得全部危机处理收益。
2. **定期验证门控（`bestgate`）有效防止了强化学习后期策略震荡**：
   - 5 个角色中有 4 个角色（`DEFECT`、`SILENT`、`REGENT`、`NECROBINDER`）最终在 `Val-50` 上胜出的候选均为周期门控锁存的 `bestgate_a0.85`。典型如 `NECROBINDER` 在后期在线 EMA 出现波动（`Val-50` `43~45/50`），但 `Ep 5,346` 锁存的 `bestgate_a0.85` 达到了 `49/50 (98%)`，并在未见过的 `Test-80` 上稳步从 `70 → 72 → 73/80` 爬升。
3. **循环型/精简型角色（`SILENT`、`DEFECT`、`REGENT`、`NECROBINDER`）全面受益于控诅咒、留药水与防膨胀塑形**：
   - 这 4 个角色在 `Test-80` 纯网络盲测上**全部高于官方 `v2.2` 基线**（4 角色合计 `291/320 = 90.94%` → **`301/320 = 94.06%`**，净赢 `+10` 局）。

### 4.2 核心问题复盘：为什么唯独铁甲战士（`IRONCLAD`）在 `Val-50` 满分（`50/50`），但在 `Test-80` 上出现“救 3 局、退 4 局”（`74 → 73/80`）？

结合训练统计与学习到的因果权重（`IRONCLAD` 赢局平均卡组被压至全角色最薄的 **`32.8` 张，`67%` 的赢局 `<35` 张**，因果权重 `severe_curse_gain = -0.0469`、`act23_wounded_elite = -0.0201`、`wounded_rest_route = +0.0158`），定位出两条**全角色统一指标与战士职业机制的直接冲突**：

1. **烧牌/消耗体系（`CORRUPTION` 腐化 + `DARK_EMBRACE` 黑暗之拥 + `FEEL_NO_PAIN` 无痛 + `FIEND_FIRE` / `DEAD_BRANCH`）与 `K=35` 精简卡组平方奖冲突**：
   - 其他角色的牌组以循环为主，越薄越快；但战士一旦成型 `腐化` 烧牌体系，普通技能牌本质上是 **`0 费护甲 + 抽牌 + 叠甲的一次性消耗燃料`**。
   - 高胜率腐化战士需要抓到 **`38 ~ 48` 张厚牌组** 储备充足技能燃料，才能打穿 A10 第三幕双 Boss 连战；而统一的 `K=35` 通关平方大奖（最高 `+0.864`）与 `K_eff` 膨胀惩罚强烈诱导战士压薄卡组（`67%` 赢局 `<35` 张），导致长线双 Boss 战容易烧干技能“断油”。
2. **卖血抢节奏与高续航机制（`BURNING_BLOOD` 燃烧之血每战回 6 血、`OFFERING` 祭品、`BLOODLETTING` 放血、`HEMOKINESIS` 御血术、`RED_SKULL` 红头骨 `<50%` 血加力量、`MEAT_ON_THE_BONE` 肉块）与统一残血避战阈值冲突**：
   - 当前路线特征对全角色统一使用 `hp_ratio < 0.72` 标记二三幕精英高危、`hp_ratio < 0.62`（或近 3 层掉血 `>18%`）引导去火堆休息，且二三幕精英奖励为 `0`。
   - 对无回复角色 `55%` 血量确属残血，但对自带 `燃烧之血` 和卖血牌的战士而言，**`45% ~ 65%` 血量是把血量转化为费用/升级/遗物滚雪球的正常作业区间**。套用脆皮角色的残血阈值会让战士在火堆过度倾向睡觉而非敲牌升级（Smith），并少踩原本能滚起雪球的精英路线。

### 4.3 下一阶段（`V2.4`）针对性优化路线图
1. **职业机制感知的动态卡组豁免（`Exhaust-Fuel Exemption`）**：
   - 当牌组持有 `CORRUPTION` 或 `>=2` 件消耗核心（`DARK_EMBRACE` / `FEEL_NO_PAIN` / `DEAD_BRANCH` / `FIEND_FIRE` / `ASHEN_STRIKE`）时，抓取 `Skill` 技能牌豁免膨胀惩罚，且结算 `K=35` 奖励时按**“剔除可消耗技能燃料后的永久循环底牌数”**折算。
2. **续航折算等效血线（`Effective HP Ratio`）**：
   - 将 `BURNING_BLOOD (+6)`、`BLACK_BLOOD (+12)`、`MEAT_ON_THE_BONE`、`REAPER`、`RED_SKULL` 折算进安全血线，把战士触发保守休息/避战的阈值从 `72% / 62%` 下调至 `55% / 45%`，并将局内主动打出的自残牌扣血从负面战损 EMA 中剥离。
3. **“训练—评测”完全物理分离的异步 Sidecar 架构**：
   - 训练卡关闭进程内周期评测、仅做原子快照落盘（`.tmp -> .pt`），单开 1 个轻量异步评测作业轮询里程碑快照跑 `Val-50 + Test-80 / blind1000`，实现训练 0 停顿与高频盲测曲线监控。

---

## 5. 代码、数据与本地权重交付清单（交接索引）

### 5.1 GitHub 仓库已提交核心代码与评测数据（均不含大体积 `.pt`）

| 路径 | 用途说明 |
| --- | --- |
| [`training_project/v2_trainer/v23_macro_shaped_adapter.py`](./v2_trainer/v23_macro_shaped_adapter.py) | 全 5 角色流派/成长/过牌词表、整幕地图 DAG 前瞻、12 Boss 独热与掉血趋势追踪器、`V23MacroShapedAdapter`、五项势函数回报、分场景高构筑熵、主干高层微解冻与 `ExIt` 联合更新核心 |
| [`training_project/v2_trainer/run_v23_marathon_5000.py`](./v2_trainer/run_v23_marathon_5000.py) | H100 多宿主并发强化学习训练主程序（支持断点无重复种子续训、自动里程碑归档、`Val-50` 5 候选选模、`Test-80` 盲测与独立 Mod `.pt` 权重导出） |
| [`training_project/v2_trainer/v22_eval_and_search_core.py`](./v2_trainer/v22_eval_and_search_core.py) | 多角色确定性面板评测器与基于 Linux `fork(2)` 的 `Boss-CVaR` 平行宇宙重采样搜索引擎（含 `60s/45s` 套接字超时保护与异常安全回退） |
| [`training_project/v2_trainer/finish_selected_final_eval.py`](./v2_trainer/finish_selected_final_eval.py) | 从已选定 `v23_<char>_selected_final.pt` 与缓存 `val50_*.jsonl` 直接补跑/复核 `Test-80 (Arm B + Arm C)` 的独立评测工具 |
| [`training_project/v2_trainer/build_strict_dataset_splits.py`](./v2_trainer/build_strict_dataset_splits.py) | 严格零重叠 `80 Train / 50 Val / 80 Blind Test` 种子划分生成器（配置见 `training_project/configs/*_a10_210_splits.json`） |
| [`training_project/gbu_cluster/`](./gbu_cluster/) | 大湾区大学 H100 集群一键环境部署、代码同步、5 角色批量 Slurm 提交（`--exclude=gpuh01 --cpus-per-task=10 --mem=64G`）与实时进度看板脚本 `check_5chars_h100_progress.py` |
| [`training_project/results_h100/v23_h100_5chars_full_summary.json`](./results_h100/v23_h100_5chars_full_summary.json) | 全 5 角色 Stage-1 & Stage-2 汇总指标、选模结果、McNemar 统计与学到的因果权重总表 |
| [`training_project/results_h100/v23_h100_<char>_blind80_report.json`](./results_h100/) | 各角色 Stage-2 收官完整盲测报告（同目录另存 Stage-1 `ep1760..2284` 与 Stage-2 `ep5602..7040` 分阶段归档 JSON） |
| [`training_project/results_h100/updates_curves/v23_<char>_updates.jsonl`](./results_h100/updates_curves/) | 全 5 角色从第 1 轮更新至收官（约 175~220 轮 PPO 更新）的完整训练指标曲线日志 |
| [`training_project/tests/test_v2_trainer_and_extensions.py`](./tests/test_v2_trainer_and_extensions.py) | 10 项端到端自动化单元测试（覆盖第 0 步零误差等价性、势函数塑形、CVaR 搜索、多人座位对称与开放词表零样本投影） |

### 5.2 本地已拉回的最终 `.pt` 模型权重清单（受 `.gitignore` 保护不上传 Git）

所有最终权重均已从 `gbu-h100` 同步保存在本机目录 `training_project/checkpoints/h100_v23_final/`（远端集群备份位于 `gbu-h100:~/projects/spire_ai_learning/runs/v23_h100_<char>/`）：

| 角色 | 实机 `SpireAdvisor` Mod 独立权重文件名 | 大小 | `SHA-256` 校验值 | 配套完整适配器+主干包 |
| --- | --- | :---: | --- | --- |
| **`DEFECT`** | `DEFECT-v23-h100-distilled-ema.pt` | `106 MB` | `d37f92e85407c91ba0c7d4e306e49782f5d783869c979907bae5c8897c4c673b` | `v23_defect_selected_final.pt` (`19 MB`) |
| **`IRONCLAD`** | `IRONCLAD-v23-h100-distilled-ema.pt` | `78 MB` | `853d8c97afe250f0700fb199e7ba6711ba2dacef1df112e4dbf844dccb1605a3` | `v23_ironclad_selected_final.pt` (`19 MB`) |
| **`SILENT`** | `SILENT-v23-h100-distilled-ema.pt` | `78 MB` | `4ac98b651d2ab1ddfe3584d7b602113ffce149703881996405baa62ee05af621` | `v23_silent_selected_final.pt` (`19 MB`) |
| **`REGENT`** | `REGENT-v23-h100-distilled-ema.pt` | `78 MB` | `21ab84c593e39c3198232e7fa8a03ee8667fbb47a00bfa7903259673fbf32b78` | `v23_regent_selected_final.pt` (`19 MB`) |
| **`NECROBINDER`** | `NECROBINDER-v23-h100-distilled-ema.pt` | `78 MB` | `0c8c81902a20a0993eb0777e9a38efd3bb475b3a8853b5ea198e20fab89fc4a9` | `v23_necrobinder_selected_final.pt` (`19 MB`) |

---

## 6. 快速复现与实机部署指南

### 6.1 将微调蒸馏权重放入真实《杀戮尖塔 2》`SpireAdvisor` Mod 使用
1. 启动已安装 **SpireAdvisor v1.8.0 / v1.9.0+** 的《杀戮尖塔 2》（`v0.114.0` 或 `v0.115.0`）；
2. 点击游戏内 HUD 面板上的 **`📂 打开模型目录`**（Windows 默认路径 `%LOCALAPPDATA%\SpireAdvisor\models\`，macOS 默认路径 `~/Library/Application Support/SpireAdvisor/models/`）；
3. 将 `training_project/checkpoints/h100_v23_final/*-v23-h100-distilled-ema.pt` 放入该目录（建议每个角色只保留一个标准模式 `.pt` 文件，或在 `F11` 设置面板中手动指定对应权重），无需重启游戏即可热切换自动生效。

### 6.2 本地运行自动化单元测试
```bash
python3 -m unittest training_project/tests/test_v2_trainer_and_extensions.py
```

### 6.3 在 GBU H100 集群复现训练或复核盲测
```bash
# 1. 查看集群 5 角色汇总面板
ssh gbu-h100 'cd ~/projects/spire_ai_learning && .env-cuda/bin/python training_project/gbu_cluster/check_5chars_h100_progress.py'

# 2. 批量提交全 5 角色 H100 训练 + 终局盲测作业 (注意保持 --exclude=gpuh01, 单卡上限 --cpus-per-task=10 --mem=64G)
ssh gbu-h100 'cd ~/projects/spire_ai_learning && bash training_project/gbu_cluster/submit_5chars_h100_deep.sh'

# 3. 对任意角色已保存的 selected_final.pt 单独复核 Test-80 (Arm B + Arm C) 盲测
ssh gbu-h100 'cd ~/projects/spire_ai_learning && .env-cuda/bin/python training_project/v2_trainer/finish_selected_final_eval.py \
  --character SILENT \
  --splits training_project/configs/silent_a10_210_splits.json \
  --checkpoint training_project/checkpoints/SILENT-s59r4-h18-v244774-ema.pt \
  --out-dir runs/v23_h100_silent \
  --dotnet $HOME/.dotnet9/dotnet \
  --host-dll $PWD/spire_host_linux/release/SpireHost.dll \
  --game-dir $PWD/spire_host_linux/game \
  --device cuda'
```
