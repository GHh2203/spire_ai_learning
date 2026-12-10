# SpireAgent V2：三层时空记忆 + 多流派锚点预训练（Notebook 分步手搭版）

本目录是我们基于 **《杀戮尖塔 2》真实词表（721 张牌 / 318 个遗物 / 124 种怪）**，围绕 **故障机器人（Defect）** 从零一步步手搭新一代强化学习架构的工作区。

所有模块先在 Jupyter Notebook 中逐块搭建、打印张量并跑通实验，全部验证无误后再统一抽离为 `.py` 工程模块并对接 `SpireAdvisor` 实机推理协议。

---

## 4 步搭建蓝图

1. **[v2_01_static_knowledge_and_defect_sandbox.ipynb](./v2_01_static_knowledge_and_defect_sandbox.ipynb)**（✅ 已搭建并实测通过）
   - **全局静态知识底座（层级 1）**：解析 `spire-advisor/vocab/` 中的真实 `vocab.json` 与 `catalog.json`，建立按需调取的静态图鉴特征库（不重复消耗每帧算力）。
   - **故障机器人多流派沙盒（双轨兼容真实 Vocab ID）**：100% 使用真实 STS2 编号还原充能球队列（电球/冰球）、集中（Focus）、扩容（Capacitor）、**冰淇淋（`ICE_CREAM=125` 跨回合囤费）**、**风暴（`TEMPEST=624` X 费产电）**、**特斯拉电圈（`TESLA_COIL=626` 引爆全场电球）**、零费爪击流，以及带固定技能循环的精英与 Boss。
   - **三层状态打包器（`World / Macro / Micro`）**：把状态清晰切分为「全局按需图鉴 + 当局历史/当前 + 回合内敌我历史/当前」，并现场对比“伏笔打法”与“终端协同打法”。

2. **[v2_02_synergy_matrix_and_archetype_discovery.ipynb](./v2_02_synergy_matrix_and_archetype_discovery.ipynb)**（✅ 已搭建并实测通过）
   - **零硬编码静态语义提取（SVD）**：自动解析 `catalog.json` 中全游戏 721 张牌 + 318 个遗物的 `[gold]` 官方机制标签与 `var_class`，压缩为 32 维稠密语义空间。
   - **4,500 场蒙特卡洛海选 + 二阶 Shapley 协同增益矩阵**：使用零卡牌名硬编码的 1 步物理前瞻战斗器，1.6 秒跑完 4,500 场 Boss 战，自动算出 `24 × 24` 协同增益热力图（全自动挖出 `黑球+冰川`、`黑球+双发/多重释放`、`冰球+集中`、`爪击+冰川` 等跨机制化学反应）。
   - **谱聚类自动流派发现器 & 软检索路由**：用归一化拉普拉斯谱聚类全自动划分 5 大终端流派，提炼导出 `defect_anchors_v2.pt`，并实测验证“拿到万物一心自动首选爪击、拿到扩容电球自动首选特斯拉电圈”的零规则注意力路由！

3. **[v2_03_dual_clock_gru_and_future_predictor.ipynb](./v2_03_dual_clock_gru_and_future_predictor.ipynb)**（✅ 已搭建并实测通过）
   - **双时钟记忆（慢时钟 `Macro-GRU` + 快时钟 `Micro-GRU`）+ 未来世界模型预测反哺（`Predict-then-Act`）**：显式预测 `[停手掉血, 下回合继承能量, 球被动伤害, Boss下回合44伤死光概率]` 并拼回策略头，采用序列截断反向传播（Truncated BPTT）与 MaskablePPO 联合训练。
   - **青铜自动机同意图周期（POMDP）消融实测**：在前 3 回合画面意图完全相同（均为 13 伤）的盲测中，`Ours-V2` 在第 1、2 回合预测死光概率 `0.0%` 全力铺电球，第 3 回合精准拉响 **`96.3%` 死光预警**提前转铺冰球保命，独立 200 局盲测胜率（`54.0%` vs `47.5%`）与剩余血量全面胜出！

4. **[v2_04_progressive_climb_and_advisor_export.ipynb](./v2_04_progressive_climb_and_advisor_export.ipynb)**（✅ 已搭建并实测通过）
   - **整幕 16 层爬塔动态锚点导航与流派转型**：按层数距离逐步放大目标锚点权重，指导抓牌、精英分岔口避战、商店删基础打击与营火规划；200 局整幕盲测通关率从传统无锚点策略的 `27.0%` 飙升至 **`63.5%`（提升 2.35 倍）**，且均匀覆盖多套不同核心流派！
   - **模块化工程导出**：全套验证代码已正式抽离为项目根目录下的 [`../spire_v2/`](../spire_v2/) 标准 Python 工程包。

5. **[v2_05_spireadvisor_architecture_benchmark.ipynb](./v2_05_spireadvisor_architecture_benchmark.ipynb)**（✅ 同架构硬核 Benchmark）
   - **直接在 `SpireAdvisor` 原版 `SpireNet` Entity Transformer 上挂载零门控残差增强（`EnhancedSpireNetV2`）**：100% 走原版 16 表二进制 `OBS Frame` → `parse_frame` → `Tokenizer` → `SpireNet` 流水线。
   - 验证初始化 `max_logit_diff == 0.0`（支持无损热加载官方 `.pt` 权重），并在完全相同的主干与 PPO 预算下与原版 `SpireNet` 正面跑分对比！

6. **[v2_06_route_b_full_sts2_simulator.ipynb](./v2_06_route_b_full_sts2_simulator.ipynb)**（✅ 路线 B：577 卡完整《杀戮尖塔 2》全局模拟环境微调与评测）
   - 基于精简导入的纯 Python 全局模拟器 [`../learning/github_projects/sts2-full-sim/`](../learning/github_projects/sts2-full-sim/)（577 张牌、290 遗物、121 怪、三幕全阶段 157 维动作空间），无需 `sts2.dll` 即可在本机 Mac 直接运行完整三幕爬塔。
   - 演示从同一份预训练基线权重分叉微调：对比原版架构继续微调 vs 挂载 V2（自动语义库 + 多流派选牌锚点 + 快慢双时钟 GRU + 自监督未来预测头）微调后的盲测爬塔表现！
