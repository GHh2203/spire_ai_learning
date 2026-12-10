# SpireAgent V2：三层时空记忆 + 多流派锚点预训练（Notebook 分步手搭版）

本目录是我们基于 **《杀戮尖塔 2》真实词表（721 张牌 / 318 个遗物 / 124 种怪）**，围绕 **故障机器人（Defect）** 从零一步步手搭新一代强化学习架构的工作区。

所有模块先在 Jupyter Notebook 中逐块搭建、打印张量并跑通实验，全部验证无误后再统一抽离为 `.py` 工程模块并对接 `SpireAdvisor` 实机推理协议。

---

## 4 步搭建蓝图

1. **[v2_01_static_knowledge_and_defect_sandbox.ipynb](./v2_01_static_knowledge_and_defect_sandbox.ipynb)**（✅ 已搭建并实测通过）
   - **全局静态知识底座（层级 1）**：解析 `spire-advisor/vocab/` 中的真实 `vocab.json` 与 `catalog.json`，建立按需调取的静态图鉴特征库（不重复消耗每帧算力）。
   - **故障机器人多流派沙盒（双轨兼容真实 Vocab ID）**：100% 使用真实 STS2 编号还原充能球队列（电球/冰球）、集中（Focus）、扩容（Capacitor）、**冰淇淋（`ICE_CREAM=125` 跨回合囤费）**、**风暴（`TEMPEST=624` X 费产电）**、**特斯拉电圈（`TESLA_COIL=626` 引爆全场电球）**、零费爪击流，以及带固定技能循环的精英与 Boss。
   - **三层状态打包器（`World / Macro / Micro`）**：把状态清晰切分为「全局按需图鉴 + 当局历史/当前 + 回合内敌我历史/当前」，并现场对比“伏笔打法”与“终端协同打法”。

2. **`v2_02_seeded_sandbox_anchor_pretraining.ipynb`**（下一步搭建）
   - **强制核心命题沙盒预训练**：锁死【冰淇淋+风暴】、【扩容+电圈】、【冰球集中】、【均卡过渡】4 套命题，在对应层数预算下预训练并聚类出各精英/Boss 的**多流派获胜锚点向量 $Z^*_k$ 与最低安全血线 $HP^*_k$**。

3. **`v2_03_dual_clock_gru_and_future_predictor.ipynb`**（第 3 步搭建）
   - **双时钟记忆（慢时钟 Macro-GRU + 快时钟 Micro-GRU）+ 未来世界模型预测反哺（Predict-then-Act）**：显式预测“下回合开局继承能量、电球被动总伤、受击掉血”，拼回策略头并用 MaskablePPO 训练，彻底消灭“有冰淇淋还乱花光能量”等局内伏笔。

4. **`v2_04_progressive_climb_and_advisor_export.ipynb`**（第 4 步收官）
   - **整幕爬塔动态锚点导航与流派转型**：按层数距离逐步放大目标锚点权重，指导抓牌、路线避战与商店消费；最后一键导出为模块化 `.py` 工程并兼容 `SpireAdvisor` 接口。
