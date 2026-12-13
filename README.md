# spire_ai_learning

## SpireMate · 尖塔搭子

[工坊客户端和外部服务](workshop/README.md) · [产品需求](idea/04_spiremate_product_requirements.md) · [Windows 开发](windows/README.md) · [测试记录](windows/PLAYTEST.md)

SpireMate 为《杀戮尖塔 2》提供私人聊天、队伍频道和 AI 陪玩。游戏内的 C# 客户端连接独立运行的本机 CPU 服务。此目录提供源码和权重校验清单，个人模型、聊天数据与密钥不随本次提交发布。

## 学习与训练


《杀戮尖塔 2》（Slay the Spire 2）强化学习（RL）与 AI Mod 零基础实战学习仓库。

本项目以 **AlphaDefect** 与 **SpireNet / SpireAdvisor** 为核心参考，记录从零 Python 基础起步，逐步掌握强化学习核心原理、无头模拟器对接、PPO 模型训练、本地推理服务与实机 C# Mod 联调的全过程，并持续沉淀论文阅读笔记、开源项目拆解与自己的改进思路。

- 当前分支：`learn`

---

## 目录结构

```text
spire_ai_learning/
├── README.md                          # 项目总览
├── learning/                          # 学习与调研资料
│   ├── README.md                      # 学习模块导航
│   ├── notebooks/                     # 7 阶段零基础可运行实战与真实源码解剖 Notebook
│   │   ├── 01_stage1_basics_and_mini_spire.ipynb
│   │   ├── 02_stage2_headless_simulator_and_env.ipynb
│   │   ├── 03_stage3_rl_brain_and_ppo_training.ipynb
│   │   ├── 04_stage4_local_inference_server.ipynb
│   │   ├── 05_stage5_in_game_mod_integration.ipynb
│   │   ├── 06_spirenet_real_code_xray.ipynb
│   │   ├── 07_three_pillars_complete_anatomy.ipynb
│   │   ├── mini_spire_env.py
│   │   └── ppo_model.py
│   ├── deep_dive/                     # 三大支柱（特征提取/神经网络/强化学习）全景词典与解剖图
│   │   ├── 00_spirenet_three_pillars_bible.md
│   │   └── three_pillars_anatomy.png
│   ├── papers/                        # 相关强化学习与杀戮尖塔 AI 论文整理
│   │   └── README.md
│   └── github_projects/               # 社区开源模拟器、RL 框架与实机 Mod 导航
│       ├── README.md
│       ├── spire-advisor/             # SpireAdvisor 精简可复现源码（含 server/ mod/ vocab/）
│       └── sts2-full-sim/             # 路线B：纯 Python 577卡完整三幕《杀戮尖塔2》全局模拟器 (零DLL依赖)
├── idea/                              # 架构设计、99%+ 胜率路线图与多生态拓展方案
│   ├── README.md
│   ├── 01_hierarchical_temporal_anchor_architecture.md
│   ├── 02_99_winrate_coop_and_open_mod_roadmap.md
│   └── improvements_and_ideas.md
├── training_project/                  # 【完整工业级训练与评测工程】H100 5角色微调 + 8×H100 多人Co-op联合训练 + 5070Ti 部署
│   ├── HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md # 2~4人多角色Co-op Router (8×H100, 7116局) 训练结果与工程交接手册
│   ├── HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md # V2.3 全5角色H100训练结果复盘与工程交接手册
│   ├── README.md
│   ├── coop_trainer/                  # 2~4人多角色联机: 主视角1P无损对齐 + CoopRouterMoE (10.22M) + 1~8卡零停顿弹性训练池
│   ├── spirenet/                      # 官方 SpireNet 训练引擎、.NET 9 SpireHost 无头宿主与 1000局盲测面板
│   ├── configs/                       # 5角色严格零重叠 210 种子划分 (*_a10_210_splits.json) 与低内存训练配置
│   ├── gbu_cluster/                   # 大湾区大学 5×H100 80GB 超算集群 Slurm 提交、接力与实时巡检脚本
│   ├── v2_trainer/                    # V2.3 宏观势函数/地图前瞻适配器、主干微解冻+在线ExIt搜索蒸馏训练与盲测引擎
│   ├── remote_deploy/                 # Windows/WSL2 5070Ti 一键部署脚本与 Mac Tailscale SSH 远程编排脚本
│   ├── results_h100/                  # 5×H100 (累计32,398局) 全5角色零泄露盲测报告、汇总图表与训练曲线
│   ├── results_5070ti/                # RTX 5070 Ti Laptop GPU 实机回传微调报告与 200 局盲测对比图
│   └── tests/                         # 训练工程与前沿拓展自动化集成测试
├── v2_build/                          # 【自研 V2 架构手搭区】6 步完整可运行 Notebook
│   ├── README.md
│   ├── v2_01_static_knowledge_and_defect_sandbox.ipynb
│   ├── v2_02_synergy_matrix_and_archetype_discovery.ipynb
│   ├── v2_03_dual_clock_gru_and_future_predictor.ipynb
│   ├── v2_04_progressive_climb_and_advisor_export.ipynb
│   ├── v2_05_spireadvisor_architecture_benchmark.ipynb
│   └── v2_06_route_b_full_sts2_simulator.ipynb
└── spire_v2/                          # 【自研 V2 正式 Python 工程包】基于 SpireAdvisor 原生架构增强
    ├── __init__.py
    ├── enhanced_spirenet.py           # 核心：直接在原版 SpireNet 上零门控残差挂载双时钟GRU+未来预测+流派锚点
    ├── knowledge_bank.py              # 层级 1：零硬编码 catalog.json 自动语义 SVD 知识库
    ├── synergy_discoverer.py          # 二阶 Shapley 协同增益矩阵 + 谱聚类自动流派发现器
    ├── temporal_network.py            # 层级 2 & 3：双时钟 GRU + 未来世界模型预测反哺网络
    ├── anchor_navigator.py            # 基于层数距离逐步放大的多流派锚点宏观导航器
    ├── advisor_adapter.py             # 直接读取 SpireAdvisor 真实二进制 OBS Frame 的双轨适配器
    ├── combat_search.py               # 冲击 99%+ 胜率：确定性微求解器 + 隐信息信念重采样 CVaR 风险厌恶搜索
    ├── coop_mappo_wrapper.py          # 2~4 人多人联机：自我中心座位对称编码 + 团队共享 51格 HL-Gauss 价值头
    ├── open_vocab_mod_encoder.py      # 第三方 Mod 新角色零海训适配：开放词表组合机制投影器
    └── test_spire_v2.py               # 端到端自动化单元测试
```

---

## 快速开始

### 1. 克隆项目
```bash
git clone https://github.com/GHh2203/spire_ai_learning.git
cd spire_ai_learning
```

### 2. 环境准备
- Python 3.10+
- 安装基础依赖：
  ```bash
  pip install numpy torch matplotlib ipykernel
  ```

### 3. 按顺序运行 5 个实战 Notebook
用 VS Code 或 Jupyter 打开 [`learning/notebooks/`](./learning/notebooks/)，按 `01` → `05` 顺序运行：

1. **阶段 1**：[Python 最小入门 + 迷你杀戮尖塔与强化学习热身](./learning/notebooks/01_stage1_basics_and_mini_spire.ipynb)
2. **阶段 2**：[无头模拟器与标准 RL 接口（Gymnasium 风格）](./learning/notebooks/02_stage2_headless_simulator_and_env.ipynb)
3. **阶段 3**：[设计 AI 大脑与 MaskablePPO 训练实战](./learning/notebooks/03_stage3_rl_brain_and_ppo_training.ipynb)
4. **阶段 4**：[搭建本地 HTTP 推理服务与决策时搜索](./learning/notebooks/04_stage4_local_inference_server.ipynb)
5. **阶段 5**：[对接《杀戮尖塔 2》实机 C# Mod](./learning/notebooks/05_stage5_in_game_mod_integration.ipynb)
6. **阶段 6（真实源码显微镜）**：[把 SpireAdvisor / SpireNet 彻底拆开看真张量、Embedding、Transformer 注意力图与单步 PPO 更新](./learning/notebooks/06_spirenet_real_code_xray.ipynb)
7. **阶段 7（三大支柱全景解剖）**：[特征提取 · 神经网络 · 强化学习 30 大核心专有名词与真张量互动解剖](./learning/notebooks/07_three_pillars_complete_anatomy.ipynb)（配套百科手册：[00_spirenet_three_pillars_bible.md](./learning/deep_dive/00_spirenet_three_pillars_bible.md)）

---

## 模块导航

- 🤝 **2~4 人多角色联机 Co-op Router（`8×H100` 累计 `7,116` 局，`Val-96` `88.54%`：`3P=90.6% / 4P=100%`）训练结果与工程交接手册**：[`training_project/HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md`](./training_project/HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md)
- 🔥 **V2.3 全 5 角色单人 H100（累计 `32,398` 局）深度训练结果、复盘分析与工程交接手册**：[`training_project/HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md`](./training_project/HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md)
- 🏋️ **工业级训练、盲测与 H100 / RTX 5070 Ti (16GB) 远程部署工程**：[`training_project/`](./training_project/README.md)
- 📚 **学习资料与三大支柱源码拆解**：[`learning/`](./learning/README.md)
  - 三大支柱全景专有名词手册：[`learning/deep_dive/00_spirenet_three_pillars_bible.md`](./learning/deep_dive/00_spirenet_three_pillars_bible.md)
  - 论文精读目录：[`learning/papers/`](./learning/papers/README.md)
  - 开源项目清单：[`learning/github_projects/`](./learning/github_projects/README.md)
- 💡 **改进想法与 99%+ 胜率 / 多人 Co-op / 第三方 Mod 角色拓展路线图**：[`idea/`](./idea/README.md)（详见 [`02_99_winrate_coop_and_open_mod_roadmap.md`](./idea/02_99_winrate_coop_and_open_mod_roadmap.md)）
- 🚀 **自研 SpireAgent V2 手搭实战区（故障机器人多流派 + 三层时空架构）**：[`v2_build/`](./v2_build/README.md)
- 🧠 **自研 `spire_v2` Python 工程包（含 CVaR 搜索、座位对称 MAPPO 与开放词表机制投影器）**：[`spire_v2/`](./spire_v2/)
