# 《杀戮尖塔 2》强化学习 Mod 零基础实战学习项目

本项目旨在帮助零 Python 基础的同学，以 **AlphaDefect** 与 **SpireNet / SpireAdvisor** 为参考蓝图，从零理解并逐步实现一个《杀戮尖塔 2》强化学习（Reinforcement Learning, RL）AI Mod。

当前分支：`learn`

## 学习路线（5 个阶段 Notebook）

建议按顺序打开并运行以下 5 个 Jupyter Notebook（在 VS Code 或 Jupyter 中打开即可逐格运行）：

1. **[01_stage1_basics_and_mini_spire.ipynb](./01_stage1_basics_and_mini_spire.ipynb)**  
   **阶段 1：Python 最小入门 + 迷你杀戮尖塔与强化学习热身**  
   用《杀戮尖塔》的血量、手牌、怪物带你快速掌握够用的 Python 语法，并亲手跑通一个极简版文字爬塔战斗 + 强化学习初体验。

2. **[02_stage2_headless_simulator_and_env.ipynb](./02_stage2_headless_simulator_and_env.ipynb)**  
   **阶段 2：无头模拟器与标准强化学习接口（Gymnasium 风格）**  
   理解为什么需要无头模拟器（Headless Host），学习 `reset()` / `step()` / `action_mask` 标准环境接口，以及如何对接 `SpireNet` / `slay-the-spire-2-emulator`。

3. **[03_stage3_rl_brain_and_ppo_training.ipynb](./03_stage3_rl_brain_and_ppo_training.ipynb)**  
   **阶段 3：设计 AI 大脑与 PPO 训练实战（AlphaDefect & SpireNet 核心原理）**  
   深入理解状态编码（实体嵌入 + 计算后果）、Actor-Critic 双头神经网络、动作掩码（Action Masking）和 MaskablePPO 完整训练流程，并保存属于你的 `.pt` 模型权重。

4. **[04_stage4_local_inference_server.ipynb](./04_stage4_local_inference_server.ipynb)**  
   **阶段 4：搭建本地推理服务与决策时搜索**  
   区分训练与推理，动手实现 `AlphaDefect` 风格的决策时搜索（Rollout），并用 Python 启动一个零额外依赖的本地 HTTP 推理服务。

5. **[05_stage5_in_game_mod_integration.ipynb](./05_stage5_in_game_mod_integration.ipynb)**  
   **阶段 5：对接《杀戮尖塔 2》实机 Mod（SpireAdvisor & STS2MCP 原理）**  
   拆解 C# / Godot Mod 的状态读取、JSON 通信协议、UI 高亮提示与自动出牌实现模板，以及完整的本地联调与进阶清单。

## 环境要求

- Python 3.10+（本机已检测到 Python 3.12）
- 核心依赖：`numpy`、`torch`、`matplotlib`（本机均已安装）
- 如需在 VS Code 中直接运行 `.ipynb`，建议安装 VS Code 的 **Jupyter** 扩展，并选择本机 Python 环境（如需安装内核可执行 `pip install ipykernel`）。
