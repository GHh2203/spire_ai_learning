# 社区开源 GitHub 项目清单（GitHub Projects）

本目录整理《杀戮尖塔 2》（Slay the Spire 2）生态中最值得学习的强化学习训练框架、无头模拟器与实机 Mod 仓库。

---

## 一、核心参考项目（重点精读）

| 项目 | GitHub 地址 | 定位 | 学习重点 |
| :--- | :--- | :--- | :--- |
| **AlphaDefect-Public** | https://github.com/hmty-CHEN/AlphaDefect-Public | 进阶 10 论文级 RL + 搜索 | 实体编码、计算后果特征、PPO + 决策时搜索（Rollout / 信息集树搜索） |
| **SpireNet** | https://github.com/YuuLuo/spirenet | 端到端 RL 训练框架 + 预训练权重 | C# 无头宿主、完整训练脚本、各角色现成 `.pt` 模型权重 |
| **SpireAdvisor** | https://github.com/YuuLuo/spire-advisor | 实机 AI 决策顾问 & 自动托管 Mod | 与 SpireNet 配套，实机 UI 高亮提示、本地推理服务集成（✅ **已精简导入本仓库：[spire-advisor/](./spire-advisor/GUIDE_REPRODUCE_AND_IMPROVE.md)**） |

---

## 二、入门友好与高性能模拟器

| 项目 | GitHub 地址 | 定位 | 学习重点 |
| :--- | :--- | :--- | :--- |
| **zhiyue/sts2-rl-agent** | https://github.com/zhiyue/sts2-rl-agent | 纯 Python 577卡全局模拟器 | 577张真牌+290遗物+121怪+完整三幕全局模拟环境（✅ **已精简导入本仓库：[sts2-full-sim/](./sts2-full-sim/README.md)**，无需游戏 DLL 即可在 Mac/Linux/Win 直接训练！） |
| **vvsuby/sts2-rl-agent** | https://github.com/vvsuby/sts2-rl-agent | BC + MaskablePPO 流水线 | 行为克隆（Behavior Cloning）冷启动 + PPO 微调解决稀疏奖励 |
| **slay-the-spire-2-emulator** | https://github.com/Zamiell/slay-the-spire-2-emulator | .NET NativeAOT 高性能模拟器 | 通过 Python `ctypes` 进程内直接调用（`sts2_gym`），采样极快 |
| **HalfVulpes/sts2ai** | https://github.com/HalfVulpes/sts2ai | 零搜索 RL + C# 推理 Mod | 失败驱动课程学习（Failure-driven restarts）、确定性回放 |

---

## 三、实机控制桥接工具

| 项目 | GitHub 地址 | 定位 | 学习重点 |
| :--- | :--- | :--- | :--- |
| **STS2MCP** | https://github.com/Gennadiyev/STS2MCP | 实机本地 HTTP API + MCP Server | 相当于一代 `CommunicationMod`，最省事的外部脚本/模型控制接口 |

---

## 常用克隆参考命令

后续需要深入拆解某个仓库源码时，可在本地单独目录克隆（避免嵌套提交到本仓库）：

```bash
git clone https://github.com/YuuLuo/spirenet.git
git clone https://github.com/YuuLuo/spire-advisor.git
git clone https://github.com/hmty-CHEN/AlphaDefect-Public.git
```
