# SpireAdvisor 精简复现版导读与改进指南

本目录是从开源项目 [`YuuLuo/spire-advisor`](https://github.com/YuuLuo/spire-advisor)（MIT License）精简导入的**可复现、易阅读、便于二次改进**版本。

## 1. 精简了哪些内容？（为什么更适合学习与复现）
- **保留了 100% 核心可运行代码**：
  - `server/`：完整的 Python 本地推理服务器、SpireNet 模型定义、Tokenize/状态特征工程、UX 保护逻辑与单元测试。
  - `mod/`：完整的《杀戮尖塔 2》C# 游戏内 Mod 源码（抓状态、高亮提示、自动托管、与推理端通信）。
  - `vocab/`：当前版本必需的词表与游戏数据字典（`vocab.json`、`catalog.json`、`fair-localization-eng.json`、`removal-ratings.json`）。
  - `models/`：放置 `.pt` 模型权重的目录。
  - `LICENSE` 与原版 `README.md`。
- **移除了非核心冗余体积**：
  - 移除了 Steam 创意工坊宣传大图（`workshop/`、`workshop-modelib/`）、ModeLib 独立适配（`modelib-mod/`）、打包脚本（`scripts/`）以及旧版重复词表（`vocab/v01131/`）。

---

## 2. 零基础源码阅读顺序（从最关键的文件看起）

### A. Python 推理与模型端（`server/`）
1. `server/infer.py`：本地推理服务入口——接收 C# Mod 传来的游戏状态，调用模型并返回动作建议。
2. `server/spire/model.py`：SpireNet 神经网络本体（对比我们 Notebook 阶段 3 的极简 `SpireActorCritic`，看真实工业级网络怎么写）。
3. `server/spire/tokenize.py` 与 `server/spire/schema.py`：如何把《杀戮尖塔 2》复杂的牌局编码成模型输入张量。
4. `server/ux_guard.py`：非常实用的工程技巧——防止模型做出明显反直觉动作的安全护栏。

### B. C# 游戏内 Mod 端（`mod/`）
1. `mod/src/Advisor/Advisor.cs`：Mod 主控逻辑，协调“读取状态 → 请求推理 → 驱动 UI / 自动出牌”。
2. `mod/src/Game/Capture.cs`：如何从游戏内存抓取当前战斗与局外状态。
3. `mod/src/Ui/Highlighter.cs`：如何在游戏界面上把 AI 推荐的牌高亮显示出来。
4. `mod/src/Game/AutoPlay.cs`：如何自动触发游戏内的出牌与点击动作。
5. `mod/src/Net/ManagedServer.cs`：C# 端如何启动和管理本地 Python 推理服务进程。

---

## 3. 复现步骤

1. **获取预训练权重（`.pt`）**：前往配套训练仓库 [`YuuLuo/spirenet`](https://github.com/YuuLuo/spirenet/releases) 下载对应角色的 `.pt` 模型文件，放到本目录下的 `models/` 文件夹中（权重文件体积较大，已由 `.gitignore` 忽略，不提交到 Git）。
2. **先跑 Python 端单元测试（零额外依赖，无需下载大体积 `.pt` 权重即可跑通 41 项全链路测试！）**：
   ```bash
   cd learning/github_projects/spire-advisor
   python3 -m unittest server/tests/test_server.py -v
   ```
3. **启动本地推理服务**：参考 `server/start_server.sh`（macOS/Linux）或 `server/start_server.ps1`（Windows）。
4. **实机 Mod 编译与联调**：参考原版 [`README.md`](./README.md) 中的构建说明，将 `mod/` 编译后放入《杀戮尖塔 2》的 Mods 目录。

---

## 4. 适合新手切入的改进方向（可同步记录到 `idea/`）
- **改进推理安全护栏**：在 `server/ux_guard.py` 里增加斩杀检测或自定义规则。
- **接入决策时搜索**：在 `server/infer.py` 里为 Boss 战加入类似 `AlphaDefect` 的轻量级 Rollout 推演。
- **优化游戏内提示 UI**：修改 `mod/src/Ui/Highlighter.cs`，增加中文提示、Top-3 候选动作对比或胜率变化提醒。
- **微调模型权重**：基于 `YuuLuo/spirenet` 微调某个你最喜欢的角色，把新产出的 `.pt` 放进 `models/` 直接对比实机表现！
