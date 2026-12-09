# 核心论文清单（Papers）

本目录用于收集《杀戮尖塔 2》与卡牌构筑类（Deck-building）强化学习的核心论文、阅读笔记与 PDF（注意：大体积 PDF 如不需要同步，可放入本地或使用链接索引）。

---

## 1. 《杀戮尖塔 2》直接相关论文

### 1.1 AlphaDefect: Expert-Level AI for Slay the Spire 2
- **作者**：Qiyue Chen, Taian Yu, Junpei Komiyama, Huang（2026）
- **开源仓库**：https://github.com/hmty-CHEN/AlphaDefect-Public
- **核心亮点**：
  - 针对《杀戮尖塔 2》全角色、进阶 10（Ascension 10）训练的端到端 PPO 强化学习系统。
  - **统一策略网络**：每个角色用单个神经网络同时决策战斗内出牌与局外路线/抓牌/商店/休息点。
  - **实体中心状态编码（Entity-Centric Encoding）**：每张牌、遗物、怪物使用学习嵌入（Embedding）+ 游戏引擎提前算好的**计算后果（Computed Consequences）**。消融实验表明去掉计算后果会导致胜率下降超 8%。
  - **决策时搜索（Decision-Time Search）**：在 Boss 战等关键节点用 PPO 引导 Rollout / 信息集树搜索，进阶 10 胜率从纯直觉的 **62%～77%** 进一步提升至 **68%～80%**。

### 1.2 Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven Restarts
- **开源仓库**：https://github.com/HalfVulpes/sts2ai
- **核心亮点**：
  - 探索**零搜索（Zero-Search）**纯神经网络策略，仅靠单次前向推理就能在实机中毫秒级决策。
  - 提出**失败驱动的重开课程学习（Failure-Driven Restarts / Curriculum）**：记录整局失败的节点并从失败点附近反复重开训练，大幅提升长周期卡牌游戏的样本效率。

---

## 2. 强化学习基础必读论文

### 2.1 Proximal Policy Optimization Algorithms (PPO)
- **作者**：John Schulman et al.（OpenAI, 2017）
- **论文链接**：https://arxiv.org/abs/1707.06347
- **为什么必读**：AlphaDefect、SpireNet、sts2-rl-agent 几乎全部以 PPO 为核心训练算法，重点理解 Clip 限幅目标函数与 GAE 优势估计。

### 2.2 A Closer Look at Invalid Action Masking in Policy Gradient Algorithms
- **作者**：Shengyi Huang, Santiago Ontañón（2020）
- **论文链接**：https://arxiv.org/abs/2006.14171
- **为什么必读**：系统解释了为什么在动作空间动态变化的游戏（如卡牌、RTS）里，**Action Masking（将非法动作 logits 设为极小负值）**在数学上严格有效且远胜于“给非法动作扣负分”。

---

## 后续阅读记录模板

- [ ] 精读 AlphaDefect 状态特征设计章节，整理字段清单
- [ ] 精读 Failure-Driven Restarts 课程学习机制，思考如何复现到小规模实验
