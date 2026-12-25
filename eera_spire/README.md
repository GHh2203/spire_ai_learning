# `eera_spire` — 统一六角色 + 1~4 人联机 EERA 神经网络与 V7 多专家 LoRA 训练引擎

`eera_spire` 是面向《杀戮尖塔 2》（*Slay the Spire 2*, Ascension 10）实机 C# Mod 的**单模型全角色（含 `FOOL` 共 6 角色）+ 单人/多人（1P~4P Co-op）统一强化学习与双重知识蒸馏工程包**。

核心设计约束：
- **实机推理 100% 纯神经网络秒出牌（`0` 运行时搜索）**：不依赖任何战斗内蒙特卡洛或树搜索，直接通过一次前向传播输出合法动作分布与 `51` 桶胜率价值估计。
- **零额外 `Tables 16..31` 特征依赖，100% 兼容实机 Mod 协议**：严格保持原生 EERA `Tables 0..15` 实体编码与连续侧路特征，无需在实机 Mod 端移植 SpireNet 专属硬编码表。
- **单权重多专家物理隔离（V7 `2A` `7`-Expert LoRA 架构，`66.07M` 参数）**：在冻结/共享 `40.04M` EERA 主干之上挂载 **6 个单人职业专属 LoRA（`0..5`）+ 1 个多人组队协同 LoRA（`6`）**（`rank=36, alpha=72.0`，单专家 `3.72M` 参数）。单人局仅激活对应角色 LoRA（跨角色 `0.00%` 灾难性遗忘）；2~4 人联机局按各座位角色自动路由叠加 `Character_LoRA[seat_char] + Coop_Synergy_LoRA`。
- **零种子泄露物理隔离**：官方 A10 评测集（`dev1000`、`blind1000`、`dread1000` 及 Co-op `val/test` 共 **`14,952`** 个唯一种子）在采样器底层做物理黑名单屏蔽，严禁进入任何训练或回放缓冲。

---

## 目录与模块说明

```text
eera_spire/
├── __init__.py               # 包导出入口
├── schema.py                 # EERA 16 张实体表（Tables 0..15）、连续标量维度与动作头协议定义
├── effect_catalog.py         # 卡牌/遗物/药水/能力效果目录解析与连续机制向量映射
├── builder_host.py           # 对接真实 .NET SpireHost 无头游戏宿主的 EERA 特征构建器（支持 1P~4P 全部 6 角色）
├── builder_sim.py            # 对接纯 Python 模拟器（sts2-full-sim）的特征构建器
├── model.py                  # EERANetwork 主模型：Entity-Seat Set Transformer + FiLM + V6 侧路适配器 + V7 7-Expert LoRA
├── macro_teacher.py          # 宏观教师接口封装与缓存管理
├── macro_teacher_worker.py   # 6 个 SpireNet v2.2 官方教师 GPU 推理进程：同时提取教师动作分布 + 51 桶价值/胜率标签
├── parallel_actors.py        # 多进程双队列 Ping-Pong 异步并行 SpireHost 采样池
├── trainer.py                # PersistentGPUTrainer：PPO + 全轨迹 DAgger + V6 九桶纯胜金库 + V7 动作/51桶价值双重蒸馏
├── eval_panels.py            # 官方 A10 单人（6 角色）与 2P~4P 联机标准评测面板加载与零搜索贪心评测器
├── colab_runner.py           # 单卡 Colab 远程任务编排工具
├── distributed_colab.py      # 多卡 Colab 持久化热环境集群调度器（DiLoCo 外层动量、19.5h 主动无缝轮换、断线自愈、V7 阶段一自动毕业流水线）
└── results/                  # 已导出的官方 A10 评测 JSON 与 V7 阶段一逐 Chunk 训练日志
    ├── v6_30m/               # 20M V5.7 与 30M V6.0 统一基座 252 局 / 600 局盲测结果
    └── v7_stage1/            # V7 阶段一 Step-0 基线、逐 60 万步 Chunk 状态与各角色官方 A10 Dev 评测明细
```

---

## 快速验证与常用命令

### 1. 运行完整单元测试（含 V6/V7 零损迁移、LoRA 梯度物理隔离与联机路由验证）

```bash
PYTHONPATH=.:training_project/spirenet/py pytest -q tests/test_eera_spire.py
```

### 2. 启动 V7 阶段一（六角色逐一纯动作 + 51 桶价值双重蒸馏，Colab 弹性集群自动值守）

```bash
PYTHONPATH=.:training_project/spirenet/py python -u -m eera_spire.distributed_colab \
  --out-dir training_project/runs/eera_v7_stage1_lora_a10 \
  --init-ckpt training_project/runs/eera_v55_fulldagger_multigpu_a10/checkpoints/milestone_30m_v6_best.pt \
  --enable-v6 \
  --enable-v7-lora \
  --v7-stage1 \
  --stage1-steps-per-char 3000000 \
  --stage1-chunk-steps 600000 \
  --stage1-max-bonus-chunks 2 \
  --stage1-dev-episodes 100 \
  --max-cards 6 \
  --max-card-hours 19.5 \
  --redeploy-daemons \
  --shutdown
```

### 3. 详细架构设计与阶段实验结果

完整的 EERA -> V6 (`30M` 步) -> V7 (`7`-Expert LoRA 阶段一) 架构演进、混训瓶颈分析、逐角色官方 A10 胜率进展与后续路线图详见：
- [`../docs/EERA_V6_V7_Training_and_Results.md`](../docs/EERA_V6_V7_Training_and_Results.md)
