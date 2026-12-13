# `training_project/` — 完整工业级训练、H100 五角色微调盲测与 5070 Ti (16GB) 远端部署工程

> 🤝 **最新 2~4 人多角色联机 Co-op Router（`8×H100` 累计 `7,116` 局，`Val-96` 达 `88.54%`：`3P=90.6% / 4P=100.0%`）训练结果与交接手册**：请直接阅读 **[`HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md`](./HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md)**（代码位于 [`coop_trainer/`](./coop_trainer/)，结果与图表位于 [`results_h100/`](./results_h100/)）。
>
> 📄 **全 5 角色单人 H100（累计 `32,398` 局）训练结果、复盘分析与工程交接总手册**：请直接阅读 **[`HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md`](./HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md)**（配套盲测报告与训练曲线位于 [`results_h100/`](./results_h100/)）。

本目录将 `SpireAdvisor` 的官方训练母仓库 [`YuuLuo/spirenet`](https://github.com/YuuLuo/spirenet) 与我们自主设计的 `spire_v2` / `V2.3+`（双时钟记忆 + `Predict-then-Act` 未来预测 + 多流派锚点 + 五项宏观势函数塑形 + 整幕地图 DAG 前瞻 + 守关 Boss/战损趋势 + 主干高层微解冻 + 在线 `Boss-CVaR` 搜索蒸馏）完整打通，同时支持 **大湾区大学 `NV_H100` (5 × H100 80GB) 超算集群** 与 **RTX 5070 Ti (16GB) Windows/WSL2 笔记本** 部署。

## 目录说明

- `HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md`：**【多人联机核心交接文档】** 5 职业主视角 `1P` 无损分布对齐 + 顶层座位置换等变 `CoopRouterMoE` (`10.22M`) 架构、弹性 `1~8` 卡零停顿异步训练与热调参工程、`7,116` 局训练曲线与 `Val-96`（`88.54%`）/ `Blind-360`（`85.83%`）评测总表及 `SHA-256` 权重清单。
- `coop_trainer/`：2~4 人多角色联机 `CoopRouterMoE` 模型、主视角 `1P` 二进制帧对称规范化、弹性多卡共享池协调器 `ElasticPoolManager` 与零泄露多人种子生成器。
- `HANDOFF_V23_H100_TRAINING_AND_RETROSPECTIVE.md`：**【单人五角色核心交接文档】** V2.3 全 5 角色 H100 训练架构、零泄露 `Val-50` / `Test-80` 阶段盲测总表、战士卖血/烧牌机制与通用指标冲突深度复盘、`SHA-256` 权重清单与运维复现指南。
- `results_h100/`：从 5 张 `NVIDIA H100 80GB` 实机回传的全 5 角色（`DEFECT` / `IRONCLAD` / `SILENT` / `REGENT` / `NECROBINDER`）Stage-1 & Stage-2 零泄露盲测战报 JSON、汇总图表 `v23_h100_5chars_benchmark.png` 与全程 PPO 更新曲线 `updates_curves/`。
- `gbu_cluster/`：大湾区大学 H100 超算集群 Slurm 作业脚本（`spire_v23_h100_marathon.sbatch`）、五角色并行提交与接力脚本、环境初始化与实时看板 `check_5chars_h100_progress.py`。

- `spirenet/`：完整导入的官方无头宿主 `host/`（`.NET 9` 确定性加载 `sts2.dll`）、异步 `MaskablePPO` 训练引擎 `py/spire/`、以及全角色各 1,000 局标准开发/盲测种子面板 `eval/panels/`。
- `configs/`：
  - `windows_lowmem.toml`：移植 `.NET 9` 内存压缩策略（`DOTNET_GCConserveMemory=9` 等），单宿主稳态内存仅 `~130-170 MiB`。
  - `laptop_5070ti_defect_4m_ppo.json` / `laptop_5070ti_defect_19m_ppo.json`：使用 `topology = "threads"`（单 Python 进程共享单一 CUDA 上下文）+ `8` 个低内存宿主并发，整机总内存稳控在 `11 ~ 12.5 GB`。
  - `laptop_5070ti_defect_v2_ft.json`：冻结官方 `DEFECT` 19M 主干、仅训练 `<1M` 参数的 `EnhancedSpireNetV2` 增强层配置。
- `v2_trainer/`：
  - `finetune_enhanced_v2.py`：支持 `--freeze-backbone`、第 0 步逐比特零误差自检（`max_logit_diff == 0.0`）、`MaskablePPO` + 未来世界模型联合更新，以及 `--fake` 无 DLL 纯 Python 冒烟验证。
  - `ab_panel_eval.py`：在同一套官方盲测种子面板上配对评估 **原版 `SpireNet`** vs **`EnhancedSpireNetV2`**，输出 Wilson 95% 置信区间、McNemar 精确检验 `p` 值与分幕败因统计。
  - `gpu_real_checkpoint_benchmark.py`：在 `RTX 5070 Ti` 真实 GPU 上加载官方 `DEFECT-S48-v31332-ema.pt`（`19.02M` 参数），实测 `bf16` 吞吐延迟、显存峰值、零初始化等价性以及 `EnhancedSpireNetV2` 冻结主干微调收敛。
  - `train_route_b_5070ti_gpu.py`：在 `RTX 5070 Ti` 上执行 `577` 卡真实词表三幕全局模拟环境 `STS2RunEnv` 的同起点预训练、基线继续微调 vs `FullSimSpireV2Net` 微调对比，以及 `200` 局盲测评估。
- `remote_deploy/`：
  - `bootstrap_5070ti.ps1`：Windows 端自动检测 Steam `sts2.dll`、安装 `.NET 9 SDK`、五步编译 `SpireHost.exe` 并校验官方 `.pt` 权重 SHA-256。
  - `bootstrap_wsl2_5070ti.sh`：针对 Blackwell `RTX 5070 Ti Laptop GPU`（`GB205` / `sm_120`）在 WSL2 Ubuntu 中配置原生 `torch+cu130` GPU 虚拟环境（同时原生支持 Linux `fork(2)` 以运行 `ExIt` 搜索教师）。
  - `ssh_control.sh`：Mac 端通过 Tailscale (`高寒@100.87.184.48`) 一键远程体检 (`check`)、免外网高速同步 (`sync-bundle`)、真实权重 GPU 实测 (`verify-gpu`)、200 局微调对比 (`train-route-b`) 与无头宿主训练 (`train-v2` / `train-official-ppo`)。
- `results_5070ti/`：从 `RTX 5070 Ti Laptop GPU` 实机回传的真实权重微调报告与 200 局盲测对比图表。
