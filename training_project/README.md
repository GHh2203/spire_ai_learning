# `training_project/` — 完整工业级训练、盲测复现与 5070 Ti (16GB) 远端部署工程

本目录将 `SpireAdvisor` 的官方训练母仓库 [`YuuLuo/spirenet`](https://github.com/YuuLuo/spirenet) 与我们自主设计的 `spire_v2`（双时钟记忆 + `Predict-then-Act` 未来预测 + 多流派锚点残差）完整打通，专门针对 **RTX 5070 Ti (12GB GDDR7) + 16GB 系统内存 Windows 11 笔记本** 做了低内存调优。

## 目录说明

- `spirenet/`：完整导入的官方无头宿主 `host/`（`.NET 9` 确定性加载 `sts2.dll`）、异步 `MaskablePPO` 训练引擎 `py/spire/`、以及全角色各 1,000 局标准开发/盲测种子面板 `eval/panels/`。
- `configs/`：
  - `windows_lowmem.toml`：移植 `.NET 9` 内存压缩策略（`DOTNET_GCConserveMemory=9` 等），单宿主稳态内存仅 `~130-170 MiB`。
  - `laptop_5070ti_defect_4m_ppo.json` / `laptop_5070ti_defect_19m_ppo.json`：使用 `topology = "threads"`（单 Python 进程共享单一 CUDA 上下文）+ `8` 个低内存宿主并发，整机总内存稳控在 `11 ~ 12.5 GB`。
  - `laptop_5070ti_defect_v2_ft.json`：冻结官方 `DEFECT` 19M 主干、仅训练 `<1M` 参数的 `EnhancedSpireNetV2` 增强层配置。
- `v2_trainer/`：
  - `finetune_enhanced_v2.py`：支持 `--freeze-backbone`、第 0 步逐比特零误差自检（`max_logit_diff == 0.0`）、`MaskablePPO` + 未来世界模型联合更新，以及 `--fake` 无 DLL 纯 Python 冒烟验证。
  - `ab_panel_eval.py`：在同一套官方盲测种子面板上配对评估 **原版 `SpireNet`** vs **`EnhancedSpireNetV2`**，输出 Wilson 95% 置信区间、McNemar 精确检验 `p` 值与分幕败因统计。
- `remote_deploy/`：
  - `bootstrap_5070ti.ps1`：Windows 笔记本本地一键找 Steam `sts2.dll`、装 CUDA 12.8 PyTorch、五步编译 `SpireHost.exe` 并下载校验官方 `.pt` 权重。
  - `ssh_control.sh`：Mac 端通过 Tailscale (`高寒@100.87.184.48`) 一键远程体检、部署、盲测与后台训练编排。
