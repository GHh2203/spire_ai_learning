# `coop_trainer/` — 2~4 人多角色联机 `CoopRouterMoE` (8×H100) 训练与异步评测引擎

> 📄 **完整 7,116 局训练成果、主视角 `1P` 对齐根因分析与工程交接总手册**：请阅读 **[`../HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md`](../HANDOFF_COOP_8GPU_TRAINING_AND_RETROSPECTIVE.md)**。

## 核心文件说明

- `coop_router_moe.py`：
  - `ego_canonicalize_frame_for_seat`：主视角 `1P` 逐字节无损对称规范化引擎，消除单人底座在多人模式下的 5 类分布外（OOD）失真；
  - `mask_non_ego_tokens_in_batch`：屏蔽队友私有手牌/遗物注意力干扰，同时豁免所有被合法协作动作指向的友方目标；
  - `CoopRouterMoE`（`10,223,301` 参数）：座位置换等变跨玩家自注意力路由、零初始化动作残差门控、`14` 维可解释跨座位协同特征直连层、以及团队共享 `51-Bin HL-Gauss` 分布式价值头。
- `elastic_coop_pool.py`：
  - `ElasticPoolManager`：无 `NCCL` 阻塞的 `1~8` 卡弹性共享池协调器（动态租约选主、`20s` 后台守护续期、故障秒级热接管）；
  - `launch_async_elastic_eval` / `poll_async_elastic_eval`：后台异步影子验收（仅借 `1` 张辅助卡跑 `Val-96`，主训练 **`0.0` 秒停顿**）。
- `run_coop_router_8gpu_marathon.py`：
  - 5 角色官方单人专精池 `RoleSpecialistPool` 批量路由、战斗内未变动队友缓存加速（峰值 `431 steps/s`）、`hot_strategy_override.json` 免重启热调参、以及 `Val-96 / Blind-360 / Carry-96` 零泄露评测主程序。
- `build_coop_dataset_splits.py`：
  - 物理屏蔽 `8,952` 个先验基准种子，生成严格零重叠的 `Val-96`、`Blind-360` 与 `Carry-96` 多人联机评测集（[`../configs/coop_234p_a10_splits.json`](../configs/coop_234p_a10_splits.json)）。
