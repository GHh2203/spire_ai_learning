# 大湾区大学集群 1 / 集群 2 GPU 训练交接与《杀戮尖塔 2》H100 部署手册

> 本文件完整保存了 **2026-12-12（北京时间）** 核对的大湾区大学高性能集群交接规范，并附带针对本项目（`spire_ai_learning`：`SpireNet 27.86M` + 原生 Linux `.NET 9 SpireHost` + `V2.3 MaskablePPO`）的一键环境构建与 `NV_H100` / `NV_RTX4090` 批处理作业提交方案。

---

## 1. 连接、存储与选卡总表

| 项目 | 集群 1 (`gbu-cluster1`) | 集群 2 (`gbu-h100`，本项目主力推荐) |
| --- | --- | --- |
| GridView 集群名 | `cluster_mgr01` | `cluster_mgr02` |
| SSH 地址 | `10.10.3.99:18022` | `10.10.4.99:18022` |
| 登录节点 | `login01` | `login02` |
| 已验证登录用户名 | `sci_hangao` | `sci_hangao` |
| 已验证 Slurm 计费账号 | `sci_hkzhang` | `sci_hkzhang` |
| 远端独立家目录 | `/public/home/sci_hangao` | `/public_hw/home/sci_hangao` |
| Conda 模块名 | `apps/anaconda/anaconda-1.12.3` | `apps/anaconda/anaconda-x86-0.5.2` |
| CUDA Toolkit 模块 | `compiler/cuda/12.8.1` | `compiler/cuda/cuda-12.8.1` |
| ED25519 主机指纹（已在线核验一致） | `SHA256:dM74nJhwPJTkL44+YiHtrDQ89FQnRQwBofRTT6dlFV0` | `SHA256:L081nZ5wnwin8e9+Y/2v25wAaV/ADqdDrkNhXmtVVLA` |

### 分区与算力规格（两套集群独立存储）

| 任务类型 | 集群与分区 | Slurm 申请单卡参数 | 节点配置 | 单作业时间上限 |
| --- | --- | --- | --- | --- |
| **NVIDIA CUDA 大显存高吞吐（首选）** | 集群 2 `NV_H100` | `-A sci_hkzhang -p NV_H100 --gres=gpu:1` | 14 节点 × 8 张 **H100 80 GB** | 14 天 |
| **NVIDIA CUDA 常规显存** | 集群 1 `NV_RTX4090` | `-A sci_hkzhang -p NV_RTX4090 --gres=gpu:1` | 3 节点 × 8 张 **RTX 4090 24 GB** | 30 天 |
| **海光 DTK/HIP** | 集群 1 `DCU_K100` | `-A sci_hkzhang -p DCU_K100 --gres=dcu:1` | 8 节点 × 8 张 **K100 64 GB** | 30 天 |

- 集群 1 另可见 `PWP_4080`、`PWP_3080` 及限时 1 小时的 `debug`（RTX 4090D）。
- **为什么 `NV_H100` 对本项目是质的飞跃**：此前 16GB 笔记本受限于 WSL2 `3.9 GiB` 内存，只能开 `6` 个无头游戏宿主；在 `NV_H100` 计算节点申请 `--cpus-per-task=32 --mem=96G` 后，可同时开启 **28~32 个原生 Linux `.NET 9 SpireHost` 并发进程 + H100 `bf16` 大 Batch 推理**，无任何内存瓶颈，轻松支撑 5,000~50,000 局大规模强化学习与多进程 `fork(2)` `ExIt` 搜索训练！

---

## 2. 网络拓扑与 SSH 密钥配置（含免 VPN 跳板方案）

### 实测网络连通结论（2026-12-12 已验证）
1. 您的 **Windows 5070 Ti 笔记本（`spire5070` / Tailscale `100.87.184.48`）当前已处于校园网内**，可直接连通 `10.10.3.99:18022` 与 `10.10.4.99:18022`，且在线扫回的 ED25519 主机公钥与上表指纹 **100% 吻合**（已固化保存在 `known_hosts.gbu`）。
2. 因此本机 Mac 既可以在连入学校 VPN 后用 `gbu-h100-direct` 直连，也可以**免装/免连校园 VPN**，直接通过 `ProxyJump spire5070` 使用 `ssh gbu-h100` 和 `ssh gbu-cluster1` 端到端加密直达两套集群！

### 仅需准备的两把私钥文件
1. 在已连校园网的电脑（例如 5070 Ti 笔记本浏览器，或连上校园 VPN 的 Mac）打开校园门户 GridView：`http://10.10.3.100/ac/console6/index.html#/space/dashboard`
2. 进入 **文件管理 → E-File**：
   - 切换到 **集群 1 (`cluster_mgr01`)** → 进入用户主目录 → 路径栏输入 `/.ssh` → 下载 `id_rsa`，保存为本机 `~/.ssh/gbu_cluster1.key`
   - 切换到 **集群 2 (`cluster_mgr02`)** → 进入用户主目录 → 路径栏输入 `/.ssh` → 下载 `id_rsa`，保存为本机 `~/.ssh/gbu_cluster2.key`
   - *注：两套集群密钥互不通用，请分别下载命名。*
3. 放好密钥后，在本目录执行一键权限修复与连通自检：
   ```bash
   bash training_project/gbu_cluster/setup_local_ssh.sh
   ```
   预期 `ssh -o BatchMode=yes gbu-cluster1 hostname` 返回 `login01`，`ssh -o BatchMode=yes gbu-h100 hostname` 返回 `login02`。

---

## 3. 本目录配置文件清单与标准作业流

| 文件名 | 用途说明 |
| --- | --- |
| `HANDOFF_GBU_CLUSTER.md` | 本交接与运维总手册 |
| `ssh_config.gbu.template` | 支持 Tailscale `ProxyJump` 免 VPN 与校园网直连双模式的 SSH 配置模板 |
| `known_hosts.gbu` | 已完成 SHA256 指纹核验的 `[10.10.3.99]:18022` 与 `[10.10.4.99]:18022` 主机公钥 |
| `setup_local_ssh.sh` | 本机 `~/.ssh/config`、`known_hosts`、私钥 `chmod 600` 权限与双集群连通一键校验脚本 |
| `sync_to_gbu_h100.sh` | 从本机 / `spire5070` 将工程代码、`27.86M` 权重及 Linux `SpireHost` 游戏包同步至 `gbu-h100` |
| `bootstrap_gbu_spire_env.sh` | 在集群登录节点构建 `.env-cuda`、部署免 root Linux `.NET 9` 与编译 `_native.so` |
| `gpu_smoke.sbatch` | 官方规范单卡冒烟测试脚本（验证 GPU 可见性、CUDA/HIP 后端与前向/反向传播） |
| `spire_v23_h100_marathon.sbatch` | **H100 80GB (`NV_H100`)** 32 核高并发 **5,000+ 局无限随机新种子 V2.3 训练 + 80 局盲测终局检验** Slurm 作业脚本 |
| `spire_v23_4090.sbatch` | **集群 1 RTX 4090 (`NV_RTX4090`)** 备选队列高并发训练与盲测作业脚本 |

### 在集群 2 (`gbu-h100`) 启动训练的标准 4 步命令

```bash
# 1. 同步代码、27.86M 权重与 Linux SpireHost 运行包到集群 2
bash training_project/gbu_cluster/sync_to_gbu_h100.sh

# 2. 登录集群 2 初始化 Conda CUDA 环境与 Linux .NET 9 (仅首次需执行)
ssh gbu-h100 'cd /public_hw/home/sci_hangao/projects/spire_ai_learning && bash training_project/gbu_cluster/bootstrap_gbu_spire_env.sh cluster2'

# 3. 提交 10 分钟单张 H100 冒烟验收测试
ssh gbu-h100 'export PATH=/opt/gridview/slurm/bin:$PATH && cd /public_hw/home/sci_hangao/projects/spire_ai_learning && sbatch --test-only -A sci_hkzhang -p NV_H100 --gres=gpu:1 training_project/gbu_cluster/gpu_smoke.sbatch cuda && sbatch --parsable -A sci_hkzhang -p NV_H100 --gres=gpu:1 training_project/gbu_cluster/gpu_smoke.sbatch cuda'

# 4. 冒烟通过后，提交 H100 28 宿主高并发 5000 局 V2.3 训练 + 80 局盲测大作业
ssh gbu-h100 'export PATH=/opt/gridview/slurm/bin:$PATH && cd /public_hw/home/sci_hangao/projects/spire_ai_learning && sbatch --parsable -A sci_hkzhang -p NV_H100 --gres=gpu:1 training_project/gbu_cluster/spire_v23_h100_marathon.sbatch'
```

### 常用队列与日志巡检命令

```bash
export PATH="/opt/gridview/slurm/bin:$PATH"
sinfo -o '%P %a %l %D %t %G %N'
squeue -u "$USER" -o '%i %P %j %T %M %l %R'
scontrol show job JOB_ID
sacct -j JOB_ID -o JobID,Partition,State,ExitCode,Elapsed,MaxRSS
tail -n 80 logs/spire-v23-h100-JOB_ID.out
```
