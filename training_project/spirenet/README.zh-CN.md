# SpireNet

[English](README.md)

SpireNet 是《杀戮尖塔 2》（*Slay the Spire 2*）的强化学习智能体。它只使用人类玩家在屏幕上能看到的信息，
在进阶 10（含第三幕双 Boss）下完成整局游戏。策略网络是实体 Transformer，在运行原版游戏代码的无界面宿主上用
异步 PPO 训练。`v2.1` 发布全部六个角色的 19M 系列 EMA 权重。

本仓库包含宿主程序、完整的训练与评测代码、各条训练线的配置，以及用来测胜率的种子集。模型权重放在
GitHub Release 中。

> SpireNet 是独立项目，与 Mega Crit 没有任何关联，也未获其认可。仓库中不包含任何游戏文件、游戏代码或游戏文本。
> 运行需要你自己拥有的正版游戏。

## 结果（`v2.1`，游戏 `v0.114.0`）

纯网络、贪心选择、EMA 权重、对局时不做任何搜索，普通模式单人进阶 10（自由选牌）。六份权重均已用
`py/scripts/slim_checkpoint.py` 精简并清理路径（EMA 张量逐比特未改动），校验和见 `models/SHA256SUMS`，
完整元数据见 `models/manifest.json`。

| 角色 | 权重文件 | 参数量 | 权重版本 | 评测样本 | 普通 A10 无搜索胜率 |
|---|---|---:|---:|---|---:|
| 铁甲战士（Ironclad） | `IRONCLAD-S49-v41954-ema.pt` | 19.4 M | `v41954` | 开发＋盲测，1,752 / 2,000 | **87.60%** |
| 静默猎手（Silent） | `SILENT-S35v3-v133333-ema.pt` | 18.5 M | `v133333` | 独立复测，8,986 / 10,000 | **89.86%** |
| 故障机器人（Defect） | `DEFECT-S48-v31332-ema.pt` | 19.0 M | `v31332` | 开发＋盲测，1,808 / 2,000 | **90.40%** |
| 储君（Regent） | `REGENT-S58-v8515-ema.pt` | 19.4 M | `v8515` | 开发集，868 / 1,000 | **86.80%** |
| 亡灵契约师（Necrobinder） | `NECROBINDER-S50-v43692-ema.pt` | 19.4 M | `v43692` | 开发＋盲测，1,633 / 2,000 | **81.65%** |
| 愚者（Fool） | `FOOL-S44f-v186154-ema.pt` | 19.5 M | `v186154` | 开发＋盲测，1,452 / 2,000 | **72.60%** |

- 按同口径双面板，本次发布的亡灵权重比主线 **83.40%**（1,668 / 2,000）低 **1.75 个百分点**，愚者权重比主线
  **75.00%**（1,500 / 2,000）低 **2.40 个百分点**。
- 评测与推理时，观察标志（静默猎手 `795`、故障机器人 `6939`、其余四角色 `15131`）与模型结构开关均由权重自声明，
  无需手动设置。
- 常用面板在训练期间用来监测进度。盲测面板的种子不在任何常用面板里，建立得更晚、读数次数更少。两套面板里的任何
  一局都从未被当作训练数据。
- 恐惧模式（Dread）：宿主已支持 `--dread`，并附带各角色的恐惧面板；目前没有发布恐惧模式的权重。
- 历史版本：[`v2.0`](https://github.com/YuuLuo/spirenet/releases/tag/v2.0)（游戏 v0.114.0，四角色）与
  [`v1.1`](https://github.com/YuuLuo/spirenet/releases/tag/v1.1)（游戏 v0.113.1，四角色）。

## `v2.1` 的主要变化

- **六角色全员 19M EMA 权重**：首次发布储君（`86.80%`）与亡灵契约师（`81.65%`），并全面升级铁甲战士（`87.60%`）、
  故障机器人（`90.40%`）、愚者（`72.60%`）与静默猎手（万局 `89.86%`）。
- **PublicInputsV2（`reset_flags` 第 13 位 / `15131`）**：新增 6 张公开观测附加表（表 21–26：卡牌元数据、扩展卡牌行、
  能力元数据、敌人扩展状态、地图节点信息、父级菜单上下文），同步更新原生 C tokenizer v9，宿主自检与泄露审计
  21/21 全部通过。
- **Calc2 / Calc3（`16775963`）与 Calc4（`33553179`）宿主精准结算**：修正多类回合/斩杀/格挡汇总（含贪食/流沙、
  石历、炸弹、尖啸酒壶、凋零、蒸汽爆发、愚者双倍格挡与延伸、亡灵/储君机制等），并新增事件遗物 `STRUCT_REF` 角色
  6/7（`EVENT_LOSE_RELIC` / `EVENT_GAIN_RELIC`）。
- **模型与规则模块**：新增 `fool_mech`、`crystal_mech`（水晶球小游戏）、`class_deck_mech`、条件重采样器 v2、
  Batch 0/1/2 `CycleBan` 规则以及检查点 `actor_reset_flags` 持久化。

## 工作原理

**宿主。** `host/` 是 SpireHost，一个 .NET 9 程序：加载游戏自带的 `sts2.dll`，以无界面、确定性的方式驱动整局游戏。
它的 Harmony 补丁只替换规则之外的引擎部分（不渲染、虚拟时钟、内存中的存档、输入注入），没有任何补丁改变游戏行为；
每个补丁及其用途都列在 `host/FIDELITY.md` 中。每个决策点，宿主发出一帧紧凑的二进制表格（卡牌、生物、能力、意图、
遗物、药水、地图、合法动作……）。训练时每个 actor 进程带 60 个宿主进程。

**信息边界。** 出牌和决策只看屏幕上能看到的信息。抽牌堆顺序、种子、随机数状态和未揭示的房间都不会发送。
玩家能学到的规则知识是允许的：宿主会根据敌人公开的行动模式，算出它接下来的行动预报（随机行动只给出可能的行动集合，
绝不给出实际抽中的结果），以及回合汇总（`FORECAST` / `CALC` 表）。玩家确实知道的抽牌堆位置（自己放到顶上的牌等）
会给出，其余顺序仍然隐藏。宿主自带泄露测试：逐个改动隐藏状态，确认观察不变。

**模型。** 每一行表格变成一个 token：可学习的 ID 嵌入、对静态 catalog 特征的小型 MLP、symlog 缩放后的数值，
以及附属行的池化（能力并入其拥有者，地图边并入节点）。之后由不带位置编码的 pre-norm Transformer 处理。
所有 LayerNorm 都以角色、进阶等级和座位数为条件。指针头根据每个合法动作的来源、目标和全局 token 为其打分。
价值（51 个区间上的分布）、胜率、到达层数和血量是同一主干上的辅助头。机制编码器把遗物、卡牌和能力的效果
从 catalog 文本解析成特征，零初始化接入。两种规模：`4m`（d 224，4 层）和 `19m`（d 384，8 层）。

**训练。** actor 用 EMA 权重做批量、CUDA graph、bf16 推理；学习器在一张或多张 GPU 上跑 PPO。各条训练线用到的方法：

- 稠密奖励（每层 +0.01、精英 +0.02、Boss +0.1、胜利 +1、死亡 −0.1，外加血量项），战斗内外分别计算 GAE；
- 在战略性决策（地图、选牌奖励、商店、营火、事件）上把探索混入行为策略，学习器做精确的重要性修正；
- 进阶课程（`py/scripts/solo_curriculum.py`）：当前进阶的采样胜率达到 15% 时自动提高进阶；
- **先小后大**：4M 网络以恒定学习率训练，九小时内的涨幅低于 1 个点后，用 **kickstart 蒸馏**把它接进 19M 网络
  （两张学习卡，老师项淡出），之后 19M 网络以恒定学习率继续 PPO；
- **随机禁牌与禁牌计划**：一部分对局里随机禁掉若干张牌，或整局禁掉一类牌，网络能看到被禁的集合；
- **难例重放**：把输掉的种子按比例重新打；
- **ExIt**：搜索进程在重新抽样隐藏信息的前提下评估局面（抽牌顺序、未来房间 / 事件 / 奖励随机数和遗物池等都重新抽取，
  从不读取真实值；当前房间已公开 / 已生成的内容保持不变，且战斗外搜索会拒绝含未揭示预生成内容的界面，如事件、宝箱、
  奖励列表、水晶球，以及同房间内尚有其他未打开选牌奖励时的选牌界面），在搜索明显优于网络时生成策略标签
  （静默猎手这条线使用）。

更多细节（每个超参数、每个模型的来历）见 [docs/TRAINING.zh-CN.md](docs/TRAINING.zh-CN.md)。

## 目录结构

```
host/                 SpireHost（C#，.NET 9）：引擎驱动、观测编码、通信协议、分叉服务
host/tools/           prepare_game_dir.py、Publicizer
host/vocab/vocab.json 已发布模型使用的 ID 空间（只有名称；catalog.json 在本地生成）
py/spire/             Python 包：tokenizer、模型、actor、学习器、PPO、ExIt、评测
py/configs/           宿主启动配置（hosts/）、已发布训练线的配置（runs/）、禁牌计划、removal-ratings.json
py/scripts/           进阶课程、权重精简、基准测试、迁移脚本
py/tests/             单元测试和集成测试
eval/panels/          种子集：每个角色的常用（dev）、盲测（blind）、恐惧（dread）各 1,000 个
models/               权重清单与校验和
docs/                 训练说明
```

## 快速开始

### 环境要求

- Windows 10/11 x64 或 Linux x64（WSL2 也可以；编译和评测已在 Windows 10 和 WSL2 的 Ubuntu 22.04 上从干净克隆验证）。
  训练在 Linux 上完成，评测两者都可以。搜索和 ExIt 进程需要 Linux（分叉服务使用 `fork(2)`）。
- .NET 9 SDK。
- Python 3.11+、带 CUDA 的 PyTorch 2.7+、NumPy。一张 NVIDIA 显卡（评测一张就够）。
- 《杀戮尖塔 2》**v0.114.0**（`sts2.dll` 的 SHA256 为
  `ddceb87905b6096deb7be975922e24a53992453675df26df545b1c46b1826c5d`）。宿主拒绝其他任何版本。
  如果你仍在使用游戏 **v0.113.1**，请检出旧标签 `v1.1`（`git checkout v1.1`）。若本地版本不匹配，可用 Steam 的
  depot 下载取回对应版本。

### 1–3. 用你的游戏编译宿主

每一步做什么、检查什么，见 `host/README.md` 的 "Build" 一节。在仓库根目录运行：

```
# Windows（PowerShell）
python host\tools\prepare_game_dir.py "<install>"
powershell -ExecutionPolicy Bypass -File host\make-publicized.ps1
dotnet build host\SpireHost\SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
host\out\bin\SpireHost\release\SpireHost.exe --export-vocab host\out\vocab-export --merge host\vocab\vocab.json
copy host\out\vocab-export\catalog.json host\vocab\
dotnet build host\SpireHost\SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false

# Linux
python3 host/tools/prepare_game_dir.py "<install>"
bash host/make-publicized.sh
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
host/out/bin/SpireHost/release/SpireHost --export-vocab host/out/vocab-export --merge host/vocab/vocab.json
cp host/out/vocab-export/catalog.json host/vocab/
dotnet build host/SpireHost/SpireHost.csproj -c Release -nodeReuse:false -p:UseSharedCompilation=false
```

`<install>` 是包含 `SlayTheSpire2.pck` 的游戏目录（Steam：管理 → 浏览本地文件）。

1. `prepare_game_dir.py` 把游戏的托管程序集和 `release_info.json` 复制到 `host/game/`，并从游戏的 `.pck`
   中抽取英文本地化表，打包成宿主读取的格式。写入任何文件之前，它会先校验 `sts2.dll` 和本地化包的哈希。
2. `make-publicized` 生成 `sts2.dll` 的编译期引用，运行时从不加载它。
3. `--export-vocab` 从你的游戏生成 `catalog.json`（卡牌、遗物、怪物的静态数据，含卡牌文本）。输出必须是
   vocab 哈希 `0x82D83FD5`、catalog 哈希 `0x94BE17D6`，且 `merge_report` 为空；权重拒绝其他哈希。
   第二次编译会把 catalog 复制到可执行文件旁边。

`py/configs/` 中的启动配置使用 `host/out/bin/SpireHost/release/` 下的编译结果。重新编译会覆盖这些文件，
所以长时间训练时请生成不可变的部署目录（`make-dist`，见 `host/README.md`），并让启动配置指向它。

### 4. Python 环境

```
python -m venv .venv
.venv/bin/pip install -r py/requirements.txt     # Windows: .venv\Scripts\pip install -r py\requirements.txt
python py/native/build.py                         # 可选的 C 加速模块（Linux 用 gcc，Windows 用 MSVC）
```

如果 pip 会装成 CPU 版 PyTorch，请先安装与你的 CUDA 版本匹配的 PyTorch。所有命令都在 `py/` 下运行
（`python -m spire.<模块>`），不需要把它安装成包。C 加速模块只让 tokenize 更快，没有它时走 NumPy 路径，结果完全相同。

### 5. 下载权重

从 GitHub Release 下载 `*-ema.pt` 放到 `checkpoints/`，并用 `models/SHA256SUMS` 校验。文件中只有对局使用的
EMA 权重（`ema`）、模型与 tokenizer 配置（`extra`）、训练计数器和 PPO 配置。`v2.0` 的权重直接可用。

`v1.1`（游戏 v0.113.1）的权重如果要在当前宿主上运行，需先做一次无损词表迁移（所有旧 ID 与张量逐位不变）。
在仓库根目录：

```
git show v1.1:host/vocab/vocab.json > host/out/vocab-v01131.json

# 在 py/ 下运行
python -B scripts/migrate_vocab.py \
  --in ../checkpoints/silent-19m-ema.pt \
  --out ../checkpoints/silent-19m-v11-v01140-ema.pt \
  --old-vocab ../host/out/vocab-v01131.json \
  --new-vocab ../host/vocab/vocab.json \
  --new-catalog ../host/vocab/catalog.json \
  --removal-ratings configs/removal-ratings.json
```

（Windows PowerShell 下换行请用 `` ` ``，导出旧词表请用 `cmd /c "git show v1.1:host/vocab/vocab.json > host\out\vocab-v01131.json"` 以保持无 BOM UTF-8。）

### 评测

在 `py/` 下运行（Windows 用 `configs/real_host.toml`，Linux 用 `configs/hosts/linux.toml`）：

```
python -B -m spire.habit_eval --checkpoint ../checkpoints/silent-19m-ema.pt \
  --host-config configs/real_host.toml --panel ../eval/panels/SILENT-a10-dev1000.json \
  --habit baseline --commit-select on --removal-rule configs/removal-ratings.json --rules-mode free \
  --envs 16 --gamelog-games 0 --out ../eval/results/silent-19m
```

`summary.json` 给出胜率及其区间、平均层数和失败情况；`games.jsonl` 每局一行。在一张 RTX 5090 上用 16 个环境，
1,000 局约 10 分钟（4M）到 20 分钟（19M）；这是在同时跑着训练的机器上测的。

- **愚者**的权重带一个计划输入，评测自然对局时加上
  `--plan-fixed 0 --plans-file configs/fool_ban_melody_v01140.json`。
- **恐惧模式**：宿主配置换成 `configs/hosts/linux_dread.toml`，面板换成 `<角色>-a10-dread1000.json`。
  恐惧面板放在普通宿主上打，测到的是普通进阶 10。
- 如果 Python 代码和宿主的 `host/game/` 不在同一个仓库目录下（例如使用 `make-dist` 的部署目录），请给 Python
  进程设置 `SPIREHOST_GAME_DIR`：带机制编码器的模型要读取其中的本地化表，找不到时会直接报错。

### 训练

在 `py/` 下运行：

```
python -B -m spire.train --config configs/runs/S25-silent-4m-ppo.json
python -B scripts/solo_curriculum.py S25-silent-v2a      # 另开一个终端：进阶课程
```

- 按你的机器修改 `actor.devices`、`actor.actors`、`hosts.envs_per_actor`、`learner.device` 和
  `learner.replica_device`。已发布配置是在 4× RTX 5090、约 180 个 CPU 核、约 300 GB 内存上运行的
  （4M 网络每秒约 5.5–7 万样本，19M 网络约 2.5 万）。
- `configs/runs/` 是各条训练线最新的配置，用来说明模型是怎么训练出来的；它们都是从更早的存档续训的
  （来历见 [docs/TRAINING.zh-CN.md](docs/TRAINING.zh-CN.md)）。发布的权重取自这些线上更早的检查点，
  当时生效的设置记录在权重文件里（`config`、`extra`）。`S25-silent-4m-ppo.json` 是纯 PPO，
  最适合作为起点：把 `episodes.lineup_ascensions` 设为 A0，让进阶课程逐步提高。
- 配置里的 kickstart 系数保留了，但老师路径（`ppo.kickstart.teacher`）是空的；要复现蒸馏，请填入你自己的
  4M 存档。
- ExIt（`ppo.exit_coef` > 0）需要搜索老师进程（`python -m spire.exit_teacher`，仅 Linux）把标签写进
  `ppo.exit_dir`。`exit_coef` 为 0 时学习器就是纯 PPO。
- `python -m spire.dashboard --run ../runs/<名称>` 会生成一次训练的 HTML 看板。

### 测试

```
cd py && python -m pytest -q
```

需要已编译的宿主、已生成的 catalog 或原生引擎的测试，在缺少这些条件时会自动跳过。

## 未包含的内容

- 游戏文件、反编译代码和游戏文本。
- 原生快速引擎（用 Rust 重新实现的游戏规则，用于加速搜索）。它源自游戏代码，因此不公开。本仓库的一切都通过
  SpireHost 运行在原版游戏代码之上。
- 仍在试验中的练习工具（随机选牌探索、构筑卡组练习）。训练代码里保留了它们的配置项，实现以占位符代替
  （`py/spire/unreleased.py`）；已发布的训练线都没有打开这些功能。
- 带优化器状态的完整训练存档，以及实验记录本（代码注释和宿主文档有时会引用其中的 `notes/...` 文件）。

## 许可证

MIT，见 [LICENSE](LICENSE)。《杀戮尖塔 2》及其内容归 Mega Crit 所有。
