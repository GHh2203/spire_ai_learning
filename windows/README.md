# SpireMate 在 Windows 上开发和测试

双击 [Preview.cmd](Preview.cmd) 可以单独试用界面。双击 [Test.cmd](Test.cmd) 会编译 Mod 和预览程序，再执行界面、服务端和可用的本地权重检查。两者都不会启动 Steam、覆盖游戏目录或修改训练配置。

[进阶 10 测试标准与实测结果](PLAYTEST.md) 涵盖五角色单人、2–4 席组队、Release 客户端和聊天隔离。在仓库根目录运行 `powershell.exe -NoProfile -File windows\dev.ps1 -Task Playtest -SmokeOnly` 可快速回归，去掉 `-SmokeOnly` 会继续跑八局。

## 先试面板

预览程序提供单人、一人加两名 AI、三人加一名 AI、模型错配和离线五种场景。标题栏可以拖动，双击右侧标题可复位。点击私聊或公共切换频道。在公共频道按 `Tab` 切换全队和点名对象，`Enter` 发送，`F4` 收起面板，`F7` 切换数据详情，`F8` 显示或隐藏建议，`Esc` 退出预览。文本框有焦点时先用回车提交或点空白区域退出输入。

预览与游戏共用 `mod/src/Ui/Hud.cs`、`MateDock.cs`、`MateChannels.cs`、`MateTheme.cs` 和 `MateLink.cs`。`preview/Main.cs` 用示例局面驱动控件，背景是预览专用的矢量绘图。语音开关只演示状态，聊天使用预设回答，设置可展开，角色工坊按钮显示说明。这里不访问存档、麦克风、角色卡或 API 密钥。

游戏端由 `Advisor/Advisor.cs` 汇总连接与模型状态，`ChatSidebarPanel.cs` 绑定实际聊天、语音、队友和托管事件。网络连通后还需核对模型与角色。队员有本地连接时显示本地信息，走房主服务时显示“房主转发”。角色错配沿用已有的托管暂停机制。聊天 RPC 独立于原有战斗推理。

## 在本机启动私聊

双击 `Chat.cmd`，或在仓库根目录运行 `powershell.exe -NoProfile -File windows\dev.ps1 -Task Chat`。服务仅监听 `127.0.0.1:47813`，无需战斗权重，仍使用已有 CPU Python 环境。按 Ctrl+C 停止。

首次启动会在工作区的 `data\companion\` 生成 `companion_config.json`。停止服务后填写 `api_base_url`、`model` 和所需的 `api_key`，再启动。该文件明文保存配置，不要提交。可将自己的酒馆 PNG 或 JSON 放入 `data\companion\cards\`，重启服务后在面板设置里点“刷新伙伴”。预览使用模拟回复，不连接该服务。

游戏私聊仅连接本机伙伴端口。远程聊天模型会收到私聊、角色设定、当局快照和启用的记忆。联机前请确认所选模型适合处理队友可见信息。公开发言走房主的战斗服务，角色工坊管理的也是该服务的卡库，当前与私人卡库分开。详见[架构和实机清单](../idea/05_spiremate_windows_architecture.md)。

## 开发目录

这台电脑的独立仓库在 `D:\SpireMate-Windows\spire_ai_learning`。开发脚本默认把仓库的上级目录当作工作区，其他机器可用 `-Lab` 指定。工具、权重、编译引用、测试数据、日志和候选输出放在仓库外。

| 相对工作区的目录 | 用途 |
| --- | --- |
| `dotnet\` | .NET SDK 9.0.321，缺省时使用系统 dotnet |
| `engine\Godot_v4.5.1-stable_mono_win64\` | Godot 4.5.1 .NET x64，含控制台程序和 NuGet 包 |
| `refs\` | 本地游戏编译引用，跟随游戏版本更新 |
| `py-cpu\` | Python 3.12 x64 独立环境，使用 CPU 版 PyTorch |
| `models\baseline\` | 已有的 DEFECT 参考权重副本，供协议回归使用 |
| `models\solo\` 和 `models\coop\` | 分别放入已完成导出的单人和多人权重 |
| `data\test\`、`data\solo\`、`data\coop\` | 分开的服务数据 |
| `output\SpireAdvisor\` | 测试通过后的 DLL 和清单，供已有安装进行后续实机验证 |

## 常用命令

从独立仓库根目录运行以下 PowerShell 命令。

```powershell
.\windows\dev.ps1 -Task Preview
.\windows\dev.ps1 -Task UiTest
.\windows\dev.ps1 -Task Capture
.\windows\dev.ps1 -Task Build
.\windows\dev.ps1 -Task Test
.\windows\dev.ps1 -Task Stage
```

- `UiTest` 执行无窗口 Godot 检查，覆盖频道、房主权限、托管按钮、消息滚动、长提示和不同视口。还会直接加载 Release DLL 验证队员视图、聊天与折叠功能。日志中应有 `RELEASE_DOCK_OK` 和 `UI_CHECKS_OK`。
- `Capture` 需要图形桌面，在 `windows\preview\captures` 输出从 `scene-0.png` 到 `scene-4.png` 的五张截图。`Build` 仅编译 Release DLL。
- `Test` 还会执行 `pip check`、现有的 pytest 用例，以及可用的参考模型回归。已知部分用例依赖指定 Fool 权重和外部 WSL 参考环境。跳过原因在 `cpu-tests.log`。
- `Stage` 先运行 `Test`，成功后复制 DLL 和清单并核对文件哈希。另将配套 Python 脚本放入工作区的 `output\server`，验证独立目录导入。完整游戏仍需要原有资源、词表和相应战斗权重。脚本不会自动部署。
- 游戏内的实际点击、读档、联机、语音和托管仍需在单独的实机测试中确认，建议先用手动模式验证。

## H100 模型接入

双击 [H100.cmd](H100.cmd) 启动本机 CPU 推理服务。一个服务按每帧的实际游戏席位数选择模型，聊天伙伴不计入席位。游戏使用 `127.0.0.1:47810`，私聊仍由 [Chat.cmd](Chat.cmd) 独立提供。按 Ctrl+C 停止。启动命令不会改动 Steam 安装或已有的 47800 服务。

| 目录（相对工作区） | 内容 | 使用方式 |
| --- | --- | --- |
| `models\solo` | 5 个 `*-v23-h100-distilled-ema.pt` | 单席位，按角色选择 |
| `models\coop` | 训练报告指定的 5 个原版 v2.2 专家 | 2～4 席位，按当前行动角色选择 |
| `models\router` | `coop_router_best_val.pt` | 与多人专家配套加载，不能当作单人模型单独使用 |

`windows/h100.sha256` 列出全部 11 个文件。单人和路由器的哈希来自 GitHub 交接记录并已与实物核对，五个多人底座与集群源文件核对。原始来源为集群项目下的 `runs/v23_h100_<角色>/`、`training_project/checkpoints/` 和 `runs/coop_router_8gpu_30k/`。两个专家目录各保留五个对应文件，避免热切换时选错版本。检查权重时不要提交模型和训练状态。

```powershell
.\windows\dev.ps1 -Task H100Test
.\windows\dev.ps1 -Task H100Serve
```

实机候选配置见 [h100.config.example.json](h100.config.example.json)。只合并这四个字段，保留其余偏好。自动服务使用本仓库中的 `windows/h100.py`、`training_project` 和 `learning/github_projects/spire-advisor`，需保留开发仓库和外部模型目录。`output/server` 只是现有服务的代码更新包，不包含训练依赖。每次测试先手动确认职业、动作列表及联机同步，再启用托管。

`H100Test` 通过临时 TCP 端口执行真实权重推理，覆盖五个单人角色、混合和重复职业、2～4 席位、重复请求、预览不推进状态、换局重置和同端口模式切换。`Test` 和 `Stage` 在检测到路由器时也会运行这组测试。`Probe` 单独测旧版参考权重或 `-Checkpoint` 指定的 SpireNet 导出。`Serve -Profile solo` 和 `Serve -Profile coop` 仍提供 47811 和 47812 独立调试端口。后者在本机有路由器时启用配套的协作推理。

### 训练与游戏的差异

- [单人汇总](../training_project/results_h100/v23_h100_5chars_full_summary.json) 的纯网络盲测为 374/400，铁甲战士 73/80，旧底座为 74/80。单人默认使用五个新导出，保留原底座用于后续对比。
- [多人汇总](../training_project/results_h100/coop_8gpu_7k_full_summary.json) 中，7,116 局训练选出第 5,165 局的路由器，验证集为 85/96。309/360 是零样本底座盲测。两组成绩都不能当成 Windows 实机通关率。
- 当前 Mod 每次提供一个席位的动作。`windows/h100.py` 复用训练代码的主视角对齐、队友 Token 隔离和团队特征，按报告推荐的 0.22 系数叠加协作分数。普通个人战斗动作由模型自身的门控保留底座分数。每个席位独立维持记忆，未提供行动的队友不填造隐藏向量。房主转发的临时查询沿用 `peek`，不写入长期状态。
- 没有复现训练环境同时比较多人动作并决定谁先行动的功能。实时决策顺序仍由游戏和 Mod 决定。尚需验证实机手牌可见性、宝箱投票、跨席位行动、断线重连及多人长局表现。

## 同步代码

独立分支为 `windows/spiremate-ui`，基于 [learn](https://github.com/GHh2203/spire_ai_learning/tree/learn) 的 `b3ae3c8`。第一笔本地提交 `d947e5b` 单独保留旧 Windows 工程中的六个 Mod 文件修复。已合并两份训练交接记录与推理依赖，权重保存在仓库外。

```powershell
.\windows\dev.ps1 -Task SyncCheck
git log --oneline HEAD..origin/learn
git diff --stat HEAD...origin/learn -- learning/github_projects/spire-advisor windows
```

`SyncCheck` 优先通过 GitHub CLI 核对分支提交号，必要时获取 `origin/learn`。输出数字依次为上游独有提交数和本地独有提交数。网络失败会明确报错。检查不会切换分支、合并或推送。需要合并时先提交本地改动，确认工作区干净并审阅上游差异，再运行 `git merge origin/learn`，随后用 `Stage` 重新验收。出现冲突时保留双方的训练接口和本地 UI 绑定，逐项核对后再提交。

## 在另一台 Windows 上重建

1. 将仓库放进单独的工作区。使用 .NET 9 SDK，解压 [Godot 4.5.1 Windows .NET x64](https://github.com/godotengine/godot-builds/releases/download/4.5.1-stable/Godot_v4.5.1-stable_mono_win64.zip) 到 `engine`。也可用 `-Godot` 指定可执行文件。预览会生成仅指向引擎本地包的 `NuGet.Config`。
2. 按 [编译引用说明](../learning/github_projects/spire-advisor/mod/refs/README.md) 准备 `GodotSharp.dll`、`0Harmony.dll`、`sts2.publicized.dll`，放在工作区的 `refs` 目录，也可以用 `-Refs` 指定已有目录。单独运行预览无需游戏引用。
3. 用 `.\windows\dev.ps1 -Task InitCpu -Python "C:\Python312\python.exe"` 创建新的 CPU 环境，传入本机 Python 3.12 x64 的真实路径。脚本使用 [依赖清单](requirements-cpu.txt) 和 PyTorch 官方 CPU 软件源。已有环境不会被覆盖。
4. 运行 `UiTest` 和 `Test`。没有本地权重也可以开发和预览。编译引用、游戏二进制、权重、用户数据及本机路径配置均不随源码提交。
