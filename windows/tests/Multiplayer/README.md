# SpireMate 多人离线回归测试

在独立 Godot 4.5.1 .NET 进程运行，使用 .NET 9 SDK、《杀戮尖塔 2》v0.115.0 自带的托管程序集，以及构建出的 SpireMate.dll。请将本目录复制到独立测试目录，从副本运行。Godot NuGet 源需包含引擎目录下的 GodotSharp/Tools/nupkgs。

```powershell
# $gameDir 指向包含 sts2.dll 的目录，$clientDll 为待测 SpireMate.dll 绝对路径
# $godot 为 Godot .NET 控制台程序，$testDir 为本目录的独立副本
$env:DOTNET_ROLL_FORWARD = "LatestMajor"
# DOTNET_ROOT 应指向含 .NET 9 运行时的安装目录。
dotnet build "$testDir/Multiplayer.csproj" "-p:GameDir=$gameDir" "-p:ClientDll=$clientDll"
if ($LASTEXITCODE -ne 0) { throw '测试项目构建失败' }
& $godot --headless --path $testDir --quit-after 100
if ($LASTEXITCODE -ne 0) { throw '多人回归测试失败' }
```

- 0.2.5 共 46 项，覆盖模型建议、超时和重新决策。原生手牌排布覆盖 1 到 10 张，额外验证 11、12、18 张扩展手牌的顺序和坐标。
- 通过测试用的角色与卡牌对象验证选牌归属、8 选 2 候选动作、过期请求清理、跨层重试计数和愈合目标过滤。
- 网络测试使用游戏原有的 NetHostGameService、两个 NetClientGameService 和 PlayerChoiceSynchronizer，以内存传递数据包。验证消息发件人、目标、传输通道、就绪状态和主机专用请求。单独检查客机的等待任务在转发后完成，以及愈合消息先于等待到达的情形。
- 测试没有启动 Steam、模型服务或游戏场景。真实大厅、跨大层过场、按钮点击、模型输出和高亮渲染仍需游戏内复测。
