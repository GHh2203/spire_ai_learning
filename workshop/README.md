# SpireMate 尖塔搭子 · Steam 订阅安装指南

**0.2.3 / R16 旅伴酒馆** 适配《杀戮尖塔 2》v0.115.0。Steam 工坊仅作者可见，私有下载需 GitHub 权限。Windows 本机测试使用模拟聊天模型，Mac 与跨设备联机仍需验证。

## 从 0.2.2 升级

1. 退出游戏并停止旧服务。先备份用户主目录中的 .spiremate 文件夹，保留原目录。解压新版服务到新文件夹，之后从新目录启动。旧 0.1.0 服务缺少角色编辑和事件接口。
2. 在游戏模组列表确认 **SpireMate 0.2.3**。订阅已更新则无需手动下载客户端。若工坊仍提供旧版，可从 [0.2.3 私有测试包](https://github.com/GHh2203/spiremate-models/releases/tag/v0.2.3) 下载 SpireMate-Client-0.2.3.zip，停用同名订阅副本，备份旧文件后解压到游戏 mods 目录。联机各端用同一版本。
3. 已有的 0.1.0 战斗权重可继续使用。只聊天无需战斗权重。

[0.2.3 源码及测试说明](https://github.com/GHh2203/spire_ai_learning/tree/release/spiremate-0.2.3/workshop) · [四份酒馆角色卡](https://github.com/GHh2203/spire_ai_learning/tree/release/spiremate-0.2.3/learning/github_projects/spire-advisor/server/spiremate/examples)

## 1. 选好玩法再下载

登录有权限的 GitHub 账号，从 [0.2.3 私有 Release](https://github.com/GHh2203/spiremate-models/releases/tag/v0.2.3) 下载服务。首次使用战斗 Bot，还需从 [0.1.0 私有 Release](https://github.com/GHh2203/spiremate-models/releases/tag/v0.1.0) 下载 Models。若显示 404，请检查登录账号与仓库权限。

- **Service** — SpireMate-Service-0.2.3.zip，解压到可长期保留的目录。
- **Models** — `SpireMate-Models-0.1.0.zip`，约 917 MB，含 11 份权重。保留原文件名和 ZIP 格式，放到解压后能看到 `Start.cmd` 的目录。启动器会校验并解压模型。

```text
SpireMate/
├── Start.cmd
├── Start.command
├── SpireMate-Models-0.1.0.zip
├── workshop/
└── … 其余解压文件请保留
```

## 2. 启动服务

首次使用请装 **64 位 Python 3.12**。首次启动需要联网安装 PyTorch 和 NumPy，请等待安装完成。以后每次玩之前启动服务，游玩时保持窗口开启。结束后按 `Ctrl+C` 关闭。

| 设备 | 完整模式 | 仅私聊 |
| --- | --- | --- |
| Windows | 双击 `Start.cmd` | 在该目录的 PowerShell 运行 `.\Start.cmd --chat-only` |
| Apple Silicon Mac | 在该目录的终端运行 `sh Start.command` | `sh Start.command --chat-only` |

Windows 已做本机服务测试。Apple Silicon 需原生 arm64 Python 3.12，尚未实机验证。启动器不支持 Intel Mac。

完整模式等待窗口显示以下两行的开头。仅私聊只会显示第一行。

```text
Ready 127.0.0.1:47813
Ready 127.0.0.1:47810
```

## 3. 启用客户端

1. 等 Steam 下载完成。打开游戏的模组管理，启用 **SpireMate**，停用旧版 **SpireAdvisor**。若已订阅，请避免同时加载手动安装的同名副本。
2. 按游戏提示重启，按 **F4** 展开或收起聊天面板。点桌宠打开单行对话，联机交流选「队伍聊天」。
3. 联机时所有玩家使用相同游戏版本、模组版本和联机模组列表。由房主启动完整服务、建房和添加战斗 Bot，队员通过游戏原有邀请加入。公共聊天经房主转发。真人联机仍在测试中。

## 4. 房主添加战斗 Bot

1. 创建多人房间，进入选人大厅。点击上方的「＋ 添加 Bot」，再选一个职业或「随机职业」。聊天面板收起时也能使用。
2. 点击已有 Bot 可换职业或移除。真人与 Bot 合计最多四席。准备后如需修改，请先取消准备。
3. 快速加入默认只战斗。要让 Bot 参与公共聊天，打开「AI 队友」，选择席位并绑定公共角色。私聊角色不占战斗席位。

## 5. 配置聊天模型

只使用战斗推理时可以跳过本节。

在「酒馆 → 聊天设置」填写兼容 OpenAI Chat Completions 的地址、模型和密钥，保存后点「测试连接」。测试会发送问候，可能产生费用。公共模型由房主单独配置。

在酒馆选择艾可，打开「改名与性格」，保存名字艾力，再点「套用示例」或填写可信角色卡的本机 JSON / PNG 路径并点「应用人设」。保留原有外观和档案。「新建伙伴」会单独创建档案。设为默认后，收起面板与输入条可看事件气泡。开关在「设置 → 显示与记忆」。

在「陪伴档案」保存偏好。长期记忆开启后还可发送「记住：……」，模型成功回复后保留最近两条心愿，近期经历与心愿合计最多六条。关闭后暂停自动记录与对话注入，清空需连续确认两次。切换人设或改名重置模型短期上下文。

**手动配置** 首次正常启动服务后先按 `Ctrl+C` 停止，再编辑窗口显示的配置文件。配置位于用户主目录的 `.spiremate` 下。

| 用途 | 相对路径 |
| --- | --- |
| 本人私聊 | `private/companion_config.json` |
| 房主的公共频道 | `team/companion_config.json` |

保留其余设置，填写兼容 OpenAI Chat Completions 的服务地址 `api_base_url`、模型名 `model` 及服务商所需的 `api_key`。保存并重启服务。密钥以明文存放在本机，请勿上传配置或连同聊天记录分享。使用外部模型时，聊天内容、角色设定和启用的游戏上下文会发给所选服务商。

## 遇到问题

- **私聊未连接** — 确认自己的设备上 47813 服务已就绪，点击「重新连接」。模型调用失败时检查服务地址、模型名、密钥和额度。测试通过后再次发送保留的草稿。
- **工坊仍是旧版** — 在游戏模组列表确认版本。需要提前测试时可以使用上方私有客户端包，并停用旧版副本。

- **找不到模型** — 检查 Models 压缩包是否与 `Start.cmd` 同级，有没有被浏览器改名。校验失败时请重新下载。
- **服务未就绪** — 确认窗口仍开着，完整模式要有两行 Ready。若端口已占用，先关闭重复启动的服务。
- **想单独测试推理** — 关闭服务，在启动器目录运行 `.\Start.cmd --check`，Mac 使用 `sh Start.command --check`。出现 `SERVICE_CHECK_OK` 后检查程序会退出，游玩前需再次正常启动。这项检查不覆盖游戏加载、聊天 API 或真人联机。
- **换电脑** — 在新设备重新安装服务和模型，重新配置私人聊天。无需重复安装已由 Steam 下载的客户端。

[查看 0.2.3 服务源码和测试记录](https://github.com/GHh2203/spire_ai_learning/blob/release/spiremate-0.2.3/workshop/TEST-0.2.3.md)
