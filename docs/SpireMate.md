# SpireMate 尖塔搭子 · Steam 订阅安装指南

本指南覆盖 **0.1.2 测试客户端** 和旧版 0.1.0，游戏测试基线为《杀戮尖塔 2》v0.115.0。工坊条目仅对作者账号可见，私有下载需要相应 GitHub 权限。

## 先核对客户端版本

- 在游戏模组列表中确认 SpireMate 版本。已安装 **0.1.2** 的设备无需再下载客户端。已装 0.1.0 服务和权重的设备可以继续使用它们。
- 如 Steam 仍提供旧版，可从 [0.1.2 私有测试包](https://github.com/GHh2203/spiremate-models/releases/tag/v0.1.2) 的 Assets 下载 `SpireMate-Client-0.1.2.zip`。退出游戏，备份旧文件，停用旧的同名工坊副本，再把新包里的 SpireMate 文件夹解压到游戏的 mods 目录。保留原来的 models 目录。只启用一个 SpireMate，联机各端使用相同版本。
- [查看 0.1.2 源码与测试范围](https://github.com/GHh2203/spire_ai_learning/tree/release/spiremate-0.1.2/workshop)。真人房主带三名 Bot 的第一层停顿、中文输入法与 macOS 仍需实机复测。

**订阅只安装游戏客户端。** 战斗 Bot 使用本机 CPU 推理，无需 NVIDIA 显卡。聊天使用单独配置的语言模型。Steam 不同步模型、API 密钥、记忆或服务环境。

## 1. 选好玩法再下载

| 玩法 | 每台电脑需要的文件 | 谁启动服务 |
| --- | --- | --- |
| 单人带 Bot，或作为房主添加 Bot | 客户端、Service、Models | 玩家本人或房主 |
| 仅加入房主的队伍，使用公共频道 | 与房主同版本的客户端 | 房主 |
| 只和自己的角色私聊 | 客户端、Service | 本人使用私聊模式 |

登录有权限的 GitHub 账号，从 [v0.1.0 私有 Release](https://github.com/GHh2203/spiremate-models/releases/tag/v0.1.0) 的 **Assets** 里下载所需文件。Steam 与 GitHub 分别授权。若页面显示 404，检查登录账号及仓库访问权限。没有权限时请联系作者，公开源码压缩包不含模型。

- **Service** — `SpireMate-Service-0.1.0.zip`，约 1.1 MB。解压到可长期保留的目录。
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
2. 按游戏提示重启，按 **F4** 展开或收起聊天面板。私聊选私人频道，联机交流选公共频道。
3. 联机时所有玩家使用相同游戏版本、模组版本和联机模组列表。由房主启动完整服务、建房和添加战斗 Bot，队员通过游戏原有邀请加入。公共聊天经房主转发。真人联机仍在测试中。

## 4. 配置聊天模型

只使用战斗推理时可以跳过本节。

**0.1.2** 启动服务后，点击「聊天伙伴」即可导入自己的 PNG 或 JSON 角色卡，填写私聊服务地址、模型名与密钥并保存。角色不占战斗席位。「战斗 Bot」由房主开局前添加，每名占一席。公共频道的模型由房主在「设置」中单独配置。点击头像切换立绘，按 F4 收起聊天后可拖动桌宠。

**0.1.0 或手动配置** 首次正常启动服务后先按 `Ctrl+C` 停止，再编辑窗口显示的配置文件。配置位于用户主目录的 `.spiremate` 下。

| 用途 | 相对路径 |
| --- | --- |
| 本人私聊 | `private/companion_config.json` |
| 房主的公共频道 | `team/companion_config.json` |

保留其余设置，填写兼容 OpenAI Chat Completions 的服务地址 `api_base_url`、模型名 `model` 及服务商所需的 `api_key`。保存并重启服务。密钥以明文存放在本机，请勿上传配置或连同聊天记录分享。使用外部模型时，聊天内容、角色设定和启用的游戏上下文会发给所选服务商。

## 遇到问题

- **找不到模型** — 检查 Models 压缩包是否与 `Start.cmd` 同级，有没有被浏览器改名。校验失败时请重新下载。
- **服务未就绪** — 确认窗口仍开着，完整模式要有两行 Ready。若端口已占用，先关闭重复启动的服务。
- **想单独测试推理** — 关闭服务，在启动器目录运行 `.\Start.cmd --check`，Mac 使用 `sh Start.command --check`。出现 `SERVICE_CHECK_OK` 后检查程序会退出，游玩前需再次正常启动。这项检查不覆盖游戏加载、聊天 API 或真人联机。
- **换电脑** — 在新设备重新安装服务和模型，重新配置私人聊天。无需重复安装已由 Steam 下载的客户端。

[查看 0.1.0 服务源码和开发说明](https://github.com/GHh2203/spire_ai_learning/tree/release/spiremate-0.1.0/workshop)
