# SpireMate · 尖塔搭子

私人测试版 0.1.0，适配《杀戮尖塔 2》v0.115.0。聊天面板和联机逻辑在游戏内运行。推理与私聊通过本机回环端口提供。[工坊规则](https://megacrit.com/sts2-mod-rules/)要求外部服务由玩家自行启动。

## 订阅版安装

[查看安装指南和私有下载入口](https://github.com/GHh2203/spire_ai_learning/blob/learn/docs/SpireMate.md)

本版订阅只含客户端。单人使用战斗 Bot 或房主开房需另装 Service 和 Models。仅私聊可以使用 Service 的 `--chat-only` 模式。工坊和私有模型下载分别需要访问权限。

## 在另一台设备使用

1. 用订阅时的 Steam 账号安装游戏，等待创意工坊下载完毕。在模组管理里启用 SpireMate，同时停用旧的 SpireAdvisor。联机各端使用相同版本。
2. 安装 64 位 Python 3.12。解压服务包，保留整个 SpireMate 文件夹。本版订阅只含客户端。完整模式请把下载的 `SpireMate-Models-0.1.0.zip` 放在启动器旁边，无需手动解压。
3. Windows 双击 `Start.cmd`。Apple Silicon 设备使用原生 Python 3.12，在解压目录执行 `sh Start.command`。首次启动需要联网安装 CPU 依赖。Windows 已做本机测试，Mac 尚未实机验收，暂不支持 Intel Mac 自动安装。
4. 看到两个 Ready 后保持窗口开启，再启动游戏。F4 展开或收起。Ctrl+C 关闭外部服务。若只用私人聊天，在启动命令后加 `--chat-only`，无需权重。
5. 首次启动会在用户主目录下的 `.spiremate` 分别生成 `private/companion_config.json` 和 `team/companion_config.json`。如要接入真实聊天模型，停止服务后分别填写 `api_base_url`、`model`、`api_key`，保存后再启动。密钥以明文保存在本机，不要上传配置。聊天会把对应频道的内容、角色设定与允许的游戏上下文发送给所选服务商。配置和记忆不随 Steam 订阅同步。

## 检查

- 运行 `Start.cmd --check` 或 `sh Start.command --check` 验证 11 个权重的 SHA-256、聊天端口 47813 和单人/多人共用的 47810。检查使用临时聊天数据，成功会显示 `SERVICE_CHECK_OK` 并退出。
- 若 Steam 安装在自定义位置，可指定 `--models "模型目录"`，目录内应有 `solo`、`coop`、`router`。校验失败时先等待下载完成，不要关闭哈希验证。
- Python 与 PyTorch 已配置好的设备可直接执行 `python workshop/service.py`。仓库源码从项目根目录执行该命令，解压包从含 Start.cmd 的目录执行。

## 开发和分发

从仓库根目录使用 Windows 开发环境，先运行 `windows/dev.ps1 -Task Playtest -SmokeOnly` 和 `windows/dev.ps1 -Task Capture`，再运行以下命令。路径参数分别对应上一步的隔离测试目录、预览图和仓库外的专用上传目录。

```powershell
python workshop/build.py --qa "测试目录" --image "windows/preview/captures/scene-2.png" --out "私有上传目录"
python workshop/package_service.py "../SpireMate-Service-0.1.0.zip"
```

请选仓库以外的专用上传目录。打包程序生成本地文件，默认私密。不要将含模型的目录、上传记录、账号 ID 或个人配置提交到公开仓库。工坊清单、服务脚本和测试源码可以独立审阅。基于 YuuLuo 的 SpireAdvisor，随包保留 MIT 许可。
