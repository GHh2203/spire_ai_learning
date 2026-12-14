# SpireMate · 尖塔搭子 0.2.2 测试版

[0.2.2 游戏实测与托管输入框修复](TEST-0.2.2.md)

[0.2.1 大厅选角、商店修复和私聊测试](TEST-0.2.1.md)

[0.2.0 角色酒馆、陪伴档案和战斗小队使用说明](TEST-0.2.0.md)

[下载 0.2.2 客户端（需要私有仓库访问权限）](https://github.com/GHh2203/spiremate-models/releases/tag/v0.2.2)

下方保留 0.1.2 基线与通用开发说明。

[安装与下载指南](https://github.com/GHh2203/spire_ai_learning/blob/learn/docs/SpireMate.md) · [单人与多人共用权重实验](../windows/COOP_SHARED.md)

适配《杀戮尖塔 2》v0.115.0。客户端测试版继续配合 0.1.0 CPU 服务与 11 份权重使用。客户端源代码公开，模型、服务安装包和测试客户端通过有访问权限的私有渠道提供。工坊仅供作者账号测试。

## 0.1.2 改动

- 聊天伙伴与战斗 Bot 分开添加。私聊有独立的角色卡导入、连接提示和模型配置。输入框发送后保持焦点，回复失败时尝试保留草稿。点击头像可切换默认立绘，F4 收起聊天后可拖动桌宠。
- 调整 Bot 轮询和出牌等待，增加地图投票与共享事件投票重试。模型回复异常时可以退回合法动作，可能影响策略表现。游戏原有动作队列和动画保留。
- 工坊构建排除训练宿主加载器。[静态引用检查](audit/Program.cs)用于构建自检，最终审核看官方上传工具的 status 回执。

## Windows 测试结果

| 范围 | 已验证 |
| --- | --- |
| Godot | 74 项界面与调度检查通过 |
| 发布 DLL 回环 | 10 组补丁安装、私聊配置保存、私聊和公共频道隔离、三个 Bot 的席位上限。聊天回复由本地模拟服务提供 |
| 四席测试宿主 | 种子 41103，进阶 10，第 4 层主动停止，140 步，各席出牌 22、18、20、22 张。请求 P95 为 109.65 毫秒，不含画面渲染与游戏动画 |

四席测试宿主未经过真人联机大厅。真人房主带三名 Bot 的第一层停顿、整局稳定性、中文输入法、真实聊天 API 与 macOS 仍需实机复测。

## 在另一台设备使用

1. 用订阅时的 Steam 账号安装游戏，等待创意工坊下载完毕。在模组管理里启用 SpireMate，同时停用旧的 SpireAdvisor。联机各端使用相同版本。
2. 安装 64 位 Python 3.12。解压服务包，保留整个 SpireMate 文件夹。本次订阅只含客户端。使用完整模式时，把下载的 `SpireMate-Models-0.1.0.zip` 放在启动器旁边，无需手动解压。
3. Windows 双击 `Start.cmd`。Apple Silicon 设备使用原生 Python 3.12，在解压目录执行 `sh Start.command`。首次启动需要联网安装 CPU 依赖。Windows 已做本机测试，Mac 尚未实机验收，暂不支持 Intel Mac 自动安装。
4. 看到两个 Ready 后保持窗口开启，再启动游戏。F4 展开或收起。Ctrl+C 关闭外部服务。若只用私人聊天，在启动命令后加 `--chat-only`，无需权重。
5. 0.1.2 可点击「聊天伙伴」配置私聊，房主可在「设置」内单独配置公共 API。若需手动编辑，首次启动会在用户主目录下的 `.spiremate` 分别生成 `private/companion_config.json` 和 `team/companion_config.json`。如要接入真实聊天模型，停止服务后分别填写 `api_base_url`、`model`、`api_key`，保存后再启动。密钥以明文保存在本机，不要上传配置。聊天会把对应频道的内容、角色设定与允许的游戏上下文发送给所选服务商。配置和记忆不随 Steam 订阅同步。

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

只打包客户端时给 build.py 增加 `--client-only` 参数，选择一个独立的空目录。请选仓库以外的专用上传目录。打包程序生成本地文件，默认私密。不要将含模型的目录、上传记录、账号 ID 或个人配置提交到公开仓库。工坊清单、服务脚本和测试源码可以独立审阅。基于 YuuLuo 的 SpireAdvisor，随包保留 MIT 许可。
