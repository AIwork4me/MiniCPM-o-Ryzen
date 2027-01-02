# MiniCPM-o Ryzen Studio · 创意制作台

把生活中的一个问题做成能现场验证的小应用，拍下模型如何回应，再用真实传播数据决定下一期。目标平台为 Windows x64、AMD Ryzen AI Max+ 395 / Max+ PRO 395 和 Radeon 8060S。此项目由社区独立开发。

**当前状态**　制作台、两套交互、道具页和投稿台账可脱离模型运行。Windows 编译、O5 会话、GPU 卸载、音视频和打断效果仍需真机验收。排练不含推理，没有参赛或投流记录。

## 研发策略

**先把 Radeon 8060S 的 MiniCPM-o 5.5 推理性能做到极致，再利用 OpenVINO 和 NPU 扩展异构能力。**

视频对话要能一直聊下去。每秒送入一段音视频时，先让处理队列不再持续增长，再缩短用户说完话到听见回答的时间。比较时保持画面细节、语音质量和工具调用能力一致。

1. **先优化 Radeon 8060S。** 在 Windows + ROCm 上优先优化混合专家模型（MoE）的逐词元解码和预填充，分别验证语言模型与语音合成的 HIP Graph，防止解码提速却拖慢首音。
2. **再验证 CPU + OpenVINO。** 在 GPU 基线稳定后，把音频编码器放到 Zen 5 CPU 上做对照，检查释放的 GPU 资源能否缩短整段对话的等待时间。
3. **暂缓 NPU 视觉编码器的深度适配。** 保留已有实验。等真实模型能在 NPU 上执行，并且视觉编码确实限制响应速度时，再评估投入。

[为什么现阶段暂缓 NPU？查看实测证据、收益估算和重启条件](docs/performance/NPU_INVESTMENT.md)

## 先试作品，再装模型

在项目根目录运行 Python 3.10+，建议 3.12。排练另需 Node.js 22.23.3 或兼容版本。

```powershell
python panel.py
```

打开 [本机制作台](http://127.0.0.1:8770)。选择作品，复制任务，查看分镜或打开道具页。新选题先填编号与片名，再由 Codex 补齐作品目录。实测后填运行方式、结果、证据引用和授权核对，保存并重新生成拍摄包。若演示失败，记录真实失败点并同步修改文案。

在另一个终端任选一个作品排练，打开 [竖屏演示台](http://127.0.0.1:8765)。用 Ctrl+C 结束后再换作品。

```powershell
node scripts/board.mjs 001-backpack
node scripts/board.mjs 002-speed
```

| 作品 | 观众看什么 | 演示工具 |
| --- | --- | --- |
| [爸，那是你的工牌](works/001-backpack/brief.json) | 临时取消牛奶，拿工牌冒充校卡 | 根据模型上报的类别核对清单 |
| [我刚说快了三倍，AI 就叫停了](works/002-speed/brief.json) | 先改口，再只换画面数字 | 用同任务前后耗时核对口述倍数 |

标题是待验证的创意。没有实际叫停就改标题。可打印 [无真实身份信息的道具](web/props.html)。

## Windows 真机

先读 [部署与排错](docs/windows.md) 和 [第一项任务](missions/01-windows.md)。Python 直接调用 Git、CMake、pnpm 和 Node。模型包约 22.97 GiB，默认从 ModelScope 获取，支持指定现有目录。以下命令会下载、构建和启动本机服务。

```powershell
python ryzen.py doctor
python ryzen.py setup --backend hip
python ryzen.py serve --backend hip --work 001-backpack
```

打开 [CPM-o Desktop 源码版界面](http://127.0.0.1:46300) 和 [演示台](http://127.0.0.1:8765)，按部署文档选择本机端点、审核工具、配置提示词。仅在授权后开启麦克风和摄像头。服务只绑定回环地址。第三方软件是否联网仍需单独验证。

## 持续制作

1. 看 [首批选题与实验安排](docs/editorial.md)，用制作台或 `python studio.py new 003-take "AI 场记"` 建目录。
2. 按 [工作规范](AGENTS.md) 建 GitHub Issue，按 [实拍与回传](missions/02-shoot.md) 完成一件作品。代码、脱敏证据、评审和返工都用同一个 PR。
3. 用 `python studio.py kit 001-backpack` 生成私有拍摄包。本人确认后在原账号公开发布，当天通过 [活动页](https://openbmb.cn/docs/community/minicpm-o-5-5-innovation-challenge) 提交原帖。应用不代发、不代投。
4. 制作台登记每个原帖并指定唯一投流帖，填官方确认金额。用 `python studio.py report` 在本机导出汇总页，按 [传播复盘](missions/03-review.md) 选下一题。

## 验证

运行测试前停止占用 8765 的演示台。测试不下载权重、不访问真实摄像头或社交账号。

```powershell
python -m unittest discover -s tests -v
node --test tests/scene.test.mjs
```

原始数据、账号后台、运行日志和模型放在被 Git 忽略的 `.local/`。不要强制加入版本库。MIT 适用于本项目原创代码。外部模型、代码和素材沿用各自许可证，见 [上游记录](docs/windows.md)。
