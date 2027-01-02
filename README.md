# MiniCPM-o Ryzen Studio · 创意制作台

把生活中的一个问题做成能现场验证的小应用，拍下模型如何回应，再用真实传播数据决定下一期。目标平台为 Windows x64、AMD Ryzen AI Max+ 395 / Max+ PRO 395 和 Radeon 8060S。此项目由社区独立开发。

**当前状态**　[E000 实测](perf/e000/MATRIX.md)已在 Windows 和 Radeon 8060S 上完成 MiniCPM-o 5.5 引擎的音视频回放、工具调用与语音输出。[Desktop 首次对话](reviews/m01-desktop-first.md)已在同一台机器上走通真实页面、本地推理、语音输出、工具调用与回执、会话释放；真人听感待本人体验。

## Windows 原生语音窗口

在已部署 #10 的机器上，双击 [windows-native/start.cmd](windows-native/start.cmd) 构建并打开独立的 `CPMoRyzen.exe`。可在服务加载期间单独测试麦克风和扬声器。此入口直接使用 Windows 的声音设备，通话通过本机 Desktop Core，不启动 Chrome。详见[原生客户端说明](windows-native/README.md)和[真机任务](missions/01-windows-native.md)。这条路径的真人采音和通话体验待验证。

## 旧版浏览器入口

已有 #8 的 B0-fixed 引擎和 #6 的 Desktop 源码时，按 [首次对话任务](missions/01-desktop-first.md) 编译桌面组件，运行 `python desktop_first.py --check` 和 `python desktop_first.py --smoke`。准备好后双击 [start-desktop.cmd](start-desktop.cmd)。它会打开上游 Desktop 网页、耗时卡和演示台。由本人接通麦克风和选择共享内容。Desktop 可在本机保存语音与转写。关闭用 [stop-desktop.cmd](stop-desktop.cmd)，或在启动器窗口按 Ctrl+C。

开场说“你好，能听见我吗？”听到回答后只共享耗时卡，试着把两倍说成三倍。合成测试、真人对话和可拍摄分别验收。引擎每单元约 1.65 秒慢于 1 秒节拍时，上游适配器会丢弃排队的音频单元；短句、留停顿比连续长句更容易被听全。纯音频通话中途切不到视频（`frontend-only` 没有后台模型做会话切换），开局就在“会话选项”里勾“视频”。单次通话约 10 分钟会填满 16K 上下文，到时挂断重连。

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

## Windows 部署资料

首次搭建参考 [部署资料](docs/windows.md)、[引擎构建](perf/README.md) 和 [E000 的 R1 修复](perf/e000/MATRIX.md)。8060S 和 ROCm 10.2 请使用上方专用入口。早期文档中的 `ryzen.py serve` 没有集成 E000 的两项修复。

## 持续制作

1. 看 [首批选题与实验安排](docs/editorial.md)，用制作台或 `python studio.py new 003-take "AI 场记"` 建目录。
2. 按 [工作规范](AGENTS.md) 建 GitHub Issue，按 [实拍与回传](missions/02-shoot.md) 完成一件作品。代码、脱敏证据、评审和返工都用同一个 PR。
3. 用 `python studio.py kit 001-backpack` 生成私有拍摄包。本人确认后在原账号公开发布，当天通过 [活动页](https://openbmb.cn/docs/community/minicpm-o-5-5-innovation-challenge) 提交原帖。应用不代发、不代投。
4. 制作台登记每个原帖并指定唯一投流帖，填官方确认金额。用 `python studio.py report` 在本机导出汇总页，按 [传播复盘](missions/03-review.md) 选下一题。

## 验证

运行测试前停止占用 8765 的演示台。测试不下载权重、不访问真实摄像头或社交账号。

```powershell
python -m unittest discover -s tests -v
node --test tests/scene.test.mjs tests/fc-bench.test.mjs tests/desktop-first.test.mjs perf/e000/probe.test.mjs
```

原始数据、账号后台、运行日志和模型放在被 Git 忽略的 `.local/`。不要强制加入版本库。MIT 适用于本项目原创代码。外部模型、代码和素材沿用各自许可证，见 [上游记录](docs/windows.md)。
