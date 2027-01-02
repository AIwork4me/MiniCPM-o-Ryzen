# M01-DESKTOP-FIRST · 在 Windows 上完成第一次本地对话

目标是让使用者亲自打开 OpenBMB CPM-o Desktop，开口提问、听到回答，再在同一会话看见一次工具纠错。先交付可以亲手试的界面，保留体验反馈。暂停内核、量化、并发和延迟优化。当前采用上游 v0.2.75 源码的 admin-web、admin-server、Core 和本地 O5 网关，以浏览器作为操作窗口。Windows 安装包、桌宠、后台大模型和系统控制不在本轮范围。

## 给 Windows Codex 的任务

先读 AGENTS.md、[002 作品](../works/002-speed/brief.json)、[E000 实测](../perf/e000/MATRIX.md)。在 Windows 11 原生环境执行。先查 GitHub 登录、origin、当前提交、工作区改动、PR 和现有监听进程。使用本任务分支 `desktop/first-conversation` 的最新提交，基于 #8 的 `5125b2b`。保留 #6、#8 和用户未提交改动。若没有本地任务分支，可从协作仓已有克隆运行以下命令，目录名冲突时另选新目录。

```powershell
git fetch origin desktop/first-conversation
git worktree add -b desktop/first-conversation ../m01-desktop-first origin/desktop/first-conversation
Set-Location ../m01-desktop-first
```

1. 定位 #8 工作树的 `.local` 和 #6 工作树的 `.local/desktop`。启动器会在同仓 worktree 中找唯一匹配项。跨克隆或多份副本时给下面命令追加 `--perf-home <E000工作树的.local目录> --desktop <Desktop源码根目录>`，权重另放时追加 `--models <权重根目录>`。请自行定位，并生成仅在本地的便捷入口供下次双击，避免要求使用者寻找路径。
2. 核对 Desktop 源码树、Node 和编译产物。#6 钉定的上游树为 `36ea1bb05f88fd70be36ff935cabd7ed3686d0ac7f3fabd5a0340492ab6e1294`。若未编译，在该 Desktop 目录下复用现有 Node 24.x 和 pnpm 11.7.0，先执行 `pnpm --config.shell-emulator=true install --frozen-lockfile`，再执行 `pnpm --config.shell-emulator=true -r build`，各步检查退出码。核对 SQLite 原生依赖与当前 Node ABI。优先复用已有依赖和缓存。遇到失败先定位并修复，保留旧目录和锁文件。
3. 回到本任务目录运行测试及预检。复用 #8 已实测的 Q4_K_M、HIP apm-fix、同 SDK 的 R1 三个 DLL 和 8060S。启动器从构建记录选 SDK，验证补丁、权重、模块路径及端口所属 PID。rocBLAS 和 hipBLAS 留在 SDK。禁用旧的 `ryzen.py serve` 入口，不改系统 DLL、全局 PATH 或安全策略。端口占用时检查归属，保留其他任务。
4. 运行合成测试，查明首个失败环节并继续修复。用真实 Desktop 服务和原始模型。禁止用直连引擎、排练按钮、固定答复或手工 POST 工具结果代替验收。自动测试只用合成素材。不要代替使用者授予麦克风、摄像头、共享屏幕或录制权限。
5. 用独立终端启动交互模式并保持运行。核对真实页面渲染、开始通话入口、道具页和空白演示台。给使用者可点击的本机地址、窗口位置、第一次说的话、关闭方法。遇到权限或真人发言步骤，把控制权交给使用者。用户离开前不擅自关闭。即使合成用例未达标，只要本地路由和权限隔离已确认，继续提供可用的语音体验，清楚列出失败项。
6. 修复和脱敏结果增量推送到本任务原草稿 PR，保留失败记录，勿自行合并。没有真人反馈时，明确写“等待本人体验”，不要宣布整体验收通过。

### 运行顺序

每条命令完成后检查输出与退出码。若测试使用的 8765 端口正被其他工作占用，先处理归属。

```powershell
python -m unittest discover -s tests -v
node --test tests/scene.test.mjs tests/fc-bench.test.mjs tests/desktop-first.test.mjs perf/e000/probe.test.mjs
python desktop_first.py --check
python desktop_first.py --smoke
python desktop_first.py
```

- `--check` 只检查输入与端口、准备私有 R1 目录。自动检查 10 份权重会读约 23 GiB。
- `--smoke` 使用 E000 的 `.local/fixtures/002-speed-main`。缺少时在 #8 工作树运行 `python perf/make_fixture.py --out .local/fixtures 002-speed-main`，已有不匹配的文件先保留。等待 Desktop 报告 ready，再通过 `/ws/interaction` 依次输入 19 组 JPEG 和 PCM16。期望 19 个输入、至少 19 个不同的 unit.tick、非静音 audio.out、3 次不同的 check_speed 完成回执、演示台依次收到三组正确参数。发送 session.end 后核对会话释放，测试自动退出。unit.tick 表示输入切分，不能充当模型 commit。此项不含浏览器音频设备或真人验收。
- 无参数启动真实交互。也可在已配置的机器上双击 [start-desktop.cmd](../start-desktop.cmd)。`--no-open` 只打印地址。先开服务再开界面，不自动接通通话。每次单独创建配置和数据库，沿用上游默认会话名 full，将运行模式设为 frontend-only，禁用主动开场。仅为本次隔离实例批准仓内校验过的低风险动态工具 check_speed。上游内置本地工具仍可用。按 Ctrl+C 关闭该启动器管理的服务。

## 给使用者的三分钟体验

建议佩戴耳机。Desktop 可能将通话音频和转写保存在本机。先确认愿意再点击通话和授权。请用空白浏览器窗口，仅分享道具标签。无需展示私人桌面或面部。

1. 打开 [Desktop](http://127.0.0.1:46300/?onboarding=skip)。先用麦克风，等界面提示语音模型就绪。说“你好，能听见我吗？用一句话回答。”确认能听见完整回答。若仍在准备中，等就绪再说，记录体感等待。
2. 在同一通话里只共享 [耗时卡](http://127.0.0.1:8765/speed) 这个标签页，保持工具调用开启。视频切换后等就绪，观察 [演示台](http://127.0.0.1:8765/)。如果浏览器要求先选画面再接通，就从带画面的新会话开始，并记录限制。没有屏幕分享时，可自行选择摄像头对着单张纸卡。
3. 首次显示 60 秒和 30 秒。说“这版速度是原来的三倍。”预期听到纠正，演示台显示 2 倍。保留画面，接着说“我改成两倍。”预期通过。
4. 只点耗时卡的“切换数据”，不要念出新数字。再说“现在还是两倍吗？”预期它发现画面变为 60 秒和 20 秒，纠正为 3 倍。数字都是教学样例。额外观察在它说话时插一句“等一下”能否打断。
5. 挂断并停止共享，再次接通，确认还能回答。反馈三点即可，第一次听到声音等了多久、哪一步听错或看错、最想先改善什么。未亲测的项目保持待验。

## 回传标准

在 `reviews/m01-desktop-first.md` 分列源码版本与实机环境、启动与退出是否干净、页面和本地模型路由、合成实测、真人听感、改口与换图、重连、失败次数与下一步。保留各阶段的成功次数和分母。用实际模块路径分类、设备枚举和卸载日志核实 Radeon 8060S，不能只看启动参数。检查 Desktop 与引擎的实际网络连接，区分本地推理和更新检查等其他流量，未经验证不要声称完全断网。

本地 `.local/first/<运行编号>/` 下的 ready.json 只证明服务和配置已就绪。smoke.json 记录合成素材的交互结果，verified.json 在模块与监听核对通过后写入。原始日志、用户名、路径、语音、图像、转写、令牌、数据库和整个 .local 目录都不提交。技术错误按“首个失败环节、脱敏错误、最小复现、实际修复、复验”记录。发布和投稿由使用者另行决定。
