# M01-DESKTOP-FIRST · Windows 实机记录

- 分支 `desktop/first-conversation`（草稿 PR #10），基于 #8 `5125b2b` 的 B0-fixed。执行日期 2027-01-01，本机 Windows 11，所有时间为本地时间。
- 复现：在任务工作树依次运行 `python -m unittest discover -s tests`、`node --test tests/scene.test.mjs tests/fc-bench.test.mjs tests/desktop-first.test.mjs perf/e000/probe.test.mjs`、`python desktop_first.py --check`、`python desktop_first.py --smoke`、`python desktop_first.py`。
- 结论先行：**真实 Desktop 页面、本地模型推理、语音输出、工具调用与回执、会话释放都已在 8060S 上实测走通；smoke 的“3 次按序调用”未达标，根因是上游 o5-adapter 的丢帧流控与引擎每单元约 1.65 秒的处理速度冲突。真人听感、改口、换图、重连均未验证，等待本人体验。**

## 源码版本与实机环境

| 项 | 值 |
| --- | --- |
| Desktop 源码 | OpenBMB CPM-o-Desktop v0.2.75 公开快照，树 `36ea1bb0…`（#6 钉定），`git status --untracked-files=no` 干净；`dist/` 为 #6 已编译产物，未重编 |
| 引擎 | `de250a94` + `perf/windows-compat.patch`（`98acd0c1…`）+ `perf/e000/audio-6da8aec9.patch`（`984fcd7f…`），`perf/hip-apm-fix/bin/llama-omni-server.exe` `675b7234…`（#8 B0-fixed） |
| 运行库 | R1 私有目录 `.local/perf/e000/rt/R1-675b7234f250/`：`amdhip64_7.dll 10.0.3686.0`、`rocm_kpack.dll`、`amd_comgr.dll 3.5.0.0` 与构建 SDK（THE ROCK gfx1151 10.2.0）逐字节一致 |
| BLAS | `rocblas.dll 5.8.0.0`、`hipblas.dll 3.8.0.0`、`libhipblaslt.dll 1.5.0.0` 留在 SDK `bin/`（lazy 库布局 `rocblas/library/gfx1151/TensileLibrary_lazy_gfx1151.dat`） |
| Node / Python | Node 24.16.0，Python 3.13.13 |
| 权重 | `MiniCPM-o-5_5-Q4_K_M` 及 9 个组件文件，`--check` 每次重算 SHA256，10/10 通过（约 30 秒） |
| GPU | WMI：`AMD Radeon(TM) 8060S Graphics`，驱动 32.0.22032.6002 |

## 启动与退出

| 阶段 | 结果 | 说明 |
| --- | --- | --- |
| 分支获取 | PASS | github.com git 传输在本机不可达，改用 `gh api` 逐 blob 校验 SHA 重建 `c3aa19f`（树 `1c8e8be2…` 一致），独立工作树 `m01-desktop-first`，未触碰主仓和 perf 工作树的未提交修改 |
| Python 测试 | PASS 30/30 | 含新增 `test_stop_signals_only_recorded_port_owners`、lazy 库布局用例 |
| Node 测试 | PASS 28/28 | 端口空闲时；正式环境运行期间 `scene.test.mjs:55` 固定监听 8765 会 `EADDRINUSE`，属环境占用，停服后重跑 28/28 |
| `--check` | PASS | 第 1 次失败：`Missing SDK rocblas/library/TensileLibrary.dat`，修复后 3/3 通过 |
| 引擎启动 | 6/6 | 冷启动约 36 秒到 `/health` `{"engine":"comni","status":"ok"}`（smoke ×3、正式 ×3） |
| Desktop 核心 | 6/6 | Node 侧加载 `@cpmo/core`（含 SQLite 原生模块）无报错，`ready.json` 6/6 写出 |
| 退出 | PASS（标记路径） | smoke 三次由启动器 `finally` 收尾；`--stop` 实机 1/1：0.78 秒内 "Stopping this run."，四端口释放、零残留进程。**未产生 ROCm 卸载日志**；窗口内 Ctrl+C 未能在本会话验证（见下） |

## 页面与本地模型路由

- 真实页面渲染（内置浏览器加载 `http://127.0.0.1:46300/?onboarding=skip`）：标题“CPM-o Desktop 管理界面”，侧栏完整，主区“下午好。”、**“开始说话”** 按钮 `enabled: true`、音频设备、会话摘要“文本 + 语音 · 工具调用 · 共同记忆 · 标准档”。截图确认布局正常。
- 开始页横幅“还不能开始：任务模型未就绪 / 去设置”是上游体检提示（`StartNotice`），`StartPage.start()` 无就绪守卫；`frontend-only` 档位不使用任务模型。
- 演示台 `http://127.0.0.1:8765/` 渲染“等你开讲 / 请出示两组耗时，再说出倍数 / EVENT 00”，`rehearsal:false`；耗时卡 `/speed` 渲染 60 秒 / 30 秒 / “切换数据”。
- 端口归属（正式环境）：`19095` = 引擎 PID，`46300 / 8066 / 8765` 同一 Node PID；`/api/v1/interaction/live` 由 Desktop 持有会话。
- 模块路径分类（`Get-Process -Module`，引擎进程）：`appdir` = amdhip64_7 / rocm_kpack / amd_comgr；`sdk/bin` = rocblas / hipblas / libhipblaslt；未出现 System32 驱动版 `amdhip64_7.dll`（10.0.3661.0）。
- 设备枚举：引擎日志 `vision weights using ROCm0 backend`、`CLIP using ROCm0 backend`、`flowGGUFModelLoader init_backend device=gpu:0, backend=ROCm0`；本机唯一 ROCm 设备即 Radeon 8060S。默认日志级别不打印设备名，未为取证改动启动参数。
- 网络（`Get-NetTCPConnection`）：引擎进程仅 `Listen 19095`，无任何外联；Desktop Node 进程在关闭 ASR 自动下载后全部连接为回环。关闭前观察到 4 条 443 外联（`13.32.121.65`、`104.250.143.22`），对应上游 `recording` 插件自动下载 sherpa-onnx 模型（约 330 MB，每次新数据目录都会重下）。现以官方进程开关 `CPM_ASR_AUTO_DOWNLOAD=0` 关闭，录音转写功能不可用，语音回路不依赖它。**不声称完全断网**：更新检查等其它路径未逐一验证。

## 合成实测（真实 Desktop + 真实模型，`--smoke`）

输入 `002-speed-main`：19 秒，2 秒“三倍”、7 秒改“两倍”、12 秒画面换 20 秒、13 秒“还是两倍”。期望 3 次按序 `check_speed(60,30,3)/(60,30,2)/(60,20,2)`。

| 次 | ready | 发送 | tick | 非静音 audio.out | 完成回执 | 丢帧 | 演示台收到 | 释放 | 结果 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 17:12 | ✓ | 19/19 | 19 | 4 | 0 | — | [] | — | FAIL |
| #2 17:19 | ✓ | 19/19 | 19 | 2 | 0* | 6（账本） | `[{60,20,2}]` | — | FAIL |
| #3 17:31 | ✓ | 19/19 | 19 | 4 | 1 | 8 | `[{60,30,2}]` | ✓ | FAIL |

\* #2 的回执计数仍是旧逻辑（见失败 2），账本证明该次调用已完成并回填。

### 失败 1 · `check_speed` 不在会话工具面（#1）

- 首个失败环节：`response.tool_call.done` 带 `error: "no tool definition matched function name: check_speed"`；`session.init` 的 `system.tools` 只有 `show_card / get_current_time / calculate`。模型凭提示词猜出调用，参数成了 `"60秒"` 字符串。
- 根因：`frontend-only` 只放行“纯本地三件套 ∪ `frontendTools` 中能在 brain 工具表解析到的名字”；brain 闸门在 `tools.switchOverrides.<name>.background === false` 时判 `enabled:false`。启动器自己写了 `background:false`。
- 修复：`background:true`（档位总闸仍硬禁后台回路，只影响名字解析）。复验：#2 的 `system.tools` = `show_card / get_current_time / calculate / check_speed`（含 JSON Schema），调用参数变为数字。
- 残留：启动日志仍有一次 `frontendTools 含未知工具「check_speed」已跳过`（配置装载早于工具批准，会话初始化时重新解析）。

### 失败 2 · 桌面会话永远收不到 `foreground.tool`（#2）

- `interaction-bridge.emitForegroundTool` 首行 `if (this.surface !== 'coding') return`，协议注释写明该帧只在 coding 前台下发；smoke 用 `surface:'desktop'` 却靠它计数，`completedTools` 恒为 0。
- 修复：回执改查 Desktop 自己的 `GET /api/v1/metrics/events?kind=tool_call_ms`（`payload.name/status`），丢帧查 `kind=unit_dropped`；未达标时也执行 `session.end` 并记录 `released`。复验 #3：`completedTools:1`、`dropped:8`、`released:true`。

### 失败 3 · 上游流控丢帧，3 次调用凑不齐（#2、#3）

- 账本（#2）：浏览器 1 秒/单元送 19 个，o5-adapter 只转发 13 个到引擎（`input_id` 002,003,005,006,008,009,011,013,015,016,018,019），引擎每单元约 1.65 秒提交（`fc spoken` 3 token ≈1.1 秒 + 编码器 ≈0.3 秒，与 E000 直连基准逐行相同）。
- 根因：`ack-queue.ts` 默认 one-in-flight，暖机后队列上限 `MAX_QUEUED_UNITS = 2`，满则丢最旧（“确定性保实时延迟”）。引擎慢于 1 秒节拍，模型只是在“听”时也稳定丢约 40% 单元，三句话各被切掉一段；#2 听到第三句、#3 听到第二句，各完成 1 次正确调用。
- 对比：E000 直连为开环发送，19/19 全部进引擎内部队列，3/3（长稳 36/36）。
- 上游无配置出口：`disableUnitAck` 仅由 `DIALECTS_WITHOUT_ACK` 推导；pipeline 模式要求 LivePilot 且 `mediaMode==='audio'`（无视觉）；`UnitFramer` 硬编码 1 秒单元。浏览器真机路径同为连续发送（无 VAD 门控），**真人体验会有同样的丢音**。
- 本轮不做法子级修复：改上游、换网关、放慢 smoke 节拍都属绕过，性能优化已冻结。

### 失败 4 · 纯音频通话中途切不到视频（本人反馈）

- 现象：语音通话中切换视频无效；服务端没有新一代连接，`GET /api/v1/sessions/<id>/rotation` 为 `null`、`/rotations` 为 `[]`。
- 根因：浏览器发 `control media.video.on` → 桥接层 `requestMediaMode('video')` → `sessionRotation.switchMedia()` 需要该会话的 RotationHost；`attachRotationHost()` 在 `backendOff`（frontend-only / duplex-only）时直接返回（上游注释：会话切换与记忆压缩都要后台模型整理 carryover）→ `switchMedia` 回“该会话不在进行中” → 浏览器收到 `session.rotation{phase:'failed', trigger:'media'}`。属上游设计，无配置出口。
- 处理：按任务书预案“从带画面的新会话开始”——开始页勾“视频”，“视频来源”选“屏幕共享”，只共享耗时卡标签。不切回 `full` 模式（后台模型不可用，切换仍会在 carryover 失败）。真人视频会话的识别与工具调用 **待验证**。

### 走通的真实闭环（#2 账本）

`response.tool_call.done <function name="check_speed"><param name="before">60</param><param name="after">20</param><param name="claim">2</param></function>` → Desktop 执行 `node entry.mjs` → 演示台 `/call` 记录 `{60,20,2}` → `input.tool_result` “这句再来一遍。口播 2 倍，按耗时计算 60 ÷ 20 ≈ 3.00 倍” → 模型口播 “优化前六十秒，优化后二十秒，实际是三倍”。

## 真人听感、改口与换图、重连

听感质量、改口、换图、打断、重连均 **UNKNOWN**，等待本人体验。自动测试不含浏览器音频设备、麦克风授权、屏幕共享与真人发言，这些步骤未代替使用者执行。首轮真人反馈如下。

### 首轮真人反馈（2027-01-01 晚，本人操作）

| 通话 | 上行单元 | `uplink_rms` 范围 | 本人观察 | 结果 |
| --- | --- | --- | --- | --- |
| 21:06 `sess_d61244a4` | 566 | 全部 -120 | 电平条不动；改用文字输入 | 语音未送达 |
| 22:58 `sess_d45f0bdf` | 636 | 全部 -120 | 同上；23:09 会话被 `context_full` 关闭 | 语音未送达 |
| 23:14 `sess_0a25dd5f` | 324+ | 全部 -120 | 同上 | 语音未送达 |
| 23:39 `sess_ae0dbb01` | 19 | -26 … -65，无全零单元 | “看到电平变了” | **麦克风链路通** |

- 前三次：服务端 `session.state` 为 `muted:false`、`backendPhase:ready`、输入未暂停，文字两次均得到语音回答（“你好呀，我在的……”“你好，我是面壁小钢炮……”），说明问题只在浏览器采集一侧。只读排查：Chrome 159 站点权限允许、无自动播放限制与策略；系统默认录音设备“阵列麦克风 (AMD Audio Device)”活动且未静音；Shokz OpenMove 蓝牙耳机处于半连接（蓝牙已连接，音频端点自 12-27 起不存在）；Chrome 已连续运行 10 小时。Windows `ConsentStore` 的最近使用记录在本机不可靠（停在 10 月），未据此下结论。
- 改变：本人插入有线耳机（“麦克风 (小米Type-C耳机)”成为默认录音设备）并重启 Chrome 后，第四次通话上行正常。**根因未隔离**：默认录音设备、Chrome 音频服务重启、Shokz 半连接三个变量同时改变，只能确认“有线耳机 + 重启 Chrome”这组操作有效。
- 纯语音模式 `unit_rtt_ms` 0.6–1.9 秒，前三次通话 `unit_dropped` 共 3 个；丢帧问题只出现在带画面的合成回放。
- `context_full`：静音会话每秒约 26 token，约 10 分钟填满 16K 上下文后服务端关闭会话。单次通话需控制在 8 分钟内或挂断重连。

## 一键启动与关闭

- 启动：桌面快捷方式“CPM-o Desktop 本地对话”→ `start-desktop.cmd`（约 80 秒后就绪，自动在默认浏览器打开 Desktop、耗时卡、演示台三个标签）。实机 3/3 次就绪，Chrome 对 46300/8765 端口保持连接。
- 关闭：桌面快捷方式“CPM-o Desktop 关闭”→ `stop-desktop.cmd`。`--stop` 先核对 `.local/first/current.json` 记录的 PID 仍持有 19095/46300 端口，再写入运行目录下的 `stop` 标记；启动器轮询到标记后走与 Ctrl+C 相同的收尾（Node 关 stdin → 引擎终止 → 删除记录）。实机 1/1 通过。
- 失败记录：首版 `--stop` 用 `GenerateConsoleCtrlEvent` 发真实 Ctrl+C，返回成功但启动器无反应（30 秒后端口仍占用）。根因与 E000 记录一致：从代理 harness 启动的进程树继承“忽略 Ctrl+C”标志。故改为标记文件；该失控实例已按 PID + 端口归属核对后手动终止。**当前运行实例由本会话启动，请用“关闭”快捷方式，不要依赖窗口 Ctrl+C。**

## 下一步

1. 真人按任务书三分钟流程体验，回传三点反馈。
2. 向上游反馈：慢后端下 o5-adapter 丢最旧策略需要可配置上限或可关闭；或引擎把每单元压到 1 秒内（性能线恢复后）。
3. 可选：让 smoke 的通过条件区分“链路正确”与“3/3 听全”，避免把上游流控问题记成链路失败。
