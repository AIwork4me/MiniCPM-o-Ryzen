# E000 · Windows 原生 HIP 全双工故障定位

用于 [M01-PERF](../../missions/01-perf-rocm102.md)。目标是找到第一个不再返回的步骤，保留可以复现的失败。在独立分支、独立源树与构建目录使用。这里的文件不会自动改变现有引擎、启动器或性能测试。模型、工具和声音配置沿用基线。所有输入用已校验的合成素材。

## 先核实实验对象

- 记录引擎 SHA、Windows 兼容补丁摘要、候选补丁摘要、exe SHA-256、SDK、驱动、端口、子 PID、输入与参考音频摘要。其他任务使用 GPU 时先做离线检查，实机对照串行执行。只管理自己的进程。
- 在客户端连接前，检查 `(Get-NetTCPConnection -LocalPort $Port -State Listen).OwningProcess` 与启动的服务器 PID 相同。用独立的回环端口。端口检查和客户端都要改。比如专用 19195。
- 把 `MTMD_BACKEND_DEVICE`、`OMNI_O5_VPM_FLASH_ATTN`、`GGML_CUDA_DISABLE_GRAPHS`、`OMNI_E000_ENCODERS` 的**最终值**写进私有运行记录。核对 APM 权重和执行上下文的实际日志。公开版 [prepare_env](../../perf_ryzen.py) 仅在 apm-device 组写入设备。组合实验在本地 runner 清理环境之后设置，或在单独的受控进程里直接启动。不要靠父进程变量猜测。组合实验另存标识，不并入原始组。
- 在启动后、加载时和握手后记录服务器实际加载的 amdhip64_7、rocm_kpack、amd_comgr、rocBLAS、hipBLAS 路径类别和文件摘要。模块尚未加载时标明阶段。单独运行 hipInfo 不能替代这个证据。
- 若发现 System32 与 SDK 运行库混用，先保留原始复现，再用同一 exe 的副本做应用目录对照。依照 [AMD Windows llama.cpp 说明](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html#copy-the-hip-runtime-libraries)，从同一受信任的 10.2.0 SDK 将 amdhip64_7.dll、rocm_kpack.dll、amd_comgr.dll 一起放到新目录的 exe 旁，确保其他依赖也可解析。复核实际加载和 SHA。缺文件时查 SDK 发行布局与依赖。不要覆盖系统 DLL、切换全局 PATH 或混用下载来源。此对照不同时改 FA、图捕获或调度。

## 先分清握手和首帧

当前固定引擎 [de250a94](https://github.com/OpenBMB/llama.cpp-omni/commit/de250a94fbeb31711891e702b12963002bf676a7) 的直连 WebSocket 流程如下。

1. [/health](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/server/server-omni.cpp#L190-L205) 只表明 HTTP 存活。冷进程无客户端存活 90 秒不能证明模型加载成功。
2. 首次 [session.init](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/server/ws_handler.cpp#L1875-L1880) 创建或复用会话上下文。全双工走 [index=0 的系统预填充](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/server/ws_handler.cpp#L1984-L2051)，函数成功返回后才发送 session.created。请区分 omni_init success、客户端收到 session.created 和 GPU 实际完成。异步故障可能晚报。
3. 首条 input.append 才引入用户音频与图像。[服务端调用](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/server/ws_handler.cpp#L2356-L2383)包含提交、解码和非语音解码。要在实际工作线程记录开始和返回。

从项目根目录运行 Node 22.23.3 或项目支持的更新版本。每行对应一次单独的试验，均需重新启动自己的服务器。端口示例为 19195。最后两个阶段读取同一份私有 inputs.json 的第一个单元，沿用项目默认参考 WAV。若第一帧是静音，记录这一事实。

```powershell
$Packet = ".local\perf\runs\实际基线目录\inputs.json"
node perf/e000/probe.mjs init-text 001-backpack 19195
node perf/e000/probe.mjs init      001-backpack 19195
node perf/e000/probe.mjs audio     001-backpack 19195 $Packet
node perf/e000/probe.mjs omni      001-backpack 19195 $Packet
```

| 阶段 | 发送内容和完成条件 | 若只有这一步开始失败 |
| --- | --- | --- |
| init-text | 仅移除 system.segments 中的参考音频，保留 tts_prompt_audio、提示文本和工具。收到 session.created，停 5 秒再正常关闭 | 先定位模型初始化、FC 协议 token 与系统文本 |
| init | 完整基准初始化，不发用户输入。停 5 秒再关闭 | 核对系统参考音频解码、离线 APM、embedding 预填充 |
| audio | input_mode=audio，同一段 1 秒音频，无图像。等待匹配的 unit.started 和 unit.committed，再停 5 秒关闭 | 核对流式 APM、单元预填充与解码 |
| omni | 基准首帧，恢复 omni 模式与一张原 JPEG。同样等待完整提交并关闭 | 核对 VPM、APM/VPM 并发与融合预填充 |

输出为客户端相对时间和事件名。超时 300 秒。工具只用于确定协议进度，未执行工具回传、验证声音质量或播放。若 4 个阶段均通过，立刻用原始固定频率回放检查第一个失败的单元、队列累积与会话复用。仅用完整回放做基线复验。

## 三个独立补丁

锁定公共 Windows 兼容修改。新建单独的 engine 源树，先用 `git -C $Src apply --check $Patch` 再用 `git -C $Src apply $Patch`，其中 $Patch 由 `(Resolve-Path .\perf\e000\audio-6da8aec9.patch).Path` 等绝对路径给出。检查每次退出码。构建清单须覆盖所有补丁和实际源码，使用独立输出目录。原始 perf_ryzen.py 的预设只接受既定 diff，新增候选时扩展清单和校验，保留已有防混用检查。

1. [audio-6da8aec9.patch](audio-6da8aec9.patch) 来自 [OpenBMB 6da8aec9](https://github.com/OpenBMB/llama.cpp-omni/commit/6da8aec9f434177f3458f99313a75e5bf0309713)。同时补齐两次 IGPU 选择并改写两层 Whisper 卷积的输入类型与矩阵方向。与旧 apm-igpu 补丁二选一。先在无 MTMD 覆盖下检查自动选择，再单独用 OMNI_APM_CPU=1 验证 CPU 调度断言是否消失。不要把卷积变化的影响全归给设备选择。若仍断言，在 ggml-backend.cpp 记录第一个未分配节点、op、src dtype/shape、后端和 supports_op 返回值，保留断言。
2. [encoder-order.patch](encoder-order.patch) 在 [双输入调度位置](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/omni.cpp#L12304-L12313) 加入主机调用顺序对照。同一构建中 OMNI_E000_ENCODERS 分别取 parallel、apm-first、vpm-first。未设置保留原并发行为。记录两端 begin/return。串行对照也改变 APM 所在线程，只能说明并发或线程上下文敏感。无设备栅栏，不能据此推断 kernel 重叠或驱动错误。
3. [vision-708c31d7.patch](vision-708c31d7.patch) 来自 [OpenBMB 708c31d7](https://github.com/OpenBMB/llama.cpp-omni/commit/708c31d78781122beb479906427fca6a6781583c)。仅针对旧的 vision_image_encode_ggml 路径。当前 [FC 调用](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/omni.cpp#L591-L600) 通常进入 vision_image_packed_encode。先记录实际分支与 FA 生效情况。保持 APM=ROCm0，单独对照 OMNI_O5_VPM_FLASH_ATTN=0。仅当旧路径命中时再恢复原 FA 设置并测此补丁。旧路径缺 mask 会触发 GGML_ABORT，不能直接解释任意访问违例。

上游两项按仓库固定版本重生成 diff，许可见 [LICENSE.upstream](LICENSE.upstream)。三个补丁均能独立应用和反向撤销。其他补丁若已更改相同上下文，先检查差异。

## 取证与退出条件

- 先试原始二进制，随后单独启用 OMNI_FC_TRACE=1。尽量不要在取崩溃栈时加入逐算子事件。必要时另测同一 exe 的 GGML_CUDA_DISABLE_GRAPHS=1，恢复默认时移除该变量。不要把它设为 0。
- 若 hipMemGetInfo 失败，记录调用点、线程、当前设备、入参有效性、返回码以及发生在 session.init 前还是后。只在独立进程里复测。若遇 0xC0000005，从 EXCEPTION_POINTERS 保留原始故障线程、RIP、读写或执行、目标地址、模块相对偏移以及匹配符号。先输出无分配的最小记录，再用原始 CONTEXT 的副本回溯。参见 [Microsoft](https://learn.microsoft.com/en-us/shows/inside/c0000005)。崩溃转储和日志留本机。
- 以相同输入至少三次冷启复跑，保留所有失败。通过后关闭诊断、移除顺序补丁并复验完整 fixture、工具回执、非静音回答、正常关闭。原 B0 无法完成时标记失败，用明确标注的 B0-fixed 开始后续性能比较。不要对失败轮算加速倍数。公开 PR 只提交脱敏矩阵、补丁与复现命令，勿上传账号、用户路径、录音、模型、DLL 或 dump。

离线验证用 `node --test perf/e000/probe.test.mjs`。这些测试覆盖协议和异常退出，不能替代 8060S 实机。
