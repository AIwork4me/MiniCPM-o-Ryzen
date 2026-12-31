# O5 全双工引擎回放工具

用途是筛选可实测的优化方向。Windows 实测请从 [M01-PERF](../missions/01-perf-rocm102.md) 开始。工具不会安装驱动、自动下载 SDK、开启相机、访问云端语音服务或上传结果。首次构建需要 GitHub 源码。启动前准备已校验的本地模型。Python 3.10+，建议 Node.js 22.23.3 或更高。

## 版本依据

- AMD [10.2.0 发布说明](https://rocm.docs.amd.com/en/docs-10.2.0/about/release-notes.html) 和 [Windows 安装说明](https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html)。选用 [Windows gfx1151 的 ROCm Core SDK 10.2.0](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1151-10.2.0.tar.gz)。--sdk 指向解压后含 bin 和 lib 的根目录。脚本只在子进程中设置环境变量。查看 CMakeCache、compile_commands、hipinfo 与进程实际加载模块，排除旧版 DLL。audit 仅收集信息，不负责认定 SDK 版本。
- [ggml HIP 编译入口](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/ggml/src/ggml-hip/CMakeLists.txt) 和 [选项](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/ggml/CMakeLists.txt#L215-L221) 默认编译 HIP Graph。[运行开关](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/ggml/src/ggml-cuda/common.cuh#L1239-L1247) 检查变量是否存在。基线移除 GGML_CUDA_DISABLE_GRAPHS，设成 0 也可能禁用。
- [设备分类](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/ggml/src/ggml-cuda/ggml-cuda.cu#L5103-L5112) 取决于 integrated。对比 [视觉](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/vision.cpp#L365-L384)、[音频](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/audition.cpp#L235-L259) 与 [投影](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/omni.cpp#L2821-L2842)。两个实验补丁分别给权重和执行上下文补充 IGPU 查找，仅当普通 GPU 查找为空才生效。多 GPU 机器须先确认真实设备。补丁采用独立 Git 工作树，均未默认启用。
- [语音首包路径](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/omni.cpp#L11626-L11644) 明确跳过 FC，不能根据环境变量 OMNI_O5_EAGER_PCM 推断生效。[会话代码](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/server/ws_handler.cpp#L2418-L2466) 和 [上游回放客户端](https://github.com/OpenBMB/llama.cpp-omni/blob/de250a94fbeb31711891e702b12963002bf676a7/tools/omni/test/test_fc_ws.py) 给出回放字段。

## 输入和计时

将获许可的固定片段放到 .local/fixtures/<编号>/。从 0000 开始为每秒准备一对同名文件，直到片段结束。WAV 必须为 16 kHz、单声道、16 位 PCM，恰好 16000 个采样点。JPG 为该秒的单帧，分辨率、取帧相位和压缩参数保持一致。check-fixture 只检查配对、WAV 参数和 JPEG 起止标记，不会解码图片内容。留足尾部静默使最后的工具回执有机会进入下一个输入单元。

服务使用独立 19095 端口，客户端直接访问 /backend，不依赖前台的模型选择。用默认参考音色、作品提示词与工具定义、argmax 和固定 1 秒周期发包。用真实模型发出的工具调用驱动同一套本地状态函数并回填结果，跳过 Desktop 子进程与渲染。最后一个单元提交后等待 5 秒无新事件再关闭，检查迟到音频与未回执调用。模型未实际开口或未发起正确工具调用，仍可能完成传输，必须单独检查。

| 字段 | 解释 |
| --- | --- |
| send_late_ms | 实际发送相对目标节拍的偏差。发送抖动大时单独标明。 |
| start_ms / commit_ms | 输入发送到对应 started / committed 的客户端耗时。后者包含模型说话及非口语段的处理，不能当作单独 LLM 决策时间。 |
| pcm_ms / signal_ms | 该输入单元发出到其首个 PCM 块 / 首个块 RMS 大于 0.001 的接收时间。检测的是块能量，无语音识别或硬件播放证明。 |
| tool_ack_ms | 模型发出完整工具调用抵达客户端，至下一单元确认结果的间隔。包含输入节拍等待。 |
| queue_wait_ms / generate_ms / cost_tts_ms 等 | 来自上游 response.unit.metrics。prefill_submit_ms 只表示提交。缺测为 null 并显示有效数 n。 |
| over_1s | 发送到 committed 达到或超过 1000 ms 的单元数。检查时间趋势确认是否积压。 |

本机私有目录 .local/perf/runs/<时间戳>-<case> 包含媒体输入、完整日志、模块路径、配置摘要、逐会话统计及事件。不要整目录上传。summary.json 的 completed 只表示传输完成。分位数用 nearest rank。perf_compare.py 按相同输入和配置检查两组完整运行，按序剔除预热，显示每会话 P50/P95 的中位数及会话内分位数的配对差。样本量不一致时不计算节省值。相同计数不能证明语义一致，手工排除错答、漏答和不同输出长度的影响。该工具不自动认定置信度、SDK 真实性或是否应合并。

## 验证

```powershell
python -m unittest discover -s tests -v
node --test tests/scene.test.mjs tests/fc-bench.test.mjs
```

测试使用合成协议事件，与实机性能完全分开。当前候选补丁仅适配锁定的源码版本。若 #2 已提交 Windows 必需补丁，先移植到共同的干净基线并同步更新版本绑定与验证，避免把兼容性修复计入性能差额。
