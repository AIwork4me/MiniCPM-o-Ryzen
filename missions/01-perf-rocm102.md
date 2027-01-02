# M01-PERF · Windows 11 / ROCm 10.2.0 / Radeon 8060S

在 [#2 部署任务](https://github.com/AIwork4me/MiniCPM-o-Ryzen/issues/2) 的基础上继续 [#1 性能任务](https://github.com/AIwork4me/MiniCPM-o-Ryzen/issues/1)。主问题是用户说完话要等多久才能听到回答，能否在 AI 说话时打断它、改变要求并看到正确结果。次要问题是如何把收益复用到两件不同的作品中。

## 给 Windows Codex 的执行要求

直接执行从环境审计到真实优化、复验与草稿 PR 回传。先检查当前分支、未提交修改、正在运行的下载和 GPU 任务。复用现有 M01 环境与已验证模型。保留正在运行的工作，在独立分支或工作树引入本任务的文件。与原始部署分支有冲突时优先保留已验证的修复，并记录共同基线。不要清理别人的目录、替换全局 PATH、重装系统或擅自改驱动。按 AGENTS.md 处理授权和私有数据。

1. **先锁环境。** 确认 Windows 原生、CPU 实际 SKU、8060S、gfx1151、OS build、驱动包和驱动文件版本、BIOS 显存预留、可用统一内存、供电模式和温度。核对 10.2.0 官方包来源、下载文件摘要、clang、hipinfo、HIP/rocBLAS/hipBLAS 实际载入路径及版本。不要只看 torch.version.hip。本项目实际使用 C++ ggml HIP，组件版本和整包版本可以不同。Windows 11 25H2 和 AMD Software 26.11.2 为 AMD 发布说明的核对点，其他组合记录差异后实测。先查已有 SDK，不要重复下载。不能证明 10.2 时继续可独立的实验，结论标为版本待核。
2. **建立 B0。** 锁定 upstream.json 的引擎提交、Q4_K_M、10 个权重及 5 步语音缓存。若 Windows 必须打兼容补丁，共享补丁应同时用于 B0 与候选，记录原始提交、补丁摘要和重放方法。先测原版 HIP 实际可运行配置。Vulkan / CPU 只辅助定位。保留 HIP 失败日志，禁止拿回退后端替代主线。分别核对 LLM、APM、VPM、projector、TTS、Token2Wav 及声码器的实际后端，记录 CPU 回落、跨设备缓冲、分配与同步。
3. **固定可回放输入。** 用非私人合成语音和教学道具或获授权素材制作两套时间轴。每个作品含静默、明确提问、视觉变化、插话、有效工具调用和末尾静默，另留一套未调参盲测。保存每次口播结束、插话开始、期望动作与正确结果的标注。后端离线重放用同一字节流，真实打断另按模型已开口这一事件触发。固定时间轴里若没有发生语音重叠，该轮不能算有效打断。
4. **先看时间线，再改代码。** 按下表顺序筛选。把语音帧、图像帧、排队、编码、预填充、解码、语音合成、工具返回和播放端放到同一时间轴。Windows 优先用可用且实际覆盖 HIP 的 Radeon GPU Profiler 或应用内标记与 ETW/GPUView 对照，先确认工具可见性。只看 GPU 利用率不能定性到算子。多流活动用时间区间并集统计；CPU、GPU 和传输重叠部分不能重复相加。原始计时以无 profiler 的独立轮次为准。若工具只能看队列，明确写出证据粒度。
5. **完成有针对性的修改。** 每项单独开关，先做对照，再组合通过的项并逐个移除复核。若两个预置补丁未命中，继续针对实测第一大热点实现并验证至少一个合理候选。保留负收益、无效开关及失败轮次。不得通过降低画面质量、采样率、输出长度、减少输入或禁用 TTS / 工具改变比较条件。精度或画质折中另开实验。
6. **交付。** 给出实测最有效的至多三项方案，逐项写清瓶颈、变更、原始值、优化值、节省毫秒、相对变化、置信区间、质量与适用范围。没有可靠正收益就写明。只有完整复验通过的配置才接入 ryzen.py serve 或独立启动器，保留一键切回 B0 的方式。草稿 PR 回传源码、补丁、脱敏逐轮数据、环境摘要、复现步骤、失败矩阵、启动命令及被测 SHA。不得自动合并或向上游投稿。

## 优先实验

| 顺序 | 候选 | 应该验证的事实 |
| --- | --- | --- |
| B0 | 原版 HIP，图捕获按默认 ON | 手工核对设备类型、卸载层数与实际执行。编译配置本身不能证明发生过 graph replay。 |
| A1 | apm-device / apm-cpu / apm-igpu | 若 ggml 将 8060S 枚举为 IGPU，音频编码器的默认 GPU 查找可能回落 CPU。先用真实 ggml 设备名对照，再评估自动选择补丁。同步验证权重与执行上下文。 |
| A2 | projector-igpu | 投影层原有 CPU 路径设为单线程。分别检查后端、复制和同步。小矩阵迁移到 GPU 有可能更慢。 |
| G1 | graphs-env-off / graphs-off | 比较同一二进制禁用与编译时禁用。检查实际捕获、重建、回放、失败与形状变化。仅在录制证据表明有效时归因。 |
| V1 | vision-cpu / vision-fa-off | 固定相同 JPEG、分辨率、切片数和有效视觉 token。确认视觉编码与预处理各自跑在哪。发现实际 FA 回落时补算子证据。 |
| M1 | 按热点追加实验 | 对 MoE 分开看 prefill、逐 token decode、路由分配与权重读取。若启动间隙突出则验证图复用和缓冲复用；若带宽饱和则测 CPU/GPU 并发争用与量化矩阵路径。同一 APU 的共享内存不能按两份容量相加。 |
| S1 | 首音与工具响应 | 核对 TTS 准备、Token2Wav 首块、FC 队列、音频缓冲和桌面工具启动。若前端是主因，单列优化。实测 HTML 刷新前，不能把工具回执当成画面已更新。 |

## 复现步骤

使用加载了 MSVC x64 环境的 PowerShell。在本仓根目录运行，示例路径请换成本机实际路径。先阅读 [版本与参数](../perf/README.md)。

```powershell
$Sdk = "D:\TheRock\10.2.0\build"
$Models = "D:\models\MiniCPM-o-5_5-gguf"
$Fixture = ".local\fixtures\001"
python ryzen.py doctor
python perf_ryzen.py audit --sdk $Sdk
python perf_ryzen.py build --sdk $Sdk --case base
python perf_ryzen.py check-fixture --fixture $Fixture
python perf_ryzen.py run --sdk $Sdk --models $Models --fixture $Fixture --work 001-backpack --case base
```

先确认上条成功再换候选。graphs-env-off、apm-cpu、apm-device、vision-cpu 和 vision-fa-off 复用 base 二进制。apm-device 要另加 --ggml-device 和实机枚举名。apm-igpu、projector-igpu、graphs-off 分别按下面示例构建。

```powershell
python perf_ryzen.py build --sdk $Sdk --case apm-igpu
python perf_ryzen.py run --sdk $Sdk --models $Models --fixture $Fixture --work 001-backpack --case apm-igpu
python perf_compare.py .local\perf\runs\实际基线目录 .local\perf\runs\实际候选目录
```

这里直连引擎 19095，仅在没有其他任务使用该端口时执行。测试第二期时切换到 002-speed 和它自己的输入目录。随后以相同实现接回 Desktop，经 8066 网关及 8765 工具演示台验证。不能把引擎回放成绩当成整机体验。

## 验收口径

- **主指标**　前台客户端同一个单调时钟，从用户语音最后有效采样到首次新回答音频实际播放。输出设备起播若不可测，改报播放回调或入队代理值，显式命名。剔除上一句尾音、填充静音和串音；未回答单列失败。打断另测用户开始插话到旧语音最后有效播放、再到新动作正确显示。保留失败率、错卡被放行、错误倍数、重复工具执行、爆音与断流。
- **引擎指标**　每秒输入一组音视频。报告提交延迟、积压变化、超过 1 秒的单元比例、首个有信号的 PCM、音频断流和各阶段可用指标。按片段和会话分别汇总。固定输入与固定输出工作量的微基准才可解释 token/s 变化。TTS RTF 如需报告，用同一段合成墙钟耗时除以生成音频时长，并声明是否包含排队或重叠。
- **建议实验规模**　筛选用 1 次预热和 3 次测量；确认用交错 AB/BA、多次重启、每个作品至少 10 对有效会话，冷启动单列。按会话对重采样计算置信区间，不能把同一次会话的连续帧当独立试验。尾延迟写出有效样本数，不足时保留逐条记录、标为探索性。至少一次连续 10 分钟实测检查热降频、内存增长、队列和断流。若资源或授权不足，报告实际样本和缺口。
- **建议采纳条件**　按预先选定主指标在两期配对测试中收益可重复，尾延迟、打断、正确性与稳定性无可观察回退。若只利好一期，作为场景可选项。没有可验证的证据就保留 B0。最终结果分别写出部署、引擎、端到端和作品四项结论。
