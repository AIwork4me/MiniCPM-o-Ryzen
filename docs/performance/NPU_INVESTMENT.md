# 为什么现阶段暂缓 MiniCPM-o 5.5 的 NPU 视觉加速

[返回项目首页](../../README.md) · 2027 年 1 月 2 日 · Windows / Ryzen AI Max+ 395 系列 / Radeon 8060S / ROCm 10.2 / XDNA 2

**现阶段把主要研发时间投入 Radeon 8060S 的解码和预填充。** 保留 NPU 的导出脚本、分区报告和失败样例，暂缓大规模 INT8 校准、运行时集成和驱动适配。GPU 基线稳定后，先验证 OpenVINO 音频编码，再根据实测决定是否重启 NPU 视觉编码。

这项决策针对本项目的本地实时视频对话。若目标变为降低整机功耗、提高续航或持续后台感知，需要用相应负载和能耗数据重新评估。

## 先看用户在等什么

每秒送入一个音视频单元。只要处理速度长期跟不上输入，后面的回答就会排在前面的计算之后。衡量体验要同时看每个单元处理多久、队列是否增长，以及用户说完话后多久能听到回答。

[PR #12](https://github.com/AIwork4me/MiniCPM-o-Ryzen/pull/12) 的 [M02 回放程序](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/bench.mjs) 使用 Desktop 会话配置直连引擎。下表取自提交 [`0300721`](https://github.com/AIwork4me/MiniCPM-o-Ryzen/commit/0300721a81f8cce415b96e6326a000106d55d5bb) 的 Windows 实机回放。T02 是修正计时索引后的基线，T03 在此基础上加入 G01。G01 根据混合专家模型（MoE）的每个专家平均处理的词元数，调整 GPU 矩阵分块宽度。

| Video Agent 场景 | 每侧样本量 | 每单元平均处理时间 | 发送到提交的平均时间 |
| --- | ---: | ---: | ---: |
| [002-speed](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/p0/002-T02-vs-T03.json) | 3 个会话，57 个单元 | 2,785 → 2,339 ms，下降 16.0% | 17.13 → 12.85 s，下降 25.0% |
| [001-backpack](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/p0/001-T02-vs-T03.json) | 2 个会话，48 个单元 | 1,978 → 1,531 ms，下降 22.6% | 12.35 → 6.70 s，下降 45.7% |

两个场景每单元都少用约 **446 ms**。连续回放时，前面单元省下的时间还会缩短后面单元的排队时间。即便如此，002-speed 每单元仍需约 2.34 秒，离 1 秒输入节拍还有很大差距。

这些是**初步结果**。两列分别取 `wall_clock_ms` 和 `commit_ms`，后者包含排队。两者都不能代替扬声器首音。样本仅 2–3 对会话，[计时记录](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/p0/t-series-clean-window.json#L146-L156) 中还有一个正式测量单元缺失 Token2Wav 计时。首信号统计尚待复核，本决策不据此宣称真人体验、持续实时或跨平台领先。

## 把视觉编码移到 NPU 能省多少时间

现有引擎并行处理画面和音频。语言模型需要等两边的结果都就绪。按[早期 G01 日志估算](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/docs/performance/M02_BREAKTHROUGH_REPORT.md#L22-L28)，视觉编码器（VPM）约需 306 ms，音频编码器（APM）约需 204 ms。用较慢的一项近似这一阶段的耗时。

下面做一个**假设推演**。假设 NPU 视觉编码只需 100 ms，暂且忽略设备交接、同步和共享带宽争用，且其他阶段耗时不变。CPU 一列取 [OpenVINO BF16 离线测试](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/cpu/apm-cpu-openvino.json)中修正导出图后 8 线程、`cached=0` 的中位数 80.9 ms，同一配置在 `cached=500` 时为 113.6 ms。

| 假设的执行方式 | 视觉耗时 | 音频耗时 | 两路都就绪 | 相对全 GPU 节省 |
| --- | ---: | ---: | ---: | ---: |
| 视觉和音频均用 GPU | 306 ms | 204 ms | 306 ms | — |
| 只将音频移到 CPU | 306 ms | 81 ms | 306 ms | 0 ms |
| 只将视觉移到 NPU | 100 ms | 204 ms | 204 ms | 102 ms |
| 视觉用 NPU，音频用 CPU | 100 ms | 81 ms | 100 ms | 206 ms |

**只迁移视觉时，音频的 204 ms 决定了这一阶段的下限。** 即使 NPU 再快，在这个简化模型里最多直接节省 102 ms。用 002-speed 的 2,339 ms 作量级参照，约占 4.4%。两路同时迁移的示例可省约 8.8%，其中包含 CPU 的贡献。

即使按两路同时迁移的示例扣掉 206 ms，每单元仍需约 2.13 秒。这里引用了不同批次的阶段估算和回放统计，只用于判断投入顺序。实际收益还取决于释放 GPU 后主模型能否更早运行，以及设备间搬运、格式转换、同步和内存带宽争用会增加多少开销。若 GPU 优化后视觉编码占比显著上升，应重新测量。

## NPU 适配还要解决哪些问题

| 风险 | 本机证据 | 继续投入需要补齐的工作 |
| --- | --- | --- |
| 真实模型能否在 NPU 上执行 | Ryzen AI Software 1.7.1、驱动 `32.0.20102.3930` 下，[官方 quicktest](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/npu/ryzenai-1.7.1-quicktest-ep-check.json) 分配了 398/400 个节点给 NPU。[早期浮点视觉塔实验](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/npu/v03-float-model-negative.json)的两个分图各有 532 个节点，全部回落到 CPU，NPU 分配数均为 0/532。 | 对修正后的真实模型重新导出，检查分区、运行时跟踪和回落算子耗时。创建会话成功只能说明运行时可用。 |
| 导出与量化能否保留视觉信息 | 早期 FP32 单图超过该编译路径的 2 GB 限制，FP16 尝试遇到类型错误。之后又查出旧网格方向颠倒，[正确网格](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/npu/v01-rect-28x36-report.json)为 28 行 × 36 列，对应 504 × 392 像素。 | 旧分图和校准集已作废。重建代表性样本，检查位置索引，再测 INT8 对小字、卡片类别和数字变化的影响。旧结果不能推断修正后模型的支持情况。 |
| 模型输入与输出是否一致 | [像素回读排查](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/npu/v06-device-pixel-readback.json)发现，设备预处理后从图输入回读可能拿到错误数据。改用 CPU 预处理导出的单帧输入后，PyTorch 与引擎最终输出的平均余弦相似度约 0.998，最低单个视觉词元约 0.914。 | 在真实进程内核对多帧输入和任务结果。还需单独验证量化模型与 NPU 路径，避免用单帧浮点均值代替应用质量。 |
| 能否真正释放 GPU | [当前 ORT 视觉补丁](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/patches/ort-vision.patch#L101-L158) 在 ONNX Runtime 执行成功后仍会计算原 ggml 视觉图，随后比较或覆盖输出。 | 将双算校验和单路替代分开。成功替代时确认 GPU 视觉图执行次数为零，记录复制与同步成本，验证失败回退。 |

## 研发资源先投在哪里

1. **Radeon 8060S。** 保留 G01 作为候选基线。[逐段解码日志](https://github.com/AIwork4me/MiniCPM-o-Ryzen/blob/0300721a81f8cce415b96e6326a000106d55d5bb/perf/m02/evidence/decode/decode-from-logs.json)显示，部分长序列的非语音解码耗时达到秒级。先在干净窗口定位小批量 MoE 矩阵运算、内核启动和同步开销，再分别验证语言模型的 HIP Graph 与预填充优化。同步检查语音合成、打断和工具回执，防止局部提速拖慢整轮交互。
2. **Zen 5 CPU + OpenVINO。** GPU 基线稳定后，用同一段连续对话比较 GPU 音频编码和 CPU BF16 音频编码。先验证流式缓存与输出一致性，再判断腾出的 GPU 时间是否改善首音、队列或整机能耗。
3. **XDNA 2 NPU。** 保留可复现的失败记录。等下述条件触发后，先做一次小规模可行性验证，再决定是否恢复完整适配。

## 何时重启，怎样决定是否采用

**何时值得再试？** 如果 GPU 优化后视觉编码成为主要等待环节，或新版编译器、执行提供程序、可复用的量化模型解决了现有阻塞，就重启小规模验证。先用正确网格跑真实图，确认主要计算实际落在 NPU 上。若仍回落 CPU，记录原因，暂停扩大校准和集成规模。

**进入默认配置前**，用相同权重来源、输入节拍、视频分辨率、工具配置和电源条件，分别比较全 GPU、GPU + CPU、GPU + NPU 和三者协同。固定音频后端再切换视觉后端，才能单独计算 NPU 的增量收益。

- **性能**：在干净窗口交替回放，分开报告 Video Chat 和 Video Agent 的队列增长、首个非静音音频和打断延迟的 P50/P95、丢失单元及回退次数。用长会话确认收益能够持续。
- **质量**：用 [001-backpack](../../works/001-backpack/brief.json) 检查工牌与校卡的区分，用 [002-speed](../../works/002-speed/brief.json) 检查数字变化和口头更正。对比工具名称、参数、回执和语音完整性。
- **投入回报**：只有在质量不退化、端到端收益可重复且足以抵偿部署和维护成本时，才建议默认启用。若主要收益是省电，则单列同等体验下每分钟对话的整机能耗，按节能目标评估。
