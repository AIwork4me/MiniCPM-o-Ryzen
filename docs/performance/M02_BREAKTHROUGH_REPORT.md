# M02 · 性能突破报告（草稿，随实验更新）

状态：**进行中**。本文件按任务书 §十六 的十二项组织；每一项只写已实测/已源码证实的内容，未完成的明确标注"待测"并给出所在队列。所有数字的证据路径写在表下。当前 PR：Draft #12（`perf/m02-ryzen-heterogeneous`）。

> 阻塞提示（2027-01-02 02:26 起）：用户空闲后 ASUS "OLED Care" 屏保持续占用约 3 个 CPU 核与 8060S 的 3D 引擎，使基准慢 15–35%。按约定代理不停止用户程序；所有 GPU 基准（T 系列、归因、G10a、D00、Phase 8 切换）已排成四条队列，在每个干净窗口自动开始（`.local/m02/pipeline*.log`）。

## 一、原始问题及根因

| 问题 | 根因（已证实） | 修正 |
| --- | --- | --- |
| 每会话 19 输入 / 19 committed / 18 metrics / 18 issues | `ws_handler.cpp:2374` 在 `stream_prefill`（异步路径只入队）返回后立刻读 `fc_unit_index`，编号落后一位 | `metrics-index.patch`：两段 decode 之后、下一输入之前读取；T02 首会话 19 metrics / 0 issues |
| 预填充"只有 14–18 ms" | `[prof] llm prefill (fused)` 是主机入队时间；真实 MoE 预填充（B0 ≈1.28 s/单元）在 spoken decode 段被同步掉 | 归因构建 `OMNI_ATTRIB_SYNC=1` 在段边界同步（待测） |
| "81 token → mmq_x=88" | gfx1151 候选 tile 为 16..112/128；B0 实际 96，G01 更窄 | 见五、六 |
| B0 汇总 14 会话 / 24 工具 | 口径不明 | 账本重生成：16 会话（5 预热 / 10 正式 / 1 切换），30/30 回执（正式 19） |
| B0-002-agent 的 generate_ms n=0 | 旧 `unit_values` 没有 metrics 回退 | 重生成 → 54 样本 |
| 三种分位数口径 | Python `round(q·(n−1))`、JS `ceil(q·n)−1`、Mac numpy 线性 | 正式=线性插值；旧值留在 `legacy` |
| 测量污染 | PID 19384 = WorkloadsSessionHost 在 **NPU**（LUID 0x138e4）；OLED 屏保在 8060S 3D 引擎 | 按适配器的外来负载监控 + 屏保守卫 |
| 模式切换 ≈40 s | 仅 `fc_mode` 不同也 `omni_free`+`omni_init`，19.7 GiB 权重重载 | `fast-switch.patch` 持有权重集只重建上下文（构建中） |

## 二、CPU、NPU、GPU 架构与分工

- **GPU（Radeon 8060S，gfx1151，HIP/ROCm 10.2）**：当前承担全部模型——LLM（Q4_K_M MoE）、VPM（SigLIP ViT 27 层，1152 维，1024 patch → 64 token）、APM（Whisper large-v3 encoder 24 层）、TTS、Token2Wav。每单元时间线（G01）：VPM ≈306 ms ∥ APM ≈204 ms → MoE 预填充 ≈870 ms → spoken decode → non-spoken decode。
- **NPU（XDNA 2 / STX，Ryzen AI 1.7.1，驱动 32.0.20102.3930）**：VitisAI EP 可用（quicktest 398/400 节点在 NPU），但**对浮点 ViT 图分配 0/532 节点**；EP 的模式配置围绕 QDQ 量化。INT8 路线（Quark XINT8）进行中。FastFlowLM 原生视觉路径要求 NPU 驱动 ≥32.0.203.311 → 阻断。
- **CPU（Zen 5 16C/32T，AVX-512 BF16）**：OpenVINO 2026.5.1 走 `brgemm_avx512_bf16`；APM 的 CPU 版 OpenVINO BF16（4 线程）76 ms/单元，与 FP32 的 cosine 0.9998。

分工结论（待 H 系列实测后定稿）：GPU 继续承担 LLM；VPM 的最佳去处取决于 G10a（rocWMMA FA）后 GPU 侧 VPM 还剩多少与 NPU INT8 的延迟/精度；APM 上 CPU 的价值是释放 GPU 给流水线（APM 目前被 VPM 掩盖）。

## 三、每个关键优化的源码位置

| 优化 | 位置 | 状态 |
| --- | --- | --- |
| G01 MoE 感知的 MMQ tile 宽度（AMD PR 39 移植） | `ggml/src/ggml-cuda/mmq.cuh` `mul_mat_q_case`：`ncols_to_tile = min(2·ceil(ncols_dst/nchannels_y), ncols_max)` | 已采纳（PRELIMINARY，−19% commit / −31% 预填充） |
| G04a RDNA3.5 MMQ 常量表（AMD PR 25） | `mmq.cuh` `get_mmq_y_host`/`get_mmq_y_device`/`mmq_get_nwarps_host` | 否决（无收益，叠加更慢） |
| G02 紧凑 MoE 网格（AMD PR 63） | `perf/m02/patches/g02-compacted-moe-tiling.patch` | Codex 线，未构建 |
| G10a rocWMMA Flash Attention | 构建选项 `GGML_HIP_ROCWMMA_FATTN=ON`（原为 OFF；`fattn-wmma-f16.cuh`） | 构建中，`WMMA-002-agent` 待测 |
| 计时修复 | `tools/server/ws_handler.cpp` `mul_mat_q_case` 无关；metrics 事件前 | 已移植 |
| Phase 8 快速切换 | `ws_handler.cpp` `create_session_octx` → `omni_init_from_models` | 构建中 |

### 每单元时间去哪了（G01，由引擎 `[prof]` 日志回归得出，`perf/m02/decode/decode_from_logs.py`）

spoken decode 段耗时 = 预填充排空 + 每 token 解码 × token 数（最小二乘拟合，57 段）：

| 构建 | 解码 ms/token（稳态） | 预填充排空 ms | spoken token/单元 | non-spoken 中位 ms | 每单元 预填充+spoken+non-spoken |
| --- | --- | --- | --- | --- | --- |
| B0 | 75.2 | 1052 | 6.3 | 509 | 2036 ms |
| G01 | **78.0** | **626** | 6.2 | 274 | **1380 ms** |
| G04a | 104.8 | 900 | 6.3 | 366 | 1928 ms |
| G01+G04a | 88.9 | 619 | 6.2 | 286 | 1453 ms |

G01 的 2.11 s/单元 ≈ 预填充 626（30%）+ spoken 解码 480（23%）+ non-spoken 解码 274（13%）+ VPM 306（15%）+ 其余 ≈420（TTS/Token2Wav/主机，20%）。**解码合计 ≈754 ms/单元，已超过预填充成为第一项**；稳态 78 ms/token 对 Mac 14.8 ms/token 仍是 5.3×。证据 `perf/m02/evidence/decode/decode-from-logs.json`。

## 四、每个优化命中的实际算子

待归因运行（`GGML_CUDA_MMQ_TRACE` 逐次记录 tile、网格、LDS、专家 token 直方图、有效/空 block；`GGML_CUDA_OP_TRACE` 逐算子时间）。源码层面已确定：G01 只改变 `MUL_MAT_ID`（MoE）的 `mul_mat_q_case` tile 选择；G04a 只改变 RDNA3.5 的 `mmq_y`/`nwarps`；G10a 改变 `FLASH_ATTN_EXT` 的 kernel 家族（ViT 与 LLM 解码注意力都走它）。

## 五、每个优化的独立收益

| 候选 | 002-speed agent，每单元服务时间 P50（线性分位） | commit P50 | 首非静音 PCM P50 | 证据级别 |
| --- | --- | --- | --- | --- |
| B0（原始） | 2622 ms | 18.9 s | 24.4 s | PRELIMINARY（3 会话，客户端哈希与后续不同） |
| T01（B0 二进制 + 当前客户端） | 2695–2753 ms | 19.9–20.1 s | 25.7 s | PRELIMINARY（末会话被屏保污染） |
| G01 | 2113 ms | 13.9 s | 18.1 s | PRELIMINARY |
| G04a | 2650–2668 ms | 19.3–20.0 s | 25.2 s | 否决 |
| G01+G04a | 2215–2227 ms | 15.1–15.4 s | 19.8 s | 否决 |
| G10a / G02 | 待测 | | | |
| Phase 8 | 切换 39.9 s → 待测 | | | |

## 六、组合后的整体收益

待 T02/T03（严格配对）与 G10a 结果。目前最佳仍为 G01：每单元 ≈2.1 s（B0 2.6 s），仍大于 1 s 节拍。

## 七、三个最有效的优化方向排名（当前）

1. MoE 预填充 tile（G01）：−400 ms/单元，零风险，已采纳。
2. 解码（≈754 ms/单元，稳态 78 ms/token）：D00/D01/D02 + 逐 kernel 时间线待测；视觉/音频编码器的精度与发射路径（G10a rocWMMA FA）：待测，每项潜在 100–250 ms/单元。
3. 模式切换免重载（Phase 8）：不影响每单元时间，但把产品切换从 40 s 降到秒级。

## 八、失败实验及原因

- G04a（PR 25）：RDNA3.5 上 `mmq_y` 128→64 无收益（单独 +2–4%，叠加 G01 +5–10%）。
- V03 浮点 ViT 上 NPU：EP 放 0/532 节点；FP32 超 2 GB、FP16 被拒。
- 以 B0-002-agent 为基线的所有早期对照：客户端哈希不一致（未提交中间版），严格合同下不成立。
- FastFlowLM 路径 A：驱动版本阻断。

## 九、Mac 对标结果

| 指标 | Mac M5 Pro 48GB（omni_fc，复算一致） | Ryzen B0 / G01（RYZEN_NATIVE，64 视觉 token） |
| --- | --- | --- |
| Commit P50 / P95 | 506.8 / 769.9 ms | 18 900 / 36 000 → 13 900 / 26 000 ms（排队放大） |
| 每单元服务时间 | ≈460–510 ms（commit） | 2622 → 2113 ms |
| VPM | 170.4 ms | 341 → 306 ms |
| APM | 15.1 ms | 235 → 204 ms |
| Prefill（设备同步） | 231.3 / 275.2 ms | ≈1280 → ≈870 ms（归因待测） |
| Decode | 67.5 tok/s（已发布） | 待 D00 |
| 首包 PCM P50 / P95 | 795.4 / 916.2 ms | 24.4 s → 18.1 s（排队） |

口径差异：Mac `max_slice_nums=2`（203 视觉 token）vs 我们 1（64）；Mac `-t 4 --seed 123`；引擎提交差一天。`--slices 2` 的 Ryzen 成本待测（`T03-002-slices2`）。**结论：相同条件下尚未超过 Mac**；服务时间仍差 ≈4–5×，VPM ≈1.8×，APM ≈13×。

## 十、最终推荐运行配置

待定（候选：T03 = G01 + 计时修复；若 G10a 为正则叠加）。

## 十一、可复现实验步骤

见 `perf/m02/README.md`、`perf/m02/LOCKS.md`、`docs/performance/M02_P0_MEASUREMENT.md`；构建用例在 `perf_ryzen.PATCHED`，队列脚本在 `.local/m02/pipeline*.sh`。

## 十二、适合向上游贡献的代码

- `fc_unit_index` 读取时序修复（OpenBMB ws_handler，PR #9 的最小形式）。
- G01 移植（AMD-Ecosystem PR 39 已在上游；OpenBMB de250a94 缺失）。
- 快速模式切换（`create_session_octx` 复用 `omni_init_from_models`）。
- `[prof]` 分段归因的设备同步开关（`OMNI_ATTRIB_SYNC`）与 MMQ 分派追踪。
- gfx1151 上 `GGML_HIP_ROCWMMA_FATTN` 默认值（若 G10a 为正）。
