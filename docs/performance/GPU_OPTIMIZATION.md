# GPU_OPTIMIZATION · 8060S MoE Prefill 与 Decode/HIP Graph

状态：**NOT_TESTED**（Phase 2/3/8 待开始）。本文是实验计划与已知事实；任何"采纳"结论都必须来自 [experiments.jsonl](../../perf/m02/experiments.jsonl) 中的实测条目。上游调研见 [research/UPSTREAM_MOE_PRS.md](../../perf/m02/research/UPSTREAM_MOE_PRS.md)。

## 1. 热点（E000 单样本，M02 Phase 1 复测）

- 81 token 融合预填充 ≈1027 ms GPU，`MUL_MAT_ID` ≈700 ms，有效带宽 ≈19 GB/s（D2D roofline ≈90 GB/s）。
- 解码 ≈85 ms/步，≈931 kernel 发射；MoE 解码仅 ≈8 ms/步；每单元 eager 步 ≈131 ms + 图重捕获 ≈140 ms（CPU）。
- 冷启动 ≈36 s：20.3 GiB 同步 H2D ≈0.72 GB/s。

## 2. 运行时事实采集（任何 kernel 改动之前）

在真实单元上记录：每层矩阵尺寸、权重类型、激活类型、专家分布、活跃专家数、每专家 token 数、P50/P95 专家负载、最大负载、空专家比例、实际 kernel 路径、MMQ 是否命中、MMVQ 是否命中、是否回退、是否 D2H、是否同步。方法：引擎加 `-DGGML_CUDA_MOE_DEBUG`/临时计数插桩（独立 trace 构建，计时不与正式数据混用），或 HIP 事件按算子聚合。

## 3. MoE Prefill 候选（Phase 2）

| 编号 | 内容 | 上游对应（AMD-Ecosystem/llama.cpp → gfx11，均已合并；我们 de250a94 均未包含） |
| --- | --- | --- |
| G01 | 按每专家实际 token 数选择 MMQ tile（`ncols_to_tile`） | PR 39 `fee8f992`（MoE 感知 tile 宽度，pp128 +91.5%）；我们 `ncols_max=81` 现选中 mmq_x=88 空 tile |
| G02 | Compacted MoE Tiling / 消除空专家 block | PR 63 `f8864197`（紧凑 MoE 网格，叠加 +4–5%，graph-safe） |
| G03 | 减少无效 GPU block 发射 | 同上 |
| G04 | gfx1151 专用 MMQ 参数 | PR 25 `cc66d2c9`（mmq_y 128→64、nwarps 8→4，PPL bit-identical）；PR 32 `5b1f2812`（RDNA3.5 MMQ 重写，TTFT −47.8%） |
| G05 | Q4_K/Q6_K 量化矩阵计算优化 | 本地 |
| G06 | 减少专家索引排序/重排/中间拷贝 | 本地 |
| G07 | GPU 侧 expert routing 与 prefix sum | 本地 |
| G08 | Gate+Up+SiLU+Mul 融合 | 本地（现有融合守卫 `ggml-cuda.cu:2532` 偏保守） |
| G09 | 路由与中间 buffer 复用；解除 prefill 整图禁用 graphs（`ggml-cuda.cu:3286-3293`） | 本地 |
| G10 | 小批量 prefill 专用 kernel | 本地 |

依赖顺序：25 → 39/32 → 63。移植方式：从 AMD `gfx11` 取对应 commit 的 diff，经 `gh api` 取 blob 并校验，重放到我们的 de250a94 私有克隆，导出为 `perf/m02/patches/`，每个候选一个构建用例。

### MoE 微基准

token 数 {1,2,4,8,16,32,64,81,96,128,256,512} × 路由分布 {真实采集, 均匀, 极端倾斜, 少数热点}；每个候选报告 kernel 时间（HIP 事件）、整体 prefill 时间、有效带宽、计算量、GPU 利用率、block 数、有效 block 比例、端到端收益、数值误差、完整应用回归。禁止照搬上游 PR 即宣布成功，必须证明命中 MiniCPM-o 5.5 的实际路径。

## 4. Decode 与 HIP Graph 候选（Phase 3）

D01 Decode 独立图 · D02 Prefill/Decode 图分离 · D03 LLM/TTS 图分离 · D04 固定地址与 buffer 复用 · D05 消除不必要重捕获 · D06 按真实输入形状建图缓存 · D07 MMVQ 小矩阵优化 · D08 Gate+Up+SwiGLU 融合 · D09 RMSNorm 与邻接融合 · D10 RoPE/位置/缓存更新 · D11 Gated Delta Net 专项 · D12 消除多余同步 · D13 GPU sampling 与小张量传输 · D14 内存池/临时张量生命周期 · D15 主模型与语音并发调度。

先拆解每步 kernel 数、GPU Active/Idle、Launch、Replay/Update/Recapture、Sync/Memcpy、MoE/Attention/GDN/RMSNorm/Sampling 占比，再按归因挑选。LLM、TTS、VPM、APM、Token2Wav 各自独立开关；不得全局启用 `GGML_CUDA_GRAPH_OPT=1`（历史 TTS +225%）。

正确性矩阵：强制 token 轨迹逐位一致、KV 状态、相同音频/视觉输入、多次会话重置、上下文增长、滑动窗口、打断、工具调用、不同输入尺寸、跨 ubatch 长提示。改变计算顺序者报告数值误差、logits 一致性、Top-1 一致性与任务质量；同时保留固定轨迹与自由生成两套结果。

## 5. 高级项（Phase 8）

LES 2.0（128 GB 下专家常驻，不预设收益）· MTP（核对权重是否含 MTP 模块）· 投机解码 · KV 预分配/复用/精度 · Flash Attention 开/关对照 · 权重布局与预打包 · 可选其他 Windows Radeon 后端（HIP 为主）· 编译器：gfx1151 精确目标、寄存器压力、occupancy、LDS、Wave32、WMMA、向量化访存、多余同步、launch 参数。

## 6. 结果（实测，账本为准）

### 6.1 G01 — MoE 感知 MMQ tile 宽度（AMD PR 39 `fee8f992` 手工移植，14 行）→ **采纳，PARTIAL_IMPROVEMENT**

- 变更：`mul_mat_q_case` 中 tile 选择不再按 `ncols_max`（所有 token 落到一个专家的最坏情况），RDNA3.5 下按 `2×(ncols_dst/nchannels_y)` 取 `ncols_to_tile`，让常见的小专家 tile 填满而不是大片空列。补丁 [g01-moe-tile-width.patch](../../perf/m02/patches/g01-moe-tile-width.patch)，构建用例 `m02-g01`（exe `a489bcdd…`）。
- 对比：002-speed，Video Agent，各 3 个暖机会话（57 单元），同机同日，用户实例常驻空闲；配对 Bootstrap 5000 次、种子 20260102（[evidence](../../perf/m02/evidence/gpu/G01-vs-B0-002-agent.json)）：

| 指标 | B0 | G01 | 候选/基线均值比（单侧 95% 上界） |
| --- | --- | --- | --- |
| 发送→commit P50 / P95 | 18851 / 35960 ms | **13877 / 25986 ms** | 0.71（0.714）|
| 发送→started P50 | 13396 ms | 9113 ms | 0.70（0.701）|
| 每单元服务时间 P50 / P95 | 2625 / 5082 ms | **2117 / 4341 ms** | 0.81（0.811）|
| 发送→首非静音 PCM P50 / P95 | 24426 / 37075 ms | 18093 / 26680 ms | 0.72（0.725）|
| 工具调用 | 9/9 | 9/9 | — |

- 引擎 `[prof]` 中位：spoken 1532 → 1107 ms（−28%），non-spoken 527 → 282 ms（−47%），VPM 342 → 311，TTS 675 → 714（噪声级）。采样（`collect_metrics`）：GPU 引擎 >80% 占 63% 样本、<5% 占 14%；引擎进程 CPU ≈4.7%；私有字节 28.0 GB 无漂移。
- 判定：三项主要延迟的上界均 < 1，收益显著；但服务时间仍 >1 s 节拍，**不实时**。数值一致性：工具参数逐场相同，未做强制轨迹逐位比对（Phase 3 正确性矩阵补）。

### 6.2 G04a — RDNA3.5 MMQ 常量表（AMD PR 25 `cc66d2c9` 手工移植）→ **否决，NO_VALID_GAIN**

- 变更：`get_mmq_y` 128→64、`mmq_get_nwarps` 8→4（host/device，仅 RDNA3.5）。用例 `m02-g04a`（exe `397393f6…`）。
- 对 B0（3v3 会话，57 单元，[evidence](../../perf/m02/evidence/gpu/G04a-vs-B0-002-agent.json)）：commit 均值比 1.043（上界 1.050），服务时间 1.033（1.040），首音 1.052（1.064）——略慢，上界 >1。
- 叠加 G01（[evidence](../../perf/m02/evidence/gpu/G01G04a-vs-G01-002-agent.json)）：相对 G01 单独 commit 1.099（1.103）、服务时间 1.066（1.074）、首音 1.112（1.116）——**G04a 在 G01 之上是退化**。相对 B0 仍为 0.78/0.86/0.80，但那是 G01 的功劳。
- 判定：PR 25 的常量是在 AMD `gfx11`（同时含 PR 32 的 MMQ 重写）上调出的；没有 PR 32 时在本引擎上不成立。回退。若要重新评估，须与 PR 32 一起移植。

### 6.3 待测

G02（PR 63 `f8864197` 紧凑 MoE 网格，已手工移植为 [g02-compacted-moe-tiling.patch](../../perf/m02/patches/g02-compacted-moe-tiling.patch)，组合包 `apm-fix+g01+g02.patch` 可直接应用，尚未注册构建用例与构建）、G04b（PR 32 `5b1f2812` RDNA3.5 MMQ 重写，608 行）、G03/G05–G10 本地项。

### 6.4 G01 在统一测量版上的确认（M02.2，2027-01-02 13:38–14:09）→ **保持采纳**

- 基线改为 `m02-t02v2`（B0-fixed + 索引修复 + `metrics-v2`，exe `4e252feb…`），候选 `m02-t03v2`（同 + G01，exe `7294b59d…`）；每个会话通过统一判定（19/19/19/19、24/24/24/24，全部单元有声码器计时）。
- 002-speed agent（3 对）：commit 均值 16 763 → 12 174 ms，比 0.726（上界 0.731）；每单元 wall_clock 均值 2 755 → 2 268 ms，0.824（0.831）；P95 5 328 → 4 546，0.853（0.864）。001-backpack（2 对）：commit 0.669（0.672），wall_clock 0.793（0.795）。证据 [002](../../perf/m02/evidence/p0/002-T02v2-vs-T03v2.json)、[001](../../perf/m02/evidence/p0/001-T02v2-vs-T03v2.json)。
- 机理（[逐单元表](../../perf/m02/evidence/decode/per-unit-join-T03v2-T02v2-002.json)）：G01 把 spoken 解码段的截距（融合预填充的 GPU 排空）从 1 080 降到 491 ms/单元；每 token 斜率、non-spoken 解码、编码器不变。所以 G01 是预填充优化，不是解码优化。

### 6.5 HIP Graph：默认路径是否建图（M02.2，同二进制环境 A/B）→ **默认图路径无收益，机制待定**

- 事实：`GGML_HIP_GRAPHS=ON`，`USE_CUDA_GRAPH` 已编译；O5 路径默认启用变体键（`omni_o5_enable_cuda_graph_variants`，`OMNI_O5_CUDA_GRAPH_VARIANTS=0` 可关）；gfx1151 的 `cc = GGML_CUDA_CC_OFFSET_AMD + 1151` 高于 Ampere 门槛；解码图（batch 1、Q4_K 的 MUL_MAT_ID）通过兼容性检查。但整条链路没有任何可观测证据表明图在捕获或重放：所有相关日志都是 `GGML_LOG_DEBUG`，`ggml_backend_cuda_get_graph_stats` 无调用者。
- 对照：同一 `m02-t03v2`、同一客户端，`GGML_CUDA_DISABLE_GRAPHS=1` vs 默认，3 对（[evidence](../../perf/m02/evidence/gpu/GRAPH-AB-t03v2-002-agent.json)，PRELIMINARY，blocked）：**禁图一侧更快**——commit 均值比 0.965（上界 0.978）、wall_clock 均值 0.9815（0.993）、wall_clock P95 0.931（0.957）、首信号均值 0.969（0.978），每项上界 < 1。
- 读法：~85–95 ms/步的解码若由 kernel 发射主导，图应带来显著节省；实测为零甚至为负，说明要么图从未稳定重放（每次属性变化都重置 warmup，或变体键导致重捕获），要么 gfx1151 的图重放本身不省发射开销。[graph-stats.patch](../../perf/m02/patches/graph-stats.patch)（capture / replay / eager / warmup / disabled / 不兼容原因的进程级计数器，每个 FC 单元打印一行）已组成到后续全部候选构建中；在弄清机制前不采纳"禁图"作为配置，也不盲开 `GGML_CUDA_GRAPH_OPT`。
- 本节只回答了"默认路径有没有在建图起作用"的一半；D01（Decode 独立图）、D02（Prefill/Decode 图分离）、D03（LLM/TTS 图分离）都要以计数器为前提再做。
