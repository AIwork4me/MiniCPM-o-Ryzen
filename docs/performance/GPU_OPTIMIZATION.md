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

## 6. 记录格式

每个实验进入账本；本文只保留"已采纳/已否决"的摘要表（优化、原理、节省毫秒、数值误差、证据路径），由 Phase 9 反向消融验证无相互抵消。
