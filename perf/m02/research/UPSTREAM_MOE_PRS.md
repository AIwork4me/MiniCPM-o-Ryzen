# M02 研究:上游 MoE / MMQ 优化项盘点与我们的引擎现状

- 引擎:OpenBMB/llama.cpp-omni,pinned `de250a94fbeb31711891e702b12963002bf676a7`(只读克隆 `<工作树>\.local\engine`)。
- 模型:35B-A3B,256 experts,top-8,40 层,hidden 2048,MoE intermediate 512,Q4_K_M;81-token fused prefill 中 MoE `MUL_MAT_ID` ≈700 ms / 全图 ≈1027 ms。
- 采集方式:`gh api`(api.github.com),2027-01-02。所有 SHA/日期均来自 API 原始返回。
- 本地行号引用格式 `file:line`,相对 `ggml/src/ggml-cuda/`。

---

## 1. 总览表

| # | 项 | 仓库 | 状态 | 合并提交 / 关闭日期 | 技术要点 | 目标形状 | 作者声称收益 | 依赖 |
|---|---|---|---|---|---|---|---|---|
| 1 | [discussion 26349](https://github.com/ggml-org/llama.cpp/discussions/26349) | ggml-org | Discussion(无合并状态;API 无 state 字段) | 创建 2026-07-30 | AMD PR Set 2/6 汇总索引:#25/#32/#39/#63/#62 + 上游 #26301 | — | — | 定义了下表 AMD 系列的整体分组与顺序 |
| 2 | [AMD PR 39](https://github.com/AMD-Ecosystem/llama.cpp/pull/39) "size MMQ tile to MoE tokens-per-expert" | AMD-Ecosystem | **已合并** → base `gfx11` | merge `fee8f9925caf391094af6e0d5d0c68e44eca9542`(2026-07-13) | `mul_mat_q_case` 中 MoE 感知 tile 宽度:`ncols_to_tile = min(2*ceil(ncols_dst/nchannels_y), ncols_max)` | MUL_MAT_ID MMQ prefill,RDNA3.5 only,全部 MMQ 量化类型 | pp128 +91.5%,pp1024 +39.4%,tg128 -0.3%(噪声)(Qwen3.6-35B-A3B Q4_K_M, gfx1151) | 在 #25 之后、#63 之前 |
| 3 | [AMD PR 63](https://github.com/AMD-Ecosystem/llama.cpp/pull/63) "compacted MoE tiling (default on)" | AMD-Ecosystem | **已合并** → `gfx11` | merge `f8864197a4e2d07321bfb85466e3ba071e020aa9`(2026-07-27) | 设备端 `mmq_build_moe_block_map`(单 block 前缀和 + 二分 scatter)生成 `block_start[]/block_expert[]`,`mul_mat_q` 按 `(nty, max_m_blocks, 1)` 紧凑网格启动,padding block 自退出;graph-safe(无 host readback) | 同上,仅 prefill(作者用 rocprof 证明 decode 走 MMVQ,零 `mul_mat_q`) | Qwen3.6-35B-A3B:pp128 +5.4% / pp512 +4.5% / pp1024 +4.7% / pp4096 +4.4%(叠加在 #25/#39/#32 之上);tg 持平;MUL_MAT_ID 790/790 pass | 依赖 #25/#39 的同一 mmq.cuh MoE 代码路径 |
| 4 | [AMD PR 32](https://github.com/AMD-Ecosystem/llama.cpp/pull/32) "RDNA3.5 MMQ prefill optimizations" | AMD-Ecosystem | **已合并** → `gfx11` | merge `5b1f28122f82fe5969518c0b5a9b46a0518104a2`(2026-07-24) | `mmq.cuh` 内核级重写:occupancy 感知 mmq_x(LDS 限制)、narrow-N K-quant 双 WG `mmq_x=64`、Q4_K WMMA dequant/`vec_dot` 重排(`ldmatrix` 友好 layout、预计算 scale)、Q6_K scale 提升 + `mmq_x=128` + 批量 B-tile load、tiny-M Q8_0 gate 专用路径、`MMQ_CODEGEN_SPLIT_COLD` HIP/clang codegen 变通 | MMQ prefill:dense 宽 N、narrow-N(Q6_K ffn-down)、tiny-M gate(Q8_0);全部 MMQ 量化类型 | 单 kernel:Q6_K narrow-N 1.14–1.24x,Q8_0 tiny-M gate 1.14x,Q4_K wide 0.97x;E2E TTFT:Qwen3.6-35B-A3B_128 216.9→113.2 ms(**-47.8%**),多数 dense 模型 TTFT -7~11% | 概念上基于 #25 的参数表;后续拆分上游(如 ggml#28195) |
| 5 | [AMD PR 25](https://github.com/AMD-Ecosystem/llama.cpp/pull/25) "Add mmq device table for RDNA3.5" | AMD-Ecosystem | **已合并** → `gfx11` | merge `cc66d2c9deaa939bf1573533913d1aca6414cc48`(2026-06-19) | RDNA3.5 MMQ 常量表(host/device 成对):`mmq_y` 128→64、`nwarps` 8→4 | 全部 MMQ 量化类型的 prefill(decode 走 MMVQ,不受影响) | 27 个 dense+MoE 模型:n=128 prefill +14~18%,512–4096 +2~8%,decode 中性,PPL **bit-identical** | **系列基础**,先于 #32/#39/#63 合并 |
| 6 | [ggml PR 26301](https://github.com/ggml-org/llama.cpp/pull/26301) "dequant-float matvec (mmvdq)" | ggml-org | **关闭,未合并**(2026-11-17,作者自行关闭) | 无 merge commit | 新增 `mmvdq.cu/cuh`:Q4_K/Q5_K/Q6_K 的 dequant-to-float matvec,跳过 q8_1 激活量化;仅 `ne11==1` 连续非 batched;含 dense fused gate+up SwiGLU 变体;`ggml_cuda_dq_mmv_enabled()` RDNA3.5 默认开,env `GGML_CUDA_DQ_MMV/DQ_Q6K/DQ_ROWS` | decode matvec(n=1),k-quant | 38 配置 mean +3.09% / median +2.78%;甜点区 1–4B;Qwen3.5-35B-A3B_128 仅 +0.2% | 独立(decode 侧);作者预告新 PR(fp32 activation + MTP) |
| 7 | [ggml issue 34242](https://github.com/ggml-org/llama.cpp/issues/34242) "wider MMVQ block for few-row mat-vec on RDNA3.5" | ggml-org | **Open**(2026-12-09 创建) | — | `mmvq.cu`:当 `ncols_dst==1` 且无 ids 时用 4 warp/块(复用 GB10 引入的 `halve_iters` 模板参数,~14 行 + 读 `maxThreadsPerBlock` 的守卫防 gfx11-generic 构建崩溃) | decode matvec,矩阵行数 <1024 且 K 长(MoE expert 矩阵典型形状) | Qwen4 35B-A3B Q4_0 tg128 +1.2%;GLM 5.3 Flash UD-Q2_K_XL +2.9%;与 #33582 思路叠加 +3.7~6.1%;dense 持平 | 关联:PR #33582(已关,"no gain")、PR #34997(**Open**,2026-12-17) |
| 8 | [ggml issue 28113](https://github.com/ggml-org/llama.cpp/issues/28113) "MoE garbage output on RDNA3.5 since #27621" | ggml-org | **Closed(completed)** 2026-09-04 | — | 报告:上游把 `ggml_cuda_should_fuse_mul_mat_vec_q()` 条件从 `dst->ne[2] != 1` 改为 `dst->ne[2] > get_mmvq_mmid_max_batch(...)` 后,多 token fused MoE matvec(`mul_mat_vec_q_moe`)在 gfx1151 输出乱码 | decode/小批量 fused MoE matvec | — | 后续排查:#27466/#27621/#25952 组合均无法复现,报告者归因于本地自行 tune 冲突;未产生代码修复 |
| 9 | [ggml issue 28211](https://github.com/ggml-org/llama.cpp/issues/28211) "HIP wrong logits, prompt > n_ubatch" | ggml-org | **Closed(not_planned/stale)** 2026-11-10 | — | 定位:PR #24233(host buffer)引入,UB 拆分路径 + HIP host buffer 交互导致静默 logits 损坏;由 revert PR #28604(上游 commit `d4389a4d`)修复;`865374bb` 为民间先行修复(仅覆盖 gfx1151,gfx1150 同病) | prefill 拆 ubatch(`-ub` < prompt)场景;BF16/Q8_0/Q4 全量化类型皆中招 | — | PPL:BF16 84.7 vs Vulkan 13.8;**吞吐完全不变**,llama-bench 无法发现 |

---

## 2. 每项详情

### 2.1 ggml-org discussion 26349 — AMD PR Set 2 of 6(MMQ / MoE MatMul 汇总)

- Discussion 不是 REST 资源;GraphQL 中 `Discussion` 类型无 `state`/`closedAt` 字段(查询报错 `undefinedField`),故**无法确认其是否关闭**,只能确认:标题 "AMD PR Set 2 of 6 — Review and Summarization of MMQ and MoE - MatMul Optimizations",作者 `Geramy`,创建 2026-07-30T22:42:03Z,3 upvotes,3 条评论。
- 正文把 AMD 下游(fork `AMD-Ecosystem/llama.cpp`)已落地的一批 MMQ/MoE 工作分组给 upstream 评审,Set 2 包含:**#32**、**#39**、**#63**、上游 **#26301**、**#25**、**#62**(`benchmark-moe-mmq`,带 routing 分布生成器 uniform/single/zipf/concentration 的独立 MoE MMQ kernel benchmark)。
- 评论:jimw567 指出 #26301 即其中第 4 项的上游 PR;liangliangchang 宣布把 #32 拆分成子 PR 上游,第一个为 ggml#28195(未抓取,见 §7)。
- 关联 Set:26333(工具链)、26377(FlashAttention)、26378(matvec/fusion decode)、26379(GEMM prefill weight)、26380(layout/concurrency)。
- **价值**:这是 AMD 系列依赖关系的一手索引——#25 先行、#39/#32 并行、#63 收尾默认开启,#62 是配套验证工具。

### 2.2 AMD PR 39 — MoE 感知的 MMQ tile 宽度(已合并)

- 元数据:author `roberteg16`,created 2026-07-08,merged 2026-07-13T14:21:50Z,base `gfx11` ← head `rogarcia.mmq-moe-tile-size`,1 file:`ggml/src/ggml-cuda/mmq.cuh` +13/-1。
- 技术细节(patch 原文):在 `mul_mat_q_case` 的 mmq_x 搜索循环之前插入:
  ```cpp
  int64_t ncols_to_tile = args.ncols_max;
  if (args.expert_bounds != nullptr && GGML_CUDA_CC_IS_RDNA3_5(cc)) {
      const int64_t ncols_per_expert = (args.ncols_dst + args.nchannels_y - 1) / args.nchannels_y;
      ncols_to_tile = 2*ncols_per_expert < args.ncols_max ? 2*ncols_per_expert : args.ncols_max;
  }
  // ntiles_x = (ncols_to_tile + mmq_x - 1) / mmq_x;  // 原为 ncols_max
  ```
  即用"平均 tokens-per-expert 的 2 倍"(覆盖 routing 不均衡)代替"所有 token 落进一个 expert"的最坏假设来选 tile 宽度;大 batch 收敛回 `ncols_max`,dense 不受影响;只限 RDNA3.5。
- 对我们的形状(81 token × top-8,ne02=256):`ncols_per_expert = ceil(648/256) = 3`,`ncols_to_tile = min(6, 648) = 6` → `mmq_x` 从 88 降到 8(见 §4.3 推导)。
- 性能:pp128 549→1051 t/s(+91.5%),pp1024 +39.4%,tg128 -0.3%(噪声);`-r 1` 单次,作者自述无误差条但差值远超噪声。
- 评审:仅 1 条评论(作者自测真实文本后保留);无反对。
- 正确性:纯 host 侧 tile 选择,不改 kernel 数学;风险是极端 routing(单 expert 全收)时回退 `ncols_max`,天然保守。

### 2.3 AMD PR 63 — 紧凑 MoE 网格(已合并,默认开启)

- 元数据:author `roberteg16`,created 2026-07-21,merged 2026-07-27T09:40:25Z,base `gfx11` ← head `rogarcia.mmq-moe-compact-tiling`;files:`mmq.cuh` +114/-12,`scripts/hip/gcn-cdna-vgpr-check.py` +10/-7。曾以 env `GGML_CUDA_MMQ_MOE_COMPACT` opt-in,合并时移除开关、默认开启。
- 技术(参照 vLLM `moe_align_block_size` + `fused_moe_kernel`):
  - 新增 `__global__ mmq_build_moe_block_map(expert_bounds, n_experts, mmq_x, block_start, block_expert)`:**单 block、256 线程**;从 `expert_bounds`(前缀和,ne02+1 项)计算每 expert `ceil(tokens_e/mmq_x)`,共享内存内做**串行前缀和**(作者注明 n_experts ≤ 256 单 pass)+ **并行二分 scatter** 生成 `block_expert[]`;`block_start[n_experts]` = 真实 block 总数(设备侧 "num_tokens_post_padded")。
  - `mul_mat_q` kernel 增加三个参数 `(block_expert, block_start, n_experts)`(经 `GGML_UNUSED_VARS` 兼容 stream-K 编译);conventional-tiling 分支中 `block_expert != nullptr` 时把 `blockIdx.y` 解释为紧凑 m_block:`zt = block_expert[m]`、`jt = m - block_start[zt]`、`wt = 0`(MoE 保证 ne13==1);`m_block >= block_start[n_experts]` 的 padding block 在索引 `block_expert` **之前** return(作者论证无 OOB)。
  - 网格从 `dim3(nty, ntx, ne02)` 改为 `dim3(nty, max_m_blocks, 1)`,`max_m_blocks = ceil((ncols_dst + ne02*(mmq_x-1)) / mmq_x)` 为 **host 可知的上界** → 无 D2H readback,graph-safe;`max_m_blocks >= MMQ_MAX_GRIDDIM_Y(65535)` 时回退 legacy 网格。
  - dense / multi-GPU split / stream-K(NVIDIA、CDNA)路径全部传 `nullptr, nullptr, 0`,不受影响;`mm_ids_helper` 不改。
- 性能(叠加在已含 #25/#39/#32 的 gfx11 基线上,4 个 MoE 模型 pp128/pp512/pp1024/pp4096):Qwen3.6-35B-A3B +5.4/+4.5/+4.7/+4.4%;Qwen3-30B-A3B +5.1/+2.1/+1.0/+1.3%;Qwen3.5-35B-A3B +3.6/+4.2/+3.5/+3.3%;gemma-4-26B-A4B +2.4/+1.9/+3.0/+2.2%。同构建 A/B 证明 tg128 持平(-0.15%,噪声);rocprof 轨迹:tg128 共 603437 次 launch 中 **0** 次 `mul_mat_q` 与 `mmq_build_moe_block_map`(decode 全走 MMVQ)。
- 评审:0 评论、0 review-comment,直接合并。`test-backend-ops -o MUL_MAT_ID` 790/790 pass。
- 例子(patch 内 worked example):8 experts、tokens `[20,0,12,4,8,0,14,6]`、mmq_x=4:legacy 列维 `ntx*ne02 = 40` 个 WG(17 有用、23 浪费,空 expert 各占 5);compact `max_m_blocks = 22`(17 有用 + 5 padding 自退出,空 expert 0 块)。

### 2.4 AMD PR 32 — RDNA3.5 MMQ 内核重写 + codegen 变通(已合并)

- 元数据:author `liangliangchang`,created 2026-06-30,merged 2026-07-24T00:42:26Z,base `gfx11` ← head `lichang.mmq_opt`;files:`mmq.cuh` +579/-29,`tests/test-backend-ops.cpp` +29/-1。PR 正文还提到新文档 `docs/backend/HIP-MMQ-compiler-codegen.md`,但 **files API 显示最终 diff 只有 2 个文件**(该文档未出现在合并 diff 中)。
- 技术(新增标识符,均已验证我们引擎中不存在):`mmq_get_tile_y_k_padded_host/device`、`load_tiles_q4_K_rdna35`、`load_tiles_q4_K_qs_wmma_rdna35`、`load_tiles_q4_K_dm_rdna35`、`vec_dot_q4_K_q8_1_mma`、`vec_dot_q8_0_q8_1_mma_rdna35`、`mmq_q4_K_qs_lds_k`、`mmq_tile_y_load_global(_to_regs)/mmq_tile_y_store_regs`、`mmq_hip_tile_barrier`、`MMQ_CODEGEN_SPLIT_COLD`。
- 分项:LDS 超限时降 `mmq_x` 保 occupancy;K-quant narrow-N(Q6_K ffn-down,N=4096/K=12288 类形状)用双 workgroup `mmq_x=64`;Q4_K dequant 为 WMMA 重排 qs layout + 在 WMMA 累加前预计算 scale;Q6_K 提升 scale 计算、narrow-N 用 `mmq_x=128`、B-tile 批量 load;tiny-M(gate,Q8_0,m=32,n=128,K=4096)专用路径;`MMQ_CODEGEN_SPLIT_COLD` 用 `__syncthreads` 拆基本块规避 HIP/clang 展开问题。
- 作者声称(单 kernel 基准,2026-07-22 评论):Q6_K narrow-N 12288×128×12288 1.14x、1024×128×4096 1.24x;Q8_0 tiny-M gate 80.7→71.0 µs(1.14x);Q4_K wide 532→549 µs(0.97x,小幅回退)。E2E TTFT(80+ 配置):Qwen3.6-35B-A3B_128 **216.9→113.2 ms(-47.8%)**、Qwen3.5-35B-A3B_128 -11.9%、dense 模型 TTFT -7~11%;decode 大多中性,Qwen3-30B-A3B/Qwen3.5-35B-A3B decode +6~8.6%。
- 评审意见(4 条 review-comment):
  - `mgehre-amd`(mmq.cuh,无行号):"This approach looks brittle. Let's please investigate further what affects the unroll decision. Can you try with an explicit unroll pragma?" → 作者回复改用 `__syncthreads` 拆 BB,不再用重复死 if-else 条件。
  - `roberteg16`(mmq.cuh:4654):"Did you intend to also merge this debug statement?" → 作者:"I will remove it in the next PR"(遗留 debug 输出,取 patch 时需检查)。
  - `mgehre-amd`(issue 评论):建议拆 PR + 建 per-kernel shape benchmark 与 QoR 套件对齐 → 后续以 #62 / 拆分 PR(#28195 等)响应。
- **依赖**:与 #25 同文件,先 #25 合并;#63 在其之上继续改 `launch_mul_mat_q`。

### 2.5 AMD PR 25 — RDNA3.5 MMQ 设备参数表(已合并,系列基础)

- 元数据:author `Annieren`,created 2026-06-17,merged 2026-06-19T16:31:58Z,base `gfx11` ← head `annier.mmq-device-table`;1 file `mmq.cuh` +12/-2。
- 技术(patch 原文):`get_mmq_y_host(cc)` 顶部插入 `GGML_CUDA_CC_IS_RDNA3_5(cc) → 64`(否则 AMD 非 RDNA1 = 128);`get_mmq_y_device()` 在 `#if defined(GGML_USE_HIP)` 下新增 `defined(RDNA3_5) → 64`;`mmq_get_nwarps_host(cc, warp_size)` 新增 RDNA3.5 → 4(否则 `amd_mfma_available ? 8 : 256/warp_size`);`mmq_get_nwarps_device()` 新增 `defined(RDNA3_5) → 4`(否则 MFMA/WMMA → 8)。
- 效果:tile 高度减半 + warp 数减半 → 每个 CU 可驻留更多 workgroup(occupancy)。27 个模型(含 qwen35_35b_a3b、gemma4_26b_a4b 等 MoE)gfx1151:n=128 prefill +14~18%,512–4096 +2~8%,decode 中性,**PPL 全部 bit-identical**。
- 评审(jimw567,1 条):确认 host/device 两对参数一致是"load-bearing assumption";分支顺序正确(specific-before-general);不影响 mmvq;LGTM;建议给 64/4 加注释。
- **依赖**:最底层常量表;#32/#39/#63 的 benchmark 基线都含它。**若只移植一项,选它:改动最小、有 bit-identical PPL 证据。**

### 2.6 ggml PR 26301 — mmvdq(dequant-to-float matvec)(关闭,未合并)

- 元数据:author `Annieren`,created 2026-07-30,closed 2026-11-17T22:05:31Z(作者自行关闭),base `master` ← head `annieren.ggml-mmvdq-upstream`,merge_commit_sha = null;files:`ggml/src/ggml-cuda/ggml-cuda.cu` +41/-3,**新增** `mmvdq.cu` +713、`mmvdq.cuh` +29。
- 技术:对 Q4_K/Q5_K/Q6_K 的 matvec,把权重直接 dequant 成 float 做 FP 点积,省去 mmvq 的 q8_1 激活量化 kernel;限 `ne11 == 1`、连续、非 batched;含 dense 的 fused gate+up SwiGLU 变体;`ggml_cuda_dq_mmv_enabled()` 在 RDNA3.5 默认开;env `GGML_CUDA_DQ_MMV`(0 关/非 0 开,未设=架构默认)、`GGML_CUDA_DQ_Q6K`、`GGML_CUDA_DQ_ROWS`(每 block 行数);同时 RDNA3.5 默认开 graph optimization。
- 性能:38 配置 mean +3.09% / median +2.78%,甜点 1–4B(+4~10%),7–9B +1.6%,35B MoE 仅 +0.2%(MiniCPM-o-2.6_VLM +0.6%);作者论证 I2FP 转换不构成瓶颈(ne11==1 时是 weight-bandwidth-bound,ALU 隐藏在 load 延迟下;Q4_0 对照 ≈0)。
- 关闭原因:reviewer `IMbackK` 于 2026-10-27 rebase 实测 "perf neutral on gfx1100 and negative on gfx908 and gfx1201","probably not worth pursuing at this time";作者关闭并表示将开新 PR(覆盖更多 op、MTP、fp32 activation)。该新 PR 截至 2027-01-02 未在本次抓取范围内确认(未核实)。
- **对我们**:decode 不是瓶颈(MoE decode 仅 ≈8 ms/step),优先级低;但其"跳过 q8_1 量化 kernel"思想对减少 decode 的 931 次 launch 仍有参考价值。

### 2.7 ggml issue 34242 — MMVQ 宽块特性请求(Open)

- author `vanlee-araujo`,created 2026-12-09T23:17:55Z,open,1 条评论。
- 提案:`mmvq.cu` 中单列(`ncols_dst==1`)且无 ids 的 matvec 从 1 warp/块改为 4 warp/块;复用为 GB10 加入的 `halve_iters` 模板位,**不新增编译实例**;~14 行 + 守卫:读一次 kernel 的 `maxThreadsPerBlock`,只有与编译一致才走宽路径。
- 动机:RDNA3.5 上 MoE expert 矩阵(行数 <1024、K 长)单 warp 块喂不饱 GPU。实测(Ryzen AI MAX+ 395 / 8060S / ROCm 10.2,master `279ba5e94`,4 轮交替 tg128):Qwen4 35B-A3B Q4_0 60.3→61.0 t/s(+1.2%);GLM 5.3 Flash UD-Q2_K_XL `-ncmoe 5` 16.63→17.11(+2.9%);Llama 3.1 8B Q4_K_M 持平 44.7;pp512 全部 ±0.6% 内;`test-backend-ops` 23440 全过。
- 关联:PR #33582("MMVQ: unroll K loop and skip single-warp reduction for n=1 on RDNA3_5/RDNA4_M",2026-12-09 关闭,上游称无收益;作者在本机测得 +3.7%/+4.2%,叠加后 +3.8%/+6.1%);**PR #34997**("HIP: use 4 warps in MMVQ for few-row matrices on RDNA3.5",2026-12-17 创建,**Open**,基于新的 `MMVQ_PARAMETERS_RDNA3_5` 表并含 gfx11-generic 守卫)。
- 警告(对移植有用):gfx11-generic 编译目标下 device 用 RDNA3 参数表而 host 用 RDNA3.5 表,master 在 58 个 MUL_MAT case 上已出现 NaN/inf(同 #25620/#28339 根因);官方针对 gfx115x 的构建不受影响。我们固定 `-DGPU_TARGETS=gfx1151`,属安全侧,但移植任何 host/device 表时必须两边成对改。

### 2.8 ggml issue 28113 — fused MoE matvec 输出乱码(Closed/completed,未修复即"消失")

- author `Patt92`,created 2026-08-31,closed 2026-09-04(state_reason=completed)。35B-A3B Q8_0,gfx1151,自 `41ef91f7c`(#27621)起所有 token 变 `///////…`,41 t/s 满速 → 数值错误非崩溃。
- 作者定位:上游把 `ggml_cuda_should_fuse_mul_mat_vec_q()` 中 `if (MUL_MAT_ID && dst->ne[2] != 1) return false;` 改成 `dst->ne[2] > get_mmvq_mmid_max_batch(...)`,使多 token 融合路径 `mul_mat_vec_q_moe` 在 HIP 上被激活;改回单行条件即可双向复现/消除。RPC 后端同样中招。
- 排查过程:#27621-only / #27466-only / 两者组合(干净构建)均正常;#25952 亦排除;更新 ROCm 后无法复现,最终报告者自述"related to my own tunes, which collide"。**无上游代码修复**,issue 以"消失"结案。
- 我们的引擎(ggml-cuda.cu:2532)**仍是旧条件 `dst->ne[2] != 1`**,即未引入上游那个可疑改动;该 issue 对我们是"不要照抄上游该条件"的警示,而非已有 bug。

### 2.9 ggml issue 28211 — HIP 静默 logits 损坏(prompt > n_ubatch)(Closed/not_planned)

- author `leok7v`,created 2026-09-01,closed 2026-11-10(stale)。gfx1151,ROCm 7.2,Qwen3.5-0.8B/gemma-4-E2B 等,BF16/Q8_0/Q4_K_M/Q4_0 全中:prompt 超过 `n_ubatch`(默认 512)时 PPL 爆炸(BF16 84.7 vs Vulkan 13.8;最坏 25 万)。
- 根因链(评论区集体定位):PR **#24233**(host buffer 改动)→ 民间修复 `865374bb`(`ggml_cuda_is_gfx1151` 判断,漏 gfx1150,noamsto 指出)→ 上游 revert **#28604**(`d4389a4d`,无条件禁用 host buffer)→ 修复;PR #27311 可能再次引入同类问题,jimw567 持续观察。huppiflupp 关键数据:**坏构建与好构建 pp4096/tg200 吞吐完全一致** —— `llama-bench` 对该缺陷完全失明。
- 对我们的教训:HIP 后端的正确性回归必须用 PPL/logits 对比(如 Vulkan/ CPU 参照),不能只看 t/s;拆 ubatch 与 host-buffer 相关路径是 gfx1151 的高危区。

---

## 3. 与我们 pinned 引擎(de250a9)的包含关系

结论:**5 个已合并/曾提交的技术项全部未包含;7/9 的主体技术在我们树中不存在。**逐项证据(路径相对 `ggml/src/ggml-cuda/`):

| 上游项 | 判定 | 证据 |
|---|---|---|
| PR 25(mmq_y=64 / nwarps=4) | **未包含** | `mmq.cuh:143-146` `get_mmq_y_host` 无 RDNA3.5 分支,gfx1151 落到 AMD 非 RDNA1 → **128**;`mmq.cuh:299-301` `mmq_get_nwarps_host` = `amd_mfma_available(cc) ? 8 : 256/warp_size`,而 `amd_mfma_available` 仅 CDNA 为真(`common.cuh:337-343`)→ **8**;device 侧 `mmq.cuh:308-315` 经 `AMD_WMMA_AVAILABLE`(`common.cuh:275`)→ **8**。全树无 `RDNA3_5` 命中于 mmq.cuh |
| PR 39(ncols_to_tile) | **未包含** | `mmq.cuh:4085` `mul_mat_q_case` 内仅有 `const int ntiles_x = (args.ncols_max + mmq_x - 1) / mmq_x;`;全树 grep `ncols_per_expert\|ncols_to_tile` 零命中 |
| PR 63(紧凑网格) | **未包含** | grep `mmq_build_moe_block_map\|block_expert\|MMQ_MAX_GRIDDIM_Y` 零命中;`mmq.cuh:3962` 仍为 `dim3 block_nums_xy_tiling(nty, ntx, ntzw)` 三维网格;`mmq.cuh:3584` 仍按 `fast_div_modulo(blockIdx.z, nchannels_y)` 解码 expert |
| PR 32(内核重写) | **未包含** | grep `MMQ_CODEGEN_SPLIT_COLD\|mmq_get_tile_y_k_padded\|load_tiles_q4_K_rdna35\|vec_dot_q4_K_q8_1_mma` 零命中 |
| PR 26301(mmvdq) | **未包含** | 无 `mmvdq.cu`/`mmvdq.cuh`;grep `dq_mmv\|mmvdq\|DQ_MMV` 零命中 |
| issue 34242 / PR 34997(4-warp MMVQ) | **未包含** | `mmvq.cu:329-341` `get_mmvq_mmid_max_batch_for_device()` 无 halve_iters 宽块逻辑;#34997 本身是 Open PR,无合并对象可包含 |
| issue 28113 涉及的上游改动 | **未包含(好事)** | `ggml-cuda.cu:2532` 仍为保守条件 `if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) return false;`(上游后来放宽成 `> get_mmvq_mmid_max_batch`,被 28113 指认可疑) |
| issue 28211 的修复(#28604 revert) | **未核实(不适用)** | 该修复针对上游 host-buffer 路径;我们引擎是否含 PR #24233 本身未逐行确认,与本次 MoE prefill 优化无直接交集 |
| 共同基础设施 | **已包含(前置)** | `GGML_CUDA_CC_RDNA3_5` 与 `GGML_CUDA_CC_IS_RDNA3_5` 宏:`common.cuh:79,87`(移植条件已具备);device 侧参数表入口 `get_mmvq_mmid_max_batch_for_device`:`mmvq.cu:329-341`;设备端 ids 重排 `mm_ids_helper`:`mmid.cu:28-117` |

要点:我们的 fork 基线**晚于**上游引入 RDNA3.5 宏与 `get_mmvq_mmid_max_batch` 表(mmvq.cu:202-218 有 rdna3 专用表:Q4_K/Q5_K/Q6_K = 4),但**早于** AMD-Ecosystem 全部 MMQ/MoE 优化(2026-06 之后)。移植 #25/#39/#63 三件套在补丁冲突意义上是干净的。

---

## 4. 我们引擎的当前 MoE matmul 路径(file:line 证据)

### 4.1 入口分发 `ggml_cuda_mul_mat_id`(ggml-cuda.cu:2640-2795)

- 快速路径(ggml-cuda.cu:2653-2680,标注 `[TAG_MUL_MAT_ID_CUDA_GRAPHS]`,graph 可捕获):
  1. `ne2 <= MMVQ_MAX_BATCH_SIZE(8)`(`mmvq.cuh:3`)且 `src0` 量化时:再查 `get_mmvq_mmid_max_batch(type, cc)`(ggml-cuda.cu:2658;host 实现 mmvq.cu:247-278;rdna3 表 mmvq.cu:202-218:Q4_K=4、Q5_K=4、Q6_K=4)→ `ggml_cuda_mul_mat_vec_q`(ggml-cuda.cu:2660 → mmvq.cu:1117)。
  2. 非量化且 AMD → `ggml_cuda_mul_mat_vec_f`(ggml-cuda.cu:2664-2667)。
  3. 否则 `ggml_cuda_should_use_mmq(type, cc, ne12, n_experts=ne02)`(ggml-cuda.cu:2671 → mmq.cu:267-364)→ `ggml_cuda_mul_mat_q`(ggml-cuda.cu:2672)。
  4. 否则 `ggml_cuda_should_use_mmf` → `ggml_cuda_mul_mat_f`(ggml-cuda.cu:2676-2678)。
- **判定(我们的 35B-A3B)**:decode `ne2=1 ≤ 4` → MMVQ;81-token prefill `ne2=81 > 8` → 跳过 MMVQ;`should_use_mmq(Q4_K, gfx1151, 81, 256)`:`amd_wmma_available` 为真(`common.cuh:347-349`),RDNA3 分支(mmq.cu:342-361)中 `n_experts=256 >= 64` → **无条件 true** → MMQ。
- 慢速回退(ggml-cuda.cu:2682-2795,注释明确"requires stream synchronization"):**host 侧排序** —— `cudaMemcpyAsync` ids 到 host + `cudaStreamSynchronize`(ggml-cuda.cu:2710-2711),host 三层循环按 expert 归位 ids(ggml-cuda.cu:2713-2726),H2D + 第二次 `cudaStreamSynchronize`(ggml-cuda.cu:2731-2732),`get_rows_cuda` gather(ggml-cuda.cu:2737)后逐 expert 调 `ggml_cuda_mul_mat`(ggml-cuda.cu:2745-2789)。**MoE 路径唯一的 D2H/H2D 同步点在这里**;量化 + MMVQ/MMQ/MMF 可达时不会走到。
- CUDA-graph 守卫(ggml-cuda.cu:3286-3293):graph 中存在 `MUL_MAT_ID` 且 `!quantized || node->ne[2] > mmvq_mmid_max` → `use_cuda_graph = false`(引用上游 PR #18958)。**我们的 81-token prefill 使整图禁用 CUDA graphs**——即使 MMQ 路径本身已是设备端无同步。

### 4.2 decode MMVQ 路径(每 MoE matmul 2 次 launch)

- `ggml_cuda_mul_mat_vec_q`(mmvq.cu:1117):先 `quantize_row_q8_1_cuda`(mmvq.cu:1170 附近),再按 type/ncols_dst 分发;`ids != nullptr` 时走专用 `mul_mat_vec_q_moe_launch`(mmvq.cu:875-885):**`rows_per_block = 2`(作者注释 "2 gives best perf based on tuning",mmvq.cu:781)**,`block_nums(nblocks_rows = ceil(nrows_x/2), nchannels_dst = ne1 = 8)`、`block_dims(warp_size=32, ncols_dst=1)`(mmvq.cu:783-784, 799)→ 每 MoE matmul 共 2 个 kernel(量化 + moe matvec)。
- `mul_mat_vec_q` kernel 直接读 `ids`(mmvq.cu:762 传 `ids` 指针),**无排序、无 permute buffer**;GLU fusion 仅 `ncols_dst==1`(mmvq.cu:760-770,`fusion only supported for ncols_dst=1`)。
- 阈值:`MMVQ_MAX_BATCH_SIZE = 8`(mmvq.cuh:3),`MMVF_MAX_BATCH_SIZE = 8`(mmvf.cuh:3),`MMQ_DP4A_MAX_BATCH_SIZE = 64`(mmq.cuh:12,仅 NVIDIA dp4a 分支使用,mmq.cu:330-331)。

### 4.3 prefill MMQ 路径(MUL_MAT_ID ≈700 ms 的所在)

- `ggml_cuda_mul_mat_q`(mmq.cu:80-222)MoE 分支(mmq.cu:164-221):
  - `n_expert_used = ids->ne[0] = 8`,`ne_get_rows = ne12 * n_expert_used = 81*8 = 648`(mmq.cu:168-169);`GGML_ASSERT(ne1 == n_expert_used)`(mmq.cu:170)。
  - **ids 处理全在设备端**:`ggml_cuda_launch_mm_ids_helper`(mmq.cu:181 → mmid.cu:139-165):网格 `dim3(n_experts=256,1,1)`、`block_dims(warp_size=32,1,1)`(mmid.cu:131-132);`n_expert_used=8` 走模板特化(mmid.cu:152-154 → kernel 模板 `n_expert_used==8` 分支 mmid.cu:63-93,warp 内 shuffle scan);输出 `ids_src1/ids_dst/expert_bounds`(前缀和,mmid.cu:110-116)。**host 或 device 都没有对 expert 索引做完整 sort/permute 重排**,只有这份紧凑映射。
  - `quantize_mmq_q8_1_cuda` 按 `ids_src1` gather 激活(mmq.cu:203);然后 `ggml_cuda_mul_mat_q_switch_type`(mmq.cu:221)→ `mul_mat_q_case`。
  - `mmq_args`(mmq.cuh:3925-3931):MoE 时 `ncols_dst = ne_get_rows = 648`,`ncols_max = ne12 = 81`(mmq.cu:217,220)——即"全部 token 落进一个 expert"的最坏假设,正是 PR 39 的靶点。
  - `use_stream_k` 仅 NVIDIA≥Volta 或 CDNA(mmq.cu:121-122)→ gfx1151 = **false**,走 conventional tiling。
- tile 选择 `mul_mat_q_case`(mmq.cuh:4057-4140):`mmq_x_max = 128`(mmq.cuh:110-118,wmma 命中)、`mmq_y = 128`(mmq.cuh:143-146)、`nwarps = 8`(mmq.cuh:299-301);从 mmq_x=8 步进 8 找 `ntiles_x = ceil(ncols_max/mmq_x)` 最小者,循环条件 `ntiles_x_best > 1`(mmq.cuh:4070-4089)→ **对我们的 `ncols_max=81`,mmq_x=88 首次达到 ntiles_x=1 并当选**(若共享内存检查放行),无任何 MoE 感知。PR 39 会把 `ncols_to_tile` 压到 `min(2*ceil(81/256)=2? 实为 ceil(648/256)=3 → 6, 81) = 6` → `mmq_x=8`。
- 启动 `launch_mul_mat_q`(mmq.cuh:3944-3995):`nty = ceil(nrows_x/mmq_y)`(gate/up:权重 [2048,512] → nty=4;down:[512,2048] → nty=16)、`ntx = ceil(ncols_max/mmq_x) = 1`、`ntzw = nchannels_y * nsamples_y = ne02 = 256`(mmq.cuh:3959-3962)→ 网格 `dim3(nty, 1, 256)`,`block_dims(32, 8, 1)`(mmq.cuh:3952)。**每 expert × 每 tile 列一个块:即便该 expert 收到 0 token 也照常 launch**。
- kernel 内(ggml mul_mat_q,mmq.cuh:3570-3620):`blockIdx.z → (wt, zt)` 用 `fast_div_modulo`(mmq.cuh:3584);`ids_dst` 非空时 `col_low = expert_bounds[zt]`,`col_high = expert_bounds[zt+1]`,**`jt*mmq_x >= col_diff` 直接 `return`**(mmq.cuh:3597-3607)——这就是 256 个 z 块中大量空 expert 块"launch 后即退"的浪费点(PR 63 的靶点);rows-per-block 概念 = `mmq_y=128` 权重行/块。
- **D2H readback:此路径无任何设备→主机同步**(ids、expert_bounds 全设备端);池分配 `ids_src1/ids_dst/expert_bounds/src1_q8_1` 均 async pool(mmq.cu:172-174, 188)。
- GLU fusion 只存在于 decode 侧:graph 级 pattern `{MUL_MAT_ID, MUL_MAT_ID, GLU}`(ggml-cuda.cu:3715, 3732-3743)最终经 `ggml_cuda_should_fuse_mul_mat_vec_q`(ggml-cuda.cu:2510-2546,要求 `dst->ne[2]==1`,行 2532)只在 MMVQ 生效;**prefill 的 gate/up 是两个独立 MUL_MAT_ID + 独立 GLU op**,`ggml_cuda_mul_mat_q` 无 fusion 参数。

### 4.4 与实测的对应

- prefill MoE ≈700 ms:MMQ 网格 `(4, 1, 256)`(gate/up,×2 个矩阵)+ `(16, 1, 256)`(down),88 宽 tile 中每 expert 实际只有 ~2.5 个 token 列 → 大量空转,有效带宽 ≈19 GB/s(memcpy roofline ≈90 GB/s)与 §4.3 的结构性浪费一致。
- decode ≈85 ms/step、≈931 launches:40 层 × (2 gate/up matmul + 1 down) × 2 kernel + 其余 op;MoE matvec 仅 ≈8 ms → **launch 开销主导**,§4.1 末条的 graph 禁用是直接相关项。

---

## 5. 候选实验 G01–G10 与上游项映射

| 编号 | 实验 | 映射上游项 | 预期收益点 | 风险/依赖 |
|---|---|---|---|---|
| G01 | 移植 #25:RDNA3.5 `mmq_y=64` / `nwarps=4`(host/device 成对) | AMD PR 25 | 全部 MMQ prefill(含 MoE 700 ms 的主体),上游 +14~18% @n=128,PPL bit-identical | 最低;需同时改 `get_mmq_y_host/device`、`mmq_get_nwarps_host/device`,防 host/device 失配(§6) |
| G02 | 移植 #39:`ncols_to_tile = min(2*ceil(ncols_dst/nchannels_y), ncols_max)` | AMD PR 39 | MoE prefill tile 从 88→8 宽,上游同形模型 pp128 +91% | 在 G01 之上验证;纯 host 逻辑;单次 `-r 1` 数据需自测多轮 |
| G03 | 移植 #63:紧凑 MoE 网格(`mmq_build_moe_block_map` + `block_expert/block_start`) | AMD PR 63 | 消除空 expert 块与 padding 列,上游叠加 +4~5%;graph-safe | 在 G01+G02 之后;新增 1 个 kernel/launch(prefill);`max_m_blocks` 上界公式照抄;padding 自退出逻辑需逐行核对 |
| G04 | occupancy 感知 mmq_x(`mmq_get_tile_y_k_padded`)与 narrow-N 双 WG `mmq_x=64` | AMD PR 32(局部) | Q6_K ffn-down narrow-N 1.14~1.24x;我们 down 权重 [512,2048] 的 nty=16 形状受益 | 仅取 occupancy 部分,不引入 `MMQ_CODEGEN_SPLIT_COLD`;与 G01 改同一批常量,注意合并 |
| G05 | Q4_K WMMA dequant/qs-layout 重排 + 预计算 scale(`load_tiles_q4_K_rdna35` 系) | AMD PR 32(局部) | Q4_K 是我们 gate/up/down 全部权重类型,单 kernel 1.0~1.1x | 大 patch(+579),建议按函数粒度摘取;PPL 回归必做 |
| G06 | tiny-M Q8_0 gate 专用路径 | AMD PR 32(局部) | 仅当有 Q8_0 张量时有效;我们 Q4_K_M 模型收益存疑 | 低优先;除非换量化格式否则跳过 |
| G07 | mmvdq(dequant-to-float matvec) | ggml PR 26301(未合并) | decode -1 次 q8_1 量化 launch/子图;35B 上游仅 +0.2% | 低优先(decode 非瓶颈);上游已关闭,拿 mmvdq.cu 源码需从 PR head SHA 取内容 |
| G08 | MMVQ 4-warp 宽块(few-row matvec) | issue 34242 / PR 34997(Open) | decode tg +1.2~2.9%,prefill 不动 | 低优先;守卫必须带 `maxThreadsPerBlock` 检查;等 #34997 走向 |
| G09 | 让 prefill `MUL_MAT_ID` MMQ 路径 graph-safe,解除 ggml-cuda.cu:3286-3293 的整图禁用 | 引擎现状(上游 ref PR #18958;#63 已证明 MMQ prefill 无 host 同步) | 81-token prefill 全图一次 launch;间接减少 decode 侧 launches | 需先完成 G03(池分配 + 设备端 block map 是前提);正确性回归用 PPL 而非 t/s(28211 教训) |
| G10 | 移植 #62 的 `benchmark-moe-mmq`(routing 分布生成器 + roofline)作为本地 kernel 基准 | AMD PR 62(discussion 26349 列出) | 为 G01–G05 提供 per-kernel A/B 与真实 routing 分布验证 | 无引擎改动;先做可避免 mgehre-amd 指出的"benchmark 不可信"问题 |

**推荐顺序**:G10 → G01 → G02 → G03 →(视结果)G04/G05 → G09。G01+G02+G03 组合即上游 gfx11 分支上对 Qwen3.5/3.6-35B-A3B 的完整已验证链路,三者合并提交 SHA 已知,可逐 commit cherry 基准。

---

## 6. 正确性风险

1. **host/device 参数失配**(PR 25 评审的 load-bearing 项):`mmq_y`、`nwarps` 必须 host 与 device 完全一致,否则 grid/共享内存按一套参数算、kernel 按另一套执行 → 未定义行为。同类根因:gfx11-generic 目标下 host 用 RDNA3.5 表而 device 用 RDNA3 表,上游已有 58 个 MUL_MAT case NaN/inf(issue 34242,#25620/#28339)。我们固定 `GPU_TARGETS=gfx1151` 安全,但任何移植都必须两处成对改并跑 `test-backend-ops`。
2. **#63 紧凑网格的边界**:padding block 必须在索引 `block_expert` 前 return;`wt=0` 依赖 MoE `ne13==1`(mmq.cu:164 已有 assert);`max_m_blocks >= 65535` 需回退 legacy 网格;stream-K/split 路径必须保持 `nullptr, nullptr, 0`。上游证据:MUL_MAT_ID 790/790、tg 轨迹 0 次 `mul_mat_q`。
3. **fused MoE matvec 数值类故障**(issue 28113):上游放宽 `dst->ne[2] != 1` 守卫后 gfx1151 曾全 token 乱码,最终未定位到上游代码缺陷(疑似本地 tune 冲突)——警示:凡改 MoE matvec 融合/launch 守卫,PPL 与 logits 抽样必须与改前逐位或近位对比,不能凭 t/s 判定成功。
4. **静默数值损坏对流式基准不可见**(issue 28211):PR #24233 类 host-buffer 改动曾让 HIP gfx1151 PPL 爆炸 20 倍而吞吐不变。我们每组实验的验收标准必须含:固定语料 PPL(Vulkan 或 CPU 参照)+ logits 抽样对比 + `test-backend-ops`;且 prompt 长度覆盖 `> n_ubatch` 与 `< n_ubatch` 两种。
5. **编译器 codegen 变通的脆弱性**(PR 32 评审):`MMQ_CODEGEN_SPLIT_COLD`/`__syncthreads` 拆块依赖 ROCm clang 版本的展开行为(mgehre-amd:"looks brittle");ROCm 10.2 上需重验 ASM(上游验收法:`ds_load_b128` 计数);另注意 #32 曾遗留 debug 输出(mmq.cuh:4654),摘取 patch 时剔除。
6. **性能数据的噪声纪律**:#39 用 `-r 1` 自述无误差条;我们的验收按工作约定需多轮、报告成功/失败次数,不能复现的收益不记为成功。

---

## 7. 缺口与未能获取项

1. **discussion 26349 的"状态"**:REST 无 discussions 资源;GraphQL `Discussion` 类型无 `state`/`closedAt`/`stateReason` 有效字段(`stateReason` 返回 null,`state` 直接报 `undefinedField`)→ **未能获取:该 Discussion 是否已关闭**。已获取:标题、作者、创建时间、3 条评论、正文全文(经 GraphQL `body`)。
2. **PR 26301 后继 PR**:作者称将开"更完整版本 + MTP + fp32 activation"新 PR,该 PR 编号/状态未能获取(未做全仓搜索,超出本次 9 项范围);需后续确认以免重复造轮子。
3. **ggml#28195**(AMD PR 32 的首个上游拆分 PR,liangliangchang 在 discussion 26349 评论区提及)及其后续子 PR 列表:未抓取(未核实),评估"等上游 vs 自行移植 G04/G05"时应先查。
4. **AMD PR 32 的 `docs/backend/HIP-MMQ-compiler-codegen.md`**:PR 正文列出该文档,但 files API 返回的最终 diff 只含 `mmq.cuh` 与 `tests/test-backend-ops.cpp` 两个文件 → 文档未随 PR 落地(或后续被移除);codegen 变通的完整说明只能从 PR 正文与 review 评论重建。
5. **AMD PR 62(`benchmark-moe-mmq`)**:仅在 discussion 正文被引用(编号、标题),未抓取其 diff/状态;G10 落地前需单独取。
6. **未核实项标注**:§3 中 issue 28211 修复(#28604)与我们引擎的关系未逐行核实;§2.6 作者预告的新 PR 状态未核实;以上均已随文标注。
7. 本文档未做任何 GPU 实测;所有性能数字均为上游作者声称,标注了来源与测量条件。
