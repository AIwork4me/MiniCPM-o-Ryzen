# MAC_BASELINE — MiniCPM-o 5.5 在 Apple Silicon 上的公开性能基线（M02 素材）

- 用途：为 Windows (AMD Ryzen AI Max+ 395) vs Mac 的对比提供严格可溯源的 Apple Silicon 参考表。
- 抓取日期：**2027-01-02**（所有 GitHub 引用均记录 commit SHA；HF/博客为当日页面内容）。
- 规则：不捏造数字；每个数字必须有来源；可信程度标签只用 `官方实测` / `社区实测` / `二手报道` / `理论估计` / `未核实`；**绝不把 M4 iPad 与 M5 Mac 的数字混为一谈；绝不把 tokens/s、整帧提交延迟、决策延迟、首音延迟当作同一指标**。
- 未能获取的页面明确标注 `未能获取：<原因>`，不用记忆填充数字。
- 说明：本文只收集 Apple Silicon 数据；Ryzen AI Max+ 395 的对照数据由 M02 其他文档负责。

## 0. 引用文档清单（含 commit SHA）

| 仓库 | 文件 | commit / 版本 | 提交日期 |
| --- | --- | --- | --- |
| OpenBMB/MiniCPM-o | README.md | `7b03afe0` (7b03afe0852a3507a8177b5c75f831679dcb195b) | 2026-12-31 |
| OpenBMB/MiniCPM-o | docs/minicpm_o5dot5_en.md | `e4119d5f` (e4119d5f0e00211c80205d14dc6e09d03d0452fd) | 2026-12-31 |
| OpenBMB/MiniCPM-o | docs/minicpm_o5dot5/SKILL_en.md | `2d2fbc02` (2d2fbc026c90721c0103778149c3dcceece46481) | 2026-12-29 |
| OpenBMB/MiniCPM-o | docs/DuFlex_en.md | `2d2fbc02` | 2026-12-29 |
| OpenBMB/llama.cpp-omni | 仓库 HEAD（抓取时） | `2a346dfb` (2a346dfb9cfb4e173d2292b2b0af7e40d1228d3b) | 2026-12-31 |
| OpenBMB/llama.cpp-omni | README.md | `13e30de0` (13e30de0a4e49ce1fbc07a9532c3eba5ec78c556) | 2026-12-31 |
| OpenBMB/llama.cpp-omni | docs/SKILL.md | `2a346dfb` | 2026-12-31 |
| OpenBMB/llama.cpp-omni | docs/les/lookahead-expert-scheduling.md | `d58889f2` (d58889f20a6f20d34ca71060fd5867b40946171f) | 2026-12-29 |
| OpenBMB/llama.cpp-omni | docs/les/lookahead-expert-scheduling-2.0.md | `d58889f2` | 2026-12-29 |
| OpenBMB/llama.cpp-omni | docs/les/les2-config.md | `e4488f30` (e4488f3005636ff4d1ab32c614eb6b308e469c15) | 2026-12-31 |
| OpenBMB/llama.cpp-omni | docs/benches/mac-m2-ultra/mac-m2-ultra.md | `f8e567d8` (f8e567d81a40f98c417010bf8740594c58ef4d88) | 2026-12-27 |
| OpenBMB/llama.cpp-omni | app/ios/README.md | `934382ac` (934382acac27b2ae483caaa6d057f28739b26e4c) | 2026-12-20 |
| OpenBMB/llama.cpp-omni | app/macos/README.md | `06c5f2ec` (06c5f2ece7b7072beb8aee7a6929f47b6fab929a) | 2026-12-25 |
| OpenBMB/CPM-o-Desktop | README.md / docs/local-o55.md | `9a547d9a` (9a547d9a693aeedff0…) | 2026-12-30 |
| Anionex/mac-inference-recipes | 仓库 HEAD（抓取时） | `de75227c` (de75227ca234417984d483b2accf7b99b9522481) | 2027-01-01 |
| Anionex/mac-inference-recipes | models/minicpm-o-5.5/docs/README.md、benchmarks/README.md、results/m5-pro-48gb/* | `06a44479`（docs 与补丁）/ HEAD（结果 CSV） | 2026-12-31 / 2027-01-01 |

---

## 1. 指标口径对照（Metric definitions）

MiniCPM-o 5.5 全双工以 **1 秒为一个输入 unit**（audio 16 kHz 单声道 1 s 一块；omni 模式每 unit 恰好配 1 帧视频）。不同文档对"延迟"的起止点定义不同，**下列四种指标不可互换**：

| 指标 | 定义与计时起止点 | 定义出处 |
| --- | --- | --- |
| **decision latency（听说决策延迟）** | 每个 1 s unit 内，模型输出 listen/speak 判定所需时间。Anionex 口径：计时从**客户端发送该 unit** 开始，到听说决策产生；duplex prefill 取"每帧最后一批输入到 native 同步点（决策前）"的耗时。OpenBMB 官方口径："P95 **frame-level** decision latency"（M4 iPad 0.88 s） | Anionex/mac-inference-recipes `benchmarks/README.md`（"计时从客户端发送对应单元开始，分别记录听说决策与整帧提交""双工 Prefill 使用每帧最后一批输入到同步点的耗时"）；HF 模型卡（"P95 frame-level decision latency"）；llama.cpp-omni README（"Every second the model makes a listen / speak decision"） |
| **unit commit latency（整帧提交延迟）** | 每个 1 s unit 从**客户端发送**开始，到该 unit 完整提交（含该 unit 的 prefill+决策+生成+TTS 排出，`response.unit.committed`）的耗时。官方 SKILL 的 "~0.8 s 计算 / 1 s 输入"、 "~1.25 s / 1 s" 是**每秒计算量的实时率式表述**，不是分位数意义上的 unit commit P50/P95 | Anionex `benchmarks/README.md`；llama.cpp-omni README（`response.unit.committed` 事件）；MiniCPM-o `SKILL_en.md` §6 |
| **first audio latency（首音延迟）** | 有三种互不等价的口径，引用时必须注明：① 官方优化口径：`OMNI_TTS_RETRY_FIRST=1` 把 "first voice 2.1 s→0.9 s"（起点未逐步定义，指本轮回复发声开始）；② Anionex `first_audio`：**发声帧提交输入 → 收到首包 PCM**；③ Anionex `utterance_to_pcm`：**用户首句说完 → 首包 PCM**（含用户说话期） | MiniCPM-o `SKILL_en.md` §4 环境变量表；llama.cpp-omni `docs/SKILL.md` §4；Anionex `benchmarks/README.md` |
| **realtime factor（RTF）** | 处理耗时 / 时间预算。官方口径：普通 duplex 全链路 ≈0.8 s 计算 / 1 s 输入（RTF≈0.8，流畅）；fc 会话 ≈1.25 s / 1 s（超预算 25%，语音卡顿）。Anionex 口径：`tts_rtf` = TTS 处理耗时 / 生成音频时长；`e2e_rtf` = 整帧处理耗时 / 1 s | MiniCPM-o `SKILL_en.md` §6（"an FC session needs ~1.25s of compute per second — 25% over the realtime budget… the plain duplex path costs ~0.8s/s"）；Anionex `benchmarks/README.md`（"语音 RTF 为对应处理耗时除以生成音频时长"） |

另有 decode tokens/s（LLM 解码吞吐，generated tokens / decode 时间，LES 文档明确此口径）与 prefill tokens/s，属于第五类指标，同样不与延迟混用。

---

## 2. LES 2.0 (Lookahead Expert Scheduling) 是什么

- **LES 1.0**（llama.cpp-omni `docs/les/lookahead-expert-scheduling.md` @ `d58889f2`）：面向端侧 MoE 的"前瞻专家调度"。专家权重常驻 SSD/存储，靠三件事提速：① 跨层路由预测的专家预取与计算调度（预测只影响预取，不改变输出，免训练）；② 权重访问优化（逐层混合精度量化 + 专家重排为连续存储提升 flash 顺序读）；③ 可选训练 predictor。配合改制的 **DSpark speculative sampling**。1.0 公开评测对象是 **MiniCPM-V 4.7 35B-A3B**（不是 MiniCPM-o 5.5）。
- **LES 2.0**（`docs/les/lookahead-expert-scheduling-2.0.md` @ `d58889f2`）：官方原文 "LES 2.0 is the next generation of LES for on-device MoE inference in llama.cpp-omni"，把前瞻调度**从 decode 扩展到 prefill**。技术报告标注 "Coming soon… once LES 2.0 is open-sourced"，即**截至抓取日公开技术报告尚未发布**。
- **适用平台**（官方 README on-device cases @ `13e30de0`）：MiniCPM-o 5.5 在 **iPad Pro 11-inch M4** 上靠 LES 2.0 实现本机实时全双工；MiniCPM-V 4.7 靠 LES 1.0 上 iPhone 18 Pro Max / iPad Pro M4 / iPhone 17 Pro Max。Mac 侧：llama.cpp-omni 的 Metal 后端支持 LES（`--moe-slot-bank` / `--moe-decode-window` / `--moe-prefill-resident` / `-md --spec-type draft-dspark`），LES 需要 **LCO 重打包 GGUF**（`les.moe.layout` 元数据；普通 Q4_K_M 文件缺该元数据，SKILL 明确说明）。
- **引擎内配置**（`docs/les/les2-config.md` @ `e4488f30`）：LES 2.0 decode profile 编译进引擎（`src/les2/`），MiniCPM-o 5.5 注册了两个 preset：`off`（不剪枝）与 `d-k4`（decode 逐层 top-k 剪枝，平均 k=4.00，**当前默认**）；选择方式 `--les2-profile minicpm-o/5.5/d-k4` 或 `LLAMA_LES2_PROFILE` 环境变量；prefill 侧保持模型默认 top-k。
- **CPM-o-Desktop**（`docs/local-o55.md` @ `9a547d9a`）的 Mac 一键部署会把主模型**转换成 LES 权重**（"The main model needs conversion to LES"，转换需 ≥25 GiB 额外空间），引擎锁定在 llama.cpp-omni `151327f` 。

---

## 3. 官方实测（OpenBMB 发布，Apple Silicon）

### 3.1 MiniCPM-o 5.5 · iPad Pro 11-inch M4（LES 2.0）——官方实测

统一条件（适用于本表每一行）：芯片 = Apple M4 (iPad Pro 11-inch)；内存 = 未逐条披露（该机为 16 GB 机型，官方未在数字旁边注明内存，仅 LES 1.0 文档对 V4.7 注明 iPad 16 GB）；模型 = MiniCPM-o 5.5 (35B-A3B MoE)；量化格式 = 未披露（"on-device memory and quantization optimizations"）；后端 = llama.cpp-omni 端侧管线（LES 2.0）；上下文/TTS 步数 = 未披露；来源 = OpenBMB/MiniCPM-o `docs/minicpm_o5dot5_en.md` @ `e4119d5f` + 仓库 README @ `7b03afe0` + HF 模型卡；抓取 2027-01-02；标签 `官方实测`。

| 指标 | 计时起止点 | 样本数 | 原始数值 | fc 状态 | 视觉输入 | 音频输入 | 来源 URL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 内存占用（启用 LES 2.0 后） | 进程峰值（官方未细述口径） | 未披露 | **42.4 → 7.58 GiB（-82%）** | 未披露 | 实时（未披露分辨率/切片） | 实时 1 s unit（16 kHz） | https://github.com/OpenBMB/MiniCPM-o/blob/e4119d5f0e00211c80205d14dc6e09d03d0452fd/docs/minicpm_o5dot5_en.md |
| **P95 decision latency（启用 LES 2.0 后）** | frame-level 每秒听说决策 | 未披露 | **2.28 s → 0.88 s** | 未披露 | 同上 | 同上 | 同上；HF 卡："P95 frame-level decision latency from 2.28 s to 0.88 s" |
| decode tokens/s（M4 iPad，o 5.5） | — | — | **官方未发布**（缺口，见 §8） | — | — | — | — |

注意：0.88 s 是 **决策延迟 P95**，不是首音延迟、不是 unit commit、更不是 tokens/s。基线 2.28 s 对应"未启用 LES 2.0 优化"的状态。

### 3.2 MiniCPM-o 5.5 · M5 32GB Mac（官方 SKILL 部署实测口径）——官方实测

统一条件：芯片 = Apple M5；内存 = 32 GB 统一内存（"tested on M5 32GB"，Q4_K_M 权重 ~20 GB，仅允许单引擎实例）；模型 = MiniCPM-o 5.5；量化 = Q4_K_M（Q8_0/BF16 亦有发布）；后端 = llama.cpp-omni + Metal（"Use GGUF + Metal for vision. The CoreML/ANE packages on ModelScope measured slower on this machine and ANE compilation fails"）；上下文 = `-c 16384`；TTS = 5-step DiT Token2Wav（prompt_cache.gguf 必须 5 步版）；来源 = OpenBMB/MiniCPM-o `docs/minicpm_o5dot5/SKILL_en.md` @ `2d2fbc02` 与 OpenBMB/llama.cpp-omni `docs/SKILL.md` @ `2a346dfb`；抓取 2027-01-02；标签 `官方实测`。

| 指标 | 计时起止点 | 样本数 | 原始数值 | fc 状态 | 视觉输入 | 音频输入 | 来源 URL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 全链路计算实时率（duplex 基线） | 每 1 s 输入所需的计算时间（秒/秒） | 未披露 | **≈0.8 s 计算 / 1 s 输入**（"stays smooth"） | **off**（建议 `--disable-fc`） | 实时视频（vision Metal；未披露切片数） | 1 s unit、16 kHz | https://github.com/OpenBMB/MiniCPM-o/blob/2d2fbc026c90721c0103778149c3dcceece46481/docs/minicpm_o5dot5/SKILL_en.md §6 |
| 全链路计算实时率（FC 工具调用） | 同上 | 未披露 | **≈1.25 s 计算 / 1 s 输入**（超实时预算 25%，"speech stutters"） | **on** | 同上 | 同上 | 同上 |
| 首音优化（first voice） | 回复发声开始 → 首个语音窗口（`OMNI_TTS_RETRY_FIRST=1` 在第 2 个 unit 边界提前冲刷短窗口） | 未披露 | **2.1 s → 0.9 s**（官方注明"do not disable"） | 未注明 | 同上 | 同上 | 同上 §4 环境变量表 |
| decode tokens/s（M5 32GB） | — | — | **官方未发布**（缺口，见 §8） | — | — | — | — |

补充官方定性结论（同一来源，M5 32GB）：LES 需用 `LCO-MiniCPM-o-5_5-Q4_K_M.gguf` 并加 `--moe-slot-bank 256 --moe-decode-window 48`（`docs/SKILL.md` §4 @ `2a346dfb`）；`LLAMA_MOE_KEEP_DECODE=1` 使 decode 专家缓存命中率 77%→93%；vocoder 必须 `OMNI_VOC_DEVICE=gpu:0` 留在 Metal GPU，否则 `t2w_ms` 慢 5–7 倍并触发 120 ms 停顿（`docs/SKILL.md` §4，比 MiniCPM-o 侧 SKILL 多出的一条）。**官方没有给出 M5 32GB 的绝对分位数延迟与 tokens/s。**

### 3.3 官方发布、但模型不是 MiniCPM-o 5.5 的 Mac/iOS 参考数（防止误引）——官方实测（模型不同）

以下数字经常被误当成 "MiniCPM-o 5.5 Mac 性能"，实际是官方用**别的模型**测的。列出以正本清源，禁止进入 o 5.5 对比表。

| 模型 | 芯片/设备 | 指标 | 原始数值 | 来源 |
| --- | --- | --- | --- | --- |
| MiniCPM-o **4.5** (9B dense, F16) | Apple **M4 Max** (Metal) | TTFT | **< 650 ms** | llama.cpp-omni README @ `13e30de0`（"MiniCPM-o 4.5 reference latency (F16)" 表） |
| MiniCPM-o 4.5 (F16) | M4 Max | Prefill（vision+audio；audio-only） | **~30 ms**（audio-only） | 同上 |
| MiniCPM-o 4.5 (F16) | M4 Max | LLM decode | **~12 ms/token** | 同上 |
| MiniCPM-o 4.5 (F16) | M4 Max | TTS generation | ~10 ms/token | 同上 |
| MiniCPM-o 4.5 (F16) | M4 Max | Token2Wav | ~450 ms/chunk（RTF ~0.47×） | 同上 |
| MiniCPM-o 4.5 内存 | Apple 统一内存 | Full omni 常驻 | F16 ~19 GB；Q8_0 ~12 GB；Q4_K_M ~8.5 GB | 同上 |
| MiniCPM-V **4.7** 35B-A3B (LES 1.0+DSpark) | iPhone 18 Pro Max 12 GB | decode | **20.51 token/s**（SSD 基线 3.38 → LES 6.57 → +载入优化 11.34 → +混合精度 17.16 → +DSpark 20.51，6.07×） | `docs/les/lookahead-expert-scheduling.md` @ `d58889f2` |
| MiniCPM-V 4.7 35B-A3B (LES 1.0+DSpark) | iPad Pro 11-inch M4 16 GB | decode | **17.39 token/s**（基线 2.97 → 9.81 → 14.92 → 17.39，5.86×） | 同上 |
| MiniCPM-V 4.7 35B-A3B | iPhone 17 Pro Max（3 GB 内存占用） | decode | 13+ token/s | OpenBMB/MiniCPM-o README @ `7b03afe0` |
| MiniCPM-V 4.7 (LES repack `mix_q3gud_im`, 14.44 GiB) | iPhone 18 Pro Max (12 GB, LComni) | decode 稳态/整答均值 | **~20 tok/s 稳态（峰值 20.6）/ 14.3 tok/s**（含冷缓存；`bank=256, window=56, K=8`）；"参考 app 在同机 24.4 t/s（`c=64`）" | llama.cpp-omni `app/ios/README.md` @ `934382ac` |
| MiniCPM-V 4.7 (LES repack 15.5 GB Q3_K) | **M4 Max**（整文件本机载入） | 模型载入 | **2.6 s** | 同上（"Measured on an M4 Max, whole-file 15.5 GB Q3_K via the local model folder: load 2.6 s"） |

### 3.4 官方仓库中的 Mac Studio（M2 Ultra）Metal 基线——但测的是其他文本模型——官方实测（模型不同）

llama.cpp-omni `docs/benches/mac-m2-ultra/mac-m2-ultra.md` @ `f8e567d8`：Darwin 25.2.0 / arm64 **T6020**（Mac Studio 机型，主机名 gg-studio），16 线程，Metal+BLAS，`llama-bench` tg32（build b828e18c7 #7948）。**与 MiniCPM-o 5.5 无关**，仅作"同引擎家族、同量化思路在高端 Mac 的吞吐量级"参照：gpt-oss-20B MXFP4 tg32 **129.97 t/s**；gpt-oss-120B tg32 **85.60 t/s**；Qwen3-Coder-30B-A3B Q8_0 tg32 **78.97 t/s**；GLM-4.7-Flash（deepseek2 30B.A3B Q8_0）tg32 **59.58 t/s**；Qwen2.5-Coder-7B Q8_0 tg32 **79.68 t/s**；gemma-3-4b Q4_0 tg32 **134.28 t/s**。

---

## 4. 社区实测（MiniCPM-o 5.5，Apple Silicon）

### 4.1 Anionex（@anion_ex）· MacBook Pro M5 Pro 48 GB —— 社区实测（目前唯一成体系的 M5 Mac o5.5 实测）

- 数据源（一手）：https://github.com/Anionex/mac-inference-recipes —— `models/minicpm-o-5.5/benchmarks/`（README + `results/m5-pro-48gb/` 的 `aggregates.csv`、`summary.csv`、`units.csv`、`paired.csv`、`measurements.json`、`smoke-pressure.csv`，含 SHA-256 与 `verify.py` 复算脚本）。仓库 HEAD `de75227c`（2027-01-01），模型 docs/补丁 `06a44479`（2026-12-31）。抓取 2027-01-02。
- X 帖 https://x.com/anion_ex/status/2137968425876214057 **无法抓取**（DNS 污染/连接超时）。同一作者的上述 GitHub 仓库公开了与推文同口径的完整原始数据（推文见搜索结果摘要转述，内容与仓库一致），故本节数字按一手 `社区实测` 处理，X 帖本身记 `未核实`（见 §7）。
- 环境与配置（`models/minicpm-o-5.5/docs/README.md` @ `06a44479`）：
  - 硬件：MacBook Pro，**M5 Pro，16 核 GPU，48 GiB 统一内存**；macOS 26.6，Apple clang 21.0。
  - 引擎：**OpenBMB/llama.cpp-omni @ `7908efa4`** + 作者基线补丁（改工具调用帧索引、打断边界与**计时逻辑**）→ 数字与 vanilla 上游**不完全可比**。
  - 前端：OpenBMB/MiniCPM-o-Demo @ `1cd6e512`（补丁版）。
  - 权重：**官方 Q4_K_M 原包**（HF revision `2810853e`；ModelScope `71d56726`），**未启用 LES**（原文："保留专家路由与模型精度，未启用 LES。使用基线内核"），`LLAMA_MOE_NO_OWN_ALLOC=1`（映射复用 MoE 权重，避免二次大缓冲）。
  - 启动参数：`-ngl 99 -c 16384 -b 2048 -ub 512 -t 4 --seed 123`；`OMNI_O5_WINDOW_MODE=capacity`；`OMNI_SLICE_CAP=9`；回放 duplex 请求 `max_slice_nums=2`。
  - 音频：输入 16 kHz 单声道（1 s/unit），输出 24 kHz PCM。
  - 样本规模：17 场双工会话 315 个 unit（其中 FC 全组 9 场 173 unit，105 有画面 / 68 纯音频）；工具开关配对 8 场 ×142 unit；单轮文本 5 题。
  - 视觉 token 量（由 CSV 推算）：omni_fc 组 vision_tokens 21036 / 105 帧 ≈ **200 tokens/帧**；audio 10 tokens/unit。

**A. decode / prefill 吞吐（M5 Pro 48GB，Q4_K_M，LES off，Metal）**

| 场景组 | fc | 会话数/unit 数 | 指标 | 原始数值 | 计时口径 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fc 全组（含 OmniLiveAct） | on | 9 / 173 | **decode tok/s（中位数）** | **66.22**（66.2218） | 会话内逐帧 decode 吞吐中位数 | aggregates.csv `fc` 行；benchmarks/README | 2027-01-02 | 社区实测 |
| fc 全组 | on | 9 / 173 | prefill tok/s（中位数） | 872.35 | duplex prefill（每帧最后一批输入→native 同步点） | 同上 | 2027-01-02 | 社区实测 |
| plain 对照组 | off | 8 / 142 | decode tok/s（中位数） | 67.03 | 同 fc 组 | aggregates.csv `plain` | 2027-01-02 | 社区实测 |
| omni_plain | off | 4 / 74 | decode tok/s（中位数） | 69.41 | 同上 | 同上 | 2027-01-02 | 社区实测 |
| audio-only fc | on | 4 / 68 | decode tok/s（中位数） | 63.72 | 同上（无视觉帧） | aggregates.csv `audio_fc` | 2027-01-02 | 社区实测 |
| 单轮纯文本 `long`（44 in/191 out token） | n/a | 1 题 | decode tok/s | 74.44 | 原生请求采样期 | models/…/README.md 实测速览 | 2027-01-02 | 社区实测 |
| 单轮纯文本 `long` | n/a | 1 题 | prefill tok/s | 194.40 | 输入 KV 位置数/首采样 token | 同上 | 2027-01-02 | 社区实测 |
| 单轮纯文本 `long` | n/a | 1 题 | TTFT | 343 ms（342.83） | 客户端发出→首个采样 token | 同上 | 2027-01-02 | 社区实测 |

**B. 整帧提交延迟 unit commit latency（M5 Pro 48GB）**

| 场景组 | fc | 样本 | P50 | P95 | P99 | 最大 | 起止点 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fc 全组 | on | 173 units | **468 ms**（468.39） | **759 ms**（759.35） | 824 ms | 956 ms | 客户端发送 unit → 整帧提交 | aggregates.csv `fc`；README 徽章 "FC_commit_P95 759 ms" | 2027-01-02 | 社区实测 |
| all_duplex（17 场混合） | 混合 | 315 units | 441 ms | 670 ms | 786 ms | 956 ms | 同上 | aggregates.csv `all_duplex` | 2027-01-02 | 社区实测 |
| plain 对照组 | off | 142 units | 419 ms | 492 ms | 508 ms | 509 ms | 同上（无工具负担时 commit≈decision） | aggregates.csv `plain` | 2027-01-02 | 社区实测 |
| 配对同媒体（8 场） | on | 142 units | 442 ms | **729 ms** | 767 ms | 836 ms | 同上 | aggregates.csv `paired_fc` | 2027-01-02 | 社区实测 |
| 配对同媒体（8 场） | off | 142 units | 419 ms | **492 ms** | 508 ms | 509 ms | 同上 | aggregates.csv `paired_plain` | 2027-01-02 | 社区实测 |

> 结论：同媒体配对下，开工具使整帧提交 P95 从 492 ms → 729 ms（约 +237 ms）；不开工具时整帧能压进 1 s 实时预算（0 未超 1 s），开工具后 P95 759 ms 仍 < 1 s（0 个 unit 超 1 s），但已用掉 76% 预算。这与会话级 RTF 的结论（fc 0.92 vs off 1.12，见 D 表）方向一致：**M5 Pro 48GB 上 fc on 是"能实时但不宽裕"，比官方 M5 32GB 的"1.25 s/s 卡顿"结论更乐观——机器档位不同（Pro 48GB vs 32GB）且引擎带补丁，不能直接互换结论。**

**C. 听说决策延迟 decision latency（M5 Pro 48GB）**

| 场景组 | fc | 样本 | P50 | P95 | P99 | 起止点 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fc 全组 | on | 173 units | 422 ms | 500 ms | 568 ms | 客户端发送 unit → 听说决策 | aggregates.csv `fc` | 2027-01-02 | 社区实测 |
| plain 对照组 | off | 142 units | 419 ms | 492 ms | 508 ms | 同上 | aggregates.csv `plain` | 2027-01-02 | 社区实测 |
| audio-only fc | on | 68 units | 138 ms | 220 ms | 502 ms | 同上 | aggregates.csv `audio_fc` | 2027-01-02 | 社区实测 |
| 配对同媒体 | on | 142 units | 397 ms | 491 ms | 511 ms | 同上 | aggregates.csv `paired_fc` | 2027-01-02 | 社区实测 |
| 配对同媒体 | off | 142 units | 419 ms | 492 ms | 508 ms | 同上 | aggregates.csv `paired_plain` | 2027-01-02 | 社区实测 |

> 决策延迟在 fc 开/关之间基本持平（配对 P95：491 vs 492 ms），工具开销体现在提交阶段而非决策阶段。**该 P95 ≈0.49 s 与官方 M4 iPad 的 0.88 s 不可比**：设备不同（M5 Pro 48GB vs M4 iPad）、LES 状态不同（off vs on）、官方未公布 M4 iPad 的 P50/样本数。

**D. 首音延迟 first audio latency（M5 Pro 48GB，注意三种口径）**

| 口径 | fc | 样本 | P50 | P95 | 起止点 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| first_audio（发声帧提交 → 首包 PCM） | on | 18 个发声段 | **670 ms** | **909 ms** | 发声帧提交输入 → 客户端收到首包 PCM | benchmarks/README；aggregates.csv `fc` first_audio_p50/p95=670.26/909.38 | 2027-01-02 | 社区实测 |
| first_audio（同口径） | off | 同组配对 | 1310 ms | 1617 ms | 同上 | aggregates.csv `paired_plain`=1309.94/1617.06 | 2027-01-02 | 社区实测 |
| utterance_to_pcm（用户首句说完 → 首包 PCM） | on | 18 段 | **1.34 s** | **1.99 s** | 用户首句结束 → 首包 PCM | benchmarks/README | 2027-01-02 | 社区实测 |
| utterance_to_pcm | off | 142 units | **2.12 s** | 2.67 s | 同上 | aggregates.csv `paired_plain` utterance_to_pcm_p50=2116.49 | 2027-01-02 | 社区实测 |
| all_duplex first_audio（混合 17 场） | 混合 | 315 units | 746 ms | 1602 ms | 发声帧提交 → 首包 PCM | aggregates.csv `all_duplex` | 2027-01-02 | 社区实测 |

> 注意：off 组 first_audio 反而更高——README 解释是回复内容影响（模型有时先说过渡语）且 PCM 包可能含前导静音；两种首音口径（发声帧起 vs 用户说完起）相差约 0.7–1.3 s，**引用时必须带口径**。

**E. 实时率 RTF / 资源占用（M5 Pro 48GB）**

| 场景组 | fc | 样本 | 指标 | 原始数值 | 口径 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fc 全组 | on | 18 场次音频 | TTS RTF | **0.804** | TTS 处理耗时/生成音频时长 | benchmarks/README | 2027-01-02 | 社区实测 |
| fc 全组 | on | 173 units | 端到端 RTF | **0.917** | 整帧处理耗时/1 s | 同上 | 2027-01-02 | 社区实测 |
| plain 对照组 | off | 142 units | TTS RTF | 1.028 | 同上 | benchmarks/README 工具开关表 | 2027-01-02 | 社区实测 |
| plain 对照组 | off | 142 units | 端到端 RTF | 1.124 | 同上 | aggregates.csv `plain` e2e_rtf | 2027-01-02 | 社区实测 |
| all_duplex | 混合 | 315 units | 端到端 RTF | 0.993 | 同上 | aggregates.csv `all_duplex` | 2027-01-02 | 社区实测 |
| all_duplex | 混合 | 315 units | 引擎进程 RSS 峰值 | **24.72 GiB**（fc 组 24.57 GiB） | 进程采样（系统与其他应用另计） | models/…/README.md；aggregates.csv | 2027-01-02 | 社区实测 |
| fc 全组 | on | 173 units | GPU 利用率 均值/峰值 | 43.5% / 100% | 按采样加权 | benchmarks/README | 2027-01-02 | 社区实测 |
| fc 全组 | on | 9 场 | 估算卡顿占比（初始缓冲 0 / 80 ms） | 0.042% / 0% | 按 PCM 到达时间模拟（未测真实扬声器） | benchmarks/README | 2027-01-02 | 社区实测 |

**F. 内存压力复测（独立构建，未计入主表）**：首次启动触发系统内存警告、swap +3.36 GiB 保护终止加载；重试后 `math-fc` 提交 P95 **1477 ms**（同题主表 681 ms）——证明**内存压力会显著恶化 fc 提交延迟**，来源 `benchmarks/README.md` + `smoke-pressure.csv`，2027-01-02，`社区实测`。

**G. 工具调用正确性**：5 次预期调用全部命中 + 1 次额外计算器调用（严格规则判失败，实际正确），6 次执行全部成功；fc recall 1.0 / precision 0.83（aggregates.csv `fc` 行）。`社区实测`。

---

## 5. 二手报道（未拿到一手原始数据）

| 内容 | 转述来源 | 原始出处 | 抓取 | 标签 |
| --- | --- | --- | --- | --- |
| @anion_ex 的 M5 Pro 48GB 帖："本地实测 MiniCPM-o 5.5 原生工具调用+全双工实时音视频，能跟上实时输入"（大意转述） | WebSearch 结果摘要（2027-01-02） | https://x.com/anion_ex/status/2137968425876214057 （**无法抓取**：连接超时/DNS 污染） | 2027-01-02 | **二手报道**（但作者本人 GitHub 仓库已公开同口径一手数据，见 §4，应优先引用仓库） |
| Reddit r/LLMLocal《MiniCPM-o 5.5 GGUFs are out》：Q4_K_M ~21.2 GB、 duplex 走 llama.cpp-omni，无基准数字 | WebSearch 结果摘要 | https://www.reddit.com/r/LLMLocal/comments/1ywp3ud/ （本机未直接抓取） | 2027-01-02 | 二手报道（仅文件大小，与官方发布一致） |
| blueleap.pro：LES 2.0 端侧 7.58 GiB、-82%（转述官方数字） | WebSearch 结果摘要 | https://www.blueleap.pro/news/minicpm-o55 | 2027-01-02 | 二手报道（数字与官方一致，无新增） |
| feinterview.poetries.top 文章标题《…能边调工具但"跑不动"32GB Mac》（指 BF16 全量内存超 32GB Mac，与官方"Q4_K_M ~20GB 建议 ≥32GB"不矛盾） | WebSearch 结果摘要 | https://feinterview.poetries.top/ai-monitor/news/minicpm-o-5-5-weights-are-open-it-talks-while-it-calls-tools-but-not-on-a-32-gb-mac | 2027-01-02 | 二手报道 |

## 6. 理论估计（非实测，禁止当作基线）

| 内容 | 数值 | 来源 | 抓取 | 标签 |
| --- | --- | --- | --- | --- |
| apxml.com 硬件适配页（MiniCPM-o 5.5）：INT4、8K ctx、1 user 的内存估算 6.85 GB（权重 3.73 + KV 0.63 + runtime 2.50）；"Apple M4 24GB / llama.cpp / 18.0 GB" 为内存放得下判断；页面自述 "No evaluation benchmarks for MiniCPM-o 5.5 available"，**无任何 tok/s 实测** | 估算 | https://apxml.com/models/minicpm-o-5-5 （WebFetch 直接抓取） | 2027-01-02 | **理论估计** |
| llmcheck.net：称 M5 Pro (24 GB) 档 "≈59 tok/s"、"32 GB 起 Mac 可跑" | 估算 | https://llmcheck.net/can-i-run/minicpm-o-55 （**未能直接抓取**，数字来自 WebSearch 摘要转述） | 2027-01-02 | **理论估计**（且为转述，偏 `未核实`） |

## 7. 未核实 / 无法获取清单

| 项目 | 状态 |
| --- | --- |
| https://x.com/anion_ex/status/2137968425876214057 | **无法抓取**（WebFetch 连接超时；DNS 污染）。其内容以作者 GitHub 仓库（Anionex/mac-inference-recipes，§4）为一手替代 |
| https://afengblog.com/blog/minicpm-o-5-5-open-source-weights-les-2 | **未能获取：HTTP 404**（WebFetch 与 curl 均返回"页面不存在 · AFeng Blog"）。文章可能已迁移/删除； LES 2.0 的社区解读改以官方 `docs/les/` 文档为准 |
| 官方 Q8_0 ≈36.9 GB / BF16 ≈69.4 GB 文件大小、bartowski 镜像存在 | **未核实**（仅 WebSearch 摘要，未逐文件核对；Q4_K_M = 21,166,323,776 B 已由 Anionex `weights.json` 的一手 SHA-256 清单确证 ≈19.7 GiB/21.2 GB） |
| 官方 "M5 32GB" 数字背后的 LES 开关状态、视觉分辨率、样本数 | **未披露**（SKILL 未写明这几项；不得脑补） |

---

## 8. 缺口（公开数据中不存在的可比数字 → 须后续在真 Mac 上自测）

1. **MiniCPM-o 5.5 的 decode tokens/s**：M5 32GB、M5 Pro 24GB、M5 Max、M4/M4 Pro/M4 Max Mac 上**全部缺失**（官方 SKILL 只给 0.8/1.25 s/s 的实时率表述；Anionex 只测了 M5 Pro 48GB）。
2. **Mac 上 LES ON 的 o 5.5 实测**：Anionex 明确 "未启用 LES"（用原包 Q4_K_M）；官方 SKILL 给了 LCO 文件+`--moe-slot-bank 256 --moe-decode-window 48` 的启动方式但**没给任何 Mac 上 LES on/off 对照数字**（LES on 数字只有 M4 iPad 的 0.88 s P95 与 V4.7 的 iPhone/iPad tok/s）。
3. **fc on 的 M5 32GB 分位数延迟**：官方只有会话级 1.25 s/s 结论，无 P50/P95；Anionex 有 P50/P95 但在 48GB Pro + 补丁引擎上。32GB 机器上 fc 是否必卡顿、卡多少，无公开分位数。
4. **M4 iPad（o 5.5）的**：decode tokens/s、P50 decision、unit commit、首音延迟、样本数、fc on/off 对照——官方只公布了内存 7.58 GiB 与 P95 0.88 s 两个点。
5. **M5 Max / Mac Studio / M2–M4 系列**：o 5.5 全双工（决策/提交/首音/RTF）数字为零。
6. **CoreML/ANE vs Metal vision 在 Mac 上的量化对照**：官方仅一句 "CoreML/ANE measured slower on this machine and ANE compilation fails"（M5 32GB），无表格。
7. **LES 2.0 技术报告**：官方标注 "Coming soon"，截至 2027-01-02 未发布；afengblog 解读文章 404。LES 2.0 在 Mac 上的收益曲线缺失。
8. **首音延迟的官方绝对值口径**：官方只给优化增量（2.1 s→0.9 s），起点定义与 Anionex 两种口径均不同；跨文档比较需自测统一口径。
9. **Windows 侧（Ryzen AI Max+ 395）与上述任何一行的同口径对照**：尚未生成（M02 的 Windows 测量任务），对照时必须按 §1 口径逐一对齐（尤其 fc 状态、LES 状态、视觉切片数、音频块长、TTS 步数）。

---

## 9. Mac 侧运行配置建议（供未来真机 Mac benchmark runner 使用）

以下全部来自官方文档（含 commit），可直接照抄执行：

1. **仓库与版本**
   - 引擎：`OpenBMB/llama.cpp-omni`。抓取时 HEAD=`2a346dfb`（2026-12-31）；CPM-o-Desktop 官方锁定的引擎 commit 为 **`151327f1755f0f63c5dd5e3b7ad1245d160ae09f`**（`docs/local-o55.md` @ `9a547d9a`）。Anionex 实测用 `7908efa4` + 补丁（复现其数字需要同一补丁）。
   - 构建：`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`（产物 `build/bin/llama-omni-server`）；macOS Metal 默认开启。
   - 前端/网关：`OpenBMB/MiniCPM-o-Demo` `o5.5` 分支（官方 SKILL 引 `37bbb9c`（MiniCPM-o 侧）或 `696cd1f+`（llama.cpp-omni 侧 `docs/SKILL.md`），含 `--disable-fc` 与轻量 `cpp/` 桥）。
2. **权重**：`openbmb/MiniCPM-o-5_5-gguf`（HF rev `2810853e` / ModelScope `71d56726`）。Q4_K_M 主文件 21,166,323,776 B（SHA-256 `20988ab7…`，Anionex `weights.json`）；目录布局必须含 `audio/ vision/ tts/ tts/*projector-F16 token2wav-gguf/`，**`token2wav-gguf/` 目录名固定**，`prompt_cache.gguf` 必须 5-step DiT 版（10 步缓存报 `incompatible prompt cache for 5 DiT steps`）。**LES 必须用 LCO 重打包文件** `LCO-MiniCPM-o-5_5-Q4_K_M.gguf`（普通 Q4 无 `les.moe.layout` 元数据）。
3. **启动命令（官方 SKILL，M5 32GB）**（`docs/SKILL.md` §4 @ `2a346dfb`）：
   ```bash
   ./build/bin/llama-omni-server \
     -m <work>/models/MiniCPM-o-5_5-Q4_K_M.gguf \
     -ngl 99 -c 16384 -b 2048 -ub 512 -t 4 --seed 123 \
     --host 127.0.0.1 --port 19095
   # LES on（官方 README "MiniCPM-o 5.5 server on Apple Silicon"）：
   #   -m .../LCO-MiniCPM-o-5_5-Q4_K_M.gguf --moe-slot-bank 256 --moe-decode-window 48
   ```
   必设环境变量：`OMNI_TTS_RETRY_FIRST=1`（首音 2.1→0.9 s）、`LLAMA_MOE_KEEP_DECODE=1`（专家缓存命中 77%→93%）、`LLAMA_MOE_LOOKAHEAD_PREFETCH=1`、`LLAMA_MOE_LOOKAHEAD_PREFETCH_DEPTH=8`、`LLAMA_MOE_IO_THREADS=8`、`LLAMA_MOE_F_NOCACHE=0`、`OMNI_O5_WINDOW_MODE=capacity`（或 `kv_surgery` + `OMNI_O5_CONTEXT_MAX_TOKENS/LOW_TOKENS`）、`OMNI_O5_EAGER_PCM=1`、`OMNI_O5_AUDIO_GRACE_MS=120`、`OMNI_O5_REQUIRE_PROMPT_CACHE=1`、**`OMNI_VOC_DEVICE=gpu:0`**（vocoder 留在 GPU，否则 t2w 慢 5–7 倍）。
   启动后必须 `POST /v1/stream/omni_init`（`{"media_type":2,"duplex_mode":true,"use_tts":true,"fc_mode":false,"vision_backend":"metal",…}`）才会创建推理上下文。
4. **LES 开关**：LES 2.0 preset 用 `--les2-profile minicpm-o/5.5/d-k4`（默认）/ `--les2-profile off` 或环境变量 `LLAMA_LES2_PROFILE`；LES 1.0 流式三开关 `--moe-slot-bank / --moe-decode-window / --moe-prefill-resident`；DSpark 用 `-md <draft> --spec-type draft-dspark`（`docs/les/les2-config.md` @ `e4488f30`、README @ `13e30de0`）。
5. **fc（工具调用）开关**：引擎侧 `omni_init` 的 `"fc_mode": true/false`（WS 侧 `session.init` 的 `payload.fc_duplex`）；前端侧 `./start.sh local 9529 ws://127.0.0.1:8066/v1/realtime [--disable-fc]`。官方结论：M5 32GB 必须 `--disable-fc`（fc 1.25 s/s 超预算 25% 会卡顿）；注册网关时 `model_id` 必须为 `MiniCPM-o-5.5`，fc 机器在 capabilities 里加 `omni_fc`。
6. **macOS 稳定性**（`docs/SKILL.md` §4 "macOS Process Priority & Jitter Optimization"）：zsh 下 `setopt NO_BG_NICE` 或用 `launchd`（`ProcessType=Interactive`、`LowPriorityIO=false`）避免 `NI=+5` 降级；把工作目录加入 Spotlight 排除列表（`.metadata_never_index`）；验证 `ps -o pid,ni,pri` 保持 `NI<=0`。
7. **一键部署（非 CLI 路线）**：CPM-o-Desktop Settings → Models → Local MiniCPM-o 5.5 · Q4_K_M（推荐 32 GB 统一内存，下载约 23 GiB、转换留 50 GiB；引擎/网关由其托管，`local-o55.md` @ `9a547d9a`）。注意其说明 "Tool calling can run slower than real time"。
8. **复测基准建议**：直接复用 Anionex 的开源基准套件（`models/minicpm-o-5.5/benchmarks/`：`benchmark.sh --suite smoke|all`、22 用例、`verify.py` 原始数据复算、`aggregates.csv` 87 列口径），或至少采用其口径定义（§1）以便与 M5 Pro 48GB 数字同表对比。跑分前核对 `results/*/reference-hashes.json` 与 `request-hashes.json`。

---

## 10. 一页结论（最可信的对照点）

- **官方（M5 32GB，Q4_K_M，Metal）**：普通 duplex ≈0.8 s 计算/1 s 输入（流畅）；fc ≈1.25 s/1 s（超预算 25%，卡顿）；`OMNI_TTS_RETRY_FIRST=1` 首音 2.1→0.9 s。——`官方实测`，无分位数。
- **官方（iPad Pro 11" M4，o 5.5，LES 2.0）**：内存 42.4→7.58 GiB（-82%），P95 frame-level decision 2.28→0.88 s。——`官方实测`，无 tok/s。
- **社区（MacBook Pro M5 Pro 48GB，Q4_K_M，LES off，Metal，补丁引擎 @7908efa4）**：decode 中位 66.22 tok/s（fc 组）；fc 整帧提交 P50/P95 = 468/759 ms（最大 956 ms）；决策 P50/P95 = 422/500 ms；发声帧→首包 PCM P50/P95 = 670/909 ms；用户说完→首包 PCM P50 = 1.34 s；TTS RTF 0.80，端到端 RTF 0.92（fc）/1.12（off）；RSS 峰值 24.7 GiB。——`社区实测`（一手 CSV 可复核）。
- 验证状态：任务简报给出的三个"已知参考数"（官方 0.8/1.25 s/s、M4 iPad P95 0.88 s、社区 66.2 tok/s + 468/759 ms）**全部在原始来源中得到印证**，来源分别为 MiniCPM-o `SKILL_en.md` @ `2d2fbc02`、`minicpm_o5dot5_en.md` @ `e4119d5f`（及 HF 卡）、Anionex `aggregates.csv`（fc 组 66.2218 / 468.388 / 759.346）。
