# M02 路线 N01 调研：复用 AMD FastFlowLM 的 MiniCPM-V 4.7 vision tower NPU 实现

- 日期：2027-01-02（网络抓取日）
- 目标：评估把 MiniCPM-o 5.5 的 VPM（vision tower，`minicpmv4_7_vision` 家族）放到 Ryzen AI Max+ 395 的 XDNA 2 NPU 上，做法是复用 FastFlowLM（下称 FLM）`minicpm_v_4_7_moe_npu` 引擎里现成的 NPU vision tower。
- 结论先行：**架构与权重完全同族，代码层无 LLM 状态依赖，且仓库内已自带"只编译 tower"的验证驱动，抽出成独立常驻进程（像素进、2048 维 embedding 出）在工程上可行**。主要工作量在：权重格式转换（GGUF F16 → BF16 safetensors + 命名/结构重排）、取得/复建 3 个 vision xclbin、拉起 FLM 的 NPU host 基础设施（npu_utils / buffer / xclbin manager）。

## 0. 来源与版本

- 仓库 `https://github.com/ROCm/FastFlowLM`，任务指定 pin：`6dd0cbc5097ac140b3e467e5da172edd622327a5`。
- 任务书给的路径 `flm-dev-kit/FLM_DLL/detail/minicpm_v_4_7_moe_npu/` 下并没有直接的 `vision_tower.cpp` 等 —— vision 源码实际在 `detail/minicpm_v_4_7_moe_npu/image/`（host 侧）与 `image/npu/`（NPU 侧）。同构副本还有 `minicpm_v_4_7_npu/image/`（1B）、`minicpm_v_4_7_bf16_npu/image/`、`minicpm_ocr_npu/image/`，说明这套 tower 已经在 FLM 内部被多个引擎复用。
- 当前默认分支 `main` 的 HEAD：`8c1e1500c4eaf0fe9ac69f151c88739cb2064fd5`（2027-01-01 提交）。与 pin 相比只有 1 个 commit、7 个文件（server/docs/test 侧），**`flm-dev-kit/` 下无任何改动，vision 相关文件自 pin 以来未变**。
- 所有引用源码已存本地 `<工作树>\.local\tmp\research-fflm\`（`moe_*` 前缀）。
- 未能获取：huggingface.co 的 `resolve` 直链在本机网络下超时（DNS 污染），两个 config.json 与 HF model card 改经 web reader 抓取成功；Ryzen AI Software 1.8.0 文档首页抓取成功。

## 1. Vision config 对比表（已核实，非假设）

来源：`openbmb/MiniCPM-V-4.7-35B-A3B/resolve/main/config.json`（transformers 5.18.0，arch `MiniCPMV4_7ForConditionalGeneration`）与 `openbmb/MiniCPM-o-5_5/resolve/main/config.json`（transformers 5.27.0，arch `MiniCPMO`）。任务书预期值全部得到验证。

| 字段 | MiniCPM-V-4.7-35B-A3B | MiniCPM-o-5_5 | 是否一致 |
|---|---|---|---|
| `vision_config.model_type` | `minicpmv4_7_vision` | `minicpmv4_7_vision` | 一致（同族） |
| vision layers（`num_hidden_layers`） | 27 | 27 | 一致 |
| vision hidden size | 1152 | 1152 | 一致 |
| attention heads | 16（head_dim 隐含 1152/16=72） | 16 | 一致 |
| `patch_size` | 14 | 14 | 一致 |
| `intermediate_size`（MLP 宽） | 4304 | 4304 | 一致 |
| `hidden_act` | `gelu_pytorch_tanh` | `gelu_pytorch_tanh` | 一致 |
| `layer_norm_eps` | 1e-06 | 1e-06 | 一致 |
| `image_size`（vision_config 内） | 980 | 980 | 一致 |
| `num_channels` | 3 | 3 | 一致 |
| `insert_layer`（vit_merger 插入层） | `insert_layer_id: 6`（顶层） | `insert_layer_id: 6`（顶层 + vision_config 内各一份） | 一致 |
| downsample | `downsample_mode: "16x"`（顶层） | `downsample_mode: "16x"` | 一致 |
| window kernel | 未显式给出（模型默认 2x2） | `window_kernel_size: [2, 2]` | 值一致（O5 显式写出） |
| LLM hidden size（=vision projector 输出） | `text_config.hidden_size: 2048` | `hidden_size: 2048` | 一致 |
| `num_position_embeddings` | 两侧 HF config 均未写；checkpoint 字面量 4900（70x70 表，FLM 以权重为准） | 同左 | 一致 |
| mrope | `mrope_mode: "canvas"`，`rope_parameters.mrope_section [11,11,10]` | 同左 | 一致 |
| 切片 | FLM 打包 config：`MINICPM_V_IMAGE_SIZE 980`、`MINICPM_V_MAX_SLICE_NUMS 9`、`MINICPM_V_DOWNSAMPLE_FACTOR 16` | O5 顶层 `slice_config: {patch_size 14, max_slice_nums 9, scale_resolution 448}` | 语义一致（1 整图 + 最多 9 切片） |
| LLM vocab | 248144 | 248168（多 24 个 audio token） | **不同（仅 LLM/tokenizer 层，不影响 vision tower）** |
| O5 独有字段 | — | `query_num: 64`（旧 resampler 遗留，O5 tower 路径不用）、`init_audio/init_tts`、`audio_config`（whisper-medium 24 层，d_model 1024）、`tts_config`（llm_hidden_size 2048）、`duplex_slot_protocol: true`、`batch_vision_input: true`、`vision_batch_size: 16` | O5 多出音频/TTS/双工字段；vision 字段零差异 |

**"FLM 默认输出维度是遗留 1024" 的核实**：属实，且要精确表述 —— `image/vision_model_def.hpp:129`

```cpp
out_hidden_size = u("MINICPM_V_VISION_OUT_HIDDEN_SIZE", "out_hidden_size", 1024);
```

第三参 1024 是三级 fallback（ENGINE 键 → HF 键 → 字面量）的最后一级，`:82` 的注释直言 `/// 1024, the language model's D`（那是 Qwen3.8-27B 旧主的 LLM 维度，tower 代码从 Qwen3.8 移植）。FLM 自己发布的 V4.7-MoE 打包 config 明确写了 `"MINICPM_V_VISION_OUT_HIDDEN_SIZE": 2048`（`model_config.template.json:115`），且模型层有硬校验：`vision_desc.out_hidden_size != desc.D` 即 throw（`minicpm_v_4_7_moe_npu.cpp:394-398`）。**对我们抽 tower 的含义**：自带 config 时必须显式给 2048，否则 projector `fc2` 会按 N=1024 绑定（design B 的 tile_N=1024 恰好能吃下这个 N），tower 会"正常跑完"但输出 1024 维——错维度且不报错。

## 2. FastFlowLM vision tower 架构

### 2.1 权重加载（`image/vision_weights.hpp`）

- 权重文件是 config 里 `vision_model_weight` 指向的 `vision_weight.q4nx`——**名字带 q4nx，实际是普通 safetensors，全部张量 BF16**（文件头注释 ：7-9；`ref::safetensors` mmap 打开 ：64）。VLM 部分 1.1 GB。
- 矩阵权重不做反量化，直接保存指向 mmap 的 `const uint16_t*`（`linear{w,b}`，:36-39）；LayerNorm 的 gain/bias 因为 host 逐元素读，物化成 fp32（:11-12）。
- 每个张量都断言 dtype=="BF16"，不是就 throw（:129-136）；形状逐个校验（:156-196），4-D `patch_embed.proj.weight [1152,3,14,14]`（Conv2d 无时间轴，区别于 Qwen3.8 的 5-D）。
- 张量命名（HF/transformers 原名，:66-98）：
  - `model.visual.patch_embed.proj.{weight,bias}`、`model.visual.pos_embed.weight`（[4900,1152]）
  - `model.visual.blocks.{0..26}.norm1/norm2.{weight,bias}`、`attn.qkv`（融合 [3456,1152]）、`attn.proj`、`mlp.linear_fc1`（[4608,1152]，config 写 4304，tensor 以 4608 出货——零填充到 mm 的 k tile 384；`adopt_tensor_widths` 以 tensor 为准 ：155-164）、`mlp.linear_fc2`
  - `model.visual.vit_merger.{norm1,attn.qkv,attn.proj,pre_norm,mlp.linear_fc1,mlp.linear_fc2}`（fc1 [17280,4608]，config 17216）
  - `model.visual.merger.{norm,pre_norm,linear_fc1,linear_fc2}`（projector：`merger.norm` 即 tower 的 post_layernorm；fc1 [4608,4608]；fc2 [2048,4608]）
- 转换方式（引擎 README）：`FLM_Q4NX_Converter -i mmproj-model-f16.gguf -o OUT -f minicpm-v-35b-a3b -t vision`——**从 llama.cpp 的 mmproj GGUF 转出**，说明"GGUF → FLM vision 权重"这条路官方已经走过一遍（用的就是 V4.7 的 mmproj）。

### 2.2 host 如何调 NPU

- 不是 ONNX Runtime / VitisAI EP。直接走 XRT：链接 **`xrt_coreutil`**（import lib 由 NPU 驱动自带的 `xrt_coreutil.dll` 用 `lib.exe /def` 生成，`setup_windows_deps.ps1:142-157`）+ 仓库自带的 **`aiebu_static.lib`**（CMakeLists :50-53）；另有 `FLM_USE_HRX` 分支改链 amdxdna（HRX）runtime（:41-48）。
- xclbin 选择：模型启动时把 `<exec_path>/xclbins/<model_name>/` 下的 `vision_attn.xclbin`、`vision_mm_a.xclbin`、`vision_mm_b.xclbin` 注册进 `npu_xclbin_manager`（`minicpm_v_4_7_moe_npu.cpp:400-426`）；缺任何一个直接 throw（:404-407）。这三个 bitstream 就是 Qwen3.8-27B 的 vision 内核，**原封未改地复用**（image/README.md:12-17："its two bitstreams serve this one unchanged"）。仓库树里同时 vendored 了 `src/xclbins/MiniCPM-V-4.7-35B-A3B-NPU2/{vision_attn,vision_mm_a,vision_mm_b}.xclbin`；目录树内所有 xclbin 目录都带 `-NPU2` 后缀，未发现 NPU1 命名（FLM 只面向 XDNA 2：Ryzen AI 300 系及更新）。
- NPU1 vs NPU2：FLM 无 NPU1 路径（README 自述"Dedicated to Ryzen AI...built for NPUs from the first line of code"，且 driver 要求 32.0.203.311+，root README:52）。Max+ 395 即 XDNA 2（NPU2），直接命中。
- host↔NPU 数据搬运（`image/npu/vision_bo.hpp`、`vision_mm_op.hpp`、`vision_attn_op.hpp`）：
  - 权重：`bind()` 时每个 op 一个 weight BO（bf16，`[N bias][N×K_dev 权重]`，K 不足 tile 补零），115 个矩阵共 1.1 GB 一次性上传，此后 `run()` 只流过 activations。
  - activations：每个 mm design 一个共享 grow-only x/y staging BO（720p 时 x、y 各约 66 MB）；只对本次用到的字节做 ranged sync（`XCL_BO_SYNC_BO_TO_DEVICE/FROM_DEVICE`；HRX 下无 ranged sync 才整块同步，`vision_bo.hpp:24-46`）。
  - attention：q/k/v/o 四个 bf16 BO，L 补到 512 行；输入从融合的 `[L][3D]` qkv 投影里按行 stride 直接读（`vision_attn_op.hpp:31-32`）。
  - 每次 dispatch 检查 `ert_cmd_state == ERT_CMD_STATE_COMPLETED`（`vision_mm_op.hpp:249-259`）。

### 2.3 BF16 matmul / attention 内核

- **不是 Peanne**（Peano 只是 AIE core 的 LLVM 编译器工具链，见 `FLM_Xclbin/*/makefiles/check_peano_stack.sh`）。内核 = **MLIR-AIE（aie "iron" Python API）铺阵列/互联 + 手写 AIE core C 内核**：`flm-dev-kit/FLM_Xclbin/Qwen3_8/vision_mm/`、`Qwen3_8/vision_attn/` 下 `iron/*.py`（如 `vision_attn/iron/attn_aie.py`、`attn_tile.py`）+ `kernel/attn.cc`/`kernel/common.h` + `makefiles/mlir_bitstream.mk`。
- host 侧的序列生成器是内核描述符的逐条复刻：`image/npu/vision_mm_sequence.cpp`（`gen_vision_mm_seq`，:20-166，源自 `FLM_Xclbin/Qwen3_8/vision_mm/host/seq_gen.hpp`）与 `image/npu/vision_attn_sequence.cpp`（`gen_vision_attn_seq`，:20-189）。
- 内核入口常量（`vision_mm_sequence.hpp:68-98`、`vision_attn_sequence.hpp:58-80`）：
  - `vision_mm`：4 CT 行 × 8 CT 列 = 32 核；design A `{m=64,k=384,n=48}`（tile_M 256 / tile_N 384，"everything but merger.fc2"），design B `{m=32,k=384,n=128}`（tile_M 128 / tile_N 1024，专为 projector fc2 的 N=2048 之外的 N=1024 情形——见 `vision_op_factory.hpp:53-62` 的注释）；`rtp_act` ∈ {0 none, 1 silu, 2 gelu_tanh}，**无 erf gelu**。
  - `vision_attn`：`compute_tiles[4][2]`（4 CU × 2 列），`LQ=64`、`ROWS_PER_ROUND=512`、`KV_CHUNK=512`、**`DH_BAKED=72`**（head_dim 烧死在内核里，configure() 校验，`vision_attn_op.hpp:82-96`）、`HEADS_PER_PASS=4`。
- 数值要点（`vision_mm_op.hpp` 文件头注释）：BFP16 预舍入（bfp16 pre-round）对两个操作数都做；K=588（3×14×14）不是 384 的倍数，两侧补零到 768 后做 matmul；tanh gelu 从设备端挪回 host（融合 device gelu 是最大误差源，block fc1 11x、vit_merger fc1 19x relL2），`FLM_MINICPM_V_VISION_DEVICE_GELU=1` 可切回；projector 的 erf gelu 本来就只能 host 做。

### 2.4 vision 序列编排（`vision_mm_sequence.cpp` / `vision_attn_sequence.cpp`）

- `vision_tower::encode(pixel_values, views, out)`（`vision_tower.cpp:239-319`）是全流程：
  1. patch matmul（K 588→768）+ 70×70 位置表 NaViT bucketize 查表加位置（`vision_glue.cpp:95-108`，bucket tie 精确复刻 torch fp32 `arange`，:56-78）；
  2. block 0..6 全量 token（视图块对角 attention，每个 view 只在自己内部 attend，`_block` :144-179）；
  3. block 6 后 `vit_merger`：LN → qkv → **2x2 window attention 在 host**（4x4 窗口，`window_attention` :145-186）→ proj → 2x2 regroup（+mean-of-4）→ LN(4608) → fc1(gelu tanh) → fc2 → +mean（`_vit_merger` :181-237）；此后 token 数 /4，block 7..26 跑 1/4 token；
  4. post_layernorm（`merger.norm`）→ 2x2 regroup → LN(4608) → fc1（**erf gelu host epilogue**）→ fc2 → 输出 `[rows, out_hidden_size=2048]`。
- mm 序列按 M 分轮循环，RTP 写 trip counts 到 32 核，BD ping-pong 两 bank；attn 序列按"视图段"（n_seg）批处理同长度视图，一轮 512 行、每轮重读全量 K/V（`vision_attn_sequence.cpp:136-147` 注释明确 DDR 流量是主要成本）。
- prepare 阶段对全部 115 个 mm op 并行做 ELF/序列构建（`vision_tower.cpp:108-142`，OpenMP parallel for），warm 后逐图不再重建。

### 2.5 已验证精度与成本（官方 `image/README.md`）

| 后端 | `image_embeds` cos | relL2 |
|---|---|---|
| host fp32 | 1.0000000（50 个 stage 全对） | 0 |
| host bf16 | 0.9998254 | 0.01869 |
| 阵列（mm=npu attn=npu） | 0.9968140 | 0.07981 |

720p（7 views、7104 patches、444 行输出）warm encode ≈ **1100–1130 ms**：device vision_mm 576 ms（~3.4 TFLOP / ~5.9 TFLOPS）+ vision_attn 328 ms + host ~200 ms。塔是 array-bound；512 行粒度在 post-merge 小视图上浪费 ~4x 是内核属性。

## 3. vision tower 能否独立调用？——能，且仓库自带证据

- **公共入口**：`mcvm::image_module` 接口（`image/image_module.hpp:28-51`：`encode(pixel_values, views, out)` / `tokens_for(view_grid)` / `set_tap()` / `backend()`）；实现类 `mcvm::vision_tower`（ctor `vision_tower.cpp:24`，`encode` :239）。输入就是**原始 patch 像素**：`pixel_values` fp32 `[Σ h*w][588]`（每行一个 patch，(c,kh,kw) 展平）+ 每个 view 的 `view_grid{h,w}`（patch 网格，须为 4 的倍数）；输出 fp32 `[Σ tokens][2048]`。**没有图像解码/预处理耦合**——预处理在 engine 上层完成。
- **对 FLM_DLL 其余部分的依赖**：`npu_utils`（`npu_app_manager`/`npu_app`/`buffer`/xclbin 注册）、`vision_common.hpp`（bf16 常量、safetensors mmap、SIMD f32↔bf16）、OpenMP、以及 3 个 xclbin 文件。**不依赖任何 LLM 模型状态**：唯一的 LLM 耦合是模型层那一句 `out_hidden_size == desc.D` 校验与把输出行拼回 prompt（都在 `_load_vision`/`_encode_images`，tower 本身拿不到也用不到 LLM）。`desc.build()` 只读 config JSON，可换成简单结构体。
- **独立编译的现成证据**：`image/README.md:74-86` 给了一条 `g++` 命令，只链 `tools/verify_minicpm_v_moe_vision.cpp + image/vision_tower.cpp + vision_ops.cpp + vision_glue.cpp + mrope.cpp + image/npu/*_sequence.cpp`，链接 `-lxrt_coreutil -laiebu`，即得 `--backend cpu/npu` 三档可跑的 tower 单体验证器（"a half-configured factory exists for the verify driver"，`vision_op_factory.hpp:13-14`）。
- **结论**：抽成"常驻进程，像素（或预处理后的 patch strip）进、2048 维 embedding 出"**可行**。工程量集中在：(1) 把 `image/`+`image/npu/`+`npu_utils` 移植成独立 DLL/EXE（MSVC，AVX-512、OpenMP、C++20）；(2) 准备 3 个 NPU2 vision xclbin（仓库 vendored 或 FLM 发行包里取，MIT 允许）；(3) 生成 BF16 safetensors 权重文件；(4) 机器装好 ≥32.0.203.311 的 NPU 驱动。

## 4. Windows 构建可行性

- 工具链（`flm-dev-kit/FLM_DLL/README.md` + `CMakeLists.txt` + `setup_windows_deps.ps1`）：
  - Visual Studio C++ 工具（x64；CI 用 windows-2025-vs2026）、CMake ≥3.22、C++20、`/arch:AVX512 /O2 /fp:fast`、OpenMP、MSVC /MT（XRT 构建静态 CRT）。
  - 一次性 `setup_windows_deps.ps1`：Boost 1.88.0 headers（XRT 头文件在 MSVC 下需要 `boost/any.hpp`）、XRT headers（pinned commit `77c7088d804602a53c3eb489b9cb37b709bcd751`，只取 `core/include`）、`xrt_coreutil.lib`（从驱动 DLL 生成 import lib）。默认布局 `C:\dev`。
  - 运行时：NPU 驱动 ≥ 32.0.203.311（root README:52）。**与 Ryzen AI Software（VitisAI EP/OGA）无关**——ryzenai.docs.amd.com 1.8.0 文档全程未提 FastFlowLM，两者只是共用同一 NPU 驱动。FLM 不装 XRT 全家桶，也不用 ONNX Runtime。
- 预编译产物：有。发行页每版出 `flm-setup.msi` 与 `fastflowlm_<ver>_windows_amd64.zip`（最新 v1.0.18）；runtime 仅 17 MB，模型内核（xclbins）在 `flm pull` 时按需从 HuggingFace 拉。
- 从源码构建单引擎：`build.ps1`（全部）或对 `detail/minicpm_v_4_7_moe_npu` 单独 cmake；vision tower 不需要 `q4nx/gemm/mha/dequant/lm_head` 这几个优先 .lib（那些是语言模型侧的；CMake 缺了也只 WARNING）。
- **License**：仓库根没有单独 LICENSE 文件（GitHub license API 404），许可证声明在 `THIRD_PARTY_NOTICES.txt`：
  - `flm`（含 **NPU kernel 二进制 .xclbin** 与预编译引擎库）= **MIT**（Copyright (c) 2026 AMD），:3-27；
  - `flm-dev-kit/`（NPU 引擎源码、内核设计、Q4NX converter）= **MIT**；带自身 SPDX 的文件保留原许可证，其中 **mlir-aie 派生文件是 Apache-2.0 WITH LLVM-exception**（:28-33）。
  - 结论：复用 tower 源码与 xclbin overlay 均可，需保留 MIT 声明；若重建 xclbin 则注意 iron/mlir-aie 部分的 Apache-2.0 WITH LLVM-exception。模型权重本身是上游 Apache-2.0（HF model card 明示）。

## 5. 官方 benchmark（`docs/docs/benchmarks/minicpm-v-4.7_results.md` @ pin）

硬件：**Ryzen AI MAX+ PRO 395（128 GB），FLM v1.0.12**（35B-A3B 行），XDNA2，默认 Performance 电源模式。输入图 "Describe this image."：

| 指标 | 数值 |
|---|---|
| 35B-A3B decode | 16.2 (1k) → 15.2 (4k) → 10.9 (32k) tok/s |
| 35B-A3B prefill | 148 (1k) → 288 (8k) → 269 (32k) tok/s |
| 35B-A3B 图像 TTFT | **7.8 s @720p、9.1 s @1080p、8.8 s @2K、8.4 s @4K**（1080p 起持平：图最多切 9 tiles） |
| （对照）1B 图像 TTFT | 0.71–1.4 s |
| DocVQA 50 题 ANLS | FLM NPU 97.50 / llama.cpp Q4_K_M 97.42 / BF16 97.42 |

**可比性警示**：这些是 MiniCPM-V 4.7 的纯文本输出链路（无 audio/TTS/双工）TTFT，含 21 GB Q4 MoE 语言模型的 prefill；vision encode 本身只有 ~1.1 s（720p，见 §2.5）。它们**不能**直接与我们的 duplex 指标（实时音频轮次、帧级延迟）对比——只可作为"vision tower 在 NPU 上的单帧成本"参考（O5 448 tile 是 32×32=1024 patches → 64 输出行，单 tile 成本远低于 720p 的 444 行）。

## 6. 权重名映射：本地 O5 GGUF ↔ FLM vision 权重

本地只读 clone `<工作树>\.local\engine`（HEAD `de250a9`，任务书称 de250a94，一致）。O5 加载器在 `tools/omni/vision.cpp`（模型类型 `MiniCPM_o_5`，vision.cpp:4585-4605 分支），张量名宏在 `tools/mtmd/clip-impl.h:81-145`。

| 本地 O5 GGUF（TN_* 展开） | FLM `vision_weight.q4nx`（safetensors BF16） | 备注 |
|---|---|---|
| `v.patch_embd.weight` [1152,3,14,14] / `.bias` | `model.visual.patch_embed.proj.weight/bias` | 同形 4-D |
| `v.position_embd.weight` [4900,1152] | `model.visual.pos_embed.weight` | 同为 70×70 bucket 表 |
| `v.blk.{N}.ln1/ln2.{weight,bias}` | `model.visual.blocks.{N}.norm1/norm2.{weight,bias}` | 改名 |
| `v.blk.{N}.attn_q/attn_k/attn_v.{weight,bias}`（三个独立张量） | `model.visual.blocks.{N}.attn.qkv.{weight,bias}`（**融合 [3456,1152]**） | **需拼接**（FLM 行序 [q\|k\|v]，每段 head-major） |
| `v.blk.{N}.attn_out.{weight,bias}` | `model.visual.blocks.{N}.attn.proj.{weight,bias}` | 改名 |
| `v.blk.{N}.ffn_up / ffn_down`（**GGUF 里 up/down 可能互换存**，vision.cpp:2345-2359 按输入宽度判别） | `model.visual.blocks.{N}.mlp.linear_fc1 / linear_fc2` | 改名 + 可能交换；convert_o5_vit_coreml.py:158-166 同样处理 |
| `v.vit_merger.ln1` | `model.visual.vit_merger.norm1` | 改名 |
| `v.vit_merger.attn_q/k/v/attn_out` | `model.visual.vit_merger.attn.qkv`（融合）/ `attn.proj` | 改名 + 拼接 |
| `v.vit_merger.ds_ln` | `model.visual.vit_merger.pre_norm` | 改名 |
| `v.vit_merger.ds_ffn_up / ds_ffn_down` | `model.visual.vit_merger.mlp.linear_fc1 / linear_fc2` | 改名 |
| `v.post_ln` | `model.visual.merger.norm` | tower 的 post_layernorm |
| `mm.input_norm.{weight,bias}` | `model.visual.merger.pre_norm.{weight,bias}` | projector LN（vision.cpp:2407-2408） |
| `mm.up.{weight,bias}` | `model.visual.merger.linear_fc1.{weight,bias}` | [4608,4608]（vision.cpp:2409-2410） |
| `mm.down.{weight,bias}` | `model.visual.merger.linear_fc2.{weight,bias}` | **[2048,4608]**；`vision_n_mmproj_embd` 就读 `mm_ffn_down_w->ne[1]`（vision.cpp:4572-4580） |

**判定：不是 1:1 命名**，但映射完全系统化（固定改名表 + qkv 三合一 + ffn up/down 交换归一 + dtype F16→BF16 转换）。GGUF ne 反序读出后（GGML ne[0] 最快）与 FLM `[N][K]` nn.Linear 行序一致。几何 meta 键两侧都齐：本地 GGUF 带 `clip.vision.patch_size/embedding_length/block_count/attention.head_count/feed_forward_length/attention.layer_norm_epsilon/wa_layer_indexes/image_size`（convert_vpm.py:719-725、:908 写入；`wa_layer_indexes[0]`=insert 层 6）。另注意：本地 O5 GGUF 的 `clip.vision.image_size` 写的是 448（tile 级），FLM/V4.7 HF 是 980（整图级）——只影响预处理切图粒度，不影响 tower 本身（FLM tower 接受任意 4 的倍数网格，bucketize 自适应）。

## 7. `tools/omni/convert/convert_o5_vit_coreml.py`（存在，@de250a9，455 行）——后续 ONNX 导出的参考

1. `read_gguf(path)`（:36-94）：零依赖 GGUF 解析器，读 header/kv/张量表，支持 F32/F16/BF16（ggml type 30，:87-89 位移转 fp32），`ne` 反序 reshape。
2. `set_geometry(meta)`（:289-297）：从 GGUF meta 取 `clip.vision.patch_size / embedding_length / block_count / attention.head_count / feed_forward_length / attention.layer_norm_epsilon / wa_layer_indexes[0]`（insert 层）与 `image_size//patch`（grid）。
3. torch 模型三个类：`MHA`（:123-148，q/k/v/out 独立权重，`kq_scale=1/sqrt(d_head)` 后接 softmax，无 mask）、`ViTBlock`（:151-178，pre-LN attn 残差 + LN-FFN(gelu tanh) 残差）、`ViT`（:181-283）。
4. `ViT.forward(pixels, pos)`（:247-283）：`pixels [1,3,14,T*14]` strip → reshape/permute 成每 patch 一行 `[1,T,588]` → patch 线性 + 外部传入的 pos 行 → 逐层 0..insert → 窗口注意力合并（`window_attn` :210-228，先 `window_cells` 重排 window-major 再块对角 MHA）→ `downsample_mlp(with_mean=True)`（2x2 拼接 4C→LN→fc1 gelu tanh→fc2→+四格均值）→ insert+1..end → `v.post_ln` → `downsample_mlp(with_mean=False, act=erf)`（`mm.input_norm`→`mm.up`→`mm.down`）→ 输出 `[T/16, mm.down rows]`。
5. 位置行由 `pos_rows(table, grid, side)`（:324-338）从 70×70 表按 `floor(nps*y/grid)` bucket gather——与 FLM 的 bucketize 语义一致（简化为 floor，FLM 用 torch 精确 arange/upper_bound，tie 场景可能有别）。
6. 主流程 `main()`（:341-451）：`--check` 只跑 torch 前向；`--dump-reference` 出 `coreml_test` 参考二进制；默认 `torch.jit.trace` → `coremltools` 转 mlpackage（fp16 进出、CPU_AND_NE）。**这份 trace 就是现成的 ONNX 导出模板**：把 `ct.convert` 换成 `torch.onnx.export` 即可，图里没有动态 shape（t/grid 都是 Python int 烧死）。
7. 对 N01 的意义：该脚本证明 O5 GGUF → 标准 PyTorch 前向已对齐（C++ `Omni_DEBUG_GRAPH_DIR` 逐 stage 对拍），**ONNX → VitisAI/自定义 NPU 路线（N02+）与 FLM 直用路线（N01）可以共享这份参考实现**。

## 8. 风险清单

1. **权重转换工作量**（低-中）：GGUF F16 → BF16 safetensors + §6 映射表；FLM 对非 BF16 张量直接 throw（`vision_weights.hpp:129-136`），F16/BF16 位型不同，不能懒转换。官方 converter 已有 `-t vision` 分支可借鉴（从 mmproj GGUF 转出，V4.7 README:37-40）。
2. **xclbin 获取与匹配**（中）：需要 `vision_attn.xclbin` + `vision_mm_a/b.xclbin`（NPU2）。仓库 `src/xclbins/MiniCPM-V-4.7-35B-A3B-NPU2/` 已 vendored，MIT 允许分发；但必须与机器上的 NPU 驱动（≥32.0.203.311）匹配，未逐字节验证仓库内二进制与 HF 发行包一致。
3. **out_hidden_size=1024 陷阱**（必须处理）：见 §1——自带 config 忘写 2048 不会报错，会静默输出 1024 维 embedding。
4. **NPU 争用**（未核实）：我们的 duplex 引擎若同时在 NPU 上跑其他内核（或与 `flm` 服务共存），FLM 的 `npu_app_manager`/BD 预算假设独占式使用；需要实测双上下文行为。
5. **精度**：阵列塔 relL2 0.0798 / cos 0.9968（对 HF fp32 参考），Q4 LLM 本身也会引入漂移；官方 DocVQA 无差异，但我们的 duplex 评分（README 的两组测试）需按 AGENTS.md 实测报告，不能拿官方数字背书。
6. **吞吐上限**：NPU 塔 warm ~1.1 s/720p 帧；O5 448-tile 单 tile 更便宜，但离"每帧实时"还有数量级差距——N01 只适合按需编码关键帧，不适合逐帧流。
7. **HRX/XRT 双轨**：`FLM_USE_HRX` 与 XRT 构建不共享 CMake cache（README:43-46），抽 tower 时二选一并保持一致，否则 BO sync 行为不同（`vision_bo.hpp` 的 HRX 分支无 ranged sync）。
8. **上游变动**：HEAD 与 pin 仅差 1 个 server 侧 commit，vision 源码未变；但 FLM 迭代很快（1.0.12→1.0.18），锁 commit 是对的。

## 9. 未决问题

- `flm pull` 时 35B-A3B 的 xclbins 具体从哪个 HF repo/路径取（model_list.json 的 flm-dev-kit 副本里只有 1B 条目；35B 条目疑似在 `src/include/model_list.hpp`，HEAD diff 恰好改了它）——未能获取，未核实。
- Ryzen AI Software 版本要求：FLM 不依赖它，只依赖 NPU 驱动（≥32.0.203.311）与 pinned XRT headers（`77c7088d`）；Ryzen AI 1.8.0 文档首页无 FastFlowLM 相关条目（已核实首页，子页未逐页检索）。
- `src/xclbins/**` 在 git 里是 LFS 还是普通 blob、单文件大小未验证（tree API 只给路径）。
- vision_attn `kernel/common.h` 里 DH_BAKED=72 烧死——O5 与 V4.7 相同（1152/16），无影响，但若未来换塔需要重编内核。
- 双进程（FLM tower 服务 + 我们的 LLM）共享 NPU 的驱动级行为：未核实，列为 N01 PoC 的第一个实验。

## 10. 与任务书预期值的核对表

| 预期 | 结果 |
|---|---|
| 27 层 / hidden 1152 / heads 16 / patch 14 / MLP 4304 | 全部核实（HF config + FLM `vision_model_def.hpp` 默认值一致） |
| insert layer 6 | 核实（HF `insert_layer_id:6`；FLM 默认 6，`vision_model_def.hpp:140-143`） |
| 16x downsample | 核实（`downsample_mode:"16x"`；FLM `MINICPM_V_DOWNSAMPLE_FACTOR 16`） |
| LLM hidden 2048 | 核实（HF `hidden_size:2048`；FLM 打包 config `MINICPM_V_VISION_OUT_HIDDEN_SIZE:2048`） |
| "FLM 默认输出 1024 是遗留值" | 属实：`vision_model_def.hpp:129` fallback 1024，`:82` 注释 `the language model's D`；打包 config 覆写为 2048 |
| `convert_o5_vit_coreml.py` @de250a94 | 存在，§7 |
