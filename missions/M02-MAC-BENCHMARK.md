# M02-MAC-BENCHMARK · Mac Codex 全自动对照测试

目的：在一台 Apple Silicon Mac（首选 MacBook Pro M5 Pro 48GB；参考 M5 32GB；为 M5 Max 预留）上，用与 Windows Ryzen 侧**相同的权重、量化、输入素材、事件定义和统计脚本**，产生可复核的原始证据并回传到 AIwork4me/MiniCPM-o-Ryzen。Mac 暂时缺席不阻塞 Windows 研发；没有 Mac 实测时，跨平台胜负一律标记"待验证"。

先读 AGENTS.md、[PRD-M02](../docs/PRD-M02.md)、[MAC_BASELINE](../docs/performance/MAC_BASELINE.md)（含官方启动命令、必设环境变量、LES/fc 开关、Anionex 基准套件）与 [perf/m02/README](../perf/m02/README.md)。

## 两个比较组

1. **Equal Configuration**：与 Windows 侧相同的 `MiniCPM-o-5_5-Q4_K_M.gguf`（sha256 `20988ab7…`）及配套 F16 权重、`-ngl 99 -c 16384 -b 2048 -ub 512`、同 5 步 DiT prompt cache、同参考音（`default_ref_audio.wav` sha256 `cb8f06ba…`）、同工具定义、同视觉/音频输入、LES 关闭、同采样配置。Metal 为 Mac 唯一后端。
2. **Best Available Configuration**：双方各自经过验证的最佳优化（Mac：LES 2.0 预设、官方推荐的 `OMNI_TTS_RETRY_FIRST=1` 等环境变量、`-t` 调优；Ryzen：M02 消融后的 FINAL）。质量红线不变：不降分辩率、不减视觉 token、不换更弱模型、不关语音。

两组都分别跑 **Video Chat**（fc=false）与 **Video Agent**（fc=true），不得拿关闭工具调用的成绩与对方开启工具调用的成绩比较。

## 部署

1. 记录机器：芯片（`sysctl -n machdep.cpu.brand_string`）、核心数、统一内存（`sysctl -n hw.memsize`）、macOS 版本、Xcode/CLT 版本。写入 `environment.json`（字段同 Windows 侧 `collect_env.py`）。
2. 引擎用 OpenBMB/llama.cpp-omni，记录 commit（官方 HEAD 或 CPM-o-Desktop 锁定的 `151327f1…`），`cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build`，产物 `build/bin/llama-omni-server`。
3. 权重按 [upstream.json](../upstream.json) 逐文件校验大小与 SHA256；目录布局含 `audio/ vision/ tts/ token2wav-gguf/`。
4. 启动（官方 SKILL）：`./build/bin/llama-omni-server -m <models>/MiniCPM-o-5_5-Q4_K_M.gguf -ngl 99 -c 16384 -b 2048 -ub 512 -t 4 --seed 123 --host 127.0.0.1 --port 19095`；`POST /v1/stream/omni_init` 创建上下文；按 MAC_BASELINE §9 设置必设环境变量（含 `OMNI_VOC_DEVICE=gpu:0`）。`setopt NO_BG_NICE`，核对 `ps -o ni` 为 0。关闭 Spotlight 对工作目录的索引。
5. 运行仓库的测试（`python -m unittest discover -s tests -v`、`node --test ...`）确认分析脚本可用。

## 统一素材与事件定义

- 素材清单与 SHA256 在 [perf/m02/cross_platform/](../perf/m02/cross_platform/)（Windows 侧用 `.local/fixtures/001-backpack-main`、`002-speed-main`，每单元 1 s PCM16 16 kHz + 1 张 640×480 JPEG）。Mac 侧用同一字节；节拍固定 1000 ms/单元，开放回放，不等服务器完成再发下一个。
- 事件与指标定义同 Windows 侧 `perf/m02/bench.mjs`：`session.init` 字段、`input.append` 时刻、`response.unit.started/committed/metrics`、首 spoken token、首 PCM、首非静音 PCM、`response.done`、工具调用发起与回执。单调时钟；所有时间以首个输入发出为 0。
- 延迟指标定义（必须一致）：First Audible Response Latency（用户最后有效音素结束 → 首个有效回答 PCM）、Visual Response Latency（画面变化 → 含正确新信息的语音）、Barge-in Latency（打断起点 → 旧回答最后可听样本）、Unit Commit Latency（实际发送 → committed）。

## 测试流程

1. 预热 1 个会话后，每模式至少 25 个独立会话（每会话 ≥60 s，建议 ≥120 s），两种模式交替；另做 30 分钟持续实时运行、3 次冷启动、3 次热启动、连续会话切换。
2. 每个会话保存 `session-<n>-<mode>.json`（每单元 send/start/commit/generate/首 PCM/首信号/工具回执 + 事件时间线）与 `server.log`。
3. 统计用同一脚本：Mean/Median/P50/P90/P95/P99/Min/Max/σ/95% CI；与 Windows 侧配对会话 Bootstrap ≥5000 次、固定种子；Ryzen/Mac 延迟比的单侧 95% 上界 < 1 才能宣称胜出。
4. 两种配置组、两种模式分别成表；M4 iPad 与 M5 Mac 数据不得混用；tokens/s、决策延迟、单元提交、首音延迟分别列。

## 回传

- 在 `perf/m02/evidence/mac/` 提交脱敏的 `environment.json`、每会话 JSON、`summary.json`、`results.csv`、`stats.json`（含 Bootstrap）、以及 `reports/mac-<chip>.md`（命令、样本数、失败次数、阻塞与未完成项）。原始音频与日志留本机。
- 禁止上传个人信息、账号、原始录音、模型、大二进制。草稿 PR 到协作仓，不合并。
- 无法完成的步骤写明阻塞、已尝试方法、最小复现和下一步；能独立继续的继续。

## 宣称规则

只有同条件 Mac 真机数据齐备且 Bootstrap 上界 < 1 时，对应指标才可标 `MAC_BEATEN_VERIFIED`；否则 Windows 侧达标只能标 `RYZEN_TARGET_MET_MAC_PENDING`。
