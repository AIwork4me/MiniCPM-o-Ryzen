# cross_platform · Ryzen 与 Mac 的同条件对照工具

目的：让 Windows（Ryzen AI Max+ 395，ROCm HIP）与 macOS（Apple Silicon，Metal）用**相同的素材、节拍、事件定义与统计**产生可配对的原始数据。任务书见 [M02-MAC-BENCHMARK](../../../missions/M02-MAC-BENCHMARK.md)；Mac 公开参考数据见 [MAC_BASELINE](../../../docs/performance/MAC_BASELINE.md)。

## 统一素材

[manifest.json](manifest.json)：两套合成回放 `001-backpack-main`（24 单元，含打断与工具）、`002-speed-main`（19 单元，含工具），每单元 1 s PCM16 单声道 16 kHz + 一张 640×480 JPEG，逐文件 SHA256。素材本体由 `perf/make_fixture.py` 生成或从 Windows 侧 `.local/fixtures/` 复制，不入库。参考音 `default_ref_audio.wav` sha256 `cb8f06ba…`（引擎仓 `tools/omni/assets/`）。工具定义与提示词取自 `works/<ID>/brief.json`，两端必须相同。

## 统一节拍

开放回放：第 i 个单元在 `init_ms + i·1000 ms` 发出，不等待引擎完成；`init_ms` 以收到 `session.created` 为准。封闭回放只用于组件能力，不能用于持续吞吐。

## 统一事件（[EVENTS.md](EVENTS.md)）

`session.created`（t0）· `input.append` 发送时刻（每单元 `send_ms`）· `response.unit.started` · `response.unit.committed` · `response.unit.metrics`（agent 模式）· `response.spoken.delta`/`response.output.delta` 的首个 PCM 与首个非静音 PCM（chat 模式带 `input_id` 回显）· `response.done` · `response.tool_call.done` 与工具回执 · `session.closed`。所有时间以同一单调时钟、相对各自单元的发送时刻记录。

## Runner 契约

每个会话输出 `session-<n>-<mode>.json`（mode ∈ chat|agent），字段与 Windows 侧 `perf/m02/bench.mjs` 一致：`init_ms`、`units`（agent）或 `plain_units`（chat）、`events`（紧凑时间线 `[t, type, unit, input_id, bytes]`）、`done_events`、`summary`。随后用同一 [stats.py](stats.py) 计算：

```bash
python stats.py <run-folder> [--compare chat:agent] [--json out.json]
```

输出 Mean/Pedian/P50/P90/P95/P99/Min/Max/σ/95% CI，以及按会话配对的 Bootstrap（默认 5000 次、种子 20260102）单侧 95% 上界。Ryzen/Mac 延迟比的上界 < 1 才可对相应指标宣称胜出。

## 两个比较组

Equal Configuration（同权重、同量化、同参数、LES 关、fc 按模式）与 Best Available Configuration（各自验证过的最佳优化，质量红线不变）。每模式 ≥25 个独立会话，≥60 s，建议 ≥120 s；另做 30 分钟持续运行。

## Mac 侧待办

- [ ] macOS Runner（启动 `llama-omni-server` + `omni_init`，复用 `bench.mjs` 的 `desktopInit` 与事件追踪；Mac 上 plain 模式的音频回显字段需按 Metal 构建实测核对）
- [ ] `environment.json` 采集（芯片、核心、统一内存、macOS、Xcode）
- [ ] 脱敏证据回传到 `perf/m02/evidence/mac/`
