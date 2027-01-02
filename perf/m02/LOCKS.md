# M02 · 并发代理协调（LOCKS）

本工作树（`../m02-perf`，分支 `perf/m02-ryzen-heterogeneous`）可能同时被两个代理推进：Windows Codex 与 ZCode。两者共用一块 8060S、同一组 CPU 核、同一个 `.local/m02/runs` 和端口 19295。一条编译就能让同时在跑的测量失真，所以**所有基准与所有构建都经过同一把锁**：

| 锁文件（`.local/m02/locks/`，不入库） | 谁持有 | 含义 |
| --- | --- | --- |
| `BENCH.lock` | `perf/m02/run_bench.py` | 一个冷启动引擎正在被测量。期间禁止任何编译、任何其他引擎。 |
| `BUILD.lock` | `perf_ryzen.py build` | 一个 HIP 构建正在进行（≈10–25 分钟，-j12 占满 CPU）。 |
| `CPU.lock` | `python perf/m02/locks.py CPU "<用途>" -- <命令>` | 一个吃满多数核心/内存但不是编译器的任务（Quark 量化、ONNX 导出、大校准）。`builders()` 看不见它，所以任何测量（含 `--functional`）都等它结束；最长等 24 h。 |

规则（已写进代码，对两个代理同样生效，见 `perf/m02/locks.py`）：

1. `run_bench.py` 启动引擎前检查：没有 `ninja/clang/lld` 进程、没有别人的 `llama-omni-server`、没有 `BENCH.lock`、没有 `CPU.lock`、没有运行中的屏保（`*.scr`，如 ASUS OLED Care——用户程序，我们不停它，只等它）。不满足就等待 `--wait-idle <秒>`，超时则**拒绝测量**并打印持有者（不会产出一个被污染的数字）。测量期间它持有 `BENCH.lock`，结束时在 `result.json` 记录 `load_during_build`。
   - `--functional`：只回答"行为是否正确"（逐单元计时映射、工具调用、模式切换），允许在屏保运行时启动（仍等编译/他人引擎/BENCH/CPU）。`result.json` 写 `functional_only: true`，`compare_results.py` 一律判 INVALID，**不得用于任何性能结论**。
2. `perf_ryzen.py build` 先等 `BENCH.lock` 释放（最长 1 小时），再取 `BUILD.lock`，构建结束释放。
3. 锁文件内容是一行 JSON：`agent`（环境变量 `M02_AGENT`，请各自设置，如 `zcode` / `codex`）、`purpose`、`pid`、`started`。持有者进程已消失的锁视为过期，下一个来者会清掉。
4. Git：只暂存自己明确改过的文件；`STATUS.md` 只做追加/改写自己那几行，提交前 `git diff --cached` 复核；不 `git add -A`。
5. 账本 `experiments.jsonl` 只追加（`ledger.py append`）；要重算用 `ledger.py regenerate`（保留注释、旧版留在 `experiments.v1.jsonl`）。

分工建议（任一方可改，改了请写在这里）：

- **ZCode**：P0 测量体系（计时修复 T01–T03、统计/账本、Mac 对照、负载监控）→ Phase 3 Decode → Phase 4 NPU VPM → Phase 5 OpenVINO APM。
- **Codex**：Phase 2 GPU kernel 候选（G02 / G04b / G03 微基准）及其构建与测量。

手工检查：`python -c "import sys; sys.path.insert(0,'perf/m02'); import locks; print(locks.holders(), locks.builders())"`。

## 磁盘（2027-01-02 05:00 起）

C: 盘几乎满（空闲在 0.2–6 GB 波动；系统托管的 pagefile 会随提交内存增长并占用磁盘）。规则：

- 构建成功（`BUILD_EXIT=0`）后立刻删掉该构建树的 `CMakeFiles/` 与 `*.lib/*.obj/*.exp`（约 2 GB/树），只留 `bin/`、`CMakeCache.txt`、`compile_commands.json`、`studio-*.json`、`build.ninja`。
- 大型 ONNX/权重的临时导出用完即删；同一模型只保留一份。
- 启动构建或量化前先看 `Get-PSDrive C`，空闲 < 5 GB 不要启动。
