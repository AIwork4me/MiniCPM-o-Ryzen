# perf/m02 · 工具、证据与账本

M02 的测量工具都在这里；原始日志、dump、WAV、DLL 留在本机 `.local/m02/runs/`，不提交。任务书 [M02-PERFORMANCE](../../missions/M02-PERFORMANCE.md)，进度 [STATUS.md](STATUS.md)。

| 文件 | 作用 |
| --- | --- |
| [collect_env.py](collect_env.py) | 只读审计硬件/驱动/SDK/运行库/编译器/NPU/电源/ISA/内存、在跑引擎实际加载的模块、模型 SHA256、git 状态 → [environment.json](environment.json)（脱敏）；完整版在 `.local/m02/environment.full.json` |
| [bench.mjs](bench.mjs) | 对引擎 `/backend` 开放回放：按 **Desktop 路径真实 `session.init`**（`desktopInit`）测两种模式——`chat`（fc=false，Video Chat）与 `agent`（fc=true，Video Agent）；固定节拍发送；agent 复用 E000 单元追踪（started/committed/metrics/工具回执），chat 以回显 `input_id` 的音频增量与 `response.done` 记录；保存每事件时间线 |
| [run_bench.py](run_bench.py) | 每轮一个冷启动引擎进程（私有 R1 运行库、独立端口 19295、监听 PID 核对、加载模块证据、GPU 占用前后快照），同一进程内按 `--sessions` 顺序跑多个会话；同模式会话共享暖机，`warm:` 前缀的会话不计入统计 |
| [analyze_latency.py](analyze_latency.py) | 从逐单元行重算 Mean/Median/P50/P90/P95/P99/Min/Max/σ/95% CI；按会话配对的 Bootstrap（≥5000 次、固定种子）给 A/B 均值比的单侧 95% 上界；自动排除预热会话 |
| [ledger.py](ledger.py) | 把一个 run 目录追加到 [experiments.jsonl](experiments.jsonl)（身份 + 每会话摘要 + 按模式汇总），`table` 输出 Markdown |
| [collect_metrics.py](collect_metrics.py) | 只读采样：CPU 总/引擎占用、GPU 引擎占用（按 pid）、专用/共享显存、其他进程的 GPU/NPU 负载 → `metrics.csv`，`--summarize` 出中位/P95 |
| [fetch_upstream.py](fetch_upstream.py) | 经 `gh api` 取上游提交为可审计的 unified diff（带完整 SHA/作者/日期；缺 patch 文本即拒绝），不经 git fetch |
| patches/ | 候选补丁：`g01-moe-tile-width`（AMD PR 39）、`g04a-rdna35-mmq-table`（PR 25）、组合包 `apm-fix+g01(+g04a)`；`upstream/` 为 AMD 原始提交参考 |
| compare_results.py / generate_report.py | 跨实验对比与报告生成（Phase 1） |
| cross_platform/ | Windows/macOS 统一素材、SHA256、事件定义、Runner 与统计（Phase 10） |
| experiments.jsonl | 机器可读实验账本，一实验一行 |
| research/ | 上游与平台调研笔记（MoE PR、FastFlowLM、CPU/NPU 栈） |

## 运行

在工作树根目录（加载 MSVC x64 环境不是运行引擎的前提，只有构建需要）：

```powershell
python perf/m02/collect_env.py --hash-models
python -c "import perf_ryzen as p; from pathlib import Path; [p.write(Path('.local/m02/packets')/(w+'.json'), p.fixture(Path('.local/fixtures')/w)) for w in ('001-backpack-main','002-speed-main')]"
$B='--bin <E000工作树>/.local/perf/hip-apm-fix --src <E000工作树>/.local/perf/src-apm-fix --runtime R1'
python perf/m02/run_bench.py $B --packet .local/m02/packets/002-speed-main.json --work 002-speed --sessions warm:agent,chat,agent,chat,agent,chat --label B0-002
```

`--dry-run` 只打印最终环境与运行库身份；`--set KEY=VALUE` 只接受引擎/HIP 开关；`--server-arg` 透传引擎参数。计时不得带外部调试器或并行构建；`identity.json` 的 `gpu_busy_before/after` 与 `engines_running` 用于判定轮次是否有效（用户的 Desktop 实例常驻属正常，其 GPU 应空闲）。

## 账本字段（experiments.jsonl）

`id` · `phase` · `variable` · `base_experiment` · `repo_commit` · `engine_commit` · `engine_dirty_sha256` · `model_sha256` · `exe_sha256` · `runtime_fingerprint` · `hardware` · `software` · `input_sha256` · `command` · `runs` · `raw_path`（本地）· `stats_path` · `correctness` · `quality` · `failures` · `conclusion` · `adopted` · `rolled_back` · `date`。

结论状态只用：PASS / FAIL / BLOCKED / NOT_TESTED，以及挑战结论 MAC_BEATEN_VERIFIED / RYZEN_TARGET_MET_MAC_PENDING / PARTIAL_IMPROVEMENT / NO_VALID_GAIN。
