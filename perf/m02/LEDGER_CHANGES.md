# M02 · 账本变更说明

账本：`perf/m02/experiments.jsonl`（当前）与 `perf/m02/experiments.v1.jsonl`（2027-01-02 02:08 之前的原样留档，永不修改）。

## 2027-01-02 · 重生成（`python perf/m02/ledger.py regenerate`）

原因（外部审阅 M02.1 P0 发现）：

1. **`B0-002-agent` 的 `generate_ms` / `wall_clock_ms` 出现 n=0**，而对照证据里有 54 个样本。根因：这条记录是用 f8e4e65 版 `unit_values()` 追加的——那一版只读单元顶层字段，没有 `metrics` 嵌套回退；回退在 ea38eb3 才加入，所以之后追加的记录都有值。重算后：n 0 → 54，P50 2622.5 ms（线性插值）。
2. **分位数口径统一**：正式口径改为线性插值（numpy 默认，R type 7），与 Mac 参考仓 `scoring.pct → np.percentile` 一致。旧记录原来的 nearest-rank 数字完整保留在每条记录的 `legacy.by_mode`（`legacy.quantile = nearest_rank`）。所有早于本变更的表格数字都是 nearest-rank 口径。
3. **B0 汇总复算**（`ledger.py summary --prefix B0`）：5 轮冷启动、16 个会话（5 预热、10 正式性能、1 切换实验）、0 失败；工具调用 30 次 / 有效回执 30 次；其中正式性能会话 19 次（002-agent 9、001-agent 10）。STATUS.md 原先的"14 个会话、24/24"口径不明，已更正。

每条记录新增字段：`runs.by_mode.*.quantile`、`metrics_events`、`issues`（每个会话的 metrics 事件数与 issue 数，用于验证计时修复前的 19/19/18/18 缺陷）；`legacy`、`regenerated`。

## 对照可信度标记

- 2027-01-02 02:08 之前的所有 A/B（B0 vs G01、B0 vs G04a、G01 vs G01+G04a）会话对数均 < 10 → **PRELIMINARY**。
- **B0-002-agent 的客户端哈希 `bench_sha256 = 4f59eccd…` 与其后所有运行（`19aaa078…`）不同**：那次运行用的是一份未提交的中间版 `bench.mjs`（已不存在，无法证明差异仅在日志输出）。因此凡以 B0-002-agent 为基线的配对在严格合同（`pairing.py`）下不成立。修正方式：用原始 B0 二进制 + 当前客户端重跑 T01，作为严格基线；T02/T03 之后的正式对照一律满足合同。

## 2027-01-02 08:40 · 干净窗口的 T 系列（9 条追加，只追加不改旧记录）

- 新增记录：T01b-002（INVALID，代理 UI 污染）、T02-002、T03-002、T01-001、T02-001、T03-001、T02-002-chat、T03-002-chat（均 PRELIMINARY，干净窗口 07:18–07:55）、F-T02-002（functional_only，屏保期间）。每条 `conclusion` 写明比值与 95
## 2027-01-02 08:40 · 干净窗口的 T 系列（9 条追加，只追加不改旧记录）

- 新增记录：T01b-002（INVALID，代理 UI 污染）、T02-002、T03-002、T01-001、T02-001、T03-001、T02-002-chat、T03-002-chat（均 PRELIMINARY，干净窗口 07:18–07:55）、F-T02-002（functional_only，屏保期间）。每条 `conclusion` 写明比值与 95% 上界、逐单元映射验证结果。
- 结论变化：G01 第一次在干净窗口、严格合同下复现——002-speed commit 均值 −25%、001-backpack −46%、plain duplex 首信号 −35%；计时修复不改性能（+1.7%，上界 +2.7%）。
- 新发现的第二个归属缺陷（Token2Wav 只留最后一个事件）记录在 T02-002 的结论里；修复补丁 `metrics-t2w.patch` 对应的新构建尚未测量。
