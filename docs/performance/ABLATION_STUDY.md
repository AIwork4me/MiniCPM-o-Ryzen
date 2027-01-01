# ABLATION_STUDY · 消融实验矩阵

状态：**NOT_TESTED**（Phase 9 待开始；B0 进行中）。每组至少 ≥3 次交替 A/B 初筛，有价值者 ≥10 次配对，最终配置 ≥25 对会话。不适用的组写明技术原因与证据；允许增加实验组；不得随意跳过高价值方向。

| 组 | 内容 | 状态 | 备注 |
| --- | --- | --- | --- |
| B0 | 当前用户实际使用版本（Desktop 口径 init，chat/agent 两模式） | 进行中 | `perf/m02/run_bench.py` |
| B1 | 明确 fc=false 普通视频聊天 | 进行中 | = B0 的 chat 模式 |
| B2 | 明确 fc=true 视频智能助手 | 进行中 | = B0 的 agent 模式 |
| G1 | GPU MoE Tile 优化 | NOT_TESTED | 上游 PR 39/25 |
| G2 | GPU Compacted MoE | NOT_TESTED | 上游 PR 63 |
| G3 | GPU Decode 优化 | NOT_TESTED | D07–D14 |
| G4 | GPU HIP Graph 独立优化 | NOT_TESTED | D01–D06 |
| G5 | GPU Kernel Fusion | NOT_TESTED | G08、D08、D09 |
| G6 | GPU TTS 优化 | NOT_TESTED | D03、D15 |
| G-BEST | 最佳纯 GPU 组合 | NOT_TESTED | |
| N1 | GPU 主模型 + NPU VPM | NOT_TESTED | N01/N02 |
| N2 | GPU 主模型 + NPU APM | NOT_TESTED | N03 |
| N3 | GPU 主模型 + NPU Token2Wav | NOT_TESTED | N04 |
| C1 | GPU + CPU OpenVINO APM | NOT_TESTED | |
| C2 | GPU + CPU OpenVINO TTS 子模块 | NOT_TESTED | |
| C3 | GPU + 最佳原生 CPU 对照 | NOT_TESTED | |
| H1 | 最佳 GPU + 最佳 NPU | NOT_TESTED | |
| H2 | 最佳 GPU + 最佳 CPU | NOT_TESTED | |
| H3 | 最佳 GPU + 最佳 NPU + 最佳 CPU | NOT_TESTED | |
| H4 | 最佳异构组合 + 异步流水线 | NOT_TESTED | |
| H5 | 最佳异构组合 + 音频播放优化 | NOT_TESTED | |
| FINAL | 通过正确性、稳定性、性能验收的最终配置 | NOT_TESTED | |

## 规则

单个优化无收益 → 记录负结果，继续其他方向。多个优化组合后退化 → 撤销其中一个变量做反向消融。最终必须给出每个优化贡献的毫秒数，以及组合后是否存在相互抵消。

## 结果（待填）

由 `perf/m02/experiments.jsonl` 生成的汇总表：组 · 变量 · 相对基线 Δms（P50/P95，95% CI）· 质量 · 采纳/回滚 · 证据路径。
