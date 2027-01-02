# FINAL_REPORT · M02 技术报告

状态：**未开始**。所有图表必须由实验原始数据生成；没有实测数据的图表不画。

## 必备图表（20）

1 CPU+NPU+GPU 异构架构图 · 2 原始端到端时间线 · 3 优化后端到端时间线 · 4 GPU kernel 热点分布 · 5 GPU Active/Idle 占比 · 6 MoE 专家负载分布 · 7 MMQ/MMVQ 优化前后 · 8 Prefill 不同输入长度曲线 · 9 Decode 曲线 · 10 CPU 线程数曲线 · 11 OpenVINO 精度对比 · 12 NPU 算子覆盖与回退 · 13 GPU / GPU+CPU / GPU+NPU / 三者消融 · 14 首音延迟 P50/P95 · 15 视觉响应 P50/P95 · 16 打断延迟分布 · 17 30 分钟队列变化 · 18 内存/温度/功耗趋势 · 19 最佳三方案独立贡献 · 20 Ryzen 与 Mac 可比性能表。

## 必答问题

哪三个优化贡献最大；各自原理；各自节省毫秒；组合后倍数；CPU 实际承担什么；OpenVINO 在 Ryzen 上是否正收益；NPU 实际承担什么、有效收益多少；GPU 主要瓶颈；剩余空间；是否实现实时视频对话；是否真正超过指定 Mac；当前最快且稳定的推荐配置；用户如何双击启动；哪些优化值得提交上游。

## 验收状态

见 [STATUS.md](../../perf/m02/STATUS.md) 的 A–O 与挑战结论（MAC_BEATEN_VERIFIED / RYZEN_TARGET_MET_MAC_PENDING / PARTIAL_IMPROVEMENT / NO_VALID_GAIN）。
