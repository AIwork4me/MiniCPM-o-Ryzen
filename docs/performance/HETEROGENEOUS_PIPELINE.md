# HETEROGENEOUS_PIPELINE · CPU + NPU + GPU 流水线

状态：**NOT_TESTED**（Phase 6 待开始）。目标架构见 [ARCHITECTURE](ARCHITECTURE.md) §3。

## 分工（候选，以实验为准）

- CPU：摄像头数据整理、音频采集与预处理、APM 候选、工具调用、调度、界面、播放管理。
- NPU：视觉编码、ViT、merger、projector、其他经验证适合 NPU 的子图。
- GPU：35B-A3B 主模型、多模态融合、MoE prefill、attention、Gated Delta Net、KV、decode、TTS Talker、应留在 GPU 的模块。

## 流水线

帧 k 到达 → 立即视觉预处理 + NPU 编码；CPU 同时处理已采集完成的音频块；GPU 继续上一单元的 decode/TTS；当前音视频单元就绪后按时间戳与 input_id 对齐，交 GPU 融合预填充与推理。避免每模块串行等待。

实现项：异步任务队列、双缓冲/环形缓冲、pinned memory 对照、共享内存、内存池、预分配、buffer 生命周期、异步事件同步、最少格式转换、减少 CPU-GPU-NPU 拷贝、避免全局同步、backpressure、会话取消与资源释放。

## 红线

统一内存 ≠ 零拷贝，必须实测搬运次数；禁止读未来输入、复用过期视觉 embedding、错配音视频时间；打断后旧输出不得进入播放队列。

## 监控

CPU/GPU/NPU 占用、内存带宽、物理内存、共享 GPU 内存、CPU 与 GPU 频率、NPU 状态、功耗、温度、降频、队列长度、音频欠载、视频丢弃。三设备共享内存与功耗预算，每种组合逐项实测。

## 结果（待填）

H1 最佳 GPU+最佳 NPU · H2 最佳 GPU+最佳 CPU · H3 三者 · H4 + 异步流水线 · H5 + 音频播放优化。每条进入账本。
