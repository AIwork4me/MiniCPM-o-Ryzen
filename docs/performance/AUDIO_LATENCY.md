# AUDIO_LATENCY · TTS 与声音播放体验

状态：**NOT_TESTED**（Phase 7 待开始）。

## 完整链路（逐段计时）

LLM 首 token → 首 spoken token → 首 TTS token → 首 Mel → 首 PCM → 首非静音 PCM → 播放队列 → Windows 实际声音渲染（WASAPI）。用户感受以"实际听到"为准；所有段用同一单调时钟。

## 研究项

TTS Talker 独立图 · TTS 预热 · Token2Wav 预热 · prompt cache 复用 · 流式 TTS · 文本与声音生成并行 · DiT 计算优化 · vocoder 优化 · 首个音频块生成延迟 · 音频块间隔 · 首音预缓冲策略 · WASAPI 周期（20/40/80 ms 与当前默认对照）· 当前 Windows 音频实现（原生客户端 WinMM waveOut、Chrome WebAudio）的设备周期与队列深度。

## 质量红线

保持原始 24 kHz 与 5 步 DiT 及匹配的 prompt cache；避免爆音、断音、机械停顿、重复播放、变速、提前截断、旧回答回灌、内容错误、打断后继续朗读。减少 DiT 步数等改变质量的优化只能作为独立实验组。

## 打断

用户插话 → 停止旧回答播放（Barge-in Latency P95 ≤ 300 ms）→ 新回答首音（New Response After Interruption）。每次打断后旧会话输出不得重新进入播放队列。

## 结果（待填）

每条进入账本；本文保留采纳/否决摘要。
