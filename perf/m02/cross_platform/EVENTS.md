# EVENTS · 统一事件与指标定义

所有时间戳用同一单调时钟（ms）。`t0` = 收到 `session.created`；每个单元的时间相对它自己的发送时刻（`send_ms`）。

## 会话与单元事件（引擎 `/backend` 协议，semantic-v5）

| 事件 | 方向 | 记录内容 |
| --- | --- | --- |
| `session.init` | → | 完整 payload（agent：tools + 参考音段 + `non_spoken_scheduling`/`decoding_policy`；chat：`fc_duplex:false`、无 tools、`system_prompt`/`voice` 垫片） |
| `session.created` | ← | `t0`；agent 带 `session_config`（`max_spoken_tokens`、预算、`decode_mode`），chat 为裸事件 |
| `input.append` | → | `send_ms`（计划时刻与实际时刻都记） |
| `response.unit.started` | ← | `start_ms` = started − send（仅 agent） |
| `response.unit.committed` | ← | `commit_ms` = committed − send（仅 agent；Unit Commit Latency） |
| `response.unit.metrics` | ← | `wall_clock_ms`、`queue_wait_ms`、`generate_ms`、`non_spoken_steps`、`kv_cache_length`、`vision_tokens`（仅 agent） |
| `response.spoken.delta` / `response.output.delta` 带 `audio` | ← | 首个 PCM（`pcm_ms`）、首个非静音 PCM（RMS > 0.001，`signal_ms`）；chat 模式以回显的 `input_id` 归属单元 |
| `response.output.delta` 文本 | ← | 首个文本 token 时刻（`first_text_ms`） |
| `response.done` | ← | 每轮结束：`full_text` 长度、`reason`（chat） |
| `response.tool_call.done` | ← | 工具名/参数/所属单元；回执发送与 `ack_ms`（agent） |
| `response.warning` / `error` | ← | 计数 |
| `session.closed` | ← | reason |

## 用户级指标（需真人或可定位的素材时间线）

| 指标 | 定义 |
| --- | --- |
| First Audible Response Latency | 用户最后有效音素结束 → 设备渲染首个相关、有效回答音频 |
| Visual Response Latency | 目标变化首次可见 → 播放包含正确新信息的语音（仅"我看到了"不算） |
| Barge-in Latency | 用户插话有效起点 → 旧回答最后一个实际可听样本 |
| New Response After Interruption | 打断结束 → 新回答首音 |
| Unit Commit Latency | 实际发送 → `committed`；同时报告计划→发送、发送→开始、开始→提交、计划→提交 |
| Realtime Factor | 关键处理服务时间 / 真实输入时长；排除纯等待，不扣除资源竞争等待；并行区间只算一次 |
| Queue Growth | 排队长度与等待时间的增长趋势 |
| Audio / Vision Quality、Tool Accuracy | 自然度、断音、声纹、内容；识别正确率、细节、数字；工具名/参数/顺序/回执 |

合成回放中，"用户说完"由素材时间线（`timeline.json`）给出，"实际可听"以客户端播放队列的渲染时刻为准；引擎 socket 侧只能得到"首个非静音 PCM 到达客户端"的时间，两者在报告中分开列。
