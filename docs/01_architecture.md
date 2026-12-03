# 架构与时序对齐

[项目首页](../README_CN.md) · [训练与评估](02_training_and_eval.md) · [真人语音路线图](03_stage2_real_speech.md)

nano-live 把离散的文本和协议 token、连续的用户音频 embedding 放进同一个因果 Transformer。推理时，每次产生一个新协议或文本 token，发声段再用一个小型 Transformer 预测该步对应的音频码。读代码时要区分时间骨干的序列位置、同一步内的码本深度、最终播放的 PCM 帧。

## Byte + Control 词表

[`protocol.py`](../nanolive/protocol.py) 把 UTF-8 原始字节映射到 ID `0..255`，再分配 19 个独立的控制 ID，词表总长为 275。英文、中文、JSON 都能编码成字节，无需 `<unk>`。一个中文字符通常占多个位置，解码器会先累积连续字节，再转回 UTF-8 文本。

| 控制 token | 序列里的作用 |
| --- | --- |
| `<pad>`、`<bos>`、`<eos>` | padding、序列起点和预留结束符。实际的交互结束标志是 `<idle>` |
| `<user_audio>…</user_audio>` | 包住用户语音。中间的 `<pad>` 是占位符，由连续音频 embedding 覆盖 |
| `<ack>…</ack>`、`<speak>…</speak>` | 口头确认和最终回答。发声 payload 与尾部的有效延迟槽提供音频监督 |
| `<async_call>…</async_call>` | 生成工具名和参数的 JSON。闭合时启动异步任务 |
| `<think>…</think>` | 生成不播放的后台文本 |
| `<tool_result>…</tool_result>`、`<user_interrupt>…</user_interrupt>` | 运行时注入工具结果或新一段用户语音，训练时屏蔽对应的预测目标 |
| `<audio_tail>`、`<idle>` | 刷完当前发声段的延迟码，以及标记这一轮交互结束 |

`ByteTokenizer.encode(..., specials=False)` 按字面编码 payload。即便外部 JSON 字符串包含 `<idle>`，它也只占普通的 UTF-8 字节位置。真正的控制 ID 由 `segment_tokens()` 等协议入口添加。

## 四路码本的 Delay Pattern

[`ToyRVQCodec`](../nanolive/codec.py) 为每个 UTF-8 字节生成一个含四个码的帧，四个码控制基频、两个共振峰和包络。每个码本有 `0..255` 共 256 个有效码，另设 `AUDIO_PAD=256` 和 `AUDIO_SILENCE=257`。每帧合成 320 个 16 kHz 样本，也就是 20 ms。输入 fixture 由同一查找表合成，因而可以用最近邻编码回原来的码。它模拟 RVQ 的多路离散接口，输出是合成音。

设原始音频码是 `codes[t, k]`，其中 `t` 是帧号、`k` 是码本索引。延迟变换把它写入 `delayed[t + k, k]`。四路的延迟是 0、1、2、3 步。通用函数 `apply_delay_pattern()` 输出形状 `(T + 3, 4)`，越界槽填 `AUDIO_PAD`。`undo_delay_pattern()` 从第 `k` 列的第 `k` 行起取回 `T` 个码。构建训练样本时，边缘占位码会转为静默，有外部输入的位置再转为 `-100`。

以下每行以**要预测的 token**作为时钟，骨干的输入位置在它前一位。假设发声内容只有 ASCII 字节 `A` 和 `B`。记 `A0…A3`、`B0…B3` 为两帧的有效码，`SIL` 为训练目标 `AUDIO_SILENCE`。尾 token 的编号只用于标注顺序，三个位置的 token ID 相同。

| 发声相对步 | 文本目标 | k0 | k1 | k2 | k3 | 此步结束后可以解码 |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `<speak>` | SIL | SIL | SIL | SIL | — |
| 1 | payload `A` | A0 | SIL | SIL | SIL | — |
| 2 | payload `B` | B0 | A1 | SIL | SIL | — |
| 3 | `<audio_tail>` ① | SIL | B1 | A2 | SIL | — |
| 4 | `<audio_tail>` ② | SIL | SIL | B2 | A3 | 帧 A |
| 5 | `<audio_tail>` ③ | SIL | SIL | SIL | B3 | 帧 B |
| 6 | `</speak>` | SIL | SIL | SIL | SIL | — |

`<ack>` 采用同样的对齐方式。下表是另一段独立的思考序列，用来对比监督目标。**静默不变量**是所有受监督的有效音频码都必须落在 `ack` 或 `speak` 内按延迟规则启用的槽上。其他受监督槽的目标为静默。外部输入槽则完全屏蔽。

| 文本目标或实际注入内容 | k0 | k1 | k2 | k3 |
| --- | --- | --- | --- | --- |
| `<think>` | SIL | SIL | SIL | SIL |
| 思考 payload 的任一字节 | SIL | SIL | SIL | SIL |
| `</think>` | SIL | SIL | SIL | SIL |
| 外部注入的 `<tool_result>…</tool_result>` | MASK | MASK | MASK | MASK |

推理时，`LiveSession` 只为发声段的 payload 和 tail 调用音频深度头，把当前时间步中未启用的码本槽直接设为静默。长度为 4 的队列装满后，从四个依次延后的行各取一个码，拼出同一帧并提交解码。`<think>`、`<async_call>` 和注入事件不会产生待播帧。可以用[对齐示例](../examples/inspect_delay_pattern.py)观察真实的训练张量。语音和文本并行生成可参照 [Mini-Omni 论文](https://openreview.net/pdf?id=5GwEMXzBOP)，延迟码本与时间／深度分解可参照 [Moshi 论文](https://arxiv.org/abs/2410.00037)。

## 为什么逐块 AudioAdapter 与整段计算等价

`AudioFrontend` 每次接收 80 ms 单声道 PCM，也就是 1,280 个 16 kHz 样本。FFT 窗长 512，hop 为 80，跨块保留前次末尾的 `512 - 80 = 432` 个样本。首块用零初始化这段历史。每块输出 `1280 / 80 = 16` 帧、每帧 64 维的 log-Mel。下一块的第一帧接着上块最后一帧推进一个 hop。训练和会话都把末块补齐到 1,280 个样本，因此比较逐块与批量结果时使用同一份尾部补零。

AudioAdapter 用两层无 padding 的 `Conv1d(kernel_size=2, stride=2)`。假设 `x` 是 Mel 帧序列，忽略通道索引：

```text
u[j] = GELU(conv1(x[2j], x[2j+1]))
v[i] = conv2(u[2i], u[2i+1])
z[i] = MLP(RMSNorm(v[i]))
```

`z[i]` 只依赖 `x[4i : 4i+4]`。16 帧恰好分成四个完整的窗口，边界处无跨块依赖。RMSNorm 和 MLP 逐位置处理，也不会引入跨块依赖。因此只要 Mel 块边界对齐到 4 帧，用 `adapter` 处理各块再按时间拼接，与把同一帧序列一次传给 `adapter` 在数学上等价。浮点实现按容差验证。若将来修改 chunk 大小或卷积步幅，要重新检查窗口对齐，必要时保留余帧和卷积状态。

## 时间骨干与增量 KVCache

[`model.py`](../nanolive/model.py) 的时间骨干由 pre-norm Transformer blocks 组成。训练用 `audio_positions` 把离散占位处的 embedding 换成 AudioAdapter 输出。推理直接用连续 embedding 做多位置 prefill。两种输入共享位置、注意力与缓存。

- **RoPE** 在每个位置旋转 query 和 key。新位置从 `cache.length` 递增；工具结果或新音频注入时也继续使用同一组绝对位置。
- **Grouped-Query Attention（GQA）** 让多组 query 共享较少的 key/value heads。例如 `small` 有 6 个 query heads、3 个 KV heads，缓存保存 3 路 K/V。计算调用 PyTorch 的 scaled dot-product attention。
- **SwiGLU** 把前馈投影分成 gate 和 value，计算 `down(silu(gate) * value)`。注意力与前馈各自先做 RMSNorm，然后走残差连接。
- **KVCache** 每层沿时间维追加新的 K/V，已经旋转过的旧 key 直接复用。空缓存的多位置输入走标准因果 mask。已有缓存的单步查询看得到所有现有 key；多位置 prefill 使用 `key_position <= query_position`，既能访问完整历史，也能屏蔽当前块中未来的位置。

[测试](../tests/test_nanolive.py) 把文本、分块音频、工具结果 prefill 和单 token decode 混合起来，比较整段与增量前向的隐状态、文本 logits 和音频 logits，FP32 的绝对容差为 `1e-4`。当前缓存使用拼接，代码直接展示了增长方式；长会话会持续占用更多缓存并产生拼接开销。

## 两层因果 DepthAudioHead

在一行训练张量上，令 `h_t` 为读到输入 `x_t` 后的骨干输出，`y_t` 为下一 token 目标。头部先投影 `[h_t ; embedding(y_t)]`，将条件向量广播到四个深度位置，再加上学习到的码本位置向量。深度 0 的反馈为零；深度 `k > 0` 的输入包含本行前一码本的 embedding。两层因果 Transformer 让第 `k` 路只依赖条件和已有的 `0..k-1` 路。每个深度有自己的输出投影，输出形状为 `(B, T, 4, 258)`。

训练以 teacher forcing 一次算出四路 logits。推理先选 `y_t`，再按深度依次生成有效码，最后才把 `y_t` 写入时间骨干。这里的深度因果关系发生在**同一延迟时间步**；这一步的四路有效码可能属于不同的原始 PCM 帧。时间骨干接收文本和用户音频 embedding，生成的助手音频码只在深度头内反馈。这种把长序列交给时间骨干、把同一步的短码本序列交给深度模块的分工来自 [RQ-Transformer](https://arxiv.org/abs/2203.01941)，音频领域可对照 [Moshi](https://arxiv.org/abs/2410.00037)。

## 会话如何推进

[`LiveSession`](../nanolive/stream_infer.py) 起初处于 `IDLE`。`run(pcm)` 接受单声道 Tensor 或异步 PCM 分块迭代器，开始时进入 `IN_PROGRESS`，等待本轮输入结束后进入生成。工具调用关闭时用 `asyncio.Task` 执行 handler，生成器仍可继续吐出 `<think>`。到达段边界时，如果结果还没到，生成器会等待；结果到达后把 `<tool_result>` 和 JSON 一次预填进缓存。内置天气、航班、日历、乘法、股价工具都使用本地 fixture 和模拟延时。

在生成或播放阶段，事件处理器可以通过 `session.interrupt(pcm)` 插入下一段用户语音。会话取消挂起的工具，清理仍在排队的帧，记录已经播放的 PCM，再向当前缓存追加 `<user_interrupt><user_audio>…</user_audio></user_interrupt>`。成功生成 `<idle>` 并等待队列排空后，`on_event` 收到 `IDLE`，回调可以观察状态和事件位置。`on_audio` 接收待播放 PCM；内置播放器用按采样数计时的异步队列模拟播放。自定义 handler 和允许的工具名可随构造器传入，参考[自定义工具示例](../examples/custom_tool_session.py)。公开 API 的交互参照见 [Gemini Live 异步调用](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling)和 [GPT-Live 后台委派](https://developers.openai.com/api/docs/guides/live)。
