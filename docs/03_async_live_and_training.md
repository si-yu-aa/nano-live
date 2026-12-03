# 第 3 课：后台思考、非阻塞工具、打断与训练

[← 上一课：延迟错位与双轴模型](02_model_and_timing.md) · [中文首页](../README_CN.md) · [下一课：Stage 2 真人语音 →](04_stage2_real_speech.md)

> **承接上一课**：我们已经建好了一个支持流式音文输入、双轴并行发声、增量 `KVCache` 的模型骨架。  
> **本课要解决的问题**：怎么把“先安抚不冷场、后台静默思考、异步调工具、被打断立刻刹车”直接训进模型权重，并在运行时跑成一条活的异步会话？  
> **对应源码**：[`nanolive/dataset.py`](../nanolive/dataset.py)、[`nanolive/train.py`](../nanolive/train.py)、[`nanolive/stream_infer.py`](../nanolive/stream_infer.py) 与 [`examples/custom_tool_session.py`](../examples/custom_tool_session.py)

---

## 1. 用控制符把实时状态机写进一条因果序列

以公开 Live API（Gemini Live、GPT-Live）的产品交互语义为参照、并结合开放文献的异步与打断机制，`nano-live` 自行定义了一组教学用显式控制符，把轮内实时状态机编进统一因果序列——让**模型权重学习状态与内容生成**，同时由运行时 `LiveSession` 施加协议边界约束、异步工具调度与协作式打断恢复：

```text
[用户语音]    <user_audio> 连续 Mel 向量 </user_audio>             (外部输入，Loss 屏蔽)
[🔊 即时安抚]  <ack> 我来查一下。 </ack>                           (音频激活！亚秒级先开口)
[⚙️ 非阻塞调]  <async_call> {"name":"search_flights",...} </async_call>
                                                                   (强制静音！后台起 asyncio.Task)
[🤫 后台思考]  <think> 核对查询条件。...                           (强制静音！工具跑着，模型想着)
   ├── 正常路径： </think> ──► 后台工具返回，热注入 <tool_result>{...}</tool_result>
   │             ──► <think> 把结果说清楚。 </think>               (静音整合结果)
   │             ──► <speak> CA104飞273分钟。 </speak>             (音频激活！播报最终结果)
   │             ──► <idle>                                        (播完回归 IDLE)
   │
   └── 打断路径： 活跃轮内调用 session.interrupt(new_pcm) 登记请求并唤醒循环
                 ──► 协作取消旧工具(cancel+gather) + 清待播队列 ──► 预填 <user_interrupt><user_audio>新语音</user_audio></user_interrupt> ──► 丢弃旧待注入结果，转向新需求！
```

---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/nanolive_timeline.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../assets/nanolive_timeline.light.png">
    <img alt="Synchronized Multi-Stream RVQ Delay and Barge-In Timeline" src="../assets/nanolive_timeline.light.png" width="100%">
  </picture>
</p>

## 2. 四类合成训练场景与三大防坑设计（`nanolive/dataset.py`）

默认按索引与随机种子从各自组合池生成 **2,400 条训练 episode** + **240 条留出验证 episode**（每 20 条中英文各半，块边界可能出现连续同语种），每 20 条按 `5 : 7 : 4 : 4` 覆盖四类行为：

| 场景 | 占比 | 序列轨迹（方括号为外部注入） | 教模型学会的核心行为 |
| :--- | ---: | :--- | :--- |
| **`direct`（直接快答）** | 25% | `[用户语音]` → `<speak>` → `<idle>` | 简单加法或问候，**直接开口**，不要画蛇添足查工具 |
| **`async`（异步工具）** | 35% | `[用户语音]` → `<ack>` → `<async_call>` → `<think>` → `[tool_result]` → `<think>` → `<speak>` → `<idle>` | 先安抚再静音调工具思考，等结果注入后再播报 |
| **`chain`（多步链式）** | 20% | 首轮查询返回后 → `<think>` → **第二次 `<async_call>`（引用首次返回值做乘法）** → `[tool_result_2]` → `<think>` → `<speak>` → `<idle>` | 多步异步工具编排与中间状态传递 |
| **`interrupt`（中途打断）** | 20% | `[语音 A]` → `<ack>` → `<async_call(A)>` → `aborted_think` → **`[打断语音 B]`** → `<ack>` → `<async_call(B)>` → `<think>` → `[结果 B]` → `<think>` → `<speak(B)>` → `<idle>` | 被插嘴时果断弃 A 转 B，绝不混入旧任务结果 |

> **关键点**：所有用户提问和打断语音都先由 `ToyRVQCodec.synthesize()` 合成真实 16 kHz PCM，再由 `AudioFrontend` 转成连续 log-Mel 张量送入模型。模型从未看过提问文字，必须**真从声学特征里听懂实体、日期和数字**。

### 三个防止“假收敛”的关键设计
1. **零歧义意图分离**：`direct` 严格限定为问候与小数字加法（`a + b`），而乘法（`a * b`）以及天气、航班、日历、股价**永远走 `<ack> + <async_call>`**。两类提示词零交集，消除模型“到底该直答还是查工具”的困惑。
2. **`(entity, slot)` 组合泛化留出**：8 个实体 × 24 个槽位共 192 种组合，按 `(7e + 3s) % 5 == 0` 精确命中 **39 种组合**作为验证集，其余 **153 种组合**作为训练集。单个实体和单个槽位在两边都出现，但验证集的具体组合从未在训练中同时出现——测试模型对声学实体与参数的组合泛化。
3. **`aborted_think` 原始字节随机截断**：将思考文本编为 UTF-8 原始字节后，均匀随机截取前 `1..N` 个字节（刻意省略 `</think>`，哪怕停在一个汉字的 UTF-8 字节中间）紧接 `<user_interrupt>`。注意训练数据只合成 `<think>` 中途打断（运行时测试中另覆盖了发声中途打断的缓冲丢弃逻辑）。

---

## 3. Loss 掩码、三合一联合损失与三大 Live 指标（`nanolive/train.py`）

输入取 `tokens[:-1]`，目标取 `tokens[1:]`（位置 `t` 预测原序列位置 `t+1` 的文本、4 路延迟音频与思考标记）。

* **Loss 掩码（`-100`）**：`<user_audio>`、`<tool_result>`、`<user_interrupt>` 以及 Batch 补齐的 `<pad>` 位置，文本与音频目标全部置 `-100`——这些外部输入只用来提供上下文，不强迫模型预测外部世界。
* **三合一联合损失**：
  ```text
  total_loss = text_loss
             + 1.00 * audio_loss      (仅在活跃音频码 0..255 上求平均)
             + 0.25 * silence_loss    (仅在目标为 AUDIO_SILENCE 的位置上求平均)
  ```
  之所以把 `silence_loss` 独立出来单独归一化，是因为一条序列里静音位远多于发声位；分开加权既能防止活跃声学码梯度被稀释，又能强约束模型在思考时保持静默。

### 必看的三个 Live 专项验证指标

| 日志指标 | 精确计算口径（验证集 Teacher Forcing 原始 Logits） | 工程意义与局限 |
| :--- | :--- | :--- |
| **`control_token_acc`** | `<ack>` / `<async_call>` / `<think>` / `<speak>` / `<idle>` 五类目标位置合计的原始 logits Top-1 准确率 | 反映状态起点决策能力；不单独覆盖闭合标签、JSON 合法性与整轮自由完成率 |
| **`think_silence_acc`** | `<think>` 与 `<async_call>` 非掩码区间内，4 路音频头原始 logits argmax 等于 `AUDIO_SILENCE` 的比例 | 反映**模型权重**是否学会静默分类（运行时静默段本身不调用音频头，故低分不代表运行时直接漏音） |
| **`speak_active_acc`** | `<ack>` 与 `<speak>` 有效发声槽位内，4 路音频头 argmax 落入 `0..255` 活跃区间的比例 | 检验模型是否避免陷入“全静音输出”；不代表选对具体码本或合成清晰度 |

训练脚本在 CUDA 上默认开启 **BF16 autocast**、**fused AdamW**、线性 Warmup + 余弦衰减学习率、梯度裁剪（1.0），并启用有界惰性 episode 缓存（默认 2,400 条训练样本张量载荷约 **109.62 MiB**，避免多 Epoch 重复合成 Mel）。注：日志中的 `tok_per_sec` 按矩形 Batch（含 padding）计数，且包含验证步耗时；`peak_cuda_mb` 为 CUDA 已分配显存峰值（MiB）。

---

## 4. `LiveSession` 异步运行时：让模型真正“活”起来（`nanolive/stream_infer.py`）

训练好权重只是前半段，[`LiveSession`](../nanolive/stream_infer.py) 用一个干净的 `asyncio` 事件循环把模型接入真实时间流：

1. **类 Gemini Live 的生命周期状态机**：`await session.run(pcm)` 先读完本轮输入再进入生成循环，期间 `interaction_status` 保持 `IN_PROGRESS`；模型写出 `<idle>` 后仍会等待异步播放队列排空，清理完毕后才置为 `IDLE` 并发出 `IDLE` 事件（异常失败时同样复位状态并回滚本轮缓存与历史）。
2. **重叠执行的 `NON_BLOCKING` 工具**：选中 `</async_call>` 时通过 `asyncio.create_task()` 派发模拟工具，随后主循环继续生成 `<think>` 与工具网络延迟重叠（若思考先结束而工具尚未完成，生成协程会在段边界 `await` 等待结果）；工具即便在 `<think>` 内提前完成，也等到闭合 `</think>` 的段边界再经主干预填 `<tool_result>` 追加各层 K/V。注意链式工具依次执行，不会在旧结果入账前发下一个调用。
3. **协作式打断（Barge-in）**：活跃轮次内调用 `session.interrupt(new_pcm)` 登记最新打断并唤醒生成循环；在下一个循环检查点，运行时按严格顺序执行：
   * 协作取消所有在途工具并 `await asyncio.gather()` 等待退出（丢弃旧的待注入结果）；
   * 取消并重启内部播放协程以清空待播 PCM 队列（`_play()` 把整帧交给 `on_audio` 后按经过时间估算已播采样用于返回与 `save_wav()`，若接真实外部播放器需由外部端自行停播已送出的当前帧）；
   * 经主干预填 `<user_interrupt><user_audio>`、让新 PCM 走 `AudioFrontend → AudioAdapter`、再预填 `</user_audio></user_interrupt>`，保留此前已入账的上下文历史并重置本轮局部状态后转向新需求。

> **动手体验**：运行 `python examples/custom_tool_session.py`，亲眼看一遍 `IDLE → IN_PROGRESS → ASYNC_CALL → THINK → INTERRUPT & TOOL CANCELLED → SPEAK → IDLE` 的完整时间线。

---

## 5. 技术来源与开源文献对照

`nano-live` 的时间轴 / 深度轴分解参考 [RQ-Transformer](https://arxiv.org/abs/2203.01941) 与 [Moshi](https://arxiv.org/abs/2410.00037)，逐码本错位延迟与 [Mini-Omni](https://arxiv.org/abs/2408.16725) 的延迟并行思路相近。本课的异步工具与打断体验以公开 Live API（[Gemini Live](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling)、[GPT-Live](https://developers.openai.com/api/docs/guides/live)）为**产品语义参照**——由于两大商业模型闭源且未公开内部协议，本仓库的 `<ack>` / `<async_call>` / `<think>` / `<tool_result>` 段落语法、`AUDIO_SILENCE` 监督、`aborted_think` UTF-8 字节随机截断以及 `LiveSession` 协作式取消均属本项目的教学实现。

在开放学术界与开源社区中，每项核心机制都有可核查的一手文献对照：

| 本课机制 | 可核查的开放文献 | 本仓库 Stage 1 边界 |
| :--- | :--- | :--- |
| **先口头安抚再调工具** | [LUCY (arXiv:2501.16327)](https://arxiv.org/abs/2501.16327) | `<ack>` 发声、`<async_call>` 静音承载调用、`<speak>` 播报结果 |
| **静默思考与静音监督** | [Think while Listening (arXiv:2510.07497)](https://arxiv.org/abs/2510.07497) | `<think>` 具独立 `AUDIO_SILENCE` 监督、推理跳过音频头；本地思考在本轮输入收完后启动 |
| **异步返回与文本预填** | [MoshiRAG (arXiv:2604.12928)](https://arxiv.org/abs/2604.12928) · [Context Spanning (arXiv:2609.33443)](https://arxiv.org/abs/2609.33443) | 工具协程与 `<think>` 重叠；`<tool_result>` 在段边界预填 KV 且屏蔽 loss |
| **打断截断与分路取消** | [DuplexOmni (arXiv:2606.09186)](https://arxiv.org/abs/2606.09186) · [DuplexCascade (arXiv:2603.09180)](https://arxiv.org/abs/2603.09180) | `aborted_think` 用随机字节前缀模拟未闭合思考；`LiveSession.interrupt()` 由外部调用方显式触发 |

> **想深入了解 2024–2026 各大标志性 Live Models（Moshi、MiniCPM-o 4.5 / LWS、Thinking Machines 200 ms Micro-Turns、NVIDIA VoiceChat-11B、Qwen3-Omni / DuplexOmni 等）如何实现原生连续全双工与前后台双脑协同？**  
> 👉 阅读源码级解剖专栏：**[Live Models 标志性工作深度拆解（`docs/deep_dives/`）](deep_dives/README.md)**

---

### 留给最后一课的问题

到这里，你已经用 ~1,150 行代码打通了一个小型 Live Model 从声学编码、延迟错位、双轴建模到异步训练与流式打断的完整闭环。  
**最后一个问题**：如果要把这套教学骨架变成**能听懂你对着麦克风说真话、用自然人声回复你**的 RTX 4090 实战模型，具体要换哪几个零件、分几步微调？

👉 继续阅读：**[第 4 课：Stage 2 — 在单卡 4090 上升级为真人语音模型](04_stage2_real_speech.md)**
