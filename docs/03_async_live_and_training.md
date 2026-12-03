# 第 3 课：后台思考、非阻塞工具、打断与训练

[← 上一课：延迟错位与双轴模型](02_model_and_timing.md) · [中文首页](../README_CN.md) · [下一课：Stage 2 真人语音 →](04_stage2_real_speech.md)

> **承接上一课**：我们已经建好了一个支持流式音文输入、双轴并行发声、增量 `KVCache` 的模型骨架。  
> **本课要解决的问题**：怎么把“先安抚不冷场、后台静默思考、异步调工具、被打断立刻刹车”直接训进模型权重，并在运行时跑成一条活的异步会话？  
> **对应源码**：[`nanolive/dataset.py`](../nanolive/dataset.py)、[`nanolive/train.py`](../nanolive/train.py)、[`nanolive/stream_infer.py`](../nanolive/stream_infer.py) 与 [`examples/custom_tool_session.py`](../examples/custom_tool_session.py)

---

## 1. 用控制符把实时状态机写进一条因果序列

商业 Live API（如 Gemini 4 Live 与 GPT-Live）最核心的体验，是复杂任务不会造成“死寂冷场”。`nano-live` 不靠外部写死的 `if/else` 控制流程，而是用一组显式控制符把整套交互编进模型的统一因果序列：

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
   └── 打断路径： 随时注入 <user_interrupt><user_audio>新语音</user_audio></user_interrupt>
                 ──► 取消旧工具 + 清待播队列 ──► 模型立刻放弃旧任务，转向新需求！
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

默认生成 **2,400 条训练样本** + **240 条留出验证样本**（中英文交替），每 20 条按 `5 : 7 : 4 : 4` 覆盖四类行为：

| 场景 | 占比 | 序列轨迹（方括号为外部注入） | 教模型学会的核心行为 |
| :--- | ---: | :--- | :--- |
| **`direct`（直接快答）** | 25% | `[用户语音]` → `<speak>` → `<idle>` | 简单加法或问候，**直接开口**，不要画蛇添足查工具 |
| **`async`（异步工具）** | 35% | `[用户语音]` → `<ack>` → `<async_call>` → `<think>` → `[tool_result]` → `<think>` → `<speak>` → `<idle>` | 先安抚再静音调工具思考，等结果注入后再播报 |
| **`chain`（多步链式）** | 20% | 首轮查询返回后 → `<think>` → **第二次 `<async_call>`（引用首次返回值做乘法）** → `[tool_result_2]` → `<think>` → `<speak>` → `<idle>` | 多步异步工具编排与中间状态传递 |
| **`interrupt`（中途打断）** | 20% | `[语音 A]` → `<ack>` → `<async_call(A)>` → `aborted_think` → **`[打断语音 B]`** → `<ack>` → `<async_call(B)>` → `<think>` → `[结果 B]` → `<think>` → `<speak(B)>` → `<idle>` | 被插嘴时果断弃 A 转 B，绝不混入旧任务结果 |

> **关键点**：所有用户提问和打断语音都先由 `ToyRVQCodec.synthesize()` 合成真实 16 kHz PCM，再由 `AudioFrontend` 转成连续 log-Mel 张量送入模型。模型从未看过提问文字，必须**真从声学特征里听懂实体、日期和数字**。

### 三个防止“假收敛”的关键设计
1. **零歧义意图分离**：`direct` 严格限定为问候与小数字加法（`a + b`），而乘法（`a * b`）以及天气、航班、日历、股价**永远走 `<ack> + <async_call>`**。两类提示词零交集，消除模型“到底该直答还是查工具”的困惑。
2. **`(entity, slot)` 组合泛化留出**：8 个实体 × 24 个槽位共 192 种组合，按 `(7e + 3s) % 5 == 0` 切出 38 种组合作为验证集。单个实体和单个日期在训练集都出现过，但**验证集的具体组合从未同时出现**——逼迫模型真正组合声学语义，而非背诵整句波形。
3. **`aborted_think` 原始字节随机截断**：将思考文本编为 UTF-8 原始字节后，均匀随机截取前 `1..N` 个字节（刻意省略 `</think>`，哪怕停在一个汉字 UTF-8 字节中间）紧接 `<user_interrupt>`。这样无论真实打断发生在思考的第几毫秒，模型都见过、都能稳稳切换。

---

## 3. Loss 掩码、三合一联合损失与三大 Live 指标（`nanolive/train.py`）

输入取 `tokens[:-1]`，目标取 `tokens[1:]`（文本、4 路延迟音频、思考标记同步右移 1 位）。

* **Loss 掩码（`-100`）**：`<user_audio>`、`<tool_result>`、`<user_interrupt>` 以及 Batch 补齐的 `<pad>` 位置，文本与音频目标全部置 `-100`——这些外部输入只用来提供上下文，不强迫模型预测外部世界。
* **三合一联合损失**：
  ```text
  total_loss = text_loss
             + 1.00 * audio_loss      (仅在活跃音频码 0..255 上求平均)
             + 0.25 * silence_loss    (仅在目标为 AUDIO_SILENCE 的位置上求平均)
  ```
  之所以把 `silence_loss` 独立出来单独归一化，是因为一条序列里静音位远多于发声位；分开加权既能防止活跃声学码梯度被稀释，又能强约束模型在思考时保持静默。

### 必看的三个 Live 专项验证指标

| 日志指标 | 衡量什么 | 工程意义 |
| :--- | :--- | :--- |
| **`control_token_acc`** | `<ack>` / `<async_call>` / `<think>` / `<speak>` / `<idle>` 五类状态起点的 Top-1 准确率 | 模型是否学懂了直答/查工具切换与完整协议节奏 |
| **`think_silence_acc`** | `<think>` 和 `<async_call>` 区间内，4 路音频头准确输出 `AUDIO_SILENCE` 的比例 | 不接近 100% 就说明模型在“思考时漏音/嘟囔” |
| **`speak_active_acc`** | `<ack>` 和 `<speak>` 有效发声槽位内，4 路音频头输出 `0..255` 活跃码的比例 | 防止模型偷懒陷入“全程哑巴模式” |

训练脚本在 RTX 4090 上默认开启 **CUDA BF16**、**AdamW (fused)**、线性 Warmup + 余弦衰减学习率、梯度裁剪（1.0），并用有界惰性内存缓存（2,400 条样本仅占约 121 MiB 内存）把 DataLoader 吞吐提升约 20 倍。

---

## 4. `LiveSession` 异步运行时：让模型真正“活”起来（`nanolive/stream_infer.py`）

训练好权重只是前半段，[`LiveSession`](../nanolive/stream_infer.py) 用一个干净的 `asyncio` 事件循环把模型接入真实时间流：

1. **状态机对齐 Gemini Live API**：调用 `await session.run(pcm)` 时，`interaction_status` 变为 `IN_PROGRESS`；只有模型生成 `<idle>` **并且**异步播放队列把最后一段音频全部播完后，状态才回到 `IDLE`。
2. **真并发 `NON_BLOCKING` 工具**：生成完 `</async_call>` 后立即 `asyncio.create_task()` 派发工具，生成循环**绝不阻塞**，马上接着生成 `<think>`；工具结束时通过 `asyncio.Event` 唤醒循环，在协议边界把 `<tool_result>` 预填进同一个 `KVCache`。
3. **中途打断（Barge-in）**：任何外部事件调用 `session.interrupt(new_pcm)`，主循环立刻：
   * `cancel()` 所有未完成的后台工具任务（防止旧结果污染新对话）；
   * 清空待播队列并精准截断正在播放的那一帧（仅保留已播出的采样点）；
   * 向同一个 `KVCache` 写入 `<user_interrupt><user_audio>新语音</user_audio></user_interrupt>`，重置本轮局部状态后立刻继续生成。

> **动手体验**：运行 `python examples/custom_tool_session.py`，亲眼看一遍 `IDLE → IN_PROGRESS → ASYNC_CALL → THINK → INTERRUPT & TOOL CANCELLED → SPEAK → IDLE` 的完整时间线。

---

### 留给最后一课的问题

到这里，你已经用 ~1,150 行代码打通了一个小型 Live Model 从声学编码、延迟错位、双轴建模到异步训练与流式打断的完整闭环。  
**最后一个问题**：如果要把这套教学骨架变成**能听懂你对着麦克风说真话、用自然人声回复你**的 RTX 4090 实战模型，具体要换哪几个零件、分几步微调？

👉 继续阅读：**[第 4 课：Stage 2 — 在单卡 4090 上升级为真人语音模型](04_stage2_real_speech.md)**
