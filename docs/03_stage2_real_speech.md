# 第三课（进阶）：Stage 2 真人语音微调升级路线图

[中文首页](../README_CN.md) · [第一课：架构与时序](01_architecture.md) · [第二课：训练与评估](02_training_and_eval.md)

在 Stage 1（也就是当前仓库代码）里，你已经用 `ToyRVQCodec` + 21M 微型主干，在几分钟内吃透并验证了端到端 Live Model 的全部核心原理。

如果你打算在手头的 **单卡 RTX 4090（24 GB）** 上更进一步，把它升级成一个**能听懂真人麦克风、用自然人声开口回复、还能边聊边后台思考调工具的实战版小 Live Model**，不需要推翻重写——你只需要沿着预留好的接口，做**三处核心零件替换 + 三阶段微调**。

---

## 整体替换对照图

| 组件 | Stage 1（当前教学内核） | Stage 2（4090 真人语音实战版） | 代码改动范围 |
| :--- | :--- | :--- | :--- |
| **听（Audio Input）** | 因果 log-Mel + 2 层 `Conv1d` `AudioAdapter` | 冻结 **Whisper-small / Whisper-tiny Encoder** + 2 层 MLP 投影器 | 替换 `AudioFrontend` + `AudioAdapter` |
| **大脑（Backbone）** | 从零初始化的 12 层 21M Transformer + 275 字节词表 | 开源 **Qwen3-0.6B / Qwen2.5-0.5B** + LoRA + 新增 19 个 Live 控制 Token | 替换 `NanoLiveModel.backbone` & Tokenizer |
| **说（Audio Output）** | 4 路确定性 `ToyRVQCodec`（谐波合成音） | 开源 **SNAC (24 kHz)** 或 **Mimi (12.5 Hz)** 神经声学编解码器 | 继承 `BaseAudioCodec` 实现真实 `encode/decode` |
| **实时会话引擎** | `nanolive/stream_infer.py`（`LiveSession`） | **核心状态机直接复用！** 仅把模拟播放队列替换为真实麦克风/扬声器流（如 `sounddevice` 或 WebSocket） | 几乎零改架构 |

---

## 第一步：把“耳朵”换成流式 Whisper Encoder

Whisper 原生是面向 30 秒整段音频设计的，直接套到实时语音里会卡死。流式化的实用工程做法：

1. **左滑窗 + 右侧微上下文（Chunked Streaming）**：
   * 保留左侧约 2–4 秒的历史上下文作为滑动缓存，每次只把新到的 160–320 ms 音频和少量右侧前瞻（如 80–160 ms）送进冻结的 Whisper Encoder；
   * 只截取对应“新到时段”的输出隐状态帧（裁掉左侧重叠区和右侧前瞻区），再按 2× 或 4× 下采样投影到 Qwen 的 `hidden_size`（例如 1024 维）。
2. **先验检查**：在接进主干前，先单独核对离线整段 Whisper 特征和分块流式特征的余弦相似度，确认分块边界没有明显失真。

---

## 第二步：把“嘴巴”换成真实神经编解码器（SNAC / Mimi）

继承 [`BaseAudioCodec`](../nanolive/codec.py) 接入真实音频 Codec 时，有两个最常见方案：

* **方案 1：Mimi（Kyutai Moshi 同款，推荐优先考虑）**
  * 特点：原生固定 **12.5 Hz（每 80 ms 一帧）**、多路 RVQ 等帧率输出，**和 `nano-live` 当前的 4 路/8 路 Delay Pattern 以及 `DepthAudioHead` 简直天作之合**，几乎只需把 `K` 改成 8、`AUDIO_VOCAB_SIZE` 改成 2048 即可无缝套用！
* **方案 2：SNAC（24 kHz，极低码率，Mini-Omni 同款）**
  * 特点：3 个码本的帧率分别是 **12 Hz / 24 Hz / 48 Hz**（每 83 ms 包含 `1 + 2 + 4 = 7` 个码本 Token）。
  * 工程适配：以每 83 ms 为一个时间步，在 `DepthAudioHead` 里将深度扩展为 7 步（`1` 个粗码 + `2` 个中码 + `4` 个细码），或以最高频 48 Hz 为时钟基准、对低频码本的空槽加掩码。
* **消除分块拼接杂音**：流式解码回 24 kHz PCM 时，保留 1–2 帧历史重叠上下文并在边缘做几毫秒的 Cross-Fade（交叉淡入淡出）。

---

## 第三步：把“大脑”换成 Qwen3-0.6B + LoRA

1. **扩充词表**：保留 Qwen 原生 Tokenizer，把我们的核心 Live 控制符（`<user_audio>`、`</user_audio>`、`<ack>`、`</ack>`、`<async_call>`、`</async_call>`、`<think>`、`</think>`、`<tool_result>`、`</tool_result>`、`<user_interrupt>`、`</user_interrupt>`、`<speak>`、`</speak>`、`<idle>`、`<audio_tail>`）注册为额外 Special Tokens，并只解冻这些新增行的 Embedding 与 LM Head 权重。
2. **冻结主体 + 挂 LoRA**：
   * 冻结 Qwen 绝大部分权重以保留原有的中英文语义与逻辑底子（避免灾难性遗忘，参考 **Freeze-Omni** 思路）；
   * 在注意力层的 `q_proj`、`k_proj`、`v_proj`、`o_proj` 挂载轻量 LoRA（起始配置：`rank=8, alpha=16, dropout=0.05`）。
3. **文本与真实语音的时钟对齐**：
   * 在真实语音里，1 秒钟人大概说 3–5 个字，但音频 Codec 要吐 12.5 帧。
   * 解决方法与 Moshi 的 **Inner Monologue** 一致：用强制对齐工具（如 WhisperX / Montreal Forced Aligner）拿到每个字词的毫秒时间戳，把文本 Token 贴在对应时刻的音频时钟步上；没有新字词、声音仍在持续拉长的步，用专门的文本占位符 `<text_pad>` 推进。

---

## 第四步：单卡 RTX 4090（24 GB）三阶段实战训练配方

为了省显存，**离线把所有音频提前抽成 Whisper 特征和 Codec 离散码存盘**，训练时 GPU 只跑投影器、LoRA 和深度头（BF16 + Gradient Checkpointing + Micro-Batch 1–2 + 梯度累积 16，24 GB 显存非常宽裕）：

| 阶段 | 训练数据与核心目标 | 解冻模块 | 起始超参与单卡 4090 预期耗时 | 验收标准 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2.1 · 听觉与发声接口对齐** | 开源中英文 ASR + TTS 配对语料（1万–5万条，如 AISHELL / LibriSpeech / 合成语音助手子集） | 仅训 **Audio Projector + 新增控制符行 + DepthAudioHead**（Qwen 主干全冻结） | `lr = 3e-4`，约 1k–3k 步（4090 约 2–6 小时） | 听觉转写词错率（CER/WER）明显下降；发声头合成 WAV 人耳可清晰听懂 |
| **Stage 2.2 · 异步工具与协议 SFT** | 5千–2万条带真实 TTS 语音的 4 类交互轨迹（直接问答 + 异步工具 + 链式工具） | 打开 **Qwen Attention LoRA** + 继续微调接口与深度头 | LoRA `lr = 1e-4`，约 2k–5k 步（4090 约 3–8 小时） | 工具 JSON 合法率 > 95%；`think_silence_acc` > 99%（思考时不漏音） |
| **Stage 2.3 · 真实打断与流式精调** | 加入不同网络返回延迟、中途随机打断（`<think>` 与 `<speak>` 双重打断）样本 | 同 Stage 2.2，减半学习率 | `lr = 5e-5`，约 500–2k 步（4090 约 1–2 小时） | 实测真人麦克风打断：旧工具 100% 取消、新问题切换无旧结果串台、TTFA 稳定亚秒级 |

---

## 推荐配合阅读的原始论文与项目

* **Mini-Omni** — 开源端到端“边听边想边说”先驱：[论文](https://openreview.net/pdf?id=5GwEMXzBOP)
* **Moshi (Kyutai)** — 时间主干 + 深度 Transformer + 延迟码本 + Inner Monologue：[论文](https://arxiv.org/abs/2410.00037)
* **Freeze-Omni** — 冻结文本 LLM 保智商、分阶段训语音适配的典范：[论文](https://arxiv.org/abs/2411.00774)
* **SNAC** — 极低码率多尺度神经音频编解码器：[GitHub](https://github.com/hubertsiuzdak/snac)
