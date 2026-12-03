# 第 4 课：进阶实战 — 在单卡 4090 上升级为真人语音模型

[← 上一课：后台思考、工具与训练](03_async_live_and_training.md) · [中文首页](../README_CN.md) · [English README](../README.md)

> **承接前三课**：在 Stage 1 里，你用 `ToyRVQCodec` + 21M 微型骨干，在几分钟内验证了端到端 Live Model 的全部核心原理。  
> **本课要解决的问题**：怎么在不推翻这套协议、双轴结构与 `LiveSession` 状态机的前提下，把它升级成**单卡 RTX 4090（24 GB）可训、能听真人语音并说自然人声**的实战版本？

---

## 1. 三个零件的无缝替换清单

| 组件 | Stage 1（当前教学内核） | Stage 2（4090 真人语音实战版） | 改动范围 |
| :--- | :--- | :--- | :--- |
| **耳朵（Audio Input）** | 因果 log-Mel + 2 层 `Conv1d` `AudioAdapter` | 冻结 **Whisper-small / tiny Encoder** + 2 层 MLP 投影器 | 替换 `AudioFrontend` + `AudioAdapter` |
| **大脑（Backbone）** | 从零初始化的 21M Transformer + 275 字节词表 | 开源 **Qwen3-0.6B / Qwen2.5-0.5B** + LoRA + 新增控制符 | 替换 `NanoLiveModel.backbone` 与 Tokenizer |
| **嘴巴（Audio Output）** | 4 路确定性 `ToyRVQCodec` | 开源 **Mimi (12.5 Hz)** 或 **SNAC (24 kHz)** 神经 Codec | 继承 [`BaseAudioCodec`](../nanolive/codec.py) 实现真实编解码 |
| **异步会话内核** | `nanolive/stream_infer.py`（`LiveSession`） | **直接复用核心状态机！** 仅把模拟播放队列接上真实麦克风/扬声器流 | 架构零改动 |

---

## 2. 替换耳朵：把 Whisper Encoder 改成流式滑窗

Whisper 原生按 30 秒整段输入设计，流式化时采用**「左历史滑窗 + 右侧微前瞻」**：
1. 维护约 2–4 秒的左侧历史缓存，每次只将新到达的 160–320 ms 语音连同少量右侧前瞻（80–160 ms）送进冻结的 Whisper Encoder；
2. 裁掉左侧重叠区与右侧前瞻区，只保留对应新时段的编码特征，再做 2× 或 4× 下采样并投影到 Qwen 的隐藏宽度；
3. 接入主干前，先对比整段离线特征与分块流式特征的余弦相似度，确认切块边界无明显漂移。

---

## 3. 替换嘴巴：继承 `BaseAudioCodec` 接入 Mimi 或 SNAC

* **首选 Mimi（Kyutai Moshi 同款）**：固定 **12.5 Hz（80 ms/帧）**、多路 RVQ 等帧率输出，与当前 `nano-live` 的等帧率 Delay Pattern 和 `DepthAudioHead` 结构完全同构——把 `K` 改为 8、`AUDIO_VOCAB_SIZE` 改为 2048 即可直接沿用。
* **备选 SNAC（24 kHz，Mini-Omni 同款）**：3 个码本帧率分别为 **12 / 24 / 48 Hz**（每 83 ms 共 `1 + 2 + 4 = 7` 个码）。只需将 `DepthAudioHead` 单步深度扩展为 7 步（或按最高帧率设有效掩码）即可适配。
* **消除拼接杂音**：分块解码还原 PCM 时保留 1–2 帧历史上下文，在块边界做几毫秒的 Cross-Fade（交叉淡入淡出）。

---

## 4. 替换大脑：Qwen3-0.6B + LoRA 与真实语音时钟对齐

1. **保留原智商（参考 Freeze-Omni 思路）**：保留 Qwen 原生 Tokenizer 和绝大部分冻结权重，避免语音微调引发语言能力退化；只解冻新增的 19 个 Live 控制符 Embedding/Head 行，并在注意力 `q_proj / k_proj / v_proj / o_proj` 挂载轻量 LoRA（起始配置 `rank=8, alpha=16, dropout=0.05`）。
2. **解决真实语音与文字速率不一致**：人 1 秒说 3–5 个字，但 Mimi 每秒要吐 12.5 帧音频。参考 Moshi 的 **Inner Monologue**，离线用强制对齐工具（WhisperX / MFA）算出每个字词的毫秒时间戳，将文本 Token 贴在对应音频时钟步上，拉长音或停顿步用 `<text_pad>` 占位推进。

---

## 5. 单卡 RTX 4090（24 GB）三阶段实战训练配方

把所有真人音频的 **Whisper 输入特征** 和 **Mimi/SNAC 离散目标码** 提前离线抽好存盘，训练时 GPU 只跑投影器、LoRA 和深度头（BF16 + Gradient Checkpointing + Micro-Batch 1–2 + 梯度累积 16，24 GB 显存游刃有余）：

| 阶段 | 数据准备 | 解冻模块 | 起始超参与单卡 4090 估算 | 验收要点 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2.1 · 声学接口对齐** | 1万–5万条中英文 ASR + TTS 配对语料 | 仅训 **Audio Projector + 新控制符行 + DepthAudioHead**（Qwen 全冻结） | `lr = 3e-4`，1k–3k 步（约 2–6 小时） | 语音听写 CER/WER 显著下降；深度头解码 WAV 人耳清晰可懂 |
| **Stage 2.2 · 异步协议 SFT** | 5千–2万条带真实 TTS 语音的直答、异步工具与链式轨迹 | 开启 **Qwen Attention LoRA** + 继续微调接口与深度头 | `lr = 1e-4`，2k–5k 步（约 3–8 小时） | 工具 JSON 合法率 > 95%；`think_silence_acc` > 99%（绝不漏音） |
| **Stage 2.3 · 流式打断精调** | 注入真实随机网络延迟与 `<think>` / `<speak>` 双重打断轨迹 | 同上，学习率减半 | `lr = 5e-5`，500–2k 步（约 1–2 小时） | 实测麦克风打断：旧工具 100% 取消、新旧结果不串台、TTFA 稳定亚秒级 |

---

## 延伸论文与开源参考

* **Mini-Omni**（开源“边听边想边说”先驱）：[论文](https://openreview.net/pdf?id=5GwEMXzBOP)
* **Moshi / Kyutai**（时间+深度双轴、Delay Pattern、Inner Monologue、Mimi Codec）：[论文](https://arxiv.org/abs/2410.00037)
* **Freeze-Omni**（冻结主干 LLM 保智商、低成本对齐语音模态）：[论文](https://arxiv.org/abs/2411.00774)
* **SNAC**（极低码率多尺度神经音频 Codec）：[GitHub](https://github.com/hubertsiuzdak/snac)
