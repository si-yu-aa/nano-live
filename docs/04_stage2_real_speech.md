# 第 4 课：进阶实战 — 在单卡 4090 上升级为真人语音模型

[← 上一课：后台思考、工具与训练](03_async_live_and_training.md) · [中文首页](../README_CN.md) · [English README](../README.md)

> **承接前三课**：在 Stage 1 里，你用 `ToyRVQCodec` + 21M 微型骨干，在几分钟内验证了端到端 Live Model 的全部核心原理。  
> **本课要解决的问题**：如何复用 Stage 1 验证过的双轴建模与异步状态机设计思路，完成向**单卡 RTX 4090（24 GB）真人语音微调版**的工程演进？
> *说明：以下为工程架构升级配方，并非零改动直插替换；需要配套改造声学适配层、时钟对齐、Tokenizer 约束与训练脚本。*

---

## 1. 核心模块升级对照清单

| 组件 | Stage 1（当前教学内核） | Stage 2（4090 真人语音实战版） | 需要配套改造的内容 |
| :--- | :--- | :--- | :--- |
| **耳朵（Audio Input）** | 因果 log-Mel + 无重叠 `Conv1d` `AudioAdapter` | 冻结 **Whisper-small / tiny Encoder** + MLP 投影器 | 流式滑窗封装 + 位置编码长度适配 + 特征投影 |
| **大脑（Backbone）** | 从零初始化的 21.0M 整模型（主干 19.5M）+ 275 字节词表 | 开源 **Qwen3-0.6B**（隐宽 1024）+ LoRA + 新增控制符 | 替换骨干与缓存接口、迁移离 `0..255` 字节假设、引入 `<text_pad>` |
| **嘴巴（Audio Output）** | 4 路确定性 `ToyRVQCodec`（20 ms/帧） | 开源 **Mimi (24 kHz, 12.5 Hz)** 或 **SNAC (24 kHz)** | 继承 [`BaseAudioCodec`](../nanolive/codec.py) 并适配帧率、词表、尾步与流式解码 |
| **异步会话内核** | `nanolive/stream_infer.py`（`LiveSession`） | 复用 `IN_PROGRESS / IDLE` 与协作打断思路 | 迁移字节约束到 Qwen Tokenizer、适配真实音频 I/O 与新时钟 |

---

## 2. 替换耳朵：把 Whisper Encoder 改成流式滑窗

OpenAI Whisper 原生编码器按固定 30 秒输入长度设计（带有位置编码长度断言）。流式化时采用**「左历史滑窗 + 新块 + 右前瞻」**：
1. 每次将 **2–4 秒左侧历史 + 新到的 160–320 ms 语音块 + 80–160 ms 右侧前瞻** 拼接后送入冻结的 Whisper Encoder（需按所选实现做补齐/裁剪或改写位置编码切片）；
2. 裁掉左侧重叠区与右侧前瞻区，只保留对应新时段的编码特征，再做下采样并投影到 Qwen3-0.6B 的 `hidden_size = 1024`；
3. 接入主干前，先对比整段离线特征与分块流式特征的余弦相似度，确认切块边界无明显漂移。

---

## 3. 替换嘴巴：继承 `BaseAudioCodec` 接入 Mimi 或 SNAC

* **选项 1 · Mimi（Kyutai Moshi 同款）**：**24 kHz 采样率、固定 12.5 Hz（80 ms/帧）**、8 路 RVQ 等帧率、单码本词表 **2048**。注意：Toy 每帧 20 ms（16 kHz），切到 Mimi 需同步修改采样率/播放计时、音频文本时钟对齐、以及延迟策略（Moshi 论文采用语义码与其余声学码的分组延迟；若沿用本仓库逐码本 1 步阶梯，`K = 8` 需 7 个 `<audio_tail>` 尾步）。
* **选项 2 · SNAC（24 kHz，Mini-Omni 同款）**：3 个多速率码本，按官方 512 样本基础步幅与 `[4, 2, 1]` 步幅，精确帧率为 **11.71875 / 23.4375 / 46.875 Hz**（每组 **85.33 ms** 包含 `1 + 2 + 4 = 7` 个码，每码本词表 **4,096**）。除扩展深度头外，还需在编解码适配层将 7 个槽重组为 3 条不同长度的张量流交给 `snac.decode(List[Tensor])`，并重新定义多速率掩码与播放时钟。
* **消除拼接杂音**：分块解码还原 PCM 时保留 1–2 帧历史上下文，在块边界做几毫秒的 Cross-Fade（交叉淡入淡出）。

---

## 4. 替换大脑：Qwen3-0.6B + LoRA 与真实语音时钟对齐

1. **保留原智商与权重绑定（参考 Freeze-Omni 思路）**：Qwen3-0.6B 隐宽为 `1024` 且输入/输出词嵌入权重绑定。保留其原生 Tokenizer 与绝大部分冻结权重，仅为新增的 Live 控制符与 `<text_pad>` 保留可训练行（维持原有权重绑定关系），并在注意力层挂载轻量 LoRA（起始配置 `rank=8, alpha=16, dropout=0.05`）。
2. **迁移运行时约束与时钟对齐**：当前 `LiveSession` 依赖 `0..255` 字节集合、`bytearray` 拼接与本仓库的 `KVCache` 接口，切换 Qwen 后需同步迁移到 Qwen Tokenizer 的允许集合、缓存接口与按 token 边界截断。同时，因真人口语与 12.5 Hz 音频帧速率不同，需参考 Moshi 的 **Inner Monologue** 用强制对齐工具（WhisperX / MFA）把字词贴到对应音频时钟步，并用 `<text_pad>` 推进拉长音与停顿步。

---

## 5. 单卡 RTX 4090（24 GB）三阶段实战训练配方

建议离线把 **Whisper 输入特征** 和 **Mimi/SNAC 离散目标码** 提前抽好存盘，训练时 GPU 仅更新投影器、新增控制符行、LoRA 与深度头（现有 `train.py` 仅初始化 Stage 1 模型，Stage 2 需独立适配脚本）。以下为单卡 24 GB（BF16 + Gradient Checkpointing + Micro-Batch 1–2 + 梯度累积 16）的**起始实验配方与验收目标**（实际显存占用、耗时与达标阈值需按真实数据长度实测校准）：

| 阶段 | 数据准备 | 解冻模块 | 起始超参配方（待实测校准） | 建议验收维度（区分模型指标与端到端行为） |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 2.1 · 声学接口对齐** | 授权中英文 ASR + TTS 配对语料 | 仅训 **Audio Projector + 新控制符行 + DepthAudioHead**（Qwen 主体冻结） | `lr = 3e-4`，起始 1k–3k 步 | 离线 vs 分块语音转写 CER/WER；参考码与预测码解码的人工试听可懂度 |
| **Stage 2.2 · 异步协议 SFT** | 真人/TTS 语音构造的直答、异步工具与链式轨迹 | 开启 **Qwen Attention LoRA** + 继续微调接口与深度头 | `lr = 1e-4`，起始 2k–5k 步 | 模型指标：`think_silence_acc`、工具 JSON 合法率与参数匹配率；端到端：自由生成音频可懂度 |
| **Stage 2.3 · 流式打断精调** | 注入随机工具延迟与 `<think>` / `<speak>` 双重打断轨迹 | 同上，学习率减半 | `lr = 5e-5`，起始 500–2k 步 | 端到端留出会话回放：自主完成率、TTFA（分别记录末样本到首播与提交到首播）、旧工具取消与残留音频时长 |

---

## 延伸论文与开源参考

* **Mini-Omni**（开源“边听边想边说”先驱）：[论文](https://openreview.net/pdf?id=5GwEMXzBOP)
* **Moshi / Kyutai**（时间+深度双轴、Delay Pattern、Inner Monologue、Mimi Codec）：[论文](https://arxiv.org/abs/2410.00037)
* **Freeze-Omni**（冻结主干 LLM 保智商、低成本对齐语音模态）：[论文](https://arxiv.org/abs/2411.00774)
* **SNAC**（极低码率多尺度神经音频 Codec）：[GitHub](https://github.com/hubertsiuzdak/snac)
