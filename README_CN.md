[English](README.md) | **简体中文**

# nano-live

> **用 ~1,150 行纯 PyTorch，从零构建一个单卡可训练的小型端到端 Live Model——完整实现流式听声、快答承接、后台静默思考、非阻塞异步工具调用与随时打断。**

---

## 一、什么是 Live Model？

传统基础语音助手常采用**串行级联管线（Cascaded Pipeline）**——像对讲机一样逐段接力：

```text
用户说话 ──► [VAD 判停] ──► [ASR 语音转文字] ──► [LLM 生成全部文本] ──► [TTS 文字转语音] ──► 播放
```

这种架构有四个结构性瓶颈：
1. **延迟层层叠加**：在无深度流式协同的传统串行设计下，各阶段首尾等待会叠加显著的首音延迟（TTFA）。
2. **丢失声学信息**：语音经 ASR 压成纯文字后，语速、停顿、犹豫和情绪在进入模型前就被抹平。
3. **思考和查工具时死寂冷场（Dead Air）**：遇到需要查天气、查航班或多步推理的复杂问题，传统助手要么不思考就瞎猜，要么静音卡死好几秒。
4. **打断（Barge-in）生硬**：用户在模型说话或等待工具期间插嘴改主意时，很难干净地取消旧任务并把新语音无缝接进同一段上下文。

**Live Model（如 Gemini 4 Live、OpenAI GPT-Live、Moshi、Mini-Omni）的核心突破，是把“听、想、查工具、说”放进同一条连续时间轴里端到端协同**：
* **原生听声与发声**：流式音频直接进入大模型，离散音频流与文本并行吐出；
* **快慢协同减少冷场**：简单问题直接开口答；复杂问题先快速口头承接（*“我来查一下。”*），同时异步派发非阻塞工具并在后台思考段停止新增待播音频，等工具返回后再开口汇报；
* **显式打断恢复**：在活跃会话轮次中注入新语音时，运行时通过协作取消结束在途旧工具、清空未播完的 PCM 队列，再经主干预填新语音与打断边界（追加各层 K/V）转向新意图。

---

## 二、整体结构图

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/nanolive_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/nanolive_architecture.light.png">
    <img alt="NanoLiveModel Neural Network Architecture" src="assets/nanolive_architecture.light.png" width="100%">
  </picture>
</p>

主干数据流**自下而上**推进，配合右侧异步运行时闭环：
1. 用户（及打断）语音按 **80 ms 分块**经流式声学前端与 `AudioAdapter` 投影为连续向量，与离散 Token Embedding 混排进入主干 Transformer；
2. 主干每步产出隐状态 `h_t` 与下一文本/控制 Token `y_t`：`y_t` 一方面沿左侧回环回到 `Token Embedding` 驱动下一步自回归生成，另一方面与 `h_t` 拼接送入 `DepthAudioHead` 生成 4 路 Toy 音频码本，经对齐与 Codec 解码输出 16 kHz PCM；
3. 模型闭合 `</async_call>` 时，运行时通过 `asyncio.Task` 在后台执行模拟工具并与 `<think>` 生成重叠；工具结果在段边界经主干预填追加各层 K/V，打断时协作取消旧任务、清队列后再经声学前端预填新语音。

---

## 三、我们是怎么做的？

为了让单张消费级显卡（如 RTX 4090）也能从零跑通整套端到端原理，`nano-live` 分四步搭建这套教学原型：

1. **声音进出采用「连续进、离散出」的非对称路线**  
   * **听（输入）**不经 ASR，也不做输入侧离散码本量化，直接用流式 `log-Mel + AudioAdapter` 把声音变成连续向量喂给 Transformer；
   * **说（输出）**则使用 4 路离散码本，让 Transformer 用标准的离散分类目标生成声学帧。Stage 1 内置零下载的确定性 `ToyRVQCodec`（直接将回复文本字节映射为 4 路声学参数并合成可播放 `.wav`，用于原理验证），并抽象出 `BaseAudioCodec` 接口留作后续替换。  
   → 原理与细节见 **[第 1 课：声音怎么进出大模型](docs/01_audio_and_codec.md)**

2. **用「时间主干 + 深度音频头」和 4 路延迟错位并行生成文本与音频**  
   * 词表采用 `256` 原始 UTF-8 字节 + `19` 个 Live 控制符（共 `275` 词表），零依赖原生支持中英文与 JSON；
   * 音频 4 路码本按 Moshi / Mini-Omni 的 **Delay Pattern** 逐路错开 1 步，发声尾端用 3 个 `<audio_tail>` 收齐最后一帧；
   * 12 层时间主干（RoPE + GQA + SwiGLU + 增量 `KVCache`）决定“下一刻说什么”，2 层因果 `DepthAudioHead` 在同一步内顺次预测 4 个码本。  
   → 原理与细节见 **[第 2 课：延迟错位、双轴模型与增量 KVCache](docs/02_model_and_timing.md)**

3. **模型训练与运行时协议协同实现异步思考、非阻塞工具与打断**  
   * 训练阶段用显式控制符监督模型行为：`<ack>` / `<speak>` 监督活跃音频码，`<async_call>` / `<think>` 及开闭标签监督静音码（`AUDIO_SILENCE`）；
   * 构造 4 类零意图歧义的中英文合成场景（直答、异步工具、链式工具、`<think>` 内随机字节截断打断），按 `(entity, slot)` 组合留出 **39 组验证 / 153 组训练**；
   * 运行时 `LiveSession` 在协议约束下维护 `IDLE / IN_PROGRESS` 状态机、重叠执行模拟工具协程，并在打断时协作取消旧任务与清理待播队列。  
   → 原理与细节见 **[第 3 课：后台思考、非阻塞工具、打断与训练](docs/03_async_live_and_training.md)**

4. **给出单卡 4090 升级真人语音的工程路线图**  
   * 沿用双轴与异步会话设计思路，说明替换为 **流式 Whisper + Mimi/SNAC + Qwen3-0.6B (LoRA)** 时需要配套改造的时钟对齐、Tokenizer 调度与编解码适配层。  
   → 升级路线见 **[第 4 课：Stage 2 真人语音微调指南](docs/04_stage2_real_speech.md)**

---

## 四、教程与源码导航

### 递进式教学文档（`docs/`）

| 课程 | 文档 | 解决的核心问题 | 对应源码 |
| :--- | :--- | :--- | :--- |
| 第 1 课 | [声音怎么进出大模型](docs/01_audio_and_codec.md) | 为什么连续进、离散出？什么是 Codec 和 RVQ？流式 Mel 与卷积如何等价？ | `codec.py`、`AudioAdapter` |
| 第 2 课 | [延迟错位、双轴模型与增量 KVCache](docs/02_model_and_timing.md) | 4 路码本怎么错位收尾？时间主干与深度头怎么配合？流式缓存掩码怎么写？ | `protocol.py`、`model.py` |
| 第 3 课 | [后台思考、非阻塞工具、打断与训练](docs/03_async_live_and_training.md) | 怎么让模型思考时闭嘴、被打断立刻取消旧工具？数据切分、Loss 与指标怎么定？ | `dataset.py`、`train.py`、`stream_infer.py` |
| 第 4 课 | [Stage 2 真人语音微调指南](docs/04_stage2_real_speech.md) | 如何在单卡 RTX 4090 上替换为 Whisper + Mimi/SNAC + Qwen3-0.6B？ | `BaseAudioCodec` 扩展指南 |

### 标志性 Live Models 源码级深度拆解（[`docs/deep_dives/`](docs/deep_dives/README.md)）

为了避免把不同时代与架构路线混为一谈，仓库额外收录了一套 **6 篇一线论文与源码级解剖专栏**（核验截至 2026-12-03，区分已证实实现与未公开边界），可直接用于横向选型与后续演进参考：

| 篇目 | 拆解对象 | 代表流派与核心看点 |
| :---: | :--- | :--- |
| **总览** | **[2024–2026 全景对比矩阵与 5 条架构结论](docs/deep_dives/README.md)** | 80 ms / 200 ms / 480 ms / 1000 ms 四种时钟几何与前后台双脑共识 |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/deep_dives/01_moshi_and_personaplex.md)** | 80 ms 17 路平行流、Mimi 12.5 Hz、`LMGen` 源码、Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o（2.6 → 4.5）& LWS](docs/deep_dives/02_minicpm_o_and_lws.md)** | 1 s 周期时间片 TDM、TAIL 配速、`duplex_prefill/generate` 源码、边听边写边说 |
| **03** | **[Thinking Machines（`TML-Interaction-Small`）](docs/deep_dives/03_thinking_machines.md)** | 200 ms 微轮次、Encoder-Free（dMel + hMLP）、Flow Head、双模型与 SGLang PR `#19171` |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/deep_dives/04_nvidia_duplex_tools.md)** | 独立 `Function Head` + `fast-decode/inject`（`NeMo-Speech.cpp`）vs LangGraph 后端对比 |
| **05** | **[Qwen2.5/3-Omni & DuplexOmni](docs/deep_dives/05_qwen_omni_and_duplexomni.md)** | 首帧因果 `Code2Wav`（234 ms 理论首包）、480 ms S1 + 异步 S2、`[STOP]`/`[WAIT]` 分路取消 |
| **06** | **[异步思考、等待期口播与流式检索前沿](docs/deep_dives/06_async_thinking_and_rag.md)** | LUCY / KAME / MoshiRAG / Context Spanning / Shih / SHANKS / UPenn / InterRS 八篇联拆 |

### 核心源码阅读顺序（总计 ~1,150 行）

| 顺序 | 文件 | 行数 | 核心职责 | 论文 / 业界参照 |
| ---: | :--- | ---: | :--- | :--- |
| 1 | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 字节+控制符词表、4 路延迟与逆变换 | [Mini-Omni][mini-omni]、[Moshi][moshi] |
| 2 | [nanolive/codec.py](nanolive/codec.py) | 112 | 因果 log-Mel 前端、`BaseAudioCodec`、`ToyRVQCodec` | [Moshi][moshi] |
| 3 | [nanolive/model.py](nanolive/model.py) | 236 | `AudioAdapter`、RoPE/GQA/SwiGLU、增量 `KVCache`、`DepthAudioHead` | [RQ-Transformer][rq]、[Moshi][moshi] |
| 4 | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 类零歧义场景、组合泛化留出、随机打断截断、Loss 掩码 | [LUCY][lucy]、[DuplexOmni][duplexomni]、[Gemini Live][gemini] |
| 5 | [nanolive/train.py](nanolive/train.py) | 137 | 联合损失（文本+音频+静默）、CUDA BF16、3 项 Live 验证指标 | [Mini-Omni][mini-omni] |
| 6 | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` 异步状态机、并发工具、PCM 队列与打断取消 | [Context Spanning][cspan]、[DuplexOmni][duplexomni]、[GPT-Live][gpt-live] |

---

## 五、快速上手

需要 Python ≥ 3.10 与匹配版本的 `torch`、`torchaudio`（已在 PyTorch 2.9 + CUDA 12.8 验证）。

```bash
# 1. 可编辑安装（同时注册 nanolive-train 和 nanolive-demo 命令）
python -m pip install -e .

# 2. 纯 CPU 体验：看 4 路延迟矩阵、跑自定义异步打断、跑全部 16 项单测
python examples/inspect_delay_pattern.py
python examples/custom_tool_session.py
python -m unittest discover -s tests -v

# 3. 训练（tiny 3.9M 冒烟 / small 21.0M 推荐 / medium 85.3M）
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 4. 流式推理演示（引导模式用夹具文本+模型音频码 / --free 由模型在协议约束下自主选文本，会话后导出 WAV 到 outputs/）
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

---

## 六、RTX 4090 基准测试结果

| 配置 | 参数量 | 验证总损失 | 控制符准确率 | 思考静默准确率 | 发声有效率 | 吞吐 (tok/s) | 峰值显存 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` (30 步冒烟) | 3.9M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |
| `small` (正式训练) | 21.0M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |

| 演示场景（`small` 权重） | 引导模式 TTFA | 自由模式（`--free`）TTFA | 自由模式自主完成情况 | 导出 WAV |
| :--- | :--- | :--- | :--- | :--- |
| Direct（简单直答） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `direct.wav` |
| Async（异步工具+后台思考） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `async.wav` |
| Interrupt（思考中打断切换） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `interrupt.wav` |

本项目采用 [MIT 许可证](LICENSE) 开源。

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[rq]: https://arxiv.org/abs/2203.01941
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
[lucy]: https://arxiv.org/abs/2501.16327
[cspan]: https://arxiv.org/abs/2609.33443
[duplexomni]: https://arxiv.org/abs/2606.09186
