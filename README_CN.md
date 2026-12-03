[English](README.md) | **简体中文**

# nano-live

> **用 ~1,150 行纯 PyTorch，从零构建一个单卡可训练的小型端到端 Live Model——完整实现流式听声、快答承接、后台静默思考、非阻塞异步工具调用与随时打断。**

---

## 一、什么是 Live Model？

传统的语音助手采用的是**串行级联管线（Cascaded Pipeline）**——像对讲机一样一棒接一棒：

```text
用户说话 ──► [VAD 判停] ──► [ASR 语音转文字] ──► [LLM 生成全部文本] ──► [TTS 文字转语音] ──► 播放
```

这种架构有四个结构性瓶颈：
1. **延迟层层叠加**：必须等前一段全部完成才进下一段，首音延迟（TTFA）动辄 1.5–3 秒。
2. **丢失声学信息**：语音经 ASR 压成纯文字后，语速、停顿、犹豫和情绪在进入模型前就被抹平。
3. **思考和查工具时死寂冷场（Dead Air）**：遇到需要查天气、查航班或多步推理的复杂问题，传统助手要么不思考就瞎猜，要么静音卡死好几秒。
4. **打断（Barge-in）生硬**：用户在模型说话或等待工具期间插嘴改主意时，很难干净地取消旧任务并把新语音无缝接进同一段上下文。

**Live Model（如 Gemini 4 Live、OpenAI GPT-Live、Moshi、Mini-Omni）的核心突破，是把“听、想、查工具、说”放进同一条连续时间轴里端到端协同**：
* **原生听声与发声**：流式音频直接进入大模型，离散音频流与文本并行吐出；
* **快慢协同不冷场**：简单问题直接开口答；复杂问题先亚秒级口头承接（*“我来查一下。”*），同时异步派发非阻塞工具并在后台**静默思考**，等工具返回后再开口汇报；
* **随时可打断**：任何时刻插入新语音，立即取消在途旧工具、清空未播完的音频，并在同一份 `KVCache` 上转向新意图。

---

## 二、整体结构图

```mermaid
flowchart LR
    PCM["16 kHz 用户 PCM (80 ms/块)"] --> Mel["因果 log-Mel (16帧×64维)"]
    Mel --> Adapter["AudioAdapter (无重叠 Conv1d ×2 → 4个向量)"]
    Adapter --> Backbone["时间主干 Transformer (RoPE + GQA + SwiGLU + KVCache)"]
    Events["控制符 / 异步工具结果 / 打断语音"] --> Backbone
    Backbone --> Text["文本与控制头 (275 词表)"]
    Backbone --> Depth["2层因果 DepthAudioHead"]
    Text -- "当前 token embedding" --> Depth
    Depth --> Audio["4路延迟码本 → 对齐解码 → 16 kHz WAV"]
    Text -- "NON_BLOCKING 调用" --> Tool["asyncio.Task 后台并发执行"]
    Tool -- "完成时热注入 KVCache" --> Events
```

从左到右看，这就是一次实时会话的完整闭环：
1. 用户语音按 **80 ms 分块**送入流式声学前端与 `AudioAdapter`，直接变成连续向量进入主干 Transformer；
2. 主干 Transformer 每步产出隐状态 `h_t` 和下一个文本/控制 Token `y_t`，二者拼在一起交给轻量级 `DepthAudioHead` 吐出 4 路音频码本，经 Codec 解码成可播放的 16 kHz PCM；
3. 当模型生成非阻塞工具调用时，运行时通过 `asyncio.Task` 在后台并发执行工具，模型不阻塞地继续在静音状态思考；工具返回或用户打断时，直接把事件写进同一个 `KVCache` 驱动后续生成。

---

## 三、我们是怎么做的？

为了在单张消费级显卡（如 RTX 4090）上从零跑通整套原理而不被几十 GB 语料卡死，`nano-live` 分四步搭建这套系统：

1. **声音进出采用「连续进、离散出」的非对称路线**  
   * **听（输入）**不经 ASR，也不做离散量化，直接用流式 `log-Mel + AudioAdapter` 把声音变成连续向量喂给 Transformer，避免量化信息损失；
   * **说（输出）**则使用 4 码本离散 Codec（RVQ 思路），让 Transformer 发挥最擅长的离散分类能力。第一阶段内置零下载、可逆、能产出真实 `.wav` 的 `ToyRVQCodec` 做教学平替，并抽象好 `BaseAudioCodec` 接口留待第二阶段替换真人语音 Codec。  
   → 原理与细节见 **[第 1 课：声音怎么进出大模型](docs/01_audio_and_codec.md)**

2. **用「时间主干 + 深度音频头」和 4 路延迟错位并行生成文本与音频**  
   * 词表采用 `256` 原始 UTF-8 字节 + `19` 个 Live 控制符（共 `275` 词表），零依赖原生支持中英文与 JSON；
   * 音频 4 路码本按 Moshi / Mini-Omni 的 **Delay Pattern** 逐路错开 1 步，发声尾端用 3 个 `<audio_tail>` 收齐最后一帧；
   * 12 层时间主干（RoPE + GQA + SwiGLU + 增量 `KVCache`）决定“下一刻说什么”，2 层因果 `DepthAudioHead` 在同一步内顺次预测 4 个码本。  
   → 原理与细节见 **[第 2 课：延迟错位、双轴模型与增量 KVCache](docs/02_model_and_timing.md)**

3. **把异步思考、非阻塞工具与打断直接编进序列并端到端训练**  
   * 用显式控制符把实时状态机写进词表：`<ack>` / `<speak>` 段音频头激活发声，`<async_call>` / `<think>` 段音频头强制监督为静音（`AUDIO_SILENCE`）；
   * 构造 4 类零意图歧义的中英文合成场景（简单直答、单步异步工具、多步链式工具、随机字节截断的中途打断），按 `(entity, slot)` 做组合泛化留出；
   * 运行时 `LiveSession` 维护 `IDLE / IN_PROGRESS` 状态机，支持真实并发工具协程与中途打断取消。  
   → 原理与细节见 **[第 3 课：后台思考、非阻塞工具、打断与训练](docs/03_async_live_and_training.md)**

4. **预留单卡 4090 升级真人语音的清晰路径**  
   * 吃透整套骨架后，保持协议和实时状态机不变，把耳/嘴/脑替换为 **流式 Whisper + Mimi/SNAC + Qwen3-0.6B (LoRA)** 即可进入真实人声三阶段微调。  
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

### 核心源码阅读顺序（总计 ~1,150 行）

| 顺序 | 文件 | 行数 | 核心职责 | 论文 / 业界参照 |
| ---: | :--- | ---: | :--- | :--- |
| 1 | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 字节+控制符词表、4 路延迟与逆变换 | [Mini-Omni][mini-omni]、[Moshi][moshi] |
| 2 | [nanolive/codec.py](nanolive/codec.py) | 112 | 因果 log-Mel 前端、`BaseAudioCodec`、`ToyRVQCodec` | [Moshi][moshi] |
| 3 | [nanolive/model.py](nanolive/model.py) | 236 | `AudioAdapter`、RoPE/GQA/SwiGLU、增量 `KVCache`、`DepthAudioHead` | [RQ-Transformer][rq]、[Moshi][moshi] |
| 4 | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 类零歧义场景、组合泛化留出、随机打断截断、Loss 掩码 | [Gemini 4 Live][gemini]、[GPT-Live][gpt-live] |
| 5 | [nanolive/train.py](nanolive/train.py) | 137 | 联合损失（文本+音频+静默）、CUDA BF16、3 项 Live 验证指标 | [Mini-Omni][mini-omni] |
| 6 | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` 异步状态机、并发工具、PCM 队列与打断取消 | [Gemini Live 异步调用][gemini-tools]、[GPT-Live][gpt-live] |

---

## 五、快速上手

需要 Python ≥ 3.10 与匹配版本的 `torch`、`torchaudio`（已在 PyTorch 2.9 + CUDA 12.8 验证）。

```bash
# 1. 可编辑安装（同时注册 nanolive-train 和 nanolive-demo 命令）
python -m pip install -e .

# 2. 纯 CPU 体验（约 2 秒）：看 4 路延迟矩阵、跑自定义异步打断、跑全部 16 项单测
python examples/inspect_delay_pattern.py
python examples/custom_tool_session.py
python -m unittest discover -s tests -v

# 3. 训练（tiny 3.9M 冒烟 / small 21.0M 推荐 / medium 85.3M）
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 4. 流式推理演示（引导模式 / --free 自由自主模式，导出可播放 16 kHz WAV 到 outputs/）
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
