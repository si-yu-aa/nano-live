[English](README.md)

# nano-live

用 PyTorch 从零训练的小型语音模型，用来理解流式音频、快速口头确认、后台工具调用和用户打断如何共用一条因果序列。训练数据是合成的中英文交互。你可以追踪一轮会话从输入 PCM 到输出 WAV 的全过程，用可播放的合成音观察时序和协议行为，再扩展到真人语音。

## 架构

```mermaid
flowchart LR
    PCM["16 kHz 用户 PCM"] --> Mel["因果 log-Mel · 每块 80 ms"]
    Mel --> Adapter["AudioAdapter · 每块 4 个 embedding"]
    Adapter --> Backbone["时间 Transformer · KV cache"]
    Events["控制 token · 工具结果 · 用户打断"] --> Backbone
    Backbone --> Text["下一个 UTF-8 字节或控制 token"]
    Backbone --> Depth["两层因果音频深度头"]
    Text --> Depth
    Depth --> Audio["4 路延迟码 → 拼成完整帧 → PCM"]
    Text -->|"NON_BLOCKING 调用"| Tool["asyncio 后台任务"]
    Tool -->|"在协议边界注入结果"| Events
```

码本按深度序号逐路延迟。发声段结束前用三个 `<audio_tail>` 步收齐最后一帧。`<think>` 和 `<async_call>` 的训练目标是静默，运行时也不会把音频送入播放队列。用户打断时，会话取消后台任务、清理待播音频，再把新语音追加到原有 KV cache。

## 30 分钟代码阅读路线

| 用时 | 文件 | 行数 | 阅读重点 | 论文或行业参照 |
| ---: | --- | ---: | --- | --- |
| 4 分钟 | [protocol.py](nanolive/protocol.py) | 78 | 字节和控制符 ID、延迟及逆变换、发声段边界 | [Mini-Omni][mini-omni] 的交错生成、[Moshi][moshi] 的码本延迟 |
| 4 分钟 | [codec.py](nanolive/codec.py) | 112 | 因果 log-Mel 的历史样本、codec 接口、从字节合成 PCM | [Mini-Omni][mini-omni] 的语音输入、[Moshi][moshi] 的流式 codec |
| 7 分钟 | [model.py](nanolive/model.py) | 236 | 无重叠 AudioAdapter、RoPE、GQA、SwiGLU、KV cache、因果深度头 | [Moshi][moshi] 的时间和深度 Transformer |
| 5 分钟 | [dataset.py](nanolive/dataset.py) | 233 | 四类交互模板、组合留出、下一步目标对齐、损失掩码 | [Gemini 4 Live][gemini] 和 [GPT-Live][gpt-live] 的可观察交互模式 |
| 4 分钟 | [train.py](nanolive/train.py) | 137 | 联合损失、CUDA BF16、验证指标分母、最佳检查点 | [Mini-Omni][mini-omni] 的文本和音频联合预测 |
| 6 分钟 | [stream_infer.py](nanolive/stream_infer.py) | 360 | 非阻塞工具、结果注入、PCM 队列、打断与空闲 | [Gemini Live 异步工具][gemini-tools]、[GPT-Live 后台委派][gpt-live] |

论文用于对照设计。商业产品用于对照公开的会话行为。

## 快速开始

使用 Python 3.10 及以上版本，并安装相互匹配的 PyTorch 和 torchaudio。验证环境使用 PyTorch 和 torchaudio 2.9.0，CUDA 12.8。以下命令在仓库根目录运行。依赖齐全时，测试和示例可以直接从源码运行。

```bash
python -m pip install -e .

python -m unittest discover -s tests -v
python examples/inspect_delay_pattern.py
python examples/inspect_delay_pattern.py --scenario interrupt
python examples/custom_tool_session.py
```

可编辑安装（`pip install -e .`）后也可以直接使用 `nanolive-train` 和 `nanolive-demo` 命令。

### 在 RTX 4090 上训练

```bash
# 冒烟检查，覆盖训练、验证、保存检查点。
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke

# small 训练，默认使用 2,400 条训练和 240 条验证样本。
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small
```

每次训练在指定目录生成 `best.pt` 和 `metrics.json`。CUDA 训练使用 BF16 autocast。冒烟检查生成的权重即可用于运行引导演示。

### 运行流式演示

```bash
# 引导模式用固定文本和控制符，音频码由检查点生成。
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided

# 自由模式由检查点在协议允许的范围内选择文本和控制符。
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

只做引导模式冒烟检查时，把权重路径换成 `checkpoints/smoke/best.pt`。每条命令都会运行直接回复、异步工具和打断三个输入场景，打印时间线和首音频延迟（TTFA），并将会话实际播放的 PCM 保存为 WAV。自由模式下生成路径可能与场景脚本不同，比如模型可能没有进入能触发预设打断的思考段。

## 基准测试结果

| 指标 | RTX 4090 结果 |
| --- | --- |
| 验证集联合损失、文本损失、有效音频损失、静默损失 | Pending formal RTX 4090 run |
| `control_token_acc`、`think_silence_acc`、`speak_active_acc` | Pending formal RTX 4090 run |
| 训练吞吐、CUDA 峰值已分配显存 | Pending formal RTX 4090 run |
| 各场景和解码模式的演示 TTFA | Pending formal RTX 4090 run |

指标口径与正式跑分所需记录见[训练与评估指南](docs/02_training_and_eval.md)。

## 延伸阅读

- [文档](docs/) · [架构与时序对齐](docs/01_architecture.md) · [训练与评估](docs/02_training_and_eval.md) · [Stage 2 真人语音路线图](docs/03_stage2_real_speech.md)。
- [可运行示例](examples/) · [查看延迟目标表](examples/inspect_delay_pattern.py) · [注册并打断自定义工具](examples/custom_tool_session.py)。
- [MIT 许可证](LICENSE)。

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
