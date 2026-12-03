[简体中文](README_CN.md)

# nano-live

A small, from-scratch PyTorch model for learning how streaming audio, fast spoken acknowledgments, background tool calls, and user interruptions fit into one causal sequence. Train on synthetic English and Chinese episodes, then trace a turn from incoming PCM to playable WAV. The toy codec produces synthetic tones, so you can inspect timing and protocol behavior before working with human speech.

## Architecture

```mermaid
flowchart LR
    PCM["16 kHz user PCM"] --> Mel["Causal log-Mel · 80 ms chunks"]
    Mel --> Adapter["AudioAdapter · 4 embeddings per chunk"]
    Adapter --> Backbone["Temporal Transformer · KV cache"]
    Events["Control tokens · tool results · barge-in"] --> Backbone
    Backbone --> Text["Next UTF-8 byte or control token"]
    Backbone --> Depth["2-layer causal audio depth head"]
    Text --> Depth
    Depth --> Audio["4 delayed codes → frame assembly → PCM"]
    Text -->|"NON_BLOCKING call"| Tool["asyncio task"]
    Tool -->|"result at protocol boundary"| Events
```

Each audio codebook is delayed by its depth index. Three `<audio_tail>` steps finish the last frame before a spoken span closes. During `<think>` and `<async_call>`, the training target is silence and the runtime queues no audio. Barge-in cancels pending tools and clears queued playback, then appends the new user audio to the same cache.

## 30-minute Code Reading Roadmap

| Time | File | Lines | What to follow | Paper or industry parallel |
| ---: | --- | ---: | --- | --- |
| 4 min | [protocol.py](nanolive/protocol.py) | 78 | Byte and control IDs, delay and inverse delay, spoken span boundaries | Interleaved generation in [Mini-Omni][mini-omni] and codebook delays in [Moshi][moshi] |
| 4 min | [codec.py](nanolive/codec.py) | 112 | Causal log-Mel history, the codec interface, byte-to-PCM synthesis | Audio input in [Mini-Omni][mini-omni] and streaming codec design in [Moshi][moshi] |
| 7 min | [model.py](nanolive/model.py) | 236 | Non-overlapping adapter, RoPE, GQA, SwiGLU, KV cache, causal depth head | Temporal and depth Transformers in [Moshi][moshi] |
| 5 min | [dataset.py](nanolive/dataset.py) | 233 | Four episode templates, held-out argument pairs, shifted targets, masks | Interaction patterns described for [Gemini 4 Live][gemini] and [GPT-Live][gpt-live] |
| 4 min | [train.py](nanolive/train.py) | 137 | Joint loss, CUDA BF16, metric denominators, best checkpoint | Text and audio prediction as a joint objective in [Mini-Omni][mini-omni] |
| 6 min | [stream_infer.py](nanolive/stream_infer.py) | 360 | Non-blocking dispatch, result injection, PCM queue, interruption and idle | [Gemini Live async tools][gemini-tools] and [GPT-Live delegation][gpt-live] |

The papers are design references. The commercial products are comparisons for observable session behavior.

## Quickstart

Use Python 3.10+ with matching PyTorch and torchaudio builds. The verification environment used PyTorch and torchaudio 2.9.0 with CUDA 12.8. Run these commands from the repository root. With dependencies already installed, you can run the tests and examples directly from the checkout.

```bash
python -m pip install -e .

python -m unittest discover -s tests -v
python examples/inspect_delay_pattern.py
python examples/inspect_delay_pattern.py --scenario interrupt
python examples/custom_tool_session.py
```

An editable install (`pip install -e .`) also exposes the `nanolive-train` and `nanolive-demo` CLI entry points.

### Train on an RTX 4090

```bash
# Smoke check: exercise the training, validation, and checkpoint paths.
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke

# Small run: 2,400 train and 240 validation episodes by default.
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small
```

Each run writes `best.pt` and `metrics.json` to its save directory. CUDA training uses BF16 autocast. The smoke checkpoint is sufficient to exercise the guided demo.

### Run the streaming demo

```bash
# Guided: fixture text and control tokens, audio codes from the checkpoint.
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided

# Free: checkpoint selects text and control tokens within the protocol rules.
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

Use `checkpoints/smoke/best.pt` for a guided smoke check. Each command runs direct reply, async tool, and interruption fixtures, prints the timeline and time to first audio (TTFA), and saves the PCM played by the session as WAV files. In free mode the generated interaction can diverge from the fixture, including whether it reaches the thinking state that triggers the scripted interruption.

## Benchmark Results

| Measurement | RTX 4090 result |
| --- | --- |
| Validation joint, text, active audio, and silence losses | Pending formal RTX 4090 run |
| `control_token_acc`, `think_silence_acc`, `speak_active_acc` | Pending formal RTX 4090 run |
| Training throughput and peak CUDA memory allocated | Pending formal RTX 4090 run |
| Demo TTFA by scenario and decoding mode | Pending formal RTX 4090 run |

The [training and evaluation guide](docs/02_training_and_eval.md) defines the metrics and the details to record with the formal run.

## Further reading

- [Docs](docs/) · [Architecture and alignment](docs/01_architecture.md) · [Training and evaluation](docs/02_training_and_eval.md) · [Stage 2 real-speech roadmap](docs/03_stage2_real_speech.md). The deep dives are in Chinese.
- [Examples](examples/) · [Inspect an episode's delayed targets](examples/inspect_delay_pattern.py) · [Register and interrupt a custom tool](examples/custom_tool_session.py).
- [MIT License](LICENSE).

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
