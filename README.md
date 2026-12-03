**English** | [简体中文](README_CN.md)

# nano-live

> **Build a tiny end-to-end Live Model from scratch in ~1,150 lines of pure PyTorch — trainable on a single consumer GPU, with streaming audio input/output, fast spoken acknowledgments, silent background thinking, non-blocking async tools, and mid-turn barge-in.**

---

## 1. What Is a Live Model?

Classic voice assistants are built as a **cascaded pipeline**—passing a baton strictly one stage at a time:

```text
User speaks ──► [VAD endpointing] ──► [ASR speech-to-text] ──► [LLM generates full text] ──► [TTS text-to-speech] ──► Speaker
```

That design hits four structural walls:
1. **Stacked latency**: Every stage waits for the previous one to complete, pushing Time to First Audio (TTFA) to 1.5–3+ seconds.
2. **Lost acoustic nuance**: Transcribing speech into plain text erases tone, pace, hesitation, and timing before the LLM ever sees it.
3. **"Dead air" during thinking & tools**: When a request needs a flight lookup, calendar check, or multi-step reasoning, a cascaded bot either guesses blindly or goes awkwardly silent.
4. **Brittle barge-in (interruption)**: When a user changes their mind mid-sentence or mid-tool, cleanly cancelling in-flight tasks and folding the new audio into the same conversation context is hard to engineer.

**Modern Live models (Gemini 4 Live, OpenAI GPT-Live, Moshi, Mini-Omni) put listening, thinking, tool execution, and speaking on one continuous causal timeline**:
* **Native audio in, native audio out**: Streaming audio flows directly into the model, and discrete audio streams out alongside text.
* **Fast/slow coordination with zero dead air**: Simple prompts get an immediate spoken reply; complex prompts trigger a fast spoken acknowledgment (*"I'll check."*), launch a **non-blocking** background tool, and reason **silently** until the tool returns.
* **Any-time barge-in**: New user audio immediately cancels pending tools, flushes unplayed PCM audio, and injects the interruption straight into the existing `KVCache`.

---

## 2. Architecture Diagram

```mermaid
flowchart LR
    PCM["16 kHz User PCM (80 ms chunks)"] --> Mel["Causal log-Mel (16×64)"]
    Mel --> Adapter["AudioAdapter (non-overlapping Conv1d ×2 → 4 embeds)"]
    Adapter --> Backbone["Temporal Transformer (RoPE + GQA + SwiGLU + KVCache)"]
    Events["Control tokens / Tool results / Barge-in audio"] --> Backbone
    Backbone --> Text["Text & Control Head (275 vocab)"]
    Backbone --> Depth["2-Layer Causal DepthAudioHead"]
    Text -- "current token embedding" --> Depth
    Depth --> Audio["4 Delayed Codebooks → Un-delay → 16 kHz WAV"]
    Text -- "NON_BLOCKING call" --> Tool["Concurrent asyncio.Task"]
    Tool -- "injected into KVCache" --> Events
```

Reading left to right shows the full real-time loop:
1. Incoming speech is sliced into **80 ms chunks**, converted to causal log-Mel frames, and projected by `AudioAdapter` into continuous embeddings fed straight into the Transformer backbone.
2. At each step, the backbone produces hidden state `h_t` and next text/control token `y_t`; the lightweight `DepthAudioHead` conditions on both to emit 4 audio codebook IDs, which the Codec decoder turns into playable 16 kHz PCM.
3. When the model emits a non-blocking tool call, the runtime executes it concurrently in an `asyncio.Task` while the model continues silent reasoning; tool results and user interruptions are injected directly into the live `KVCache`.

---

## 3. How We Built It

To make the entire end-to-end Live stack transparent and trainable in minutes on a single RTX 4090—without requiring tens of gigabytes of speech data upfront—`nano-live` is built in four layers:

1. **Asymmetric "Continuous-In, Discrete-Out" Audio Interface**  
   * **Hearing (input)** skips ASR and avoids discrete quantization loss by feeding continuous `log-Mel + AudioAdapter` vectors directly into the Transformer.
   * **Speaking (output)** uses 4-codebook discrete RVQ audio codes so the Transformer can apply standard next-token classification. Stage 1 uses a zero-download, invertible `ToyRVQCodec` that synthesizes playable `.wav` files, behind a clean `BaseAudioCodec` interface ready for real neural codecs.  
   → Details in **[Lesson 1: How Audio Enters & Leaves the Model](docs/01_audio_and_codec.md)**

2. **Temporal Backbone + Depth Audio Head with 4-Stream Delay Pattern**  
   * A compact `275`-token vocabulary (`256` UTF-8 bytes + `19` Live control tokens) supports English, Chinese, and JSON with zero external tokenizer dependencies.
   * Following Moshi and Mini-Omni, the 4 audio codebooks shift by `0, 1, 2, 3` steps (**Delay Pattern**), flushed cleanly by three `<audio_tail>` steps before closing each spoken span.
   * A 12-layer temporal Transformer (RoPE, GQA, SwiGLU, incremental `KVCache`) advances across time, while a 2-layer causal `DepthAudioHead` autoregressively generates the 4 codebooks within each step.  
   → Details in **[Lesson 2: Delay Pattern, Two-Axis Model & Incremental KVCache](docs/02_model_and_timing.md)**

3. **Training Async Thinking, Non-Blocking Tools & Barge-In Into the Weights**  
   * Explicit control tokens encode the live state machine: audio is active inside `<ack>` / `<speak>`, and strictly supervised to `AUDIO_SILENCE` inside `<async_call>` / `<think>`.
   * Four zero-ambiguity bilingual scenarios (direct reply, async tool, chained tools, and randomly truncated mid-thought barge-in) train the model end-to-end with a compositional `(entity, slot)` holdout split.
   * `LiveSession` runs the `IDLE / IN_PROGRESS` lifecycle over `asyncio`, supporting concurrent tools and instant barge-in cancellation.  
   → Details in **[Lesson 3: Async Thinking, Tools, Barge-In & Training](docs/03_async_live_and_training.md)**

4. **Clear Path to Real Human Speech on a Single RTX 4090**  
   * Keeping the protocol and runtime state machine intact, swap the ear/mouth/brain for **streaming Whisper + Mimi/SNAC + Qwen3-0.6B (LoRA)** in a three-stage recipe.  
   → Details in **[Lesson 4: Stage 2 Real-Speech Fine-Tuning Guide](docs/04_stage2_real_speech.md)**

---

## 4. Guides & Code Reading Roadmap

### Progressive Guides (`docs/`, written in Chinese with standard English terms)

| Lesson | Guide | Core Question Answered | Source Files |
| :--- | :--- | :--- | :--- |
| Lesson 1 | [Audio Input, Codec & RVQ](docs/01_audio_and_codec.md) | Why continuous-in / discrete-out? What are Codec and RVQ? Why does chunked streaming match batch mode? | `codec.py`, `AudioAdapter` |
| Lesson 2 | [Delay Pattern, Two-Axis Model & KVCache](docs/02_model_and_timing.md) | How do 4 delayed codebooks flush? How do Temporal & Depth Transformers cooperate? How does incremental KVCache masking work? | `protocol.py`, `model.py` |
| Lesson 3 | [Async Thinking, Tools, Barge-In & Training](docs/03_async_live_and_training.md) | How does the model learn to stay quiet while thinking and abort on interruption? How do holdout splits, losses, and `LiveSession` work? | `dataset.py`, `train.py`, `stream_infer.py` |
| Lesson 4 | [Stage 2 Real-Speech Roadmap](docs/04_stage2_real_speech.md) | How to upgrade to Whisper + Mimi/SNAC + Qwen3-0.6B on one RTX 4090? | `BaseAudioCodec` extension guide |

### Source Code Reading Order (~1,150 LOC Total)

| Order | File | Lines | Responsibility | Parallels |
| ---: | :--- | ---: | :--- | :--- |
| 1 | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 byte+control vocab, 4-stream RVQ delay & undo | [Mini-Omni][mini-omni], [Moshi][moshi] |
| 2 | [nanolive/codec.py](nanolive/codec.py) | 112 | Stateful causal log-Mel, `BaseAudioCodec`, `ToyRVQCodec` | [Moshi][moshi] |
| 3 | [nanolive/model.py](nanolive/model.py) | 236 | `AudioAdapter`, RoPE/GQA/SwiGLU, `KVCache`, `DepthAudioHead` | [RQ-Transformer][rq], [Moshi][moshi] |
| 4 | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 zero-ambiguity scenarios, holdout split, random barge-in cuts, masking | [Gemini 4 Live][gemini], [GPT-Live][gpt-live] |
| 5 | [nanolive/train.py](nanolive/train.py) | 137 | Multi-task loss (text + audio + silence), CUDA BF16, 3 Live metrics | [Mini-Omni][mini-omni] |
| 6 | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` state machine, `asyncio` tools, PCM queue & barge-in | [Gemini Live async tools][gemini-tools], [GPT-Live][gpt-live] |

---

## 5. Quickstart

Requires Python ≥ 3.10 with matching `torch` and `torchaudio` (verified on PyTorch 2.9 + CUDA 12.8).

```bash
# 1. Editable install (also registers `nanolive-train` and `nanolive-demo`)
python -m pip install -e .

# 2. CPU-friendly walkthrough (~2s): inspect 4-stream delay matrix, run async barge-in example, run all 16 tests
python examples/inspect_delay_pattern.py
python examples/custom_tool_session.py
python -m unittest discover -s tests -v

# 3. Train from scratch (`tiny` 3.9M smoke / `small` 21.0M recommended / `medium` 85.3M)
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 4. Run streaming inference demos (guided / `--free` autonomous; saves playable 16 kHz WAVs to outputs/)
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

---

## 6. RTX 4090 Benchmarks

| Preset | Params | Val Loss | Control Acc | Think Silence Acc | Speak Active Acc | Throughput (tok/s) | Peak VRAM |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` (30-step smoke) | 3.9M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |
| `small` (formal run) | 21.0M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |

| Demo Scenario (`small` ckpt) | Guided TTFA | Free (`--free`) TTFA | Free Autonomous Completion | Exported WAV |
| :--- | :--- | :--- | :--- | :--- |
| Direct (fast reply) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `direct.wav` |
| Async (tool + background think) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `async.wav` |
| Interrupt (mid-thought barge-in) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `interrupt.wav` |

Released under the [MIT License](LICENSE).

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[rq]: https://arxiv.org/abs/2203.01941
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
