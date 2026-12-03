**English** | [简体中文](README_CN.md)

# nano-live

> **Build a tiny end-to-end Live Model from scratch in ~1,150 lines of pure PyTorch — trainable on a single consumer GPU, with streaming audio input/output, fast spoken acknowledgments, silent background thinking, non-blocking async tools, and mid-turn barge-in.**

---

## 1. What Is a Live Model?

Basic voice assistants are often built as a **cascaded pipeline**—handing work off stage by stage:

```text
User speaks ──► [VAD endpointing] ──► [ASR speech-to-text] ──► [LLM generates full text] ──► [TTS text-to-speech] ──► Speaker
```

That design hits four structural walls:
1. **Stacked latency**: Without tight cross-stage streaming, waiting across separate stages compounds Time to First Audio (TTFA).
2. **Lost acoustic nuance**: Transcribing speech into plain text erases tone, pace, hesitation, and timing before the LLM ever sees it.
3. **"Dead air" during thinking & tools**: When a request needs a flight lookup, calendar check, or multi-step reasoning, a cascaded bot either guesses blindly or goes awkwardly silent.
4. **Brittle barge-in (interruption)**: When a user changes their mind mid-sentence or mid-tool, cleanly cancelling in-flight tasks and folding the new audio into the same conversation context is hard to engineer.

**Modern Live models (Gemini 4 Live, OpenAI GPT-Live, Moshi, Mini-Omni) put listening, thinking, tool execution, and speaking on one continuous causal timeline**:
* **Native audio in, native audio out**: Streaming audio flows directly into the model, and discrete audio streams out alongside text.
* **Fast/slow coordination to reduce dead air**: Simple prompts get a direct spoken reply; complex prompts emit a fast acknowledgment (*"I'll check."*), spawn a **non-blocking** background tool, and queue no new PCM during `<think>` until the tool result arrives.
* **Explicit barge-in recovery**: During an active turn, `session.interrupt(pcm)` triggers cooperative cancellation of pending tools, clears the unplayed PCM queue, and prefills the interruption tags plus new audio through the backbone to append per-layer K/V.

---

## 2. Architecture Diagram

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/nanolive_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/nanolive_architecture.light.png">
    <img alt="NanoLiveModel Neural Network Architecture" src="assets/nanolive_architecture.light.png" width="100%">
  </picture>
</p>

The core network flows **bottom-to-top**, paired with the async runtime loop on the right:
1. Incoming (and barge-in) speech is sliced into **80 ms chunks**, converted to causal log-Mel frames, and projected by `AudioAdapter` into continuous embeddings interleaved with token embeddings entering the backbone.
2. Each step outputs hidden state `h_t` and next text/control token `y_t`: `y_t` loops back through `Token Embedding` to advance autoregressive decoding, while `[h_t; emb(y_t)]` conditions `DepthAudioHead` to emit 4 Toy audio codes decoded into 16 kHz PCM.
3. On `</async_call>`, `LiveSession` spawns an `asyncio.Task` running mock tools overlapping `<think>`; tool results prefill through the backbone at segment boundaries, and barge-in cooperatively cancels stale tasks, clears unplayed PCM, and prefills new audio via `AudioFrontend → AudioAdapter`.

---

## 3. How We Built It

To make an end-to-end Live prototype transparent and trainable on a single consumer GPU (such as an RTX 4090), `nano-live` is structured in four layers:

1. **Asymmetric "Continuous-In, Discrete-Out" Audio Interface**  
   * **Hearing (input)** skips ASR and avoids discrete input codebook quantization by feeding continuous `log-Mel + AudioAdapter` vectors directly into the Transformer.
   * **Speaking (output)** predicts 4 discrete audio codes per frame via standard classification. Stage 1 uses a zero-download deterministic `ToyRVQCodec` (mapping reply text bytes directly to 4 synthetic acoustic channels and playable `.wav` output) behind a `BaseAudioCodec` interface.  
   → Details in **[Lesson 1: How Audio Enters & Leaves the Model](docs/01_audio_and_codec.md)**

2. **Temporal Backbone + Depth Audio Head with 4-Stream Delay Pattern**  
   * A compact `275`-token vocabulary (`256` UTF-8 bytes + `19` Live control tokens) supports English, Chinese, and JSON with zero external tokenizer dependencies.
   * Following Moshi and Mini-Omni, the 4 audio codebooks shift by `0, 1, 2, 3` steps (**Delay Pattern**), flushed cleanly by three `<audio_tail>` steps before closing each spoken span.
   * A 12-layer temporal Transformer (RoPE, GQA, SwiGLU, incremental `KVCache`) advances across time, while a 2-layer causal `DepthAudioHead` autoregressively generates the 4 codebooks within each step.  
   → Details in **[Lesson 2: Delay Pattern, Two-Axis Model & Incremental KVCache](docs/02_model_and_timing.md)**

3. **Model Training + Runtime Protocol for Async Thinking, Tools & Barge-In**  
   * Training supervises active audio codes inside `<ack>` / `<speak>` and `AUDIO_SILENCE` inside `<async_call>`, `<think>`, and protocol tags.
   * Four zero-ambiguity bilingual scenarios (direct, async tool, chained tools, and random byte-prefix mid-`<think>` barge-in) use a compositional `(entity, slot)` holdout (**39 val / 153 train** pairs).
   * `LiveSession` combines checkpoint logits with explicit protocol constraints over `asyncio` (`IDLE` / `IN_PROGRESS`), overlapping mock tool tasks and cooperatively cancelling stale work on barge-in.  
   → Details in **[Lesson 3: Async Thinking, Tools, Barge-In & Training](docs/03_async_live_and_training.md)**

4. **Engineering Roadmap to Real Human Speech on a Single RTX 4090**  
   * Reusing the two-axis & async session principles while detailing the required adapter, clock-alignment, and tokenizer changes for **streaming Whisper + Mimi/SNAC + Qwen3-0.6B (LoRA)**.  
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

### Landmark Live Models Deep-Dive Series ([`docs/deep_dives/`](docs/deep_dives/README.md), Chinese)

Primary-source, code-level dissections of the 6 major 2024–2026 full-duplex and async-thinking paradigms (verified against arXiv papers, public repos, and exact commits through Dec 2026):

| # | Deep Dive | Paradigm & Key Mechanisms |
| :---: | :--- | :--- |
| **Hub** | **[2024–2026 Architecture Matrix & 5 Takeaways](docs/deep_dives/README.md)** | 80 ms / 200 ms / 480 ms / 1,000 ms clock geometry & fast-slow dual-brain consensus |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](docs/deep_dives/01_moshi_and_personaplex.md)** | 80 ms 17-stream parallel grid, Mimi 12.5 Hz, `LMGen` code, Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o (2.6 → 4.5) & LWS](docs/deep_dives/02_minicpm_o_and_lws.md)** | 1 s periodic TDM `<unit>`, TAIL pacing, `duplex_prefill/generate`, Listen-Write-Speak |
| **03** | **[Thinking Machines (`TML-Interaction-Small`)](docs/deep_dives/03_thinking_machines.md)** | 200 ms micro-turns, encoder-free early fusion (dMel + hMLP), Flow Head, SGLang `#19171` |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](docs/deep_dives/04_nvidia_duplex_tools.md)** | Dedicated `Function Head` + `fast-decode/inject` (`NeMo-Speech.cpp`) vs LangGraph backend |
| **05** | **[Qwen2.5/3-Omni & DuplexOmni](docs/deep_dives/05_qwen_omni_and_duplexomni.md)** | Causal first-frame `Code2Wav` (234 ms), 480 ms S1 + async S2, decoupled `[STOP]`/`[WAIT]` |
| **06** | **[Async Thinking, Waiting Speech & Streaming RAG](docs/deep_dives/06_async_thinking_and_rag.md)** | 8-paper synthesis: LUCY, KAME, MoshiRAG, Context Spanning, Shih, SHANKS, UPenn, InterRS |

### Source Code Reading Order (~1,150 LOC Total)

| Order | File | Lines | Responsibility | Parallels |
| ---: | :--- | ---: | :--- | :--- |
| 1 | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 byte+control vocab, 4-stream RVQ delay & undo | [Mini-Omni][mini-omni], [Moshi][moshi] |
| 2 | [nanolive/codec.py](nanolive/codec.py) | 112 | Stateful causal log-Mel, `BaseAudioCodec`, `ToyRVQCodec` | [Moshi][moshi] |
| 3 | [nanolive/model.py](nanolive/model.py) | 236 | `AudioAdapter`, RoPE/GQA/SwiGLU, `KVCache`, `DepthAudioHead` | [RQ-Transformer][rq], [Moshi][moshi] |
| 4 | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 zero-ambiguity scenarios, holdout split, random barge-in cuts, masking | [LUCY][lucy], [DuplexOmni][duplexomni], [Gemini Live][gemini] |
| 5 | [nanolive/train.py](nanolive/train.py) | 137 | Multi-task loss (text + audio + silence), CUDA BF16, 3 Live metrics | [Mini-Omni][mini-omni] |
| 6 | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` state machine, `asyncio` tools, PCM queue & barge-in | [Context Spanning][cspan], [DuplexOmni][duplexomni], [GPT-Live][gpt-live] |

---

## 5. Quickstart

Requires Python ≥ 3.10 with matching `torch` and `torchaudio` (verified on PyTorch 2.9 + CUDA 12.8).

```bash
# 1. Editable install (also registers `nanolive-train` and `nanolive-demo`)
python -m pip install -e .

# 2. CPU-friendly walkthrough: inspect 4-stream delay matrix, run async barge-in example, run all 16 tests
python examples/inspect_delay_pattern.py
python examples/custom_tool_session.py
python -m unittest discover -s tests -v

# 3. Train from scratch (`tiny` 3.9M smoke / `small` 21.0M recommended / `medium` 85.3M)
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 4. Run streaming demos (guided uses fixture text + checkpoint audio; `--free` uses checkpoint logits under protocol masks; saves WAVs to outputs/)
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
[lucy]: https://arxiv.org/abs/2501.16327
[cspan]: https://arxiv.org/abs/2609.33443
[duplexomni]: https://arxiv.org/abs/2606.09186
