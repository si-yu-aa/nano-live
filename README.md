**English** | [简体中文](README_CN.md)

# nano-live

> **Build a tiny end-to-end Live Model from scratch in ~1,150 lines of pure PyTorch — one that listens to streaming audio, responds immediately, thinks silently in the background, calls non-blocking async tools, and handles mid-turn barge-in interruptions.**

If you have tried **Gemini 4 Live**, **OpenAI GPT-Live**, **Moshi**, or **Mini-Omni**, you have probably wondered:

> **How does a modern Live model break out of the clunky "walkie-talkie" turn-taking loop — speaking up in a fraction of a second while silently running tools and multi-step reasoning in the background, and still letting you interrupt it mid-thought?**

Commercial Live APIs are black boxes, while full-scale open-source omni-modal stacks span tens of thousands of lines, tens of gigabytes of speech data, and multi-GPU clusters. **`nano-live`** follows the minimalist spirit of `nanoGPT` and `nano-vllm`: strip away every heavy framework abstraction and **distill the complete mechanics of a modern Live model into 6 readable PyTorch files**, so you can understand every tensor shape, train on a single consumer GPU (or inspect everything on CPU), and watch real streaming audio + async thinking happen right in front of you.

---

## 1. First Principles: What Is a Live Model? (And Why Classic Voice Pipelines Hit a Wall)

Before 2024, almost every voice assistant used a **cascaded pipeline**:

```text
User speaks ──► [VAD endpointing] ──► [ASR speech-to-text] ──► [LLM generates full reply] ──► [TTS text-to-speech] ──► Speaker
```

This pipeline is easy to wire up, but it suffers from **four structural bottlenecks**:

1. **Stacked latency**: Every stage waits for the previous one to finish, pushing Time to First Audio (TTFA) to 1.5–3+ seconds.
2. **Lost acoustic nuance**: Converting speech to plain text throws away cadence, tone, hesitation, and timing before the LLM ever sees it.
3. **Awkward "dead air" during thinking & tools**: When a request requires searching flights, checking a calendar, or multi-step reasoning, a cascaded assistant either guesses blindly or freezes in total silence.
4. **Brittle barge-in (interruption)**: If the user changes their mind while the assistant is talking or waiting on an API call, cleanly cancelling stale tools and folding the new utterance into the same conversation state is notoriously messy.

**Modern Live models (Moshi, Mini-Omni, Gemini 4 Live, GPT-Live) unify listening, thinking, tool execution, and speaking on one causal timeline**:
* **Native audio in, native audio out**: Raw streaming audio chunks are projected directly into the Transformer without an external ASR step, and discrete audio tokens stream out in parallel with text.
* **Fast/slow coordination with zero dead air**: For complex requests, the model emits a fast spoken acknowledgment (*"I'll check."*) in milliseconds, launches a **non-blocking** background tool, and reasons **silently** while waiting for the result.
* **True mid-turn interruption**: Whenever new user audio arrives mid-speech or mid-thought, the runtime cancels pending tools, flushes unplayed PCM audio, and injects the interruption directly into the existing `KVCache`.

`nano-live` teaches this entire stack through **4 bite-sized foundational lessons** and **6 clean source files**.

---

## 2. Four Core Concepts From Scratch

### Concept 1: How Does a Transformer "Hear" and "Speak"?

A Transformer only understands vectors and discrete token IDs—not raw sound waves. A Live model builds two bridges:

* **Why "hearing" and "speaking" use two different encoders (Continuous-In, Discrete-Out)**:  
  If a Codec already has an encoder, why does the hearing path use its own continuous encoder? Modern speech LLMs split into two camps—and like **Mini-Omni, Qwen-Omni, MiniCPM-o, and Freeze-Omni**, `nano-live` uses the **asymmetric continuous-in, discrete-out** design:
  * **Input (hearing) stays continuous**: Quantizing audio into discrete IDs loses acoustic detail. Because a Transformer can consume continuous float vectors directly (just like a vision LLM feeds ViT patch embeddings directly into the backbone), a continuous audio encoder avoids quantization loss.
  * **Output (speaking) uses discrete Codec codes (RVQ)**: Autoregressive Transformers excel at discrete next-token classification (cross-entropy), whereas regressing raw waveforms directly is hard to train.
  * Thus, in `nano-live`, the **Codec's encoder** is used only during dataset creation to convert target speech into discrete integer labels, while at inference time the **Codec's decoder** reconstructs `.wav` audio from the model's predicted codes. *(By contrast, **Moshi** uses a symmetric design where both input and output pass through Mimi's discrete codebooks.)*

* **Hearing (continuous streaming audio encoder)**:
  1. Incoming 16 kHz mono PCM audio is sliced into **80 ms chunks (1,280 samples)**.
  2. A causal short-time Fourier transform converts each chunk into a **log-Mel spectrogram** (`16 frames × 64 Mel bins` — the sound's energy spectrum over time).
  3. A 2-layer non-overlapping **`AudioAdapter`** (`Conv1d(kernel=2, stride=2) × 2`, 4× downsampling) compresses each 80 ms chunk into **4 continuous embeddings** injected directly into the Transformer—**zero ASR transcription and zero quantization loss**.
* **Speaking (Codec & RVQ discrete codebooks)**:
  * **Codec = Coder (Encoder) + Decoder**. Just as MP3 or Opus compresses and reconstructs audio, a **Neural Audio Codec** (such as Mimi or SNAC) uses neural networks: its **Encoder** produces discrete target codes during training, and its **Decoder** turns predicted codes back into audible waveforms at inference time.
  * **How does RVQ (Residual Vector Quantization) split a frame?** RVQ is not a complex attention block—it is a stack of **`K` learnable lookup dictionaries (Codebooks)**, literally `K` small `nn.Embedding` tables sitting between the encoder and decoder. One small dictionary lacks fidelity, while one huge dictionary makes softmax explode. RVQ solves this by **chaining `K` small dictionaries to subtract the leftover error (residual) layer by layer—like making change with bills and coins**:
    * Imagine a 1-D analogy where the encoder's acoustic feature is **`83.72`** (in real codecs this happens on vectors):
      * Codebook `k0` picks the closest coarse entry **`80`** (residual left: `3.72`);
      * Codebook `k1` fits the residual, picking **`3.5`** (residual left: `0.22`);
      * Codebook `k2` fits the next residual, picking **`0.20`** (residual left: `0.02`);
      * Codebook `k3` finishes the fine detail, picking **`0.02`**.
    * That single frame becomes **4 tiny integers `[8, 7, 4, 2]`**. Decoding is simply **summing** the 4 looked-up vectors back (`80 + 3.5 + 0.20 + 0.02 = 83.72`) and passing the sum to the decoder! Four tiny 256-entry tables yield `256^4 ≈ 4.29 billion` distinct sound states while remaining naturally coarse-to-fine (`k0` captures coarse structure/pitch; `k1..k3` add timbre and texture).

> **Why does `nano-live` start with `ToyRVQCodec` instead of Whisper + SNAC?**  
> Real neural codecs (Mimi / SNAC) require massive speech datasets to train their encoder, residual codebooks, and decoder. To let you run **zero-download end-to-end training in minutes on a single RTX 4090**, `nano-live` includes a **deterministic, invertible 4-codebook `ToyRVQCodec` stand-in**—an analytical synthesizer acting as a pre-trained 4-codebook codec (`k0` = pitch, `k1/k2` = formants, `k3` = envelope) that outputs playable 16 kHz `.wav` files. From `NanoLiveModel`'s perspective, the interface is 100% identical; once you master the mechanics, swap in **Whisper + Mimi/SNAC + Qwen3-0.6B** via `BaseAudioCodec` in [Stage 2](docs/03_stage2_real_speech.md).

---

### Concept 2: Why RVQ Delay Pattern & `<audio_tail>`?

If every spoken frame has 4 codes `(k0, k1, k2, k3)`, why not predict all 4 codes for frame `t` at the exact same time step?

Moshi and Mini-Omni popularize the **RVQ Delay Pattern**: shift codebook `k` later by `k` time steps relative to the text stream. This solves two things at once:
1. Coarse code `k0` starts immediately alongside the text token—no waiting for fine detail.
2. When predicting fine codebooks `k1..k3`, the model has already committed to `k0` and observed newer context, making synthesis far smoother.

Here is an actual excerpt printed by `examples/inspect_delay_pattern.py` on `<ack>我来查一下。</ack>` followed by `<async_call>` — look at the **diagonal staircase** across `k0..k3`:

```text
 pos  input            text target       k0    k1    k2    k3   state
---------------------------------------------------------------------------
  30  </user_audio>    <ack>             SIL   SIL   SIL   SIL  ack (opening)
  31  <ack>            0xE6 (1st byte)   230   SIL   SIL   SIL  ack ◄ k0 starts immediately
  32  0xE6             0x88              136   219   SIL   SIL  ack ◄ k1 enters 1 step later
  33  0x88             0x91              145   117    23   SIL  ack ◄ k2 enters 2 steps later
  34  0x91             0xE6              230   154    17   207  ack ◄ all 4 streams active!
  ...
  48  0x80             0x82 (last byte)  130   141   208    80  ack (last frame's k0)
  49  0x82             <audio_tail>      SIL     7   169   200  ack ◄ flush step 1 (k1..k3)
  50  <audio_tail>     <audio_tail>      SIL   SIL   131   225  ack ◄ flush step 2 (k2..k3)
  51  <audio_tail>     <audio_tail>      SIL   SIL   SIL    59  ack ◄ flush step 3 (final k3!)
  52  <audio_tail>     </ack>            SIL   SIL   SIL   SIL  ack (clean close)
  53  </ack>           <async_call>      SIL   SIL   SIL   SIL  async_call (strictly silent!)
```

Two common mysteries become crystal clear in one glance:
* **Why 3 `<audio_tail>` tokens?** Because `k3` lags `k0` by `K - 1 = 3` steps. When the last spoken byte finishes emitting `k0` at position 48, its `k1, k2, k3` are still in the pipeline. Three `<audio_tail>` steps cleanly flush that final frame before `</ack>` closes.
* **How does the model stay quiet while thinking?** Outside `<ack>` and `<speak>`, all 4 audio targets are explicitly supervised as `SIL` (`AUDIO_SILENCE`) with a dedicated silence loss term—so the model learns *in its weights* to keep its mouth shut during `<think>` and `<async_call>`.

---

### Concept 3: One Model, Two Axes — Temporal Backbone + Depth Audio Head

Predicting 4 audio codebooks independently at step `t` makes pitch and timbre disagree. Inspired by **RQ-Transformer** and **Moshi**, `nano-live` splits generation across two orthogonal axes:

1. **Temporal Axis (`Transformer`, 12 layers in `small`)**: Advances across time `t = 0, 1, 2, ...` using RoPE, GQA, SwiGLU, and an explicit incremental `KVCache`. It understands user audio, decides when to think or call tools, and outputs the next text/control token `y_t`.
2. **Depth Axis (`DepthAudioHead`, compact 2-layer causal Transformer)**: Inside a **single time step `t`**, it takes `[h_t; emb(y_t)]` as context and autoregressively predicts `k = 0 → 1 → 2 → 3` one codebook after another. Codebook `k` conditions directly on `0..k-1` at tiny compute cost.

> **Why a 275-token byte + control vocabulary?**  
> `256` raw UTF-8 bytes + `19` Live control tokens = `275` total tokens. It handles English, Chinese, and arbitrary JSON tool calls natively with zero `<unk>` tokens, zero external tokenizer downloads, and a tiny embedding table that converges fast on a single GPU.

---

### Concept 4: Encoding Async Thinking, Non-Blocking Tools & Barge-In Into One Sequence

How does a Live model learn Gemini 4 Live / GPT-Live style behavior—*"acknowledge fast, call tool asynchronously, think silently, speak when ready, abort cleanly on interruption"*—instead of relying on hardcoded external glue?

`nano-live` makes the entire live state machine part of the model's own causal token sequence:

```text
Step 0  [User speaks]       <user_audio> continuous Mel embeddings </user_audio>   (loss masked: MASK)
Step 1  [🔊 Fast ack]       <ack> I'll check. </ack>                               (audio ACTIVE — low TTFA!)
Step 2  [⚙️ Non-blocking]   <async_call> {"name":"search_flights",...} </async_call>
                                                                                   (SILENT — spawns asyncio.Task)
Step 3  [🤫 Background]     <think> Check the request details....                  (SILENT — thinks while tool runs!)
   ├── Path A (Normal):     </think> ──► tool finishes, injects <tool_result>{...}</tool_result> into KVCache
   │                        ──► <think> Summarize the result. </think>             (SILENT integration)
   │                        ──► <speak> CA104 takes 273 minutes. </speak>          (audio ACTIVE — final answer)
   │                        ──► <idle>                                             (playback drains → status IDLE)
   │
   └── Path B (Barge-in):   User interrupts mid-thought! Runtime cancels pending tool, clears unplayed PCM,
                            and writes <user_interrupt><user_audio>new speech</user_audio></user_interrupt>
                            directly into the SAME KVCache
                            ──► model drops the old task and pivots into a fresh <ack> → <async_call> → <speak> → <idle>!
```

A subtle but crucial training detail: in the synthetic interrupt episodes, `aborted_think` is truncated at a **random byte offset** (anywhere from 1 byte to the full thought) before `<user_interrupt>`. That teaches the model to recover gracefully no matter *which exact millisecond* the user cuts in.

---

## 3. Architecture Overview

Putting all four lessons together yields the complete `nano-live` dataflow:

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

---

## 4. Guided Hands-On Learning Path (4 Progressive Mini-Labs)

You do not need a GPU just to explore how everything works. Follow these four labs in order:

### Setup

Requires Python ≥ 3.10 with matching `torch` and `torchaudio` (verified on PyTorch 2.9 + CUDA 12.8). Install in editable mode from the repository root:

```bash
python -m pip install -e .
```

### Lab 1: See the RVQ Delay Staircase & Loss Masks With Your Own Eyes (~30s, CPU)

```bash
python examples/inspect_delay_pattern.py
python examples/inspect_delay_pattern.py --scenario interrupt
```

**What to look for**:
* Every `<mel>` slot inside `<user_audio>` is marked `MASK` (`-100`, excluded from loss).
* Inside `<ack>` and `<speak>`, watch `k0 → k1 → k2 → k3` light up diagonally and flush over the 3 `<audio_tail>` rows.
* Inside `<async_call>` and `<think>`, all 4 audio columns flip immediately to `SIL`. In `--scenario interrupt`, notice `<think>` cut mid-sentence right before `<user_interrupt>`.

### Lab 2: Watch Non-Blocking Tools & Mid-Thought Barge-In Live (~30s, CPU)

```bash
python examples/custom_tool_session.py
python -m unittest discover -s tests -v
```

**What to look for**:
* `custom_tool_session.py` walks through `IDLE → IN_PROGRESS`, launches `lookup_shelf(A)` asynchronously, enters `THINK` while it runs, triggers a barge-in (`TOOL CANCELLED lookup_shelf(A)` + playback flush), pivots to `lookup_shelf(B)`, and returns to `IDLE`.
* All 16 unit tests complete in ~2 seconds. Pay special attention to `test_fp32_cache_equivalence_with_audio_and_tool_chunk`, which verifies that streaming chunked audio + tool-result `KVCache` prefill matches a single full-sequence forward pass within `atol=1e-4`.

### Lab 3: 30-Minute Guided Code Reading Roadmap (~1,150 LOC Total)

Read the 6 files bottom-up in this exact order:

| Time | File | Lines | Core Concepts to Trace | Paper / Industry Parallels |
| ---: | :--- | ---: | :--- | :--- |
| 4 min | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 byte+control vocab, 4-stream delay & undo, `<audio_tail>` flushing | [Mini-Omni][mini-omni], [Moshi][moshi] delay pattern |
| 4 min | [nanolive/codec.py](nanolive/codec.py) | 112 | Stateful causal log-Mel, `BaseAudioCodec` hook, invertible formant WAV synth | [Moshi][moshi] streaming codec |
| 7 min | [nanolive/model.py](nanolive/model.py) | 236 | Non-overlapping `AudioAdapter`, RoPE/GQA/SwiGLU, incremental `KVCache`, `DepthAudioHead` | [RQ-Transformer][rq], [Moshi][moshi] temporal + depth |
| 5 min | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 zero-ambiguity scenarios, `(entity, slot)` holdout split, random `aborted_think` cuts, masking | [Gemini 4 Live][gemini], [GPT-Live][gpt-live] |
| 4 min | [nanolive/train.py](nanolive/train.py) | 137 | Multi-task loss (text + audio + silence), CUDA BF16, 3 Live-specific val metrics | [Mini-Omni][mini-omni] joint training |
| 6 min | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` state machine, `asyncio.Task` tools, interruptible PCM queue & cache rollback | [Gemini Live async tools][gemini-tools], [GPT-Live][gpt-live] |

### Lab 4: Train From Scratch & Run Streaming Inference (GPU / CPU)

Three size presets are built in: `tiny` (3.9M params), `small` (21.0M params, recommended for RTX 4090), and `medium` (85.3M params).

```bash
# 1) Fast 30-step smoke test (training + validation + checkpoint saving)
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke

# 2) Full single-GPU RTX 4090 run (21M small preset, 2,400 train / 240 held-out val episodes)
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 3) Guided demo (fixed protocol text; audio codes generated live by your checkpoint's DepthAudioHead)
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided

# 4) Free autonomous demo (your trained checkpoint freely decides direct reply, ack, tool JSON, silent thinking, and barge-in!)
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

> Editable installs also expose `nanolive-train` and `nanolive-demo` CLI commands. Both demos print millisecond timelines, report TTFA, and export playable 16 kHz `.wav` files to `outputs/`.

---

## 5. RTX 4090 Benchmarks

Training writes `checkpoints/*/metrics.json` tracking standard loss plus three Live-specific metrics:
* `control_token_acc`: accuracy on live state transitions (`<ack>`, `<async_call>`, `<think>`, `<speak>`, `<idle>`);
* `think_silence_acc`: fraction of `<think>` / `<async_call>` steps where the audio head predicts `AUDIO_SILENCE`;
* `speak_active_acc`: fraction of `<ack>` / `<speak>` steps where the audio head predicts active audio codes.

| Preset | Params | Val Loss | Control Acc | Think Silence Acc | Speak Active Acc | Throughput (tok/s) | Peak VRAM |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` (30-step smoke) | 3.9M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |
| `small` (formal run) | 21.0M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |

| Demo Scenario (`small` ckpt) | Guided TTFA | Free (`--free`) TTFA | Free Autonomous Completion | Exported WAV |
| :--- | :--- | :--- | :--- | :--- |
| Direct (fast reply) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `direct.wav` |
| Async (tool + background think) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `async.wav` |
| Interrupt (mid-thought barge-in) | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `interrupt.wav` |

---

## 6. Deep-Dive Guides & Stage 2 Real-Speech Roadmap

Ready to go deeper—or upgrade this skeleton into a **real human-speech 4090 Live model**? Read the companion guides (written in Chinese with standard English technical terms):

1. **[docs/01_architecture.md](docs/01_architecture.md)** — Architecture & timing deep dive (stateful causal STFT, why non-overlapping `Conv1d` makes chunked streaming identical to batch mode, RoPE + GQA + incremental `KVCache` masks, and the 2-layer causal `DepthAudioHead`).
2. **[docs/02_training_and_eval.md](docs/02_training_and_eval.md)** — Data, training & evaluation design (eliminating direct-vs-async intent ambiguity, `(entity, slot)` compositional holdout split, random raw-byte `aborted_think` truncation, loss masking, and metric denominators).
3. **[docs/03_stage2_real_speech.md](docs/03_stage2_real_speech.md)** — Stage 2 real-speech fine-tuning roadmap (swapping `ToyRVQCodec` + tiny backbone for **streaming Whisper + SNAC + Qwen3-0.6B** via `BaseAudioCodec` in a 3-stage single-4090 recipe).

Released under the [MIT License](LICENSE).

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[rq]: https://arxiv.org/abs/2203.01941
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
