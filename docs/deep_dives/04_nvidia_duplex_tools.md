# 04. NVIDIA 全双工工具调用双路线：VoiceChat-11B & Frontend-Backend

[← 上一篇：03 Thinking Machines](03_thinking_machines.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：05 Qwen-Omni & DuplexOmni →](05_qwen_omni_and_duplexomni.md)

> **一句话定位**：NVIDIA 在 2026 年 9 月背靠背发布了两条截然不同的全双工语音工具调用工业解法——**路线 A（`NemotronLabs VoiceChat-11B`）** 在单模型 80 ms 时钟上挂出独立 `Function Head`，靠 `fast-decode` / `fast-inject` 脱离实时节拍跑工具；**路线 B（`Frontend-Backend`）** 让前台全双工模型只管聊天、过渡垫话和复述，把选工具、填参数和多步执行彻底外包给 **LangGraph** 文本代理。两篇工作同源对照，直接把“单模型内置 vs 前后台解耦”的真实得失量化了出来。

---

## 1. 双路线定位与四维能力坐标

| 对比项 | 路线 A：NemotronLabs VoiceChat-11B | 路线 B：Frontend-Backend |
| :--- | :--- | :--- |
| **论文与时间** | [*NemotronLabs VoiceChat: An Open Full-duplex Speech-to-Speech Model with Tool Calling Capabilities*](https://arxiv.org/abs/2609.21967)（v1 2026-09-18，v2 2026-10-01，模型卡 2026-08-03） | [*A Frontend-Backend Architecture for Tool Calls in Full-Duplex Speech Models*](https://arxiv.org/abs/2609.19334)（v1 2026-09-16，v2 2026-09-18） |
| **核心思路** | **单模型内置独立 Function Head**：主干同时输出口语文本与结构化工具调用 | **前后台彻底解耦**：前台只发委派信号并说过渡语，LangGraph 后端选工具、填参数、跑多步链再返自然语言 |
| **开源状态** | **高度开源**：[HF 11B 权重](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)（OpenMDW 1.1）+ Apache-2.0 C++ 实时推理栈 [NVIDIA/NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) + Python 参考推理 [NVIDIA-NeMo/Speech](https://github.com/NVIDIA-NeMo/Speech) | 论文与复用组件（LangGraph / VoiceChat-TTS）公开；**B 专用微调权重、tokenizer 与完整前后台服务源码 `[未公开]`** |
| **听与转写** | 600M 因果 FastConformer（80 ms）共享感知 + 侧路 RNN-T 实时转写；主干直接吃音频 embedding | 600M Parakeet 流式编码器；9B 主干同时挂 ASR head 与 agent-text head；委派时把转写交给后端 |
| **常规全双工** | 支持：80 ms 时钟逐帧输出 `BOS/EOS/PAD` 控制话轮，RNN-T 启发式可辅助补发边界 | 支持：前台负责常规双工、打断停播与模型生成过渡语（filler） |
| **工具执行期接管** | **论文明确限制执行期不可 barge-in**：C++ 快路径活跃时跳过感知，等待态虽继续转写但无接管旧工具事务的路径 | **执行期强制前台输出 `PAD` 静音**，恢复点为后端答复预填；执行期取消与淘汰旧结果 `[未公开]` |

> **核验说明**：源码定位对应 `NeMo-Speech.cpp` [`abb0523`](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8)、`NVIDIA-NeMo/Speech` [`097dfe9`](https://github.com/NVIDIA-NeMo/Speech/tree/097dfe9e2f55baf653b83035868bdc89849f1b47) 与 HF 模型配置 [`443794e`](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/tree/443794ea956ef0065f001967ffd00e77f519cb39)。

---

## 2. 双路线架构与毫秒级时序

### 路线 A（`VoiceChat-11B`）：共享 Hybrid Mamba/Transformer 主干 + 双输出头

- **感知前端**：16 kHz 单声道 → 128-bin log-Mel（25 ms 窗 / 10 ms hop）→ 24 层宽 1024 因果 FastConformer（8× 下采样至 **80 ms/帧**，左看 70 帧、右看 0 帧）→ 侧路 RNN-T（1,024 BPE + blank）输出流式字幕。
- **核心主干与双头**：投影后的音频 state 与上一帧 `agent-text`、`function` token embedding 按 **1:1:2** 融合，进入 **`NVIDIA-Nemotron-Nano-9B-v2-Base`**（Hybrid Mamba/Transformer 混合架构）。同一次前向产出口语 `agent-text` logits 与隐藏态，再经独立的 `function_head.weight` 投影出工具通道 logits，两路各自采样并回流到下一帧。
- **声学合成（`VoiceChat-TTS`）**：**778M Gemma 3 声学主干 + 199M codec**，吃进 `agent-text` 和 3 s 参考音色（1 帧 80 ms 文本前瞻、4–8 步 MoG refinement），输出 **22,050 Hz / 12.5 Hz / 31 级 RVQ（每本 1,024）**（C++ WebSocket 重采样输出 24 kHz PCM16）。

### 路线 B（`Frontend-Backend`）：前台 Duplex STT + LangGraph + 复述 TTS

- **前台**：600M Parakeet（80 ms embedding 帧）+ 9B 主干同步吐用户转写（`<user_eos>` 封口）与助手文本；遇到需工具的问题先由模型自主生成约 1 s 口语过渡段 `<tc_bos> filler <tc_eos>`，顺带给 ASR 多留一点收尾窗口；
- **后台**：`<tc_eos>` 一闭合即把带 `<user_eos>` 的用户转写交给 LangGraph（`agent ↔ tools` 多步循环），算完返回**完整自然语言答复**；
- **复述输出**：前台将后台答复包进 `<pf_bos>…<pf_eos>` 预填进上下文，随后从 `<agent_bos>` 开始逐字复述交给支持显式停播符的 `VoiceChat-TTS`。

### 两条路线完整时序对照

```text
[路线 A · VoiceChat-11B · 80 ms 模型时钟，快路径脱离实时节拍]
用户 PCM    ──▶ FastConformer ─┬─▶ RNN-T 实时转写
                               └─▶ Nemotron-Nano-9B ─┬─▶ agent-text ──▶ VoiceChat-TTS (31-RVQ)
                                                     └─▶ Function Head (独立通道)
工具通道    PAD … <SOTC> ══ fast-decode (全速零音频) ══ <TOOLCALL>{...}</TOOLCALL> <EOTC>
                                                               │
外部执行器                                                     ├──▶ 执行工具 ─────▶ JSON 结果
播放轨                                                         └──▶ 预配置 ack ──▶ 余时静音
工具通道    JSON ══ fast-inject (全速零音频写KV/递归态) ══▶ 恢复常规语音回复 (或继续调工具)

[路线 B · Frontend-Backend · t=0 为用户话尾]
用户 PCM    ──▶ Duplex STT ────▶ ASR … <user_eos> ──────────────────┐
agent-text       PAD (~640 ms) → <tc_bos> 模型生成 filler (~1s) <tc_eos> ─┤
                                                                    ▼
LangGraph 后端   [agent ↔ tools 多步执行，产出完整自然语言答复] ◄── 收到转写
agent-text       执行期间强制 PAD 静音 ──▶ <pf_bos> 后端答复 <pf_eos> ──▶ <agent_bos> 复述
VoiceChat-TTS    播放 filler ────────────▶ 静音 ─────────────────────────▶ 播放正式答复
```

---

## 3. 音频接口与特殊控制 Token 全清单

| 路线与通道 | 精确 Token / ID | 运行语义与源码细节 |
| :--- | :--- | :--- |
| **A · agent-text / TTS** | `BOS` `<s>` **`1`**，`EOS` `</s>` **`2`**，`PAD` `<SPECIAL_12>` **`12`** | 开说、停播、静默；C++ 运行时（[`pipeline.cpp#L644`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L644-L660)）显式按字面解析以规避 GGUF 元数据里 `eos=12, pad=0` 的偏差 |
| **A · Function Head** | `<SOTC>` = `<SPECIAL_20>` **`20`**，`<EOTC>` = `<SPECIAL_21>` **`21`**，`<EOTR>` = `<SPECIAL_22>` **`22`** | 调用开始、调用结束、结果结束（空闲帧监督为 `PAD`）；C++ 运行时显式解析 `SOTC/EOTC`，结果注入结束靠队列耗尽触发 |
| **A · 提示与负载块** | `<AVAILABLE_TOOLS>`、`<TOOLCALL>`、`<TOOL_RESPONSE>`、`<TOOL_ACK_MESSAGES>` | 调用体为含 `name`/`arguments` 的 JSON 列表；C++ `strip_tool_acks` 在 prefill 前剥离 `<TOOL_ACK_MESSAGES>` 仅供运行时挑选确认语 |
| **B · agent-text / ASR / TTS** | `<agent_bos>`、`<tc_bos>`、`<tc_eos>`、`<pf_bos>`、`<pf_eos>`、`<pad>`、`<user_eos>`、TTS interruption token | 常规开说、委派过渡起止、自然语言预填起止、静音与 ASR 端点；B 专用 tokenizer ID `[未公开]`，共用 VoiceChat-TTS 11B 配置里停播 `eos_token="</s>"` ID 为 **`2`** |

---

## 4. 推理运行时循环与“为何工具期不可 Barge-in”（源码实锤）

在 [`NeMo-Speech.cpp/src/s2s/pipeline.cpp`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1317-L1746) 中，常规每帧按 `llm_step → rnnt_eou_step → apply_rnnt_turn_taking → rnnt_display_step → tts_step` 推进（WebSocket 默认每调用处理 2 帧 = 160 ms）。一旦工具触发，运行时进入三个非常值得细看的状态：

1. **`fast-decode` 与 `fast-inject` 脱离 80 ms 时钟全速推进**：
   - chunk 末检出 `<SOTC>` 后，进入 `WaitingForRequest`，后台线程 `fast_extract_tool_tokens` 用**全零音频 embedding** 全速调 `llm_step`（上限 512 步）直到吐出 `<EOTC>` 并解析合法 JSON，发 `response.function_call_arguments.done` 给客户端执行；
   - 结果回来后，`fast_inject_response_tokens` 同样用**全零音频 embedding** 把 `<TOOL_RESPONSE>` token 全速灌过 Hybrid Mamba/Transformer 的 Attention KV 与 Mamba 递归态，再补齐时间轴计数。
2. **工具确认语（`SpeakingAck`）强占固定模型时间**：
   - 确认语并非模型自由生成，而是服务端按工具名从配置 `ack_messages: list[str]` 选一句，强行覆写 `agent-text` 为 `BOS + 文本 + PAD 尾巴 + EOS`；
   - `PAD` 尾巴长度固定为 `max(17, ceil(0.5 * ack.size()))` —— **最少强占 17 帧 = 1.36 秒模型时间**！即便外部工具 100 ms 就返回了，结果也要先排队等 `SpeakingAck` 耗尽才能处理。
3. **为什么工具执行期无法实现真正的 Barge-in？（三大源码根因）**：
   - **根因 ①（快路径直接丢输入音频）**：在 `fast-decode` / `fast-inject` 线程活跃期间，`process_chunk` 在写入 `audio_buffer` **之前就提前返回零 PCM**，直接跳过感知与 RNN-T；
   - **根因 ②（等待态无事务接管路径）**：进入 `SpeakingAck` / `WaitingForResponse`（默认超时 125 帧 ≈ 10 s）后，虽然普通帧恢复了感知与转写、RNN-T 启发式甚至可以发 `EOS` 把当前确认语静音，但它**既不清空 ack 队列，也不撤销外部工具事务**；
   - **根因 ③（无 `call_id` 匹配与 `response.cancel`）**：[`s2s_realtime.cpp#L301-L555`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/server/http/s2s_realtime.cpp#L301-L555) 把收到的 `function_call_output` 直接推进 FIFO 而不按 `call_id` 校验事务，也没有 `response.cancel` 事件分派。

> **结论**：这组源码证据给出了全双工系统设计最经典的一条铁律——**“通话还在线、能听见用户声音” ≠ “模型能打断在途工具并丢弃过期结果”**，后者必须有显式的事务代次与取消协议。

---

## 5. 训练数据配方与 Loss 设计

### 路线 A（`VoiceChat-11B`）：极高稀疏通道权重 + 结果正文屏蔽
- **数据配方**：CPT 阶段 95% 双角色伪对话 + 5% 单轮 QA（无工具，function 通道纯学 `PAD`）；SFT 阶段混入 **7,000 小时 / 26.8 万段**多代理生成的可执行工具对话（占 26% 采样比），随机截断助手回合留 **8 帧（640 ms）重叠**、注入用户 backchannel，且把普通 `agent-text` 目标右移 2 帧（160 ms）而保持 function 时间戳原位。
- **精确 Loss 配方**（[论文 §3.1–3.2](https://arxiv.org/html/2609.21967v2#S3)）：
  - SFT 总目标：$0.5 \times (\mathcal{L}_{\text{text}} + \mathcal{L}_{\text{FC}}) + 0.5 \times \mathcal{L}_{\text{T2T}}$；
  - `agent-text` 权重：`BOS / EOS / 内容 / PAD` = **`12.5 / 7.5 / 5 / 1`**；
  - `Function Head` 权重：`调用内容 / <SOTC> / <EOTC> / <EOTR> / PAD` = **`64 / 6 / 6 / 3 / 0.3`**（用高达 213 倍的内容/PAD 权重比对抗工具调用极度稀疏！）；
  - **工具结果正文 loss mask 为 0**，仅保留 `<EOTR>` 监督以教会模型识别结果结束边界。

### 路线 B（`Frontend-Backend`）：多模型合成 + 预填复述微调
- **数据配方**：基于 530k h 预训练 / 111k h SFT / 16k h ASR + **8.5k h 多轮工具数据**（Nemotron 3 Nano / Gemma-4-31B / Qwen3.5-397B / Qwen3-235B 模拟生成并经 WER/CER 回验）。
- **时序标注与微调**：普通 `<agent_bos>` 标在用户话尾后 ~320 ms；工具回合再推迟 ~320 ms 起 `<tc_bos>` 约 1 s filler → `<tc_eos>` → 约 1 s 模拟等待 → 插入 `<pf_bos>自然语言答复<pf_eos>`（对应音频静音、ASR 填 PAD、**整个预填区屏蔽 loss**）→ `<agent_bos>` 监督复述。仅需从 VoiceChat 基座微调约 **9k steps**（LR `3e-5`）。

---

## 6. 工程现实、实测对比与各自代价

| 评测维度 | 路线 A：VoiceChat-11B（单模型） | 路线 B：Frontend-Backend（30B / 235B 后端） |
| :--- | :--- | :--- |
| **语音 BFCL 平均准确率 (↑)** | **56.1%**（Simple 58.5 / Parallel-Multiple 27.5 / Irrelevance 89.6） | **74.6%**（30B-extASR；Simple 80.1 / Parallel-Multiple **61.1**） |
| **FDB3 工具能力 (↑)** | Selection F1 **82.5%** / Arg **42.2%** / Pass@1 **33.0%** | 30B：`74.6 / 52.8 / 44.0` (Res-Q 54.0)；**235B**：`71.7 / 55.2 / 48.0` (Res-Q **67.0%**) |
| **常规全双工轮替与打断** | FDB1 smooth **81.5% / 448 ms**；打断 **100% / 480 ms**（质量 4.33/5）；FDB1.5 附和续说 **93%** | 内部轮替 **438 ms** / BI **99% (395 ms)**；FDB1 打断 **89.5% / 349 ms**（质量 4.04/5） |
| **工具回合延迟与部署** | H100 4 并发每 160 ms 块处理 **118 ms p95**；端侧 Q4_K_M 需 **≥16 GB 显存**；建议每会话 **≤5 个工具**、上下文 ~2 分钟 | 话尾至 filler **0.80 / 0.72 s**，至**首个正式答复中位 2.80 / 3.14 s**（外加外部 ASR ~0.30 s）；需同时维护前台与大模型后端 |

### 两条路线的核心取舍
- **路线 A 赢在轻量本地化与低耦合，但卡在复杂参数与长工具链**：工具选择高达 82.5%，实参骤降至 42.2%、Pass@1 仅 33.0%，且预配置确认语重复感强、快回包反被 1.36 s ack 尾巴拖慢；
- **路线 B 赢在复杂工具与后端可热插拔，但付出了延迟、停顿误抢与状态漂移代价**：换上 235B 后端让 Res-Q 直接大涨 13 个百分点，但引入了 ~3 秒正式回复延迟、CANDOR 停顿误抢话率从 **53.2% 恶化到 68.2%**，且前台语音上下文与 LangGraph checkpointer 分离，**用户在前台改口或追问很容易造成前后端状态漂移**。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

1. **`nano-live` 反而在“工具期打断接管”上保留了关键优势**：
   - 在 [`nanolive/stream_infer.py#L96-L238`](../../nanolive/stream_infer.py#L96-L238) 中，工具协程、`<think>` 生成与 `_play()` 彼此独立，外部 `interrupt()` 能在工具等待或思考途中立刻唤醒循环、取消 `pending` 并转向新问题——避免了 `VoiceChat-11B` 工具期锁死接管的交互僵局。
2. **三个可以直接从 NVIDIA 双路线吸收的升级点**：
   - **给事务绑定 `call_id` + `turn_epoch`**：显式规避 `NeMo-Speech.cpp` FIFO 不核对 `call_id` 导致的旧包错配，也避免 B 路线的前后台状态漂移；
   - **学习 A 的 `fast-decode` / `fast-inject` 意识**：`nano-live` 的 `<async_call>` 已经按算力全速解码、`<tool_result>` 已经一次 `_prefill()` 注入——下一步应增加 JSON 语法约束、测量长工具结果 prefill 对事件循环的阻塞，必要时改成带代次校验的分段可中断 prefill；
   - **何时引入独立 `Function Head`**：当前单流段落协议最适合先跑通协议与接管；如果未来升级为 80 ms / 200 ms 真全双工且要求**同一时间步一边说 `<ack>` 一边吐工具参数**，再在共享主干上挂出独立 `function_head` 并借鉴 A 的稀疏高权重配方（调用内容 vs PAD 高权重比 + 结果正文 mask loss）。
