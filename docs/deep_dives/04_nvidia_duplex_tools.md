# 04. NVIDIA 全双工工具调用双路线：VoiceChat-11B & Frontend-Backend

[← 上一篇：03 Thinking Machines](03_thinking_machines.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：05 Qwen-Omni & DuplexOmni →](05_qwen_omni_and_duplexomni.md)

> **30 秒看懂这一篇在讲什么**  
> 给全双工语音模型接“查天气、订机票、调 API”的工具能力，工程界一直分裂成两派：**单模型内置派**（省去下游代理、延迟低、本地好部署）vs **前后台解耦派**（把选工具和填参数外包给最强文本大模型）。  
> **NVIDIA 在 2026 年 9 月背靠背发了两篇同源论文**，正好把这两条路在同一底座上做了一次正面工业级对比：  
> - **路线 A（`NemotronLabs VoiceChat-11B`）**：在 80 ms 的 Hybrid Mamba/Transformer 语音主干上**挂出一个独立 `Function Head`**，遇工具就脱离 80 ms 时钟全速跑 **`fast-decode` / `fast-inject`**（权重与 Apache-2.0 C++ 推理栈全开源）；  
> - **路线 B（`Frontend-Backend`）**：前台 9B 全双工模型只管聊天、说 1 秒过渡语（filler）和复述答案，把选工具、填参数、多步执行全部交给可热插拔的 **LangGraph** 文本代理（30B / 235B）。  
> 两篇合读，直接把“单模型会选不会填、外包强脑慢 3 秒且易状态漂移、以及为什么两条路线都卡死**工具执行期打断（Barge-in）**”的真相全量化了出来！

---

## 1. 先立全景：双路线定位、开源边界与四维能力坐标

下述源码定位对应固定提交：`NeMo-Speech.cpp` [`abb0523`](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8)、`NVIDIA-NeMo/Speech` [`097dfe9`](https://github.com/NVIDIA-NeMo/Speech/tree/097dfe9e2f55baf653b83035868bdc89849f1b47) 与 HF 11B 配置 [`443794e`](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/tree/443794ea956ef0065f001967ffd00e77f519cb39)：

| 对比维度 | 路线 A：NemotronLabs VoiceChat-11B | 路线 B：Frontend-Backend |
| :--- | :--- | :--- |
| **出处与时间** | [arXiv:2609.21967](https://arxiv.org/abs/2609.21967)（v1 2026-09-18 / v2 10-01，模型卡 08-03） | [arXiv:2609.19334](https://arxiv.org/abs/2609.19334)（v1 2026-09-16 / v2 09-18） |
| **开源程度** | **高度开源**：[HF 11B 权重](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)（OpenMDW 1.1）+ Apache-2.0 C++ 运行时 [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp) + Python 参考栈 [NVIDIA-NeMo/Speech](https://github.com/NVIDIA-NeMo/Speech) | 论文与复用组件（LangGraph / VoiceChat-TTS）公开；**B 专用微调权重、tokenizer 与完整前后台服务源码 `[未公开]`** |
| **听与转写** | 600M 因果 FastConformer（80 ms）共享感知；侧路 RNN-T 输出实时字幕，主干直接消费音频 embedding | 600M Parakeet 流式编码器（80 ms）；9B 主干同时挂 ASR head 与 agent-text head；委派时把转写交给后端（部分评测换外部 ASR） |
| **说与常规双工** | `agent-text head` 控内容与边界，RNN-T 启发式可补发 `BOS/EOS`，`VoiceChat-TTS` 连续合成 | 前台管常规双工、模型自生成过渡语（filler）并在后端返回后复述；`VoiceChat-TTS` 接上游显式停播符 |
| **工具决策与执行** | **独立 `Function Head`** 直接输出工具名与 JSON 参数，外部执行器回传后写回 function 通道 | 前台只发委派信号；**LangGraph 后端**选工具、填参数、跑多步链，返回完整自然语言答复 |
| **工具执行期接管** | **论文明确限制执行期不可 barge-in**：C++ 快路径丢音频，等待态虽恢复转写但无接管已发事务的路径 | **执行期前台强制输出 `PAD` 静音**，直到后端答复预填；执行期取消与淘汰旧结果 `[未公开]` |

---

## 2. 核心架构：看图拆懂「单模型双头」vs「前后台外包」（先看总图，再分步拆解）

先看下面这张左右正面架构对照图建立坐标：**左边是路线 A 如何把工具通道塞进 80 ms 单模型并借快路径加速；右边是路线 B 如何让前台只负责说过渡语与复述、把工具大脑彻底交给 LangGraph**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_dual_routes_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_dual_routes_architecture.light.png">
    <img alt="NVIDIA VoiceChat-11B vs Frontend-Backend Dual-Route Architectures" src="../../assets/deep_dives/04_nvidia_dual_routes_architecture.light.png" width="100%">
  </picture>
</p>

### 路线 A（`VoiceChat-11B`）：怎么在 80 ms 语音流里多长出一个「工具通道」？

整套标称 **11B** 的系统由三段串联而成（核验自 [论文 §2](https://arxiv.org/html/2609.21967v2#S2) 与 [`pipeline.cpp#L247`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L247-L315) / [`heads.cpp#L54`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/llm/heads.cpp#L50-L70)）：

1. **80 ms 因果感知 + 侧路 RNN-T**：16 kHz 单声道波形先变 128-bin log-Mel（25 ms Hann 窗 / 10 ms 步幅），经 **24 层、宽 1024 因果 FastConformer（600M）** 做 8× 下采样，得到每 **80 ms** 一个 encoder state（注意力左看 70 帧、右看 0 帧，零未来延迟）；原始 state 同时喂给侧路 **RNN-T（1,024 BPE + blank）** 产出流式转写，并在话轮启发式里辅助补发 `BOS / EOS`。
2. **Hybrid Mamba/Transformer 主干 + 1:1:2 融合 + 双输出头**：
   - 投影后的音频 state、上一帧 `agent-text` 嵌入与上一帧 `function` token 嵌入按 **`1 : 1 : 2`** 融合，送入 **`NVIDIA-Nemotron-Nano-9B-v2-Base`**（Hybrid Mamba / Transformer 混合主干，单步同时更新 Attention KV 与 Mamba 递归态）；
   - 同一次前向产出 `agent-text` logits 和共享 hidden state，再由独立的 **`function_head.weight`** 从同一个 hidden state 投影出工具通道 logits——两路各自采样，并在下一帧双双回流！
3. **流式语音合成（`VoiceChat-TTS`）**：消费 `agent-text` 与边界符，内部是 **778M Gemma 3 声学主干 + 199M codec**（吃 3 秒参考音色、带 1 帧 80 ms 文本前瞻、通常跑 4–8 步 MoG refinement），输出 **22,050 Hz / 12.5 Hz / 31 级 RVQ（每本 1,024）**（C++ WebSocket 重采样输出 24 kHz PCM16）。

---

### 路线 B（`Frontend-Backend`）：为什么宁可让前台“把答案再复述一遍”？

路线 B 的判断很务实：**9B 语音模型学不好复杂的多参数 JSON 和 5 步嵌套 API 规划，不如干脆别让它学！**（[论文 §3–4](https://arxiv.org/html/2609.19334v2#S3)）

1. **前台 Duplex STT（600M Parakeet + 9B 主干）**：把 80 ms 音频嵌入、上一帧用户转写和上一帧助手文本对齐融合，单次解码同时产出用户转写（以 `<user_eos>` 封口）与助手口语文本；
2. **模型自生成 1 秒过渡语（filler）顺便等 ASR 收尾**：当模型发现需要查工具时，它不立刻硬切，而是先吐 **`<tc_bos> 约 1 秒自然过渡语 <tc_eos>`**（例如“好的，我帮你查一下航班信息”），**趁说过渡语这 1 秒让 ASR 把用户话尾彻底收完整**，直到 `<tc_eos>` 闭合才把带 `<user_eos>` 的转写发给后端；
3. **LangGraph 多步代理 + 预填复述（Prefill-and-Repeat）**：
   - 后端 **LangGraph** 按 thread 独立维护消息历史，在 `agent ↔ tools` 节点间循环调用外部工具（后端大模型可随时从 7B 热插拔升级到 30B 甚至 235B，无需重训前台！），直到拼出**完整自然语言答复**；
   - 答复回来后，前台把它包进 **`<pf_bos> 完整答复 <pf_eos>`** 预填进上下文（这一段不发声！），再紧接着从 **`<agent_bos>`** 开始逐字复述交给 `VoiceChat-TTS` 播音——这样整套语调、音色和打断停播都与常规闲聊 100% 统一！

<details>
<summary><b>展开查看：路线 A 与路线 B 音频规格及特殊控制 Token 全清单（含 C++ GGUF 避坑注记）</b></summary>

| 路线与通道 | 精确符号 / ID | 运行语义与源码实证 |
| :--- | :--- | :--- |
| **A · `agent-text` / TTS** | `BOS` `<s>` = **`1`**，`EOS` `</s>` = **`2`**，`PAD` `<SPECIAL_12>` = **`12`** | 开说、停播、静默；C++（[`pipeline.cpp#L644`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L644-L660)）直接按字面解析以规避 GGUF 元数据里 `eos=12, pad=0` 的偏差 |
| **A · `Function Head`** | `<SOTC>` = `<SPECIAL_20>` **`20`**，`<EOTC>` = `<SPECIAL_21>` **`21`**，`<EOTR>` = `<SPECIAL_22>` **`22`** | 调用开始、调用结束、结果结束（空闲帧监督 `PAD`）；C++ 显式解析 `SOTC/EOTC`，结果结束改由队列耗尽触发 |
| **A · 提示与负载块** | `<AVAILABLE_TOOLS>`、`<TOOLCALL>`、`<TOOL_RESPONSE>`、`<TOOL_ACK_MESSAGES>` | `<TOOLCALL>` 内为含 `name`/`arguments` 的 JSON list；C++ `strip_tool_acks` 在 prefill 前剥离 `<TOOL_ACK_MESSAGES>` 仅供运行时挑选确认语 |
| **B · `agent-text` / ASR / TTS** | `<agent_bos>`、`<tc_bos>`、`<tc_eos>`、`<pf_bos>`、`<pf_eos>`、`<pad>`、`<user_eos>`、TTS interruption token | 常规开说、委派过渡起止、预填起止、等待静音与 ASR 端点；B 专用 tokenizer 数字 ID **`[未公开]`**，共用 VoiceChat-TTS 11B 配置里停播 `eos_token="</s>"` ID = **`2`** |
| **音频规格** | A 输入 16 kHz / 1,280 samples (80 ms)；TTS 输出 **22,050 Hz / 12.5 Hz / 1,764 samples / 31 级 RVQ (1,024)** | C++ WebSocket 接受 16–48 kHz 重采样，默认每调用处理 **2 帧 = 160 ms**，网络输出 **24 kHz PCM16（1,920 samples/80 ms）**；B 复用同系 VoiceChat-TTS（B 独立部署 codec 配置 `[未公开]`） |

</details>

---

## 3. 运行时深度拆解：为什么两条路线都卡死「工具执行期 Barge-in」？（先看总图，再拆源码）

看论文时很容易产生错觉，以为“80 ms 全双工模型加上 Function Head，一边查工具就天生能一边打断换话题”。**但把开源 C++ 源码逐行摊开，才会发现为什么 NVIDIA 自己在论文 §7 里老老实实承认：工具执行期不支持 Barge-in！** 先看下面这张状态机与死穴拆解图：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.light.png">
    <img alt="NVIDIA Tool Execution Runtime State Machine and Barge-in Bottlenecks" src="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.light.png" width="100%">
  </picture>
</p>

### 3.1 路线 A（`NeMo-Speech.cpp`）工具事务五态流转与三大源码死穴（图 A）

常规帧按 `llm_step → rnnt_eou_step → apply_rnnt_turn_taking → rnnt_display_step → tts_step` 走（[`pipeline.cpp#L1704`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1704-L1746)）。一旦 chunk 末检出 `<SOTC>`（ID `20`），整个流水线就会切入一段**脱离实时时钟的工具事务**：

1. **`fast-decode` 全速吐 JSON（[`pipeline.cpp#L1433`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1433-L1522)）**：如果按 80 ms 一帧吐一个 JSON token，吐一个 60 token 的工具调用要足足 4.8 秒！因此后台线程 `fast_extract_tool_tokens` **脱离 80 ms 节拍**，不断喂入**全零音频 embedding** 全速调 `llm_step`（默认上限 512 步）直到 `<EOTC>`（`21`），校验 JSON 合法后通过 `response.function_call_arguments.done` 发给客户端执行 `dispatch_tool()`；
2. **`SpeakingAck` 预配置确认语强占 ≥1.36 秒（[`pipeline.cpp#L1342`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1342-L1420)）**：确认语**不是模型自己生成的**，而是服务端按第一项工具名从 `ack_messages: list[str]` 选一句，逐帧把 `agent-text` 硬覆写为 `BOS + 文本 + PAD 尾巴 + EOS`——其中 `PAD` 尾巴长度固定为 $\max(17,\; \lceil 0.5 \times \text{ack.size()} \rceil)$ 帧（给 TTS 消化排队的文本），**最少强占 17 帧 = 1.36 秒模型时间**！哪怕工具 100 ms 就秒回，结果也得排在队列里干等确认语耗尽；
3. **`fast-inject` 全速回写 KV 与 Mamba 递归态（[`backbone.cpp#L114`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/llm/backbone.cpp#L114-L165)）**：收到 `function_call_output` 后包装成 `<TOOL_RESPONSE>`，由 `fast_inject_response_tokens` 再次喂**全零音频 embedding** 全速推进 `llama_decode`，同步更新 Attention KV 和 Mamba 递归状态，直到队列耗尽才恢复 `Idle` 开口回复。

**源码暴露的三大「执行期无法真正 Barge-in」根因：**
- **死穴 ①（快路径直接丢用户输入音频）**：[`pipeline.cpp#L1610`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1610-L1727) 中，只要 `fast-decode` 或 `fast-inject` 线程活跃，`process_chunk` 在写入 `audio_buffer` **之前就提前返回零 PCM**，直接跳过 FastConformer 感知与 RNN-T！虽然源码里存在 `extract_cancelled` / `inject_cancelled` 分支，但入口根本没跑进去；
- **死穴 ②（等待态可静音确认语，但无法撤销事务）**：进入 `SpeakingAck` / `WaitingForResponse`（默认超时 **125 帧 ≈ 10 s**）后，常规帧恢复了感知和转写，RNN-T 启发式甚至能在确认语期间写 `EOS` 令 TTS 立刻静音——但它**既不清空 ack 队列，也不撤销外部工具事务**（Python 参考分支 `NVIDIA-NeMo/Speech` 里外部工具已在 `ThreadPoolExecutor` 中运行，即便停了异步生成仍可能阻塞等 `Future.result()`）；
- **死穴 ③（FIFO 无 `call_id` 校验，且无 `response.cancel`）**：[`s2s_realtime.cpp#L301-L555`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/server/http/s2s_realtime.cpp#L301-L555) 收到 `function_call_output` 直接推进 FIFO，**不拿 `call_id` 核对当前事务**，事件分派表也没有 `response.cancel` 分支。

---

### 3.2 路线 B 的时间轴、等待静音与双轨状态漂移（图 B）

- **精密的时序让位**：普通 `<agent_bos>` 标在用户话尾后 **~320 ms**；遇到需要工具的回合，模型刻意再推迟 **320 ms**（`+640 ms`），先说约 **1 秒**由模型自生成的过渡语 `<tc_bos> filler <tc_eos>`，一边安抚用户一边给 ASR 留足收尾时间，直到 `<tc_eos>` 才向 LangGraph 提交转写（EVA 工具轮实测 filler 起点中位 `0.72–0.80 s`）；
- **等待期强制静音与取消黑盒**：工具提交后前台 `agent-text` **强制填 `PAD` 静音**；虽然常规对话支持上游显式注入 interruption token 停播，但 LangGraph 在途期间如何接管第二个用户请求、取消图执行或屏蔽过期预填，论文均 **`[未公开]`**；
- **极易漏测的双轨状态漂移**：路线 B 的前台语音上下文与 LangGraph checkpointer **分开维护**，且仅在委派时提交当前转写——这意味着前台直答或用户在工具途中突然改口修正条件，很可能根本没写进后端历史！工程上必须用**“发起查询后立刻修改关键槽位”**的受控场景专门验收。

---

## 4. 训练 Loss 配方与实测正面交锋（先看总图，再读细项）

先看下面这张训练配方与实测成绩对照图：**左边 A 对比两条路线的训练数据与稀疏/屏蔽 Loss 设计；右边 B 直观展示语音 BFCL 与 FDB3 的实测分水岭**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_training_and_benchmarks.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_training_and_benchmarks.light.png">
    <img alt="NVIDIA Dual Routes Training Recipes and Benchmark Comparison" src="../../assets/deep_dives/04_nvidia_training_and_benchmarks.light.png" width="100%">
  </picture>
</p>

### 4.1 路线 A：用「213 : 1」极端重权对抗工具稀疏，并屏蔽结果正文 Loss

- **数据与双工对齐（[论文 §3](https://arxiv.org/html/2609.21967v2#S3)）**：
  - **CPT**：95% 双角色伪对话 + 5% 单轮 QA（无工具样本，`Function Head` 纯学 `PAD`），目标 `3 × L_text + L_FC`；
  - **SFT**：混入 **7,000 小时 / 26.8 万段**多代理生成并经 TTS/ASR 回验的可执行工具对话（归一化采样占 **26%**），覆盖调用、拒调用、闲聊与插话；随机截断助手回合留 **8 帧（640 ms）重叠**并注入用户附和，同时把普通 `agent-text` 目标右移 **2 帧（160 ms）** 而保持 function 时间戳原位。
- **精确 Loss 配方（极有工程参考价值！）**：
  $$\mathcal{L}_{\text{SFT}} = 0.5 \times \big(\mathcal{L}_{\text{text}} + \mathcal{L}_{\text{FC}}\big) + 0.5 \times \mathcal{L}_{\text{T2T}}$$
  - `agent-text` 通道权重：`BOS / EOS / 内容 / PAD` = **`12.5 / 7.5 / 5 / 1`**；
  - `Function Head` 通道权重：`调用内容 / <SOTC> / <EOTC> / <EOTR> / PAD` = **`64 / 6 / 6 / 3 / 0.3`**——因为 80 ms 流里 99%+ 帧都是 `PAD`，必须把调用内容权重抬高到 `PAD` 的 **213 倍**，否则 Function Head 会彻底躺平全猜 `PAD`！
  - **`<TOOL_RESPONSE>` 结果正文 Loss Mask = `0`**：外部工具返回的 JSON 文本不是模型自己该背诵生成的，只作输入上下文，仅保留 `<EOTR>` 监督以教会模型认出结果结束边界（TTS 与侧路 RNN-T 各自独立训练）。

### 4.2 路线 B：极低成本 9k 步微调 + 预填区屏蔽 Loss

- 基于 **530k h 预训练 / 111k h SFT / 16k h ASR + 8.5k h 多轮工具数据**（用 Nemotron 3 Nano、Gemma-4-31B-IT、Qwen3.5-397B、双 Qwen3-235B 模拟航空/零售等任务生成并经 Parakeet WER/CER 回验），随机给完整工具 schema 或仅给工具名+描述；
- `<pf_bos>自然语言答复<pf_eos>` 整个预填区**排除出 Loss**（对应音频改静音、ASR 填 PAD），`<tc_bos>`/`<tc_eos>`/filler 与 `<agent_bos>` 复述按普通 `agent-text` 监督；从 VoiceChat 基座仅微调约 **9k steps（AdamW 峰值 LR `3e-5`）** 即可收敛！

---

### 4.3 实测成绩正面交锋：单模型轻量 vs 外包强脑的真实账本

> **严谨口径说明**：A 与 B 为各自论文发布结果（FDB3 原协议用 Selection F1，B 表用 `Tool-acc` 并以 agent text 重算部分指标；表中 `Inter` 指助手抢在用户话尾前开口，与用户打断相反），宜作为清晰的方向性对照。

| 评测维度 | 路线 A：VoiceChat-11B（单模型） | 路线 B：Frontend-Backend（30B / 235B 后端） |
| :--- | :--- | :--- |
| **语音 BFCL 平均准确率 (↑)** | **56.1%**（Simple 58.5 / Multiple 62.5 / Parallel 42.5 / **Parallel-Multiple 27.5** / **Irrelevance 89.6**） | **71.7%**（7B-intASR）/ **73.0%**（30B-intASR）/ **74.6%**（30B-extASR：Simple 80.1 / **Parallel-Multiple 61.1** / Irrelevance 81.2）；委派召回 **92.0–97.2%** |
| **FDB3 工具能力 (↑)** | Selection F1 **`82.5%`** / Arg **`42.2%`** / Pass@1 **`33.0%`** | 30B-extASR：`74.6 / 52.8 / 44.0`（Res-Q `54.0%`）；**235B-extASR**：`71.7 /` **`55.2 / 48.0`**（Res-Q **`67.0%`**） |
| **常规全双工轮替与打断** | FDB1 smooth `81.5% / 448 ms`；打断 **`100% / 480 ms`**（质量 **`4.33/5`**）；FDB1.5 附和续说 **`93%`** | 内部轮替 `438 ms` / BI `99% (395 ms)`；FDB1 打断 `89.5% / 349 ms`（质量 `4.04/5`）；CANDOR 停顿误抢从 `53.2%` 恶化至 **`68.2%`** |
| **延迟与端侧部署成本** | H100 4 并发每 160 ms 块 **118 ms p95**；C++ Q4_K_M 推荐 **≥16 GB GPU**；建议每会话 **≤5 工具**、上下文 ~2 分钟 | EVA 话尾至 filler 中位 **`0.80 / 0.72 s`**，至**首个正式答复中位 `2.80 / 3.14 s`**（外加外部 ASR ~0.30 s）；需同时维护前台与大模型后端 |

**四条清晰得失结论**：
1. **路线 A 暴露了单模型“会选不会填”的典型瓶颈**：在 FDB3 上选对工具高达 **82.5%**（甚至高过 B！），但一到填参数立刻腰斩至 **42.2%**、严格整链 Pass@1 仅 **33.0%**；BFCL 复杂并行调用仅 **27.5%**。它最适合 **≤5 个轻量工具、追求本地单卡低运维** 的场景（且拒乱调 `Irrelevance 89.6%` 很稳）。
2. **路线 B 靠后端热插拔碾压复杂参数，但付出了延迟与双工手感代价**：把后端从 30B 换成 235B，FDB3 Pass@1 再涨 +4 pt、回答质量 `Res-Q` 暴涨 **+13 pt**（54% → 67%）；代价是首正式答复拉长到 **~3 秒**、CANDOR 停顿误抢话率恶化 **+15 pt**（53.2% → 68.2%）、ASR 平均 WER 略升（`10.80% → 11.47%`），且 6–8 步超长调用链仍有难度。
3. **两条路线的确认语都有现实短板**：A 靠预配置短语（易重复，且快回包被 ≥1.36 s ack 尾巴拖慢）；B 靠模型自生成过渡语（FDB3 filler 率 83.3–84.8%），但工具只要跑超过 2 秒，后面仍是漫长的强制静音。

---

## 5. 对 `nano-live` 的直接借鉴与代码对照

对照两篇工业级论文，反而能看出 `nano-live` 当前极简架构里已经埋下了一块非常宝贵的优势——**显式工具期接管权**（[`nanolive/stream_infer.py#L96-L286`](../../nanolive/stream_infer.py#L96-L286)）：

- 在 `nano-live` 里，工具协程（`asyncio.Task`）、`<think>` 生成循环与 `_play()` 彼此生命周期解耦；只要应用触发 `interrupt(source)`，循环立刻唤醒 `_wake`、取消 `pending` 任务并清空未播 PCM，直接把 `<user_interrupt>` 写进同一 KV Cache 接管新问题——避免了路线 A 的等待期锁死与路线 B 的强制静音！
- *诚实边界*：当前 `nano-live` 的 `run()` 仍先读完初始输入段、demo 默认用 guided token 驱动，且 `_stop()` 依赖工具协程响应 `CancelledError`（若外部副作用已提交仍需业务层撤销）。

### 吸收 NVIDIA 双路线的三步务实升级顺序（先保接管权，再提工具效率）

| 优先级 | 对应 `nano-live` 模块 | 从 NVIDIA 双路线吸收的精准升级动作 |
| :---: | :--- | :--- |
| **P0** | [`stream_infer.py#L204-L238`](../../nanolive/stream_infer.py#L204-L238) | **给每个工具事务绑定 `call_id` + `turn_epoch`**：彻底规避 `NeMo-Speech.cpp` FIFO 不校验 `call_id` 导致的旧包串味，以及路线 B 前后台状态漂移；接管时先递增 epoch 作废旧结果并切播，再异步收尾旧任务取消 |
| **P1** | [`stream_infer.py#L67-L230`](../../nanolive/stream_infer.py#L67-L230) | **借鉴 A 的 `fast-decode` 时钟解耦 + 可中断分段 prefill**：`nano-live` 的 `<async_call>` 已经全速解码不触发音频头、`<tool_result>` 已整段 `_prefill()`；下一步应加 JSON 语法约束，并把长结果 prefill 改成**每段提交前检查 `turn_epoch`、可让出事件循环的分段 prefill**，避免像 A 快路径那样丢弃输入音频 |
| **P2** | [`model.py#L140-L235`](../../nanolive/model.py#L140-L235) | **独立 `Function Head` 留给真全双工并行阶段**：等 `nano-live` 演进到 80 ms / 200 ms 真全双工、需要**同一时间步边说 `<ack>` 边吐工具参数**时，再在共享主干隐态上挂出独立 `function_head`，直接复用路线 A 的 **高稀疏权重比 + 结果正文 Loss Mask = 0** 配方 |
