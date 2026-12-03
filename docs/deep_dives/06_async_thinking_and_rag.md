# 06. 异步思考、等待期口播与流式检索前沿（8 篇核心机制联拆）

[← 上一篇：05 Qwen-Omni & DuplexOmni](05_qwen_omni_and_duplexomni.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md)

> **一句话定位**：当“慢计算（检索、多步工具、长 CoT）”撞上“不能冷场的实时语音”，2025–2026 年的开放研究摸索出了 **4 条正交的延迟隐藏轴**——① **先开口稳住用户 + 后台异步查**（LUCY / MoshiRAG / Context Spanning）、② **边听边持续刷新候选**（KAME）、③ **趁用户还在说话时偷偷想**（Shih 等 / SHANKS / UPenn）、④ **趁嘴里正在播上一段时偷偷想下一段**（InterRS）。

---

## 1. 问题全景与 8 篇标志性工作总表

在全双工语音交互里，**压低首响、提前完成计算、保持播报不卡顿**是三个独立目标，对应四类痛点：

| 痛点 | 被浪费或卡住的时间窗口 | 代表解法 |
| :--- | :--- | :--- |
| **首响冷场** | 用户说完 → 首个可听音 | 口语确认语（LUCY）、低风险通用开头 `lead`（MoshiRAG / Context Spanning） |
| **听时干等** | 用户还在讲长问题，前文已有足够信息 | 边听边做隐式 CoT、按前缀置信度触发、提前发只读工具（Shih / SHANKS / UPenn / KAME） |
| **等工具断流** | 外部检索/API 耗时 0.6–2.0 s，嘴里没话说 | 异步检索 + 流中免停顿注入结果（ARC 向量加法 / Chunked Text Prefill / Oracle 第四流） |
| **长思考卡播报** | 第一句说完前，后文还需要深度推演 | 正文切自然语义段，用播放 $A_i$ 的时间覆盖思考 $T_{i+1}$（InterRS） |

| 工作与出处 | 机构与会议/日期 | 核心机制一句话 | 开源现状（核验至 2026-12-03） |
| :--- | :--- | :--- | :--- |
| **[LUCY](https://arxiv.org/abs/2501.16327)** | 腾讯优图/北大/南大（2025-01） | Qwen2-7B + SNAC；双路 batch 解码，先口播确认语、静默吐函数串、拿结果再答 | [VITA-MLLM/LUCY](https://github.com/VITA-MLLM/LUCY) 代码/训练入口公开；完整对话权重 `[未公开]` |
| **[KAME](https://arxiv.org/abs/2510.02327)** | Sakana AI（ICASSP 2026） | Moshi 前端 + 后端 LLM 随流式 STT 持续修订候选，经第四条 **Oracle Stream** 逐帧注入 | [SakanaAI/kame](https://github.com/SakanaAI/kame) · [kame_finetune](https://github.com/SakanaAI/kame_finetune) · [HF 权重](https://huggingface.co/SakanaAI/kame) 全开源 |
| **[MoshiRAG](https://arxiv.org/abs/2604.12928)** | TTIC & Kyutai（ICML 2026） | `<ret>` 触发异步检索，口播 `lead` 垫话，ARC-Encoder 4× 压缩向量逐帧**相加**进 Temporal | [kyutai-labs/moshi-rag](https://github.com/kyutai-labs/moshi-rag)（Python/Rust）+ [HF 权重](https://huggingface.co/collections/kyutai/moshirag-release) 开源 |
| **[Context Spanning](https://arxiv.org/abs/2609.33443)**（DuetaSpan-7B） | Mindlogic（2026-09） | 沿用 `<ret>` + `lead/body`，结果以原始文本 `<sos>…<eos>` 做在线 **Chunked Prefill** 写进 KV | [mindlogic-ai/Context-Spanning](https://github.com/mindlogic-ai/Context-Spanning) + [HF 权重](https://huggingface.co/mindlogicinc/context-spanning-7b) 全开源（MIT/NVIDIA Open） |
| **[Think while Listening](https://arxiv.org/abs/2510.07497)**（Shih 等） | UT Austin & Meta（ICLR 2026） | 在 Moshi 文本流 `PAD/EPAD` 空位里交织流式用户 ASR 与静默 CoT，问题未说完即开想 | 论文与 prompt 附录公开；代码与权重 `[未公开]` |
| **[SHANKS](https://arxiv.org/abs/2510.06917)** | 台大 & Microsoft（ACL 2026） | 按固定音频块（默认 4 s）用 `[EOPA]` 切边，边听下块边想上块、可提前发工具或主动打断纠错 | 论文与[演示页](https://d223302.github.io/SHANKS/)公开；完整训练/推理权重 `[未公开]` |
| **[UPenn 边听边想](https://arxiv.org/abs/2605.27190)** | UPenn（2026-05） | Qwen2.5-Omni-7B 外层 0.5 s 控制器用 DAPO 学何时 `<wait/>`、何时 `<think>`，句末再 `<answer>` | [官方仓库](https://github.com/realAllenSong/Learning-When-to-Think-While-Listening)（SFT/DAPO 代码与评测集）公开；成品 LoRA `[未公开]` |
| **[InterRS](https://arxiv.org/abs/2605.20946)** | 华为（2026-05） | Qwen2.5-Omni-3B 交替吐 `<\|thinking\|>` / `<\|answer\|>`，用正在播放的正文 $A_i$ 遮蔽思考 $T_{i+1}$ | 论文公开；模型、数据与在线调度器 `[未公开]` |

---

## 2. 四大核心时序模式图解

### 模式 A：异步检索 + `lead / body` 垫话（MoshiRAG & Context Spanning）

```text
用户语音 / ASR    ───问题────────┤T_end ────── 持续收麦 ──────────────────→
前端语音文本        … <ret> ─┬─ lead（通用开头/承接）─────── body（带检索事实）─▶
                             │                               ▲
异步后端                     └─ 等 ASR 稳定(0.4~0.5s) → 检索 ─┴─ 返回结果
  MoshiRAG:         结果 → ARC-Encoder(4×压缩) → 逐帧 +v₁ +v₂ +v₃ … 叠加到 Temporal 输入
  Context Spanning: 结果 → 两帧间隙一次 Chunked Prefill [<sos> 原文 token <eos>] 写入 KV
```

### 模式 B：随听写持续修订的 Oracle 第四流（KAME）

```text
用户语音            ────────────────────────┤T_end ────────────────→
流式 STT              partial₁      partial₂      final
后端 LLM               └─ 候选 G₁ ───┐
                                    └─ 候选 G₂ ───┐
                                                 └─ 候选 G₃ …
Oracle 通道输入     PAD … [START] G₁a G₁b [START] G₂a G₂b [START] G₃a …
Moshi 前端          持续听与说 ── 可提前开口 ── 新候选取代未消费旧队列并修正后文
```

### 模式 C：边听边做隐式思考（Shih 等 / SHANKS / UPenn）

```text
[Shih · 80 ms 流内交织]
用户音频            u₁ u₂ u₃ u₄ ……………………………… ┤T_end
单文本流 Monologue  ASR … <start_cot> CoT <switch_asr> ASR <switch_cot> CoT <end_cot> → 回答
助手音频            (CoT 期间全静音) ……………………………………………………………… → 回答语音

[SHANKS · 4 s 音频块交织]
用户音频            |   S₁ (4s)   |   S₂ (4s)   |   S₃ / 末块  | T_end
模型思考            |             | R₁(S₁)+工具  | R₂(S₁,R₁,S₂) | R₃ → 回答 O
边界符                            S₁ [EOPA]      S₂ [EOPA]     S₃ [EOA] (或主动 [INTERRUPT])

[UPenn · 0.5 s 选择性控制器]
已收前缀            x[:0.5s]      x[:1.0s]      x[:1.5s] …     x[:T_end]
控制器决策          <wait/>       <think>z₂     <wait/>  …     final think → <answer>
写入持久状态         (不写入)       +z₂           (不写入)        +z_final
```

### 模式 D：边说正文边藏下段思考（InterRS）

```text
用户语音            ──完整问题──┤T_end
Thinker 单序列                  │ T₁ │ 生成 A₁ │ T₂ │ 生成 A₂ │ T₃ │ 生成 A₃ …
送往流式 TTS                            A₁ ──▶          A₂ ──▶          A₃
扬声器实际播放                           |──── 播 A₁ ────|    |──── 播 A₂ ────|
                                                ↑ T₂ 在 A₁ 播放窗口内悄悄算完
```

---

## 3. 控制符与“外部信息注入通道”精准对比

这 8 篇工作最核心的工程分歧之一，就是**后台拿回来的信息到底怎么塞进前台正在跑的模型**。对比之下，优劣一目了然：

| 注入方式 | 代表工作 | 精确控制符与实现 | 不加序列长度？ | 保留精确数字/代码？ | 帧预算风险 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **逐帧 Embedding 加法** | **MoshiRAG** | `<ret>` (`rag_token_id=4`)；ARC-Encoder 4× 压缩向量，每 80 ms 步经 `streaming_sum` 直接**加**到 Temporal 融合嵌入上 | **是**（不加列） | **弱**（4× 压缩损精确数字；250 原 token 需 5 s 逐帧消费完） | 低（单步常数开销） |
| **独立流 Embedding 加法** | **KAME** | 新候选前插 `text_initial_token_id=32000`，空步填 `PAD=3`；经独立 `oracle_emb` 逐帧加到文本嵌入 | **是**（不加列） | 中（无损原 token，但受 12.5 tok/s 消费速率限制） | 低 |
| **运行中 Chunked Text Prefill** | **Context Spanning** | `<ret>/<sos>/<eos>` 复用 SP ID **`4 / 12 / 13`**（`<0x00>/<0x08>/<0x09>`）；span 期间助手填静音码、用户填 440 Hz 正弦波码，在**已做完声学延迟排列的列坐标**上一次 backbone forward 灌进 KV（跳过文本采样与 Depth） | **否**（增加 $n$ 个 KV 位置） | **极强**（完整无损原文本 token） | **需控长度**：RTX Pro 6000 上 256 token p99 为 **62.3 ms**，到 600 token 升至 **86.3 ms**（超 80 ms 帧预算！） |
| **同轨交织 / 段落标签** | **Shih / SHANKS / UPenn / InterRS / LUCY** | Shih：`<start_cot>/<end_cot>/<switch_cot>/<switch_asr>`（用户 ASR 滞后 6 帧 = 480 ms）；SHANKS：`[EOPA]/[EOA]/[INTERRUPT]`；UPenn：`<wait/>/<think>/<answer>`；InterRS：单 token 切换旗标 `<\|thinking\|>/<\|answer\|>`；LUCY：`<function=...</function>` + 6 种打断状态符 | 占文本/思考位置 | **极强** | 需靠 RL/长度预算防止挤占发声或超时 |

---

## 4. 源码里的真实并发调度与隐藏细节

直接核对 5 个公开代码库后，有 4 个论文摘要里看不到但极其宝贵的工程细节：

1. **MoshiRAG（[`rag_manager.py`](https://github.com/kyutai-labs/moshi-rag/blob/8c6dfc1/moshi/moshi/inference_utils/rag_manager.py#L44-L153) & [`rag_manager.rs`](https://github.com/kyutai-labs/moshi-rag/blob/8c6dfc1/rust/moshi-backend/src/rag_manager.rs#L163-L213)）**：
   - 命中 `<ret>` 后默认先等 `stt_wait_time=0.5 s`（`rag_timeout=1.5 s`）取稳定转写；
   - 新 `<ret>` 会取消旧检索任务，但**普通用户插话并未连接到“撤销本次检索”**，且 Python 版后置 ARC 编码未绑定同一请求代次；Rust 版取消也只在进入 HTTP 前检查标志，在途 HTTP 只能等返回或超时。
2. **Context Spanning（[`context_span_block.py`](https://github.com/mindlogic-ai/Context-Spanning/blob/79df302/contextspan/model/context_span_block.py#L24-L71) & [`engine.py#L95-L127`](https://github.com/mindlogic-ai/Context-Spanning/blob/79df302/contextspan/model/engine.py#L95-L127)）**：
   - 为了不破坏 1 帧声学延迟，在线 prefill 在 span 闭合后的反延迟读出点**专门恢复保存的 live semantic codebook 0**（防止占位静音码覆盖真实语音帧）；训练代码 [`sequence_convention.py#L108-L132`](https://github.com/mindlogic-ai/Context-Spanning/blob/79df302/contextspan/model/sequence_convention.py#L108-L132) 则通过把插入点前一帧的声学码搬到 block 末列来对齐；
   - WebSocket 超过 **2.5 s** 迟到直接丢弃，但未与用户打断建立取消联动，浏览器端 `AgentPlayer` 靠自适应 jitter buffer 和轻微变速吸收抖动。
3. **KAME（[`server_oracle.py#L152-L521`](https://github.com/SakanaAI/kame/blob/fa61e37/src/kame/server_oracle.py#L152-L521)）**：
   - `LLMStreamMultiplexer` 由流式 interim ASR 触发，设最短重启间隔 **0.50 s**、最多 **7 个并发后台流**；高代次流只有在**吐出首个有效文本 delta 后才接管并取消旧流**（避免新流还没出字就把老流掐断造成断供），且严格由唯一音频循环 `opus_loop` 写入模型状态。
4. **UPenn（[`training/policy.py#L1527`](https://github.com/realAllenSong/Learning-When-to-Think-While-Listening/blob/ce7827f/training/policy.py#L1527-L1626)）与 LUCY（[`vita/scripts/demo.py#L451`](https://github.com/VITA-MLLM/LUCY/blob/b9521b5/vita/scripts/demo.py#L451-L551)）**：
   - UPenn 公开 DAPO 代码每 0.5 s 重拼整个音频前缀发请求（导致主表实测 **RTF 1.134–1.353**），附录 B.2 描述的“持久 KV + 临时 fork 丢弃 `wait`”原型未公开代码；
   - LUCY 源码实现了经典的“2-row batch parallel decode”（第 1 行在 `<function=` 出现时停音频输出、裁成单文本行继续吐参数），但公开 demo 是离线读整段 wav 的循环，未包含在线工具调度与清队列。

---

## 5. 训练数据、时延模拟与 RL/DPO 配方精选

1. **检索时延随机化**（MoshiRAG & Context Spanning）：强制对齐把 `<ret>` 钉在 `lead` 首词前一帧；训练期故意在 `lead` 内部随机采样结果到达时延（Context Spanning 论文用 $U(0.6, 2.0)\text{ s}$，MoshiRAG 按 `lead` 时长分段采样并独立以 20% 概率丢弃参考防死记），注入 span 全部屏蔽 loss。
2. **渐进提示强度**（KAME）：按用户已说词比例 $r=n/N$ 分 6 级（`0, 0.50, 0.65, 0.80, 0.95, 1.0`）控制模拟 Oracle 的剧透程度并加到达抖动，教前台既信后端又敢在早期不全时保守发言。
3. **Question Completeness + 长度 DPO**（Shih 等）：用外部 LLM 评估问题前 $p$ 词相对全句的 KL 信息完备度 $1 - D_{\mathrm{KL}}(X_N \| X_p) / D_{\mathrm{KL}}(X_N \| X_0)$，达到阈值（如 0.95 / 0.75）即插入 `<start_cot>`；再用拒绝采样做正确性 + 长度 DPO（仅在生成文本轨算概率，排除用户 ASR）。
4. **六维 DAPO 学“什么时候值得想”**（UPenn）：奖励权重 $R_a : R_f : R_s : R_u : R_t : R_c = 1 : 1 : 1 : \mathbf{3} : 1 : 0.45$——最重罚瞎想、重奖贴近新证据变化点的更新（容差 2 tick），句末 `final think` 仅给 6 token 免费预算、超出线性扣分。
5. **4:1 交织数据 + TA-Balance GRPO**（InterRS）：把答案按“一口气说完”的语义块切分并与思考配成 4:1，GRPO 用抛物线长度惩罚把每段思考词数 $L_i$ 压在目标窗内，确保下段思考落在上段播音时长内。

---

## 6. 实测收益对比：最值得做架构拍板的三组硬数据

### ① 向量加法 vs 原始文本 Chunked Prefill（MoshiRAG vs Context Spanning）

表中数值为 `参考正确率 / 口播回答正确率 (%)`（来源：[MoshiRAG Table 1](https://arxiv.org/html/2604.12928v3#S5) · [Context Spanning Table 2](https://arxiv.org/html/2609.33443v1#S4)）：

| 系统组合 | LlamaQ | WebQ | TriviaQA | HaluEval | **GSM8K（多步算术）** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MoshiRAG + GPT-4.1（ARC 向量加法） | 87.8 / 80.6 | 77.7 / **68.9** | 86.8 / 78.2 | 61.2 / 51.3 | 70.8 / **43.2** |
| **DuetaSpan + GPT-4.1（文本 Chunked Prefill）** | **89.9 / 83.3** | **79.4** / 66.7 | **91.1 / 83.8** | **68.3 / 55.5** | **75.7 / 67.4** |

- **一针见血的结论**：虽然两者前端与注入时延（1.5 s vs 0.8 s）不完全同构，但 **GSM8K 上口播正确率相差足足 24.2 个百分点**（同时 FDB v3 工具任务 pass rate **47.0% vs 28.0%**、完成时间 **5.83 s vs 7.69 s**）。凡是涉及**精确数字、JSON 工具返回、多步逻辑**的场景，**原始文本 Chunked Prefill 碾压压缩向量加法**！但代价是必须把 span 长度压在帧预算内（< 256–400 token）。

### ② 其他关键定量收益与适用边界

- **KAME**：语音化 MT-Bench 质量从 Moshi 基线 **2.05** 飙升至 **6.43**（GPT-4.1 Oracle），同时首响延迟中位数维持 **0.0 s**（远快于级联 Unmute 的 2.1 s），但后端要为每次 partial 重启买单。
- **Shih 等（边听边想）**：五项推理任务平均涨 **+29.1 个百分点**；length-DPO 后句末到开口间隔在 ARC-E 从 **49.2 → 12.0 帧**（六行简单平均从 52.42 → 19.30 帧，约 **63%–70%** 降幅）。
- **SHANKS**：端到端提前调用可把 **56.9%** 的全部 gold API 在用户讲完前完成；结合句末补调总准确率达 **90.0%** 且句末生成 token 减少 **62%**（117 vs 313）；纠错任务错误组打断率 84.8%，但正确组误打断率仍达 **30.6%**。
- **InterRS**：四项推理均值 **49.33**（逼近完整离线思考 51.10，远高于 Fast CoT 36.92，约 **+12.41 个百分点**），但论文未公开真实流式播放的欠载率与插话恢复实测。

---

## 7. 对 `nano-live` 的五步演进路线图

`nano-live` 目前已经自然踩中了这条脉络里的三个基石——**LUCY 式 `<ack>` 确认语**、**Context Spanning 式 `<tool_result>` 文本预填**、以及**静默 `<think>` 与工具协程重叠**（[`stream_infer.py#L226-L286`](../../nanolive/stream_infer.py#L226-L286)）。按投入产出比排序，下一步可以分 5 个完全解耦的实验台阶推进：

1. **台阶 1 · 量化 `<ack>` 覆盖率（零架构改动）**：在现有 trace 上显式记录 `ack_audio_start → call_start → call_done → body_audio_start`，验证确认语音覆盖了多少工具等待时间；
2. **台阶 2 · MoshiRAG 式非终止 `lead` 垫话**：工具挂起时允许模型在 `<ack>` / `<async_call>` 之后继续说一段无风险背景 `lead`，训练加入快/中/慢与超时样本，结果先到则直接跳 `body`；
3. **台阶 3 · Context Spanning 式带代次 Chunked Prefill**：给 `<tool_result>` 加上 `request_id`、`turn_epoch` 与超长分块策略，确保旧代次晚到结果绝不污染新 KV；
4. **台阶 4 · InterRS 式多段交织播报（`T₁ → A₁ → T₂ → A₂`）**：取消当前“一个 `<speak>` 结束就置 `final=True`”的限制，按播放队列剩余秒数动态分配下一段 `think` 的 token 上限；
5. **台阶 5 · SHANKS + UPenn 式边听边想**：拆分 `_feed_audio()` 的整轮屏障，每音频块送入 partial chunk + `[EOPA]`，允许模型按新证据决定 `<wait/>`、提前 `<think>` 或提前发只读工具，用“相同前缀、末尾反转”的对照样本严格验收无未来泄露与旧假设覆盖能力。
