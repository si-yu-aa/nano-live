# 03. Thinking Machines Lab（`TML-Interaction-Small`）：200 ms 微轮次 + 双模型派

[← 上一篇：02 MiniCPM-o & LWS](02_minicpm_o_and_lws.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：04 NVIDIA 双路线 →](04_nvidia_duplex_tools.md)

> **一句话定位**：Thinking Machines Lab 在 2026 年 5 月发布的 **Interaction Models** 代表了当前公开资料里最接近 GPT-Live 与 Gemini Live 完整产品形态的架构范式——用 **200 ms 时间对齐微轮次（Micro-Turns）** 把原生多模态全双工写进单个 276B MoE 前台，再把深思考与复杂工具异步交给独立的 **Background Model**，并向开源社区贡献了 SGLang Streaming Sessions 推理底座。

---

## 1. 定位、发布背景与四维能力坐标

- **发布与定位**：2026 年 5 月 11 日，Thinking Machines Lab（TML）在 Connectionism 发表技术长文 [*Interaction Models*](https://thinkingmachines.ai/blog/interaction-models/)（DOI `10.64434/tml.20260511`），随后于 5 月 19 日宣布[交互研究资助计划](https://thinkingmachines.ai/news/interactivity-research-grants/)。文章直指传统语音交互的痛点：**用外部 VAD 和对话状态机把连续通话切成“整轮”，仅凭静音时长根本分不清用户是在思考停顿、自我纠正、附和还是交出话权**。
- **公开与闭源边界**：
  - **已公开**：架构概览、200 ms 时间轴图示、FD-bench 及主动视觉评测表、SGLang 流式会话 PR（[`sgl-project/sglang#19171`](https://github.com/sgl-project/sglang/pull/19171)）、确定性推理技术说明，以及 7 月发布的开权重后台候选模型 [**Inkling / Inkling-Small**](https://thinkingmachines.ai/news/introducing-inkling/#multimodality)。
  - **`[未公开]`**：`TML-Interaction-Small` 模型权重、完整技术报告、精确层数/词表/控制符表、训练数据配方、客户端停播协议及前后台通信细节。

### 截至 2026-12-03 与闭源商业 Live API 的客观对照

> **严谨口径**：GPT-Live、GPT-Realtime 与 Gemini Live 均闭源，下表只对比官方 API 文档可直接核实的行为契约，不推测其内部实现。

| 能力维度 | Thinking Machines（2026.05 研究系统） | OpenAI GPT-Live / Realtime（截至 2026.12） | Google Gemini Live（截至 2026.12） |
| :--- | :--- | :--- | :--- |
| **话权管理** | 200 ms 序列原生保留静默与重叠，前台模型自主决定等待、接话、插话或附和 | **GPT-Live** 持续听说并自主决定发声；**Realtime** 默认 `server_vad`/`semantic_vad` 或客户端手动切轮（[迁移指南](https://developers.openai.com/api/docs/guides/live-migration)） | `realtimeInput` 增量上行；默认自动 VAD（`START_OF_ACTIVITY_INTERRUPTS`），支持手动 `activityStart`/`activityEnd`（[API 参考](https://aistudio.google.com/api-reference/live)） |
| **重叠语音与同传** | 展示边听边说、短附和及请求驱动的语音同传 | **GPT-Live** 明示全双工并演示同传；Realtime 提供独立 `gpt-realtime-translate` | 对话端点流式收发；独立 `gemini-4-live-translate` 边听边译（纯音频） |
| **时间与视觉主动性** | 音视频文本共享 200 ms 时间轴；支持定时提醒与仅凭画面变化主动发声 | `gpt-live-1.1` 为音文；`gpt-realtime-2.1` 支持图像输入 | `realtimeInput.video` 最高 1 fps；**Gemini 4 Live**（2026-12-02）支持 `proactivity.proactiveVideo` 配合 `proactiveAudio` 触发视觉主动提醒（[能力文档](https://aistudio.google.com/docs/live-api/capabilities#proactive-video)） |
| **后台推理与工具** | 前台把完整对话上下文委派给独立 Background Model，后台流式回传、前台择机融入 | **GPT-Live** 提供 `responses`（托管）与 `client`（应用通过 `session.thinking.append` / `session.commentary.append` 注入）两种委派（[委派指南](https://developers.openai.com/api/docs/guides/live-delegation)） | 3.8 Live 与 **4 Live** 支持 `NON_BLOCKING` 异步函数调用与后台思考（`LOW/MEDIUM/HIGH` 档位暴露 `interaction_status` 状态）（[工具文档](https://aistudio.google.com/docs/live-api/tools#async-function-calling)） |

---

## 2. 架构全貌与 200 ms 微轮次（Micro-Turns）时序

- **模型规模**：`TML-Interaction-Small` 为 **276B 总参数 MoE，每 token 仅激活 12B 参数**（原文坦言当时更大的预训练底座太慢，撑不住 200 ms 节拍）。层数、hidden size、专家数、top-$k$、上下文上限与精度 `[未公开]`。
- **200 ms 时间对齐微轮次**：与 MiniCPM-o 4.5（1,000 ms TDM）同属周期时间片思路，但 TML 把片长压小 5 倍至 **200 ms（5 Hz）**。在单条因果序列里，输入块 $I_n$ 与输出块 $O_n$ 严格交错，而从人类感知上看，$O_0$ 的播放与下一段 $I_1$ 的采集在物理时间上重叠：

```text
物理时间 (ms)     0         200        400        600        800       1000
                  |----------|----------|----------|----------|----------|
人侧输入 (采集)   |    I₀    |    I₁    |    I₂    |    I₃    |    I₄    |
人侧输出 (播放)   |          |    O₀    |    O₁    |    O₂    |    O₃    |

单线因果序列：    I₀ → O₀ → I₁ → O₁ → I₂ → O₂ → I₃ → O₃ → I₄ → …
每拍计算动作：    [增量 prefill Iₙ] → [生成 200 ms 输出 Oₙ] → [等待下一拍 Iₙ₊₁]
```

> 图中播放偏移为逻辑示意；实际固定播放偏移、网络抖动缓冲与采集到扬声器端到端分布 `[未公开]`。

### 与主流全双工时钟的几何对比

| 系统 | 时钟周期 | 每秒步数 | 每 2 秒包含步数 | 核心设计含义 |
| :--- | :---: | :---: | :---: | :--- |
| **MiniCPM-o 4.5** | 1,000 ms | 1 Hz | 2 步 | 多模态 TDM 显式决策片（消融 1.0/0.2/0.1s 后在其配方下选 1.0s） |
| **DuplexOmni (S1)** | 480 ms | ~2.08 Hz | ~4.17 步 | 6 个 80 ms Mimi codec 帧组成一个 S1 决策片 |
| **TML-Interaction-Small** | **200 ms** | **5 Hz** | **10 步** | 在单序列兼容视频/文本与接近声学级交互反应之间的折中甜点 |
| **Moshi / PersonaPlex** | 80 ms | 12.5 Hz | 25 步 | 逐音频 codec 帧的 17 路平行流（声学延迟最低，但难塞视频与长文本） |

---

## 3. Encoder-Free 早融合与 Flow Head 输出

TML 明确反对拼接厚重的独立模态编码器（如 Whisper）与独立 TTS 解码器，选择**从零端到端联合训练**的短路径早融合：

| 模态路径 | 官方已披露设计 | 论文引用基础与 `[未公开]` 细节 |
| :--- | :--- | :--- |
| **音频输入** | `Audio → dMel → lightweight embedding` | 引用 [Bai et al. (2024)](https://arxiv.org/html/2407.15835) 的离散化 log-Mel（原论文主实验用 80 Mel、50 ms 窗、25 ms hop、16 离散 bin = 40 Hz）；TML 实际采样率、Mel 维、量化边界与每 200 ms embedding 数 **`[未公开]`** |
| **视频输入** | 图像切 **40×40 pixel patch** 过 **`hMLP`** | 引用 [Touvron et al. (2022)](https://arxiv.org/html/2203.09795#S5) 的分层 MLP stem（逐级合并子块，等价于 `kernel=stride` 卷积）；TML 采样 fps、分辨率、stride 与缺帧策略 **`[未公开]`** |
| **跨模态融合** | 音频、视频、文本嵌入汇入 `Bag of embeddings → Transformer`，文本走 `Unembedding` | 单轮可接收三模态任意子集；具体位置编码、时间编码、tokenizer 及音文依赖顺序 **`[未公开]`** |
| **音频输出** | `Transformer → Flow Head → Mel` | 引用 [Lipman et al. (2022)](https://arxiv.org/html/2210.02747) 的 Flow Matching 速度场回归；具体条件张量、ODE 求解器、采样步数（NFE）与后端流式 Vocoder **`[未公开]`** |

---

## 4. 双模型协同与推理引擎改造

### 4.1 Interaction Model + Background Model 双脑协同

为了不让慢推理、网页搜索或复杂 Agent 卡死 200 ms 节拍，TML 将系统拆成前后双模型（[System Overview](https://thinkingmachines.ai/blog/interaction-models/#system-overview)）：

1. **委派**：前台检测到需要深度推理或工具时，打包**完整对话上下文**异步传给后台（具体是原始音视频、转录还是 embedding 组合 `[未公开]`）。
2. **异步流式回传**：后台一边跑推理/搜索/生成式 UI，一边流式把结果推回前台；前台继续在 200 ms 节拍里和用户闲聊、答追问，并由模型自己挑一个自然停顿点把后台结论揉进对话。
3. **后台模型线索**：TML 在 2026 年 7 月发布开权重 **Inkling** 及 **Inkling-Small（276B / 12B active）** 时明确表示，其设计目标之一正是担任交互系统的后台推理模型；但 5 月预览与 FD-bench v3 所用后台的具体 checkpoint 与取消传播语义仍 `[未公开]`。

> **对比两家闭源 API 的显式取消协议**：
> - **GPT-Live** 文档指出：打断说话时后台任务可继续运行，由应用层决定是否取消及如何确认副作用，WebSocket 停播由客户端丢弃待播音频并用 `audio_end_ms` 上报已播长度；
> - **Gemini Live** 服务端检出打断时停生成并下发 `serverContent.interrupted`（通知客户端清队列）及 `toolCallCancellation.ids`（通知客户端尝试撤销函数调用）。

### 4.2 开源干货：SGLang Streaming Sessions（PR `#19171`）

每 200 ms 发起一次极小 prefill + 极小 decode，会把常规 LLM 推理框架的前缀树查找、KV 页分配与调度开销放大到不可接受。TML 将底层优化上游贡献到了 SGLang（[`sgl-project/sglang#19171`](https://github.com/sgl-project/sglang/pull/19171)，2026-02-28 合并，commit `c6cb0c9`）：

- **核心机制**：调用 `/open_session` 开启 `streaming: true` 后，首轮请求走常规 radix prefix cache，结束时在 `SessionAwareCache` 中创建 **`SessionSlot`**，直接钉住 `req_pool_idx`、已提交 KV 长度与首轮树节点；后续每 200 ms 续轮请求通过 `_VirtualNode` **绕过真实 radix 树锁与树更新**，直接按 `min(kv_committed_len, max_prefix_len)` 零拷贝接管 GPU 驻留 KV，直到 `/close_session` 或超时才统一释放。
- **实测加速（PR 基准：4 并发 × 300 轮，每轮 16 输入 + 8 输出 token）**：
  - `no_session`：平均 **97.4 ms**，末 10 轮 **150.4 ms**；
  - `regular_session`：平均 **96.2 ms**，末 10 轮 **150.0 ms**；
  - **`streaming_session`**：平均 **62.9 ms（1.55×）**，末 10 轮 **61.0 ms（2.47×）**（延迟不再随轮数爬坡）。
- **小形状与确定性 Kernel**：TML 原文还披露，针对双向服务的小 batch MoE 形状改用 **`gather + GEMV`**；为实现训练-采样逐比特对齐（trainer–sampler bitwise alignment），使用 Blackwell NVLS 确定性归约和统一 Split-KV 累加顺序的 batch-invariant kernels，报告端到端额外开销 **< 5%**。

---

## 5. 训练、数据与 FD-bench 实测

- **训练披露**：前台（轻量输入、共享 Transformer、Flow 输出头）从零联合训练；安全微调包含 TTS 合成的拒绝/过拒样本与自动 red-team 多轮数据。预训练语料配比、双轨重叠构造、loss 权重与 RL/后训练算法均 `[未公开]`。
- **2026 年 5 月发布基准表（[TML Benchmarks](https://thinkingmachines.ai/blog/interaction-models/#benchmarks)）**：

| 模型及档位 | FD v1 接话延迟 (s ↓) | FD v1.5 Avg (↑) | FD v3 质量 / Pass@1 (% ↑) | QIVD (% ↑) | Audio MultiChallenge (% ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TML-Interaction-Small** | **0.40** | **77.8** | **82.8 / 68.0** | 54.0 | 43.4 |
| GPT-Realtime-2.0 minimal | 1.18 | 46.8 | 80.0 / 52.0 | 57.5 | 37.6 |
| GPT-Realtime-1.5 | 0.59 | 48.3 | 77.9 / 55.0 | 41.2 | 34.7 |
| Gemini 3.1 Flash Live Preview minimal | 0.57 | 54.3 | 68.5 / 48.0 | 54.7 | 26.8 |
| Qwen 3.5 OMNI-plus-realtime | 2.14 | 39.0 | 60.0 / 50.0 | **59.0** | — |
| GPT-Realtime-2.0 xhigh | 1.63 | 47.8 | 81.0 / 58.0 | 58.2 | **48.5** |

- **时间感与主动视觉对比（vs GPT-Realtime-2.0 minimal）**：
  - `TimeSpeak`（定时开口）：**64.7** vs 4.3；`CueSpeak`（语言线索重叠响应）：**81.7** vs 2.9；
  - `RepCount-A`（动作计数）：**35.4** vs 1.3；`ProactiveVideoQA`（静音视频主动回答，静音基线 25.0）：**33.5** vs 25.0；`Charades`（动作起止 mIoU）：**32.4** vs 0。
  - 另报告 BigBench Audio 仅前台 **75.7** → 启用后台飙升至 **96.5**（直接印证双模型分工价值）。
- **重要时间差注记**：2026 年下半年竞品也大幅进步——OpenAI 9 月报告 **GPT-Live-1** 较 GPT-Realtime-2.1 在 Full-Duplex-Bench 提升 **+30 个百分点**；Google 12 月 2 日报告 **Gemini 4 Live** `ProactiveVideoQA` 达 **49.8**（子集口径）且 TTFA 达 **0.39 s**。目前尚无三家最新版本的同口径联合评测。

---

## 6. 公开信息边界与工程现实

1. **三层未公开黑盒**：(a) 200 ms 块内精确控制 token、静默表示与音文依赖顺序；(b) 客户端抖动缓冲、打断硬停播及与模型 KV 对账协议；(c) 后台委派 RPC、任务修订与多步工具撤销传播。
2. **200 ms 高频切片的真实基础设施成本**：
   - `N` 个在线会话 = 每秒 **`5N` 次增量请求**，每个请求都要读全历史 KV；以典型 32 层、8 KV 头、head dim 128、BF16 估算，每位置 KV 占 128 KiB，若每秒新增 60 个位置，单会话每分钟即消耗约 **450 MiB** 显存。
   - **真实线上坑**：SGLang [`#27024`](https://github.com/sgl-project/sglang/issues/27024) 直接暴露了旧版 streaming session 在高并发下因“固定驻留 KV 不被驱逐”导致的调度卡死问题（随后通过 `#42537`、`#42539` 与 `SGLang-Omni #2069` 持续修补）；TML 也在原文把长会话上下文管理列为待解难题。

---

## 7. 对 `nano-live` 的直接借鉴与 v2 演进清单

| 现有 `nano-live` 模块 | 现状核验 | 升级为 TML 式「200 ms Micro-Turn + 双模型」精简 v2 的改动 |
| :--- | :--- | :--- |
| **前端早融合**（[`codec.py`](../../nanolive/codec.py#L12) & [`model.py`](../../nanolive/model.py#L125)） | `AudioFrontend`（16 kHz STFT/log-Mel）+ 2 层 `Conv1d` Adapter，**本身就属于无厚重编码器的轻量早融合** | 保留现有轻量前端；200 ms 输入直接取 `3,200 samples → 40 Mel 帧 → 10 embeddings`；后续可做 `dMel` 与连续 `log-Mel` A/B |
| **主循环时钟**（[`stream_infer.py#L168`](../../nanolive/stream_infer.py#L168)） | `run()` 必须等 `_feed_audio()` 耗尽后才进 `_generate()`，存在整轮屏障 | 新增 5 Hz `step()` 调度器：采集/推理/播放分离队列，每 200 ms 消费 $I_n$、有界生成 $O_n$（现有 `ToyRVQCodec` 每帧 20 ms，每 tick 恰好对应 **10 帧槽**，跨 tick 保持 delay ring） |
| **单模型 `<think>` → 双模型后台**（[`stream_infer.py#L226`](../../nanolive/stream_infer.py#L226)） | 当前只有一个主干，工具挂起后在段边界可能 `await _wake` 等待 | 把 mock tool 升级为独立异步后台接口（`task_id`、`revision`、结构化对话快照 → 流式 `delta/result`），前台在下一 tick 自主决定继续聊还是播报结果，用户改口时递增 `revision` 过滤旧结果 |
| **停播与 KV 内存**（[`model.py#L33`](../../nanolive/model.py#L33) & [`stream_infer.py#L103`](../../nanolive/stream_infer.py#L103)） | `KVCache.append()` 每次 `torch.cat` 拷贝；`interrupt()` 把停播和杀后台绑在一起 | 给音频块加 `playback_epoch`，实现**停播 / 历史提交 / 后台取消三者解耦**；用预分配长度游标 KV 替代每次 `torch.cat` |
