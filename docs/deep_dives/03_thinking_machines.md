# 03. Thinking Machines Lab（`TML-Interaction-Small`）：200 ms 微轮次 + 双模型派

[← 上一篇：02 MiniCPM-o & LWS](02_minicpm_o_and_lws.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：04 NVIDIA 双路线 →](04_nvidia_duplex_tools.md)

> **30 秒看懂这一派在干什么**  
> 前两篇暴露了一个经典的“全双工不可能三角”：**Moshi（80 ms 平行流）** 嘴极快（~200 ms），但塞不进摄像头视频也做不了长思考；**MiniCPM-o 4.5（1 秒 TDM）** 能看视频也能端侧跑，但把单模型硬缩到 200 ms 智商就崩了。  
> **Thinking Machines Lab（2026-05）** 的破局方案代表了当下最接近商业终态的全双工范式——**把系统拆成「快嘴前台」+「慢脑后台」**：  
> 1. **前台 `TML-Interaction-Small`（276B MoE / 12B 激活）**：彻底省掉 Whisper / ViT 大编码器与独立 TTS，走 **Encoder-Free 早融合**，按 **200 ms 微轮次（5 Hz）** 同时吞吐音视频和文本，原生处理静默、抢话、附和与主动视觉；  
> 2. **后台 Background Model（7 月开权重候选 `Inkling`）**：只要遇到复杂推理、搜索、多步工具或生成式 UI，前台**非阻塞委派**给后台并继续和用户闲聊，等后台流式传回结果再由前台挑自然停顿揉进对话；  
> 3. **推理底座**：向开源社区贡献了 **SGLang Streaming Sessions（PR `#19171`）**，用 `SessionAwareCache` 扛住每秒 `5N` 次高频增量请求。

---

## 1. 先立全景：发布背景、公开边界与商业 Live API 客观对照

2026 年 5 月 11 日，Thinking Machines Lab（TML）在 Connectionism 发表长文 [*Interaction Models*](https://thinkingmachines.ai/blog/interaction-models/)（DOI `10.64434/tml.20260511`），5 月 19 日发布[交互研究资助公告](https://thinkingmachines.ai/news/interactivity-research-grants/)。文章直接向“外部 VAD + 对话状态机”的传统级联范式开火：**只靠静音时长切轮，根本分不清用户是在想词停顿、自我纠正、随口附和，还是真的讲完了**。

阅读本篇前，先明确严格的**公开 / 闭源边界**：
- **已公开且可核实**：架构总图、200 ms 时间轴关系、`276B / 12B active` MoE 规模、FD-bench 与主动视觉评测表、开源推理底座 [**SGLang PR `#19171`**](https://github.com/sgl-project/sglang/pull/19171)、确定性算子思路，以及 7 月发布的开权重后台推理候选模型 [**Inkling / Inkling-Small**](https://thinkingmachines.ai/news/introducing-inkling/#multimodality)。
- **`[未公开]`**：`TML-Interaction-Small` 权重、完整技术报告、精确层数/头数/专家数/控制符表、预训练数据与 Loss 配方、客户端硬停播协议及前后台序列化细节。

### 与两大商业 Live API 的客观能力对照（截至 2026-12-03）

> **严谨口径**：GPT-Live、GPT-Realtime 与 Gemini Live 同样闭源，下表只对比官方 API 文档可直接核实的接口契约，绝不猜测其未公开内部实现。

| 能力维度 | Thinking Machines（2026.05 研究系统） | OpenAI GPT-Live / Realtime（截至 2026.12） | Google Gemini Live（截至 2026.12） |
| :--- | :--- | :--- | :--- |
| **话权管理** | 200 ms 序列原生保留静默与重叠，前台模型自主决定等待、接话、插话或附和 | **GPT-Live** 持续听说并自主发声；**Realtime** 默认 `server_vad`/`semantic_vad` 或客户端手动切轮（[迁移指南](https://developers.openai.com/api/docs/guides/live-migration)） | `realtimeInput` 增量上行；默认自动 VAD（`START_OF_ACTIVITY_INTERRUPTS`），可关闭改发 `activityStart`/`activityEnd`（[API 参考](https://aistudio.google.com/api-reference/live)） |
| **重叠语音与同传** | 展示边听边说、短附和及请求驱动的语音同传 | **GPT-Live** 明示全双工并演示同传；Realtime 另有独立 `gpt-realtime-translate` | 对话端点支持流式收发与打断；独立 `gemini-4-live-translate` 边听边译（纯音频） |
| **时间与视觉主动性** | 音视频文本共享 200 ms 时间轴；支持定时提醒、线索重叠插话与纯画面变化触发开口 | `gpt-live-1.1` 为音频+文本；`gpt-realtime-2.1` 支持图像输入 | `realtimeInput.video` 最高 1 fps；**Gemini 4 Live**（2026-12-02）支持 `proactivity.proactiveVideo` 配合 `proactiveAudio` 触发视觉主动提醒（[能力文档](https://aistudio.google.com/docs/live-api/capabilities#proactive-video)） |
| **后台推理与工具** | 前台把完整对话上下文委派给独立 Background Model，后台流式回传、前台择机融入 | **GPT-Live** 提供托管 `responses` 与应用侧 `client`（经 `session.thinking.append` / `session.commentary.append` 注入）两种委派（[委派指南](https://developers.openai.com/api/docs/guides/live-delegation)） | 3.8 Live 与 **4 Live** 支持 `NON_BLOCKING` 异步函数与后台思考（`LOW/MEDIUM/HIGH` 档位暴露 `interaction_status`）（[工具文档](https://aistudio.google.com/docs/live-api/tools#async-function-calling)） |

> **关键辨析：别把「可打断的双向流式（Barge-in）」和「原生全双工」混为一谈**  
> 1. **`realtimeInput` 不是另一个模型，只是 Gemini Live API 里的实时上行流字段**（对应结构化历史通道 `clientContent`）；  
> 2. **从公开 API 契约看，Gemini Live（及早期 GPT-Realtime）本质上是“可随时打断的回合制半双工”**：协议默认开启自动 VAD，策略 `START_OF_ACTIVITY_INTERRUPTS`（“一开口就打断”）一旦听见用户出声就掐断当前生成，并向前端下发 `serverContent.interrupted`（通知客户端清队列闭嘴）；开发者也可设 `NO_INTERRUPTION`（禁止插嘴），或关闭自动 VAD 改成微信“按住说话”式由客户端手动发 `activityStart` / `activityEnd`；  
> 3. **语义补丁与边界**：Gemini 3.8 / 4 Live 新增了建连布尔开关 `proactivity: { proactiveAudio: true, proactiveVideo: true }`，让模型能忽略旁人闲聊/背景声并在无人说话时看画面主动提醒，但同传仍拆为独立纯音频端点 `gemini-4-live-translate`。正因未彻底脱离回合制 VAD 切轮，Gemini 3.1 Flash Live 在 FD-bench v1.5 抗重叠上仅得 **54.3**（原生全双工的 TML 为 **77.8**）。

---

## 2. 核心架构：看图三步拆懂 Encoder-Free 与 200 ms 微轮次（先看总图，再分步拆解）

先看下面这张总图建立全局坐标：**左边 A 是 `TML-Interaction-Small` 如何扔掉厚重编码器和独立 TTS、用极短前端直连 276B/12B MoE 主干；右边 B 是 200 ms（5 Hz）交错微轮次时间轴，以及它和 80 ms / 480 ms / 1,000 ms 四大主流时钟的几何对照**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/03_tml_architecture_and_microturns.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/03_tml_architecture_and_microturns.light.png">
    <img alt="Thinking Machines TML-Interaction-Small Encoder-Free Architecture and 200ms Micro-Turns" src="../../assets/deep_dives/03_tml_architecture_and_microturns.light.png" width="100%">
  </picture>
</p>

### 第一步：200 ms 微轮次（Micro-Turns）是怎么跑的？

与第 02 篇 MiniCPM-o 4.5（1,000 ms TDM）同属“周期时间片”思路，但 TML 把片长压小 **5 倍** 到 **200 ms（5 Hz）**——每 2 秒推进 **10 步**（对照 Moshi 25 步、DuplexOmni 4.2 步、MiniCPM-o 4.5 2 步）：

1. **模型侧（KV 因果序列视角）**：Transformer 内部不能“同时”吃 $I_1$ 和吐 $O_0$，必须把输入块 $I_n$ 与输出块 $O_n$ 严格交替排成单线先来后到，持续写入同一份 GPU 驻留 KV Cache：
   $$I_0 \;\to\; O_0 \;\to\; I_1 \;\to\; O_1 \;\to\; I_2 \;\to\; O_2 \;\to\; I_3 \;\to\; O_3 \;\to\; \dots$$
2. **物理墙钟侧（麦克风采集与扬声器播放视角）**：当 `t = 200 ms` 录完 $I_0$ 后，模型立刻增量 prefill $I_0$ 并生成对应的 200 ms 输出 $O_0$；**在 `200–400 ms` 扬声器播放 $O_0$ 的同时，麦克风和摄像头正在同步采集 $I_1$**——所以在通话者的感受里，$I_1$ 和 $O_0$ 是严格物理重叠发生的！静默、思考停顿、短附和、自我纠正与纯视觉变化全部原样留在序列里，彻底扔掉外挂 VAD 切轮。
3. **采集等待缩短 5 倍**：相比 1 秒片长（均匀相位均值等 **500 ms**），200 ms 片长把片内采集等待压到了均值 **100 ms**，配合轻量前端把 FD-bench v1 接话延迟实测压到了 **0.40 s**。

> **回应第 02 篇留下的悬念：MiniCPM-o 4.5 表 1 刚证明片长缩到 200 ms 智商会腰斩，TML 凭什么能跑稳 200 ms？**  
> 关键在三个结构差异：① MiniCPM-o 4.5 是拿单个 8B 稠密视觉底座去硬扛 200 ms 切片；而 TML 用 **276B 总参数 / 12B 激活的 MoE 从零端到端联合训练**，专门针对 200 ms 交互优化；② TML **不要求前台模型在 200 ms 节拍里硬做长推理和调工具**，而是全部异步外包给了独立的 Background Model；③ 推理侧专门改造了 SGLang `SessionAwareCache` 与小形状 MoE 算子，消除了每 200 ms 频繁发起小请求的框架开销。

---

### 第二步：Encoder-Free 早融合——到底省掉了什么？保留了什么？

注意：**“Encoder-Free” 并不是把原始 24 kHz 波形或原始 RGB 像素直接丢进注意力层，而是省去了厚重的独立预训练编码器（如 307M Whisper、418M SigLIP ViT）与独立的自回归 TTS 解码器（如 20 层 Llama Speech Decoder）**，只留极薄的模态前端，把跨模态理解全部放进 276B MoE 主干里从零联合训练：

1. **音频输入（`dMel + 轻量 Embedding`）**：省去 Whisper，直接将 log-Mel 滤波器能量离散量化进有限 bin（引用 [Bai et al. 2024](https://arxiv.org/html/2407.15835) 的 `dMel` 思路），再查轻量嵌入表直入主干；
2. **视频输入（`40×40 Patch + hMLP`）**：省去 27 层 ViT，直接把画面切成 **40×40 像素块**，过一个分层 MLP stem（引用 [Touvron et al. 2022](https://arxiv.org/html/2203.09795#S5) 的 `hMLP`，在单块内逐级聚合子块，等价于 `kernel = stride` 卷积）；
3. **三模态早融合（`Bag of Embeddings`）**：这是官方 5 月 11 日架构图里的原始高层标签——音频、视频和文本/后台事件嵌入共同打包汇入共享主干，**单轮微轮次可接收三模态的任意子集**（*注：袋内具体排序与时间/模态位置编码 `[未公开]`*）；
4. **双输出头（`Unembedding` 文本头 + `Flow Matching` 连续音频头）**：官方原图在共享 Transformer 顶上明确分出两条出口——文本走标准线性 `Unembedding`，音频走 **Flow Head**（引用 [Lipman et al. 2022](https://arxiv.org/html/2210.02747) 回归速度场，经 ODE 积分直接生成连续 Mel 频谱再送流式 Vocoder，省去离散 RVQ 码本与 20 层独立 TTS；*注：单个 200 ms 输出块 $O_n$ 内文本与 Mel 是并行还是先后条件生成 `[未公开]`*）。

---

### 第三步：撑起 200 ms 双向服务的两项硬核底层 Kernel 细节

原文坦言，当初更大的预训练模型跑不动 200 ms 节拍，即使压到 `12B active` MoE，仍依赖两项底层 GPU 算子级优化：

1. **为什么小批量 MoE 必须改用 `gather + GEMV`？**
   - **GEMM（矩阵 × 矩阵）**适合大批量把 Tensor Core 算力打满；而 **GEMV（矩阵 × 向量）**专为极小批量优化显存 HBM 读取带宽。
   - 在 200 ms 高频双向流式服务里，每次只进极少 token，经 MoE 路由分散到各专家后，**每个激活专家可能只分到 1–2 个 token**！如果硬跑常规 grouped GEMM，必须为了对齐矩阵维度补一大堆零（padding），白白浪费算力与显存带宽；改用 **`gather + GEMV`** 直接按路由索引捞出这几个向量逐个做矩阵-向量乘，彻底砍掉 padding 浪费与 GEMM 启动开销。

2. **什么是 `Trainer–Sampler 逐比特对齐`？什么是 `Split-KV`、为什么训练时不做 Split-KV？**（[官方系统长文](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)）
   - **根源（浮点加法不满足结合律）**：计算机里 `(a + b) + c ≠ a + (b + c)`。做 RL 时，线上采样引擎（Sampler）与训练引擎（Trainer）哪怕权重和输入完全一样，只要并行累加顺序不同，算出来的 logits 尾数就会差几个 bit；在 200 ms 几百步长会话里，这点尾差会滚雪球，导致 **RL 隐形 off-policy 漂移甚至发散**！
   - **什么是 `Split-KV`（FlashDecoding），为什么训练时不做？** 以一张拥有 **132 个计算车间（SM）** 的 H100 为例：
     - **推理 Decode 阶段**：每次只算 **1 个新 Query**（$L_q = 1$）。若并发小（如 $B=1$、GQA 8 个 KV 头），总任务只有 `1 × 8 × 1 = 8` 块，**124 个车间全在摸鱼**！于是推理引擎把长达 32K 的 KV Cache 横着劈成 16 份（**Split-KV**），让 128 个车间并行算局部 Attention 再归约合并，提速十几倍；
     - **训练阶段（和长 Prefill）**：整句 Teacher Forcing 一次输入 $L_q = 4096+$ 个 Query，光靠 `B × H × (L_q / 128)` 就轻松拆出几千个任务块，**132 个车间早就 100% 满载**；此时再去拆 KV 反而多出把局部结果写回慢速 HBM 再读出合并的额外开销，所以标准训练不拆 KV，直接沿单线从头加到尾！
   - **TML 的三板斧（端到端额外开销 < 5%）**：① **Batch-Invariant Kernels** 锁死 RMSNorm 与矩阵乘归约树，不随 batch size 变化；② **统一 Prefill 与 Decode 的 Split-KV 切刀位置**（原文举例固定每 4,096 token 一刀、left-aligned），让训练与推理按完全一致的分块树累加；③ 在 Blackwell 上借助 **NVLS** 硬件集合通信做确定性 All-Reduce / Reduce-Scatter，锁死跨卡求和顺序——最终实现 **Trainer 与 Sampler 逐比特 100% 对齐**！

<details>
<summary><b>展开查看：Encoder-Free 各模态路径的论文引用基线与 [未公开] 参数清单</b></summary>

| 模态路径 | 官方已披露信息 | 引用论文基线与 TML `[未公开]` 边界 |
| :--- | :--- | :--- |
| **音频输入** | `Audio → dMel → lightweight embedding` | Bai et al. (2024) 主实验用 80 Mel、50 ms 窗、25 ms hop、16 离散量化值（40 Hz）；**TML 实际采样率、Mel 维、窗/hop、量化边界与每 200 ms embedding 数 `[未公开]`** |
| **视频输入** | `40×40 pixel patch → hMLP` | Touvron et al. (2022) 示例从 `2×2` 逐级聚到 `16×16`；**TML 采样 fps、分辨率、stride、裁剪补齐与缺帧处理 `[未公开]`** |
| **融合与文本** | `Bag of embeddings → 276B/12B MoE → Unembedding` | **具体排列顺序、池化方式、时间/模态位置编码、tokenizer、层数/头数/专家 top-$k$ 及音文输出依赖顺序 `[未公开]`** |
| **音频输出** | `Transformer → Flow Head → Mel` | Lipman et al. (2022) 连续流速度场回归；**TML 目标 Mel 规格、条件张量、ODE 求解器、采样步数（NFE）、Vocoder 型号及跨块拼接方式 `[未公开]`** |

</details>

---

## 3. 双脑异步协同 & SGLang Streaming Sessions 开源干货（先看总图，再拆机制）

理解了前台 200 ms 骨架后，还有两大核心支柱让这套系统真正能干重活、扛并发：**① 快嘴前台怎么把重推理和工具异步外包给后台（图 A）？② 推理引擎怎么扛住每秒 `5N` 次高频微轮次而不被 Radix Tree 拖死（图 B）？** 先看总图：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/03_tml_dual_model_and_sglang.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/03_tml_dual_model_and_sglang.light.png">
    <img alt="Thinking Machines Dual-Model Async Collaboration and SGLang Streaming Sessions" src="../../assets/deep_dives/03_tml_dual_model_and_sglang.light.png" width="100%">
  </picture>
</p>

### 3.1 Interaction Model + Background Model：快嘴前台与慢脑后台怎么配合？（图 A）

把“200 ms 极速响应”和“数秒级深度思考/搜网/写 UI”拆给两个独立模型，整条流程跑成四步：

1. **非阻塞委派**：前台听出复杂需求后，一边用自然口语稳住用户（“好呀，我马上帮你查一下，顺便问下偏好上午还是下午？”），一边把**包含完整对话的上下文包**异步丢给后台（*注：该上下文包是原始音视频、转录还是嵌入组合 `[未公开]`*）；
2. **后台自由长考，前台 5 Hz 不停摆**：后台不受 200 ms 时钟约束，可以自由跑长 CoT、执行网页搜索、调用多步外部 API 甚至生成交互式 UI 代码；与此同时，前台照常每 200 ms 吞进用户声音与画面，回答追问、附和闲聊；
3. **流式回传 + 前台自主择机融入**：后台不必等到全部彻底跑完才交卷，而是**边出阶段结论边流式推回前台**；前台看着用户当下状态（正在说话就先按住不插嘴，遇到自然停顿再顺口播报），自己决定何时把新事实揉进对话；
4. **实测红利与后台身份线索**：在 **BigBench Audio** 上，仅用前台得 **75.7**，启用后台直接飙升至 **96.5（+20.8 分）**！TML 在 2026 年 7 月开源 **Inkling** 与 **Inkling-Small（276B / 12B active）** 时明确指出，其设计目标之一正是担任该交互系统的后台推理模型（*注：5 月预览与 FD-bench v3 实际所用后台 checkpoint 与取消传播语义 `[未公开]`*）。

#### 对比两家商业 API 的显式「打断与取消」契约
既然 TML 的后台取消协议未公开，对照已公开文档的两家商业 API 能看清工程落地的两种标准做法：
- **OpenAI GPT-Live**：**说话被打断时后台任务默认可继续运行**，由应用层按 `delegation_id` 决定是否取消及如何确认外部副作用；WebSocket 停播由客户端丢弃排队音频，并通过 `conversation.item.truncate.audio_end_ms` 上报用户实际听到的截断点；
- **Google Gemini Live**：服务端检出打断时立刻停生成，并下发 **`serverContent.interrupted`**（驱使客户端清队列停播）与 **`toolCallCancellation.ids`**（通知客户端尝试撤销进行中的函数调用）；非阻塞函数支持 `SILENT` / `WHEN_IDLE` / `INTERRUPT` 三种回注时机调度。

---

### 3.2 开源工程干货：SGLang Streaming Sessions（PR `#19171`）（图 B）

把每个 200 ms 微轮次当成一个短请求发给常规 LLM 推理框架，会立刻撞上一堵隐藏的墙：**每 200 ms 只进 ~16 个输入 token、只出 ~8 个输出 token，真正算 GPU 矩阵的时间极短，大量时间全耗在 Radix Tree 前缀匹配、加树锁、分配/释放 KV 页和调度器开销上**——随着会话变长，延迟会一路飙升！

TML 把内部解法直接开源贡献给了 SGLang（[`sgl-project/sglang#19171`](https://github.com/sgl-project/sglang/pull/19171)，2026-02-28 合并，commit `c6cb0c9`，服务端参数 `--enable-streaming-session`）：

1. **首轮建 `SessionSlot` 钉住 GPU 驻留 KV（[`session_aware_cache.py#L30`](https://github.com/sgl-project/sglang/blob/c6cb0c9649e1afedc8ef7ffda52bbf17d3b34454/python/sglang/srt/mem_cache/session_aware_cache.py#L30)）**：客户端调用 `/open_session` 并设 `streaming: true` 后，首轮请求走一次常规 prefix cache；首轮结束时，`SessionAwareCache` 创建一个 **`SessionSlot`**，直接记下 `req_pool_idx`、已提交和已分配的 KV 长度、首轮树节点及受保护长度；
2. **后续每 200 ms 靠 `_VirtualNode` 绕过 Radix 树锁零拷贝接管（[`session_aware_cache.py#L159`](https://github.com/sgl-project/sglang/blob/c6cb0c9649e1afedc8ef7ffda52bbf17d3b34454/python/sglang/srt/mem_cache/session_aware_cache.py#L159)）**：
   - 后续 `/generate` 只需发新增 `input_ids` 和 `session_params.id`（Streaming 模式显式拒绝 `replace`、`drop_previous_output` 与非零 `offset`）；
   - `match_prefix()` 直接从 `SessionSlot` 恢复 request pool row 和已有显存设备索引，有效前缀长度为 `min(kv_committed_len, max_prefix_len)`；
   - 通过 **`_VirtualNode`** 彻底跳过真实 Radix 树锁与 `cache_unfinished_req()` 树更新，请求结束时 `cache_finished_req()` 把更新后的 KV 状态直接交回 slot，直到 `/close_session` 或 `timeout` 才统一释放。
3. **实测加速（PR 基准：4 并发 × 300 轮，每轮 16 输入 + 8 输出文本 token）**：
   - `no_session`：均 **97.4 ms** → 末 10 轮爬升至 **150.4 ms**；
   - `regular_session`：均 **96.2 ms** → 末 10 轮爬升至 **150.0 ms**；
   - **`streaming_session`**：均 **62.9 ms（1.55×）** → 末 10 轮稳在 **61.0 ms（2.47×）**，彻底消除长会话延迟爬坡！

#### 不可忽视的生产级坑：固定驻留 KV 的显存账与调度死锁
- **单会话显存账（通用 GQA 算例）**：对 32 层、8 KV 头、head dim 128、BF16 模型，单位置 KV 占 `2 × 32 × 8 × 128 × 2 B = 128 KiB`；若多模态每秒新增 60 个 KV 位置，**单个在线会话每分钟就要吃掉 ~450 MiB 显存**（`N` 个会话同时产生每秒 `5N` 次增量微轮次，每次新 query 仍需读取全部历史 K/V）；
- **真实线上坑（[SGLang Issue `#27024`](https://github.com/sgl-project/sglang/issues/27024)）**：旧版 streaming session 在高并发下因大量固定驻留 KV 无法被驱逐，曾直接导致调度器卡死！后续社区通过 [`#42537`](https://github.com/sgl-project/sglang/pull/42537)（将 KV record 与树锁归属提前至首轮）、[`#42539`](https://github.com/sgl-project/sglang/pull/42539)（按 owner 去重统计）与 [`SGLang-Omni #2069`](https://github.com/sgl-project/sglang-omni/pull/2069) 持续修补；TML 也在原文末尾明确将**长会话上下文管理与连接可靠性**列为待攻克难题。

---

## 4. 实测成绩单、基准口径与三层 `[未公开]` 边界（先看总图，再读细项）

先看下面这张实测与公开边界审计总图：**左边 A 展示 2026 年 5 月发布基准的全景对比（含 TML 的强项与短板）；右边 B 严格划清「已公开可借鉴」与「三层核心 `[未公开]` 黑盒」**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/03_tml_benchmarks_and_boundaries.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/03_tml_benchmarks_and_boundaries.light.png">
    <img alt="TML-Interaction-Small Benchmarks and Disclosure Boundary Audit" src="../../assets/deep_dives/03_tml_benchmarks_and_boundaries.light.png" width="100%">
  </picture>
</p>

### 4.1 先读懂评测指标：FD-bench v1 / v1.5 / v3 到底测什么？

- **FD-bench v1**（[arXiv:2503.04721](https://arxiv.org/html/2503.04721)）：测停顿误抢话、**模型发出的附和**、平滑接话与打断；**接话延迟**定义为“用户语音结束 → 模型开始回应”（仅对成功接话 `TO=1` 样本求均值）；
- **FD-bench v1.5**（[arXiv:2507.23159](https://arxiv.org/html/2507.23159)）：重点测抗重叠干扰——含 **200 条真打断、99 条用户附和、100 条对旁人说话、100 条背景语音**，要求真打断立刻让话、其余三类抗干扰续讲（并分别计量 `stop latency` 与 `response latency`）；
- **FD-bench v3**（[arXiv:2604.04847](https://arxiv.org/html/2604.04847)）：含 **100 段真人含犹豫/口误/自我修正录音、79 场景、4 业务域、12 个 mock 工具**；`Pass@1` 要求工具名多重集合精确匹配且逐调用验证参数，同时分开计量“先嘴上说正在查”与“真正说出答案”的延迟！

### 4.2 TML 2026 年 5 月发布实测表（[TML Benchmarks](https://thinkingmachines.ai/blog/interaction-models/#benchmarks)）

| 模型及档位 | FD v1 接话延迟 (s ↓) | FD v1.5 Avg (↑) | FD v3 质量 / Pass@1 (% ↑) | QIVD (% ↑) | Audio MultiChallenge (% ↑) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TML-Interaction-Small** | **0.40** | **77.8** | **82.8 / 68.0**（启用后台） | 54.0 | 43.4 |
| GPT-Realtime-2.0 minimal | 1.18 | 46.8 | 80.0 / 52.0 | 57.5 | 37.6 |
| GPT-Realtime-1.5 | 0.59 | 48.3 | 77.9 / 55.0 | 41.2 | 34.7 |
| Gemini 3.1 Flash Live Preview minimal | 0.57 | 54.3 | 68.5 / 48.0 | 54.7 | 26.8 |
| Qwen 3.5 OMNI-plus-realtime | 2.14 | 39.0 | 60.0 / 50.0 | **59.0** | — |
| GPT-Realtime-2.0 xhigh | 1.63 | 47.8 | 81.0 / 58.0 | 58.2 | **48.5** |
| Gemini 3.1 Flash Live Preview high | 0.94 | 45.5 | 71.4 / 48.0 | 56.1 | 36.1 |

- **强项极其突出**：全双工敏捷度（FD v1 比最快对照快 **0.17 s**）、抗重叠干扰（FD v1.5 领先 **+23.5 分**）、真实含口误语音的工具调用（FD v3 Pass@1 领先 **+10 pt**），以及原生时间感与主动视觉全面碾压当时 5 月的 GPT-Realtime-2.0 minimal：

| 任务 | 评测含义与得分口径 | TML-Interaction-Small | GPT-Realtime-2.0 minimal |
| :--- | :--- | :---: | :---: |
| **TimeSpeak** | 在目标时间窗说出语义正确的内容（macro accuracy） | **64.7** | 4.3 |
| **CueSpeak** | 及时响应语言线索（满分需与用户**重叠发声**且语义时机双对） | **81.7** | 2.9 |
| **RepCount-A** | 视觉动作计数（倒数第二次动作后最后一个数字误差 ≤ 1） | **35.4** | 1.3 |
| **ProactiveVideoQA** | 播完问题留 2 s 静默再播静音视频主动回答（`PAUC@ω=0.5`，静默基线 25.0） | **33.5** | 25.0 |
| **Charades** | 检测指定动作起止时间区间（mIoU） | **32.4** | 0.0 |

- **客观短板与时间差提醒**：
  1. **五月表内已可见短板**：流式音视频问答 **QIVD**（`54.0%`）落后于 Qwen 3.5 RT（`59.0%`）与 GPT-2.0 xhigh（`58.2%`）；**Audio MultiChallenge**（`43.4%`）落后于 GPT-2.0 xhigh（`48.5%`）；另外文章展示了语音同传，但未公布独立同传的准确率、首译延迟与持续滞后；
  2. **2026 下半年竞品已大幅追赶**：OpenAI 9 月报告 **GPT-Live-1** 较 GPT-Realtime-2.1 在 Full-Duplex-Bench 跃升 **+30 个百分点**；Google 12 月 2 日报告 **Gemini 4 Live** 的 `ProactiveVideoQA` 达 **49.8**（WEB/EGO 82.7% 子集口径）且 TTFA 低至 **0.39 s**。目前三家最新版本尚缺同口径联合实测。

---

## 5. 训练披露与三层 `[未公开]` 黑盒审计

- **已披露的训练信息极少**：官方仅说明前台（轻量前端 + 共享 MoE + Flow Head）**从零端到端联合训练**，安全对齐包含 TTS 合成的拒绝/过拒样本与自动 red-team 多轮数据（文本 HarmBench 拒绝率 **99.0%**，VoiceBench IFEval **82.1**，文本 IFEval **89.7**）。
- **工程复现必须直面的三层 `[未公开]` 黑盒**：
  1. **模型内控制协议**：200 ms 块内精确控制符表、静默是否占显式 token、训练 Loss 掩码及音文生成先后顺序；
  2. **客户端停播与 KV 对账**：jitter buffer 深度、已生成/已发送/已实播三条游标如何对账，以及被打断后是否回退未播出 KV；
  3. **后台 RPC 与取消传播**：前后台上下文序列化、并发上限、口头打断时后台是否自动取消、以及多步外部动作的撤销与幂等保证。

---

## 6. 对 `nano-live` 的直接借鉴与 v2 演进路线

虽然 TML 权重闭源，但它的三大核心抽象——**轻量早融合前端 + 200 ms（5 Hz）微轮次 + 独立异步后台模型与解耦取消**——恰好与 `nano-live` 的极简骨架高度契合！

| `nano-live` 文件 | 当前实现核验 | 向 TML 式「200 ms 微轮次 + 双模型」v2 演进的关键改动 |
| :--- | :--- | :--- |
| **声学前端**（[`codec.py#L12-L95`](../../nanolive/codec.py#L12-L95)） | `AudioFrontend`（16 kHz STFT/log-Mel，`n_fft=512, hop=80`，留 432 样本续状态）+ `ToyRVQCodec`（20 ms/帧） | **天生契合 Encoder-Free 早融合！** 保留现有轻量前端，200 ms 块正好取 **`3,200 samples → 40 Mel 帧 → 10 个输入 embedding`**；输出侧 `ToyRVQCodec` 20 ms/帧正好对应 **每 tick 10 个输出帧槽**（跨 tick 维持 delay ring） |
| **模型与 KV**（[`model.py#L33-L190`](../../nanolive/model.py#L33-L190)） | `AudioAdapter`（2 层 `Conv1d(k=2,s=2)` + MLP）直入共享 Transformer；`KVCache.append()` 每次 `torch.cat` | 借鉴 SGLang `SessionSlot` 思路，用**预分配固定缓冲 + 长度游标**取代每次 `torch.cat` 拷贝，同时维护单调绝对时间位置防长会话滑窗倒退 |
| **主循环时钟**（[`stream_infer.py#L66-L194`](../../nanolive/stream_infer.py#L66-L194)） | `run()` 先等 `_feed_audio()` 耗尽才进 `_generate()`，存在整轮屏障 | 新建会话级 **5 Hz `step()`** 调度器：采集/推理/播放分离有界队列，单写者独占前台 KV；每 200 ms 消费 $I_n$、有界生成 $O_n$ 并同步采集 $I_{n+1}$（静默填真实静默，掉包标缺失） |
| **双模型与三层解耦取消**（[`stream_infer.py#L103-L286`](../../nanolive/stream_infer.py#L103-L286)） | 单模型 `<think>` + 工具在段边界可能 `await _wake`；`interrupt()` 把停播与杀后台绑在一起；`history` 仅记 `PAD` | 1. 将 mock tool 升级为独立异步后台（`task_id`、`revision`、结构化对话快照 → 流式 `delta/result`），用户改口递增 `revision` 过滤旧结果；<br>2. 为音频块加 **`playback_epoch`**，把**停播 / 历史提交（已生成·已发送·已实播三游标）/ 后台取消**彻底解耦！ |

### v2 推荐落地顺序（先跑通机制，再做模态消融）
1. **5 Hz 双向时间轴**：拆掉 `run()` 整轮屏障，验证输入未 EOF 时已有输出、发声期间新输入持续写进 KV；
2. **话权/文本/声学解耦**：统一训练与推理的 `I_n → O_n → I_{n+1}` 序列，用双轨数据验证停顿、真插话、用户附和与第三方背景声；
3. **独立异步后台 + 三游标取消**：验证短附和**不误杀**后台任务、真打断立刻清未播 PCM 并递增 `playback_epoch`、改口后旧 `revision` 永不泄漏发声；
4. **低频视觉与连续声学 A/B**：核心时序验收通过后再加低频图像 `patch + MLP` 验证静音画面主动发声，并独立做 `log-Mel+Conv1d` vs `dMel` 与 `DepthAudioHead` vs `Flow Matching Head` 对照实验。
