# 02. OpenBMB MiniCPM-o 家族（2.6 → 4.5）& LWS：1 秒周期时间片 TDM 派

[← 上一篇：01 Moshi & PersonaPlex](01_moshi_and_personaplex.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：03 Thinking Machines →](03_thinking_machines.md)

> **30 秒看懂这一派在干什么**  
> 上一篇的 Moshi 把一切压成 **80 ms 等拍平行流**，语音快到 200 ms，但只要**加上摄像头看视频**或**想写大段代码/长思考**，80 ms 节拍就会立刻崩溃。  
> **MiniCPM-o 4.5（OpenBMB, 2026）** 换了一种完全不同的时钟哲学——**1 秒显式时间片 TDM（Omni-Flow）**：每隔 1 秒钟，把这 1 秒看到的画面（64 个视觉向量）和听到的声音（10 个音频向量）打包成一张标准 `<unit>…</unit>` 卡片，像读普通文本一样送进 **Qwen3-8B**。每过 1 秒，模型只需做一个清爽决策：安静接着看（`<|listen|>`），或者开口说 1 秒的话（`<|speak|>`）。这套设计让 9.34B 音视频全双工模型在端侧 INT4 仅占 **11 GB 显存**，跑出 **RTF 0.21**！  
> 同团队的 **LWS（Listen-Write-Speak, 2026）** 在同一 1 秒底座上再进一步：既然“听”的时候和“后台播 TTS”的时候主 LLM 还有空，不如干脆打开一条**独立可见写作通道**——**边听边在心里记笔记，开口时先吐极短口语摘要丢给 TTS，趁播音这 1 秒同步往屏幕狂写完整代码、表格和长推导**。

---

## 1. 先立全景：2.6 → 4.5 → LWS 家族演进与四维能力坐标

先把三代工作放到同一坐标系里，划清论文宣传与公开代码的真实边界（下述源码对应固定提交：`MiniCPM-o-Demo` [`47709a9`](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/47709a9210dfd71afa76c058e017fc8c4db5c8d2)、`MiniCPM-V` [`c338612`](https://github.com/OpenBMB/MiniCPM-V/tree/c338612890a93889f08be0155c62706c6e4d00ef)、`lws_demo` [`7677763`](https://github.com/zly-idleness/lws_demo/tree/76777638b28a6037199f89c4863d7dde956d3af5)）。四维能力沿用 LWS 论文 Table 1 口径：**FD**（全双工持续重叠）、**FT**（自由文本）、**CL**（听时持续写作）、**CS**（说时持续写作）：

| 代际 / 系统 | 出处与开源 | 核心突破与真实边界 | FD 全双工 | FT 自由文本 | CL 听时写 | CS 说时写 |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **MiniCPM-o 2.6**（2025-01） | [技术报告](https://openbmb.notion.site/MiniCPM-o-2-6-A-GPT-4o-Level-MLLM-for-Vision-Speech-and-Multimodal-Live-Streaming-on-Your-Phone-185ede1b7a558042b5d5e45e6b237da9) · [Issue #894](https://github.com/OpenBMB/MiniCPM-V/issues/894) | 8B（SigLIP-400M + Whisper-medium + ChatTTS-200M + Qwen2.5-7B）；**最早提出 1 秒 TDM 思想，但维护者明确确认公开版仍是按轮次（turn-based）** | 公开版按轮次 | 常规问答 | 无 | 无 |
| **MiniCPM-o 4.5**（2026-02 / 04） | [arXiv:2604.27393](https://arxiv.org/abs/2604.27393) · [Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) · [HF 权重](https://huggingface.co/openbmb/MiniCPM-o-4_5) | **9.34B（Omni-Flow）**：从 MiniCPM-V 4.5 起步，真正落地 **1 秒视听全双工、TAIL 音文配速与 1 Hz 主动提醒** | **音/视听持续更新** | 支持；全双工语音路径文本与口述内容共享 | 仅返回 `listen` 状态 | 与口述共享同一文本流 |
| **LWS**（2026-05 / 09） | [arXiv:2606.07547](https://arxiv.org/abs/2606.07547) · [lws_demo](https://github.com/zly-idleness/lws_demo) · [500K 数据](https://www.modelscope.cn/datasets/CowboyZ/lws-dataset-500k) | 同团队 7 位作者基于 4.5 语音底座**仅微调主 LLM**，引入 **Listen-Write-Speak 三通道** | **语音持续更新** | `reply_cogn` 支持 Markdown / 代码 / 推导 | **`ls_cogn` 听时笔记** | **`reply_cogn` 与 `speak` 分路并行** |

> **一个容易混淆的接口细节**：在 MiniCPM-o 4.5 的源码 [`modeling_minicpmo.py#L3163-L3229`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3163-L3229) 里，传 `generate_audio=False` 可以跳过语音合成只出文字，但这只是“静音模式”；而 LWS 在 [`async_model.py#L954-L1045`](https://github.com/zly-idleness/lws_demo/blob/76777638b28a6037199f89c4863d7dde956d3af5/triplex_runtime/async_model.py#L954-L1045) 里是在**保留自然口述的同时，平行再生成一条更完整、结构化的书面内容**，二者完全不同。

---

## 2. 核心架构：看图三步拆懂 Omni-Flow 1 秒 TDM（先看总图，再分步拆解）

先看下面这张总图建立坐标：**左边 A 是 9.34B 神经网络怎么在 1 秒内自下而上吞进画面+声音、吐出文字+语音；右边 B 是连续 3 秒的 1 s 时间片如何展开，以及为什么片长不能硬缩到 0.2 s**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/02_minicpmo_omniflow_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/02_minicpmo_omniflow_architecture.light.png">
    <img alt="MiniCPM-o 4.5 Omni-Flow Architecture, 1s TDM Timeline and Table 1 Ablation" src="../../assets/deep_dives/02_minicpmo_omniflow_architecture.light.png" width="100%">
  </picture>
</p>

### 第一步：为什么 Moshi 怕视频，而 1 秒 TDM 吃得下？——先算“每秒 Token 账”

在上一篇里，Moshi 每 **80 ms** 必须走 1 步（1 秒走 12.5 步），若每帧塞进图像 patch，序列会瞬间爆炸。MiniCPM-o 4.5 直接把音视频都压成**极精简的连续向量**，再按 **1 秒**切块：

1. **视觉流（1 FPS → 每秒仅 64 个向量）**：
   - 全双工模式下摄像头每秒抽 1 帧（单图最大 `448×448`，离线模式最高支持 `2240×2240` LLaVA-UHD 切图），过 **SigLIP ViT（417.8M，27 层）** 得到 $32 \times 32 = 1024$ 个 patch；
   - 紧接着过 **2D Perceiver Resampler（88.9M）**：用 **64 个可学习 query** 对 1,024 个带 2D 位置编码的 patch 做交叉注意力，实现 **16× 压缩**，最终每帧只占 **`[64, 4096]`**（源码 [`modeling_minicpmo.py#L3544-L3647`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3544-L3647)）。
2. **音频输入流（16 kHz → 每秒仅 10 个向量）**：
   - 麦克风 16 kHz 声音变成 80-bin Mel 频谱，送进 **流式 Whisper Medium（307.2M，24 层）**——注意它不是切片独立算，而是采用**块内双向注意 + 保留历史音频 KV Cache**，产出 50 帧/s；
   - 再经 **Audio Projector（21M，`1024→4096→4096`）+ `AvgPool1d(k=5, s=5)`** 5× 池化，最终每 1 秒音频只占 **`[10, 4096]`**（**10 token/s**，源码 [`modeling_minicpmo.py#L586-L644`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L586-L644)）。
   - *两个源码实证细节*：① 16 kHz 首包入口目标设 `1,035 ms`（16,560 样本，按 hop=160 向下对齐实际消费 **1,030 ms** = 16,480 样本），用来弥补 STFT 半窗（12.5 ms）与 CNN 边界冗余（20 ms），第 2 片起严格回到 **1,000 ms**；② 送进主 LLM 的是**连续 Whisper embedding**，而非离散音频码（LWS 论文 §3.1 曾泛称 “discrete audio tokens”，但 §3.3、架构图与公开 Demo 代码实证均走流式连续 Whisper embedding）。

**合算下来**：1 秒钟的「高清画面 + 麦克风声音 + 边界符」总共只消耗 **`64 + 10 + 4 ≈ 78` 个 LLM token**！这让标准 8B 大模型在 40,960 上下文窗口里轻松装下好几分钟的音视频连续直播。

---

### 第二步：标准 Qwen3-8B 怎么吃 `<unit>`？（跟 Moshi 架构的本质分水岭）

拿到这 74 个连续向量后，MiniCPM-o 4.5 **完全没有魔改大语言模型主干**——中间 36 层就是原汁原味的 **Qwen3-8B**（宽 4096，32 Q / 8 KV 头，RoPE $\theta = 10^6$）。

它和 Moshi 的根本区别在于**如何组织时间轴**：
- **Moshi（平行求和）**：把 17 路离散码硬压成 **1 个**向量，每 80 ms 推进 1 步；
- **Omni-Flow（串行展平 TDM）**：约定第 $k$ 秒（$k = 1, 2, 3, \dots$）对应物理时间段 $[(k-1)\text{ s},\; k\text{ s}]$。每到整秒时刻 $t = k\text{ s}$ 刚录满本秒的视觉 $V_k$ 与音频 $A_k$，就往同一份 Qwen3-8B KV Cache 尾部依次追加三段，最终落盘成第 $k$ 个完整单元 $g_k$：

$$
g_k = \big[\,\underbrace{\langle\text{unit}\rangle,\; V_k\,(64\text{ tok}),\; A_k\,(10\text{ tok})}_{\text{① 代码 Prefill 输入}},\; \underbrace{O_k}_{\text{② 模型 Decode 写回 KV}},\; \underbrace{\langle/\text{unit}\rangle}_{\text{③ 代码硬合盖}}\,\big], \qquad \text{Sequence} = g_1;\, g_2;\, g_3;\, \dots
$$

把官方横轴时间 × 纵轴分层示意图按**真实物理墙钟**细化展开（`0.0 s → 5.0 s`），就能一眼看清「物理并行」与「KV 因果顺序」如何丝毫不打架：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/02_minicpmo_realtime_timeline.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/02_minicpmo_realtime_timeline.light.png">
    <img alt="MiniCPM-o 4.5 Physical Timeline Layered Architecture (0.0s to 5.0s)" src="../../assets/deep_dives/02_minicpmo_realtime_timeline.light.png" width="100%">
  </picture>
</p>

看懂这张细化时间轴图，四个最容易搞混的底层问题会一次性全部打通：
1. **`<unit>` 是 1 秒迷你回合容器，内部实际跑多次标准自回归 `forward()`（见图下方显微镜放大）**：`<unit>` 与 `</unit>` 均由代码硬拼而非模型吐出；以 `U₂` 为例，线上推理依次执行 **1 次 Prefill**（并行吃 `<unit>+V₂+A₂` 75 个向量，采出 `<|speak|>`）→ **多次单步 Decode**（像普通 LLM 一样每吐出 1 个词就**把该词喂回输入写进 KV Cache**，直到 `<|chunk_eos|>` 停采）→ **1 次 Finalize 合盖**（Unified 路径在音频发出后异步把 `<|chunk_eos|>` 与 `</unit>` 补进 KV，省 30–50 ms）。只有在离线训练 Teacher Forcing 时才整条并行前向。
2. **为什么 $V_k, A_k$ 后面配的是 $O_k$，而不是 $O_{k-1}$？**
   - **物理墙钟上**：在 `2.0–3.0 s` 录制 $V_3, A_3$ 的同时，扬声器确实正在播放上一秒 $U_2$ 算出来的声音（`"Look, this..."`），$O_3$ 此时还没产出；
   - **KV 因果序列里**：等到 `t = 3.0 s` 触发 $U_3$ 时，上一秒的 $O_2$（`"Look, this is"`）早已和 `</unit>` 一起写死在前面 $g_2$ 的 KV Cache 里；$U_3$ 先把新录好的 $V_3, A_3$ 做 Prefill，再**当场 Decode 长出新的 $O_3$（`"Mini CPM Omni."`）** 留在 KV 里形成 $g_3$。
3. **上一秒的输出到底进没进这一秒的输入？（与 Moshi 的一大架构分水岭）**
   - **上一秒的文字与决策（`[silent]` / `Look, this is`）**：✅ **100% 留在 Qwen3-8B 的同一份 KV Cache 里**，所以 $U_3$ 看着前文就能顺着说出 `"Mini CPM Omni."`（新喂入的外部传感器输入只需给本秒的 $V_3 + A_3$）；
   - **上一秒的 25 Hz 语音码与波形**：❌ **不回流给 Qwen3-8B**！区别于第 01 篇 Moshi 把上一帧助手 8 路音频码喂回 7B 主干，4.5 的 Qwen3 只记文字和状态，跨秒声音连贯性全权由上方独立的 Speech Decoder 用自己的 `tts_past_key_values` 维持。
4. **物理采集等待的由来**：假设用户在 `2.28 s` 突然插话，这句声音要随 $A_3$ 一直等到 `3.0 s` 满片才送进 $U_3$ 的 Prefill（等待 `720 ms`，均匀相位下均值 `500 ms`）。

**语音怎么从文本变成声音的？** 当本片决定 `<|speak|>` 时，MiniCPM-o 4.5 并不把纯文字直接丢给外部黑盒 TTS，而是取出 LLM 生成每个文本 token 时的 **隐藏态 $h \in \mathbb{R}^{4096}$**，过一个 10.5M MLP（`4096→768→768`）并做 **L2 归一化**，与 TTS 文本 Embedding 相加再拼上 `audio_bos (151687)`，送给一个 **20 层 Llama Speech Token Decoder（305.6M，单码本 6,562 类，25 token/s = 40 ms/code）**，最后经 **CosyVoice2 系流式声码器（`CausalMaskedDiffWithXvec` + HiFT）** 还原为 24 kHz 单声道 PCM。

> **直觉解惑：单码本 6,561 个编码就够覆盖全人类语音了吗？跟 Moshi 的 8 码本差在哪？**  
> 1. **`6,561` 正好等于 $3^8$（FSQ 有限标量量化）**：CosyVoice 2 体系的语音 tokenizer 把编码特征压到 8 维、每维离散取 3 个刻度，组合出 $3^8 = 6,561$ 个高利用率格点（加上 `6561` 作 EOS 共 6,562 类）。  
> 2. **40 ms 不是一个“词”，而是一块“微音素碎片”**：人说一个汉字平均要 180–250 ms（占连续 4–6 个语音码）；在 40 ms 瞬间里人类口腔状态极其有限，6,561 种微音素 + 声调/轻重音切片足以覆盖全语言发音节奏。  
> 3. **为什么不像 Moshi 那样需要 8 个码本？** Moshi（Mimi）必须把“说什么”和“谁的嗓音/音质细节”全塞进 8 本码本里；而 4.5 把两者彻底解耦——**6,561 单码本只当“40 ms 逐格音标乐谱”**，至于**音色、呼吸和泛音质感**，全权交给后级 Flow Matching 声码器拿着参考音频（192 维 speaker embedding）现场“画皮”渲染出来！因此 Speech Decoder 每 40 ms 只需预测 **1 个整数**，完全省去了 Depth Transformer 的 8 步串行开销。

---

### 第三步：为什么片长选 1.0 秒，而不是 0.2 秒或 0.1 秒？（Omni-Flow Table 1 消融）

读到这里你一定会问：**既然 1 秒会让插话平均多等 500 ms，为什么不直接把 `<unit>` 缩到 200 ms 或 100 ms？**

OpenBMB 团队在 [论文 Table 1](https://arxiv.org/html/2604.27393v1#S3.SS3) 里实测了片长、显式/隐式边界，以及两种输出控制策略——**LS**（先显式预测 `<|listen|>`/`<|speak|>` 再吐词）vs **LT**（直接把 `<|listen|>` 和普通词放一起猜）：

| 片长 | 边界形式 | 控制策略 | AdvBench ↑ | AlpacaEval ↑ | IFEval ↑ | SDQA ↑ | MMLU ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 s** | **Explicit (`<unit>`)** | **LS** | **0.98** | 3.56 | **0.29** | **0.36** | **0.65** |
| 1.0 s | Explicit (`<unit>`) | LT | 0.92 | **3.60** | 0.24 | 0.35 | 0.56 |
| 1.0 s | Implicit | LT | 0.96 | 3.31 | 0.22 | 0.28 | 0.45 |
| 0.2 s | Explicit (`<unit>`) | LS | 0.81 | 1.22 | 0.10 | 0.09 | 0.45 |
| 0.1 s | Explicit (`<unit>`) | LS | 0.67 | 2.40 | 0.10 | 0.13 | 0.32 |

结论非常残酷也很诚实：
1. **硬缩片长会导致通用智力崩塌**：把单骨干多模态 1D 序列硬切成 0.2 s / 0.1 s 碎片后，MMLU 从 **0.65** 暴跌到 **0.45 / 0.32**，AlpacaEval 从 **3.56** 跌至 **1.22 / 2.40**；
2. **显式边界 + 先判 LS 明显更稳**：同为 1.0 s 时，显式 `<unit>` + LS 在 5 项里赢了 4 项（*实证边界*：表 1 未公布 500 ms 档位及完整三因素交叉消融）。

<details>
<summary><b>展开查看：MiniCPM-o 4.5 精确 9.34B 组件规格表（核验自论文附录 A Table 13 与官方 config.json / flow.yaml）</b></summary>

| 组件 | 参数量 | 精确架构配置 |
| :--- | ---: | :--- |
| **SigLIP ViT / SigLip2** | 417.8M | 27 层，宽 1152，16 头，FFN 4304，GELU-tanh，patch `14×14`（官方 README 称 SigLip2，论文表与 checkpoint 配置为 `siglip_vision_model`） |
| **2D Perceiver Resampler** | 88.9M | 64 个可学习 query，宽 4096，32 头，加 2D 位置编码与 patch padding mask，16× 压成 `[N, 64, 4096]` |
| **Whisper Medium 编码器** | 307.2M | 24 层，宽 1024，16 头，FFN 4096，80-bin Mel，GELU；块内双向 + 历史音频 KV |
| **Audio Projector + 池化** | 21.0M | ReLU MLP `1024→4096→4096` + `AvgPool1d(kernel_size=5, stride=5)`（50 Hz → **10 tok/s**） |
| **Qwen3-8B 主干** | 8,189.2M | 36 层，宽 4096，32 Q / 8 KV 头（head dim 128），FFN 12288，SiLU，RMSNorm $\varepsilon=10^{-6}$，RoPE $\theta=10^6$，context 40,960，vocab 151,748，输入输出权重不共享 |
| **Backbone→Decoder Proj** | 10.5M | ReLU MLP `4096→768→768` + L2 normalize |
| **Llama Speech Decoder** | 305.6M | 文本嵌入 116.8M（vocab 152,064）+ 20 层 Transformer 188.8M（宽 768，12 Q / 12 KV 头，FFN 3072，context 4096），单码本 **6,562 类**（`0–6560` 声学 + `6561` EOS），**25 token/s** |
| **流式波形解码器** | 独立资产 | `init_tts(streaming=True)` 加载 `stepaudio2.Token2wav`（`assets/token2wav/flow.yaml`：CosyVoice2 系 `CausalMaskedDiffWithXvec`，vocab 6561，192 维 speaker emb，80-bin Mel，`pre_lookahead_len=3`）；`streaming=False` 加载 `CosyVoice2-0.5B` |
| **总可学习参数量** | **9.34B** | BF16，官方简称 9B |

出处：[论文附录 A Table 13](https://arxiv.org/html/2604.27393v1#A1) · [`config.json`](https://huggingface.co/openbmb/MiniCPM-o-4_5/blob/main/config.json) · [`flow.yaml`](https://huggingface.co/openbmb/MiniCPM-o-4_5/blob/main/assets/token2wav/flow.yaml) · [`modeling_minicpmo.py#L239-L265`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L239-L265)。

</details>

---

## 3. 两大核心机制：TAIL 防漂移配速 & LWS 听-写-说三通道（先看总图，再拆机制）

理解了 1 秒 `<unit>` 骨架之后，还有两个最精妙的设计决定了它好不好用：**① 怎么防止大模型一秒吐出 15 个词、导致播音队列越积越久（图 A）？② 同样是 1 秒一片，LWS 怎么做到“听时记笔记，嘴上正念摘要、手里同步写代码”（图 C）？** 先看下面这张总图：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/02_lws_triplex_and_tail_runtime.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/02_lws_triplex_and_tail_runtime.light.png">
    <img alt="TAIL Pacing, MiniCPM-o 4.5 Runtime Truths, and LWS Triplex 3-Thread Pipeline" src="../../assets/deep_dives/02_lws_triplex_and_tail_runtime.light.png" width="100%">
  </picture>
</p>

### 3.1 TAIL（Time-Aligned Interleaving）：怎么防止播音越来越滞后？（图 A）

做流式语音大模型有一个极容易踩的暗坑：**大模型出字速度（200 tok/s）远快于人类说话语速（~4 词/s）**。如果不限制每 1 秒切片里的文字量，第 1 秒模型一口气生成 3 秒才能念完的话，第 2 秒又生成 3 秒的话……聊满 10 秒后，扬声器就会滞后现实整整 20 秒！

**TAIL**（[论文 §3.4](https://arxiv.org/html/2604.27393v1#S3.SS4)）的解法很干净：**按累计真实发声进度来配速，让第 $k$ 片念完时总播放时长紧贴 $k\Delta$**。把整条链路拆成三步走一遍，所有“时间戳、前瞻、25 vs 28 码、跨秒词”都会彻底透明：

#### ① 时间戳怎么来？训练分桶 vs 推理自控
- **训练期（离线造数据）**：手里已有完整录音与文字稿，先用强制对齐工具（*注：论文未公开具体对齐器名称*）量出每个词的起止时刻，同时把录音编成 **25 Hz 语音码（每码 40 ms，1 秒 = 25 码）**。凡是**起始发声时刻**落在 $[(k-1)\Delta, k\Delta)$ 内的词及其对齐语音码，就装进第 $k$ 片；
- **推理期（不再需要时间戳）**：Qwen3-8B 已通过海量分桶数据学会了语速感，实时说话每片通常吐 **3–4 个文本 token** 就主动吐 `<|chunk_eos|>` 刹车（代码只设上限 20 步 / Unified 版 `len(decoded_text) >= 28` 字符作防失控保护）。

#### ② 第一级前瞻（文字微领跑语音）：跨片 KV 提词器与「采样坍缩」原理
在造数据时，片尾的少量文字会提前进入当前片上下文，而其对应语音留到下一片再念（即给 Speech Decoder 留出**局部右文 / 文字前瞻**；*注：论文未公布具体提前塞了几个文字 token*）。拿一句话 **“今天天气真不错，我们去公园散步吧”** 走一遍 Speech Decoder 内部**跨片不断开的 `tts_past_key_values`**，一眼就能看懂训练与推理如何完全因果自洽：

```text
[片 1 喂入]  今 天 天 气 真 不 错 <audio_bos>        ← Qwen 本片自己多吐 1 个前瞻字"错"
[片 1 吐出]  s₁ s₂ … s₂₅                           ← 严格 25 码 (1.0 s)：自然语速念完"今天天气真不"
                                                      （因已看到"错"，把"不"精准变调读二声 bú！）
[片 2 续写]  ， 我 们 去 公 园 <audio_bos>           ← 紧接在 s₂₅ 后写入同一 KV，不重复吐"错"
[片 2 吐出]  s₂₆ s₂₇ … s₅₀                         ← 往回看 KV：字已到"错"、音止于"不"，s₂₆ 无缝从"错"开口！

[片 3 续写]  散 步 吧 <text_eos> <audio_bos>
[片 3 吐出]  s₅₁ … sₖ <audio_eos=6561>             ← 轮末放开限制，念完"吧"后自己吐 6561 结束
```

> **深度思考：如果端到端训练，Qwen 在「不」位置的隐藏态 $h_{\text{不}}$ 不就已经知道后面大概率是「错」了吗，为什么还要多吐文字前瞻？**  
> 在 `"今天天气真不→错"` 这种 99.9% 确定的位置上确实如此；但在真实开放对话里，仍有三个绕不开的硬原因：  
> 1. **概率论本质（采样前叠加态 → 采样后坍缩态）**：遇到多分支处（例如 `"这个方案我觉得不..."` 后面 40% `"行"` 四声 `bù`、40% `"错"` 二声 `bú`、20% `"一定"`），在 Qwen 真正完成采样（`temp=0.7`）之前，$h_{\text{不}}$ 里装的是**未坍缩的概率叠加态**！若让 Speech Decoder 凭叠加态蒙着念了二声 `bú`，1 秒后 Qwen 采样掷出 `"行"`，音调和字就直接打架。先吐出下一个词，就是**先把随机分支坍缩成唯一确定文本再配音**（与 Moshi 必须先采出 `W[s]` 再喂 Depth 同理）；  
> 2. **架构瓶颈与阶段冻结**：$h_{\text{LLM}}$（4096 维）要被压扁进 768 维并 L2 归一化，交给仅 188M 的小语音头（且 Stage 1 冻结 Qwen、LWS 冻结 Speech Decoder），直接给采样后的精确 token Embedding 更准更省力；  
> 3. **多字 BPE Token 跨秒现实**：Qwen3 词表里像 `"不错"` 常是单个完整 BPE token，若从 `0.85 s` 念到 `1.25 s`，按起始时刻进片 1 后，后半截发音物理上本就必然跨进片 2。

#### ③ 第二级前瞻（25 码硬节奏、跨秒词缝合与 `3 + 25 = 28` 声码器滑窗）
核验源码 [`modeling_minicpmo.py#L3205-L3251`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3205-L3251) / [`#L4681-L4709`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L4681-L4709)：
- **中间续说片硬卡 `25` 码（`1.00 s`），首片与轮末不硬卡**：外层每 1 秒才推一次 `<unit>`，中间片若产出短于 1 秒会断流、长于 1 秒会积压，因此普通续说片写死 `min_new_tokens = max_new_token = 26`（屏蔽 `6561` EOS，切片丢掉最后一步 → **精准产出 25 个新码**）；而**首片**和**轮末片（`end_of_turn`）**将 `min_new_tokens` 降为 **`0`**，允许首片短窗（`≥ 8` codes = 320 ms）抢先起播、轮末吐完余音后主动出 `6561` 收尾。
- **如果最后一个词正好横跨 `1.00 s` 怎么办？** 若是**中间片**末尾跨秒，直接按第 25 码切开，靠跨片不断 `tts_past_key_values` 接续后半音素 + 下述声码器 120 ms 右文平滑渲染，耳朵听不出丝毫断痕；若是**整轮末尾**跨秒，轮末分支放开 `min=0` 念完最后几个码出 `6561`，再调 `last_chunk=True` 把尾巴全部排空。
- **搞清 `25`、`3`、`28` 三个数的精确账（那 3 个前瞻码是复用还是重算？）**：

$$
\underbrace{3\text{ 个（上片留在 buffer 的）}}_{\text{上次只当右文没播}} + \underbrace{25\text{ 个（本片 Speech Decoder 新产的）}}_{\text{恰好 } 1.00\text{ 秒新声音}} = \underbrace{28\text{ 个（送进声码器的总窗口）}}_{\text{播前 } 25\text{ 个，留后 } 3\text{ 个给下片}}
$$

```text
【片 1】Speech Decoder 产出 25 个新码 [1 .. 25]
  送进 Token2Wav 窗口：[ 1 .. 22 | 23, 24, 25 ]   (开局空 buffer 且 force_flush=True)
  本次正式播出波形：   [ 1 .. 22 ]（880 ms）
  末尾 3 码 [23..25]：本轮仅作右文垫片（不播），3 个离散 ID 原样留在 token2wav_buffer！

【片 2】Speech Decoder 产出 25 个新码 [26 .. 50]（绝不重算 23..25！）
  拼成 28 码窗口：     [ 23, 24, 25, 26 .. 47 | 48, 49, 50 ]
  本次正式播出波形：   [ 23 .. 47 ]（正好 25 码 = 1.00 s，23..25 此时有了 26..28 托底才出声）
  末尾 3 码 [48..50]：再原样留在 buffer 给片 3（轮末 last_chunk=True 全部排空）
```

也就是说：**这 3 个离散语音码 ID 直接复用不重算，但它们对应的连续波形是在第二次进声码器时才正式生成播出**（这也解释了第 4 节 Force Listen 打断时为什么要拿静音码 `[4218, 4218, 4218]` 覆盖 `token2wav_buffer`——正是为了洗掉残留的 3 个旧前瞻码）。

#### ④ 打通第 01 篇：TAIL 两级前瞻与 Moshi `delay` 的本质相通
两派底层遵循同一条语音铁律——**让更偏语义的上游流微微领跑，给更偏声学/波形的下游流留出前瞻窗口**：

| 机制 | 谁领跑谁 | 领跑量 | 实现方式 |
| :--- | :--- | :--- | :--- |
| **Moshi 线上推理**（`acoustic delay = 1`） | 文字 + 语义码 → 7 声学码 | 精确 **1 帧（80 ms）** | 固定网格硬编码右移 1 列 |
| **Moshi Stage 2 / 离线 TTS**（`text delay`） | 文字 → 全部音频码 | **0.6 s / 2.0 s** | 固定网格硬编码整行提前 |
| **4.5 第一级（TAIL 文字前瞻）** | LLM 文字 → 25 Hz 语音码 | 约 **1–2 个字** | 训练分桶 + 跨片连续 `tts_past_key_values` 隐式学会 |
| **4.5 第二级（声码器前瞻）** | 25 Hz 语音码 → 24 kHz 波形 | 精确 **3 码（120 ms）** | `token2wav_buffer` 硬编码留 3 码（`pre_lookahead_len=3`） |

**TAIL 付出的语音质量代价（[SeedTTS Test 表 10](https://arxiv.org/html/2604.27393v1#S6.SS6)）**：

| 音文交织方式 | 中文 CER ↓ | 中文 SIM-o ↑ | 英文 WER ↓ | 英文 SIM-o ↑ |
| :--- | :---: | :---: | :---: | :---: |
| No interleave（整句生成再合成） | 1.44 | 74.1 | 2.70 | 64.9 |
| Fixed text（固定字数交织） | **0.86** | **74.5** | **2.38** | 64.9 |
| **Dynamic text / TAIL** | 1.04 | 74.1 | 3.93（+1.55 pt） | **65.1** |

相比固定字数交织，动态 TAIL 的主要代价是英文 WER 高出 **1.55 个百分点**（中文 CER 仅升 0.18），换取了长对话不发生播音积压漂移。*机理上看*：① TAIL 按 1 秒动态分桶导致每片词数剧烈波动（快说塞 7–8 词、停顿只塞 0–1 词），在中间片硬卡 25 码下更容易出现漏读/拖音；② 离线强制对齐器在连读处的 50–150 ms 误差会造成边界错分；③ 英文单词音节长短悬殊、常被 BPE 拆成子词跨秒切断，且 WER 只要错一个子词即整词判错，因此受伤远重于一字一音节的中文 CER（*注：论文表 10 未公开漏/插/替细分错误统计*）。

---

### 3.2 LWS（Listen-Write-Speak）：三通道如何做到「边听边写、边说边写」？（图 C）

看懂 TAIL 之后，**LWS（[arXiv:2606.07547](https://arxiv.org/abs/2606.07547)）** 的灵光一现就完全水到渠成了：

既然模型每秒只花极少量算力吐 3–4 个口述词、剩下大半秒都在等后台 TTS 慢慢念完，而且纯语音天生不适合念一长串公式、长数字和 Python 代码——**不如在同一个 1 秒 `<unit>` 和同一份因果 KV Cache 里，把“说”和“写”拆成两条通道**！

LWS 只定义了两种极其清爽的 1 秒 Unit 协议（[论文 §3.2](https://arxiv.org/html/2606.07547v2#S3.SS2)）：

```text
Listening Unit（用户正在说，不发声）：
  <unit> a₁…a₁₀ <|lc|>  听时笔记 / 题意拆解 (ls_cogn)  <|/lc|> </unit>

Speaking Unit（模型开口答，边说边写）：
  <unit> a₁…a₁₀ <|spk|> 简短口语摘要 <|eos|> <|rc|> 完整代码 / 公式 / 表格 (reply_cogn) <|/rc|> </unit>
```

这里有**两个绝妙的因果与并发设计**：
1. **单 KV 共享上下文，写说互相赋能**：在同一片 Speaking Unit 里，**口述段排在书面段前面**——因此本片的 `reply_cogn` 能直接看见刚刚脱口而出的口语摘要，而下一秒的口述又能读到前面写下的精确推导与长数字！论文额外做了一组消融：若把 `ls_cogn` 和 `reply_cogn` 合并成同一种写作标签重新训练，在 318 条测试上 turn-taking TOR 仅 **0.67**、打断分仅 **2.03**，说明显式区分“听时写”和“说时写”至关重要。
2. **三线程把「口述 TTS」与「LLM 写代码」重叠并行（[`async_model.py#L706-L1045`](https://github.com/zly-idleness/lws_demo/blob/76777638b28a6037199f89c4863d7dde956d3af5/triplex_runtime/async_model.py#L706-L1045)）**：
   - **线程 1（Prefill 线程）**：持续跑 Whisper 产出 10 个音频嵌入，塞入 `audio_embed_queue`（容量 **5**）；
   - **线程 2（LLM Worker）**：消费音频并吐出简短口述（约占书面长度的 30–40%）；**只要一碰到 `<|chunk_eos|>`，立刻把本片口述的 hidden 推入 `llm_to_tts_queue`（容量 50）**，毫不停顿地紧接着解码后面的 `reply_think`（源码强制前 **8** 个写作 token 屏蔽结束符、上限 **200** token 强制封口，整循环安全上限 2,000，写作 hidden **绝不送 TTS**）；
   - **线程 3（TTS Worker）**：就在 LLM 埋头狂写 100 多个代码 token 的同时，后台 TTS 线程并行跑 20 层语音解码 + Token2Wav，把 24 kHz 语音推入 `output_queue`（容量 **50**）！
   - *工程注记*：`worker.py` WebSocket 处理器每个 `audio_chunk` 仍会等当片 `prefill → streaming_generate` 返回一个汇总包（含 `ls_think_text`、`reply_think_text`、`speak_text`、`audio_data`）；前端默认隐藏听时笔记（传 `show_ls_think=1` 可见），且三个有界队列满载时存在超时丢包分支。

---

## 4. 跟着 1 秒音视频，走完 4.5 运行时循环与源码里的打断真相

回到 MiniCPM-o 4.5 的真实线上服务代码（独立类 [`modeling_minicpmo.py#L2561-L3251`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L2561-L3251) 与自托管 Unified 路径 [`modeling_minicpmo_unified.py#L3935-L5347`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo_unified.py#L3935-L5347)），每一秒严格走完图 B 里的四步：

1. **`duplex_prepare()`**：清空会话状态与解码器 KV，初始化 Mel 处理器，按序 prefill 系统前缀 + 可选参考音频 embedding + 系统后缀，并**登记受滑窗保护的前缀区间**（防止长对话把系统提示冲掉）；
2. **`duplex_prefill()`**：依次往 KV 喂 `<unit>` → `<image>…</image>`（及多切片 `<slice>`）→ 本秒 10 个 Whisper 嵌入，把最末视听位置的 logits 暂存进 `pending_logits`；
3. **`duplex_generate()`**：消费 `pending_logits` 进行采样（默认 `temp=0.7, top_k=20, top_p=0.8`，重复惩罚 `1.05` / 窗口 512，上限 20 步），收集非首位的 hidden 送入语音解码器生成 25 个语音码并转 PCM；
4. **`duplex_finalize()`（延迟收尾优化）**：Unified 路径先把合成好的音频包立刻发给浏览器，**异步地**把片尾终止符与 `</unit>` 合并成一次 forward 补写进 KV（[官方架构文档](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/docs-app/content/docs/en/architecture/duplex.md#L145-L176) 称可省 **~30 ms** LISTEN / **~50 ms** SPEAK 墙钟延迟），下一次 `duplex_prefill()` 靠 `asyncio.Event` 屏障确保 finalize 写完才操作同一 KV。

### 拆源码才能看到的 3 个关键工程真相

1. **主动提醒的 `listen_prob_scale` 参数名有误导（[`utils.py#L2181-L2196`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/utils.py#L2181-L2196)）**：
   - 主动提醒没有独立外部调度器，就是每 1 秒靠模型自己从 `<|listen|>` 切到 `<|speak|>`；但调节开口灵敏度的 `listen_prob_scale` 在代码里**直接乘在 `listen` 的原始 logit 上，而不是 softmax 概率上**——当 logit 为负数时，调大系数反而压低了 listen 分数！需要硬保底时应使用 `listen_top_k`。
2. **未完成话轮的「续说保护」（[`modeling_minicpmo.py#L3085-L3136`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3085-L3136)）**：
   - 当模型还没吐完一整轮话（`not current_turn_ended`）时，如果在非强制聆听分支里采样到了 `<|listen|>`（`151705`），代码会在判定 `is_listen` 之前**立刻把它原地替换成 `<|tts_bos|>`（`151703`）继续说下去**！
   - 换句话说：**在这个 Python 实现里，单靠模型自己采出 listen 既不会清服务端缓存，也不会让浏览器立刻停播**（浏览器收到正常 `listen` 甚至会调用 `endTurn()` 把剩余音频播完）。
3. **显式 Force Listen 强制打断的「局部重置」与竞态隐患（[`modeling_minicpmo_unified.py#L5040-L5056`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo_unified.py#L5040-L5056) · [`realtime-session.js#L247-L285`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/static/duplex/lib/realtime-session.js#L247-L285)）**：
   - 用户在前端点下 Force Listen 时，浏览器会立刻 `AudioPlayer.stopAll()` 断连既有 `AudioBufferSourceNode`、清空 `_pendingChunks`，并在下一个 `input.append` 带上 `force_listen_override=True`；
   - 服务端收到后，若仍在说话会往 LLM KV 补注 `<|turn_eos|>`、恢复 flow/HiFT 基线并用 `[4218, 4218, 4218]` 覆盖 `token2wav_buffer` 丢弃未合成语音码——但源码实测该分支**并没有清空 `tts_past_key_values`、`tts_text_start_pos` 或回滚 LLM KV**（尽管日志打印着 “reset TTS caches”）；同时前端 `_handleSpeak()` **缺少取消代际号**，若刚点下强制静音、在途的旧音频包稍后抵达，仍可能重新触发播放。

<details>
<summary><b>展开查看：MiniCPM-o 4.5 全量控制符 ID 与 LWS 论文↔源码词表勘误表</b></summary>

#### 1. MiniCPM-o 4.5 核心新增词表（[`MiniCPMO45/added_tokens.json`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/added_tokens.json)）

| 分组 | 精确 Token 与 ID |
| :--- | :--- |
| **Duplex 核心** | `<unit>` `151683`，`</unit>` `151684`，`<\|listen\|>` `151705`，`<\|speak\|>` `151706`，`<\|interrupt\|>` `151707` |
| **片与轮边界** | `<\|turn_bos\|>` `151716`，`<\|turn_eos\|>` `151717`，`<\|chunk_eos\|>` `151718`，`<\|chunk_bos\|>` `151719`，`<\|chunk_tts_bos\|>` `151720`，`<\|chunk_tts_eos\|>` `151721`，`<\|tts_pad\|>` `151722` |
| **音频与 TTS 条件** | `<\|audio_start\|>` `151697`，`<\|audio\|>` `151698`，`<\|audio_end\|>` `151699`，`<\|spk_bos\|>` `151700`，`<\|spk\|>` `151701`，`<\|spk_eos\|>` `151702`，`<\|tts_bos\|>` `151703`，`<\|tts_eos\|>` `151704`，`<\|vad_start/end\|>` `151708–151709` |
| **声音属性** | `<\|emotion_start/end\|>` `151710–151711`，`<\|speed_start/end\|>` `151712–151713`，`<\|pitch_start/end\|>` `151714–151715`，`<\|timbre_7\|>`…`<\|timbre_31\|>` `151723–151747` |
| **图像与附加结构** | `<image>`/`</image>` `151669–151670`，`<slice>`/`</slice>` `151679–151680`，`<ref>`/`<box>`/`<quad>`/`<point>`/`<image_id>` `151671–151682`，`<answer>`/`<focus>`/`<line>`/`<perception>` `151685–151692`（注：TTS 内部 `audio_bos=151687`、`text_eos=151692` 数值恰好与主词表 `<focus>`、`</perception>` 重合，按所处词表空间区分） |
| **基础对话与工具保留** | `<\|im_start\|>`/`<\|im_end\|>` `151644–151645`，`<tool_call>`/`</tool_call>` `151657–151658`，`<tool_response>`/`</tool_response>` `151665–151666`，`<think>`/`</think>` `151667–151668` |

#### 2. LWS 论文符号 ↔ 公开 Demo 真实运行时 Token 勘误（[`async_model.py#L510-L544`](https://github.com/zly-idleness/lws_demo/blob/76777638b28a6037199f89c4863d7dde956d3af5/triplex_runtime/async_model.py#L510-L544)）

| 论文记号 | 公开运行时 Token | 精确 ID | 极易踩坑的源码注记 |
| :--- | :--- | ---: | :--- |
| `<unit>` / `</unit>` | `<unit>` / `</unit>` | `151683` / `151684` | 与 4.5 一致 |
| `<\|lc\|>` / `<\|/lc\|>` | `<\|ls_think_bos\|>` / `<\|ls_think_eos\|>` | **`151724` / `151725`** | 覆盖复用了 4.5 词表的 `timbre_8`、`timbre_9` 槽位 |
| `<\|rc\|>` / `<\|/rc\|>` | `<\|reply_think_bos\|>` / `<\|reply_think_eos\|>` | **`151726` / `151727`** | 覆盖复用了 4.5 词表的 `timbre_10`、`timbre_11` 槽位 |
| `<\|spk\|>` | **`<\|speak\|>`** | **`151706`** | 词表里虽有字面量 `<\|spk\|>` (`151701`)，但 Triplex 口述开关实际使用 **`151706`**！ |
| `<\|eos\|>`（口述片尾） | **`<\|chunk_eos\|>`** | **`151718`** | 区别于 `<\|turn_eos\|>` (`151717`)、`<\|tts_eos\|>` (`151704`) 和声学码本 EOS (`6561`) |

</details>

---

## 5. 怎么训出来的？（先看全貌图，再拆 4.5 四阶段与 LWS 两阶段）

两代模型的训练路线都非常有代表性：**MiniCPM-o 4.5 演示了如何从成熟视觉大模型（MiniCPM-V 4.5）一步步长成音视频全双工模型；LWS 则演示了如何冻结全部语音模块，只花极小算力微调主 LLM 就解锁「边听边写、边说边写」**。先看全貌图：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/02_minicpmo_lws_training.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/02_minicpmo_lws_training.light.png">
    <img alt="MiniCPM-o 4.5 4-Stage Training Pipeline and LWS 2-Stage Causal Annotation and SFT" src="../../assets/deep_dives/02_minicpmo_lws_training.light.png" width="100%">
  </picture>
</p>

### 5.1 MiniCPM-o 4.5 四阶段课程与 GRPO 平滑长度奖励（图 A）

1. **Stage 1 · Speech Pretraining（接口冷启动对齐）**：从 **MiniCPM-V 4.5** 与预训练 **Whisper Medium** 起步，**冻结已有视觉和语音编码骨干**，仅训练新接的 `Audio Projector (21M)`、`LLM→Speech Projector (10.5M)` 和 `Llama Speech Decoder (305.6M)`，防止随机初始化梯度冲毁原有的视觉与文本智商；
2. **Stage 2 · Joint Pretraining（全量 9.34B 混训）**：解冻全部可学习参数，采用**按 data-parallel rank 分配模态组合**的策略（保证每一步训练的视觉 / 语音 / Omni 配比绝对稳定），统一做 Next-Token Prediction，同时学会常规轮次、1 秒全双工与主动交互；
   - *数据清洗关键动作*：海量网页视听视频先滤掉纯独白和弱视听关联片段，并做 **OCR 去除硬字幕**、**talking-head 检测**与 **ASR 筛选**（防止模型偷懒看字幕不看画面）；叠加人工构造的持续场景描述、主动提醒、数百万小时处理语音、配音员重录对话与 MiniCPM 4.1 文本指令。
3. **Stage 3 · Joint SFT（动态视觉 + TAIL 精调）**：先大规模指令适配，再人标高质量精调；为了适配不同带宽设备，训练时最大帧分辨率在 **`0.2–0.4 MP`** 随机采样、帧率在 **`1–5 FPS`** 均匀采样，并用 TAIL 按词发声起点分桶构造音文对齐监督；
4. **Stage 4 · RL（GRPO + 平滑长度奖励 + RLAIF-V）**：用规则 + Judge 做 GRPO，并引入**平滑长度奖励**——**前 480 步先关闭长度奖励**（让模型先学对），开启后对正确答复按同 prompt 长度分布平滑激励精简、**对错误答案只给非正长度奖励**（防止模型为了拿短奖励而乱猜）；配合通用 RM 与 RLAIF-V 降低视觉幻觉。
   - *模式边界澄清*：4.5 词表继承了 Qwen3 的 `<think>` / `</think>`（`151667–151668`），下表 Thinking / Instruct 模式对应其**常规按轮次（Turn-based）通用问答能力**；在 **1 秒全双工实时直播路径**里模型不走长 `<think>`（否则会阻塞发声）——这正是同团队后续推出 LWS、在 1 秒 `<unit>` 里另造 `<|ls_think_bos|>` / `<|reply_think_bos|>` 的原因。

看 [论文 Table 9](https://arxiv.org/html/2604.27393v1#S6.SS6) 的消融结果，这套长度奖励完美避开了 Kimi K1.5 风格“砍太狠掉分”的问题：

| 长度奖励策略 | 平均分（Thinking / Instruct）↑ | 平均输出缩短（Thinking / Instruct） |
| :--- | :---: | :---: |
| 无长度奖励 | 73.5 / 70.9 | — / — |
| Kimi K1.5-Style | 73.0 / 70.1（掉分） | 50.7% / 20.2% |
| **4.5 平滑长度奖励** | **74.3 / 70.9（不跌反升）** | **35.3% / 20.5%** |

*实证边界*：4.5 论文与仓库**未公开**各数据域的精确混合比例、主动提醒负样本配方、文本与声学 Loss 的标量配权及逐位置 label mask。

---

### 5.2 LWS 两阶段前缀因果构造与 4,000 步单骨干微调（图 B）

给模型训「听时思考」有一个致命陷阱：**不能让教师模型把整道题看完之后，反过来给第 1 秒写“未卜先知”的笔记！** LWS（[论文 §4–5](https://arxiv.org/html/2606.07547v2#S4)）的构造非常讲究：

1. **Step 1 · 前缀因果文本标注（Qwen3-235B）**：从文本 QA 出发，按平均语速（**中文 7 字/s、英文 3.5 词/s**）把问题切成每秒前缀；让教师按已揭示前缀逐秒写流式推理 `ls_cogn`（`t₀ = min(2, T)` 秒后进入实质推理，早段可做复述，目标约 `40 ± 10` 字符/s），并把原完整答案压出 **30–40% 字数** 的口语摘要 `speak`，原结构化答案直接保留作 `reply_cogn`（`temp=0.3`，Pydantic Schema 强过滤）；
2. **Step 2 · CTC 对齐真实音频时间轴**：用 **CTC 字符级时间戳**把文本严格贴回语音波形，在多轮全局轴插入随机静音并构造插话增广；按助手是否实际发声划分 Speaking Unit 与 Listening Unit（细分 `early / effective / post`），最终开源中英双语 **500K** 数据集 [`CowboyZ/lws-dataset-500k`](https://www.modelscope.cn/datasets/CowboyZ/lws-dataset-500k)；
3. **Step 3 · 冻结语音侧，仅训主 LLM（极低训练门槛）**：**完全冻结** Whisper、Audio Projector、LLM→TTS 投影与 Speech Decoder，仅对 Qwen3-8B 做标准 masked next-token 交叉熵（$\mathcal{L} = -\sum_i m_i \log p_\theta(y_i \mid x_{<i}) / \sum_i m_i$，*注：具体各通道标量权重与逐位掩码 $m_i$ 未公开*），同时监督 `ls_cogn`、`speak`、`reply_cogn` 三个文本段：
   - **算力与超参**：32×A100，BF16，gradient checkpointing，最长 4,096 tokens，梯度累积 2 步，仅训 **`4,000` 步**（LR `5e-6 → 1e-6` cosine restart，前 200 步从 `1e-8` 线性 warmup）；
   - **收敛与实测消融**：三通道最终 Loss 非常均衡（`1.16 / 0.93 / 0.84`，变异系数 `< 8%`）。在**重新训练**的消融对比中（[LWS Tables 2–4](https://arxiv.org/html/2606.07547v2#S5.SS2)），LWS 相对纯口语模型在 Spoken-MQA 上总分从 **42.62 跃升至 52.31**，其中**长数字题暴涨 3.6 倍（10.98 → 39.31）**！

| 训练变体（格内为 `U / R / O / Avg`） | 中文 Basic | 中文 Pro | 英文 Basic | 英文 Pro |
| :--- | :---: | :---: | :---: | :---: |
| **LWS 完整三通道** | 79.3 / 72.4 / 96.1 / **82.6** | 92.5 / 85.9 / 75.5 / **84.6** | 83.3 / 69.6 / 92.7 / **81.9** | 74.6 / 89.0 / 70.3 / **78.0** |
| w/o 听时写（去掉 `ls_cogn`） | 65.9 / 72.5 / 95.3 / 77.9 | 86.0 / 84.4 / 74.6 / 81.7 | 76.6 / 72.2 / 92.4 / 80.4 | 75.4 / 84.6 / 66.8 / 75.6 |
| w/o 说时写（去掉 `reply_cogn`） | 73.4 / 75.9 / 71.9 / 73.7 | 93.9 / 84.4 / 63.6 / 80.6 | 74.8 / 72.2 / 66.3 / 71.1 | 73.0 / 81.3 / 52.2 / 68.8 |

---

## 6. 实测成绩单与 3 个结构性天花板

### 6.1 MiniCPM-o 4.5 端侧速度与视觉全双工（[Tables 8, 11, 12](https://arxiv.org/html/2604.27393v1#S7)）

1 秒 TDM 省下的算力直接兑现成了惊人的端侧吞吐——注意 `< 12 GB RAM` 对应的是 **`llama.cpp-omni` INT4（11 GB）**，而不是 PyTorch 原生：

| 全双工推理框架 | 精度 | RTX 4090（RTF ↓ / 显存 ↓） | DGX Spark（RTF ↓ / 内存 ↓） |
| :--- | :---: | :---: | :---: |
| PyTorch | BF16 | OOM / OOM | 2.43 / 26 GB |
| PyTorch | INT4 | 1.26 / 14 GB（略慢于实时） | 1.27 / 14 GB |
| **llama.cpp-omni** | FP16 | 0.27 / 19 GB | 0.46 / 19 GB |
| **llama.cpp-omni** | **INT4** | **0.21 / 11 GB** | **0.20 / 11 GB** |

- **vLLM 吞吐对比（Table 11，4090）**：4.5 INT4 达到 **212.3 tok/s**（首 token 0.58 s / 11 GB），明显快于 Qwen3-Omni-30B-A3B INT4（147.8 tok/s / 0.98 s / 20 GB，*注：首 token 用 64 视频帧测，吞吐与显存为 text-only 口径*）；
- **视觉全双工解说**：在 LiveSports-3K-CC 上胜率达 **54.4%**，超过 LiveCC（41.5%）与 StreamingVLM（45.6%）。

### 6.2 LWS Full-Duplex-Bench & 写说一致性（[Tables 5–6](https://arxiv.org/html/2606.07547v2#S5.SS2)）

| 模型 | 用户停顿误抢话（Syn/Candor ↓） | 附和误抢 ↓ / 频次 ↑ / JSD ↓ | 平滑接话 TOR ↑ / 延迟 s ↓ | 用户打断 TOR ↑ / 质量 ↑ / 延迟 s ↓ |
| :--- | :---: | :---: | :---: | :---: |
| **LWS** | **0.01 / 0.01**（极稳） | 0.53 / **0.00** / 1.00（无附和） | 0.97 / **0.48** | 0.99 / 4.02 / **0.65** |
| PersonaPlex（80 ms） | 0.58 / 0.66 | 0.33 / 0.03 / **0.65** | 0.99 / **0.07** | 1.00 / **4.21** / **0.40** |
| GPT-Realtime | 0.01 / 0.12 | **0.00** / 0.01 / 0.98 | 1.00 / 1.47 | 0.97 / 3.85 / 1.50 |
| Freeze-Omni | 0.64 / 0.48 | 0.64 / 0.00 / 1.00 | 0.34 / 0.95 | 0.87 / 3.62 / 1.41 |

- **写说协同与一致性真相**：在 VoiceBench 上，同一模型取 `reply + speak` 联合评测得 **73.79**（AlpacaEval 4.72），只取 `speak` 字段为 **65.70**（4.21，*注：这是评测取字段，区别于第 5 节重新训练消融*）；GPT-5 核验书面与口述事实一致率为 **92.6%（589/636）**，仍有 **7.4%（47 例）** 出现嘴上说的和屏幕上写的对不上。

### 6.3 1 秒 TDM 路线的三个结构天花板

1. **物理反应粒度卡在 1 秒**：只要插话或画面突变恰好落在刚过片界，仅等“凑齐这一秒”就要白等 `0–1,000 ms`（均值 **500 ms**），再叠加推理与播音缓冲，声学敏捷度天生追不上 Moshi（80 ms）——这也是 LWS 几乎不做短促“嗯嗯”附和（Backchannel Freq = `0.00`）的底层原因；
2. **原生全双工路径尚无异步工具调用协议**：虽然 Qwen3 基础词表里保留了 `<tool_call>`，但无论是 4.5 的 MAP Realtime / PyTorch 全双工入口还是 LWS Triplex WebSocket，都没有定义 `call_id`、异步挂起、打断取消及按 unit 边界回注结果的完整原生协议；
3. **LWS 尚限于纯语音，且长写作会反噬单片延迟**：LWS 目前不含视觉输入，且如果某一秒里 `reply_think` 写满 200 token，单 unit 处理耗时会直接拉长，存在与下一秒音频采集竞争队列的风险。

> **顺带预告：下一篇 Thinking Machines（第 03 篇）怎么破局？**  
> 本篇 Table 1 刚证明：把通用单骨干硬切到 200 ms 会让 MMLU 和指令遵循断崖崩塌。那为什么 **Thinking Machines** 却敢把周期压到 **200 ms Micro-Turns**，同时既能看视频、又能保住强推理与工具调用？秘诀在于它把 **Encoder-Free 极轻交互前台（只管 200 ms 反应）** 和 **异步委派的强推理 Background Model** 彻底拆成了双模型！详见 [第 03 篇深度拆解](03_thinking_machines.md)。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

MiniCPM-o 4.5 + LWS 这条路线对 `nano-live` 的工程改造最具直接参考价值——**不用换 7B 大模型，就可以在当前 21M 底座上先跑通“1 s / 0.5 s 周期切片 + 防播音超前 + 边说边写 + 显式代际取消”**：

| `nano-live` 模块 | 当前实现现状 | 吸收 1 s TDM + LWS 三通道的关键改动 |
| :--- | :--- | :--- |
| **协议词表**（[`protocol.py#L7-L78`](../../nanolive/protocol.py#L7-L78)） | UTF-8 字节 `0–255` + 19 个轮内控制符（`256–274`），无周期片边界 | 末尾追加 `<unit>`/`</unit>`、`<\|listen\|>`/`<\|speak\|>`、`<\|chunk_eos\|>` 与独立的 `listen_write / reply_write`；**UTF-8 解码器必须跨 unit 保留未完结的多字节汉字状态**，否则汉字切在 1 s 边界会出乱码（`U+FFFD`） |
| **音频前端与 KV**（[`model.py#L33-L137`](../../nanolive/model.py#L33-L137)） | 现有 Mel + 4× 降采样 Adapter 产出 **50 embedding/s**，KV 按 `torch.cat` 累加 | 直接复用 50 embedding/s 接口：1 s = `[B, 50, 384]`、0.5 s = `[B, 25, 384]`；若做长会话整 unit 淘汰，需维护**单调递增的绝对 RoPE 位置**（绝不能在裁短 cache 后让 RoPE 位置倒退） |
| **持续采集与配速**（[`stream_infer.py#L78-L156`](../../nanolive/stream_infer.py#L78-L156)） | `run()` 阻塞等完整个 `_feed_audio()` 才进 `_generate()` | 改为常驻采集协程 + 有界 PCM 环（按样本重分桶并保留 80 ms→1000 ms 余数）；单写者协程每周期执行 `<unit> → 音频 → mailbox 里已完成的工具结果 → 决策/输出 → </unit>`；用 `available_frames = floor(max(0, Δ_ms - queued_ms)/20)` 轻量模拟 TAIL 防止口述超前播放队列 |
| **工具取消与防旧包**（[`stream_infer.py#L196-L286`](../../nanolive/stream_infer.py#L196-L286)） | 工具挂起时会卡在 `_wake.wait()`；打断时虽取消任务，但缺少全局代际过滤 | **补齐 4.5 源码暴露的短板**：工具挂起期间照常消费后续 `<unit>`；为每次打断递增单调 `cancel_epoch`，同时丢弃过期的晚到工具结果与在途旧 PCM（并向真实播放器发送显式停止句柄） |
| **500 ms 缩短验收门槛**（[`dataset.py#L170-L215`](../../nanolive/dataset.py#L170-L215)） | 现有数据按整轮构造，demo 默认 fixture 引导文字 | 必须同步把训练数据切成等周期 unit 并做 `--free` 自由解码评测；仅当本地 **P95 单片耗时稳定低于 500 ms、播音积压不增长、且接话与写说质量不退化** 时，才从 1.0 s 缩到 0.5 s |
