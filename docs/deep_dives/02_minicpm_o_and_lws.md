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
- **Omni-Flow（串行展平 TDM）**：把第 $k$ 秒的视觉 $V_k$、音频 $A_k$ 和输出 $O_k$ 首尾相接拼成一包显式切片 $g_k$，直接按普通 1D 因果序列往同一份 KV Cache 里追加：

$$
g_k = \big[\,\langle\text{unit}\rangle,\; V_k\,(64\text{ tok}),\; A_k\,(10\text{ tok}),\; O_k,\; \langle/\text{unit}\rangle\,\big], \qquad \text{Sequence} = g_1;\, g_2;\, g_3;\, \dots
$$

把连续 3 秒钟走一遍（对照上图 B1），瞬间就能明白“边录边播”怎么靠单条 1D 序列跑起来：

```text
【第 1 秒结束（t = 1.0 s + δ₁）：执行 Unit 1】
  输入：  <unit>  [V₁: 64 视觉向量]  [A₁: 10 音频向量（用户刚开口问）]
  输出：  Qwen3-8B 判定话还没说完 → 吐出 <|listen|> → 合上 </unit>（零 TTS 开销）

【第 2 秒结束（t = 2.0 s + δ₂）：执行 Unit 2】
  输入：  <unit>  [V₂: 64 视觉向量]  [A₂: 10 音频向量（用户问完）]
  输出：  Qwen3-8B 判定该答了 → 吐出 <|speak|> + 本秒文本（约 3–4 步）+ <|chunk_eos|>
  发声：  把本片文本的 LLM hidden 交给 20 层 Llama Speech Decoder（25 Hz）+ Token2Wav，
          合成 1.0 秒 PCM，在 t = 2~3 s 期间后台播放！

【第 3 秒结束（t = 3.0 s + δ₃）：执行 Unit 3】
  并行：  就在后台播放 TTS₂ 的同时，摄像头与麦克风照常录制 V₃ / A₃！
  注意：  假设用户在 t = 2.28 s 突然插话，这句插话必须等到 t = 3.0 s 片界才随 A₃ 进 Unit 3——
          片内采集等待 = 720 ms（均匀相位下平均 500 ms）。
```

**语音怎么从文本变成声音的？** 当本片决定 `<|speak|>` 时，MiniCPM-o 4.5 并不把纯文字直接丢给外部黑盒 TTS，而是取出 LLM 生成每个文本 token 时的 **隐藏态 $h \in \mathbb{R}^{4096}$**，过一个 10.5M MLP（`4096→768→768`）并做 **L2 归一化**，与 TTS 文本 Embedding 相加再拼上 `audio_bos (151687)`，送给一个 **20 层 Llama Speech Token Decoder（305.6M，单码本 6,562 类，25 token/s = 40 ms/code）**，最后经 **CosyVoice2 系流式声码器（`CausalMaskedDiffWithXvec` + HiFT）** 还原为 24 kHz 单声道 PCM——既保留了 LLM 的语义韵律，又省去了多码本 Depth 串行开销。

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

**TAIL**（[论文 §3.4](https://arxiv.org/html/2604.27393v1#S3.SS4)）的解法很干净：**按累计真实发声进度来配速，让第 $k$ 片念完时总播放时长紧贴 $k\Delta$**：
1. **训练期按“开口时刻”分桶**：读取训练音频里每个文本 token 的起止时间戳，凡是**起始发声时刻**落在 $[(k-1)\Delta, k\Delta)$ 内的词及其对齐的 25 Hz 语音码，就划进第 $k$ 片；同时把片尾少量文字提前放进上下文、其对应语音延到下一片，给读音和韵律提供局部右文（*注：论文未披露文字前瞻的精确 token 数*）；
2. **推理期三级定额与 120 ms 声学前瞻**（核验自 [`modeling_minicpmo.py#L3205-L3251`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3205-L3251) / [`#L4681-L4709`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L4681-L4709)）：
   - **文本预算**：每片上限 20 步（Unified 版另有 `len(decoded_text) >= 28` 字符保护），但学好 TAIL 后，模型实时说话通常只吐 **3–4 个文本步/s** 就主动吐 `<|chunk_eos|>` 收口；
   - **声学码定额**：普通续说片设置 `min_new_tokens = max_new_token = 26`（前 26 步屏蔽声学 EOS，返回时切片丢掉最后 1 步），**每片严格产出 25 个语音码 = 1.0 秒音频**（首片与轮末放宽为 `min_new_tokens=0`）；
   - **声码器右文前瞻**：常规窗口为 `25 + 3 = 28` codes——每次消费前 25 个（1.0 s），**留最后 3 个（120 ms）作为下一片的声学右文**，彻底消除切片拼接处的咔嗒断层（轮末剩余码调用 `last_chunk=True` 排尽并重置）。
3. **付出的语音质量代价（[SeedTTS Test 表 10](https://arxiv.org/html/2604.27393v1#S6.SS6)）**：

| 音文交织方式 | 中文 CER ↓ | 中文 SIM-o ↑ | 英文 WER ↓ | 英文 SIM-o ↑ |
| :--- | :---: | :---: | :---: | :---: |
| No interleave（整句生成再合成） | 1.44 | 74.1 | 2.70 | 64.9 |
| Fixed text（固定字数交织） | **0.86** | **74.5** | **2.38** | 64.9 |
| **Dynamic text / TAIL** | 1.04 | 74.1 | 3.93（+1.55 pt） | **65.1** |

相比固定字数交织，动态 TAIL 的主要代价是英文 WER 高出 **1.55 个百分点**，换取了长对话不发生播音积压漂移。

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
