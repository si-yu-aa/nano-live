# 01. Kyutai Moshi & NVIDIA PersonaPlex：80 ms 平行多流全双工派

[← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：02 MiniCPM-o & LWS →](02_minicpm_o_and_lws.md)

> **一句话定位**：Moshi 证明了“无需外挂 VAD、在 80 ms 统一声学时钟上用单模型同时建模用户流与助手流”可以把原生全双工压到 **200 ms** 级实际延迟；PersonaPlex 在同一套架构上补上了零样本音色克隆与角色控制（Hybrid System Prompt），但这个派系的原生接口不包含异步工具或显式停播取消协议。

---

## 1. 基本信息与四维能力坐标

| 项目 | Kyutai Moshi | NVIDIA PersonaPlex |
| :--- | :--- | :--- |
| **论文与时间** | [*Moshi: a speech-text foundation model for real-time dialogue*](https://arxiv.org/abs/2410.00037)（原型演示 2024-07-03，arXiv v1 2024-09-17，v2 2024-10-02） | [*PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models*](https://arxiv.org/abs/2602.06053)（arXiv v1 2026-01-14，项目页 2026-01-15） |
| **机构与核心作者** | Kyutai（Alexandre Défossez、Laurent Mazaré、Manu Orsini、Neil Zeghidour 等） | NVIDIA ADLR（Rajarshi Roy、Jonathan Raiman、Sang-gil Lee、Bryan Catanzaro 等） |
| **开源状态** | 代码 MIT（Python/Web）/ Apache（Rust）；Moshiko、Moshika、Mimi 权重 CC BY 4.0（[kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) · [moshiko-pytorch-bf16](https://huggingface.co/kyutai/moshiko-pytorch-bf16)） | 代码 MIT；`nvidia/personaplex-7b-v1` 按 NVIDIA Open Model License 开放下载（[NVIDIA/personaplex](https://github.com/NVIDIA/personaplex) · [personaplex-7b-v1](https://huggingface.co/nvidia/personaplex-7b-v1)） |
| **流式收发** | **支持**：麦克风 PCM 连续编码，助手 PCM 与逐帧文本同步流式输出 | **支持**：会话前先批量预填 Hybrid System Prompt，随后全双工并发收发 |
| **全双工话权** | **原生自主**：无 VAD 轮次门控，用户说话时模型照常逐帧输出静音、附和或重叠语音 | **原生自主 + 角色/音色条件化**：在 Moshi 机制上受前缀角色与参考音色约束 |
| **打断与取消** | **行为级软打断**：持续输入改变后续帧分布；WebSocket 协议只有音频/文本帧，**无逐回复 `cancel` 或播放清队列事件** | **行为级软打断**（在 Full-Duplex-Bench 专项优化）；服务端 `task.cancel()` 仅用于连接断开清理 |
| **异步思考与工具** | **无独立通道**：`Inner Monologue` 是与发声同步对齐的文本轨，并非静默 CoT，无工具调用协议 | **无独立通道**：角色 prompt 承载业务规则，外部工具集成在论文 §5 列为未来工作 |

> **核验说明**：下述源码位置对应固定提交 Moshi [`e6a55d2`](https://github.com/kyutai-labs/moshi/tree/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362) 与 PersonaPlex [`5eaf657`](https://github.com/NVIDIA/personaplex/tree/5eaf65760b25b076478166b62a7b84c44bb81124)，Python 路径均相对于 `moshi/moshi/`。

---

## 2. 架构拆解与 80 ms 毫秒级时序

### 2.1 Temporal Transformer + Depth Transformer 两级分解

如果直接把 17 条并行流（1 条助手文本 + 8 条助手音频码本 + 8 条用户音频码本）摊平塞进一个标准自回归 Transformer，序列长度会暴涨 17 倍。Moshi 采用 RQ-Transformer 式的**时间轴 / 深度轴**两级分解（[Moshi §3.4.1](https://arxiv.org/html/2410.00037#S3.SS4.SSS1) · [`models/lm.py`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/lm.py#L379)）：

- **Temporal Transformer（主干）**：每个 80 ms 时间步把 17 路输入各自查表后**相加**为 1 个向量，主干每帧只推进 1 步，输出隐藏态 $z_s$ 与当前步的文本 logits $\ell_{s,0}$。
- **Depth Transformer（深层音频头）**：在同一个时间步 $s$ 内部，以 $z_s$ 和刚刚采样出的文本 token $V_{s,0}$ 为起点，按深度步自回归预测本列的各路音频码本：

$$
z_s = \operatorname{TrTemp}(V_0,\ldots,V_{s-1}), \qquad \ell_{s,0} = W_{\text{text}} z_s, \qquad \ell_{s,k} = \operatorname{TrDepth}(z_s, V_{s,0:k}) \quad (k > 0)
$$

源码中 Depth 第 $k$ 个位置的输入为 $P_k z_s + E_{k-1}(V_{s,k-1})$（无位置编码，靠**每个深度步独立的线性投影与 FFN 权重**区分码本层级），且跨帧不共享 Depth KV，每帧重置。

| 架构参数 | Moshi（`moshiko-pytorch-bf16`） | PersonaPlex（`personaplex-7b-v1`） |
| :--- | :--- | :--- |
| **Temporal 主干** | 32 层，宽 4096，32 Q / 32 KV 头（head dim 128），RoPE（`max_period=10000`），RMSNorm，SiLU 门控中间宽 11264（Helium 初始化） | 同左（从 Moshi 权重微调） |
| **Temporal 上下文窗口** | **3,000 帧 = 240 s**（4 分钟） | **2,048 帧 = 163.84 s**（含固定系统前缀） |
| **Depth 音频头** | 6 层，宽 1024，16 Q / 16 KV 头（head dim 64），门控中间宽 2816（论文表 1 记 FFN 4096，发布 loader 传 `int(4.125*1024)=4224` 经 `floor(2*4224/3)=2816`） | 同左 |
| **Depth 有效深度 `dep_q`** | **`8`**（仅生成助手 8 路码本） | loader 字典写 8，但 `get_moshi_lm()` 显式覆盖为 **`16`**（包含用户 8 路预测轨迹） |
| **精确总参数量（不含 Mimi）** | Temporal `6,973,366,272` + Depth `714,362,880` = **7,687,729,152**（7.69B） | Temporal `6,973,366,272` + Depth `1,398,042,624` = **8,371,408,896**（8.37B） |

> 以上精确参数计数已与 Hugging Face 官方 Safetensors BF16 元数据逐矩阵核验一致（[`moshiko`](https://huggingface.co/api/models/kyutai/moshiko-pytorch-bf16) · [`personaplex`](https://huggingface.co/api/models/nvidia/personaplex-7b-v1?expand=safetensors)）。

### 2.2 Mimi 神经音频编解码器与语义蒸馏

Moshi 专门训练了流式编解码器 **Mimi**（[Moshi §3.3](https://arxiv.org/html/2410.00037#S3.SS3) · [`models/compression.py`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/compression.py#L338-L429)）：

- **采样与帧率**：24 kHz 单声道输入 → 因果 SEANet 卷积（步幅 `4, 5, 6, 8`，乘积 960 → **25 Hz**，512 维）→ 8 层编码侧 Transformer（8 头、宽 512、FFN 2048、RoPE、LayerScale 0.01，**250 个 25 Hz 缓存位 = 10 s**）→ 再 2× 下采样至 **12.5 Hz（每帧 80 ms / 1,920 采样点）**。
  - *细节核勘*：论文架构段曾把 250 帧误记为 20 s，但优化段与发布源码明确该缓存位于最后 2× 下采样之前（25 Hz），实际窗口为 **10 s**。
- **Split RVQ 与码率**：512 维经独立投影映射到 256 维量化空间，分成**语义组（1 个 VQ）**与**声学组（残差 VQ）**，两组重构直接相加。公开 Mimi 权重加载了 **32 个码本（1+31，4.4 kbps）**，实时对话只启用前 **8 个（1+7）**；每本 2,048 项（11 bit），固定码率为 $8 \times 11 \times 12.5 = 1100\text{ bit/s}$。
- **语义蒸馏（仅训练期）**：将同一音频重采样至 16 kHz 喂给 WavLM，取 50 Hz / 1024 维特征做非因果平均池化（`kernel=8, stride=4`）降至 12.5 Hz；让第 1 个语义码本的线性投影与教师向量最小化 cosine distance，推理时丢弃教师。

### 2.3 17 路平行流与 1-Frame 声学延迟

Moshi 在同一时间网格上并排排列 17 路流（`A` 为助手音频，`U` 为用户音频，`W` 为助手文本，`q=0` 为语义码本，`q=1..7` 为声学码本）。为了让声学码本既能看到当前帧的文本与语义，又不把总延迟拉太高，它采用 **分组 1 帧声学延迟（`delays = [0, 0,1,1,1,1,1,1,1, 0,1,1,1,1,1,1,1]`）**：

```text
模型列 s (每列 80 ms)        0           1           2        …         s
─────────────────────────────────────────────────────────────────────────────
行 0      助手文本 W        W[0]        W[1]        W[2]      …        W[s]
行 1      助手语义 A[:,0]   A[0,0]      A[1,0]      A[2,0]    …        A[s,0]
行 2..8   助手声学 A[:,1:8] INIT_A      A[0,1:8]    A[1,1:8]  …        A[s-1,1:8]
行 9      用户语义 U[:,0]   U[0,0]      U[1,0]      U[2,0]    …        U[s,0]
行 10..16 用户声学 U[:,1:8] INIT_A      U[0,1:8]    U[1,1:8]  …        U[s-1,1:8]
─────────────────────────────────────────────────────────────────────────────
反延迟重组：助手物理帧 t = concat(第 t 列的 A[t,0], 第 t+1 列的 A[t,1:8])
```

**为什么这样设计？**
- 同一物理帧 $t$ 的助手文本 `W[t]` 与语义码 `A[t,0]` 先在列 $t$ 进入 Temporal 历史；
- 7 个声学残差码 `A[t,1:8]` 晚 1 拍（列 $t+1$）生成，因此能同时依赖完整的 `W[t]` 与 `A[t,0]`；
- 理论架构延迟精确等于 **160 ms** = 80 ms（首帧音频编码）+ 80 ms（`max_delay = 1` 导致的声学对齐延迟）。

### 2.4 PersonaPlex 的 Hybrid System Prompt

原版 Moshi 把声音和性格焊死在微调权重里（Moshiko 男声 / Moshika 女声）。PersonaPlex 在推理开始前向同一条 17 路序列注入一段**混合系统前缀**（[PersonaPlex §3.1](https://arxiv.org/html/2602.06053#S3.SS1) · [`models/lm.py#L1110-L1307`](https://github.com/NVIDIA/personaplex/blob/5eaf65760b25b076478166b62a7b84c44bb81124/moshi/moshi/models/lm.py#L1110-L1307)）：

```text
前缀顺序：[音色段 Voice Prompt] → [6帧 Pause] → [角色段 Role Text] → [6帧 Pause] → [实时对话]

            音色段               Pause (480 ms)        角色段 (<system>...)     Pause (480 ms)
助手文本：  PAD (3)              PAD (3)               角色自然语言 token        PAD (3)
助手音频：  参考语音 Mimi 码      SILENCE_TOKENS        SILENCE_TOKENS           SILENCE_TOKENS
用户音频：  440 Hz SINE_TOKENS   440 Hz SINE_TOKENS    440 Hz SINE_TOKENS       440 Hz SINE_TOKENS
```

- **顺序巧思**：论文消融发现音色段与角色段互换不影响效果，但官方实现把**音色段放在最前**，这样同一客服声线的 `.pt` 前缀 embedding 与 token cache 可以直接复用，无需重复编码参考音频。
- **批量预填加速**：前缀所有 17 路均为外部已知强制输入，源码中的批量 prefill 路径直接跳过前缀阶段的文本头与 Depth 计算，快速填完 KV Cache 后立刻切入直播循环。

---

## 3. 音频编码、词表与特殊控制符全清单

Moshi 与 PersonaPlex 共用**字节级完全一致**的 32,000 词 SentencePiece Unigram 词表（`tokenizer_spm_32k_3.model`，SHA-256 `78d43365...`，含 31,740 个普通 piece、256 个 byte fallback ID `4–259`、3 个 CONTROL、1 个 UNKNOWN）与 Mimi 权重。

| 符号 / 名称 | 精确 ID / 数值 | 真实运行语义 |
| :--- | :--- | :--- |
| `EPAD`（`end_of_text_padding_id`） | **`0`**（复用 SP `<unk>`） | 文本填充结束标记，预告下一帧将吐出新词；Web 字幕层过滤不显示 |
| `BOS` / `EOS` | **`1`** (`<s>`) / **`2`** (`</s>`) | 仅在 Moshi 附录 C 双说话者 TTS 中作说话人分隔；**实时对话服务无遇 `2` 停流的逻辑** |
| `PAD`（`text_padding_token_id`） | **`3`** (`<pad>`) | 当前 80 ms 帧无新词输出时的文本时钟占位；约占英文对话 65% 的帧 |
| `text_initial_token_id` | **`32000`** | 词表外的 LM 文本起始哨兵（embedding 有 32,001 行，输出头 32,000 类） |
| 音频有效码 / `initial_token_id` | **`0–2047`** / **`2048`** | 每本 2,048 类；`2048` 标示初始列与尚无历史值的 delay 空位 |
| `zero_token_id` | **`-1`** | 缺失/置零条件，`ScaledEmbedding` 输出零向量，训练 `LMOutput.mask` 排除该位 |
| `ungenerated_token_id` | **`-2`** | 缓存未生成哨兵，防止未写入位置被错误查表 |
| PersonaPlex `SILENCE_TOKENS` | `[948, 243, 1178, 546, 1736, 1030, 1978, 2008]` | 硬编码固定静音 Mimi 码，用于角色段与 pause 的助手静音；区别于 Moshi 直播里自然变化的近静音码 |
| PersonaPlex `SINE_TOKENS` | `[430, 1268, 381, 1611, 1095, 1495, 56, 472]` | 硬编码 440 Hz 正弦波（$0.5\sin(2\pi\cdot 440t)$）Mimi 码，用于前缀期间占位用户流 |
| PersonaPlex `<system>` | **`[607, 4831, 578]`** | **并非独立注册的 special token**，而是按普通文本分词为 `▁<`、`system`、`>`，首尾成对包裹角色描述 |

---

## 4. 推理运行时循环（源码逐帧拆解）

结合 Moshi [`server.py#L119-L148`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/server.py#L119-L148)、[`models/lm.py#L605-L848`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/lm.py#L605-L848) 与 PersonaPlex [`models/lm.py#L738-L1357`](https://github.com/NVIDIA/personaplex/blob/5eaf65760b25b076478166b62a7b84c44bb81124/moshi/moshi/models/lm.py#L738-L1357)，每个 80 ms 帧严格执行 4 步：

1. **收帧与写用户流**：WebSocket `0x01` 帧解包 Opus，每攒满 **1,920 采样点（80 ms）** 调 `Mimi.encode` 得到 `[B, 8, 1]` 用户码，按各自 delay 写入环形缓存（Moshi 容量 `max_delay + 2 = 3`，PersonaPlex 容量 `4`）的全局通道 `9:17`。
2. **Temporal 前向与文本采样**：取当前列 `[B, 17, 1]` 逐路查表相加成 `[B, 1, 4096]`，推进 Temporal KV Cache，线性头输出 `[B, 1, 1, 32000]` 文本 logits。默认文本 `temp=0.7, top_k=25`、音频 `temp=0.8, top_k=250` 采样。
3. **Depth 逐码本自回归**：以本步 `hidden` 与刚采出的文本 token 起步，循环预测音频码本：
   - **Moshi** 循环 **8 次**（只预测助手 8 本）；
   - **PersonaPlex** 循环 **16 次**（前 8 位助手，后 8 位用户，其中用户位在推进时直接用真实提供的用户码覆盖反馈与缓存）。
   - 注意因果关系：**当步刚进来的用户码排在助手码之后，所以当前步用户语音主要通过“下一列 Temporal 历史”影响助手决策**。
4. **反延迟重组与发送**：从环中按 `r - max_delay + d[k]` 拼出齐整物理帧（第 $t$ 列的语义 + 第 $t+1$ 列的声学），喂给 `Mimi.decode` 得 1,920 点 PCM，重编码 Opus 通过 `0x01` 回传；文本非 `PAD/EPAD` 则通过 `0x02` 发 UTF-8 字幕。

### 强制开口（`EPAD`）与打断/停播的真实发生方式

- **如何用 `EPAD` 强制让模型开口**：
  - Moshi 提供 `on_text_logits_hook`，可在目标帧把除 ID `0` 外的文本 logits 全置 `-inf`；
  - PersonaPlex 更直接，支持 `step(input_tokens=user_codes, text_token=0)` 强制写入 `0`。
  - *边界*：这只固定一个文本位置，具体吐出什么词、何时起声仍由后续采样、反延迟与缓冲共同决定。
- **没有 VAD 时，打断、附和与停播怎么发生？**
  - 用户声音每 80 ms 持续进入 Temporal 历史，模型通过后验分布自己决定“继续说（忽略用户附和）”还是“停说（后续帧开始输出 `PAD` + 近静音 Mimi 码）”。
  - **关键工程现实**：服务端**不会发停播/清队列指令**！浏览器端 [`audio-processor.ts`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/client/src/audio-processor.ts#L16-L74) 设了 **80 ms** 起播阈值 + **10 ms** 初始附加缓冲（溢出阈值 100 ms，满时从最老 PCM 丢弃以防积压），麦克风 Opus 帧长 20 ms（最多 2 帧/page）并启用浏览器回声消除（AEC）。已发出或排队中的 PCM 会继续播完，停声纯靠后续帧自然变成静音波形。

---

## 5. 训练数据配方与 Loss 设计

### 5.1 Moshi 的五阶段课程与词级对齐

1. **Helium 文本预训练**（2.1T token，12.5% 精选 + 87.5% CommonCrawl，500k 步，LR `3e-4`）。
2. **Moshi 单流语音预训练**（约 **700 万小时** 24 kHz 单声道音频 + Whisper `large-v3` 转录，1M 步，50% 纯文本防遗忘；文本随机 mask 30%、text delay 随机 ±0.6 s、acoustic delay 2）。
3. **模拟多流后训练**（PyAnnote 说话人分割构造互斥掩码双轨 `m*x` 与 `(1-m)*x`，100k 步，10% 纯文本，切换为 `text delay=0, acoustic delay=1`）。
4. **Fisher 真实双轨微调**（约 **2,000 小时** 8 kHz 电话录音经 AudioSR 升频至 24 kHz，随机互换助手/用户轨，Whisper `medium` + `whisper-timestamped` 获取词级时间戳，10k 步）。
5. **指令微调**（Helium 生成口语脚本 + 多流 TTS 合成 **>20,000 小时**对话，助手固定音色、用户随机音色并叠加噪声/混响/回声，30k 步）。

- **词级时间戳对齐**：词起始时间 $a_i$ 量化到 12.5 Hz 网格（槽位 $\approx 12.5 a_i$），整条序列默认填 `PAD`，词起点连续放该词的 SentencePiece，前一空槽写 `EPAD`（若覆盖前词则跳过）。
- **Loss 权重**：语义码本权重 **100**、每个声学码本权重 **1**，双流 16 本总权重 214（单流预训练还把音频 batch 的文本 `PAD` loss 减半）：

$$
\mathcal{L}_{\text{Moshi}} = \frac{1}{T}\sum_{s=1}^{T}\left[\operatorname{CE}(\ell_{s,0}, V_{s,0}) + \frac{\sum_{k=1}^{K-1}\alpha_k \operatorname{CE}(\ell_{s,k}, V_{s,k})}{\sum_{k=1}^{K-1}\alpha_k}\right], \qquad \alpha_{\text{sem}} = 100,\;\; \alpha_{\text{ac}} = 1
$$

### 5.2 PersonaPlex 的混合微调配方

- **合成角色数据**（论文实验版）：Qwen3-32B / GPT-OSS-120B 生成剧本，含客服 **105,410 段（1,840 h）** 与通用问答 **39,322 段（410 h）**；正间隔造停顿、负间隔造重叠；8×A100 仅训 **6 小时**（24,576 steps，batch 32，Temporal LR `2e-6` / Depth LR `4e-6`）。
- **公开权重 `personaplex-7b-v1`**（附录 A）：再混入 **7,303 段（1,217 h）Fisher 真实对话**（由 GPT-OSS-120B 回标简略/主题/详细三级角色 prompt），合成声线改用 TortoiseTTS + Praat 调音高/共振峰 + Chatterbox 统一合成，总计 **3,467 h**。
- **Loss Mask**：Hybrid System Prompt 整个前缀屏蔽 loss（仅作为条件）；对话区非语义音频权重乘 **0.02**，文本 `PAD` 权重乘 **0.3**。

---

## 6. 工程现实、基准数据与隐藏局限

### 6.1 核心定量实测

**Full-Duplex-Bench 对比（[PersonaPlex 表 2 & 表 6](https://arxiv.org/html/2602.06053#S4.T6)）**：

| 指标（TOR = 接管率） | Moshi 基线 | PersonaPlex 论文实验版 | PersonaPlex 公开权重 (`7b-v1`) |
| :--- | :---: | :---: | :---: |
| **Pause 误接管率**（Synth / Candor ↓） | 0.985 / 0.980 | 0.584 / 0.662 | **0.358 / 0.431** |
| **Backchannel**（误接管 ↓ / 附和频次 ↑ / JSD ↓） | 1.000 / 0.001 / 0.957 | 0.327 / 0.025 / **0.649** | **0.273 / 0.042** / 0.662 |
| **Smooth Turn-Taking**（接管率 ↑ / 延迟 ↓） | 0.941 / 0.265 s | **0.992 / 0.070 s** | 0.908 / 0.170 s |
| **User Interruption**（接管率 ↑ / 质量 GPT-4o ↑ / 延迟 ↓） | 1.000 / 0.765 / 0.257 s | 1.000 / 4.210 / 0.400 s | 0.950 / **4.290 / 0.240 s** |

- **Moshi 知识退化量化**：`Inner Monologue` 至关重要——Moshi 的 WebQuestions / LLaMA Questions / Audio TriviaQA 为 `26.6 / 62.3 / 22.8`，去掉 Inner Monologue 暴跌至 `9.2 / 21.0 / 7.3`，但仍明显低于纯文本 Helium 基座（`32.3 / 75.0 / 56.4`），MMLU 从 54.3 降至 49.7。
- **PersonaPlex 角色与音色**：Service-Duplex-Bench（350 项探针）角色遵循达 **4.48**（Moshi 1.75，对比 Gemini 4.73），WavLM-TDNN 音色相似度公开版达 **0.65**（Moshi 0.10）。
- **延迟口径**：Moshi 理论架构延迟 **160 ms**，L4 上实测整链路最低约 **200 ms**；PersonaPlex 共享同一 160 ms 架构延迟，但公开版端到端麦克风到扬声器分位数 `[未公开]`。

### 6.2 这条路线的四个结构性天花板

1. **80 ms 硬时钟极难塞进视频和长思考（CoT / 代码）**：
   - 文本出口每帧最多 **1 个 SentencePiece（上限 12.5 tok/s）**——生成 512 token 思考或代码至少硬卡 **40.96 s**，且一写就挤占发声对齐通道；
   - 若每帧拼入 $m$ 个视频 patch token，Temporal 序列长度会瞬间膨胀为 $(1+m)T$，直接破坏 80 ms 单步节拍。
2. **短滑动上下文窗口**：Moshi 仅保留 **240 s（3,000 帧）**，PersonaPlex 仅 **163.84 s（2,048 帧）**。虽然 PersonaPlex 源码实现了 `PinnedRingKVCache`（`--pin-system-prompt`，默认最多钉住 512 帧 = 40.96 s）防止角色与音色前缀被挤出，但早期对话仍会按 FIFO 遗忘。
3. **没有原生的外部工具与硬取消通道**：要接搜索、RAG 或慢推理，必须额外改造协议（这也是后来 MoshiRAG、Context Spanning、KAME 等工作诞生的直接动因，见 [第 06 篇](06_async_thinking_and_rag.md)）。
4. **纯软停播受限于播放缓冲**：缺少客户端显式 `clear_audio` 事件，停声延迟永远绑定在剩余排队缓冲与模型生成静音帧的滞后上。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

| 维度 | `nano-live` 当前实现 | 若向 Moshi 80 ms 平行全双工演进需改动什么 |
| :--- | :--- | :--- |
| **Temporal + Depth 分解** | [`nanolive/model.py#L14-L190`](../../nanolive/model.py#L14-L190) 已具备 12 层 Temporal + 2 层 `DepthAudioHead` | **可直接复用骨架**；需把 Temporal 每步输入从单路文本/音频段改为同时汇总用户流、助手历史流与助手文本流 |
| **Delay Pattern** | [`nanolive/protocol.py#L55-L78`](../../nanolive/protocol.py#L55-L78) 用 `K=4` 阶梯延迟 `[0,1,2,3]`，按输出 byte 槽推进并用 3 个 `<audio_tail>` 收尾 | 换成物理时间帧驱动：若对接 Mimi 则改为语义 `d=0` + 7 声学 `d=1`，静音帧也照常推进 ring 与 PCM 输出 |
| **静音监督与文本轨** | [`nanolive/protocol.py#L7-L21`](../../nanolive/protocol.py#L7-L21) 与 [`model.py#L218-L229`](../../nanolive/model.py#L218-L229) 在 `<think>` 跳过音频头并用独立 `AUDIO_SILENCE=257` 监督 | 改用词级时间戳把助手文本对齐到 12.5 Hz（引入 `PAD/EPAD`），且让每个物理帧都有连续音频目标 |
| **收发并发** | [`nanolive/stream_infer.py#L168-L184`](../../nanolive/stream_infer.py#L168-L184) 的 `run()` 先等 `_feed_audio()` 结束再进 `_generate()` | 拆出独立采集协程持续写 PCM ring，**单一 80 ms tick 协程**独占 KV Cache 与 delay ring，边读用户帧边吐助手帧 |
| **取消与工具** | [`nanolive/stream_infer.py#L96-L146`](../../nanolive/stream_infer.py#L96-L146) 已具备 `interrupt()` 协作取消工具与清内部队列 | **反而是 `nano-live` 值得保留的优势**：即使升级到 80 ms 原生全双工，也应保留显式播放器 flush 与后台工具取消，而不要退回 Moshi 那样完全无硬取消接口的设计 |
