# 01. Kyutai Moshi & NVIDIA PersonaPlex：80 ms 平行多流全双工派

[← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：02 MiniCPM-o & LWS →](02_minicpm_o_and_lws.md)

> **30 秒看懂这一派在干什么**  
> 传统语音助手像**对讲机**：你说话 → 裁判（VAD）听见静音猜你说完了 → 转文字 → 大模型想完 → 念出来。只要你停顿半秒想词、顺口“嗯”一声、或者中途插话，对讲机立刻卡壳。  
> **Moshi（Kyutai, 2024）** 彻底扔掉了对讲机：它把双人通话变成一条**每隔 80 ms 走一格的双轨乐谱**，同一时刻既吃进你的声音，又吐出助手的声音，天生就能抢话、附和、边听边说，把延迟压到了 **~200 ms**。  
> **PersonaPlex（NVIDIA, 2026）** 则在 Moshi 这套框架上补上了最实用的短板——给这台“纯语音引擎”加上了**零样本换音色**和**系统人设提示词（System Prompt）**。

---

## 1. 先立全景：它俩各自解决什么问题？

在进入架构前，先用一张表摸清两代模型的身份和真实能力边界（所有代码定位对应固定提交：Moshi [`e6a55d2`](https://github.com/kyutai-labs/moshi/tree/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362)、PersonaPlex [`5eaf657`](https://github.com/NVIDIA/personaplex/tree/5eaf65760b25b076478166b62a7b84c44bb81124)）：

| 维度 | Kyutai Moshi（2024） | NVIDIA PersonaPlex（2026） |
| :--- | :--- | :--- |
| **出处与开源** | [arXiv:2410.00037](https://arxiv.org/abs/2410.00037) · [kyutai-labs/moshi](https://github.com/kyutai-labs/moshi) · [权重](https://huggingface.co/kyutai/moshiko-pytorch-bf16)（代码 MIT/Apache，权重 CC BY 4.0） | [arXiv:2602.06053](https://arxiv.org/abs/2602.06053) · [NVIDIA/personaplex](https://github.com/NVIDIA/personaplex) · [权重](https://huggingface.co/nvidia/personaplex-7b-v1)（代码 MIT，权重 NVIDIA Open Model License） |
| **核心突破** | 首创 **80 ms 平行双流全双工**：无外挂 VAD，单模型同时听和说 | 在 Moshi 上引入 **Hybrid System Prompt**：通话前喂一段参考音频 + 角色文本，即可动态换声音、换人设 |
| **全双工话权** | **原生自主**：你说话时模型也在每 80 ms 推进，自己决定继续静音、回一句“嗯嗯”还是直接开口 | **原生自主 + 受人设约束**：进一步大幅降低用户短停顿时的“误抢话” |
| **打断怎么发生** | **软停播**：新声音持续输入，模型在后续帧里自己停嘴转为近静音；**WebSocket 协议没有显式 `cancel` 或清队列指令** | 同左，在 Full-Duplex-Bench 上重点微调了打断后的话题切换质量 |
| **思考与工具** | **没有独立通道**：它的“内心独白”只是和嘴型同步的文字轨，不能静默长考，也没接外部工具 | 同左，论文 §5 将外部工具集成列为后续工作 |

---

## 2. 核心架构：看图三步拆懂 Moshi（先看总图，再分步拆解）

先看下面这张总图建立全局坐标：**右边 B 是怎么把 17 路通话排成错位网格，左边 A 是神经网络怎么自下而上吃进这张表**。带着图往下读三步，每个符号都能直接对号入座：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/01_moshi_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/01_moshi_architecture.light.png">
    <img alt="Moshi and PersonaPlex Two-Axis Architecture and 17-Stream 1-Frame Delay Grid" src="../../assets/deep_dives/01_moshi_architecture.light.png" width="100%">
  </picture>
</p>

### 第一步：先把双人通话画成一张“17 行乐谱”

把一段双人电话想象成一份**多声部乐谱**：横向是时间（每 **80 ms** 是一拍，即 12.5 Hz），纵向是同一拍里同时发生的 **17 个整数编号**：

1. **1 行助手文字（`W`，论文叫 *Inner Monologue / 内心独白*）**：范围 `0~31999`，没新词时填占位符 `PAD(3)`。
   - *为什么要硬留一行文字？* 消融实验证明，去掉这行文字、让模型纯靠声音接龙，模型瞬间会“变傻”（Audio TriviaQA 从 **22.8** 暴跌到 **7.3**）。每拍先吐出心里想说的词、再顺着词发音，才能保住纯文本预训练的知识和逻辑。
2. **8 行助手声音（`A[:, 0..7]`）**：模型嘴里发出的声音，每 80 ms 被 Mimi 编解码器压成 8 个整数（每个 `0~2047`）：**第 0 行管“说什么语义”，第 1~7 行管“音色和声学细节”**。
3. **8 行用户声音（`U[:, 0..7]`）**：你对着麦克风说的话，同样每 80 ms 压成 `1 个语义码 + 7 个声学码`。

---

### 第二步：把声学行往右错开 1 拍（1-Frame Acoustic Delay）

拿到上面 17 行原始数据后，Moshi 在送进模型前，会先对矩阵做一个很关键的排版操作（对应源码 [`lm.py#L350`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/lm.py#L350) 的 `_delay_sequence`）：**文字行和语义行不动（`delay = 0`），把所有声学行（第 1~7 本）整体往右推迟 1 格（`delay = 1`），最左边露出的空位填起始哨兵 `INIT_A = 2048`**。

* **为什么助手声学码要晚 1 拍？**
  如果逼着模型在同一列里，刚定完大意（语义码 `A[0,0]`）就立刻用一个小网络补齐 7 个声学细节，音质会明显变差。往右错开 1 格后：
  1. 在 **列 0（0 ms）**，模型只需先定文字 `W[0]` 和语义 `A[0,0]`；
  2. 到了 **列 1（80 ms）**，`W[0]` 和 `A[0,0]` 已经进了 7B 大主干的历史里，模型再从容补出第 0 帧的 7 个声学细节 `A[0,1:7]`；
  3. 等列 1 算完，把列 0 的语义 + 列 1 的声学拼回一起，**物理帧 `t=0` 就凑齐了 8 个码**，立刻送去还原成波形！
  4. 因此 Moshi 的理论架构延迟正好是：**80 ms（首帧录完）+ 80 ms（声学晚 1 拍）= 160 ms**（单张 L4 GPU 实测最低约 **200 ms**）。

* **那用户麦克风的 7 个声学行，为什么也要跟着错位 1 拍？**（很多人看到图都会问！）
  核心原因在**训练方式**（[Moshi §3.4.3](https://arxiv.org/html/2410.00037#S3.SS4.SSS3)）：
  1. **训练期是“双人联合生成”，用户声音也在算 Loss**：Moshi 训练时并没有把用户当“只读输入”，而是把助手和用户两条音轨对称地拼在一起，**连用户下一拍会发出什么声音都一起预测、一起算交叉熵 Loss**（相当于强自监督辅助任务，逼模型从真实双人电话录音里学会预判对方何时停顿、接话、抢话）。既然训练时也要预测用户的 7 个声学码，它们同样需要延迟 1 拍，否则训练同样会不稳定；
  2. **线上推理并不会拖慢“听懂你说的话”**：注意看 `delays`，**用户语义码 `U[:, 0]` 的延迟是 `d = 0`**！你刚说出的这 80 ms，代表“说了什么内容”的语义码当拍零延迟立刻进场；只有代表嗓音细节的 7 个用户声学码顺着训练约定晚 1 拍进场，既保证了**训推分布完全一致**，又不会拖慢模型听懂你插话的速度（而且线上推理时，Moshi 直接把真实麦克风码塞进输入，不再花算力去预测用户流）。

---

### 第三步：模型怎么吃这张错位后的 17 行表？

手里现在已经有一张排版好的 17 行错位表（源码叫 `delayed_codes`，每列有 17 个整数）。接下来只要搞懂两件事，整个神经网络就彻底通了：

#### 1. Temporal Transformer 是啥？——本质就是标准 7B LLaMA！
不要被 **Temporal（时间轴）Transformer** 这个名字吓到，它**不是**什么特殊的魔改网络——中间 32 层和 LLaMA / Qwen 完全一样（RMSNorm + RoPE 因果自注意力 + SwiGLU FFN + 滑动 KV Cache），直接用 Kyutai 预训练好的纯文本大模型 **Helium 7B** 初始化。

它和普通纯文本 LLM **唯一的区别只在最底下的“输入入口”**：
- 普通 LLM 每一步只查 **1 张**词表 Embedding；
- Moshi 每一步（80 ms）要同时吃进一列里的 **17 个整数**，于是准备了 **17 张独立的 Embedding 表**，各自查出一个 4096 维向量，然后**直接逐元素相加成 1 个 4096 维向量**送进 32 层大主干！这样 7B 主干每 80 ms 只往前走 **1 步**，不会把序列拉长 17 倍。

#### 2. Depth Transformer 与位置编码分工
大主干走完这一拍，吐出一个总结了全部前文语境的隐状态向量 $z_s$（4096 维），立刻兵分两路：
- **先猜文字**：过一个线性头 $W_{\text{text}}$，直接猜出本列的助手文字 `W[s]`；
- **再竖着猜声音**：把 $z_s$ 和刚猜出来的 `W[s]` 交给头顶上的 **6 层小模型 Depth Transformer**，在这一拍内部从上到下依次接龙生成 8 个助手音频码（先猜语义码，再猜声学 1……直到声学 7）。这一拍算完，Depth 的内部缓存直接清零，不跨帧保留。
- **位置编码怎么配？** **Temporal 主干**和 **Mimi 编解码 Transformer** 均使用标准 **1D RoPE**（每 80 ms 走 1 步，1D 位置天然等价于物理时间）；而 **Depth Transformer 故意不加位置编码**，靠给每个深度步 $k$ 分配完全独立的 QKV、输出投影和 FFN 权重（*Depthwise Parametrization*）来区分码本层级。

#### 3. 把开场前两拍用具体整数走一遍（彻底搞懂 $V_{\text{init}}$、$V_0$ 与两次位移）

在真实源码 [`lm.py#L350-L397`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/lm.py#L350-L397) 里，就像普通 GPT 开局必须先喂一个 `<bos>` 才能预测第 1 个字一样，Moshi 会在错位表 `delayed_codes` 的最左边再插一整列**全起始哨兵 $V_{\text{init}}$**（17 路并排的 `<bos>`）：

```text
V_init = [ 32000,    2048, 2048, ..., 2048,    2048, 2048, ..., 2048 ]
           ↑ 文本起    ↑ 助手 8 路全填 2048      ↑ 用户 8 路全填 2048
```

之后就是标准的自回归“吃过去、猜当前”：

```text
【第 1 拍（预测图里 s=0 那一列）】
  输入：  V_init（17 张表相加 → 1 个 4096 向量） → 32 层 Temporal → 隐状态 z_0
  输出：  Text Head(z_0) 采出 W[0] → Depth(z_0, W[0]) 依次采出 A[0,0] 等
  写入：  把麦克风第 1 帧 U[0,0] 填进用户行 → 拼成完整第 0 列 V_0

【第 2 拍（预测图里 s=1 那一列）】
  输入：  刚拼好的 V_0（17 张表相加 → 追加进 KV Cache） → Temporal → 隐状态 z_1
  输出：  Text Head(z_1) 采出 W[1] → Depth(z_1, W[1]) 采出 A[1,0] 与 晚 1 拍的 A[0,1:7]
  发声：  物理帧 t=0 的 [A[0,0], A[0,1:7]] 全部凑齐 → 立刻送 Mimi 解码出声！
```

如果把刚送进 Temporal 的那一列输入 $x_s$ 用两种等价方式写出来，就能完全打通代码和物理时间：
- **按“错位后的列 $V_{s-1}$”写**（源码 `forward_text` 的直接写法）：$x_s = \mathrm{Emb}_{\text{text}}(V_{s-1,0}) + \sum_{k=1}^{16}\mathrm{Emb}_k(V_{s-1,k})$；
- **按“原始物理帧 `W, A, U`”展开写**（能直接看见声学比语义慢 1 拍，下标 $<0$ 时填哨兵）：

$$
x_s = \mathrm{Emb}_{\text{text}}(W[s-1]) + \mathrm{Emb}_{A,0}(A[s-1,0]) + \sum_{q=1}^{7}\mathrm{Emb}_{A,q}(A[s-2,q]) + \mathrm{Emb}_{U,0}(U[s-1,0]) + \sum_{q=1}^{7}\mathrm{Emb}_{U,q}(U[s-2,q])
$$

<details>
<summary><b>展开查看：Moshi 与 PersonaPlex 精确参数规格表（已与官方 Safetensors 逐矩阵核验）</b></summary>

| 架构参数 | Moshi（`moshiko-pytorch-bf16`） | PersonaPlex（`personaplex-7b-v1`） |
| :--- | :--- | :--- |
| **Temporal 主干** | 32 层，宽 4096，32 Q / 32 KV 头（head dim 128），RoPE（`max_period=10000`），RMSNorm，SiLU 门控中间宽 11264（Helium 初始化） | 同左（从 Moshi 权重微调） |
| **Temporal 上下文窗口** | **3,000 帧 = 240 s**（4 分钟） | **2,048 帧 = 163.84 s**（含固定系统前缀） |
| **Depth 音频头** | 6 层，宽 1024，16 Q / 16 KV 头（head dim 64），无位置编码、各深度步权重独立；门控中间宽 2816（论文表 1 记 FFN 4096，发布 loader 传 `int(4.125*1024)=4224` 经 `floor(2*4224/3)=2816`） | 同左 |
| **Depth 有效深度 `dep_q`** | **`8`**（只预测助手 8 路） | loader 字典写 8，但 `get_moshi_lm()` 显式覆盖为 **`16`**（多出用户 8 路预测轨迹，线上推理时被真实麦克风码覆写） |
| **精确总参数量（不含 Mimi）** | Temporal `6,973,366,272` + Depth `714,362,880` = **7,687,729,152**（7.69B） | Temporal `6,973,366,272` + Depth `1,398,042,624` = **8,371,408,896**（8.37B） |

源码与元数据出处：[Moshi `loaders.py`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/loaders.py#L90-L119) · [PersonaPlex `loaders.py`](https://github.com/NVIDIA/personaplex/blob/5eaf65760b25b076478166b62a7b84c44bb81124/moshi/moshi/models/loaders.py#L92-L198) · [Moshiko 元数据](https://huggingface.co/api/models/kyutai/moshiko-pytorch-bf16) · [PersonaPlex 元数据](https://huggingface.co/api/models/nvidia/personaplex-7b-v1?expand=safetensors)。

</details>

---

## 3. 两个核心配套：Mimi 编解码器 & PersonaPlex 混合前缀

理解了主干之后，只剩两个问题还没交代：**① 8 个声音编号到底怎么算出来的（下图 A）？② PersonaPlex 怎么在不改 17 路结构的前提下塞进“音色”和“人设”（下图 B）？**

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/01_moshi_mimi_personaplex.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/01_moshi_mimi_personaplex.light.png">
    <img alt="Mimi Streaming Split-RVQ Codec and PersonaPlex Hybrid System Prompt Timeline" src="../../assets/deep_dives/01_moshi_mimi_personaplex.light.png" width="100%">
  </picture>
</p>

### 3.1 Mimi：怎么把连续声波切成“1 语义 + 7 声学”？

如果直接拿现成的音乐编解码器（如 EnCodec），它只关心“声波还原像不像”，码本里语义和音色混成一团，语言模型很难学。Kyutai 专门训了流式编解码器 **Mimi**（[Moshi §3.3](https://arxiv.org/html/2410.00037#S3.SS3) · [`compression.py`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/compression.py#L338-L429)）：

1. **严格因果压缩到 12.5 Hz**：24 kHz 单声道音频进来，先过因果卷积网络 SEANet（步幅 `4×5×6×8 = 960`）压到 25 Hz，再过 8 层编码 Transformer（缓存 250 个 25 Hz 帧 = **10 秒**上下文；*注：论文架构段误记为 20 s，优化段与源码确认在 2× 下采样前为 10 s*），最后再 2× 下采样到 **12.5 Hz（每帧 80 ms / 1,920 采样点）**。
2. **Split-RVQ 语义与声学分家**：不让语义和声学挤在同一条残差链里，而是拆成两条平行支路，最后把两路重构相加送进解码器：
   - **语义支路（1 个 VQ，2,048 类）**：训练时请来 16 kHz **WavLM** 当老师（50 Hz 经 `AvgPool(k=8, s=4)` 压成 12.5 Hz），要求第 1 本的线性投影和老师特征做 cosine 对齐，逼它专心记“说了什么词”。推理时老师直接扔掉。
   - **声学支路（残差 VQ）**：公开权重里一共装了 **31 个声学码本**（共 32 本 = 4.4 kbps），实时对话为了省算力只开前 **7 个**（总共 `1+7=8` 本，每本 11 bit，固定码率仅 $8 \times 11 \times 12.5 = 1.1\text{ kbps}$）。

### 3.2 PersonaPlex：如何给“只认 17 路音频流”的模型写 System Prompt？

原版 Moshi 的声音（男声 Moshiko / 女声 Moshika）和性格全靠微调写死在权重里，想做个“客服小美”就得重新训一遍模型。

PersonaPlex 的解法非常巧妙——**既然模型只认 17 路平行流，那就在真正接通用户麦克风之前，先人为拼一段“开场戏”灌进 KV Cache**：

1. **① 音色段（Voice Prompt）**：在**助手音频轨**强行塞入几秒目标声线的参考音频 Mimi 码，**助手文字轨**填静音占位 `PAD`——让模型“听见”自己刚才就是用这个嗓音说话的；
2. **② 静音停顿（Pause，6 帧 = 480 ms）**：助手文字填 `PAD`，助手音频填固定静音码 `SILENCE_TOKENS`；
3. **③ 角色段（Role Prompt）**：在**助手文字轨**塞入 `<system> 你是一位耐心的银行客服... <system>`，同时助手音频保持静音——让模型“默读”完人设和业务规则；
4. **④ 静音停顿（6 帧 = 480 ms）** → **⑤ 正式接通用户实时通话！**

这里有三个极聪明的工程细节：
- **为什么前缀全程在用户轨塞 440 Hz 正弦波？** 用来明确告诉模型“现在还没到真人开口，只是在读系统初始化”，防止模型把静音误判成用户讲完了而提前抢答；
- **为什么把音色段排在角色段前面？** 论文实验发现前后互换效果一样，但把音色放最前面，同一个音色的 `.pt` 向量缓存就可以被无数个不同客服角色**直接复用前缀**，省去重复编码；
- **长对话不遗忘人设（`PinnedRingKVCache` 的 RoPE 相位平移巧思）**：PersonaPlex 的上下文窗口只有 2,048 帧（163.84 秒）。如果只是简单地把前缀钉在 `0..n-1` 格，聊超 2,048 帧后 `pos_q - pos_k > 2048` 会直接被滑窗掩码裁掉，RoPE 距离也会越界。源码 [`transformer.py#L389-L539`](https://github.com/NVIDIA/personaplex/blob/5eaf65760b25b076478166b62a7b84c44bb81124/moshi/moshi/modules/transformer.py#L389-L539) 的解法非常精妙：
  1. 把 2,048 个槽位劈成两段：**`[0, n)`**（默认 `max_pinned = 512` 帧 = 40.96 s）永久钉死不覆写，**`[n, 2048)`** 做普通 FIFO 环形缓存滚动存对话；
  2. 一旦绕环（`shift = max(0, end - 2048) > 0`），利用 RoPE 旋转矩阵的可加性，每步用 fused kernel (`_reencode_pinned_prefix`) 把备份的原始前缀 `pinned_keys` 统一再旋转一个相位 `shift`（`V` 不含位置信息无需改动），并把前缀逻辑位置标为 `[end - 2048, end - 2048 + n)`——让音色与角色前缀**永远紧贴在当前滑窗最老那帧的正前方**，既不被掩码裁掉，又永远落在训练见过的 `≤ 2047` RoPE 距离内！
  3. **窗口满了确实每 80 ms 都要重旋一次前缀，但代价极小**：代码每次都是拿干净的原始 `pinned_keys` 在 **`float32`** 里一步旋到当前总偏移 `shift`（防止在 BF16 上每步累乘产生精度漂移）；即便按上限 `max_pinned = 512` 算，32 层读写总带宽仅约 **256 MB/步**，还不到读一遍 7B BF16 权重（~14 GB/步）的 **1.8%**（耗时约 0.1–0.3 ms，相对 80 ms 帧预算几乎可忽略），换来的是无需魔改 SDPA 注意力内核，且张量形状全程静态，直接兼容 CUDA Graph。

---

## 4. 跟着一帧 80 ms 音频，走完一次真实推理循环

光看结构图还不够，我们跟着一包从浏览器麦克风发来的声音，走一遍服务端源码（Moshi [`server.py#L119-L148`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/server.py#L119-L148) / [`lm.py#L605-L848`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/models/lm.py#L605-L848)）里的每一步：

1. **攒齐 80 ms 麦克风音频**：浏览器按 20 ms 帧录 Opus（开启回声消除 AEC）发给服务端；服务端解包攒满 **1,920 个采样点（80 ms）**，喂给 `Mimi.encode` 得到用户的 8 个编号，按 `delay=[0,1,1,1,1,1,1,1]` 写进一个极小的环形缓存（Moshi 容量 3 列，PersonaPlex 容量 4 列）。
2. **Temporal 主干走 1 步 + 采文字**：把当前列 17 个编号查表相加，推一步 7B 主干更新 KV，采样本帧文字（默认 `temp=0.7, top_k=25`）。
   - *文字轨怎么表达“保持沉默”还是“准备开口”？* 靠两个特殊符：**`PAD`（ID=3）** 表示“这一拍没新词”（约占英文对话 65% 的帧），**`EPAD`（ID=0）** 表示“沉默结束了，下一拍要吐新词！”。如果你在工程里想**强迫模型立刻开口**，Moshi 可用 `on_text_logits_hook` 把除 `0` 外的所有 logits 置 `-inf`，PersonaPlex 更直接支持 `step(..., text_token=0)` 强塞一个 `EPAD`。
3. **Depth 小脑循环吐音频**：拿到主干隐状态和刚采出的文字，循环预测助手的 8 个音频码（`temp=0.8, top_k=250`）。注意因果细节：**本帧刚进来的用户声音排在助手码之后，所以你刚刚说出口的这句话，主要是在“下一个 80 ms 步”里通过 Temporal 历史来改变模型回应。**
4. **反延迟重组 + 发回浏览器播放**：从环形缓存里按 `r - max_delay + d[k]` 取出齐整的 8 个码本（列 $t$ 语义 + 列 $t+1$ 声学），送给 `Mimi.decode` 还原 1,920 点 PCM，打成 Opus 包回传；文字若不是 `PAD/EPAD` 则发 `0x02` 显示字幕。

### 没有 VAD，插话和停播到底怎么发生的？

这是很多人对 Moshi 的误解点：**Moshi 停嘴不是靠服务端发了一条“停止播放！”的命令，而是靠模型自己“闭嘴”**。
- 当你在助手说话时插嘴，你的声音每 80 ms 持续写进 Temporal 历史；
- 下一拍模型发现你在认真打断（而不是随口“嗯嗯”附和），它的输出分布就会自然切回文字 `PAD` + 解码后接近安静的音频码；
- **关键工程现实**：浏览器端 [`audio-processor.ts`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/client/src/audio-processor.ts#L16-L74) 维护着 **80 ms** 起播阈值 + **10 ms** 附加缓冲（上限 **100 ms**，溢出才丢最老包防卡顿），**没有逐回复 `clear_buffer` 事件**。也就是说，已经排在浏览器队列里的那几十毫秒尾音，仍然会自然播完才彻底安静下来。

<details>
<summary><b>展开查看：Moshi & PersonaPlex 完整词表与特殊控制符 ID 速查表</b></summary>

两者共用**字节级完全一致**的 32,000 词 SentencePiece Unigram 词表（`tokenizer_spm_32k_3.model`，SHA-256 `78d43365...`）。

> **两个新手最常问的词表概念**：
> 1. **什么是 `256 个 byte fallback ID`（ID `4~259`，对应 `<0x00>~<0xFF>`）？**  
>    它是分词器的“防丢字兜底备胎”：遇到词表里没收过的生僻字、汉字或 emoji（比如 `"你"` 的 UTF-8 是 3 字节 `0xE4 0xBD 0xA0`）时，自动拆成原始字节编号而不变成 `<unk>`。正常英文几乎不用 `<0x00>` / `<0x08>` / `<0x09>`，后来的 MoshiRAG / Context Spanning 甚至直接征用了 ID `4 / 12 / 13` 当检索控制符。
> 2. **什么是 `text_initial_token_id = 32000` 与 `initial_token_id = 2048`？**  
>    它们就是**只能往里喂、永远不会被模型预测出来的 `<BOS>` 开场占位符**——文字合法词是 `0~31999`（输出头只有 32,000 类），输入 Embedding 故意多开第 `32000` 行给开场第一步塞进去；音频合法码是 `0~2047`（输出头 2,048 类），输入多开第 `2048` 行（图 1 里的 `INIT_A`）填开场列与声学延迟露出的左边缘空格。区别于 `PAD(3)`（对话进行中这 80 ms 没吐新词，模型自己会预测出来）。

| 名称 | 精确 ID / 数值 | 运行语义 |
| :--- | :--- | :--- |
| `EPAD`（`end_of_text_padding_id`） | **`0`**（复用 SP `<unk>`） | 结束文本填充、预告新词到来；Web 字幕层过滤 |
| `BOS` / `EOS` | **`1`** (`<s>`) / **`2`** (`</s>`) | 仅双说话者离线 TTS 用作分隔；**实时直播服务无遇 `2` 停流分支** |
| `PAD`（`text_padding_token_id`） | **`3`** (`<pad>`) | 对话进行中当前 80 ms 无新词占位（模型会主动预测） |
| `text_initial_token_id` | **`32000`** | 只进不出的文本 `<BOS>` 开场占位（输入表 32,001 行，输出头 32,000 类） |
| 音频码 / `initial_token_id` | **`0–2047`** / **`2048`** | 每本 2,048 类；`2048` 为只进不出的音频开场及 delay 空位占位符 |
| `zero_token_id` / `ungenerated_token_id` | **`-1`** / **`-2`** | `-1` 输出零向量且训练 mask 排除；`-2` 为缓存未填充哨兵 |
| PersonaPlex `SILENCE_TOKENS` | `[948, 243, 1178, 546, 1736, 1030, 1978, 2008]` | 硬编码固定静音 Mimi 码，用于角色段与 pause 的助手静音 |
| PersonaPlex `SINE_TOKENS` | `[430, 1268, 381, 1611, 1095, 1495, 56, 472]` | 硬编码 440 Hz 正弦波 Mimi 码，用于前缀全程占位用户流 |
| PersonaPlex `<system>` | **`[607, 4831, 578]`** | **非独立注册 token**，实际按普通文本分词为 `▁<`、`system`、`>` |

</details>

---

## 5. 怎么训出来的？（先看全貌图，再拆 5 个关键环节）

直接让模型从零学“一边听人说话、一边自己聊天”会完全训不出来。先看下面这张训练总图建立全景：**上（A）是 5 阶段怎么从 1 路一步步长成 17 路，左下（B）是词对齐与伪双轨/真双轨构造，右下（C）是免循环全并行前向与 100:1 Loss 配比**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/01_moshi_training_pipeline.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/01_moshi_training_pipeline.light.png">
    <img alt="Moshi and PersonaPlex 5-Stage Training Pipeline, Dual-Track Data, and Parallel Loss" src="../../assets/deep_dives/01_moshi_training_pipeline.light.png" width="100%">
  </picture>
</p>

### 5.1 通道演进「1 路 → 9 路 → 17 路」：为什么分 5 阶段？（图 A）

1. **Stage 1 · Helium 文本预训练（1 路纯文本，2.1T token，500k 步）**：先训出一个懂常识、会逻辑但“又聋又哑”的 7B 文本大脑。
2. **Stage 2 · Moshi 单轨语音预训练（9 路 = 1 文 + 8 单轨音，700 万小时，1M 步）**：
   - **这一步根本不切 17 路！** 哪怕录音里有多个人聊天也全混在一条音轨里统一转写，先集中火力把 7B 大脑改造成既会听又会说的“单人语音大模型”（同时 50% 步数混入纯文本并用**两套独立 AdamW 优化器状态**防忘智商，声学延迟先放宽到 `d = 2` 让随机初始化的 Depth 容易收敛）。
   - **为什么故意把 `Text delay` 在 `-0.6 s ~ +0.6 s` 随机打乱、并 30% 遮掉文字？** 一箭三雕：
     - **文字提前（`-0.6 s`，练“嘴” / 内置 TTS）**：Moshi 虽然扔掉了外部 TTS，但说话时内部每步都要“看着刚吐出的文字 `W[s]` 实时念出语音码 `A[s]`”，**内置 TTS 能力是它不口不对心的命根子**；
     - **声音提前（`+0.6 s`，练“耳” / ASR）+ 30% 遮文字**：真正对话时**用户麦克风 `U` 永远没有文字**！让模型在没看到字之前先靠纯声音猜出后来的词，才能打通 7B 大脑听懂纯音频的耳朵；
     - **最贵母机一鱼三吃**：Kyutai 拿这同一个 Stage 2 底座另训了一个**文字提前 2 秒的离线多流 TTS 模型**，专门用来给 Stage 5 合成 >20,000 小时高质量双轨对话数据！同时随机抖动还能扛住 Whisper 自动时间戳的一两百毫秒误差。
     - *实证边界*：[Moshi 表 6](https://arxiv.org/html/2410.00037#S5.T6) 明确证实了整套 Inner Monologue 的收益（去掉文本轨后音频模型 NLL 从 `2.77` 恶化到 `3.65`，连续生成长度从 `1,920` 跌到 `602` 字符），但**论文并未单独公布** `-0.6 s` vs `0 / +0.6 s` 或更高 mask 比例的拆项消融。
3. **Stage 3 · 模拟双轨后训练（首次解锁 17 路，100k 步）**：用 PyAnnote 把海量单轨音频硬切成双轨，教会模型分清“哪 8 行是用户、哪 8 行是自己”，同时把 **`Text delay` 锁死为 `0`**、**声学延迟收紧为 `1`**（混 10% 纯文本）。
4. **Stage 4 · Fisher 真实双麦微调（17 路，2,000 小时，10k 步）**：换上真实双人电话录音（8 kHz 经 AudioSR 升频至 24 kHz，随机互换双方身份数据翻倍），真正学会抢话、重叠、笑声和“嗯嗯”附和。
5. **Stage 5 · 合成指令对话微调（17 路，>20,000 小时，30k 步）**：用大模型写口语问答剧本 + 刚才派生的离线多流 TTS 合成干净双轨（固定助手音色、随机用户音色，并对用户轨随机叠加增益、环境噪声、混响与回声模拟真实手机通话），定型成实用语音助手。

### 5.2 什么是双轨格式？Stage 3 伪双轨 vs Stage 4 真双轨（图 B 下）

* **双轨格式** = 通话双方**每人各戴 1 支独立麦克风**，录出两条时长完全一致、时间严格对齐的平行波形——即使两人同时说话，两条音轨也干净不串音（轨 1 编成 8 行助手码 + 1 行助手文字，轨 2 编成 8 行用户码）。
* **为什么 Stage 3 要造“伪双轨”？** 真实双麦电话语料极度稀缺（仅 ~2,000 h），但网上有数百万小时单轨混音播客 `x(t)`。Moshi 用 **PyAnnote** 标出说话人 A/B 的时段，随机抽一人作助手构造 `0/1` 掩码 `m(t)`，一刀切成 **`m·x`（助手轨）** 和 **`(1-m)·x`（用户轨）**（文字轨只留助手的话）。
* **伪双轨的天然破绽**：任意时刻必然一轨有声、另一轨是数学上的**绝对零波形**，永远没有真正重叠插话——所以 Stage 3 只用来低成本学“分轨格式”，必须紧接 Stage 4 真双麦录音补齐重叠和附和。

### 5.3 词级时间戳对齐到 80 ms 网格 & 为什么字幕看起来略快（图 B 上）

* 用 Whisper 拿每个词的开口时刻 $a_i$，换算到 80 ms 格位（$12.5 a_i$）：整行先填满 `PAD(3)`，词起点往右连塞该词的子词，**词前一格插 `EPAD(0)`**（把约占 65% 的沉默结束信号与选词解耦）。
* **线上推理 `text delay = 0`，并没有提前半秒**——但实际看网页 Demo 时字幕往往比尾音略快 160~300 ms，原因是三个叠加效应：① 声学码本身晚 1 帧（80 ms）；② 一个念 400 ms（5 格）的多子词长词，其子词从开口格起每 80 ms 就连吐完了；③ 浏览器音频端有 80~100 ms 起播缓冲，文字包到了则立刻上屏。

### 5.4 免逐帧循环：并行 Teacher Forcing 与 100:1 Loss（图 C）

训练时**不需要**像推理那样逐帧 `for` 循环：
1. 把整个 `[B, 17, T]` 样本做完 `_delay_sequence` 并左插 `V_init`，得到 `delayed_codes [B, 17, T+1]`；
2. **Temporal 一次并行跑完时间轴 `T`**：吃 `[:, :, :-1]`（17 路相加成 `[B, T, 4096]`），一次算出所有帧的 `z` 和 `text_logits`；
3. **Depth 把 `B` 与 `T` 合并成大 Batch `[B·T, K=8/16]`**，一次并行算出所有帧、所有码本的 `audio_logits`。

**为什么语义码本权重是声学码本的 100 倍？** 一帧有 1 个语义码 + 7 个声学码；若等权，7 个声学码会把梯度抢走，导致模型声音清晰却满嘴胡话。Moshi 设 **$\alpha_{\text{sem}} = 100$、$\alpha_{\text{ac}} = 1$**，整体公式为：

$$
\mathcal{L}_{\text{Moshi}} = \frac{1}{T}\sum_{s=0}^{T-1}\left[\mathrm{CE}(\ell_{s,0}, V_{s,0}) + \frac{\sum_{k=1}^{K-1}\alpha_k \mathrm{CE}(\ell_{s,k}, V_{s,k})}{\sum_{k=1}^{K-1}\alpha_k}\right], \qquad \alpha_{\text{sem}} = 100,\;\; \alpha_{\text{ac}} = 1
$$

其中 $\ell_{s,k}$ 是模型在第 $s$ 列（$s = 0, \dots, T-1$）对第 $k$ 路预测的 logits，$V_{s,k}$ 是该列对应的错位真实整数 ID（即源码 `delayed_codes[:, :, 1:]`；声学延迟尾部无对应目标的位置、`INIT_A(2048)` 以及 `zero_token_id(-1)` 在计算交叉熵时均被掩码屏蔽）。

**预训练与后训练的 Loss 主干一致，但通道数、配比与正则策略有明显差异：**

| 目标函数维度 | Stage 2 单轨语音预训练（9 路） | Stage 3–5 双轨后训练 / 微调（17 路） |
| :--- | :--- | :--- |
| **音频路数 & 归一化分母** | 仅 1 路单轨（1 语义 + 7 声学），$\sum\alpha_k = 107$ | 助手 8 路 + 用户 8 路联合预测，$\sum\alpha_k = 214$（注：公开推理版默认仅保留助手 8 路 Depth 头） |
| **纯文本混训与优化器** | **50%** 纯文本 batch（只算标准文本 CE），并用**两套独立 AdamW 状态**保智商 | Stage 3 降至 **10%**，Stage 4–5 降为 **0%** |
| **文本加权与遮蔽** | 音频 batch **30%** 全遮文本；文本 `PAD` CE **×0.5**；文本 Emb/Head LR **×0.75** | 不再随机遮文本（PersonaPlex 进一步对前缀区置 `0`、对话 `PAD` ×0.3、非语义声学 ×0.02） |
| **Delay 设定** | `text delay ∈ [-0.6, +0.6] s` 随机，`acoustic delay = 2` | `text delay = 0` 锁死，`acoustic delay = 1` |

### 5.5 PersonaPlex 如何站在 Moshi 上只用 6 小时微调出换音色 + 人设？

* **数据**：合成客服（105,410 段 / 1,840 h）+ 通用问答（39,322 段 / 410 h）+ 公开版 `7b-v1` 额外混入的 **7,303 段（1,217 h）由大模型回标人设的 Fisher 真电话**，总计 **3,467 h**；
* **前缀屏蔽 Loss**：每条样本开头拼上 Hybrid System Prompt，但**整个前缀区 Loss 权重置 `0`**（模型不需要背诵外部给的提示词，只需看着前缀把后面对话接对）；
* **聚焦话权与内容**：对话区非语义声学权重乘 `0.02`、文本 `PAD` 权重乘 `0.3`——因此论文实验版在 **8×A100 上仅训 6 小时（24,576 步）** 就收敛。

---

## 6. 实测成绩单与 4 个结构性天花板

### Full-Duplex-Bench 实测对照（[PersonaPlex 表 2 & 表 6](https://arxiv.org/html/2602.06053#S4.T6)）

> **怎么读这张表？** `TOR` 是“模型接管话权的比例”：**用户短停顿（Pause）和附和（Backchannel）时越低越好**（别乱抢话）；**正常换人（Smooth Turn Taking）和主动打断（User Interruption）时越高越好**（该接话要接住）。

| 评测维度 | Moshi 基线 | PersonaPlex 实验版 | PersonaPlex 公开权重 (`7b-v1`) |
| :--- | :---: | :---: | :---: |
| **用户短停顿误抢话**（Synth / Candor ↓） | 0.985 / 0.980 | 0.584 / 0.662 | **0.358 / 0.431**（大幅少抢话） |
| **用户附和误抢话 ↓ / 附和频次 ↑ / JSD ↓** | 1.000 / 0.001 / 0.957 | 0.327 / 0.025 / **0.649** | **0.273 / 0.042** / 0.662 |
| **平滑接话**（接管率 ↑ / 延迟 ↓） | 0.941 / 0.265 s | **0.992 / 0.070 s** | 0.908 / 0.170 s |
| **用户打断**（接管率 ↑ / 回答质量 GPT-4o ↑ / 延迟 ↓） | 1.000 / 0.765 / 0.257 s | 1.000 / 4.210 / 0.400 s | 0.950 / **4.290 / 0.240 s** |

- **声音与角色成绩**：PersonaPlex 在 350 项客服人设探针（Service-Duplex-Bench）上角色遵循拿到 **4.48 / 5**（Moshi 仅 1.75，接近 Gemini 4.73），公开版音色相似度（WavLM-TDNN cosine）达 **0.65**（Moshi 0.10）。
- **智商代价**：Moshi 从纯文本 Helium 变成语音模型后，知识问答有明显衰减（WebQ `32.3 → 26.6`，TriviaQA `56.4 → 22.8`，MMLU `54.3 → 49.7`）。

### 这条 80 ms 路线的四个结构死穴（也是后续 2025–2026 新路线诞生的原因）

1. **想加长思考（CoT）或写代码？80 ms 时钟直接卡死**：文字轨每 80 ms 最多吐 1 个 token（物理上限 **12.5 tok/s**），写 512 token 思考至少要硬等 **40.96 秒**，而且写字会直接占掉说话对齐位置！
2. **想加摄像头看视频？序列长度会爆炸**：如果每帧塞进 $m$ 个图像 patch token，Temporal 序列就会瞬间膨胀为 $(1+m)T$，80 ms 的轻快节拍立刻崩溃（所以需要看视频的模型后面大多转向了 [第 02 篇 MiniCPM-o 的 1 s TDM](02_minicpm_o_and_lws.md) 或 [第 03 篇 Thinking Machines 的 200 ms Micro-Turns](03_thinking_machines.md)）。
3. **可无限运行，但属于“固定滑动窗口注意力”会滑动失忆**：Moshi 的 [`RingKVCache`](https://github.com/kyutai-labs/moshi/blob/e6a55d2722a65870ef52a6c9f6ecfc0e90f38362/moshi/moshi/modules/transformer.py#L196-L287) 不是全局 Attention，而是固定容量的**滑动窗口注意力（`0 <= pos_q - pos_k < context`）**——超出 **4 分钟（3,000 帧）** 后新帧按取模原地覆写最老帧、直接丢弃（不压缩、不摘要），因此显存恒定、技术上可无限运行，但超过 4 分钟前的精确人名和细节会彻底遗忘（PersonaPlex 靠上文 `PinnedRingKVCache` + RoPE 相位平移保住开头人设与音色不被冲掉，旧对话仍按 FIFO 淘汰）。
4. **没法直接调外部工具 / 查库**：必须额外改造协议往 80 ms 流里塞外部信息——这正是 [第 06 篇（MoshiRAG / Context Spanning / KAME）](06_async_thinking_and_rag.md) 专门解决的问题。

> **顺带预告：Moshi 和后续 Thinking Machines（第 03 篇）的根本分叉在哪？**  
> 表面看都在做极低延迟语音对话，实际在三个底层决定上完全分道扬镳：① **序列组织**：Moshi 每 80 ms 把 17 路强压成 1 个向量等拍推进，Thinking Machines 用 **200 ms Micro-Turns** 把用户音频、控制符与输出拼成一条变长扁平序列；② **声音建模**：Moshi 依赖冻结编解码器 Mimi（离散码本）+ 独立 Depth 头，Thinking Machines 走 **Encoder-Free** 连续音频直入主干 + 连续 Flow Head；③ **思考与工具分工**：Moshi 靠 12.5 tok/s 同步文字轨硬扛一切，Thinking Machines 直接拆出前台交互模型 + 异步委派 **Background Model** 做长思考和工具调用。详见 [第 03 篇深度拆解](03_thinking_machines.md)。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

把 Moshi 和我们自己的 `nano-live` 摆在一起看，能非常清楚地看到**已经学到了什么**和**还差哪一步**：

| 模块 | `nano-live` 当前实现 | 若向 Moshi 80 ms 真全双工演进要改什么 |
| :--- | :--- | :--- |
| **双轴骨架**（[`model.py#L14-L190`](../../nanolive/model.py#L14-L190)） | **已经对齐！** 12 层 Temporal 主干 + 2 层 `DepthAudioHead` | 保留两级骨架，只需把 Temporal 每步输入改成同时相加「用户音频 + 助手反馈 + 助手文本」 |
| **错位延迟**（[`protocol.py#L55-L78`](../../nanolive/protocol.py#L55-L78)） | `K=4` 阶梯延迟 `[0,1,2,3]`，按输出字符槽推进并用 3 个 `<audio_tail>` 收尾 | 改成按物理 80 ms 帧推进；对接 Mimi 时换成分组延迟（语义 `d=0` + 声学 `d=1`），静音帧也照常走帧 |
| **收发时钟**（[`stream_infer.py#L168-L184`](../../nanolive/stream_infer.py#L168-L184)） | `run()` 先等本轮 `_feed_audio()` 收完才进 `_generate()` | **最核心改造**：把收音拆成常驻环形缓冲，由单一 80 ms tick 协程边读用户帧、边吐助手帧 |
| **硬取消与工具**（[`stream_infer.py#L96-L146`](../../nanolive/stream_infer.py#L96-L146)） | 已有显式 `interrupt()` 协作取消工具 + 清待播队列 | **这是 `nano-live` 比原版 Moshi 更实用的优势**：即使升级成 80 ms 原生全双工，也应保留显式清队列与工具取消，不要退回纯软停播 |
