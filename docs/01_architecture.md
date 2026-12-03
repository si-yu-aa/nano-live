# 第一课：模型架构与音频时序完全拆解

[中文首页](../README_CN.md) · [English README](../README.md) · [第二课：训练与评估](02_training_and_eval.md) · [第三课：Stage 2 真人语音](03_stage2_real_speech.md)

这份文档按**数据流经模型的真实顺序**，把 `protocol.py`、`codec.py`、`model.py` 和 `stream_infer.py` 里的每一层张量变化讲透。每个小节都遵循**「先建立直觉 → 再看数学/张量形状 → 最后对照源码」**的节奏。

---

## 1. 词表与状态协议（`nanolive/protocol.py`）

### 为什么选“原始字节 + 控制符”而不是 BPE？
教学项目最大的敌人是“还没看到模型，先被 Tokenizer 配置绕晕”。`nano-live` 的词表只有 **275 个 Token**：
* **`0..255`**：所有原始 UTF-8 字节——不管是英文 `"Tokyo"`、中文 `"东京"`（UTF-8 占 6 个字节），还是 JSON `{"name":"get_weather"}`，都能无损编码、永远不会出现 `<unk>`。
* **`256..274`（共 19 个特殊控制符）**：把整个 Live 对话的状态机直接编进词表：

| 类别 | 控制符 | 训练时是否算 Loss | 音频头目标 | 直观作用 |
| :--- | :--- | :--- | :--- | :--- |
| 基础帧 | `<pad>`, `<bos>`, `<eos>` | 否（外部/占位） | 忽略 / 静音 | 批处理补齐与序列起点 |
| 外部注入 | `<user_audio>...</user_audio>`, `<tool_result>...</tool_result>`, `<user_interrupt>...</user_interrupt>` | **否（全标 `-100`）** | 忽略 (`-100`) | 外部世界塞进来的声音或工具结果，模型只读不学生成 |
| 发声段 | `<ack>...</ack>`, `<speak>...</speak>` | **是** | **活跃音频码 (`0..255`)** | 模型要“张嘴说话”的区间 |
| 静默段 | `<async_call>...</async_call>`, `<think>...</think>` | **是** | **强制静音 (`AUDIO_SILENCE=257`)** | 模型要“闭嘴干活/思考”的区间 |
| 时序控制 | `<audio_tail>`, `<idle>` | **是** | 尾音冲刷 / 静音 | 收齐最后几路延迟码本；宣告整轮会话彻底完成 |

### 四路 RVQ 延迟错位（Delay Pattern）精确展开

在 `nanolive/protocol.py` 里，音频有 `K = 4` 个码本，每个码本词表大小是 `258`（`0..255` 为活跃声学码，`256 = AUDIO_PAD`，`257 = AUDIO_SILENCE`）。

假设模型要说出 2 个字节的词 `"Hi"`（对应 2 帧原始声学码 `H = (h0, h1, h2, h3)` 和 `i = (i0, i1, i2, i3)`）。经过 `segment_tokens("speak", "Hi")` 和 `apply_delay_pattern()` 后，它在时间轴上长这样：

```text
步数   文本预测目标    k0    k1    k2    k3   说明
------------------------------------------------------------------
 t=0   <speak>        SIL   SIL   SIL   SIL   准备开口，尚未发声
 t=1   'H'            h0    SIL   SIL   SIL   帧 H 的 k0 率先起步
 t=2   'i'            i0    h1    SIL   SIL   帧 i 的 k0 与帧 H 的 k1 并行
 t=3   <audio_tail>   SIL   i1    h2    SIL   收尾第 1 步
 t=4   <audio_tail>   SIL   SIL   i2    h3    收尾第 2 步 ──► 至此帧 H 四路集齐，可解码出波形！
 t=5   <audio_tail>   SIL   SIL   SIL   i3    收尾第 3 步 ──► 至此帧 i 四路集齐，可解码出波形！
 t=6   </speak>       SIL   SIL   SIL   SIL   发声段干净结束
```

> **动手验证**：运行 `python examples/inspect_delay_pattern.py`，终端会打印一条完整样本的逐行表格，对照这张示意图就能一眼看穿。

---

## 2. 声音怎么流式进出模型（`nanolive/codec.py`）

### 输入侧：为什么流式分块 STFT 必须留一块“历史尾巴”？
我们的输入是 16 kHz 单声道 PCM，每 **80 ms（1,280 个采样点）** 切一块送进 `AudioFrontend.step()`：
* 每次短时傅里叶变换（STFT）窗口 `n_fft = 512`、步长 `hop = 80`（5 ms）。
* 要让第 1 块结束、第 2 块进来时算出的频谱和“把整段音频拼在一起一次性算”**完全一模一样**，就必须把上一块末尾的 `n_fft - hop = 432` 个历史采样点存进 `state`，下一块到来时拼在前面。
* 每块 1,280 个采样点正好产出 `1280 / 80 = 16` 帧、每帧 `64` 维的 log-Mel 频谱图。

### 为什么 `AudioAdapter` 故意不用 padding、卷积核恰好等于步长？
看 `nanolive/model.py` 里的 `AudioAdapter`：
```python
self.conv = nn.Sequential(
    nn.Conv1d(N_MELS, dim, kernel_size=2, stride=2),
    nn.GELU(),
    nn.Conv1d(dim, dim, kernel_size=2, stride=2),
)
```
这是一个非常巧妙的工程细节：两层**无重叠（kernel=2, stride=2）**的 `Conv1d` 合起来感受野正好是 **4 帧**、步幅也是 **4 帧**！
* 每块 16 帧 Mel 刚好切成 4 个互不干扰的窗口 → 输出 **4 个连续 Embedding**；
* 因为块与块之间零跨越，**流式逐块送进 `AudioAdapter` 再拼接，与训练时整段批处理在数学上完全等价**，不需要额外维护卷积缓存！

### 为什么输入走连续 Mel 编码器，输出才走离散 Codec？

`nano-live` 采用与 **Mini-Omni / Qwen-Omni / Freeze-Omni** 一致的**「连续进、离散出」**非对称路线：
* **输入（听）**：`AudioFrontend + AudioAdapter` 是**连续特征编码器**，直接产出浮点向量送进 Transformer，避免离散量化造成的信息损失；
* **输出（说）**：大模型通过 `DepthAudioHead` 预测离散 RVQ 整数（便于 Cross-Entropy 分类训练），再由 **Codec 的解码器（Decoder）** 还原回声波。Codec 自身的 **编码器（Encoder）** 则负责在构造训练数据时，把目标回复声音压成离散整数标签。（而 **Moshi** 走的是对称路线，输入输出共用 Mimi Codec 的离散码本。）

### 真实 Neural Audio Codec 与 RVQ 的三段式结构

```text
原始声波 (16,000 采样点/秒)
   │
   ▼  [Encoder 卷积网络] ──► 压成低帧率连续特征向量 z (例如每 80 ms 一个向量)
   │
   ▼  [RVQ 残差向量量化层] ──► K 本可学习词典 (nn.Embedding) 逐层逼近并扣减残差：
   │     k0 查表得 q0 ──► 残差 r1 = z - q0
   │     k1 查表得 q1 ──► 残差 r2 = r1 - q1
   │     k2 查表得 q2 ──► 残差 r3 = r2 - q2
   │     k3 查表得 q3 ──► 最终近似 z_hat = q0 + q1 + q2 + q3
   │     输出：4 个小整数 ID (c0, c1, c2, c3) ──► 交给大模型做自回归预测！
   │
   ▼  [Decoder 卷积网络] ──► 把查表相加还原的 z_hat 变回连续声波
```

要点只有三条：
1. **Codec 是编解码器**：前半段把连续声波“分词”成离散整数，后半段把离散整数“合成”回声音。
2. **RVQ 本质是可学习的查表压缩层**：不是深层 Attention，而是 `K` 本随网络端到端学出来的标准向量字典；之所以要分层扣残差，是因为单本小词典保真度太差、单本大词典 Softmax 训不动，而 `K` 本 256 词条的小字典串联起来就能组合出 `256^4 ≈ 42.9 亿` 种状态。
3. **天然从粗到细**：第 0 层 `k0` 吃掉信号主干，后续 `k1..k3` 逐层修补细节——这也正是 **Delay Pattern** 必须让 `k0` 先出、`k1..k3` 依次滞后的根本原因。

### 输出侧：`ToyRVQCodec` 到底合成了什么声音？
`ToyRVQCodec` 把每个 UTF-8 字节确定性地映射成 4 个 `0..255` 整数，分别控制：
* `k0`：基频（Pitch，95 Hz 起步的 12 阶谐波）；
* `k1` / `k2`：第一、第二共振峰频率（Formant 1 / 2，模拟不同元音的声道过滤）；
* `k3`：振幅包络（Envelope，搭配平方根 Hann 窗消除拼接咔嗒声）。

每帧 `320` 个采样点（20 ms），静音帧 `AUDIO_SILENCE` 直接乘 `0` 变静默。这样生成的 `.wav` 是真正可播放、带音高与音色起伏的合成波形；并且因为继承自抽象基类 `BaseAudioCodec`，Stage 2 换成真实 `SNAC` 时核心训练/推理代码几乎不用动。

---

## 3. 时间主干 + 增量 `KVCache`（`nanolive/model.py`）

`NanoLiveModel` 的主干是一套现代精简版 Decoder-only Transformer（`small` 配置为 12 层、宽度 384、21.0M 参数）：

* **多模态无缝混排**：训练时，用户语音在序列里先用 `<pad>` 占位，前向传播时按 `audio_positions` 把这些位置直接替换成 `AudioAdapter(mel)` 输出的连续向量；推理时直接把连续向量传给 `forward(audio_embeds=..., cache=...)` 做增量预填。**语音向量、文字 Token、工具结果共享同一条位置编号与注意力机制。**
* **RoPE + GQA + SwiGLU + RMSNorm**：
  * **RoPE** 从 `cache.length` 接着递增绝对位置，确保中途插入工具结果或打断语音后，相对位置关系依然严丝合缝；
  * **GQA**（`small` 为 6 个 Query 头共享 3 个 KV 头）将 `KVCache` 显存直接砍半；
  * **SwiGLU** 与 **Pre-RMSNorm** 让 21M 小模型收敛更稳定。
* **增量 `KVCache` 的注意力掩码细节**：
  * 缓存为空、整段前向（训练）：走 PyTorch 融合因果内核（`is_causal=True`）；
  * 缓存非空、单步自回归解码（`steps == 1`）：单个 Query 看得到所有历史 Key，不需要额外 Mask；
  * 缓存非空、多 Token 块预填（如注入 4 个音频向量或一整段 `<tool_result>`）：构造下三角右对齐布尔掩码 `key_pos <= query_pos`，既看到全部历史，又不偷看当前块里的未来位置。

> **铁律保障**：`tests/test_nanolive.py` 中的 `test_fp32_cache_equivalence_with_audio_and_tool_chunk` 把“混合流式音频块 + 文本 + 工具结果预填 + 单步解码”的增量结果与一次性整段前向逐元素对比，确保在 FP32 下误差严格小于 `1e-4`。

---

## 4. 两层因果 `DepthAudioHead`（RQ-Transformer 风格）

在时间步 `t`，主干产出隐状态 `h_t`，文本头选出当前 Token `y_t`。接下来如何产出 4 个音频码本 `(c0, c1, c2, c3)`？

```text
条件向量 cond = Linear([h_t ; emb(y_t)])
               │
               ├──► 深度 k=0：输入 cond + pos[0] + 0         ──► 2层因果 Transformer ──► readout[0] ──► c0
               ├──► 深度 k=1：输入 cond + pos[1] + emb(c0)   ──► 2层因果 Transformer ──► readout[1] ──► c1
               ├──► 深度 k=2：输入 cond + pos[2] + emb(c1)   ──► 2层因果 Transformer ──► readout[2] ──► c2
               └──► 深度 k=3：输入 cond + pos[3] + emb(c2)   ──► 2层因果 Transformer ──► readout[3] ──► c3
```

* **训练时**：用 Teacher Forcing 一次性把 `(c0, c1, c2)` 喂进去，并行算出全部 4 路 logits `(B, T, 4, 258)`，GPU 利用率拉满。
* **推理时**：按 `k = 0 → 1 → 2 → 3` 串行采样 4 步（因为只有 2 层极窄宽度 `depth_dim=128`，耗时微秒级），且只有当前延迟窗口里处于激活态的槽位才采样活跃码，其余直接填 `AUDIO_SILENCE`。

---

## 5. `LiveSession` 如何把异步工具和打断串成活系统（`nanolive/stream_infer.py`）

推理运行时围绕一个单协程 `asyncio` 事件循环运转，生命周期与 **Gemini Live API** 保持一致：

1. **状态切换**：`run(pcm)` 启动时 `interaction_status` 从 `IDLE` 切为 `IN_PROGRESS`；
2. **非阻塞工具并发**：一旦生成完 `</async_call>`，解析 JSON 并立即用 `asyncio.create_task()` 派发后台工具，主循环**完全不阻塞**，立刻接着生成 `<think>`；工具完成时通过事件唤醒循环，在协议边界把 `<tool_result>...</tool_result>` 一次性写入同一个 `KVCache`；
3. **随时打断（Barge-in）与回滚安全**：任何时候调用 `session.interrupt(new_pcm)`，主循环立即：
   * `cancel()` 所有仍在跑的后台工具任务（防止旧结果污染新对话）；
   * 清空尚未播放的 PCM 队列，并精准截断正在播的那一帧，只保留已真正播出的部分；
   * 往当前 `KVCache` 写入 `<user_interrupt><user_audio>新语音</user_audio></user_interrupt>`，重置本轮局部状态机，让模型顺畅转向新需求；
4. **安全收尾**：模型吐出 `<idle>` 且音频播放队列全部排空后，`interaction_status` 才回到 `IDLE`。

继续阅读下一课：👉 **[第二课：数据构造、损失掩码与评估指标](02_training_and_eval.md)**
