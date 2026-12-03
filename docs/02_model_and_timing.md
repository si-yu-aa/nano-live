# 第 2 课：延迟错位、双轴模型与增量 KVCache

[← 上一课：声音怎么进出大模型](01_audio_and_codec.md) · [中文首页](../README_CN.md) · [下一课：异步思考、工具与训练 →](03_async_live_and_training.md)

> **承接上一课**：我们已经把输入声音变成了连续向量，把输出声音拆成了每帧 4 个离散码本 `(k0, k1, k2, k3)`。  
> **本课要解决的问题**：一个 Transformer 怎么同时生成“文本流 + 4 路声音码本流”？怎么保证音频流式输入、工具注入时增量 `KVCache` 严丝合缝？  
> **对应源码**：[`nanolive/protocol.py`](../nanolive/protocol.py)、[`nanolive/model.py`](../nanolive/model.py) 与 [`examples/inspect_delay_pattern.py`](../examples/inspect_delay_pattern.py)

---

## 1. 极简 275 词表：为什么用原始 UTF-8 字节？

在 `nanolive/protocol.py` 里，文本与控制通道的词表大小只有 **`VOCAB_SIZE = 275`**：
* **`0..255`**：所有 UTF-8 原始字节（英文 1 字节、中文通常 3 字节、JSON 标点 1 字节），永远不会出现 `<unk>`，也不需要下载外部 BPE 分词器；
* **`256..274`（19 个特殊控制符）**：`<pad>`、`<bos>`、`<eos>`、`<user_audio>`/`</user_audio>`、`<tool_result>`/`</tool_result>`、`<user_interrupt>`/`</user_interrupt>`、`<ack>`/`</ack>`、`<speak>`/`</speak>`、`<think>`/`</think>`、`<async_call>`/`</async_call>`、`<idle>`、`<audio_tail>`。

每个音频码本的词表大小是 **`258`**：`0..255` 为活跃声学码，`256 = AUDIO_PAD`，`257 = AUDIO_SILENCE`（静音）。

---

## 2. RVQ Delay Pattern（四路延迟错位）与 `<audio_tail>`

### 为什么要故意把 4 个码本错开？
回顾第 1 课：RVQ 拆出的 4 路码本天然从粗到细（`k0` 定轮廓，`k1..k3` 补细节）。如果强迫模型在拿到新文字的同一瞬间就一步吐出该帧的全部 4 路码本，细码本 `k1..k3` 看不到下一步趋势，音色容易断层。

借鉴 **Moshi** 和 **Mini-Omni**，我们采用 **Delay Pattern（错位延迟）**：让第 `k` 路码本相对文本流晚 `k` 步起步（`k0` 延迟 0 步、`k1` 延迟 1 步、`k2` 延迟 2 步、`k3` 延迟 3 步）。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/nanolive_timeline.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../assets/nanolive_timeline.light.png">
    <img alt="Synchronized Multi-Stream RVQ Delay and Barge-In Timeline" src="../assets/nanolive_timeline.light.png" width="100%">
  </picture>
</p>

### 用 2 个字节的词 `"Hi"` 看懂错位与收尾
假设 `"Hi"` 对应 2 帧原始码本 `H=(h0,h1,h2,h3)` 与 `i=(i0,i1,i2,i3)`：

```text
步数   文本预测目标    k0    k1    k2    k3   说明
------------------------------------------------------------------
 t=0   <speak>        SIL   SIL   SIL   SIL   刚打开说话标签，尚未出声
 t=1   'H'            h0    SIL   SIL   SIL   ◄ k0 率先起步
 t=2   'i'            i0    h1    SIL   SIL   ◄ k1 晚 1 步跟上
 t=3   <audio_tail>   SIL   i1    h2    SIL   ◄ 收尾第 1 步
 t=4   <audio_tail>   SIL   SIL   i2    h3    ◄ 收尾第 2 步 ──► 帧 H 四路集齐！
 t=5   <audio_tail>   SIL   SIL   SIL   i3    ◄ 收尾第 3 步 ──► 帧 i 四路集齐！
 t=6   </speak>       SIL   SIL   SIL   SIL   发声段干净结束
```

### 对照真实代码输出（强烈建议亲手跑一遍）
运行 `python examples/inspect_delay_pattern.py`，就能直接看到 `<ack>我来查一下。</ack>` 紧接着 `<async_call>` 的真实训练对齐表：

```text
 pos  input             text target         k0   k1   k2   k3  state
  30  </user_audio>     <ack>              SIL  SIL  SIL  SIL  ack
  31  <ack>             0xE6               230  SIL  SIL  SIL  ack
  32  0xE6              0x88               136  219  SIL  SIL  ack
  33  0x88              0x91               145  117   23  SIL  ack
  34  0x91              0xE6               230  154   17  207  ack
 ...
  48  0x80              0x82               130  141  208   80  ack
  49  0x82              <audio_tail>       SIL    7  169  200  ack
  50  <audio_tail>      <audio_tail>       SIL  SIL  131  225  ack
  51  <audio_tail>      <audio_tail>       SIL  SIL  SIL   59  ack
  52  <audio_tail>      </ack>             SIL  SIL  SIL  SIL  ack
  53  </ack>            <async_call>       SIL  SIL  SIL  SIL  async_call
```

一眼就能记住两个铁律：
1. **为什么发声段末尾总有 3 个 `<audio_tail>`？** 因为 `k3` 比 `k0` 滞后 `K - 1 = 3` 步，必须多走 3 个占位步把最后一帧还在管道里的 `k1, k2, k3` 冲刷出来，再闭合 `</ack>` 或 `</speak>`。
2. **发声段之外全标 `SIL`**：进入 `<async_call>` 或 `<think>` 的第一步起，4 路音频目标全部变成 `SIL`（`AUDIO_SILENCE`），确保思考时绝不漏音。

---

## 3. 一个模型、两条轴：时间主干 + 深度音频头

如果用 4 个互不沟通的线性头直接从主干隐状态 `h_t` 并行预测 `(c0, c1, c2, c3)`，4 路码本彼此看不见对方刚刚选了什么，声学一致性会变差。

参考 **RQ-Transformer** 与 **Moshi**，`nanolive/model.py` 将生成分解为两条正交的轴：

### 轴 1：时间主干（Temporal `Transformer`）
沿着对话时间步 `t = 0, 1, 2, ...` 推进，采用主流现代小模型结构（`small` 整模型共 **20,984,192 ≈ 21.0M** 参数，其中 12 层时间主干含末端 RMSNorm 占 **19,473,792 ≈ 19.5M** 参数，宽度 384）：
* **多模态混排**：训练时在 `<user_audio>...</user_audio>` 区间用 `audio_positions` 把占位 `<pad>` 的 Embedding 替换为 `AudioAdapter(mel)` 输出的连续向量；推理时直接传入 `audio_embeds` 做多位置预填。声音向量和文本 Token 共享同一套位置与注意力。
* **RoPE（旋转位置编码）**：按绝对位置旋转 Q/K，推理增量续写时从 `cache.length` 继续递增。
* **GQA（分组查询注意力）**：`small` 用 6 个 Query 头共享 3 组 KV 头，将 `KVCache` 体积减半。
* **SwiGLU + Pre-RMSNorm**：门控前馈 `down(silu(gate) * value)` + 残差前 RMSNorm。

### 轴 2：深度音频头（2 层因果 `DepthAudioHead`）
停在**单个时间步 `t`** 内部，使用共享的 2 层因果 Transformer（`depth_dim = 128`、4Q / 4KV 头、`d_head = 32`、FFN 宽 256）、可学习深度位置向量与 4 路独立 readout 投影，沿着码本深度 `k = 0 → 1 → 2 → 3` 走 4 步：

```text
条件向量 cond = Linear([h_t ; emb(y_t)])
               │
               ├──► k=0：输入 cond + pos[0] + 0         ──► 2层因果 Transformer ──► readout[0] ──► c0
               ├──► k=1：输入 cond + pos[1] + emb(c0)   ──► 2层因果 Transformer ──► readout[1] ──► c1
               ├──► k=2：输入 cond + pos[2] + emb(c1)   ──► 2层因果 Transformer ──► readout[2] ──► c2
               └──► k=3：输入 cond + pos[3] + emb(c2)   ──► 2层因果 Transformer ──► readout[3] ──► c3
```

* **训练时**：用目标文本 Token 的 Embedding 做条件，通过 Teacher Forcing 一次性把 `(c0, c1, c2)` 喂给深度头，并行算出 `[B, T, 4, 258]` 的全部 Logits；
* **推理时**：先由主干和文本头在协议允许集合内贪心选出 `y_t`；若处于发声段的 payload 或尾步，再按 `k=0..3` 顺序为活跃延迟槽贪心生成音频码（非活跃槽直接填 `AUDIO_SILENCE`），最后把 `y_t` 预填回时间主干推进下一步。注意同一时刻生成的 `k0..k3` 位于延迟表的同一行，收齐一帧完整 PCM 需要跨 `K=4` 个时间步。

---

## 4. 增量 `KVCache`：为什么流式块预填与整段前向必须数值等价？

在实时 Live 会话里，模型不会只在开头预填一次 Prompt——**整个会话中途会反复穿插三类操作**：
1. 用户说话时，每 80 ms 塞进来一块 **4 个连续音频向量**（多位置 Prefill）；
2. 模型自回归生成时，每次吐出 **1 个文本/控制 Token**（单位置 Decode）；
3. 后台工具完成或用户突然打断时，一次性塞进来一整段 **`<tool_result>` 或新的 `<user_audio>`**（多位置 Prefill）。

`nanolive/model.py` 里 `Transformer.forward()` 对三种情况的注意力掩码处理极为清晰：
* **无缓存或空缓存 + 多位置**（`mask is None and steps > 1`）：传入 `is_causal=True` 给 `scaled_dot_product_attention`（由 PyTorch SDPA 后端按硬件选择合适内核）；
* **已有缓存 + 单位置**（`steps == 1` 自回归解码）：单个 Query 可见全部历史 Key 及自身，`mask = None, is_causal=False`；
* **已有缓存 + 多位置**（流式音频块 / 工具结果预填）：构造下三角右对齐布尔掩码 `key_pos <= query_pos`，既访问全部历史缓存，又屏蔽当前块里的未来位置。

在 [`tests/test_nanolive.py`](../tests/test_nanolive.py) 里，`test_fp32_cache_equivalence_with_audio_and_tool_chunk` 将分块音频、文本、工具结果预填与单步解码混跑，与整段一次性前向在 FP32 下按 `atol=1e-4, rtol=0` 严格比对 `hidden`、`logits_text` 与 `logits_audio`。

---

### 留给下一课的问题

现在模型已经具备了“流式听、双轴并行说、随时增量插内容进缓存”的全部结构能力。  
**下一个核心难题来了**：怎么设计交互协议、训练数据、损失函数和异步运行时，让模型自己学会**“遇到简单题直答、遇到难题先安抚再后台静默思考并调非阻塞工具、中途被打断立刻弃旧迎新”**？

👉 继续阅读：**[第 3 课：后台思考、非阻塞工具、打断与训练](03_async_live_and_training.md)**
