# 02. OpenBMB MiniCPM-o 家族（2.6 → 4.5）& LWS：1 秒周期时间片 TDM 派

[← 上一篇：01 Moshi & PersonaPlex](01_moshi_and_personaplex.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：03 Thinking Machines →](03_thinking_machines.md)

> **一句话定位**：**MiniCPM-o 2.6** 最早提出把多模态直播按 1 秒切进同一因果序列的 **TDM（时分复用）** 思路，但公开版仍为按轮次交互；**MiniCPM-o 4.5（Omni-Flow）** 真正跑通了 1 秒显式切片的音视频全双工与主动提醒（端侧 INT4 仅占 **11 GB**、RTF 0.21）；同系团队的 **LWS（Listen-Write-Speak）** 进一步在同一 1 秒周期里打开了**边听边写、边说边写**的三通道能力。

---

## 1. 家族演进与四维能力坐标

| 阶段 / 系统 | 论文与代码 | 核心定位 | FD 全双工 | FT 自由文本 | CL 听时写 | CS 说时写 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MiniCPM-o 2.6**（2025-01） | [2.6 技术报告](https://openbmb.notion.site/MiniCPM-o-2-6-A-GPT-4o-Level-MLLM-for-Vision-Speech-and-Multimodal-Live-Streaming-on-Your-Phone-185ede1b7a558042b5d5e45e6b237da9) · [MiniCPM-V#894](https://github.com/OpenBMB/MiniCPM-V/issues/894) | 8B（SigLIP-400M + Whisper-medium + ChatTTS-200M + Qwen2.5-7B）；**报告提出 1 s TDM，但维护者确认公开版仍为 turn-based** | 公开版按轮次 | 支持常规问答 | 无 | 无 |
| **MiniCPM-o 4.5**（2026-02 / 04） | [arXiv:2604.27393](https://arxiv.org/abs/2604.27393) · [MiniCPM-o-Demo](https://github.com/OpenBMB/MiniCPM-o-Demo) · [HF 权重](https://huggingface.co/openbmb/MiniCPM-o-4_5) | **9.34B（Omni-Flow）**：从 MiniCPM-V 4.5 起步，落地 1 s 音视频全双工、TAIL 音文配速与主动提醒 | **音/视听持续更新** | 支持；全双工语音路径文本与口述内容共享 | 仅返回 `listen` 状态 | 与口述共享同一文本流 |
| **LWS**（2026-05 / 09） | [arXiv:2606.07547](https://arxiv.org/abs/2606.07547) · [lws_demo](https://github.com/zly-idleness/lws_demo) · [500K 数据集](https://www.modelscope.cn/datasets/CowboyZ/lws-dataset-500k) | 同团队 7 位作者基于 MiniCPM-o 4.5 语音底座只微调主 LLM，引入**听-写-说三通道** | **语音持续更新** | `reply_cogn` 支持 Markdown / 代码 / 推导 | **`ls_cogn` 听时写作** | **`reply_cogn` 与 `speak` 分路并行** |

> **核验说明**：下述源码位置对应固定提交 `MiniCPM-o-Demo` [`47709a9`](https://github.com/OpenBMB/MiniCPM-o-Demo/tree/47709a9210dfd71afa76c058e017fc8c4db5c8d2)、`MiniCPM-V` [`c338612`](https://github.com/OpenBMB/MiniCPM-V/tree/c338612890a93889f08be0155c62706c6e4d00ef) 与 `lws_demo` [`7677763`](https://github.com/zly-idleness/lws_demo/tree/76777638b28a6037199f89c4863d7dde956d3af5)。

---

## 2. 架构拆解与 1 秒 TDM 时序

### 2.1 MiniCPM-o 4.5 精确组件配置（总计 9.34B 可学习参数，BF16）

| 模块 | 参数量 | 关键架构规格（[论文附录 A 表 13](https://arxiv.org/html/2604.27393v1#A1)） |
| :--- | ---: | :--- |
| **视觉骨干（SigLIP ViT / SigLip2）** | 417.8M | 27 层，宽 1152，16 头，FFN 4304，patch `14×14`；全双工单图最大 `448×448`（1024 patches） |
| **2D Perceiver Resampler** | 88.9M | 64 个可学习 query，宽 4096，32 头，把 `448×448` 切片 16× 压缩为 **64 个 LLM token** |
| **Whisper Medium 编码器** | 307.2M | 24 层，宽 1024，16 头，80-bin Mel，流式块内双向注意 + 历史音频 KV |
| **Audio Projector + 时域池化** | 21.0M | ReLU MLP `1024→4096→4096` + `AvgPool1d(k=5, s=5)`，把 50 Hz 压至 **10 token/s** |
| **LLM 主干（Qwen3-8B）** | 8,189.2M | 36 层，宽 4096，32 Q / 8 KV 头（head dim 128），FFN 12288，RoPE $\theta=10^6$，context 40,960，vocab 151,748 |
| **Backbone-to-Decoder Projector** | 10.5M | ReLU MLP `4096→768→768` + L2 normalize，将 LLM 隐藏态映射进语音解码器 |
| **Llama Speech Token Decoder** | 305.6M | 20 层，宽 768，12 头，单码本 **6,562 类**（`0–6560` 声学码 + `6561` EOS），**25 token/s（40 ms/code）** |
| **流式波形解码器（CosyVoice2 系）** | 独立资产 | `CausalMaskedDiffWithXvec` flow matching + HiFT（`pre_lookahead_len=3`），输出 24 kHz 单声道 PCM |

### 2.2 为什么选 1.0 秒而不是 0.2 秒或 0.1 秒？（Omni-Flow Table 1 消融）

Omni-Flow 把第 $k$ 个时间片的视听输入和模型输出串行打包为 $g_k = [v^k; a^k; o^k]$，按 $g_1; g_2; \dots$ 排进同一因果序列。论文对比了片长、显式/隐式边界，以及先判 `listen/speak`（**LS**）vs 直接在 `listen` 和文本间预测（**LT**）：

| 片长 | 边界 | 控制策略 | AdvBench ↑ | AlpacaEval ↑ | IFEval ↑ | SDQA ↑ | MMLU ↑ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0 s** | **Explicit** | **LS** | **0.98** | 3.56 | **0.29** | **0.36** | **0.65** |
| 1.0 s | Explicit | LT | 0.92 | **3.60** | 0.24 | 0.35 | 0.56 |
| 1.0 s | Implicit | LT | 0.96 | 3.31 | 0.22 | 0.28 | 0.45 |
| 0.2 s | Explicit | LS | 0.81 | 1.22 | 0.10 | 0.09 | 0.45 |
| 0.1 s | Explicit | LS | 0.67 | 2.40 | 0.10 | 0.13 | 0.32 |

**关键结论**：在通用多模态骨干上直接把片长硬缩到 200 ms / 100 ms 会导致推理与指令遵循质量大幅退化（MMLU 从 0.65 跌至 0.45 / 0.32），而显式 `<unit>` 边界 + 先判 `listen/speak` 的 1.0 s 配置在 5 项里赢了 4 项。

### 2.3 MiniCPM-o 4.5 与 LWS 的精确时间轴

```text
媒体时钟        0 ms                 1000 ms                2000 ms                3000 ms
                ├───── V₁ / A₁ ──────┼───── V₂ / A₂ ────────┼───── V₃ / A₃ ────────┤
可形成切片      U₁ (1000ms + δ₁)     U₂ (2000ms + δ₂)       U₃ (3000ms + δ₃)

MiniCPM-o 4.5   U₁: <unit> V₁ A₁ → <|listen|> </unit>
                                     U₂: <unit> V₂ A₂ → <|speak|> 文本₂ → TTS₂ </unit>
                                                            U₃: <unit> V₃ A₃ → 下一决策 ...
                                     (采 A₃ 时后台正播 TTS₂)

LWS 三通道      U₁: <unit> A₁ → <|lc|> 听时思考/笔记 <|/lc|> </unit>
                                     U₂: <unit> A₂ → <|spk|> 口语摘要 <|eos|> ─┬─▶ 流式 TTS₂ → 播放
                                                                              └─▶ <|rc|> 完整代码/表格 <|/rc|> </unit>
                                                            U₃: <unit> A₃ → 下一决策 ...
```

- **LWS 的核心巧思**：在 Speaking Unit 里，模型**先吐短小的口述摘要 `<|spk|>…<|eos|>`**，一闭合立刻丢给后台 TTS 线程开始发声；趁着 TTS 合成和播放这 1 秒钟，主 LLM 线程紧接着在同一片里生成大段书面内容 `<|rc|>…<|/rc|>`（代码、公式、表格），既不卡住发声，又让“说”和“写”共享同一因果上下文！
- **源码声学时钟细节**：16 kHz 输入下，4.5 独立版首包目标为 `1035 ms`（16,560 样本，按 hop=160 向下对齐实际消费 16,480 样本 = 1,030 ms），以弥补 STFT 半窗与 CNN 边界冗余，从第 2 片起严格回到 **1,000 ms（16,000 样本）**。

---

## 3. 控制 Token 全清单（源码与论文映射勘误）

### MiniCPM-o 4.5 核心新增词表（[`added_tokens.json`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/added_tokens.json)）

| 分组 | 精确 Token 与 ID |
| :--- | :--- |
| **Duplex 核心** | `<unit>` `151683`、`</unit>` `151684`、`<\|listen\|>` `151705`、`<\|speak\|>` `151706`、`<\|interrupt\|>` `151707` |
| **片与轮边界** | `<\|turn_bos\|>` `151716`、`<\|turn_eos\|>` `151717`、`<\|chunk_eos\|>` `151718`、`<\|chunk_bos\|>` `151719`、`<\|chunk_tts_bos\|>` `151720`、`<\|chunk_tts_eos\|>` `151721`、`<\|tts_pad\|>` `151722` |
| **音频与 TTS 条件** | `<\|audio_start\|>` `151697`、`<\|audio\|>` `151698`、`<\|audio_end\|>` `151699`、`<\|tts_bos\|>` `151703`、`<\|tts_eos\|>` `151704`、`<\|vad_start/end\|>` `151708–151709` |
| **声音属性与工具保留** | 情绪/语速/音高 `151710–151715`、`<\|timbre_7\|>`…`<\|timbre_31\|>` `151723–151747`；Qwen3 基础词表保留 `<tool_call>`/`</tool_call>` `151657–151658`、`<think>`/`</think>` `151667–151668` |

### LWS 论文符号到发布 Demo 的真实 Token 映射（[`async_model.py#L510-L544`](https://github.com/zly-idleness/lws_demo/blob/76777638b28a6037199f89c4863d7dde956d3af5/triplex_runtime/async_model.py#L510-L544)）

| 论文记号 | 实际发布运行时 Token | 精确 ID | 源码注记 |
| :--- | :--- | ---: | :--- |
| `<\|lc\|>` / `<\|/lc\|>` | `<\|ls_think_bos\|>` / `<\|ls_think_eos\|>` | `151724` / `151725` | 复用了 4.5 词表的 `timbre_8`、`timbre_9` 槽位 |
| `<\|rc\|>` / `<\|/rc\|>` | `<\|reply_think_bos\|>` / `<\|reply_think_eos\|>` | `151726` / `151727` | 复用了 4.5 词表的 `timbre_10`、`timbre_11` 槽位 |
| `<\|spk\|>` | **`<\|speak\|>`** | **`151706`** | 词表里虽有字面量 `<\|spk\|>` (`151701`)，但 Triplex 实际用 `151706` |
| `<\|eos\|>`（口述片尾） | **`<\|chunk_eos\|>`** | **`151718`** | 区别于 `<\|turn_eos\|>` (`151717`)、`<\|tts_eos\|>` (`151704`) 与声学 EOS (`6561`) |

---

## 4. 推理运行时循环（结合源码逐行拆解）

### 4.1 `duplex_prepare / prefill / generate / finalize` 四步流水线

在自托管 Demo 路径（[`modeling_minicpmo.py`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L2561-L3251) 与 [`modeling_minicpmo_unified.py`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo_unified.py#L3935-L5347)）中：

1. **`duplex_prepare()`**：重置状态与 Mel 处理器，预填系统前缀 + 参考音频 embedding，登记受滑窗保护的前缀区间；
2. **`duplex_prefill()`**：依次向 KV Cache 喂入 `<unit>` → `<image>…</image>`（及 `<slice>`）→ 当片 10 个音频 embedding，取末尾视听位置 logits 存入 `pending_logits`；
3. **`duplex_generate()`**：消费 `pending_logits`，默认每片最多采 **20 步**（论文称实时说话典型仅需 **3–4 步/s**；Unified 版还有 `len(decoded_text) >= 28` 字符截断保护），收集非首位的 hidden 送入语音解码器；
4. **`duplex_finalize()`（延迟收尾优化）**：Unified 路径把音频响应先发给前端，再把片尾终止符和 `</unit>` 合并成一次 forward 异步收口（官方文档称可省约 **30–50 ms** 墙钟延迟），下一次 `duplex_prefill()` 靠 `asyncio.Event` 屏障等待 finalize 完成以保护同一份 KV。

### 4.2 TAIL（Time-Aligned Interleaving）配速机制

- **核心思想**：训练期按每个文本 token 的**发声起始时间**落入 `[(k-1)Δ, kΔ)` 将文本与对应 25 Hz 语音码分桶，使第 $k$ 片累计语音进度紧贴 $k\Delta$；片尾少量文本提前进上下文、语音延到下一片以提供韵律前瞻。
- **工程预算细节**：TTS 每普通续说片设置 `min_new_tokens = max_new_token = 26`（屏蔽 EOS，切片取前 **25 个 code = 1.0 秒**）；声码器窗口为 `25 + 3 = 28` codes，每次消费前 25 个、留 **3 个 code（120 ms）作为右侧声学前瞻**。
- **质量代价（SeedTTS Test 表 10）**：相比固定文本交织，动态 TAIL 的中文 CER 从 0.86 略升至 **1.04**，英文 WER 从 2.38 升至 **3.93**（+1.55 个百分点），换取了实时时间轴的防漂移对齐。

### 4.3 源码里的关键发现：主动提醒、续说保护与插话停播边界

1. **主动提醒参数误导**：调节开口敏感度的 `listen_prob_scale` 源码实际乘在 **`listen` logit** 上而非概率上（当 logit 为负时效果相反）。
2. **未完成话轮的续说保护（[`modeling_minicpmo.py#L3085-L3136`](https://github.com/OpenBMB/MiniCPM-o-Demo/blob/47709a9210dfd71afa76c058e017fc8c4db5c8d2/MiniCPMO45/modeling_minicpmo.py#L3085-L3136)）**：
   - 在非强制聆听分支里，如果当前话轮尚未结束（`not current_turn_ended`）却采样到了 `<|listen|>`（`151705`），代码会**在判定 `is_listen` 之前立刻把它篡改为 `<|tts_bos|>`（`151703`）** 继续说话！
   - 这意味着：**模型自己采到 `listen` 并不会触发服务端清缓冲或客户端硬停播**，仅靠片间新音频改写后续内容。
3. **显式强制打断（`force_listen_override=True`）的局部重置**：
   - 前端点击 Force Listen 会立刻调 `AudioPlayer.stopAll()` 断连 WebAudio source、清 `_pendingChunks` 并在下个包带 `force_listen`；
   - 服务端收到后向 LLM KV 注入 `<|turn_eos|>` 并重置 `token2wav`（填入 `[4218,4218,4218]`），但**不会清 `tts_past_key_values` 或回滚 LLM KV**（尽管日志写着 “reset TTS caches”）；且前端 `_handleSpeak()` **缺少取消代际号**，若按下 Force Listen 后仍有在途旧音频包到达，可能会重新触发播放。
4. **LWS 三线程流水线（[`async_model.py#L706-L1045`](https://github.com/zly-idleness/lws_demo/blob/76777638b28a6037199f89c4863d7dde956d3af5/triplex_runtime/async_model.py#L706-L1045)）**：
   - 主线程编 Whisper 塞入 `audio_embed_queue`（容量 5），LLM 线程一遇到 `<|chunk_eos|>` 立刻把口述 hidden 推给 `llm_to_tts_queue`（容量 50），**马上接着在同一片内解码 `reply_think`**（最短 8 token、上限 200 token），TTS 线程并行合成波形——真正实现了同片内“嘴上正播，手里在写”。

---

## 5. 训练数据配方与 Loss 设计

### MiniCPM-o 4.5 四阶段课程（[论文 §4–5](https://arxiv.org/html/2604.27393v1#S5)）
1. **Speech Pretraining**：冻结 MiniCPM-V 4.5 与 Whisper，仅训 audio projector、LLM-to-speech projector 与 speech decoder；
2. **Joint Pretraining**：全量解冻，按 DP rank 固定配比混训视觉、语音与 Omni 全双工数据（网页视频经 OCR 去字幕、talking-head 检测和 ASR 过滤，外加人工构造的持续描述与主动提醒）；
3. **Joint SFT**：指令适配 + 高质量人标精调，训练帧率随机采样 **1–5 FPS**、分辨率 `0.2–0.4 MP`；
4. **RL（GRPO + 平滑长度奖励）**：前 480 步关闭长度奖励，随后对正确样本平滑激励精简、对错误样本仅给非正长度奖励，在 Thinking 模式下把平均输出缩短 **35.3%** 的同时反将平均分从 73.5 提到 **74.3**。

### LWS 两阶段因果标注与单骨干微调（[论文 §4–5](https://arxiv.org/html/2606.07547v2#S4)）
- **Stage 1（前缀因果标注）**：用 Qwen3-235B 按估算语速（中文 7 字/s、英文 3.5 词/s）逐秒只看已揭示前缀生成听时思考 `ls_cogn` 与简短口述 `speak`（占原书面答复的 30–40%），原结构化答案保留作 `reply_cogn`；
- **Stage 2（真实音频对齐）**：用 CTC 字符级时间戳对齐音频并注入随机静音与插话增广，开源 **500K** 双语数据集 [`CowboyZ/lws-dataset-500k`](https://www.modelscope.cn/datasets/CowboyZ/lws-dataset-500k)；
- **冻结语音侧，仅训主 LLM**：冻结音频编码器与 TTS 全部组件，32×A100 仅训 **4,000 步**（LR `5e-6 → 1e-6`），三通道最终 loss 收敛至 `1.16 / 0.93 / 0.84`（变异系数 < 8%）。

---

## 6. 工程现实、实测指标与隐藏局限

### 6.1 端侧速度实测（MiniCPM-o 4.5 Table 12）

| 全双工框架 | 精度 | RTX 4090（RTF / 显存） | DGX Spark（RTF / 内存） |
| :--- | :---: | :---: | :---: |
| PyTorch | BF16 | OOM / OOM | 2.43 / 26 GB |
| PyTorch | INT4 | 1.26 / 14 GB | 1.27 / 14 GB |
| **llama.cpp-omni** | FP16 | 0.27 / 19 GB | 0.46 / 19 GB |
| **llama.cpp-omni** | **INT4** | **0.21 / 11 GB** | **0.20 / 11 GB** |

- **视觉全双工**：LiveSports-3K-CC 胜率 **54.4%**（胜过 LiveCC 41.5% 与 StreamingVLM 45.6%）；
- **LWS Full-Duplex-Bench（Table 6）**：停顿防抢话极强（Pause TOR **0.01 / 0.01**，PersonaPlex 为 0.58 / 0.66），平滑接话延迟 **0.48 s**、插话评分 **4.02** / 延迟 **0.65 s**，但**完全不做附和**（Backchannel Freq **0.00**）；
- **LWS 写说协同收益**：Spoken-MQA 总分较纯口语模型从 42.62 跃升至 **52.31**（长数字题从 10.98 暴涨至 **39.31**），VoiceBench 联合输出总分从 65.70 升至 **73.79**，但 GPT-5 核验书面与口述仍有 **7.4%（47/636）不一致**。

### 6.2 已知天花板
1. **1 秒反应粒度天花板**：事件若刚过片界发生，仅等待攒片就要等 `0–1000 ms`（均值 500 ms），再加上推理与播放缓冲，声学反应速度天生慢于 Moshi（80 ms）和 TML（200 ms）；
2. **原生全双工路径尚无异步工具协议**：尽管 Qwen3 词表保留了 `<tool_call>`，但公开 4.5 与 LWS 的全双工接口均未定义 `call_id`、异步挂起、打断取消与按 unit 回注协议；
3. **LWS 仅验证纯语音场景**：不含视觉输入，且短片内写满 200 token 会直接拉长单 unit 处理时长。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

| `nano-live` 文件 | 现状 | 若吸收 1s/0.5s TDM + LWS 三通道的关键改动 |
| :--- | :--- | :--- |
| [`nanolive/protocol.py`](../../nanolive/protocol.py#L7) | 仅区分轮内段（`ack/speak/think/async_call`），无周期片边界 | 词表末尾追加 `<unit>/<\/unit>`、`<\|listen\|>/<\|speak\|>`、`<\|chunk_eos\|>` 与 `listen_write/reply_write`；UTF-8 字节流解码器需跨 unit 保留未完结的多字节汉字状态 |
| [`nanolive/model.py`](../../nanolive/model.py#L114) | 现有前端 + Adapter 产出 **50 embedding/s**，KV 每次 `torch.cat` | 可直接复用 50 embedding/s 接口（1 s = `[B,50,384]`，0.5 s = `[B,25,384]`）；长会话需给 KV 滑窗维护单调绝对 RoPE 位置 |
| [`nanolive/stream_infer.py`](../../nanolive/stream_infer.py#L78) | `run()` 阻塞等完整个 `_feed_audio()`，工具挂起时会卡在 `_wake.wait()` | 改为常驻采集环 + 每秒单写者调度循环 `<unit> → 音频 → mailbox 里已完成的工具结果 → 决策/输出 → </unit>`；用 `available_frames = floor(max(0, Δ_ms - queued_ms)/20)` 模拟 TAIL 防止口述超前播放队列，并用单调代际过滤迟到 PCM 与工具结果 |
