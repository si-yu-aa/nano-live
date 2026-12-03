# 05. Qwen2.5/3-Omni & DuplexOmni：Thinker–Talker 与 S1/S2 快慢脑派

[← 上一篇：04 NVIDIA 双路线](04_nvidia_duplex_tools.md) · [← 深度拆解总览](README.md) · [中文首页](../../README_CN.md) · [下一篇：06 异步思考与检索前沿 →](06_async_thinking_and_rag.md)

> **一句话定位**：阿里 **Qwen2.5-Omni → Qwen3-Omni** 把多模态 Thinker–Talker 流水线压缩到单个 80 ms codec 帧即可起播（理论首包 **234 ms**）；**DuplexOmni** 则直接基于 Qwen3-Omni 开源权重，训练出开源界首个完整落地 **「480 ms 全双工 System 1 + 异步可插拔 System 2 慢思考层 + 分路停播/停后台服务端」** 的开放系统。

---

## 1. 演进定位与四维能力坐标

这条路线的演进非常清晰：**Qwen-Omni 解决“多模态理解与极低延迟流式发声”的基座问题，DuplexOmni 在这个基座上补齐“边听边说、边想边聊、以及把停播与停后台解耦”的全双工控制面。**

| 能力维度 | Qwen2.5-Omni 开放权重 | Qwen3-Omni 开放权重 | DuplexOmni 开放 S1 与服务栈 |
| :--- | :--- | :--- | :--- |
| **论文与代码** | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215)（2025-03-26）· [Qwen2.5-Omni](https://github.com/QwenLM/Qwen2.5-Omni) | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)（2025-09-22）· [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) | [arXiv:2606.09186](https://arxiv.org/abs/2606.09186)（2026-06-08，西交/北大/美团）· [MuyeHuang/DuplexOmni](https://github.com/MuyeHuang/DuplexOmni) · [HF 权重](https://huggingface.co/MuyeHuang/DuplexOmni) |
| **流式收发** | 40 ms `TMRoPE`，带声视频 2 s 交错；双轨 Talker → 分块 DiT → BigVGAN | 80 ms `TM-RoPE` + AuT 12.5 Hz；MoE Talker + MTP + 因果 `Code2Wav` **首帧即合成** | 继承 Qwen3-Omni 声码链；S1 每 **480 ms** 切一片（6 个 80 ms codec 帧）持续收发 |
| **全双工话权** | 公开 `generate()` 仍是按轮消息入口（非自主全双工） | 论文支持异步分块预填；开放 `-Instruct` 侧重极速合成，线上 `Realtime` 为独立闭源服务 | **原生 480 ms 全双工**：持续收音期间同步输出 `asr`、`tts`、`tts_control`、`system2_control`，支持纯附和重叠不打断 |
| **打断与取消** | 公开权重无全双工打断协议 | 阿里云 Realtime API 有 `response.cancel`，开放权重无内建全双工取消循环 | **开源实机双路抢占**：`[STOP]` 专管停播清缓冲，`[WAIT]`/`[THINK]` 专管停/换后台 S2，两路独立执行 |
| **异步思考与工具** | Thinker 同步推理，无独立后台 | 开放 `-Thinking` 为纯文本思考变体，允许外部模块介入文本流 | **独立可插拔 System 2**（论文主实验用 Gemini-3.1-Flash-Lite，公开桥接接 OpenAI-compatible 流式 LLM）异步推片给 S1 |

> **核验说明**：DuplexOmni 源码路径对应 commit [`33bfba1`](https://github.com/MuyeHuang/DuplexOmni/tree/33bfba1a821b09c5aa66790944f9098584979d34)，`inference_framework/realtime_serving/` 下的服务代码及公开 28.73 GB Parquet 训练分片均已直接核对。

---

## 2. 架构拆解与毫秒级时序

### 2.1 从 Qwen2.5-Omni 到 Qwen3-Omni：为什么能压到 234 ms 首包？

- **Qwen2.5-Omni**：
  - `TMRoPE` 将 3D 位置编码分解为时间（40 ms 粒度）、高、宽，带声视频每 2 s 交错排列视听块；
  - Thinker 自回归生成文本，双轨 Talker 吃进 Thinker 高层状态 + 采样文本 embedding，产出 50 Hz 单流语音码；
  - 瓶颈在于后端：Flow-Matching DiT 解码窗口为**当前块 + 左 2 块 + 右 1 块**（需要右侧前瞻上下文），再进 BigVGAN 合成波形。
- **Qwen3-Omni**：
  - 全部件 MoE 化 + 彻底因果化：**Thinker `30B-A3B`**、**Talker `3B-A0.3B`**、**MTP `80M`**、轻量因果 **`Code2Wav 200M`**；
  - 输入改用自研 **AuT（Audio Transformer）**（2,000 万小时监督音频训练，Conv2D 8× 下采样至 **12.5 Hz / 80 ms**），`TM-RoPE` 时间分辨率对齐 80 ms；
  - 输出改成 **12.5 Hz × 16 组 RVQ**：Talker 预测第 0 码本，MTP 补齐其余 15 个残差码本，轻量因果 `Code2Wav` **无需等待右侧块，第 1 帧齐备即可出声**。
  - **论文表 2 理论首包拆解（1 并发，vLLM + CUDA Graph）**：音频输入尾包预处理 `72 ms` + Thinker 首 token `88 ms` + Talker 首 token `57 ms` + MTP `14 ms` + `Code2Wav` `3 ms` = **234 ms**（视频输入为 **547 ms**；4 并发升至 728/1,517 ms）。

### 2.2 DuplexOmni 的“两重并行”与 480 ms S1+S2 时序

DuplexOmni 把整个 Qwen3-Omni（Thinker + Talker）作为快反应前台 **System 1**，外接一个可插拔慢思考后端 **System 2**，形成**两重并行**：
1. **S1 内部并行**：Thinker 推下一片 `t+1` 的同时，独立 `_talker_worker` 在合成上一片 `t` 的 6 帧语音（`6 × 80 ms = 480 ms`）；
2. **S1 与 S2 并行**：S1 每 480 ms 持续听人说话、接话垫词、处理附和与停播，S2 在后台异步流式推理并按短句推送片段 `F1, F2, ...` 回注到后续 S1 切片的 `from_s2` 字段：

```text
采集窗口        A0 (480 ms)        A1 (480 ms)        A2 (480 ms)        A3 (480 ms)
S1 Thinker       └─ T0 [THINK]      └─ T1 (垫话)       └─ T2 + F1         └─ T3 [WAIT]
S1 Talker            └─ C0 (6帧)        └─ C1 (6帧)        └─ C2 (6帧)
S2 后台任务          └─ 启动异步流式推理 ──▶ F1 入队 ─────────────────────▶ 停止旧任务
音频播放                  已就绪 PCM 每 480 ms 发送一次（缺片补静音）
```

---

## 3. 模态编码、语音码本与控制符全清单

- **音频与声码规格**：DuplexOmni 复用 Qwen3-Omni 的 AuT（16 kHz / 128-bin mel / 12.5 Hz）和 SigLIP2-So400m（543M）视觉路径；输出声码以 **Mimi 前 16 层 RVQ（每本 2,048，12.5 Hz）** 构建训练目标，Talker 词表 3,072（含 `codec_pad_id=2148`、`codec_bos_id=2149`、`codec_eos_token_id=2150`）。
- **论文 Director 标注 vs 公开服务端代码精确映射**（[附录 A](https://arxiv.org/html/2606.09186#A1) · [`omni_realtime_server.py#L562`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/inference_framework/realtime_serving/omni_realtime_server.py#L562)）：

| 论文 Director 标注 | 论文设计语义 | 公开数据管线 & 实时服务代码的真实实现 |
| :--- | :--- | :--- |
| **`[THINK]`** | 需慢思考的用户句末 | 映射为 `system2_control="[THINK]"` → 服务端调 `trigger_think()`（若旧 S2 在跑则先停旧再启新） |
| **`<…>`** | 助手念事实前注入的 S2 结论 | Director 源文件用 `「…」`，训练输入列为 `from_s2`；**实时 S2 靠正则切分 `【…】` 短句入队**，每片消费至多 1 条并带 0.5–1.0 s 冷却 |
| **`ˆ`** | 助手说话途中下一说话人起声点 | 源文件用 ASCII `^`，强制对齐后平移用户音轨起点，靠双轨重叠直接体现 |
| **`[CUT]`** | 助手真正停声的字符位置（通常在 `^` 后 2–4 字） | 物理裁剪助手 PCM 并在输出片写 `tts_control="[STOP]"`（非零 cut 片索引前移一片）；服务端见 `[STOP]` 清播放缓冲 |
| **`[WAIT]`** | 用户补充或改条件，挂起旧 S2 | 映射为 `system2_control="[WAIT]"` → 服务端调 `trigger_wait()` 停旧任务且不启新任务 |
| **`[PEND N S]`** | 共同静默 $N$ 秒（论文写 $1\text{–}35$） | **源码细节**：公开音频管线正则实际只匹配 `1–10` 秒，每秒按 2 片（960 ms）切分，运行时直接体现为静音 PCM |
| ***ghost text*** | `[CUT]` 之后原定想说、实际未播的台词 | 用于完整 TTS 合成与字级强制对齐以定位切点，之后裁剪音频并剔除切点后 `tts` 标签；**最终 Parquet 无独立 `ghost_text` 列，也未公开单独 ghost-text loss** |

---

## 4. 推理运行时循环（`omni_realtime_server.py` 逐行拆解）

### 4.1 480 ms 收发与 Talker 跨片状态维持

1. **采集与组片**：客户端上行 24 kHz 单声道 PCM16（每 480 ms = **11,520 采样点 / 23,040 字节**），过噪声门控入队；`_process_loop()` 攒齐一片（超时 0.55 s 补零），从 S2 队列取至多 1 条 `from_s2`，封装 base64 WAV + 历史（默认保留最近约 150 对消息）发往 Thinker。
2. **Orchestrator 拆开 S1 两级**：Thinker 捕获与训练因果偏移对齐的文本 embedding 与 `top_hidden_state` 后，Orchestrator 把条件塞进 `talker_input_queue` 就立刻返回文本，由独立 `_talker_worker()` 异步合成 WAV 推给 `/v1/audio/stream/{session_id}`。*限制*：当前 `_ensure_runtime()` 单进程仅支持 **1 个活动会话**（第二个连接直接返回 HTTP 409）。
3. **Talker 如何跨 480 ms 切片保持声音连贯**（[`server_talker.py#L480-L1169`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/inference_framework/realtime_serving/serving_core/server_talker.py#L480)）：
   - `SessionState.history` 持久化保存历史每片的条件嵌入 `C_i` 与完整 16 层 RVQ 码 `R_i`，每片构造前缀 `[(C_i, BOS, R_i, EOS)..., C_t, BOS]`，借助 vLLM `cache_salt=session_id` 前缀缓存复用历史；
   - 默认目标生成 **6 帧**（最多 8 step）：不足 6 帧不产 WAV，满 6 帧且命中 `EOS` 才写回 Talker 历史。
4. **输出节拍**：桥接端收到 WAV 后将短片线性插值拉齐至 480 ms、长片截断，存入 `AudioBuffer`；发送循环每 `0.48 s` 发出 23,040 字节（不足补静音）。

### 4.2 源码中两类抢占的真实保证与“暗坑”

| 控制指令 | 源码实际执行路径 | 源码核查出的边界与潜在竞态 |
| :--- | :--- | :--- |
| **`tts_control` 含 `[STOP]`** | 置 `drop_agent_audio = True` → `await playback_buffer.clear()` → 丢弃闸门关闭期间到达的 WAV | **无 epoch 代次号**：若同一片里同时有非空 `tts`，代码紧接着就会把 `drop_agent_audio` 设回 `False`，无法拦截此后迟到的旧片 WAV；且不会清空上游 Talker 队列或客户端本地已收缓冲（Mac 客户端 JSON 协议无停播事件） |
| **`system2_control` 含 `[THINK]`** | 锁内合并增量上下文；若旧 S2 在跑，设 `should_stop = True`，`wait_for(old_task, timeout=1.0)`，超时 `cancel()`，再起新 `Task` | 同步等待旧任务退出会短暂推迟下一片 S1 请求 |
| **`system2_control` 含 `[WAIT]`** | 设 `should_stop = True` 等旧流退出，超时 `cancel()`，置 `is_thinking = False` 不启新任务 | **旧流已推入 `output_commands` 的残留短句不会清空**；若同片同时出现 `[WAIT]` 和 `[THINK]`，`if/elif` 使 `[THINK]` 优先；且桥接的 S2 默认只接流式 chat completion，**未注册外部 `tools` 分发器** |

> 这些源码细节恰恰说明：DuplexOmni 成功把**停播**与**停后台**做成了架构级解耦，但要把工程边界守死，必须给音频流和 S2 队列都加上**单调代次（epoch / generation ID）**。

---

## 5. 训练数据配方与 Loss 设计

- **Qwen2.5 / Qwen3-Omni**：先冻结 LLM 对齐视听编码器，再做大规模混合模态预训练（Qwen3-Omni 公布约 2.26T token）与 32k 长上下文扩展；Thinker 用轻量 SFT + on/off-policy 蒸馏 + GSPO，Talker 用数亿条带上下文语音 + 多语言 DPO + 音色微调（无需逐词强制对齐）。
- **DuplexOmni 的 Writer + Director 数据工厂**：
  - 从 62 万 scenario seeds 生成 **302 万原始对话 + 1 万视频通话**（约 70% 中文 / 30% 英文，平均 10.4 回合，由 `Qwen3.5-397B-A27B` 编写剧本与时间标注，`Qwen3-TTS` 合成，Mimi 提取 16 层 RVQ）；
  - 交互模式覆盖率极高：延迟推理 **94.3%**、共享静默 **68.2%**、带停播重叠 **49.8%**、停播+重置 S2 **41.9%**、纯附和重叠 **3.1%**（纯附和保留 `^` 但故意**不加 `[CUT]`**，教模型遇附和继续说）；
  - **公开资产实测**：仓库公开 17.56 GB Director 元数据及 1 个完整 **28.73 GB** 训练分片 `train_e2e_codec_000000.parquet`（实读 footer：**10,112 行、79 row groups、11 列**，含交错 `messages`、`audios`、`codec[16, T]`），约 9 TB 全量渲染数据 `[未公开]`。
- **两阶段交替冻结 Loss**：在 Qwen3-Omni 上用 128×H20（Megatron-swift）做两阶段 SFT，每阶段交替冻结 Thinker / Talker（数据比 1:1），总 loss 由 `thinker_loss`（文本 CE）、`ar_loss`（Talker 第 0 码本 CE）、`mlp_loss`（MTP 15 层残差码本 CE）三项加权构成。

---

## 6. 工程现实、实测数据与隐藏局限

### DuplexOmni 论文表 1 核心对比（[arXiv:2606.09186 §4](https://arxiv.org/html/2606.09186#S4)）

| 模型 | DuplexBench ToR (↑) | BigBench Audio (↑) | Daily-Omni (↑) | LibriSpeech WER (↓) | 响应延迟 (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DuplexOmni (S1 + Gemini-3.1-Flash-Lite S2)** | **72.6%** | **77.2%** | 53.8% | 11.92% | **506 ms** |
| MiniCPM-o 4.5 | 36.3% | 36.0% | 80.2% | — | 502 ms |
| Qwen3-Omni-Realtime-Flash（在线闭源） | 25.2% | 32.1% | 76.2% | 1.3% | 1,280 ms |
| Qwen3.5-Omni-Realtime-Flash（在线闭源） | 26.4% | 35.0% | **81.8%** | **1.1%** | 1,250 ms |
| Gemini-3.1-Flash-Live | 24.1% | 57.9% | — | 4.1% | 2,570 ms |

- **S1/S2 消融一针见血**：
  - 强 S2 → 弱 S2：话权指标 ToR 几乎不动（72.6% → 72.1%），但难题 BigBench Audio 从 **77.2% 跌到 50.3%**；
  - 完全移除 S2：ToR 仍维持 65.2%，BigBench Audio 暴跌至 **22.2%**（而单跑纯思考 S2 为 58.9%，说明 S1 组织语音与 S2 推理结合产生了协同增益）。
- **必须正视的短板与门槛**：
  1. **通用视听与短语 ASR 退化明显**：Daily-Omni 仅 53.8%（远低于 Qwen3.5 的 81.8%），1–5 词短语 WER 高达 25.1%（作者归因于视频数据少、训练语料偏中文），模型卡也坦承存在意外静音问题；
  2. **480 ms 决策粒度**：采集落片相位本身就可能引入 0–480 ms 等待，再加上 S1/Talker/播放节拍，不能拿 506 ms 直接等同于耳边停播延迟；
  3. **部署极重**：35.26B BF16（约 70.5 GB 权重），官方低延迟部署脚本按 **8×H20** 划分 Thinker（4 卡）与 Talker（4 卡 TP=4 + GPU 7 跑 MTP），还要另算 S2 算力。

---

## 7. 对 `nano-live` 的直接借鉴与代码对照

| 对照点 | `nano-live` 当前实现 | 可直接吸收的高性价比升级 |
| :--- | :--- | :--- |
| **停播 vs 停后台解耦** | [`stream_infer.py#L204-L218`](../../nanolive/stream_infer.py#L204-L218) 触发 `interrupt()` 时 `_stop([*pending, self._player])` **一刀切同时停播并杀掉所有后台工具** | **第一优先级改进**：给播放器和后台工具分别加独立的 `playback_epoch` 与 `task_epoch`，支持 4 种细粒度动作——① 纯附和（两路都保留）、② 只要先闭嘴（只递增 `playback_epoch`）、③ 改了查询条件（只废止旧 `task_epoch`）、④ 彻底换话题（两路同时停），并且彻底规避 DuplexOmni 源码里的无 epoch 晚到串音问题 |
| **`aborted_think` vs *ghost text*** | [`dataset.py#L89-L135`](../../nanolive/dataset.py#L89-L135) 只构造了“思考途中被字节截断”的样本 | 补充**“正在 `<speak>` 播报途中被打断”**的训练样本：用完整底稿生成对齐音频后按实际停播点裁剪，只有已播部分进入声学监督，未播后缀仅保留作数据构造校验 |
| **单模型 vs S1/S2 拆分** | [`model.py#L140`](../../nanolive/model.py#L140) 与 [`stream_infer.py#L226`](../../nanolive/stream_infer.py#L226) 用单骨干兼顾发声与 `<think>` | 教学小模型阶段先不必急着拆 35B 双进程，可先在现有单骨干上把**双代次取消 + `on_audio` 外部设备 flush 回调**跑透；需要复杂多步 Agent 推理时再接入独立文本 LLM 作为 S2 |
