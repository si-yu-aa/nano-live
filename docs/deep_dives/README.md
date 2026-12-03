# Live Models 标志性工作深度拆解（2024–2026）

[← 返回中文首页](../../README_CN.md) · [English Home](../../README.md) · [第 3 课：异步思考与训练](../03_async_live_and_training.md)

> **为什么要单开这个专栏？**  
> 实时多模态交互模型（Live Models）在 2024–2026 年迅速分化出了截然不同的技术路线。泛泛的综述很难看清“每 80 ms、200 ms、480 ms、1000 ms 到底怎么切时钟”、“源码里停播和取消后台有没有真解耦”、“为什么同样是全双工，有的能边写代码边说，有的却连工具等待期都不能打断”。  
> 本专栏将 **6 个最具代表性的技术派系**逐篇做**源码与论文级解剖**——所有结论均直接核对 arXiv 原文、官方技术报告与固定提交的公开推理代码（核验截至 **2026-12-03**），明确区分 `[已从论文/源码证实]` 与 `[未公开]` 边界，并给出对 `nano-live` 的直接架构启发。

---

## 专栏导航

| 篇目 | 拆解对象 | 代表流派 | 核心时钟 / 关键机制 |
| :---: | :--- | :--- | :--- |
| **01** | **[Kyutai Moshi & NVIDIA PersonaPlex](01_moshi_and_personaplex.md)** | 细粒度平行多流派 | **80 ms（12.5 Hz）** 17 路平行流、Temporal+Depth、Mimi 1+7 Split RVQ、`PAD/EPAD` 话权、Hybrid System Prompt |
| **02** | **[OpenBMB MiniCPM-o（2.6 → 4.5）& LWS](02_minicpm_o_and_lws.md)** | 周期时间片 TDM 派 | **1,000 ms（1 Hz）** `<unit>` 显式切片、Omni-Flow、TAIL 音文配速、主动提醒、LWS 听-写-说三通道、端侧 INT4 11 GB |
| **03** | **[Thinking Machines（`TML-Interaction-Small`）](03_thinking_machines.md)** | 高帧率微轮次 + 双模型派 | **200 ms（5 Hz）** Micro-Turns、Encoder-Free 早融合（dMel + `40×40` hMLP）、Flow Head、Interaction+Background 双脑、SGLang Streaming Sessions |
| **04** | **[NVIDIA VoiceChat-11B & Frontend-Backend](04_nvidia_duplex_tools.md)** | 工业级全双工工具调用派 | **80 ms** 独立 `Function Head` + `fast-decode/inject`（`NeMo-Speech.cpp`）vs 前台 Duplex STT + LangGraph 后端对比 |
| **05** | **[Qwen2.5/3-Omni & DuplexOmni](05_qwen_omni_and_duplexomni.md)** | Thinker–Talker & S1/S2 快慢脑派 | Qwen3-Omni 首帧因果 `Code2Wav`（234 ms 理论首包）；DuplexOmni **480 ms** S1 + 异步 S2、`[STOP]`/`[WAIT]` 分路取消与 *ghost text* |
| **06** | **[异步思考、等待期口播与流式检索前沿（8 篇联拆）](06_async_thinking_and_rag.md)** | 延迟隐藏四大正交机制 | LUCY、KAME、MoshiRAG、Context Spanning、Shih（ICLR 26）、SHANKS（ACL 26）、UPenn DAPO、InterRS |

> **补充流派注记**：2024–2025 年还有一条以 **Freeze-Omni**（[arXiv:2411.00774](https://arxiv.org/abs/2411.00774)，冻结文本 LLM + chunk 末帧 3 分类话权头 + model-as-a-server）、**VITA 1.0 / 1.5**（[2408.05211](https://arxiv.org/abs/2408.05211) / [2501.01957](https://arxiv.org/abs/2501.01957)，`<1>/<2>/<3>` 状态符 + 双实例抢占）、**FlexDuo**（[2502.13472](https://arxiv.org/abs/2502.13472)，120 ms 外置 7 动作三态控制器）与 **Step-Audio 1 / 2 / R1**（[2502.11946](https://arxiv.org/abs/2502.11946) / [2507.16632](https://arxiv.org/abs/2507.16632) / [2511.15848](https://arxiv.org/abs/2511.15848)）为代表的**外置话权检测 / 多实例部署抢占路线**，它们在半双工基座上用工程调度换取低改造门槛；本专栏聚焦 2025–2026 年向原生全双工与异步思考演进的六大核心架构。

---

## 一张表看清 2024–2026 六大路线核心对比

| 系统 / 流派 | 交互时钟 | 音视频早融合 / 编码 | 音频输出路线 | 全双工打断方式 | 异步思考与外部工具 | 开源程度 |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **Moshi / PersonaPlex** | **80 ms**（平行流） | Mimi 12.5 Hz 离散码（纯音频） | 1+7 Split RVQ + Depth Transformer | 模型原生软停播（无显式清队列事件） | 原版无；需靠 MoshiRAG / KAME / Context Spanning 扩展 | 权重 + 推理全开源 |
| **MiniCPM-o 4.5 / LWS** | **1,000 ms**（TDM） | SigLIP2 + Whisper-medium 连续嵌入 | 单码本 25 Hz + CosyVoice2 流式 Flow | 1 s 片间感知 + Force Listen 显式停播（无代次防竞态） | LWS 支持边听/边说边写；全双工原生工具协议未公开 | 权重 + Demo + LWS 数据开源 |
| **Thinking Machines (`TML-Interaction-Small`)** | **200 ms**（Micro-Turn） | Encoder-Free（dMel + `40×40` hMLP） | 连续 Flow Matching Head | 200 ms 原生内生感知（停播协议未公开） | **独立 Background Model 异步流式协同** | **闭源预览**；贡献 SGLang Streaming Sessions |
| **NVIDIA VoiceChat-11B** | **80 ms**（帧同步） | 600M FastConformer + 侧路 RNN-T | 31 级 RVQ（VoiceChat-TTS 12.5 Hz） | 常规对话原生全双工；**工具执行期不可 barge-in** | 独立 `Function Head` + `fast-decode`/`fast-inject` + 预配置 ack | 权重 + `NeMo-Speech.cpp` 开源 |
| **NVIDIA Frontend-Backend** | **80 ms**（前台） | 600M Parakeet + Duplex STT | VoiceChat-TTS（显式停播符） | 常规对话全双工；工具期强制前台静音 | `<tc_bos>` 过渡 → **LangGraph 后端** → `<pf_bos>` 预填复述 | 仅论文公开 |
| **DuplexOmni (基于 Qwen3-Omni)** | **480 ms**（S1 切片） | AuT 12.5 Hz + SigLIP2 | 16 级 RVQ + MTP + 因果 `Code2Wav` | **分路控制**：`[STOP]` 停播、`[WAIT]` 停 S2（源码缺 epoch） | **独立可插拔 S2** 流式推送短句入 `from_s2` | S1 权重 + 服务代码 + 28.7 GB 数据分片开源 |
| **`nano-live`（本仓库 Stage 1）** | **轮次输入 + 单步事件检查点** | 因果 log-Mel + 2 层 `Conv1d`（轻量早融合） | 4 码本 RVQ + Depth + `0/1/2/3` Delay | 外部 `interrupt()` 协作取消工具 + 清内部队列 + 保留 KV | 单模型 `<ack>` + 非阻塞 `asyncio.Task` + 静默 `<think>` + `<tool_result>` 预填 | 100% 开源（~1,157 行单卡 4090 可复现） |

---

## 写给架构师的 5 条跨论文硬结论

把这 6 篇拆解的源码和消融表放在一起横向比对，有 5 条经得起检验的工程结论：

1. **时钟周期决定能力上限，没有免费午餐**：
   - `80 ms` 平行流（Moshi / VoiceChat）拥有最低的声学延迟与最自然的重叠附和，但很难塞进高带宽视频与长篇思考/代码；
   - `1,000 ms` 周期时间片 TDM（MiniCPM-o 4.5 / LWS）最容易保留通用 VLM/LLM 智商与边说边写能力，但采集落片天然带来平均 500 ms 的反应地板；
   - **`200 ms–480 ms` 微轮次（TML / DuplexOmni）** 正成为 2026 年兼顾多模态理解与实时交互体感的主流折中点，但前提是必须改造推理引擎的 KV 驻留机制（如 SGLang Streaming Sessions）。
2. **2026 年的工业共识是“快慢双脑”（S1 + S2 / Interaction + Background）**：
   - 无论闭源预览（TML：BigBench Audio 从 75.7 → **96.5**）、开源系统（DuplexOmni：移除 S2 后 BigBench Audio 从 77.2 暴跌至 **22.2**），还是 NVIDIA 内部对照（Frontend-Backend 235B 后端较单模型 VoiceChat-11B 在 FDB3 Pass@1 上从 **33.0% → 48.0%**），全部指向同一件事：**前台只管死守毫秒级感知、话权与口语组织，复杂工具与深推理交给异步后台。**
3. **后台结果回注通道：精确数据务必用原始文本 Chunked Prefill，不要硬压成向量**：
   - 对比 MoshiRAG（ARC 压缩向量加法）与 Context Spanning（原始文本 `<sos>…<eos>` 在线 Chunked Prefill），在 GSM8K 多步算术上口播正确率差距高达 **24.2 个百分点**（67.4% vs 43.2%）；代价是必须严控单次 prefill 长度（> 400–600 token 就会撑爆 80 ms 帧预算）。
4. **“停播音频”与“取消后台任务”必须独立控制，且双方都必须带单调代次（Epoch）**：
   - 逐行审计开源代码暴露出惊人一致的工程暗坑：MiniCPM-o 4.5 前端 Force Listen 缺代次会播迟到旧包；DuplexOmni 同片 `[STOP]` + `tts` 复开闸门且 `[WAIT]` 不清残留短句队列；NVIDIA `NeMo-Speech.cpp` 工具 FIFO 不核对 `call_id` 且无 `response.cancel`。**在实时系统里，任何跨协程/跨网络的音频帧与工具结果，没有 `playback_epoch` / `task_epoch` 校验就一定会出现串音与过期污染。**
5. **从 `nano-live` Stage 1 演进到下一代真全双工（v2）的最短路径**：
   - 先在现有单骨干上补齐 **双代次解耦取消**（停播 ≠ 杀后台）与 **MoshiRAG 式 `lead` 垫话**；
   - 再把 `LiveSession.run()` 的整轮输入屏障改造成 **200 ms / 500 ms 固定周期 `step()` 循环**，让插话从外部 `interrupt()` 演进为模型原生感知；
   - 最后将 `mock_tool` 协程升级为独立流式 **Background Model**，完成向 Thinking Machines / DuplexOmni 同源范式的跃迁。
