# 05. Qwen 全模态实时家族（2.5 → 3.8 / Audio-3.1-Live / Audio-Agent）& 开源快慢脑 DuplexOmni

[← 上一篇：04 NVIDIA 双路线](04_nvidia_duplex_tools.md) · [← 深度拆解总览](README.md) · [下一篇：06 异步思考与检索前沿 →](06_async_thinking_and_rag.md)

> **30 秒用一句话听懂这一篇在讲什么**  
> 想象你在开车，一边看着中控屏对 AI 说：**“顺手把空调调到 22 度，再帮我对比下购物车里这三款降噪耳机哪个性价比最高。”** AI 查耳机查到一半，你突然打断：**“先闭嘴！空调改 24 度，耳机接着帮我查！”**  
> 想把这件事同时做到**低延迟（毫秒级开口）、高智商（多步对比工具）、且打断空调不误杀后台查耳机**，业界最终走到了同一套答案——**“快嘴前台 + 慢脑后台 + 解耦编排”**。  
> 本篇沿着 **Qwen 生态 2025–2026 的完整演进线**，一口气拆透三条彼此咬合的关键脉络：
> 1. **基座进化线（`Qwen2.5-Omni → 3 → 3.5 → 3.8`）**：把「大脑（Thinker）+ 发声小脑（Talker）」从 2 秒右看阻塞推进到**首帧 48 kHz 高清直出（RTF 0.153）**、**ARIA 单轨音文防吞词**、**GDN 线性注意力 1M 上下文**与开源 **`Qwen-Live-Harness`**；
> 2. **官方全双工语音代理线（`Qwen-Audio-3.1-Realtime / Live` + 开源 `Qwen-Audio-Agent`）**：把“何时闭嘴/抗旁人杂音”和“语音打断 ≠ 杀后台任务”彻底做成工业级闭环，实测**混合动态路由（短操作直调 + 复杂任务委派）**在座舱基准上全面反超纯直调与纯委派；
> 3. **开源社区快慢脑实机样本（`DuplexOmni`）**：直接基于开源 `Qwen3-Omni` 权重练出 **480 ms System 1 + 异步可插拔 System 2**，并附带对其开源服务源码的逐行并发暗坑审计。

---

## 1. 先立全景：2025–2026 七大工件与「开源边界」防混淆总表

Qwen 生态产品线非常密集，看架构前**务必先分清哪些是「开源权重」、哪些是「云端闭源 API」、哪些是「开源编排框架」**（所有论文均核验自 arXiv 原站，开源代码核验对应固定提交）：

| 时间 | 系统 / 论文 | 出处与开源边界 | 核心定位与最关键突破 |
| :---: | :--- | :--- | :--- |
| **2025-03** | **Qwen2.5-Omni** | [arXiv:2503.20215](https://arxiv.org/abs/2503.20215) · **权重全开源**（7B/3B，[GitHub](https://github.com/QwenLM/Qwen2.5-Omni)） | 确立 **Thinker–Talker** 双脑范式 + 40 ms `TMRoPE`；但后端 DiT 需右看 1 块，公开入口为按轮 `generate()` |
| **2025-09** | **Qwen3-Omni** | [arXiv:2509.17765](https://arxiv.org/abs/2509.17765) · **权重全开源**（`30B-A3B`，[GitHub](https://github.com/QwenLM/Qwen3-Omni)） | 自研 **AuT** 12.5 Hz + MoE Talker + **MTP** + 因果 **`Code2Wav`**，首帧即可出声（理论首包 **234 ms**），成为开源全双工改机基座 |
| **2026-04** | **Qwen3.5-Omni** | [arXiv:2604.15804](https://arxiv.org/abs/2604.15804) · **云端闭源**（Plus / Flash） | AuT 升级 **6.25 Hz**（4,000 万 h）+ **Hybrid Attention MoE（GDN 线性层）** 撑起 **256k** 并发 + **ARIA** 单轨音文对齐治吞词错读 |
| **2026-06** | **DuplexOmni**（西交/北大/美团） | [arXiv:2606.09186](https://arxiv.org/abs/2606.09186) · **S1 权重 + 服务代码 + 28.7 GB 数据分片全开源**（[GitHub `33bfba1`](https://github.com/MuyeHuang/DuplexOmni/tree/33bfba1a821b09c5aa66790944f9098584979d34)） | 基于开源 `Qwen3-Omni` 练出 **480 ms 全双工 S1 + 可插拔异步 S2**，源码级落地 `[STOP]` 停播与 `[WAIT]` 停后台分路控制 |
| **2026-09** | **Qwen-Audio-3.1-Realtime**（支撑 **Qwen-Audio-3.1-Live**） | [arXiv:2609.25176](https://arxiv.org/abs/2609.25176) · **云端闭源**（阿里云百炼 Live/Realtime 服务） | 双路同构（全双工话权模型 + S2T 内容工具模型）+ 多教师蒸馏 $M^2$-OPD + 三级 **GRPO** 工具 RL；背景人声误答压至 **13%**，多人对话过关率 **96%** |
| **2026-09** | **Qwen-Audio-Agent** | [arXiv:2609.25195](https://arxiv.org/abs/2609.25195) · **编排运行时全开源**（[QwenAudio/qwen-audio-agent](https://github.com/QwenAudio/qwen-audio-agent)） | 跨厂商前后台语音代理运行时：**语音打断 ≠ 取消后台**、**执行完成 ≠ 立刻插嘴播报**、短任务直调 + 复杂任务 `spawn_thinking` 混合路由 |
| **2026-09** | **Qwen3.8-Omni** & **`Qwen-Live-Harness`** | [arXiv:2609.25611](https://arxiv.org/abs/2609.25611) · 模型云端闭源，**[`Qwen-Live-Harness`](https://github.com/QwenLM/Qwen-Live-Harness) 全开源** | **1M 上下文**原生全模态 Agent + **48 kHz 高清因果 `Code2Wav`**（RTF **0.153** ≈ 6.5× 实时）+ 桌面实时视听主动提醒与后台代理委派框架 |

---

## 2. 先看清基座四代跃迁：Qwen-Omni（2.5 → 3 → 3.5 → 3.8）解决了哪三个硬骨头？

把四代 `Qwen-Omni` 排成一排看，你会发现它从头到尾坚守同一个核心设计——**把「想清楚说什么的大脑（Thinker）」和「把话念出声的小脑（Talker）」拆成两个协同模块**，防止语音合成拖垮文本推理智商；但每一代都在狠狠啃掉上一代最致命的工程瓶颈：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_omni_evolution_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_omni_evolution_architecture.light.png">
    <img alt="Qwen-Omni 4-Generation Architectural Evolution (2.5 to 3.8)" src="../../assets/deep_dives/05_qwen_omni_evolution_architecture.light.png" width="100%">
  </picture>
</p>

### 硬骨头 ① · 首包延迟与音质：从「必须右看阻塞」到「48 kHz 首帧直出」

- **Qwen2.5-Omni 的瓶颈**：Talker 输出 50 Hz 单码本流，后端用分块 **Flow-Matching DiT** 转频谱再过 BigVGAN——但 DiT 的窗口必须同时看「左 2 块 + 当前块 + **右 1 块**」，意味着必须多等未来一块音码攒齐才能发声。
- **Qwen3-Omni 的破局（开源黄金基座）**：直接把输出改成了 **12.5 Hz（80 ms/帧）× 16 级残差码本（RVQ）**——
  - `MoE Talker`（`3B-A0.3B`）每拍只猜最核心的**第 0 级语义码本**；
  - 极轻的 **`MTP`（Multi-Token Prediction，80M）** 当场一口气补齐剩下 **15 级声学细节码本**（仅 14 ms）；
  - 最后交给**纯因果卷积解码器 `Code2Wav`（200M）**（仅 3 ms），**彻底砍掉右看等待——只要第 1 帧 RVQ 齐了立刻出声**！在 1 并发流式预填口径下，理论首包延迟压到了 **234 ms（纯音频）/ 547 ms（视频）**（4 并发 `728 / 1,517 ms`，RTF `0.47–0.66`）。
- **Qwen3.8-Omni 再升一级**：在因果 `Code2Wav` 里新增上采样通路，把流式输出音质从 **24 kHz 拔高到 48 kHz** 保住高频泛音；实测 `Qwen3.8-Omni-Flash-Realtime` 生成 **RTF 低至 `0.153`**（约 **6.5 倍实时速度**！），并用 5 阶段 Talker 训练（含多语专家在策略蒸馏 **MOPD** 消除外语口音 + **GSPO** 强化学习）进一步拉升自然度。

### 硬骨头 ② · 音文同步与吞词错读：从「双轨失步」到「ARIA 自适应单轨交错」

- **为什么 Qwen3-Omni 有时会吞词、错读数字或中英混读卡壳？**  
  因为不同语言的文字压缩率天差地别（1 个汉字 vs 1 个英文子词 vs 一串电话号码，对应的说话时长完全不同）。过去用**双轨同步生成**或**固定比例交错（如 1 个字配固定几个语音码）**，碰到编码效率低的语种或长数字，文字轨和语音轨就会立刻“错位失步”。
- **Qwen3.5-Omni 引入 `ARIA`（Adaptive Rate Interleave Alignment，自适应速率交错对齐）**：
  - 彻底抛弃双轨和繁琐的强对齐工具（MFA），把文字 token 和语音 token 合并成**一条单通道交错序列**；
  - 只需遵守一条极简的动态约束：**在生成序列的任意前缀里，累计吐出的「语音/文本 token 比例」不得超过当前样本的全局比例**！
  - 效果立竿见影：既无需固定语速比例、跨语种天然丝滑，又天然支持“先来任意长度的文字前缀，再连贯续写语音”，显著压低了吞词、误读与数字念错；同时新增**Talker 专用音色系统提示词**，直接支持文本描述 + 语音码的精细零样本音色克隆。

### 硬骨头 ③ · 长音视频并发与 KV 显存墙：从「25 Hz / 32k」到「6.25 Hz + GDN 线性层 + 1M」

- **输入帧率连砍两次**：音频编码器从 2.5 的 Whisper-v3（**25 Hz**）→ 3.0 自研 **AuT**（2,000 万小时训练、**12.5 Hz**）→ 3.5 新版 **AuT**（**4,000 万小时** 20+ 语种训练、16× 下采样至 **6.25 Hz = 160 ms/帧**），同样一段音频占用的 token 长度直接再砍一半！
- **注意力结构换血（GDN 线性层）**：Qwen3.5-Omni 的 Thinker 与 Talker 均升级为 **Hybrid Attention MoE**，引入 **Gated Delta Net（GDN）** 线性注意力模块，大幅削减超长音视频流下的 KV Cache 显存搬运（I/O）压力，将上下文一口气推到 **256k**（单次吃 10 小时音频或 400 秒 720p 视频），**Qwen3.8-Omni** 更进一步扩至 **1M token**，并用开源桌面框架 **`Qwen-Live-Harness`** 接管屏幕/摄像头流、主动提醒与后台 CLI 代理（如 Qwen Code / Codex）委派。

<details>
<summary><b>展开查看：Qwen2.5 / 3 / 3.5 / 3.8-Omni 底层参数、时间轴编码与预训练规模明细</b></summary>

| 维度 | Qwen2.5-Omni | Qwen3-Omni | Qwen3.5-Omni | Qwen3.8-Omni |
| :--- | :--- | :--- | :--- | :--- |
| **位置编码 / 时间轴** | `TMRoPE`（时间/高/宽三轴，40 ms/ID，2 s 音视频交错） | `TM-RoPE`（24/20/20 旋转角分配，80 ms 绝对时间轴） | 音视频显式时间戳交错（支持 256k 上下文） | 原生跨模态联合训练，扩展至 **1M 上下文** |
| **音频前端** | Whisper-large-v3（16 kHz / 128 Mel → 25 Hz，2 s 块注意） | AuT（2,000 万 h：80% 中英 + 10% 多语 + 10% 理解；8× 下采样 **12.5 Hz**，1–8 s 动态窗） | AuT（**4,000 万 h**，20+ 语种 `3.5:3.5:3`；4 层 Conv2D 16× 下采样 **6.25 Hz / 160 ms**） | 继承 3.5 AuT + 视听 Agent 感知优化 |
| **视觉塔 / 词表** | Qwen2.5-VL ViT（~675M） | Qwen3-VL SigLIP2-So400m（~543M） | Qwen3.5 SigLIP2 + **250k BPE 词表**（提效 10–60%） | 同系原生视觉与长视频 Agent 感知 |
| **主干与声码** | Dense Thinker + 双轨 Talker（50 Hz 词表 8,448）→ DiT → BigVGAN (24 kHz) | Thinker `30B-A3B` + Talker `3B-A0.3B` + MTP `80M`（16 级 RVQ×2,048）+ 因果 `Code2Wav` `200M` (24 kHz) | Hybrid Attn MoE（含 **GDN**）+ **ARIA** 单轨交错 + RVQ/MTP + 因果 `Code2Wav` | 沿用 ARIA/RVQ/MTP + **48 kHz 因果 `Code2Wav`** + 5 阶段 Talker（含 MOPD + GSPO） |
| **预训练规模** | +800B 视觉 / +300B 音频 / +100B 视听 | 通用阶段分项合计约 **2.26T**（`0.57+0.77+0.82+0.05+0.05`） | 超 1 亿小时音视频多模态预训练 | 原生文本→音视频 Agent 联合预训练 |
| **参考实测延迟** | 分块 DiT 需右看 1 块 | 1/4/6 并发理论首包：音频 `234/728/1,172 ms`，视频 `547/1,517/2,284 ms` | Flash 首包音频 **235 ms** / 视频 **426 ms**；Plus `435 / 651 ms` | API 实测（含网络，关 VAD）：TTFT `591–618 ms`，音频 TTFC **`978–1,026 ms`**，视听 `1.21–1.35 s`，RTF **`0.153`** |

</details>

---

## 3. 2026 官方全双工语音代理双璧：`Qwen-Audio-3.1-Realtime (Live)` + 开源 `Qwen-Audio-Agent`

基座能听能说还不够——回到开头开车的场景：**怎么分清“你在跟副驾聊天”还是“你在打断 AI”？怎么做到“插嘴改空调时不误杀后台正在查耳机的任务”？**  
2026 年 9 月，Qwen 团队同步发布了两篇直击这两个痛点的重磅报告：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_audio_live_and_agent.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_audio_live_and_agent.light.png">
    <img alt="Qwen-Audio-3.1-Realtime and Open-Source Qwen-Audio-Agent Architecture and Cockpit Benchmark" src="../../assets/deep_dives/05_qwen_audio_live_and_agent.light.png" width="100%">
  </picture>
</p>

### 3.1 `Qwen-Audio-3.1-Realtime`（支撑 `Qwen-Audio-3.1-Live`）：把「话权裁判」和「内容大脑」双路解耦

看上图上半部分 A（[arXiv:2609.25176](https://arxiv.org/abs/2609.25176)）：它并没有硬逼一个模型一边算复杂工具、一边每毫秒管抢话，而是让连续语音流同步进入**两条同构的 `Audio Encoder + LLM` 路径**：
1. **路径 ① · 全双工话权决策模型（只管“何时开口、何时闭嘴、何时恢复”）**：
   $$a_t = \pi(o_{\le t},\; h_{\le t},\; s_t)$$
   它把观测到的连续音频 $o_{\le t}$、对话历史与临时约定 $h_{\le t}$（比如你刚说过“等我说完三个条件你再答”，**当前会话临时约定优先级高于默认场景规则**！）、以及当前系统状态 $s_t$（是否正在播音或调工具）综合起来，精准区分 **4 种动作**：继续听 / 开始说 / 停播 / 打断后恢复。
   - **最关键的设计思想**：**「停播」和「要不要回答」是两件独立决策！** 听到背景人声、你在跟旁边人说话、或者随口“嗯嗯”附和时，模型懂得**不误插嘴、不乱打断自己**——实测在 FDB 1.5 上，**背景人声误答率从 3.0 的 `73%` 暴跌至 `13%`**，**对旁人说话误答率仅 `3%`**，在严格的全程零失误多人对话测试中过关率从 **`8%` 飙升至 `96%`**！
2. **路径 ② · Speech-to-Text 内容与工具模型（只管“说什么、调什么工具”）**：
   - **四步「听·想·做·说」训练飞轮**：① `Core-Cocktail SFT` 打底 → ② **音频参考多教师在策略蒸馏（$M^2$-OPD）**（把语音模型对齐强纯文本教师 logits，同时显式保留音频线索防止变“聋子”）→ ③ **自演化可执行环境 + 三级 GRPO 工具强化学习**（在真沙箱跑多轮 rollout，按**对话级终态 + 里程碑级进度 + 轮次级参数与搜索查询多样性**给分，根据错题自动演化更难环境，并专门练**口述数字/同音词/否定纠正**与**调工具前主动口头报进度**）→ ④ **三维对话策略对齐**（`Whether` 安全与能力边界、`When` 话权、`How` 声学共情——听到犹豫或哭泣会自然照顾情绪，但克制不机械复述）。
3. **上下文感知语音渲染器**：把路径 ② 的文字、对话历史、情绪/音色线索融合成流式人声，并接受路径 ① 的毫秒级门控开关。

### 3.2 开源 `Qwen-Audio-Agent`：彻底解耦「对话打断」与「后台长任务」，根治状态漂移！

如果说前一篇讲的是云端大模型怎么训，那同一天开源的 **[`Qwen-Audio-Agent`](https://github.com/QwenAudio/qwen-audio-agent)**（[arXiv:2609.25195](https://arxiv.org/abs/2609.25195)）就是**直接拿来就能用的生产级前后台编排参考实现**（看上图下半部分 B）：

- **四大核心工程抽象（正好补齐了第 04 篇 NVIDIA 双路线暴露的全部短板！）**：
  1. **混合动态执行路由（不是“全在前台”也不是“全甩后台”）**：
     - 简单即时动作（如调空调、切导航）由 **Frontend Agent 直接调工具**（平均仅 **`1.59 s`**）；
     - 复杂多步或需独立工作区的任务（如比价购物、改代码、深度调研），前台调 **`spawn_thinking`** 提交一条**自包含目标 + 约束**，由编排核发回 `task_id` 异步交由可插拔 **Backend Agent**（支持 ACP / A2A / 自定义协议，实测配 `qwen3.8-max`）在后台慢慢跑！
  2. **两条铁律级解耦**：
     - **解耦 ①：`语音打断 ≠ 取消后台任务`**——你插嘴让 AI 闭嘴改空调时，只会停播当前语音，后台查耳机任务照常推进（`queued → running → completed/failed/cancelled`），只有显式取消指令才会转发给后台；
     - **解耦 ②：`执行完成 ≠ 立刻插嘴播报`**——后台查完时如果用户正在说话，编排核先把结果暂存、同窗口合并，等合适空档再自然报出（投递失败可重试，无需重跑任务）；交易类敏感操作还支持 **Preview-and-Commit**（先预览挂起、前台问完用户授权再继续提交）。
  3. **统一环境事件协议 + 带 `revision` 校验的跨会话记忆（根治状态漂移）**：
     - 前台工具、后台工具与车机/桌面 GUI **共用同一套业务状态**；你在中控屏手动点了新目的地，系统会自动发统一环境事件，按策略选择「静默更新前台上下文 / 预约播报 / 打断播报」；
     - 记忆严格按 **`当前口头要求 > 显式偏好 > 跨会话推断偏好`** 生效，且**所有后台异步记忆更新必须通过 `revision` 校验**，彻底杜绝迟到的旧更新覆写用户最新纠正！
  4. **跨厂商开放适配器**：前端适配器可同时对接 Qwen Realtime、GPT Live、Gemini Live 等不同语音模型。

> **智能座舱 134 用例（41 工具 · 86 短任务 + 48 多步任务）实测铁证**：
> - **全前台直调**：短任务飞快（`1.49 s`），但多步任务直接崩盘（仅过 `14/48`），总成功率 **`72.39%`**，平均耗时 `6.46 s`；
> - **全委派后台**：多步涨到 `37/48`，但简单车控也要绕后台（拖慢到 `4.27 s` 且短任务成功率掉到 `71/86`），总成功率 **`80.60%`**，平均耗时 `6.85 s`；
> - **混合动态路由（前台直调短任务 + `spawn_thinking` 委派多步）**：短任务 `84/86` + 多步 `38/48`，**总成功率 `91.04%`、平均耗时 `4.73 s`——甚至反超了纯文本后端基线（`90.30% / 5.57 s`）！**

---

## 4. 开源全双工快慢脑样本：`DuplexOmni`（480 ms S1/S2）深度拆解与源码审计

上面 Qwen 3.5/3.8 和 Audio-3.1 模型权重都还在云端闭源，如果你想在本地亲手拆一套**权重、训练管线、28.73 GB Parquet 分片与服务端代码全开源**的快慢脑全双工系统，西交/北大/美团基于开源 `Qwen3-Omni` 打造的 **[`DuplexOmni`](https://github.com/MuyeHuang/DuplexOmni)**（[arXiv:2606.09186](https://arxiv.org/abs/2606.09186)）是目前开源界最透明的剖析标本：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_duplexomni_s1_s2_and_audit.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_duplexomni_s1_s2_and_audit.light.png">
    <img alt="DuplexOmni 480ms S1/S2 Dual-Parallel Pipeline, Ghost Text, Source Audit, and Ablation Cliff" src="../../assets/deep_dives/05_duplexomni_s1_s2_and_audit.light.png" width="100%">
  </picture>
</p>

### 4.1 480 ms（6 帧 × 80 ms）双重并行流水线怎么转起来？

先明确架构边界：**在 DuplexOmni 里，Qwen3-Omni 的 Thinker 和 Talker 整体合起来叫「System 1（快脑前台）」，外挂的可插拔纯文本强推理模型叫「System 2（慢脑后台）」**（论文主实验用 `Gemini-3.1-Flash-Lite`，开源桥接代码可接任意 OpenAI-compatible 流式 LLM）。

系统每攒齐 **480 ms** 音频（24 kHz 单声道 = `11,520 samples`，恰好对应 **6 个 80 ms RVQ 帧**）切一片，内部跑起**两重并行**（核验自 [`server_orchestrator.py#L193`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/inference_framework/realtime_serving/serving_core/server_orchestrator.py#L193) 与 [`omni_realtime_server.py#L500`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/inference_framework/realtime_serving/omni_realtime_server.py#L500)）：

1. **第一重并行（S1 内部：Thinker 读下一片 ∥ Talker 合成上一片）**：
   - `S1 Thinker` 吃进本片音频（+ 1 帧视频 + 历史 + 已到达的 S2 短句 `from_s2`），输出四个结构化字段：**`asr`**（用户听写）、**`tts`**（本片要念的口语）、**`tts_control`**（`[STOP]` 停播控制）、**`system2_control`**（`[THINK]` 启动/替换后台、`[WAIT]` 停止后台）；
   - `Orchestrator` 把 Thinker 捕获并因果偏移对齐的条件送进 `talker_input_queue` 后立刻返回，独立 `_talker_worker()` 后台调用 `Talker`：每片通过重建跨片前缀 `[(C_i, BOS, R_i, EOS)..., C_t, BOS]`，借助 vLLM prefix cache 预测第 0 码本 + MTP 补 15 级残差码本（目标 6 帧、最多 8 步；**必须满 6 帧且命中 EOS 才写入 Talker 历史**）并解码成 480 ms WAV。
2. **第二重并行（S1 与 S2 之间：异步短句接力）**：
   - 一旦 S1 吐出 `[THINK]`，后台 S2 异步启动推理，用中文方括号 **`【…】`** 逐段吐出极短口语要点入 FIFO 队列；
   - S1 每 480 ms 取片时（带 0.5–1.0 s 随机冷却 ≈ 隔 2–3 片），顺手从队列捞出一条 `【短句】` 塞进 `from_s2`，由 S1 自然揉进口语念出来！

### 4.2 一眼看懂「Director 导演标注」与 *Ghost Text（未播幽灵台词）*

在真实通话里，AI 说到一半被打断，**打断前半句的语调必须是“原本还打算往下说”的自然语调，绝不能听起来像早就知道要闭嘴的假录音**！DuplexOmni 的开源数据管线（[`synthesize_align_tts_to_parquet.py#L1704-L1818`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/data_pipeline/04_tts_parquet/synthesize_align_tts_to_parquet.py#L1704)）用了一个极其巧妙的 **Writer → Director** 编排法：

- 以台词 **`“先核对^时间[CUT]，再确认地点”`** 为例：
  - **`^`** 标出用户开始抢话的字符位置，**`[CUT]`** 标出助理实际闭嘴的位置，而 `[CUT]` 后面原本打算说却没说出口的 **`“，再确认地点”`** 就是论文说的 ***ghost text***！
  - **公开流水线的做法**：先拿去掉标签的**完整句子**（含未播后缀）交给 `Qwen3-TTS` 合成极其自然的连贯语音并做字级强制对齐 → 再按 `[CUT]` 对应的绝对时间戳**物理裁剪掉后面的 PCM 音频**，同时剔除截点之后的 `tts` 文本监督并在对应输出片写下 **`tts_control = "[STOP]"`**！
  - **如果是纯附和（用户只说“嗯嗯”）**：剧本只留 `^` 不写 `[CUT]`，保留完整连续音轨和 `tts`，直接教会模型“有人叠音附和时别停嘴”。

### 4.3 逐行源码审计：DuplexOmni 开源服务端暴露的 3 个并发取消暗坑

DuplexOmni 的可贵之处在于**首次把「停播 `[STOP]`」和「停后台 `[WAIT]`」写成了开源服务里的两条独立控制通道**——但逐行审完 [`omni_realtime_server.py#L246-L637`](https://github.com/MuyeHuang/DuplexOmni/blob/33bfba1a821b09c5aa66790944f9098584979d34/inference_framework/realtime_serving/omni_realtime_server.py#L246)（并做隔离控制流复现），也直接揪出了 **3 个上生产前必踩的真实暗坑**（对照上图下半部分 B）：

1. **暗坑 ① · 同片 `[STOP]` + 非空 `tts` 复开闸门，且 WAV 帧无 Epoch 标识（`#L418`、`#L562`）**：
   - 收到 `[STOP]` 时，代码先关闸 `drop_agent_audio = True` 并清桥接播放缓冲；但若同一片同时带有非空 `tts`（例如立刻接新回复），下一行马上把 `drop_agent_audio` 置回 `False`！由于上游 Talker 发来的 WAV 只带裸字节、**不带 `playback_epoch` 代次号**，重新开闸后，仍在半路上的旧片 WAV 会照常钻进扬声器造成串音；而且上游 Talker 队列、Talker 历史与客户端已收 PCM 均不在清理范围内（Mac 客户端协议缺专用 flush 事件）。
2. **暗坑 ② · `[WAIT]` 停了 S2 旧流，但没清空已入队的旧短句 `output_commands`（`#L285`、`#L305`）**：
   - `trigger_wait()` 会设 `should_stop = True` 停掉后台流，但之前已经塞进 `output_commands` 队列的旧 `【短句】`、冷却状态与历史都留在内存，后续切片仍可能把旧短句喂进 `from_s2`！另外当同片同时出现 `[WAIT]` 和 `[THINK]` 时，`if/elif` 分支会直接忽略 `[WAIT]`。
3. **暗坑 ③ · 同步等取消拖慢主循环 + 8×H20 极重部署门槛（`#L246`、`start_thinker_talker_stack.sh#L98`）**：
   - `_process_loop()` 在执行 `[THINK]` 替换或 `[WAIT]` 停止时，会同步 `await asyncio.wait_for(old_task, timeout=1.0)`，直接卡住下一片 S1 请求；
   - 权重为 **35.26B BF16（~70.5 GB）**，官方低延迟拓扑需要 **8×H20**（Thinker 4 卡 + Talker 4 卡 TP=4 + GPU 7 跑 MTP），还要另算 S2 算力（且当前桥接默认只支持单活动会话，第二路返回 409，S2 桥接也尚未接 `tools` 注册）。

<details>
<summary><b>展开查看：DuplexOmni 导演全标签表、302 万对话配比与三层 Parquet 训练数据结构</b></summary>

- **训练语料与交互配比（论文 §3.2、§4.2、表 5–7）**：约 **62 万 seeds / 302 万原始对话 / 1 万视频通话**（~70% 中文、~30% 英文，来源 UltraChat / WildChat / BELLE / COIG / no-robots / OASST2，由 `Qwen3.5-397B-A27B` 剧本标注、`Qwen3-TTS` 合成、Mimi 取前 16 层编码）。表 5 交互分布：延迟推理 `94.3%`、共享静默 `68.2%`、带停播重叠 `49.8%`、停播加重置 `41.9%`、纯附和 `3.1%`（平均 10.4 轮）。
- **开源数据分片核验（`MuyeHuang/DuplexOmni-Data`）**：公开 8.30 GB inbound + 9.26 GB outbound 元数据与 1 个 **28.73 GB** 完整训练分片 `train_e2e_codec_000000.parquet`（10,112 行，11 列含 `messages`、`audios`、`codec[16,T]`、`images`，首组含 55 `[STOP]` / 109 `[THINK]` / 5 `[WAIT]`）；约 **9 TB** 全量渲染集 `[未公开]`。
- **训练策略与 Loss**：基于 `Qwen3-Omni` 两阶段 SFT（交替冻结 Thinker / Talker，数据比 1:1），源码返回 `thinker_loss`（Thinker CE）、`ar_loss`（Talker 第 0 码本 CE）、`mlp_loss`（MTP 15 级残差码本 CE）；论文报 `128×H20`、batch 128、lr `1e-5/1e-4`。
- **Director 其余标签**：`[PEND N S]` 表示共同静默（论文 `N=1–35`，公开音频脚本 regex 实际识别 `1–10`，每秒标 2 片 = 960 ms）。

</details>

---

## 5. 全景成绩单、S1/S2 消融悬崖与架构选型指南

把 Qwen 官方 2026 新模型与开源 DuplexOmni 的关键实测摆在一起，就能把每一条路线的真实长板和短板看得清清楚楚：

### ① 开源 DuplexOmni 横向对比与「S2 消融悬崖」（论文 Table 1）

| 系统 | DuplexBench ToR (↑) | BigBench Audio (↑) | Daily-Omni 视听 (↑) | LibriSpeech WER (↓) | 响应延迟 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DuplexOmni（开源 480 ms S1 + 强 S2）** | **72.6%** | **77.2%** | 53.8% | 11.92% | **506 ms** |
| ↳ *消融：S1 + 弱 S2* | 72.1% | 50.3% | — | — | — |
| ↳ *消融：彻底移除 S2（仅留 S1）* | 65.2% | **22.2%（断崖暴跌）** | — | — | — |
| ↳ *对照：单跑纯思考 S2（无 S1）* | — | 58.9% | — | — | — |
| **MiniCPM-o 4.5**（1 s TDM） | 36.3% | 36.0% | 80.2% | — | 502 ms |
| **Qwen3-Omni-Realtime-Flash**（线上闭源） | 25.2% | 32.1% | 76.2% | 1.3% | 1,280 ms |
| **Qwen3.5-Omni-Realtime-Flash**（线上闭源） | 26.4% | 35.0% | **81.8%** | **1.1%** | 1,250 ms |
| **Gemini-3.1-Flash-Live** | 24.1% | 57.9% | — | 4.1% | 2,570 ms |

- **最震撼的一组消融**：换弱 S2 或移除 S2，**话权指标 ToR 几乎稳如泰山（`72.6% → 72.1% → 65.2%`），但复杂难题 BigBench Audio 从 `77.2%` 直接砸穿到 `22.2%`**——而且完整协同（`77.2%`）反超了单跑纯思考 S2（`58.9%`），直接证明了「S1 扛话权与口语组织 + S2 扛深度推理」的协同威力！
- **必须正视的短板**：DuplexOmni 受限于训练语料 70% 偏中文且仅 1 万段视频，**Daily-Omni（53.8%）和短语英文 ASR（1–5 词 WER 高达 25.1%）明显落后于 Qwen3.5-Omni-RT-Flash**，且 480 ms 采样窗 + 发送节拍意味着 506 ms 不可直接等同于耳边停播延迟。

### ② 2026 官方 `Qwen-Audio-3.1-Realtime` & `Qwen-Audio-Agent` 核心战绩

- **`Qwen-Audio-3.1-Realtime`**（[arXiv:2609.25176 表 8–12](https://arxiv.org/html/2609.25176#S6)）：
  - **抗干扰全双工**：FDB 1.5 背景人声误答率 **`13.0%`**（恢复播报 `87.0%`）、旁人谈话误答仅 **`3.0%`**（恢复 `96.0%`）、用户附和恢复 **`96.9%`**；多人对话整局过关率从 3.0 的 `8%` 跃升至 **`96%`**，语义控制从 `7%` 升至 **`68%`**；
  - **语音工具与安全**：FDB 3.0 工具选择 **`93.7%`**、抢话失误降至 `11.1%`、废话垫词率从 `75.9%` 压至 `29.6%`；多轮中文安全攻击成功率从 `80.5%` 骤降至 **`26.0%`**（领先对比组 6/7 项安全指标）。
- **`Qwen-Audio-Agent`**（[arXiv:2609.25195 表 2](https://arxiv.org/html/2609.25195#S4)）：
  - 座舱 134 用例（41 工具）中，**混合动态路由**拿下最高成功率 **`91.04%`** 与最低平均执行耗时 **`4.73 s`**（短任务 `1.59 s`），比纯直调快 `26.7%`、比全委派快 `30.9%`。

### 一句话架构选型指南

1. **要做云端生产级多模态/语音 Agent（最省心）**：直接用 **Qwen3.8-Omni-Flash-Realtime**（视听 1M 上下文 + 48 kHz 高清音质）或 **Qwen-Audio-3.1-Live**（极致抗背景音/多人全双工），外层套开源 **`Qwen-Audio-Agent`** 或 **`Qwen-Live-Harness`**，立刻拥有「短任务直调 + 复杂任务 `spawn_thinking` + 打断不误杀后台 + 带 `revision` 校验的统一状态」；
2. **要做完全私有化/学术研究级开源全双工改机**：以开源 **`Qwen3-Omni`（30B-A3B）** 为底座，直接参考 **`DuplexOmni`** 的 480 ms 切片、Director *ghost text* 裁剪与 S1/S2 协议——但上线前**务必先修掉上述 3 个源码并发暗坑**（补齐 `playback_epoch` + `task_epoch`、客户端 flush 事件与非阻塞取消）。
