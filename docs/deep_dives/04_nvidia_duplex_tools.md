# 04. NVIDIA 全双工工具调用双路线：VoiceChat-11B & Frontend-Backend

[← 上一篇：03 Thinking Machines](03_thinking_machines.md) · [← 深度拆解总览](README.md) · [下一篇：05 Qwen-Omni & DuplexOmni →](05_qwen_omni_and_duplexomni.md)

> **30 秒用一句话听懂这一篇在讲什么**  
> 平时语音聊天时，AI 每 80 ms 吐一个词、立刻念出声，反应飞快。但只要你突然说一句——**“帮我查一下明天北京飞上海最便宜的直飞航班”**——语音模型立刻会撞上两堵墙：  
> 1. 调外部接口需要写出一段结构化参数（如 `{"from":"PEK","to":"SHA","date":"tomorrow"}`），**嘴里总不能把大括号和引号念出来**，而且按 80 ms 慢慢吐要等好几秒；  
> 2. 查航班接口要跑 1–3 秒，这段时间**不能冷场**，查完还得立刻用自然口语念给你听。  
>  
> 2026 年 9 月，NVIDIA 背靠背发了两篇同源论文，正好把业界最核心的两种解法摆上擂台正面对比：  
> - **路线 A（`VoiceChat-11B` · “全能前台自己干”）**：给同一个语音大模型多安一只**“隐形的手”**——嘴上继续说人话，手底下悄悄全速写出查航班的 JSON 去调接口，查完把结果塞回脑子再开口告诉你；  
> - **路线 B（`Frontend-Backend` · “前台接线员 + 后台专家团”）**：语音前台**根本不学写 JSON**！它只管先说一句“好的，我马上帮您查”，同时把你的话转成文字递给后台的大模型专家团去慢慢查、整理成完整大白话，再传回前台照着念出来。

---

## 1. 先认清两位主角（极简对照）

先把两条路线的身份和真实能力摸清（源码定位对应固定提交：`NeMo-Speech.cpp` [`abb0523`](https://github.com/NVIDIA/NeMo-Speech.cpp/tree/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8)、`NVIDIA-NeMo/Speech` [`097dfe9`](https://github.com/NVIDIA/NeMo-Speech/tree/097dfe9e2f55baf653b83035868bdc89849f1b47) 与 HF 模型配置 [`443794e`](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/tree/443794ea956ef0065f001967ffd00e77f519cb39)）：

| 你最关心的问题 | 路线 A：VoiceChat-11B（全能前台） | 路线 B：Frontend-Backend（前台 + 后台专家团） |
| :--- | :--- | :--- |
| **论文与开源** | [arXiv:2609.21967](https://arxiv.org/abs/2609.21967) · **高度开源**（[11B 权重](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B) + Apache-2.0 C++ 实时引擎 [NeMo-Speech.cpp](https://github.com/NVIDIA/NeMo-Speech.cpp)） | [arXiv:2609.19334](https://arxiv.org/abs/2609.19334) · 论文与复用组件公开，**专用权重与前后台源码 `[未公开]`** |
| **谁来选工具、填参数？** | **语音模型自己**：多挂一个专用输出头直接吐 JSON | **后台纯文本大模型**（可随时从 30B 换成 235B，无需重训语音前台） |
| **等待查接口时嘴里说啥？** | 服务端从配置文件里挑一句**预先写死的安抚语**（如“请稍等”） | **前台模型自己现编**约 1 秒自然垫话（“好的，我帮您查明天飞上海的直飞”） |
| **最大强项** | 单模型部署简单（单卡 16 GB 可跑），常规聊天打断极丝滑 | 复杂多参数、多步工具链准确率大幅领先 |
| **最大短板** | **会选工具不会填参数**（复杂并行调用表现弱），建议 ≤5 个工具 | 首句正式答复慢（约 **3 秒**），且前后台记忆分开容易“对不上账” |
| **查到一半能打断换话题吗？** | **日常聊天有 100% 强打断；但工具执行期不能**（论文明示限制，第 2.3 节源码实锤） | **日常聊天有 89.5% 打断；但工具执行期强制静音锁死**（在途取消/丢旧包 `[未公开]`） |

> **阅读路线图**：为了不把两条路线搅混，先看下面这张左右对比总图建立全局印象，然后 **第 2 节先把路线 A 彻底讲透，第 3 节再拆路线 B**，最后第 4、5 节看训练绝招与真刀真枪的成绩单。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_dual_routes_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_dual_routes_architecture.light.png">
    <img alt="NVIDIA VoiceChat-11B vs Frontend-Backend Dual-Route Architectures" src="../../assets/deep_dives/04_nvidia_dual_routes_architecture.light.png" width="100%">
  </picture>
</p>

---

## 2. 先拆透路线 A（`VoiceChat-11B`）：单模型怎么“嘴说人话、手写代码”？

先只看上面总图的**左半边**。路线 A 的核心灵感非常直观：**既然平时每 80 ms 都要走一步 9B 大模型，那就给这颗大脑同时安“一张嘴”和“一只隐形的手”**。

### 2.1 用大白话认识 4 个核心部件

1. **耳朵（`FastConformer` 编码器 + 旁听字幕员 `RNN-T`）**：
   - 你的声音每 **80 ms** 被压缩成 1 个音频特征向量（只看过去不看未来，零延迟）；
   - 旁边顺手挂一个很轻量的实时语音听写器（叫 **`RNN-T`**），它干两件杂活：在网页上实时打出你说的话，顺便充当**话权失灵时的外挂保底刹车**（下节细拆）。
2. **大脑（`Nemotron-Nano-9B` 混合主干 + `1 : 1 : 2` 三路加权融合）**：
   - 它的底层不是纯 Transformer，而是 **Hybrid Mamba / Transformer 混合架构**——可以理解成把“省显存的固定记忆笔记（Mamba 递归态）”和“能精准回头查原文的注意力（Transformer KV）”混在一起；
   - **什么是图里的 `1 : 1 : 2` 融合？** 它**不是拼维度**，而是每 80 ms 把三路同维向量按权重**逐元素相加**成一个输入向量送进主干（源码 [`pipeline.cpp#L277-L285`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L277-L285)、[`pipeline.h#L47-L49`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.h#L47-L49)）：
     $$x^{(t)} = 1.0 \cdot e_{\text{audio}}^{(t)} + 1.0 \cdot e_{\text{text}}^{(t-1)} + 2.0 \cdot e_{\text{fn}}^{(t-1)}$$
     其中三项依次是「当前帧用户音频（权 `1.0`）+ 上一拍口语文本（权 `1.0`）+ 上一拍工具通道 token（权 `2.0`）」。**之所以特意把工具通道放大 2 倍**，是因为 99% 的帧里工具通道都在吐 `PAD`，只有极稀有的几十帧才会冒出 `<SOTC>` / JSON 或外部灌回来的 `<TOOL_RESPONSE>`；调高权重相当于把工具信号“音量放大一倍”，防止被连续语音和口语流稀释。
3. **一张嘴 + 一只隐形的手（共享主干上的双输出头）**：
   - 大脑每算完一步，得到一份隐藏状态，同时分给两个出口（源码 [`heads.cpp#L54`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/llm/heads.cpp#L50-L70)）：
     - **嘴（`agent-text Head`）**：只吐说给人听的口语文字，外加三个基本动作——“开始说（`BOS`）”、“停嘴（`EOS`）”、“本帧不吐词（`PAD`）”；
     - **隐形的手（`Function Head`）**：平时聊天时它一直发呆（只吐 `PAD`），一旦听出你需要调工具，它就立刻吐出暗号 **`<SOTC>`**（Start of Tool Call，“我要开始写接口调用了！”）。
4. **嗓子（`VoiceChat-TTS` 语音合成器）与「两层闭嘴机制」**：
   - 嗓子只听“嘴”的指令，不理会“手”写的 JSON，把口语文字变成自然人声（内部是 778M Gemma 3 声学主干 + 31 级 RVQ 声码器，吃 3 秒参考音色克隆声线）。
   - **为什么总图里有一条虚线从 `RNN-T` 连向 `TTS`？怎么检测让 AI 闭嘴的？**
     - RNN-T **绝不是把字幕直接喂给 TTS 去念**，而是论文 §4（*Improved turn-taking*）引入的**外挂兜底裁判**！让 AI 闭嘴实际分两层：
       1. **第一层（主力快停，~480 ms）：9B 大模型自己原生喊停**——SFT 训练专门喂过“AI 说到一半被插话 → 重叠 8 帧（640 ms）后吐 `EOS`（`</s>`, ID=2）”的样本，绝大多数日常打断由大模型自己吐 `EOS`，TTS 收到立刻静音；
       2. **第二层（慢兜底防卡死）：侧路 `RNN-T` 规则强插 `EOS` + 强制静音**（源码 [`pipeline.cpp#L1170-L1295`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1170-L1295)）。每 80 ms，`rnnt_eou_step` 只要看到 RNN-T 吐出**非 `blank` 字符**（说明是真人语音而非底噪）就把连续人声计数 `rnnt_consecutive_speech_frames + 1`，吐 `blank` 就清零并累加静音帧。接着在送进 `tts_step` 前，**`apply_rnnt_turn_taking()`** 检查 4 条硬刹车规则——命中任意一条就**强行把本帧 token 覆写为 `EOS`（2）并置 `tts_force_silence = 1` 强制 TTS 闭嘴**：
          - ① **持续插话兜底**（[`L1287-L1294`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1287-L1294)）：AI 发声中且用户连续人声 `>= rnnt_barge_in_frames`（默认 **40 帧 = 3.2 秒**，部署可调小）；
          - ② **TTS 拖音/复读防死循环**（`L1276-L1285`）：已吐出 ≥5 个有效词，但发声总帧数 `>= 16 × 有效词数`；
          - ③ **单轮绝对上限**（`L1266-L1274`）：超过可选配置的 `rnnt_max_agent_response_frames`；
          - ④ **发声中途误吐 `BOS`**（`L1212-L1216`）：直接改写为 `EOS` + 强制静音。
       - *对称补发开口*（`L1244-L1256`）：若用户说过 ≥2–3 帧人声后连续静音满 **40 帧（3.2 秒）** 大模型仍装哑巴，RNN-T 裁判也会强行注入 **`BOS`（1）** 并调用 `reset_tts_for_turn()` 重置 TTS 缓存推它开口！

---

### 2.2 跟着“查明天北京飞上海航班”走完路线 A 的 4 个瞬间

当你说完“帮我查明天北京飞上海最便宜的直飞航班”，`VoiceChat-11B` 在真实开源 C++ 引擎（[`NeMo-Speech.cpp`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1317-L1746)）里并不是一直死守 80 ms 慢吞吞地跑，而是分 4 个瞬间切换节奏：

```text
【瞬间 ① 脱离 80 ms 时钟，全速手写 JSON（叫 fast-decode）】
  隐形手吐出 <SOTC> → 后台立刻切换成“全速模式”：往大脑里塞全零静音，
  以 GPU 最高速度一口气吐完 [{"name":"search_flight", "from":"PEK", ...}] 和结束暗号 <EOTC>！
  （如果按 80 ms 一帧吐一个符号，写完这段 JSON 要 4 秒；全速模式几十毫秒就搞定！）

【瞬间 ② 嘴里播一句提前写死的安抚语（叫 SpeakingAck）】
  外部接口开始查航班。这期间服务端从配置文件里按工具名随机挑一句写死的话
  （如“好的，正在帮您查询，请稍等”），强行塞给“嘴”去念。
  ⚠️ 隐藏硬规矩：代码会在安抚语后面硬补至少 17 帧静音尾巴（最少 1.36 秒！）给 TTS 消化文本。
  哪怕航班接口 0.1 秒就秒回，结果也得排在队列里干等这 1.36 秒播完！

【瞬间 ③ 航班查回来了，全速“默读”进大脑（叫 fast-inject）】
  外部接口返回航班 JSON 后，代码再次脱离 80 ms 时钟，把结果包进 <TOOL_RESPONSE>
  全速灌回大脑（同步刷新 Attention KV 和 Mamba 递归态）。

【瞬间 ④ 恢复 80 ms 正常全双工聊天】
  大脑已经看懂了航班结果，恢复正常节拍，嘴里自然念出：
  “明天最便宜的直飞是东航上午 9 点，680 元！”
```

---

### 2.3 为什么查到一半你喊“算了改查后天”，路线 A 会叫不听？（C++ 源码实锤）

先看下面这张运行时状态机图（**先看上半部分 A**）：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.light.png">
    <img alt="NVIDIA Tool Execution Runtime State Machine and Barge-in Bottlenecks" src="../../assets/deep_dives/04_nvidia_tool_runtime_and_bargein.light.png" width="100%">
  </picture>
</p>

NVIDIA 在论文 §7 里很坦诚地写着：**工具执行期间不支持打断（Barge-in）**。翻开开源 C++ 源码，能直接看到三个非常具体的工程死穴：

1. **死穴 ①（全速写 JSON / 灌结果时，直接把新声音扔了）**：在 [`pipeline.cpp#L1610`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L1610-L1727) 里，只要 `fast-decode` 或 `fast-inject` 后台线程正在跑，主入口还没把麦克风新音频写进缓冲区就直接返回了静音——**这几十到几百毫秒里你插的话压根没进耳朵**；
2. **死穴 ②（播安抚语和苦等接口时，就算喊停也杀不掉外部接口）**：进入 `SpeakingAck` 和 `WaitingForResponse`（默认超时 125 帧 ≈ 10 秒）后，耳朵确实恢复工作了，旁听字幕员甚至能发一个 `EOS` 让安抚语立刻闭嘴——但它**既没有清空安抚语队列，也没有撤销已经发出去的航班查询**（官方 Python 参考代码同样如此，外部工具已经在线程池里跑着，后面仍可能阻塞等结果回来）；
3. **死穴 ③（收结果不核对“订单号”，也没做取消指令）**：[`s2s_realtime.cpp#L301-L555`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/server/http/s2s_realtime.cpp#L301-L555) 收到工具返回结果后直接塞进先进先出队列（FIFO），**不核对 `call_id` 对应哪次请求**，服务端也没有 `response.cancel` 取消事件。

> **这条源码证据带来的核心教训**：**“麦克风还通着、屏幕上能转写你的话” ≠ “系统能打断在途工具并作废旧结果”**——停播、杀外部任务、丢过期回包是三件必须分开设计的事。

---

## 3. 再拆透路线 B（`Frontend-Backend`）：三入双出前台 + 后台专家团全链路详解

看懂路线 A 之后，路线 B 的动机就特别好理解了：
- 路线 A 的 9B 语音大脑又要听声、又要管抢话、又要硬背几十个 API 的 JSON 格式，实在太勉强（实测后面会看到：它挑对工具的能力很强，但一填复杂参数就狂出错！）。
- 于是 NVIDIA 另一组团队干脆提出**彻底分工**：**语音前台只当“前台接线员 + 传声筒”，所有选工具、填参数、连续查多步接口的脏活累活，全交给后台最强的纯文本大模型！**

先看下面这张**路线 B 专属全链路拆解图**（上：**三入双出语音前台 + LangGraph 后端架构**；下：**逐帧五轨输入/输出时间轴与 7 大核心 Tag 速查**）：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_route_b_detail.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_route_b_detail.light.png">
    <img alt="NVIDIA Route B Frontend-Backend Detailed Architecture, Frame Timeline, and 7 Core Tags" src="../../assets/deep_dives/04_nvidia_route_b_detail.light.png" width="100%">
  </picture>
</p>

### 3.1 看清「三入双出前台 + LangGraph 后端」的真实结构

- **语音前台（80 ms `Duplex STT`，三入双出）**：
  - **三路同步输入**：每 80 ms 把「① `600M Parakeet` 流式编码器产出的当前音频帧 + ② 上一帧用户转写 ASR token（拥有**独立的 Embedding 层**）+ ③ 上一帧助手 `agent-text` token」对齐融合，送入共享主干 `Nemotron-Nano-9B-v2-Base`；
  - **单次前向，两路并行输出**：同时经由 **`ASR Head`（独立预测头）** 吐出实时用户转写（话尾以 `<user_eos>` 结束；部分评测也允许替换成外部独立流式 ASR），以及 **`Agent-Text Head`** 吐出助手口语和控制 Tag；
  - **下游 `VoiceChat-TTS`**：只播常规回复、过渡垫话和正式复述，**自动跳过 `<pf_bos>…<pf_eos>` 默读区**；常规打断时接收上游显式 `interruption token` 立刻切静音。
- **LangGraph 后端（可热插拔纯文本 ReAct 状态机）**：
  - 内部只有 **`agent` 节点**（任意指令大模型，如 Qwen3-7B / 30B / 235B，评测时关闭 thinking 模式降延迟）与 **`tools` 节点**（真实多步 API 执行器），靠条件边循环——只要 `agent` 吐出合法调用就去跑 `tools` 并回传继续规划，一旦吐出**不含工具调用的大白话**（即便前台误触发委派，或后端生成了语法非法调用，也能优雅兜底回自然语言解释）就立刻结束并传回前台；
  - 靠 **`thread-keyed checkpointer`** 按会话 ID 自动保存历次委派的消息历史，因此前端每次只需发送**本轮最新的 ASR 转写**。

### 3.2 跟着“查明天北京飞上海航班”走完路线 B 的 4 个瞬间

结合上图下半部分的逐帧时间轴，走一遍路线 B 的完整生命周期：

```text
【瞬间 ① 故意多停半拍 + 模型自己现编一句自然垫话（filler）】
  平时聊天时，你说完 0.32 秒前台就吐 <agent_bos> 接话；但一旦前台听出要查工具，
  它会刻意多顿 0.32 秒（共 0.64 秒），吐出委派暗号 <tc_bos> 替代 <agent_bos>，
  自己现编一句贴合上下文的垫话（“没问题，我马上帮您查明天北京飞上海的直飞航班”），
  约 1 秒后吐出 <tc_eos> 闭合。
  ★ 巧妙之处：趁念这 1 秒垫话的功夫，流式 ASR 顺便把你话尾最后几个字彻底听清收全！

【瞬间 ② 递小纸条给后台专家团，前台闭嘴等（强制 <pad> 静音）】
  推理引擎一检测到 <tc_eos>，立刻把 ASR 通道里截至 <user_eos> 的完整本轮转写递给 LangGraph。
  ⚠️ 后台干活的这段时间，推理引擎强制往 agent-text 灌 <pad> 锁定前台静音。

【瞬间 ③ 先“默读”后台答案，再“照着念出来”（Prefill-and-Repeat）】
  后台传回大白话答案：“明天最便宜的直飞是东航上午 9 点，680 元。”
  代码先把这句话包进 <pf_bos> 答案 <pf_eos> 灌进前台上下文——这一段只让前台“默读”（不进 TTS，训练 Loss=0）！
  紧接着再让前台从 <agent_bos> 开始，把刚默读完的答案逐字口语复述一遍送给 VoiceChat-TTS 播音！

【瞬间 ④ 恢复日常全双工】
  因为最终发声的还是前台自己，所以音色、语调和常规打断停播（上游发停播符）都和闲聊完全一致。
```

### 3.3 路线 B 全部 7 大核心 Tag 完整字典

| Tag 名称 | 所在通道 | 精确触发时机与工程语义 | 算 Loss / 播音？ |
| :--- | :--- | :--- | :--- |
| **`<agent_bos>`** | `agent-text` | **普通开说 / 正式复述起点**：常规闲聊在话尾 `+320 ms` 触发；工具轮紧跟 `<pf_eos>` 后触发，启动逐字复述 | 算 Loss · **发声** |
| **`<tc_bos>`** | `agent-text` | **工具委派起点（Tool-Call Begin）**：取代 `<agent_bos>`，故意多等 320 ms（话尾 `+640 ms`）后现编 ~1 s 垫话 | 算 Loss · 后续垫话 **发声** |
| **`<tc_eos>`** | `agent-text` | **垫话终点 + 派单发令枪（Tool-Call End）**：推理检测到它的瞬间，立刻把本轮 ASR 转写提交给 LangGraph | 算 Loss · 触发发请求 |
| **`<user_eos>`** | `ASR` | **用户转写话尾定界符**：标出本轮用户提问在 ASR 通道的终点，确保后端精准截到当前一轮完整句子 | ASR 监督 · 不发声 |
| **`<pad>`** | `agent-text` & `ASR` | **静默占位符**：空闲期占位；**后端执行期间由运行时强制灌入 `agent-text` 锁定静音**；训练预填区亦填进 ASR | 正常区算 Loss；预填区 Mask=0 · **静音** |
| **`<pf_bos>` / `<pf_eos>`** | `agent-text` | **后台答案“默读括号”（Prefill Begin/End）**：包裹后端返回的自然语言答案注入前台 KV 上下文 | **整段 Loss Mask = 0** · **不发声** |
| **TTS `interruption token`** | 上游 → TTS | **常规全双工显式停播符**：用户打断时由上游显式发给 VoiceChat-TTS 立刻切静音（共用 11B 配置 `</s>` ID=2；B 专用前台数字 ID `[未公开]`） | 运行时控制 · **立即静音** |

### 3.4 读懂路线 B 必须想通的 3 个「为什么」

1. **为什么正常聊天要顿 `0.32 s`，调工具（`<tc_bos>`）还要刻意再多顿 `0.32 s`（总共 `0.64 s`）？**
   - **正常聊天的 `0.32 s`（4 帧）是防“一闭嘴就抢话”**：用户刚说完最后一个音节时（$t=0$），流式模型根本无法预知他是说完了还是喘口气接着讲；留 320 ms 静音观察窗，相当于教模型确认用户真停顿了再接话。
   - **调工具的额外 `0.32 s`（共 640 ms = 8 帧）是防“误派单”**（论文 §4 原话：*“To trigger tool calls more reliably, we add around 320 ms of latency before `<tc_bos>`”*）：闲聊早开口顶多顺嘴搭句话，但一旦吐 `<tc_bos>` 就要派单给后台跑 2–3 秒；工具型提问又常在关键条件前停顿犹豫，多听 0.32 秒既能等全尾音，也给模型留足区分“闲聊直答 vs 必须调工具”的缓冲。
2. **怎么理解“强制往 `agent-text` 灌 `<pad>`”？**
   - 后台跑 LangGraph 时，Parakeet 依然可以持续收音，但推理引擎在每 80 ms 步里**直接把 `Agent-Text Head` 的输出强行覆写为 `<pad>`**（论文 §4 原话：*“suppress the agent output by inserting pad tokens into the agent-text channel”*）。这一招既能**封住前台的嘴防胡编幻觉**，也直接导致**工具等待期前台无法产出任何回复来接管用户新打断**。
3. **`<pf_bos>` 到 `<agent_bos>` 怎么实现？为什么不直接把后端答案丢给 TTS 念，非要“先默读、再复述”？**
   - **分工明确**：前半段 `<pf_bos> 答案 <pf_eos>` 是**代码强制灌入上下文（Prefill）**，不采样、不发声、训练 Loss 置 0；后半段 `<agent_bos> 答案` 则是**模型自己学会自回归逐字复述（Decode）**出来的。
   - **绝不能直接抄近道喂 TTS 的 3 堵墙**：
     1. **防前台大脑失忆**：绕开前台直接播音，前台 9B 的 KV Cache 里根本没有自己刚念过的航班/价格，用户紧接着追问“680 块含不含行李额”立刻断片；
     2. **补齐 80 ms 声学语速节拍（`<pad>` 排版）**：VoiceChat-TTS 死盯 12.5 Hz 帧率，需要带自然停顿 `<pad>` 的时间对齐文本流（约 3–4 词/秒）；后端纯文本是毫无间隔的紧凑裸串，直接每帧硬灌会飙到 12.5 词/秒把 TTS 撑爆。让前台自己复述，本质是**用前台学好的口语韵律把裸文本重排成 80 ms 真人语速序列**；
     3. **恢复播报期原生全双工打断**：切回 `<agent_bos>` 自回归复述后，前台立刻恢复完整全双工——用户听到一半插话改条件，9B 主干可随时原生吐停播符闭嘴并无缝承接新问题，对外始终只有单一发声管线。

### 3.5 路线 B 付出的两个现实代价

1. **等得更久，中间容易冷场**：要等前台念完 1 秒垫话 → 后台大模型跑完多步查询 → 前台再开始复述，实测从用户说完到**正式答案开口中位要等 `2.80 ~ 3.14 秒`**（如果后台还要调慢接口，垫话念完后就是干巴巴的静音）；
2. **前后台记忆分家，容易“对不上账”（状态漂移）**：前台自己记着语音聊过的全部内容，后台 LangGraph 按 `thread` 自己记着收到过的文字转写（存在叫 checkpointer 的账本里）——如果你先跟前台闲聊了一句“我预算不超过 700”，或者在查一半时突然插嘴“改成后天”，这些话如果没同步写进后台账本，后台就会失忆查错！

> **两条路线 Barge-in 能力精准划界**：日常纯聊天期，A（100%）与 B（89.5%）都有很强的原生全双工打断；**二者真正共同缺失的，是「工具正在执行 / 等待返回期间」的事务级打断接管**（停播 + 撤销在途工具 + 按 `call_id / epoch` 作废过期回包）。

<details>
<summary><b>展开查看：路线 A 与路线 B 的精确音频规格与控制符 ID 全清单（供查源码对照）</b></summary>

| 路线与通道 | 精确符号 / ID | 运行语义与源码避坑注记 |
| :--- | :--- | :--- |
| **A · 嘴（`agent-text`）** | `BOS` `<s>` = **`1`**，`EOS` `</s>` = **`2`**，`PAD` `<SPECIAL_12>` = **`12`** | 开说、停播、静默；C++（[`pipeline.cpp#L644`](https://github.com/NVIDIA/NeMo-Speech.cpp/blob/abb0523d8c9cd47737ebf0f6cbe389e5537ff0f8/src/s2s/pipeline.cpp#L644-L660)）直接按字面解析以绕开 GGUF 元数据里 `eos=12, pad=0` 的偏差 |
| **A · 隐形手（`Function`）** | `<SOTC>` = `<SPECIAL_20>` **`20`**，`<EOTC>` = `<SPECIAL_21>` **`21`**，`<EOTR>` = `<SPECIAL_22>` **`22`** | 工具调用开始、调用结束、结果结束（空闲帧监督 `PAD`）；C++ 显式解析 `SOTC/EOTC`，结果结束改由队列耗尽触发 |
| **A · 文本包装块** | `<AVAILABLE_TOOLS>`、`<TOOLCALL>`、`<TOOL_RESPONSE>`、`<TOOL_ACK_MESSAGES>` | 调用体为含 `name`/`arguments` 的 JSON 列表；C++ `strip_tool_acks` 在 prefill 前剥离 `<TOOL_ACK_MESSAGES>` 仅供运行时挑安抚语 |
| **B · 前台控制符** | `<agent_bos>`、`<tc_bos>`、`<tc_eos>`、`<pf_bos>`、`<pf_eos>`、`<pad>`、`<user_eos>`、TTS interruption token | 常规开说、委派垫话起止、预填默读起止、静音、用户转写结束；B 专用 tokenizer ID **`[未公开]`**，共用 VoiceChat-TTS 11B 的停播 `eos_token="</s>"` ID = **`2`** |
| **底层音频规格** | A 输入 16 kHz / 1,280 samples (80 ms)；FastConformer 24L 宽 1024 左看 70 帧右看 0 帧；TTS 输出 **22,050 Hz / 12.5 Hz / 31 级 RVQ (1,024)**（80 ms 文本前瞻、4–8 步 MoG refinement） | C++ WebSocket 接受 16–48 kHz 重采样，默认每调用处理 **2 帧 = 160 ms**，网络输出 **24 kHz PCM16**；B 编码器为 600M Parakeet（80 ms 帧），复用同系 VoiceChat-TTS（B 独立 codec 配置 `[未公开]`） |

</details>

---

## 4. 两条路线怎么训出来的？只记两个最值钱的训练绝招（先看图，再读原理）

先看下面这张训练配方与实测成绩对照图：**左边 A 对比两条路线怎么防模型“偷懒”或“乱背答案”；右边 B 展示最终成绩单的正面交锋**：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/04_nvidia_training_and_benchmarks.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/04_nvidia_training_and_benchmarks.light.png">
    <img alt="NVIDIA Dual Routes Training Recipes and Benchmark Comparison" src="../../assets/deep_dives/04_nvidia_training_and_benchmarks.light.png" width="100%">
  </picture>
</p>

### 4.1 训练数据从哪来？构成、合成方式与开源边界

两条路线有一个共同的工业真相：**主体语音（~90%+）并不是靠海量真人通话录音，而是用纯文本语料 + 大模型模拟多轮对白，经多音色 TTS 合成双轨音频并做 ASR 回验拼出来的**，再混入少量开源/内部真实语音做声学底料与附和增强。

- **路线 A（`VoiceChat-11B`，[附录 A Table 5](https://arxiv.org/html/2609.21967v2#A2)）**：分 **CPT → SFT** 两阶段（STT 主干 `audio_loss = 0`，TTS 与侧路 RNN-T 各自独立训练）
  - **CPT**：把 Nemotron 纯文本按句切成双角色伪对话（80% 一句换人、超 200 词强换人），双音色 TTS 合成同步双轨；配比 **`95%` 语音-文本预训练（~530k h）+ `5%` 单轮 QA（~12k h）**，无工具样本，`Function Head` 全程学 `PAD`。
  - **SFT 四大桶（归一化采样占比）**：
    - **① 智商与知识保持（`46.8%`）**：语音预训练新分片 + **纯文本知识抽取分片（占总 Loss 一半 `0.5 × L_T2T`，防失智！）** + Spoken MCQ（~24k h）+ 单轮 QA（~12k h）；
    - **② 工具调用（`26.0%`，~7.0k h / 26.8 万对话）**：绝不直念文本工具语料（满屏 URL/Markdown/代码），全靠**多代理流水线**造场景 → 可执行后端 → 口语化改写 → 多音色 TTS → ASR 回验对齐；
    - **③ 日常全双工对话（`23.8%`）**：合成双工聊天（~72k h / 430 万对话）+ 自然口语（~4.2k h）+ VoiceBench 针对性数据（~3.8k h）+ 语音指令遵循；
    - **④ 语音安全对齐（`3.4%`，~1.1k h / 4.8 万对话）**。
  - **3 种在线全双工数据增强（把普通回合数据“变”出 100% 日常打断与 93% 抗附和）**：① **Early Interruption（`p=0.1`）**随机截断助手说话并留 8 帧（640 ms）重叠后接 `EOS`；② **Backchannel 注入（样本 `p=0.05`，回合 `0.5`）**叠入响度匹配的真人录制附和音频（如 “uh-huh”）监督模型不闭嘴；③ **文本轨右移 2 帧（160 ms）**，`Function` 轨保持原时间戳。
- **路线 B（`Frontend-Backend`，[论文 §4](https://arxiv.org/html/2609.19334v2#S4)）**：在相近 VoiceChat 底座（**~530k h 预训练 + 111k h SFT**）上微调 **~9,000 步**，核心新增：
  - **流式 ASR 转写（~16k h）**：专门强化前台听写精度（派单给后端全靠它）；
  - **多轮工具委派与复述（~8.5k h，绝大多数合成）**：① 通用多轮由 Nemotron 3 Nano / Gemma-4-31B-IT / Qwen3.5-397B 生成 → LLM 裁判与口语过滤 → VoiceChat-TTS 合成 → Parakeet WER/CER 回验；② 航空/零售垂直模拟库由双 Qwen3-235B 互聊跑通成功轨迹 + Chatterbox TTS 合成用户语音。
- **真实语音底料与公开边界（严格区分「TTS 模型公开」与「合成语料未公开」）**：
  - **混入的真实语音**（核验自 [`VoiceChat-11B` HF 模型卡](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B/blob/443794ea956ef0065f001967ffd00e77f519cb39/README.md)）：公开/学术库包括 **Fisher**（LDC 许可）、**LibriVox、LibriTTS、HiFi-TTS、VCTK、PromptTTS、VoxMovies、JL-Corpus**；内部私有语音包括 **Blackwell studio recordings、Riva Speakers、PersonaPlex 训练数据**，以及在线增强用的真人附和音频。
  - **什么公开了 / 什么没公开？**
    - **✅ 公开了语音合成模型本身**：`VoiceChat-TTS` 有独立论文（[arXiv:2608.13831](https://arxiv.org/abs/2608.13831)），其 **778M Gemma 3 + 199M 31 级 RVQ 权重已随 `VoiceChat-11B` 开源**；路线 B 合成用户语音用的 `Chatterbox-TTS` 也属开源项目。
    - **❌ 未公开训练数据与合成管线源码**：两条路线的**成品 ~550k h 双工语料、7k h / 8.5k h 语音工具调用数据集、多代理数据合成脚本与提示词模板均未公开下载**（外部仅能获取上述上游通用开源文本/语音基座库）。

### 4.2 绝招 ①（路线 A）：为什么给工具内容设「213 倍」重权，还要把返回结果屏蔽 Loss？

训“隐形的手（Function Head）”会立刻踩中两个坑，NVIDIA 的解法极其教科书：
1. **对抗 99% 都是发呆帧的“偷懒陷阱”**：在每秒 12.5 帧的通话流里，99% 以上的帧都不需要调工具，标准答案全是 `PAD`。如果一视同仁算 Loss，模型只要学会**永远猜 `PAD`** 就能拿 99 分！于是路线 A 把 `Function Head` 的 **工具调用内容权重拉到了 `64`**，而把 **`PAD` 压低到 `0.3`**——高达 **`213 : 1`** 的极端权重比，硬逼着模型把每一次稀有调用都学精准！
2. **外部返回结果绝对不能算生成 Loss**：航班接口返回来的 JSON（`<TOOL_RESPONSE>`）是外部世界给的客观数据，模型怎么可能凭空猜出明天机票卖 680 还是 720？所以训练时直接把**结果正文的 Loss Mask 置 `0`**（只让它当输入上下文读进去），只保留末尾 **`<EOTR>`** 的监督，教会模型认出“结果读完了，该开口了”。

### 4.3 绝招 ②（路线 B）：怎么只花 9,000 步就教会前台“说垫话 → 闭嘴等 → 默读复述”？

路线 B 的训练巧思异曲同工：
- 它同样把塞进来的后台大白话答案 **`<pf_bos> 答案 <pf_eos>` 整段屏蔽 Loss**（因为这是后台专家写好的，不需要前台猜）；
- 前台只需要专心学三件极其简单的事：**① 什么时候该委派、② 怎么编一句 1 秒自然垫话、③ 默读完后台答案怎么一字不差地复述出来**！
- 因为任务被大幅简化，站在已有 VoiceChat 基座上只微调了约 **9,000 步（学习率 `3e-5`）** 就收敛了，且训练时故意随机给“完整工具说明”或“只给工具名和简介”，泛化能力很强。

<details>
<summary><b>展开查看：两条路线的精确训练数据规模与 Loss 权重公式（论文原始参数）</b></summary>

- **路线 A（`VoiceChat-11B`，[论文 §3](https://arxiv.org/html/2609.21967v2#S3)）**：
  - **CPT（继续预训练）**：95% 双角色伪对话 + 5% 单轮 QA（无工具，FC 纯学 `PAD`），目标 $3 \cdot \mathcal{L}_{\text{text}} + \mathcal{L}_{\text{FC}}$；
  - **SFT（微调）**：混入 **7,000 小时 / 26.8 万段**多代理合成可执行工具对话（归一化采样占比 **26%**）；随机截断助手回合留 **8 帧（640 ms）重叠**并注入用户附和；将普通 `agent-text` 目标右移 **2 帧（160 ms）** 而保持 Function 时间戳原位；
  - **SFT 总 Loss**：$\mathcal{L}_{\text{SFT}} = 0.5 \times (\mathcal{L}_{\text{text}} + \mathcal{L}_{\text{FC}}) + 0.5 \times \mathcal{L}_{\text{T2T}}$；其中 `agent-text` 权重 `BOS / EOS / 内容 / PAD = 12.5 / 7.5 / 5 / 1`，`Function` 权重 `调用内容 / SOTC / EOTC / EOTR / PAD = 64 / 6 / 6 / 3 / 0.3`；TTS 与侧路 RNN-T 独立训练。
- **路线 B（`Frontend-Backend`，[论文 §4](https://arxiv.org/html/2609.19334v2#S4)）**：
  - 底座数据 530k h 预训练 / 111k h SFT / 16k h ASR + **8.5k h 多轮工具数据**（Nemotron 3 Nano / Gemma-4-31B-IT / Qwen3.5-397B / 双 Qwen3-235B 模拟生成并经 Parakeet WER/CER 回验）；
  - 标注时序：常规 `<agent_bos>` 在话尾 +320 ms；工具轮推迟至 +640 ms 起 ~1 s filler → ~1 s 模拟等待 → `<pf_bos>…<pf_eos>`（音频静音、ASR 填 PAD、Loss 置 0）→ `<agent_bos>` 复述；额外 token 专项权重 `[未公开]`。

</details>

---

## 5. 真刀真枪的成绩单：什么时候选 A，什么时候选 B？

看表前用两句话先认识表里的两个评测名字，绝不云里雾里：
- **语音 BFCL**：业界标准函数调用考卷的语音版，越往后越难（比如 `Parallel-Multiple` 要你一句话里同时调好几个不同接口并填对所有参数；`Irrelevance` 专门考你“不该调工具时能不能忍住不乱调”）；
- **FDB3（Full-Duplex-Bench v3）**：真实带口误、犹豫、改口的真人语音工具测试，拆开打分：**选对工具没有（Selection）→ 参数填对没有（Arg）→ 整条链一次全对没有（Pass@1）→ 最终口语回答好不好（Res-Q）**。

| 评测维度 | 路线 A：VoiceChat-11B（单模型） | 路线 B：Frontend-Backend（外包 30B / 235B） |
| :--- | :--- | :--- |
| **语音 BFCL 综合准确率 (↑)** | **56.1%**（其中 `Parallel-Multiple` 仅 **27.5%**；拒乱调 `Irrelevance` 高达 **89.6%**） | 7B 后端 `71.7%` / 30B 后端 **`74.6%`**（`Parallel-Multiple` 飙升至 **61.1%**，拒乱调 `81.2%`） |
| **FDB3 选工具 → 填参数 → 整链全对 (↑)** | 选工具 **`82.5%`** → 填参数骤跌 **`42.2%`** → 整链 **`33.0%`** | 30B 后端：`74.6 / 52.8 / 44.0%`（回答质量 `54.0%`）；<br>**235B 后端**：`71.7 /` **`55.2 / 48.0%`**（回答质量 **`67.0%`**） |
| **日常全双工聊天与打断** | 平滑接话 `81.5% / 448 ms`；被打断接管 **`100% / 480 ms`**（质量 **`4.33/5`**）；听见用户附和继续说 **`93%`** | 被打断接管 `89.5% / 349 ms`（质量 `4.04/5`）；但在真实对话停顿测试（CANDOR）里，**误抢话率从 `53.2%` 恶化到了 `68.2%`** |
| **延迟与硬件门槛** | H100 4 并发每 160 ms 块仅 **118 ms p95**；本地 C++ 量化版 **单卡 ≥16 GB 显存可跑**；建议每会话 **≤5 个工具** | 话尾到垫话出口 `0.72–0.80 s`，到**正式答案出口中位 `2.80–3.14 s`**（外加外部听写约 `0.30 s`）；需同时养前台 + 大后端 |

> *口径注记*：A、B 成绩取自两篇论文各自发布表（FDB3 原定义用 Selection F1，B 表记为 `Tool-acc` 并用文本重算部分指标；B 论文另报的 `Inter 54%/51%` 是“助手抢在用户说完前开口”，不是用户打断接管），适合做清晰的方向性选型参考。

### 一句话工程选型指南
- **选路线 A（单模型双头）**：如果你的场景只有 **≤5 个简单接口**（比如控智能家居、查天气、设闹钟），追求**单卡本地部署、极简运维和最丝滑的日常打断手感**，选 A；
- **选路线 B（前后台解耦）**：如果你的场景需要**复杂多参数、多步串联 API、且希望随时把后端升级成最强大模型**，必须选 B——但要做好心理准备接受 **~3 秒首答延迟**，并自己写一套前后台状态同步机制！
