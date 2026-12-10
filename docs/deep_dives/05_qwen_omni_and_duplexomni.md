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

## 2. 基座四代深度拆解：Qwen-Omni（2.5 → 3 → 3.5 → 3.8）模型架构层的四次大手术

从 2025 年 3 月到 2026 年 9 月，Qwen-Omni 家族虽然名字一直延续，但模型内部几乎把**除了「Thinker（思考大脑）+ Talker（发声小脑）分工」之外的所有核心部件都重造了一遍**。

先看下面这张**四代全景演进总图**建立坐标，紧接着我们顺着数据流动的方向——**① 感知与时间轴 → ② 主干注意力与音文对齐（ARIA）→ ③ 声码器与高并发延迟**——用 3 张架构精拆图逐层解剖到底改了什么、为什么要这么改：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_omni_evolution_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_omni_evolution_architecture.light.png">
    <img alt="Qwen-Omni 4-Generation Architectural Evolution (2.5 to 3.8)" src="../../assets/deep_dives/05_qwen_omni_evolution_architecture.light.png" width="100%">
  </picture>
</p>

---

### 2.1 架构精拆 ① · 感知编码器与时间轴对齐：怎么把 10 小时音视频塞进大脑，还听出声音来自哪个方向？

先看感知层与时间轴的逐代演进图（上：**音频/空间编码器四代压缩与扩维**；下：**多模态位置编码为什么从纯 `TM-RoPE` 进化成「显式秒级文本时间戳 + 连续编号」**）：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_perception_and_temporal.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_perception_and_temporal.light.png">
    <img alt="Qwen-Omni Perception Encoders (AuT & Spatial AuT) and Multimodal Temporal Alignment Evolution" src="../../assets/deep_dives/05_qwen_perception_and_temporal.light.png" width="100%">
  </picture>
</p>

#### （1）音频编码器四代跃迁：token 密度连砍两刀（`25 Hz → 12.5 Hz → 6.25 Hz`），3.8 新增「立体声空间耳」

- **Qwen2.5-Omni（外借 Whisper-v3，25 Hz）**：输入 16 kHz 语音转 128 维 log-Mel（100 Hz），下采样 4× 到 **25 Hz（40 ms/帧）**，用 2 秒固定分块注意力。缺点很明显：**10 秒语音就要占掉 250 个音频 token**，长视频加语音瞬间撑爆上下文，且底座沿用离线 ASR 编码器，对环境音、音乐和流式缓存不够友好。
- **Qwen3-Omni（自研 `AuT v1`，12.5 Hz）**：彻底扔掉 Whisper，用 **2,000 万小时**监督音频（80% 中英伪标 ASR + 10% 多语 + 10% 音频理解）从零训练自研 **Audio Transformer（AuT）**；前端 Conv2D 做 **8× 下采样**到 **12.5 Hz（80 ms/帧）**（10 秒仅 125 token，刚好与 12.5 Hz RVQ 声码 1:1 帧率对齐），并采用 **1–8 秒动态注意力窗**同时兼顾实时流式预填缓存与离线长音频理解。
- **Qwen3.5-Omni（`AuT v2`，6.25 Hz）**：训练数据直接翻倍至 **4,000 万小时**（由 Qwen3-ASR 标注，覆盖 20+ 语种、113 种语言与中文方言，中:英:多语 = `3.5 : 3.5 : 3`）；前端升级为 **4 层 Conv2D 做 16× 下采样**，输出压低到 **`6.25 Hz`（每 token 覆盖 160 ms 语音）**——**10 秒语音只需 62.5 个 token**！再配上 250k BPE 新词表，直接解锁单次吞入 **10 小时音频或 400 秒 720p 视频**。
- **Qwen3.8-Omni（三编码器并行：新增 `Spatial AuT`）**：在「通用 `AuT`（听内容）+ 视觉塔（看画面）」之外，**首次并行挂出第三只“空间耳”——`Spatial AuT`**（[论文 §2.1–2.2](https://arxiv.org/html/2609.25611#S2.SS1)）：
  - **为什么传统语音模型听不出方向？** 传统前端先压单声道、再转 Mel 频谱取幅值扔相位，把听声辨位依赖的声道间幅值差与相位/到达时间差全抹光了；而真实多声道采集本身需要多麦硬件（如手机双/三麦、车机/会议多麦阵列、AI 眼镜），以往只是被前端驱动混成了单声道；
  - **解耦硬件 + 保留相位**：多声道输入先经声学接口统一转为 **FOA 一阶全景声（First-Order Ambisonics）**——即全向声压 `W` 加前后/左右/上下三轴 `(X, Y, Z)` 四个标准正交通道——再计算**复数 STFT 并同时保留实部与虚部**，完整保留通道间幅值与相位关系；
  - **并行分工 + 类视频位置排布**：保留 4,000 万小时单声道主 `AuT` 专听内容，`Spatial AuT` 仅作为并行空间支路投影进 Thinker，输出 token 的位置编码直接**类比视频帧内的空间 patch**（同一时间切片共享时间位置 ID 与主音频/视频对齐，同时保留各自独立的空间位置 ID），从而精准感知**声源方向、远近距离与移动轨迹**。

#### （2）视觉编码器演进：图中出现的 `SigLIP2` 是干嘛的？

说完“耳朵”，再看图里同步演进的**“眼睛”（Vision Encoder）**——它负责把原始图像和视频帧切成 patch、编码成视觉语义向量 `[V]`，再经 Adapter 投影进 Thinker 共享空间：
- **Qwen2.5-Omni**：沿用 `Qwen2.5-VL ViT`（约 **675M**，原生动态分辨率 + 窗口注意）；
- **Qwen3-Omni & Qwen3.5-Omni（切换 `SigLIP2`）**：Google 开源的新一代视觉-语言编码器（*Sigmoid Language-Image Pre-training 2*，Qwen3-Omni 基于 **`SigLIP2-So400m`** 初始化，整座视觉塔约 **543M**，Qwen3.5 Table 1 明确继续沿用 `SigLIP2`）。相比早期只做图文粗匹配的 CLIP，SigLIP2 把 **Sigmoid 图文对比 + 密集描述预测（captioning）+ 自蒸馏 + 掩码预测**合在一起训，且天然支持任意长宽比动态分辨率——参数比 2.5 更轻（`543M` vs `675M`），但对画面 **OCR 小字、细粒度物体定位与界面元素**的理解强出一截；
- **Qwen3.8-Omni**：论文 §2.1 统称为 `vision encoder`（归属 Qwen3.8-Next 视觉线，具体底层架构是否仍在 SigLIP2 上迭代 `[未公开]`）。

#### （3）多模态时间轴三代演化：为什么 3.5/3.8 不再只靠 `TM-RoPE`，而要显式插入「秒级文本时间戳」？

1. **Qwen2.5（`TMRoPE`，40 ms/ID + 2 秒硬切块）**：把 RoPE 拆成时间 $T$ / 高度 $H$ / 宽度 $W$ 三轴（纯文本三轴同号退化为 1D RoPE），时间轴直接绑死真实物理时间（每 40 ms 推进 1 个 ID，让不同帧率的视频帧和音频帧按绝对时间对齐）；但带声视频每 2 秒硬打包成一块（块内视觉全排前面、音频全排后面），块内对齐偏粗。
2. **Qwen3（`TM-RoPE`，80 ms/ID + 旋转角 `24:20:20` 交错）**：不再按 2 秒硬分组，而是把视频帧和 80 ms 音频帧直接按绝对时间 ID 合并排布。
3. **Qwen3.5 / 3.8（双保险：显式秒级文本时间戳 + `160 ms/ID` 与 `max+1` 连续接续）**：Qwen3.5 论文 §2.3 点破了纯绝对时间 `TM-RoPE` 在长视频里的两大硬伤：
   - **硬伤 ① · 视觉时间 ID 极度稀疏，提前烧爆有效位置跨度**：1 小时 1 fps 视频实际只有 `3,600` 帧，但在 40 ms/ID 下时间 ID 直接飙到 **`90,000`**（96% 的位置号被空置浪费）！`TM-RoPE` 的时间轴原本只分到 `24` 对维度，超大位置差不仅削弱了帧间近邻归纳偏置，更让远距视频帧提前撞进 RoPE 长程衰减与超窗外推区——在 Softmax 同一分母的竞争里被近处 token 指数级压制（推理时捞不回远距重点，训练时 $\alpha_{\text{far}}\to 0$ 引发梯度饥饿）；
   - **硬伤 ② · 帧率不固定，全帧率数据构造极贵**：推理时在 `0.2–5 fps` 之间动态切帧率，相邻帧跳步每次都在变，仅靠位置编码反推物理时间迫使训练数据铺满各种帧率。
   - **于是 3.5/3.8 用「双保险」拆解职责**：
     - **显式秒级文本时间戳管“绝对时间”**：在视频/视听块前直接拼 `"0.0s"`、`"600.0s"` 格式化文本（纯音频也随机间隔插），把“算时间差”交给 LLM 最拿手的文字推理，不再受制于帧率变化；
     - **底层 `TM-RoPE` 拉粗到 `160 ms/ID` + 跨模态严格从 `max(T, H, W) + 1` 连续接续**：刻度拉粗 4 倍大幅压缩 ID 跨度；且不同模态段拼接时，例如 `32×32` 图片占用了 `(T=3, H∈[3,34], W∈[3,34])`，紧随其后的文本必须从 **`(35, 35, 35)`**（而非 `(4, 4, 4)`）起步——**从抽象编码看 `(4, 4, 4)` 虽坐标唯一，但它会让占 62.5%（`40/64`）维度的 `H/W` 轴在“后文看前图”时出现大额负相对位置差（$\Delta H = -30, \Delta W = -30$），破坏纯文本预训练基座的因果正差不变量（$\Delta \ge 0$）并导致相对距离非单调**；严格按 `max + 1` 接续可保证后续模态对前面所有轴恒有 $\Delta T, \Delta H, \Delta W > 0$，稳稳撑起 256k → 1M 外推。

---

### 2.2 架构精拆 ② · Thinker → Talker 耦合升级：为什么 3.5/3.8 弃用「双轨同步」改用 `ARIA` 单轨交错？

看懂输入之后，进入最关键的“大脑怎么把话喂给发声小脑（Thinker → Talker）”。**先防一个最容易混淆的概念**：这里的**「双轨」绝不是第 01 篇 Moshi 里的 User 轨和 Agent 轨**，而是 **Talker 自己发声时的「轨 1 · 文本输入」与「轨 2 · 上一帧语音输入」**！

下面这张图用同一句再普通不过的中文 **`"在 2026 年"`**（一共 **3 个文本词**，嘴里要念 **12 帧** 80 ms 语音 ≈ 0.96 秒），逐时间步对比 Qwen3 的「双轨硬相加」为什么会撞车、以及 Qwen3.5/3.8 的 `ARIA` 单轨怎么优雅拆招：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_backbone_and_aria.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_backbone_and_aria.light.png">
    <img alt="Qwen3 Dual-Track Talker vs Qwen3.5/3.8 ARIA Single-Stream Interleave Token Flow" src="../../assets/deep_dives/05_qwen_backbone_and_aria.light.png" width="100%">
  </picture>
</p>

#### （1）先看懂 Qwen3 的「双轨逐位相加 Talker」怎么转、为什么必然错位（上图 A）

在 Qwen2.5 / Qwen3 里，Talker 分两步跑：
- **发声前（Prefill 预填阶段）**：先把 Thinker 的用户多模态隐藏态 **$H_{\text{mm}}$**（包含用户语气、背景音与画面信息）预填进 Talker 的 KV Cache（此时还没张嘴，轨 2 语音位填占位符 `codec_pad`）；
- **发声阶段（`t = 1, 2, 3, …`）**：每一步 $t$（每 80 ms 一帧），Talker 都会把**助手侧离散文本 token 的 embedding（轨 1）**与**上一帧刚生成的语音码和 $R_{t-1}$（轨 2）**直接逐位相加（$\oplus$）送进模型：

$$\text{input}_t = \text{Emb}(\text{轨 1 文本}_t) + \text{Emb}(\text{轨 2 上一帧语音 } R_{t-1})$$

把 **`"在 2026 年"`** 一帧一帧代进去看，痛点瞬间暴露：
- **`t = 1`**：`Emb("在") + Emb(BOS)` → 嘴里念出 $R_1$（`"在"`）；
- **`t = 2`**：`Emb("2026") + R₁` → 嘴里开始念 $R_2$（`"二"`）；
- **`t = 3`（开始撞车！）**：因为 `"2026"` 在文本里只占 **1 个 token**，嘴里却要念四个音节「二-零-二-六」（约 8–10 帧语音）！所以 **`t = 3` 时嘴里才刚念到 `"零"`，轨 1 却已经把下一个词 `"年"` 硬塞进向量里相加了**；
- **`t = 4 ~ 12`**：轨 1 的词早就发完了，后面只能全填空白占位符 **`PAD`**，逼着 Talker 靠死记硬背把前面欠下的「二、六、年」一点点补念完！

相反，如果遇到某些小语种（1 个短音节被 BPE 拆成 3 个碎片 subword），又会出现**文本轨太慢、语音轨太快**的反向错位。两条轨一旦码率失配，就会引发**吞词、错读、数字念糊、中英混读韵律抽搐**；而想靠音素级强制对齐器（MFA）去给 20+ 语种硬标时间轴，不仅成本极高，遇到口音和噪点还误差极大。

#### （2）Qwen3.5 / 3.8 的破局：`ARIA`（Adaptive Rate Interleave Alignment，自适应速率交错对齐，上图 B）

Qwen3.5/3.8 干脆把「双轨相加 + `PAD`」整套砍掉，把文本 token $T$ 和语音码 $R$ 压成**同一条单通道顺序序列**。它既不依赖 MFA，也不写死 `1 字 : 3 帧` 这种固定比例，只强制一条极其优雅的单调铁律——**对序列的任意前缀，累计出现的语音帧数 $N_S$ 与文本词数 $N_T$ 之比，不得超过当前整条样本的全局语/文总比**：

$$\frac{N_{S,\text{prefix}}}{N_{T,\text{prefix}}} \;\le\; \frac{N_{S,\text{global}}}{N_{T,\text{global}}}$$

拿同一句 **`"在 2026 年"`**（共 `3` 词、`12` 帧语音，所以**全局总比 = `12 / 3 = 4.0`**）手算一遍就彻底明白了：
1. **前缀 1**：先顺序放进 2 个文本词 **`[在][2026]`**（此时 $N_T = 2$，允许的累计语音上限 $= 2 \times 4.0 = 8$ 帧），于是 Talker 可以一口气连吐 **`R₁ … R₈`** 共 8 帧，稳稳念完「在二零二六」（验算：$8 / 2 = 4.0 \le 4.0$ ✓）；
2. **前缀 2**：到达上限后立刻切回喂入下一个词 **`[年]`**（$N_T = 3$，上限涨到 $3 \times 4.0 = 12$ 帧），Talker 顺势吐完 **`R₉ … R₁₂`** 念出「年」（验算：$12 / 3 = 4.0 \le 4.0$ ✓）；
3. **推理与音色双收益**：
   - **流式零互锁**：推理时 Thinker 刚吐出任意长度文本前缀，Talker 立刻顺着同一条流续吐语音码（文本槽位只吃字跳过不发声、语音槽位吐 $c_0$），彻底告别双轨同步锁和 `PAD`，中英混读与小语种各自按自身全局比自动伸缩；
   - **系统提示级音色控制**：同期把旧版单一 `speaker embedding` 升级为 **Talker 专用音色系统提示词**——直接把 `[文本风格/情感描述 + 参考音频 codec 序列]` 拼在 ARIA 单轨最前面（上图 B 紫色块），原生解锁高质量零样本音色克隆与细腻情绪/语速跟随。
4. **深一层追问：为什么约束必须是「$\le$ 每条样本全局总比」？训练时怎么采样 `<` 与 `=`？边界在哪？**
   - **三个符号各司其职**：**`≤`** 防语音跑到文本前面逼模型“未卜先知”；允许 **`<`** 才能给文本留出流式前瞻提前量，并同时兼容离线整句 TTS；右侧取**样本自身全局总比**（而非固定 `1:3`）让 29 种语言与数字自动伸缩、零 MFA 对齐。
   - **二维网格直觉（怎么决定哪儿 `<`、小多少）**：把整条训练样本看作从 $(0, 0)$ 走到 $(N_T, N_S)$ 的二维阶梯路径（右移 = 放 1 个文本词，上移 = 放 1 帧语音），连接起终点的对角线斜率就是全局比 $r = N_S / N_T$。ARIA 合法序列就是**全程不跨过对角线上方的任意阶梯路径**——工程上可通过混合采样「紧贴对角线（极低延迟）」「中段先右移留文本前瞻缓冲（适应 Thinker/Talker 速率波动）」「先走满横轴再垂直补语音（完整 TTS）」来教会模型兼容任意长度的文本前缀。
   - **理论边界与未公开细节**：单靠 `≤ 全局比` **在数学上无法 100% 杜绝局部超前**——若前半句局部语/文比远低于后半句（如前半句极快或高切分、后半句长数字/慢读），顶格贴着上界切仍可能撞进未输入的词；实际依赖**开头与中段的文本前瞻余量**以及后训练 **DPO / GSPO 罚幻觉与错读**兜底。此外，Qwen3.5/3.8 论文均**未公开** ARIA 词表中具体的文/音切换控制符命名（如段尾切回文本的停止符）、前瞻 margin 采样分布以及线上流式调度代码（`[未公开]`）。

---

### 2.3 架构精拆 ③ · 主干注意力革命（`GDN + QSA`）与声码器感受野三代跃迁（`DiT → 因果 Code2Wav → 48 kHz`）

最后看“主干内部怎么把上下文从 32k 撑到 1M”以及“末端声码器怎么砍掉右看等待并冲上 48 kHz 高清”：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen_vocoder_and_latency.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen_vocoder_and_latency.light.png">
    <img alt="Qwen-Omni Backbone Attention Layer Stack (GDN & QSA) and 3-Generation Vocoder Receptive Field Evolution" src="../../assets/deep_dives/05_qwen_vocoder_and_latency.light.png" width="100%">
  </picture>
</p>

#### （1）主干层四代换血（上图 A）：为什么 MoE 还不够，必须引入 `GDN`（定长递归）与 `QSA`（稀疏块检索）？

- **Qwen2.5（Dense Transformer，32k）**：每层全注意 + 100% 参数 FFN，长序列下计算 $O(L^2)$ 且全层 KV Cache 线性暴涨。
- **Qwen3（Sparse MoE `30B-A3B`，32k）**：Thinker（30B 仅激活 3B）和 Talker（3B 仅激活 0.3B）全部 MoE 化，**解决了“参数大容量 vs 低单步算力”的矛盾**——但**每一层依然是全 Softmax Attention**，高并发和长视频下的 KV Cache 显存搬运（I/O）依然是死穴（实测 120 s 视频 BF16 理论显存飙到 `144.8 GB`，6 并发音频首包从 `234 ms` 涨到 `1,172 ms`！）。
- **Qwen3.5（Hybrid Attention MoE：引入 `Gated DeltaNet / GDN`，256k）**：Thinker 与 Talker 双双换装混合注意力——**大部分层换成 `GDN` 线性递归层**，只间隔保留少量全注意力层！`GDN` 把历史压进一张固定大小的状态矩阵 $S_t \in \mathbb{R}^{d_v \times d_k}$（单步读取 $o_t = S_t q_t$，显存恒定 $O(1)$），并把「全局遗忘门 $\alpha_t \in (0,1)$」与「Delta Rule 定向查写」合二为一（实际运行中 $k_t, q_t$ 必须做 L2 归一化 $\|k_t\|_2 = 1$）：

$$S_t = \alpha_t S_{t-1} + \beta_t \big(v_t - \alpha_t S_{t-1} k_t\big) k_t^\top = \alpha_t S_{t-1}\big(I - \beta_t k_t k_t^\top\big) + \beta_t v_t k_t^\top$$

  - **直觉与数学要点**：$S_{t-1} k_t$ 等价于 `dict.get(k_t)`（写入前先查出该键下的旧值），再按新旧差值写入——由此同时支持**定向抹除（$v_t=0$）、定向改写（旧温度改新温度）与定向刷新补墨**；强制 $\|k_t\|_2 = 1$ 让特征值 $\alpha_t(1-\beta_t)\in(0,1)$ 保证百万步绝不数值爆炸。它把长音视频下的 KV I/O 砍掉一大截，直接把 Flash 8 并发音频首包按在 **`352 ms`**。
  - **为什么光靠 `GDN` 不够？** $d_k$ 维向量空间最多只有 $d_k$ 个严格正交的无串扰槽位（反方向 $-k$ 或非正交新键都会引发串扰/覆写），且长时间未提及的冷门记忆会随 $\alpha_t$ 慢慢褪光，因此必须保留间隔 Attention 做精确回查。
- **Qwen3.8（`GDN` + 全新 `QSA` 稀疏注意 + Sparse MoE，1M 上下文）**：上下文拉到 **1M（100 万 token）** 后，连间隔全注意力也吃不消，于是升级为 **`QSA`（Qwen Sparse Attention）**（[论文 §2.1 & §3](https://arxiv.org/html/2609.25611#S2.SS1)）：轻量 **Indexer** 先给压缩微块打分挑出 **Top-K 块**，核心 Attention 再回到选中块内对**未压缩原始 token** 做精确计算；训练分 **S3（冻结主干、用全注意力分布蒸馏 Indexer）→ S4（开启稀疏联合优化）** 两步平滑切换，形成 **`Sparse MoE` + `GDN` + `QSA`** 三合一终态。
- **客观认识 `GDN + QSA` 的四大工程权衡（没有免费午餐）**：① 线索高度分散在全片几十处的全局综合题，压缩微块可能被 Indexer 漏筛；② 多数层有损压缩对极端逐字精确核对天然弱于纯全注意；③ `QSA` 间隔层仍需保留完整 1M 原始 KV 供抽查（大幅砍了算力/带宽和多数层显存，但总显存仍随长度线性增长、未归零）；④ 异构混合层大幅推高推理引擎复杂度，且 **`GDN` 不可逆状态矩阵 $S_t$ 无法像 KV Cache 那样免费倒带**——全双工半路打断想回滚未播 token，必须配合周期状态快照（Checkpoint）重算。

#### （2）声码器三代感受野演化（上图 B）与高并发实测账单

1. **第 1 代（Qwen2.5-Omni：分块 Flow-Matching DiT + 改造 BigVGAN）**：Talker 产出 50 Hz 单条 codec 流 → **DiT 扩散模型**还原 Mel 频谱 → BigVGAN（×240）输出 24 kHz 波形。**致命瓶颈**：DiT 的带状感受野是 **`[左 2 块 | 当前块 | 右 1 块]`**，必须干等“右侧未来 1 块”生成完毕才能发声。
2. **第 2 代（Qwen3 / 3.5-Omni：16 级 RVQ + `80M MTP` + 纯因果 `200M Code2Wav`）**：彻底扔掉多步扩散和右看窗口，换用 **12.5 Hz（80 ms/帧）× 16 级 RVQ**——Talker 猜第 0 语义码本 → **`80M MTP`** 一次补齐残差 15 级声学码本（`14 ms`）→ **纯因果 ConvNet `Code2Wav`** 零右看 3 ms 直出 24 kHz 波形，**第 1 帧齐备立刻出声**！
   - **辨析 `MTP` 的真正角色**：这里的 `MTP` 并非 DeepSeek-V3 式“一次预测未来多个文字 token”的头，而是与第 01 篇 Moshi 的 **`Depth Transformer` 完全同构的帧内深度解码器**——把“每 80 ms 猜语义骨架 $c_0$”留给大 MoE Talker，把“帧内强依赖的 15 级声学细节（$c_1 \to \dots \to c_{15}$）”甩给仅 80M 的极轻 Dense 模块在单帧内 14 ms 补齐，既避免大模型算力暴涨 16 倍、又防止 16 层硬并行导致音质发闷；
   - Qwen3-Omni 1 并发理论首包 **`234 ms`**（音频）/ `547 ms`（视频）精确拆解：尾包预处理 `72 ms` + Thinker 首词 `88 ms` + Talker 首码 `57 ms` + MTP `14 ms` + Code2Wav `3 ms`（声码链合计仅占 **7%**！）；
   - 高并发实测立显 `GDN + ARIA` 威力：全注意力的 `Qwen3-Omni` 从 1→6 并发音频首包翻 5 倍至 **`1,172 ms`**，而 `Qwen3.5-Flash` 从 1→4→8 并发仅 **`235 → 298 → 352 ms`**（RTF 仅 `0.178 → 0.257`）。
3. **第 3 代（Qwen3.8-Omni：因果 2× 上采样 48 kHz + 5 阶段 MOPD/GSPO 精炼）**：在因果 `Code2Wav` 内部集成 **24 kHz → 48 kHz 高频上采样通路**（公网含网络实测音频 TTFC `978–1,026 ms`，稳态生成 **RTF `0.153` ≈ 6.5× 实时**），并通过五阶段训练（`均衡 PT → 复杂对话 CPT → 多语专家 MOPD 去外语口音 → 轻量音色 SFT → 对齐 Thinker 奖励 GSPO RL`）拉满语音自然度；配套开源桌面代理框架 **[`Qwen-Live-Harness`](https://github.com/QwenLM/Qwen-Live-Harness)** 接管桌面视听、主动提醒与后台 CLI 代理委派。

---

### 2.4 一图看全 `Qwen3.8-Omni`：所有模块的输入、输出、Token 组织与「三大自回归闭环」

把前面拆完的每一块拼回一台完整的机器，下面这张**端到端全景结构图**把 `Qwen3.8-Omni` 的全部模块、每个模块的输入/输出 Token 排列方式，以及**到底哪些模块会把“上一次的输出”重新喂回下一次输入（自回归闭环）**一次性标清：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/deep_dives/05_qwen38_full_architecture.dark.png">
    <source media="(prefers-color-scheme: light)" srcset="../../assets/deep_dives/05_qwen38_full_architecture.light.png">
    <img alt="Qwen3.8-Omni Full-Module End-to-End Architecture: Inputs, Outputs, Token Organization, and Three Autoregressive Feedback Loops" src="../../assets/deep_dives/05_qwen38_full_architecture.light.png" width="100%">
  </picture>
</p>

对照图中的 **3 条红色虚线（`↻ 闭环 ① ② ③`）**，五个核心部件的输入输出与自回归边界可以一句话记牢：

| 模块 | 输入组织形式 | 输出内容 | 会把上次输出喂回下次吗？（自回归边界） |
| :--- | :--- | :--- | :--- |
| **三路感知编码器**<br>（`Vision` / `AuT v2` / `Spatial AuT`） | 视频动态帧 / 16 kHz Mel / 多声道 FOA 复数 STFT（实+虚部） | 投影后的 `[V]`、`[A]`（6.25 Hz）、`[Sp]` 特征序列 | **不会**（纯前向滑窗编码，无反馈回流） |
| **Thinker 主干**<br>（`GDN + QSA + Sparse MoE`） | 显式秒级文本时间戳 + `[V][A][Sp]` + 用户文字 + 自己已生成文本尾 `[T₁][T₂]…`（位置编号 `+1` 严格连续） | 流式 250k BPE 文本 token $T_k$ + 前缀多模态高层隐藏态 $H_{\text{mm}}$ | **会（`↻ 闭环 ①` · 仅回流文本）**：每吐一个字 $T_k$ 拼回输入尾部预测 $T_{k+1}$；**绝不吃回 Talker 的语音码** |
| **Talker 主干**<br>（`ARIA` 单轨 Hybrid MoE） | 单通道连续序列：`[H_mm][音色 Prompt]` + 自适应交错 `[T₁][T₂][R₁]…[R₁₀][T₃][R₁₁…]` | 仅在语音槽位吐出第 0 语义主码 $c_0$ 与高层隐态 $h_t$（文本槽位不发声） | **会（`↻ 闭环 ②` · 吃回整帧 16 码和 $R_{t-1}$）**：不是只吃回自己的 $c_0$，而是等 MTP 补齐整帧 16 级码本后，**把全部 16 级 embedding 求和得到 $R_{t-1}$ 喂回下一时间步** |
| **MTP 模块**<br>（`80M` Dense） | Talker 当前帧输出 `[h_t + c₀]` | 当前帧完整 16 级 RVQ 声学码 `[c₀, c₁, …, c₁₅]`（~14 ms/帧） | **会（`↻ 闭环 ③` · 帧内 15 步深度自回归）**：在单个 80 ms 帧内部按 $c_1 \to c_2 \to \dots \to c_{15}$ 串行展开，不跨时间步 |
| **因果 `Code2Wav` + `2×` 上采样** | 当前帧 16 级 RVQ 离散码本 | 24 kHz → **48 kHz** 连续高清 PCM 波形（`RTF 0.153`） | **不会**（纯前向因果卷积；仅保留左侧卷积状态缓存保证帧间平滑，不把生成波形回流输入） |

<details>
<summary><b>展开查看：Qwen2.5 / 3 / 3.5 / 3.8-Omni 全量硬件/规格与预训练参数对照表</b></summary>

| 维度 | Qwen2.5-Omni | Qwen3-Omni | Qwen3.5-Omni | Qwen3.8-Omni |
| :--- | :--- | :--- | :--- | :--- |
| **位置编码 / 时间轴** | `TMRoPE`（40 ms/ID，2 s 音视频硬交错） | `TM-RoPE`（24/20/20 旋转角，80 ms 绝对时间轴） | 显式秒级文本时间戳 + `160 ms/ID` 跨模态连续编号 | 继承显式时间戳与连续编号，扩展至 **1M 上下文** |
| **感知编码器** | Whisper-v3（25 Hz，2 s 块注意）+ Qwen2.5-VL ViT (675M) | AuT v1（2,000 万 h，8× 下采样 **12.5 Hz**，1–8 s 动态窗）+ SigLIP2 (543M) | AuT v2（4,000 万 h，20+ 语种 `3.5:3.5:3`，4 层 Conv2D 16× → **6.25 Hz / 160 ms**）+ 250k BPE | **三塔并行**：AuT (6.25 Hz) + **Spatial AuT**（FOA 复数 STFT 实/虚部）+ Qwen3.8-Next Vision |
| **Thinker 主干** | Dense Transformer（32k） | Sparse MoE `30B-A3B`（32k） | **Hybrid Attn MoE（GDN 线性递归 + 间隔全注意）**（256k） | **GDN + QSA（Indexer 微块检索稀疏注意）+ Sparse MoE**（256k 原生 → **1M**） |
| **Talker 与声码** | 双轨 Dense Talker（50 Hz 词表 8,448）→ DiT（右看 1 块）→ BigVGAN (24 kHz) | 双轨 MoE Talker `3B-A0.3B` + MTP `80M`（16 级 RVQ×2,048）+ 因果 `Code2Wav` `200M` (24 kHz) | **ARIA 单轨自适应交错** + Hybrid Attn MoE + 音色系统提示词 + MTP + 因果 `Code2Wav` (24 kHz) | 继承 ARIA/RVQ/MTP + **48 kHz 因果 `Code2Wav`** + 5 阶段训练（含 MOPD 去口音 + GSPO RL） |
| **预训练规模** | +800B 视 / +300B 音 / +100B 视听 | 通用阶段约 **2.26T**（`0.57+0.77+0.82+0.05+0.05`） | 超 1 亿 h 音视频预训练；Talker >2,000 万 h | 原生文本→音视频 Agent 联合预训练 |
| **首包延迟与 RTF** | DiT 右看 1 块受限 | 1/4/6 并发音频 `234/728/1,172 ms`，视频 `547/1,517/2,284 ms`（RTF `0.47–0.66`） | Flash 1/4/8 并发音频 `235/298/352 ms`（RTF `0.178–0.257`）；Plus `435/619/955 ms` | 公网 API（含网络，关 VAD）：TTFT `591–618 ms`，音频 TTFC `978–1,026 ms`，视听 `1.21–1.35 s`，**RTF `0.153`** |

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
1. **路径 ① · 全双工话权决策模型（只管“何时开口、何时闭嘴、何时恢复”）**：按策略 $a_t = \pi(o_{\le t},\; h_{\le t},\; s_t)$ 综合连续音频 $o_{\le t}$、对话历史与临时约定 $h_{\le t}$（比如你刚说过“等我说完三个条件你再答”，**当前会话临时约定优先级高于默认场景规则**！）、以及当前系统状态 $s_t$（是否正在播音或调工具），精准区分 **4 种动作**：继续听 / 开始说 / 停播 / 打断后恢复。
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
