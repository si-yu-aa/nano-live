[English](README.md) | **简体中文**

# nano-live

> **用 ~1,150 行纯 PyTorch，从零手搓一个会“听声、快答、后台静默思考、调异步工具、随时被打断”的小型端到端 Live Model。**

如果你用过 **Gemini 4 Live**、**OpenAI GPT-Live**、**Moshi** 或 **Mini-Omni**，大概会好奇一个问题：

> **大模型是怎么摆脱“你一句、我等两秒、再吐一句”的对讲机模式，做到一边开口安抚你、一边在后台静默查工具和思考，中途还能被你随时打断改口的？**

市面上的商业 Live API 是黑盒，开源全模态框架又动辄几万行代码、几十 GB 语料、多卡集群才能跑起来。**`nano-live`** 走的是 `nanoGPT` / `nano-vllm` 的极简教学路线——剥掉一切重型框架黑盒，**把现代 Live Model 的全部核心原理压缩进 6 个极简 PyTorch 文件**，让你在单张消费级显卡（甚至纯 CPU 单元测试）上，亲眼看到、亲手训出一个真正的微型 Live Model。

---

## 一、从零理解：什么是 Live Model？（以及传统语音助手卡在哪里）

在 2024 年之前，几乎所有语音助手都长这样——一条**串行级联管线（Cascaded Pipeline）**：

```text
用户说话 ──► [VAD 判停] ──► [ASR 语音转文字] ──► [LLM 生成全部回答] ──► [TTS 文字转语音] ──► 播放
```

这条管线写起来简单，但天生有 **四个绕不开的硬伤**：

1. **延迟层层叠加**：必须等你说完、等 ASR 转完字、等 LLM 想完、再等 TTS 合成，首音延迟（TTFA）很容易飙到 1.5–3 秒。
2. **情绪和声学信息全丢了**：中间经过一次纯文字转写，你的语速、停顿、重音和犹豫在进 LLM 之前就已经被抹平。
3. **思考和调工具时只能“死寂冷场”（Dead Air）**：如果问题需要查航班、查日历或做多步推导，传统模型要么不经思考胡说八道，要么直接静音卡死好几秒。
4. **打断（Barge-in）非常生硬**：你在它说话或查工具中途插嘴改需求，串行管线很难优雅地取消正在跑的后台任务并把新语音无缝接进同一段上下文。

**现代 Live Model（如 Moshi、Mini-Omni、Gemini 4 Live、GPT-Live）的解法是把“听、想、查、说”统一到一条连续的时间轴上**：
* **原生听声、原生发声**：音频不经 ASR 直接编码进模型，模型也不等文字写完就并行流式吐出离散音频 Token；
* **快慢协同不冷场**：遇到复杂请求，先在几百毫秒内开口承接（*“我来查一下。”*），同时异步派发非阻塞工具并在后台**静默思考**，等工具返回后再开口汇报；
* **随时可打断**：用户在任何时刻插话，立刻取消过期后台任务、清空未播完的音频缓冲，并把新语音直接写进现有的 `KVCache` 继续对话。

`nano-live` 就是把这套完整机制拆成 **4 节基础概念课 + 6 个精简模块**，让你从第一性原理彻底吃透。

---

## 二、四个核心基础概念

### 概念 1：大模型是怎么直接“听”和“说”的？

Transformer 天生只认识向量和离散整数 Token，并不认识声波。Live Model 用两座桥梁打通声音与大模型：

* **架构选择：为什么「听」和「说」各走一条路？（连续进、离散出）**  
  你可能会奇怪：既然 Codec 自带编码器，为什么“听”不直接用 Codec 编码，反而要单独画一条编码流水线？  
  这其实是现代语音大模型的两大流派之一（**Mini-Omni、Qwen-Omni、MiniCPM-o、Freeze-Omni** 以及本项目的共同选择）：
  * **输入侧（听）走连续特征编码器**：把声音硬压成离散整数（量化）总会损失一点细节；但作为**输入**给 Transformer 看，本来就可以直接喂连续浮点数向量（就像视觉大模型用 ViT 把图片变成连续向量喂给 LLM 一样），**零量化损耗、听得更准**。
  * **输出侧（说）走离散 Codec（RVQ）**：自回归 Transformer 天生最擅长预测离散分类（Cross-Entropy），直接回归连续声波极难收敛。把输出压成离散整数后，模型就能像预测文字一样稳定预测声音。
  * 因此在 `nano-live` 里，**Codec 的编码器（Encoder）**只在准备训练数据时用来把目标语音编成离散整数标签；**推理发声**时则只调用 **Codec 的解码器（Decoder）**把模型吐出的整数变回 `.wav` 声波。（注：另一派代表 **Moshi** 则是对称设计，听和说都走同一个 Mimi Codec 的离散码本。）

* **怎么“听”（连续特征编码器）**：
  1. 麦克风录进来的 16 kHz 原始声音（PCM）每 **80 ms（1,280 个采样点）** 切一小块；
  2. 送进因果短时傅里叶变换变成 **log-Mel 频谱图**（16 帧 × 64 维梅尔频带，可理解为声音在每一瞬间各频段的能量分布）；
  3. 经过两层无重叠的 `AudioAdapter`（步幅为 2 的 `Conv1d × 2`，4 倍降采样），直接压成 **4 个连续向量（Embedding）**，像普通文字 Token 一样塞进 Transformer——**全程没有 ASR 文本转写，也没有离散量化损耗**。
* **怎么“说”（Codec 与 RVQ 离散码本）**：
  * **Codec = Coder（编码器）+ Decoder（解码器）**。你熟悉的 MP3 / Opus 就是传统音频 Codec；**Neural Audio Codec（神经音频编解码器，如 Mimi、SNAC）** 把压缩与还原换成了神经网络：训练时用它的 **Encoder** 生成离散音频目标标签，推理时用它的 **Decoder** 把模型预测出的整数还原成人耳能听的声波。
  * **RVQ（Residual Vector Quantization，残差向量量化）怎么“拆”？** 它不是复杂的 Attention 网络，而是嵌在编码器和解码器中间的一排**可学习“标准向量字典”（Codebook，代码里就是 `K` 个 `nn.Embedding` 矩阵）**。单本小字典装不下人类声音的丰富细节，大字典又会让分类头爆炸，于是 RVQ 用**「逐层补误差（像找零钱）」**的方法串联 `K` 本小字典：
    * 打个一维数字的比方——假设编码器抽出的声音特征是 **`83.72`**：
      * 第 0 层字典 `k0` 先抓主干，挑出最近的 **`80`**（残差剩 `3.72`）；
      * 第 1 层字典 `k1` 专补残差，挑出 **`3.5`**（残差剩 `0.22`）；
      * 第 2 层字典 `k2` 继续补，挑出 **`0.20`**（残差剩 `0.02`）；
      * 第 3 层字典 `k3` 收尾微调，挑出 **`0.02`**。
    * 最终这一帧声音被拆成 **4 个很小的整数 `[8, 7, 4, 2]`**；还原时只要把 4 个词条向量**直接相加**再喂给解码器即可！4 本各只有 256 词条的小字典，组合起来能表达 `256^4 ≈ 42.9 亿` 种声音状态，且天然从粗到细（`k0` 主管轮廓/音高，`k1..k3` 逐层补齐音色与质感）。

> **为什么 `nano-live` 先用 `ToyRVQCodec`，而不是一上来挂 Whisper + SNAC？**  
> 真实神经 Codec（如 Mimi / SNAC）的编码器、残差字典和解码器需要海量真人语音训练。为了让初学者**零权重下载、在单张 4090 上几分钟就跑通端到端训练**，`nano-live` 内置了一个**确定性、可逆的 4 路 `ToyRVQCodec` 作为教学平替**——直接用手工声学公式扮演“已训好的 4 码本 Codec”（`k0` 管音高、`k1/k2` 管共振峰音色、`k3` 管音量包络，可直接还原为可播放的 16 kHz `.wav`）。对核心大模型 `NanoLiveModel` 而言，两者接口 100% 一致；吃透原理后可按 [Stage 2 升级指南](docs/03_stage2_real_speech.md) 直接把 `BaseAudioCodec` 换成真实的 **Mimi / SNAC**。

---

### 概念 2：为什么需要 RVQ Delay Pattern（多码本错位延迟）和 `<audio_tail>`？

既然每一帧语音有 4 个码本 `k0, k1, k2, k3`，一个自然的问题是：**为什么不同步在同一时间步预测同一帧的 4 个码本，反而要故意把它们错开？**

在 Moshi 和 Mini-Omni 中，有一个非常经典的技巧叫 **Delay Pattern（错位延迟模式）**：让第 `k` 路码本相对文本流往后错开 `k` 步。好处有两个：
1. 生成粗码本 `k0` 时不需要等细码本，拿到当前文字就能立刻吐出 `k0`（压低首帧延迟）；
2. 等到下一步预测更细的 `k1 / k2 / k3` 时，模型已经看到了前一步已经定下来的粗码本和更多上下文，预测更稳、声音更连贯。

下面是用 `examples/inspect_delay_pattern.py` 实际打印出来的 `nano-live` 训练目标对齐表（片段节选，以 `<ack>我来查一下。</ack>` 开头和结尾为例，感受一下那条漂亮的**对角阶梯线**）：

```text
位置   当前输入        预测的文本目标    k0    k1    k2    k3   所处状态
-------------------------------------------------------------------------
 30   </user_audio>   <ack>            SIL   SIL   SIL   SIL   ack (开口准备)
 31   <ack>           0xE6 ("我"首字节) 230   SIL   SIL   SIL   ack ◄ k0 率先起步
 32   0xE6            0x88             136   219   SIL   SIL   ack ◄ k1 晚 1 步跟上
 33   0x88            0x91             145   117    23   SIL   ack ◄ k2 晚 2 步跟上
 34   0x91            0xE6             230   154    17   207   ack ◄ 四路码本全速并行！
 ...
 48   0x80            0x82 ("。"末字节) 130   141   208    80   ack (最后一个正文声学帧的 k0)
 49   0x82            <audio_tail>     SIL     7   169   200   ack ◄ 收尾第 1 步：冲刷 k1..k3
 50   <audio_tail>    <audio_tail>     SIL   SIL   131   225   ack ◄ 收尾第 2 步：冲刷 k2..k3
 51   <audio_tail>    <audio_tail>     SIL   SIL   SIL    59   ack ◄ 收尾第 3 步：收齐最后一路 k3！
 52   <audio_tail>    </ack>           SIL   SIL   SIL   SIL   ack (发声段干净闭合)
 53   </ack>          <async_call>     SIL   SIL   SIL   SIL   async_call (严格静音！)
```

看完这张表，两个初学者最容易懵的问题瞬间就透了：
* **为什么要有 3 个 `<audio_tail>`？** 因为 `k3` 比 `k0` 晚了 `K - 1 = 3` 步。最后一个字（位置 48）吐完 `k0` 时，它的 `k1, k2, k3` 还在管道里没出来！插入 3 个 `<audio_tail>` 占位步，刚好把最后一帧的 4 个码本全部收齐，再干净地闭合 `</ack>`。
* **思考的时候怎么保证模型“闭嘴不发声”？** 只要离开 `<ack>` 和 `<speak>` 段（比如进入 `<async_call>` 和 `<think>`），4 路码本的训练目标全都是 `SIL`（`AUDIO_SILENCE`），再叠加专门的静默损失项——模型从权重层面就学会了**“思考和调工具时必须闭嘴”**。

---

### 概念 3：一个模型、两条轴——「时间主干 + 深度音频头」

如果让主干 Transformer 一步同时预测 1 个文本 Token 和 4 个音频码本，4 个码本彼此之间就互相看不见，很容易音调和音色打架。

借鉴 **RQ-Transformer** 与 **Moshi** 的思想，`nano-live` 把单步生成拆成两条正交的轴：
1. **时间轴（Temporal Backbone，12 层主干 Transformer）**：沿着对话时间步 `t = 0, 1, 2, ...` 往前走，融合 RoPE、GQA、SwiGLU 和增量 `KVCache`，负责理解用户音频、规划思考步骤、决定下一个文本/控制 Token `y_t`。
2. **深度轴（DepthAudioHead，极轻的 2 层因果 Transformer）**：停在**同一个时间步 `t`** 里，把主干隐状态 `h_t` 和刚刚选好的文本向量 `emb(y_t)` 拼在一起作为条件，沿着码本深度 `k = 0 → 1 → 2 → 3` 顺次吐出 4 个音频码——前一个码本直接喂给后一个码本，既保证同一步的声学一致性，计算开销又极小。

> **顺便一提词表设计**：`nano-live` 用的是 **256 个原始 UTF-8 字节 + 19 个 Live 控制符 = 275 词表**。不需要外部 Tokenizer，中英文和 JSON 工具参数天然零 `<unk>`，Embedding 表极小，单卡训练极快。

---

### 概念 4：把「后台异步思考、非阻塞工具与打断」直接训进序列里

怎么让模型自己学会类似 **Gemini 4 Live / GPT-Live** 的“先安抚、后台查、查完报、能打断”，而不是靠外部写死的 `if/else`？

`nano-live` 的做法非常直白：**把整个实时状态机设计成显式控制 Token，让模型在统一因果序列里端到端学会状态转移！**

看一条真实的复杂请求轨迹（以 `examples/custom_tool_session.py` 实跑输出为例）：

```text
阶段 0  [用户说话]       <user_audio> 连续 Mel 向量 </user_audio>        (loss 屏蔽: MASK)
阶段 1  [🔊 立刻承接]    <ack> 我来查一下。 </ack>                        (音频激活！亚秒级开口不冷场)
阶段 2  [⚙️ 异步派发]    <async_call> {"name":"search_flights",...} </async_call>
                                                                         (静音！运行时启动 asyncio.Task 后台跑)
阶段 3  [🤫 后台思考]    <think> 核对查询条件。...                         (静音！工具在后台跑，模型边等边想)
   ├── 情况 A（正常）：  </think> ──► 后台工具完成，热注入 <tool_result>{...}</tool_result> 进 KVCache
   │                    ──► <think> 把结果说清楚。 </think>               (静音整合结果)
   │                    ──► <speak> CA104飞273分钟。 </speak>             (音频激活！正式汇报)
   │                    ──► <idle>                                       (等播放队列播完，状态回归 IDLE)
   │
   └── 情况 B（打断）：  用户突然插话！运行时立刻取消挂起的旧工具、清空未播完的 PCM 缓冲，
                        往同一个 KVCache 热写入 <user_interrupt><user_audio>新语音</user_audio></user_interrupt>
                        ──► 模型立刻放弃旧任务，重新进入 <ack> → <async_call> → <think> → <speak> → <idle>！
```

注意这里一个非常关键的设计细节：**训练数据里 `<think>` 被打断的位置（`aborted_think`）是按随机字节前缀截断的**（短到 1 个字节、长到整句），这样模型学到的是“在思考的任意一瞬间被打断都能立刻切到新意图”，而不是死记硬背固定句尾。

---

## 三、整体架构总览

把上面 4 节课拼在一起，就是 `nano-live` 的完整数据流：

```mermaid
flowchart LR
    PCM["16 kHz 用户 PCM (80 ms/块)"] --> Mel["因果 log-Mel (16帧×64维)"]
    Mel --> Adapter["AudioAdapter (无重叠 Conv1d ×2 → 4个向量)"]
    Adapter --> Backbone["时间主干 Transformer (RoPE + GQA + SwiGLU + KVCache)"]
    Events["控制符 / 异步工具结果 / 打断语音"] --> Backbone
    Backbone --> Text["文本与控制头 (275 词表)"]
    Backbone --> Depth["2层因果 DepthAudioHead"]
    Text -- "当前 token embedding" --> Depth
    Depth --> Audio["4路延迟码本 → 对齐解码 → 16 kHz WAV"]
    Text -- "NON_BLOCKING 调用" --> Tool["asyncio.Task 后台并发执行"]
    Tool -- "完成时热注入 KVCache" --> Events
```

---

## 四、循序渐进：边看边跑的 4 步动手实验

不需要一上来就开显卡训练！推荐按下面 4 个实验一步步走，每一步都有明确的观察目标：

### 环境准备

需要 Python ≥ 3.10 以及匹配版本的 PyTorch 和 `torchaudio`（本项目在 PyTorch 2.9 + CUDA 12.8 环境验证通过）。在仓库根目录安装为可编辑包：

```bash
python -m pip install -e .
```

### 实验 1：用肉眼看清“延迟错位矩阵”和 Loss 掩码（30 秒，纯 CPU）

运行可视化脚本，直接打印验证集里的一条异步工具样本和一条中途打断样本：

```bash
python examples/inspect_delay_pattern.py
python examples/inspect_delay_pattern.py --scenario interrupt
```

**重点观察什么**：
* 开头 `<user_audio>` 里的 `<mel>` 槽位全被标成 `MASK`（训练时不计算 Loss）；
* 进入 `<ack>` / `<speak>` 后，`k0 → k1 → k2 → k3` 呈对角阶梯依次亮起数字码本，结束前靠 3 行 `<audio_tail>` 收尾；
* 一旦进入 `<async_call>` 和 `<think>`，四路码本瞬间全变成 `SIL`；在 `--scenario interrupt` 中可以看到 `<think>` 在半截就被 `<user_interrupt>` 截断。

### 实验 2：亲眼看“后台工具并发 + 中途打断取消”如何运转（30 秒，纯 CPU）

```bash
python examples/custom_tool_session.py
python -m unittest discover -s tests -v
```

**重点观察什么**：
* 在 `custom_tool_session.py` 输出里，可以看到会话从 `IDLE → IN_PROGRESS`，发出 `lookup_shelf(A)` 后后台工具启动，模型不等它返回就进入 `THINK`，此时模拟打断触发 `TOOL CANCELLED lookup_shelf(A)` 并清空待播缓冲，无缝切去查 `B` 并最终回到 `IDLE`。
* 16 项单元测试大约 2 秒跑完，其中最值得一看的是 `test_fp32_cache_equivalence_with_audio_and_tool_chunk`——它严格证明了**流式分块音频 + 工具注入的增量 `KVCache` 前向，与整段一次性前向在 FP32 下数值等价（`atol=1e-4`）**。

### 实验 3：30 分钟逐文件精读全部核心代码（~1,150 行）

建议严格按数据流从下往上的顺序读这 6 个文件，读完就等于把整个系统拆解完毕：

| 建议用时 | 核心文件 | 代码行数 | 你将读懂什么 | 对应论文 / 业界参照 |
| ---: | :--- | ---: | :--- | :--- |
| 4 分钟 | [nanolive/protocol.py](nanolive/protocol.py) | 78 | 275 字节+控制符词表、4 路 RVQ 延迟/逆变换、`<audio_tail>` 边界 | [Mini-Omni][mini-omni] 交错生成、[Moshi][moshi] 码本延迟 |
| 4 分钟 | [nanolive/codec.py](nanolive/codec.py) | 112 | 保留历史样本的因果 log-Mel、`BaseAudioCodec` 接口、可逆合成波形 | [Moshi][moshi] 流式声学编解码器 |
| 7 分钟 | [nanolive/model.py](nanolive/model.py) | 236 | 无重叠 `AudioAdapter`、RoPE/GQA/SwiGLU、增量 `KVCache`、2 层 `DepthAudioHead` | [RQ-Transformer][rq]、[Moshi][moshi] 时间+深度双轴 |
| 5 分钟 | [nanolive/dataset.py](nanolive/dataset.py) | 233 | 4 类零歧义场景、`(entity, slot)` 组合留出、随机前缀打断、Loss 掩码 | [Gemini 4 Live][gemini]、[GPT-Live][gpt-live] 交互范式 |
| 4 分钟 | [nanolive/train.py](nanolive/train.py) | 137 | 联合损失（文本 + 音频 + 静默惩罚）、CUDA BF16、3 项 Live 专项验证指标 | [Mini-Omni][mini-omni] 文本/音频联合训练 |
| 6 分钟 | [nanolive/stream_infer.py](nanolive/stream_infer.py) | 360 | `LiveSession` 状态机、`asyncio.Task` 非阻塞工具、PCM 播放队列与打断回滚 | [Gemini Live 异步调用][gemini-tools]、[GPT-Live][gpt-live] |

### 实验 4：从零训练一个模型，并跑通实时流式推理

提供三档预设：`tiny`（3.9M 参数，快速冒烟）、`small`（21.0M 参数，RTX 4090 主训推荐）、`medium`（85.3M 参数，进阶扩展）。

```bash
# 1) 冒烟检查：30 步验证训练、验证、保存权重（几秒跑完）
python -m nanolive.train --preset tiny --steps 30 --batch-size 4 --num-train 80 --num-val 20 --device cuda --save-dir checkpoints/smoke

# 2) RTX 4090 正式训练（21M small 模型，默认 2,400 训练 / 240 留出验证样本）
python -m nanolive.train --preset small --steps 1000 --batch-size 8 --device cuda --save-dir checkpoints/small

# 3) 引导模式演示（用固定脚本检验协议与打断，音频码本由模型深度头实时生成）
python -m nanolive.stream_infer --demo --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/guided

# 4) 自由模式演示（完全由训练好的模型自主决定直答、安抚、调工具、静默思考与打断恢复！）
python -m nanolive.stream_infer --demo --free --device cuda --checkpoint checkpoints/small/best.pt --output-dir outputs/free
```

> 可编辑安装后，也可以直接用 `nanolive-train` 和 `nanolive-demo` 替代 `python -m nanolive.*`。两种演示模式都会打印带毫秒时间戳的完整事件时间线、首音频延迟（TTFA），并将真实播放的 16 kHz PCM 导出到 `outputs/` 下的 `.wav` 文件。

---

## 五、RTX 4090 基准测试结果

训练记录存储在 `checkpoints/*/metrics.json` 中，包含常规 Loss 以及三项专门衡量 Live 能力的验证指标：
* `control_token_acc`：关键状态切换（`<ack>` / `<async_call>` / `<think>` / `<speak>` / `<idle>`）准确率；
* `think_silence_acc`：在 `<think>` / `<async_call>` 阶段，音频头是否老老实实预测静音 `AUDIO_SILENCE`；
* `speak_active_acc`：在 `<ack>` / `<speak>` 阶段，音频头是否稳定输出有效音频码本。

| 配置 | 参数量 | 验证总损失 | 控制符准确率 | 思考静默准确率 | 发声有效率 | 吞吐 (tok/s) | 峰值显存 |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| `tiny` (30 步冒烟) | 3.9M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |
| `small` (正式训练) | 21.0M | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run |

| 演示场景（`small` 权重） | 引导模式 TTFA | 自由模式（`--free`）TTFA | 自由模式自主完成情况 | 导出 WAV |
| :--- | :--- | :--- | :--- | :--- |
| Direct（简单直答） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `direct.wav` |
| Async（异步工具+后台思考） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `async.wav` |
| Interrupt（思考中打断切换） | Pending formal RTX 4090 run | Pending formal RTX 4090 run | Pending formal RTX 4090 run | `interrupt.wav` |

---

## 六、深入阅读与 Stage 2 升级路线

如果你想进一步啃透底层数学细节，或者准备把这套骨架升级成**能听懂真人麦克风、说出自然人声**的 4090 实战版本，可以继续阅读三篇配套专题文档：

1. **[docs/01_architecture.md](docs/01_architecture.md)** — 架构与时序原理深挖（因果 STFT 历史状态、无重叠 `Conv1d` 为什么保证流式与批处理数学等价、RoPE + GQA + 增量 `KVCache` 掩码、2 层因果 `DepthAudioHead` 细节）
2. **[docs/02_training_and_eval.md](docs/02_training_and_eval.md)** — 数据、训练与评估设计（为什么必须消除直答与异步工具的意图歧义、`(entity, slot)` 组合泛化切分、`aborted_think` 随机字节截断、三项核心指标的精确计算口径）
3. **[docs/03_stage2_real_speech.md](docs/03_stage2_real_speech.md)** — Stage 2 真人语音微调指南（如何沿着 `BaseAudioCodec` 接口把 `nano-live` 替换为 **Whisper 流式编码器 + SNAC 神经编解码器 + Qwen3-0.6B 文本骨干**，在单卡 4090 上分三阶段微调真人对话模型）

本项目采用 [MIT 许可证](LICENSE) 开源。

[mini-omni]: https://openreview.net/pdf?id=5GwEMXzBOP
[moshi]: https://arxiv.org/abs/2410.00037
[rq]: https://arxiv.org/abs/2203.01941
[gemini]: https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-4-live-gemini-4-live-translate/
[gemini-tools]: https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/live-api/asynchronous-function-calling
[gpt-live]: https://developers.openai.com/api/docs/guides/live
