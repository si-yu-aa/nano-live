# 合成交互训练与验证

[项目首页](../README_CN.md) · [架构与时序](01_architecture.md) · [真人语音路线图](03_stage2_real_speech.md)

当前训练验证的是模型能否从确定性的合成语音和工具事件里学会交互协议。数据生成器、标签和运行时都在仓库内，可以对照同一条样本追踪模型看到了什么、要预测什么、哪段音频应该播放。

## 四类 Live 场景

[`make_scenario()`](../nanolive/dataset.py) 按索引循环分配每组 20 条样本，默认训练和验证集分别为 2,400 条和 240 条。两种语言在各类场景中交替出现。下表省略闭合符、字节内容和 `<audio_tail>`，方括号标出外部注入。

| 场景 | 每 20 条 | 顺序与监督重点 |
| --- | ---: | --- |
| `direct` | 5 | [用户语音] → `speak` → `idle`。用加法或带时间的问候测直接进入发声 |
| `async` | 7 | [用户语音] → `ack` → `async_call` → `think` → [工具结果] → `think` → `speak` → `idle`。先确认，再等待和复述结果 |
| `chain` | 4 | 第一轮查询返回后 → `think` → 第二次 `async_call` → `think` → [工具结果] → `think` → `speak` → `idle`。第二次乘法以第一次返回的数值为参数 |
| `interrupt` | 4 | [用户语音 A] → `ack` → `async_call(A)` → `aborted_think` → [用户语音 B] → `ack` → `async_call(B)` → `think` → [结果 B] → `think` → `speak(B)` → `idle`。首个调用的结果不会出现在目标时间线中 |

每段用户语音和打断语音都先由 `ToyRVQCodec.synthesize()` 生成波形，再由 `AudioFrontend` 转成真正的 Mel tensor。用户请求文本只用于合成波形。对应的 `<user_audio>` 段通过 `audio_positions` 把占位 token 的 embedding 替换为音频特征。

### 零歧义提示设计

固定交互模板需要给每个请求一个明确的首选动作。直接算术使用加法，工具算术使用乘法；其他工具请求明确指定城市、航班、日程或股票以及日期。串联请求在首轮就明确说要把查询结果乘以给定倍数；打断请求用“改问”或 “Actually” 明确替换目标。中英文模板共享结构与规范化工具参数，例如中文城市名会映射到英文城市参数。生成器和模拟工具共用 `mock_result()`，每次都能得到相同的结果。

这种设计让出错更容易定位。把加法误走工具、把乘法误走直接回复，以及引用被打断请求的结果，分别是三种可重现的协议错误。

### 按 `(entity, slot)` 留出组合

生成器先按实体索引 `e ∈ [0, 7]` 和槽位索引 `s ∈ [0, 23]` 划分组合。`(7e + 3s) % 5 == 0` 的组合进入验证集，其余进入训练集。样本再按 `seed`、索引和 split 的确定性伪随机状态从各自的组合池取样。不同样本可能复用同一组合。

实体可以是城市、航班、日程名、股票代码或第一个操作数；槽位可以映射为日期、小时或第二个操作数。训练与验证共享单项实体和槽位，验证题目要求重新组合它们。打断的两个请求各自从同一 split 取样，并使用不同实体。串联工具的第二次乘法由上一个结果派生，所以主请求参数与派生参数有不同的含义。仓库的[测试](../tests/test_nanolive.py)检查默认规模下用户提示和首层工具参数不交叉，并检查部分单项实体由两边复用。

### 为什么在原始字节上截断思考

打断版模板先把完整的 thought 文字编码成 UTF-8，均匀采样一个 `1..字节总数` 的前缀长度，再直接取 `encoded_think[:n]`。这个长度可以刚好取完整 payload，但序列里始终缺少 `</think>`，下一步就注入 `<user_interrupt>`。中文前缀甚至可能停在一个字符的中间，所以数据保持 `bytes` 并直接转换成 token ID。先解码再编码会因替换字符而改变原有字节。

这个训练样本对应的是在生成任意一个 byte 后接收用户输入的路径。前缀本身仍有文本与静默监督。前缀的最后一个输入位置要预测的是外部打断标记，所以那一行的目标被屏蔽。[对齐示例](../examples/inspect_delay_pattern.py)可以通过 `--scenario interrupt` 展示这一边界。

## Loss masking 与联合训练

对于完整序列 `tokens`，模型输入是 `tokens[:-1]`，预测目标来自 `tokens[1:]`。四路音频和思考 mask 同样从第 1 项开始。对应用户音频、工具结果和用户打断的**目标**全部设为 `-100`，这些位置仍可作为上下文供后续注意力读取。对 batch 做尾部 padding 时，文本和音频目标也用相同的忽略值。

| 损失项 | 分母 | 优化目标 |
| --- | --- | --- |
| `text_loss` | 文本目标中所有非 `-100` 的位置 | 预测下一个实际字节或协议控制符 |
| `audio_loss` | 音频目标中所有有效码槽，即 ID `0..255` | 在发声 payload 和尾部的有效槽上预测正确码值 |
| `silence_loss` | 音频目标等于 `AUDIO_SILENCE` 的码槽 | 给静默码更高概率，包括思考、调用和发声边缘的空槽 |

三项各自归一化，再计算 `loss = text_loss + 1.0 * audio_loss + 0.25 * silence_loss`，系数来自 `ModelConfig`。分母最小取 1，使某项监督为空时该项返回零。交叉熵跳过目标为 `-100` 的位置，depth head 则在 embedding lookup 前把音频的忽略值映射为 `AUDIO_PAD`。静默惩罚本身是对静默目标的交叉熵。

[`train.py`](../nanolive/train.py) 用 AdamW，CUDA 设备启用 fused optimizer 与 BF16 autocast，按步数做线性 warmup 和余弦衰减，梯度范数裁剪到 1。可用 `--preset`、`--steps`、`--batch-size`、`--lr`、`--device`、`--save-dir`、`--seed`、`--num-train`、`--num-val` 配置。三个 preset 的参数量分别为 `tiny` 3,921,312、`small`（默认）20,984,192 和 `medium` 85,268,800。每次验证后按 `val_loss` 选 `best.pt`，指标历史写入 `metrics.json`。

## 三个 Live 验证指标

验证在 teacher forcing 下计算；每项先聚合整个验证集的分子、分母，再相除。音频预测用完整词表的 argmax。这让验证能检验模型学到的静默和发声倾向，运行时则另外用协议规则约束输出。

| 指标 | 分母 | 分子 |
| --- | --- | --- |
| `control_token_acc` | 文本目标为 `<ack>`、`<think>`、`<async_call>`、`<speak>`、`<idle>` 的位置 | 预测与目标控制 ID 完全相同的位置 |
| `think_silence_acc` | `think_mask` 标出的 `think`／`async_call` 段全部未屏蔽码槽，包含相应段标记和未闭合思考前缀 | argmax 为 `AUDIO_SILENCE` 的码槽 |
| `speak_active_acc` | 所有有效目标码槽，包括 tail 上补齐的有效延迟码 | argmax 落在 `0..255` 的码槽，允许具体码值预测错误 |

发声槽的码值预测质量可从 `val_audio_loss` 判断。自由运行里的 JSON 合法率、工具名和参数匹配率、打断后新请求完成率需要通过 `--free` 的实际轨迹统计。引导模式适合核对事件顺序、工具重叠和播放路径。

### 正式 RTX 4090 运行记录

- 记录代码版本、设备、PyTorch/CUDA 版本、preset、训练步数、batch size、学习率、seed 和两边样本数。保存 `best.pt`、相应步数及 `metrics.json`。
- `tok_per_sec` 以日志区间内的矩形 batch token 槽计数，包括 padding。包含验证的区间也包含验证耗时。比较吞吐时使用相同日志口径；`peak_cuda_mb` 是 CUDA 已分配显存的峰值，代码按 MiB 计算。
- 每个场景分别记录 guided/free 的 TTFA。从第一轮用户音频输入结束计到首个 PCM 帧开始播放；时间线则从会话接收输入开始。对可重复的运行记录样本数、延迟分布和 `n/a` 次数，另外标注自由模式是否走到了预期的工具或打断分支。

实测结果发布在[项目首页](../README_CN.md#基准测试结果)。
