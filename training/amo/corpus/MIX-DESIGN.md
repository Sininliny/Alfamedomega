# 混音片段 → 多乐器 preset：训练方法（设计稿 v1，待确认）

状态：方法已由 Sinin 确认（2026-11-06，§8 四项决定见文末）。场景生成器 `mixscene.py` 已实现（§3），训练器未写。现有 `corpus-encoder` run 3 只解决“一个音符、一个乐器、一个结构”的 one-shot。本文把它扩展为：输入一段 **非 one-shot、可能是多乐器混音** 的音频，输出片段里每个乐器的 preset（以及它们演奏的音符和总线效果）。

## 1. 问题的数学表述

一个“场景”（scene）是

$$
S = \big(B,\ \{(I_k, F_k, g_k, \phi_k, N_k)\}_{k=1}^{K}\big)
$$

- $I_k$：第 $k$ 个乐器的结构与参数（就是现在 corpus encoder 的预测目标：结构族、节点算子、parameters/routing/modulation/assets）。
- $F_k$：该乐器的插入效果链（0–3 个 FX）。
- $g_k,\ \phi_k$：电平与声像。
- $N_k$：该乐器演奏的音符事件（音高、起止、力度）。
- $B$：总线效果链（混响、延迟、EQ、饱和、宽度……）。

混音由原生 DSP 渲染：

$$
x(S) = B\Big(\sum_{k=1}^{K} \mathrm{pan}_{\phi_k}\big(g_k \cdot F_k(R(I_k, N_k))\big)\Big)
$$

用户得到的 **preset** 是 $P_k = (I_k, F_k)$：AMO 是元模块化的，乐器和它的插入效果本来就在同一张图里。$B$ 单独导出成一个 FX preset，$N_k$ 导出成每个乐器一条 MIDI（试听和验证都需要它）。

距离使用已有的 `resynth.distance`（多分辨率 log-STFT L1），记作 $D(x, \hat x)$。

## 2. 为什么必须限制组合方式（你说的“升调 echo”问题）

混音到场景的映射不是单射。例如一个自带升调 echo 的合成器：

- $S_1$：1 个乐器，$F_1$ = 带移调的反馈延迟；
- $S_2$：3 个乐器，第 2、3 个是同一音色但延后若干毫秒、移高若干半音、更小声。

$x(S_1) \approx x(S_2)$，只看频谱无法区分。所以需要一个先验来选“最自然的解释”。我们用最小描述长度（MDL）形式：

$$
\mathcal{J}(S) = D\big(x, x(S)\big) + \lambda_I K + \lambda_N \sum_k |N_k| + \lambda_F \sum_k |F_k| + \lambda_B |B|
$$

取 $\lambda_I \gg \lambda_N > \lambda_F$：**多一个乐器很贵，多一些音符次之，多一个效果最便宜**。于是同一音符流经过“时移/移调/滤波/增益”得到的副本，会被优先解释成该乐器的 FX，而不是新乐器。

**“一个乐器”的定义**（训练数据按它打标签）：两个声部属于同一乐器，当且仅当其中一个能由另一个的同一音符流经过我们 FX 词表里的变换（延迟、移调、滤波、增益、声像、调制）得到。不同音色恰好演奏平行旋律（例如八度叠奏但音色不同）算两个乐器。

### 自动数量模式

$$
\hat S = \arg\min_{S} \mathcal{J}(S)
$$

网络直接预测候选和数量分布，最终用 $\mathcal J$ 在少量候选里重打分（见 §5）。

### 手动数量模式（用户规定 $K$）

$$
\hat S_K = \arg\min_{S:\ |S| = K} \Big[D\big(x, x(S)\big) + \lambda_N \textstyle\sum_k |N_k| + \lambda_F \sum_k |F_k|\Big]
$$

即在恰好 $K$ 个乐器的约束下，选融合后频谱最接近输入的组合。乐器项 $\lambda_I K$ 是常数，不再起作用。

- $K$ 小于自然数量：必须合并或舍弃。能合并的（音符流相同的叠层）合成一个 layered preset；音符流不同的只能舍弃最弱的或由一个乐器近似，频谱误差会上升，报告里如实给出。
- $K$ 大于自然数量：沿“层级阶梯”拆开（见 §3.3）：叠层拆成各层，再往下才把 echo 拆成独立乐器。用户要的数量超过最细层级时，多出的槽位拟合残差，并标注“残差槽，能量很低”。

升调 echo 合成器在 $K=1$ 下一定得到“1 个合成器 + 移调延迟”，这正是你要的限制效果。

## 3. 训练数据：算法生成的多乐器场景

新模块 `training/amo/corpus/mixscene.py`（CPU，复用 `prepare.py` 的构造采样和原生渲染）。

### 3.1 单个乐器

- 构造 $I_k$：从现有 32 个结构族里采样（LHS，同 corpus-v3），保证和 one-shot 模型同一套标签空间。
- 角色（决定音区和音符生成器）：bass、和弦/pad、lead、arp、打击（噪声/冲激/模态族）、texture。
- 音符 $N_k$：随机速度 70–160 BPM、调式、和弦进行、节奏型；打击用固定音高的 hit。片段长 4–8 s。这一步就把“非 one-shot”纳入了：同一乐器演奏多个音符、重叠、连奏、松键尾音。
- 插入 FX $F_k$：0–2 个，来自现有 fx 族，加上新的：反馈延迟（`time.ring_delay`）、**移调延迟**（`pitchtime.phase_vocoder_locked` 放在延迟反馈环里）、chorus（调制分数延迟）、小混响。

### 3.2 混音与总线

- 自然数量 $K \in [1, 8]$，权重偏向 2–4（Sinin 决定最多 8 个乐器）。
- 电平：每个乐器相对响度在 $[-18, 0]$ dB 内随机，声像随机。
- 总线 $B$：混响（`time.fdn_hadamard8` 或 `time.partitioned_convolution`）70%、延迟 30%、EQ/滤波、饱和、立体声宽度。压缩器目前仓库里没有原语，先不做（见 §8）。

### 3.3 层级标签（“阶梯”）

生成器按层级构建场景，因此每个场景天生带多种粒度的正确答案：

| 层级 | 内容 | 乐器数 |
|---|---|---|
| L0 | 叠层合并成 layered preset，echo/双声部作为 FX | $K_0$（最少） |
| L1 | 叠层拆成各自的乐器，echo 仍是 FX | $K_1$ |
| L2 | echo/移调副本也拆成独立乐器（延后、移调的音符流） | $K_2$（最多） |

L0 就是 MDL 意义下的自然解释，自动模式的目标。手动模式给 $K$ 时，取阶梯里乐器数为 $K$ 的层级做标签；阶梯里没有恰好 $K$ 的，离线枚举“舍弃最弱 / 合并同音符流”的方案，用原生渲染算 $D$，取最小者做标签。

### 3.4 必须刻意加入的难例（≥ 20% 场景）

- 移调 echo、普通 echo、乒乓延迟（标签：1 个乐器）。
- unison/八度叠层同一音色（1 个）。
- 不同音色平行或八度叠奏（2 个）。
- 呼应式（call-response）的两个相似音色（2 个）。
- 打击与有音高乐器重叠的低频冲突。

没有这些难例，模型学不到 §2 的先验。

### 3.5 规模估计（粗算，生成前再测）

实测（云端 4 核）：64 个场景 19 秒，约 1.1 核·秒/场景。100k 场景约 30 核·小时，Kaggle 4 核 CPU kernel 约 8 小时，可分片续跑。压缩后每场景约 100 KB，100k 场景约 10 GB。

## 4. 模型

### 4.1 输入

现在的 32 个时间窗 × 32 个频点太粗，看不清多个音符和多个乐器。新的输入：

- log 频率谱图，24 kHz，hop ≈ 21 ms（8 s 约 375 帧），Mid 128 个 log 频点（30 Hz–12 kHz）+ Side 32 个频点；
- 不再输入“已知演奏条件”（真实混音里没有）。音高、时序由网络自己从谱图里读。

### 4.2 结构

- 编码器：卷积前端 + Transformer（时间轴上的注意力）。
- **数量 token**：$c \in \{\text{auto}, 1, \dots, K_{\max}\}$，嵌入后拼进编码器。训练时 30% 用 auto（目标 L0），其余从阶梯里随机选一个 $K$（目标是对应层级）。
- 解码器：$K_{\max} = 8$ 个可学习的槽（数据也最多 8 个乐器）（DETR / slot attention），交叉注意编码器。每个槽输出：
  - 存在概率 $e_k$；
  - 结构族 / 节点算子 / 参数值：复用 corpus encoder 的输出头和 `TargetStats` 归一化，按族条件化；可从 run 3 权重初始化这些头；
  - 插入 FX 链：最多 3 个 FX，每个是 FX 类型 + 参数；
  - 电平、声像；
  - 音符：帧 × 128 音高的 onset/持续/力度（Onsets-and-Frames 式）；
  - 辅助输出：该乐器的时频 mask $m_k(t,f)$（源分离），用于匹配和稳定训练。
- 全局 token 输出总线 $B$ 和数量分布 $p(K)$。

手动模式：取 $e_k$ 最高的恰好 $K$ 个槽。自动模式：$e_k > 0.5$ 的槽，之后由 §5 重打分。

### 4.3 损失

槽的顺序没有意义，先用 Hungarian 匹配：

$$
\sigma^\star = \arg\min_{\sigma} \sum_{k} C\big(\text{slot}_{\sigma(k)}, \text{true}_k\big)
$$

$$
C = \alpha\,\mathrm{CE}_{\text{family}} + \beta\,\lVert W(\hat v - v)\rVert_1 + \gamma\,\lVert \log \hat Y_k - \log Y_k \rVert_1 + \delta\,(1 - \mathrm{F1}_{\text{notes}})
$$

其中 $W$ 是 run 3 的感知敏感度权重（`sensitivity.json`），$Y_k$ 是该乐器的干声 stem 谱图（生成时保留）。然后

$$
\mathcal L = \sum_{\text{matched}} \big[\mathcal L_{\text{family}} + \mathcal L_{\text{ops}} + \mathcal L_{\text{values}}^{W} + \mathcal L_{\text{FX}} + \mathcal L_{\text{notes}} + \mathcal L_{\text{mask}}\big] + \mathcal L_{\text{exist}} + \mathcal L_{B} + [c=\text{auto}]\,\mathrm{CE}(p(K), K_0)
$$

未匹配的槽只吃存在损失（目标 0）。另外约束 $\sum_k m_k \approx 1$。原生 DSP 不可微，所以混音重建距离 $D$ 不进梯度，只用于评估和推理时的重打分，这和现有 resynth 评估一致。

### 4.4 训练阶段（Kaggle T4）

1. **S1** 单乐器、非 one-shot 片段、无总线。先验收：在 one-shot 测试集上不差于 run 3（重渲染中位数 0.180）。
2. **S2** 1–3 个乐器 + 插入 FX。
3. **S3** 1–6 个乐器 + 总线 + 难例 + 数量 token 阶梯。

每阶段都可 `--resume`，沿用现有 train-a/train-b 交替 kernel。

## 5. 推理（AMO Centre “Wav to Preset”）

1. 输入 wav，选择“乐器数量：自动 / N”。
2. 切成 ≤ 8 s 的窗（有重叠）。v1 只做单窗；长曲目跨窗把槽按 preset 相似度连接，放到 v2。
3. 网络给出候选：每槽前 2 个结构族 × 阶梯相邻的 $K$（自动模式）或固定 $K$（手动），共十几个候选场景。
4. 每个候选用原生 DSP 渲染，算 $D$；自动模式按 $\mathcal J$、手动模式按带约束的目标选出最优。
5. 导出一个文件夹：每个乐器一个 preset、一个 MIDI、总线 FX preset、`report.json`（每个乐器的 stem 距离、总距离、是否残差槽），并支持单独试听每个乐器。

## 6. 评估指标

- 混音重渲染距离 $D$（主指标）；
- 匹配后每个乐器的 stem 距离；
- 自动模式数量准确率（对 L0）；
- **echo 测试集**：FX 型 echo 场景被解释成 1 个乐器的比例；
- 音符 F1；
- one-shot 回归：$K=1$ 时不差于 run 3。

## 7. 和现有部分的关系

- run 3 继续服务 one-shot 路径，新模型在 one-shot 上追平之后再替换。
- 新模型输出的每个 $P_k$ 和 corpus encoder 用同一个标签空间，所以 AMO Centre 写 preset 的代码可以共用。
- 改动集中在 `training/amo/corpus/`：新增 `mixscene.py`（场景生成）、`mixtrain.py`（训练）、`mixevaluate.py`（评估），`prepare.py`/`resynth.py` 只做小的复用性改动。

## 8. 已知限制与待定

- 只认识我们自己 32 个结构族能表达的声音。真实录音（人声、原声乐器、第三方插件）只能被近似，报告里的距离会说明近似程度。
- 仓库里没有压缩器/包络跟随类原语，总线压缩暂不建模；真实混音里的压缩会表现为残差。
- Sinin 的决定（2026-11-06）：
  1. 同时导出每个乐器的 MIDI：是；
  2. 最多 8 个乐器，8 个槽；
  3. 总线效果单独导出成 FX preset（不折叠进乐器）；
  4. $\lambda_I, \lambda_N, \lambda_F$ 在 echo 测试集上调，目标 FX 型 echo 被解释为 1 个乐器的比例 ≥ 90%，且不误合并不同音色的叠奏。

## 9. 生成器实现说明（`mixscene.py`）

- 每个 L0 乐器的 preset 是**一个** AMO 文档：corpus 构造 + 写进同一张图的插入 FX 链（放在增益级和声像节点之间，时间类 FX 放最后）。叠层 preset 用 `merge()` 把各层并联在同一文档里，共享 MIDI。测试验证合并文档的渲染与各层渲染之和逐样本相等（误差 0）。
- 八度叠层用 `transpose()`：把所有 MIDI 频率投影权重乘以 $2^{s/12}$，仍然是同一个乐器（同一音符流的变换）。
- 总线是独立的 FX 文档：两路恒等 FIR（干声）→ 双单声道滤波/饱和 → 立体声宽度 → FDN 混响与左右延迟作为 send 加到 outputMix。
- 场景按“原子”渲染（一层 × 一个 echo tap），任何层级的乐器都是原子之和，所以三个层级在总线前的混音完全一致。
- **限制 1：乐器是单音的。** corpus 构造读 MIDI 第 0 行，不是 voice_indexed 布局，所以插件里也只能单音演奏。和弦目前只能由多个乐器组成。之后要支持复音 preset，需要给构造加 voice_indexed 版本。
- **限制 2：note echo（带移调的音符回声）暂时不是原语。** 生成器里它按音符层面渲染（延后、移调、衰减的音符副本），在 L0/L1 的 preset 上以 `note_echo` 元数据存在。要让插件里的 preset 自己发出这种 echo，需要一个 MIDI echo 原语，或用 STFT→phase vocoder→ISTFT 做音频层面的移调延迟。普通（不移调）的音频 echo 已经是真实原语（`time.ring_delay.v1`）。
- 手动数量介于两个层级之间时（例如 L0=3、L2=6，用户要 4 个）的标签需要离线搜索（舍弃/合并 + 原生渲染比较），还没实现，放在训练器那一步。
- 输出：`shards/<start>/scenes.npz`（`mix` [N,376,160] fp16、`frames`、`stems` [N,8,95,64] 原子粗谱、`atom_levels` [N,8,3]、`counts` [N,3]、`split`）和 `scenes.jsonl`（完整场景描述，可以确定性地重建每个 preset 文档和音符）。`listen` 子命令写出混音和每个 L0 乐器的干声 WAV。


## 10. 训练器实现说明（`mixtargets.py`、`mixtrain.py`）

- **目标空间**（`mixtargets.py`）：每个槽 = 两层构造（结构族 + 64 维 u 坐标；`prepare.make_document(family, u)` 能逐位重建构造，只监督该族真正读取的 u 维度）、第二层移调、插入 FX 集合及参数（归一到 [0,1]）、note echo、电平、钢琴卷帘（onset / sustain / 力度 / 帧内 onset 偏移 / 时长）、辅助 stem。总线 = 6 种 FX 的有无 + 参数。混响改成由 (T60, size, damping, wet) 完全确定，所以可以精确学习。
- **反向解码**：`decode_scene` 把槽预测变回 `mixscene` 场景描述，用生成数据的同一套代码渲染、打分。测试：真值目标解码后重渲染，与原混音的距离基本为 0（20 个场景的三个层级里最差 0.05，来自八度叠层拆开后超出音域的个别音符）。
- **模型**（`mixtrain.py`，默认 11.7 M 参数）：输入谱图 → 线性 + 局部卷积 → 6 层 Transformer 编码器（第 0 个 token 是数量 token：0 = 自动，1–8 = 指定数量）→ 8 个查询槽的 4 层解码器。卷帘和 stem 头是“帧特征 × 槽特征”的乘积，保持小巧。
- **训练**：每个样本 30% 用自动 token + L0 目标，其余随机选一个层级，数量 token = 该层级的乐器数。Hungarian 匹配代价 = 结构族 CE + stem L1 + 2 × (1 − onset Dice)。损失权重见 `DEFAULT_WEIGHTS`，可用 `--loss-weights` 覆盖。
- **评估**：`mixtrain evaluate` 对每个场景跑自动和三种指定数量，解码、原生渲染，报告重渲染距离中位数、自动数量准确率，以及 echo 场景里自动数量等于 L0 的比例（§6 的 echo 指标，λ 调参用）。
- **Kaggle**：`make_kernels.py --mix` 写出 `mix-generate`（CPU，生成场景语料，`--mix-generate-args "--count-weights 1"` 可只生成单乐器）、`mix-train-a/-b`（T4，轮流续训：`kaggle_push.py mix-train build/kaggle`）和 `mix-smoke`（384 个场景的端到端检查：生成 → 训练 2 epoch → 续训 1 epoch → 重渲染评估）。冒烟测试 2026-11-06 在 T4 上通过。
- 尚未实现：介于层级之间的手动数量标签（离线搜索）、导出 MIDI / preset 文件夹给 AMO Centre。推理时多候选重打分和 λ 调参见 §11。

## 11. 推理时重打分与 λ 调参（`mixinfer.py`）

10 万场景的模型（2026-11-08）把重渲染距离从 2.71 降到 1.39，但带 FX 型 echo 的场景只有 34% 被解释成一件乐器：网络倾向于把每个 echo tap 当成独立乐器。按 §2，这一步不应该交给网络，而由目标函数 $\mathcal J$ 在候选里决定。

**候选。** 自动模式：取数量头概率最高的 3 个 $K$，每个 $K$ 解码前 $K$ 个槽；手动模式 $K$：用数量 token $K, K+1, K+2$ 解码，再经合并或丢掉最弱的槽，回到恰好 $K$ 个乐器。

**echo 合并。** 对两件乐器 $A$（先发声）和 $B$，在音符对上投票找平移 $(\Delta t, \Delta p)$，要求 $B$ 至少 60% 的音符满足 $t_b = t_a + \Delta t \pm 30\,\text{ms}$ 且 $p_b = p_a + \Delta p$，并且主层结构族相同（不同音色同节奏是真实的两件乐器，§2 的定义）。同一个 $A$ 的多个跟随者若满足 $\Delta t_j \approx j\,d$、$\Delta p_j = j\,\tau$（$j \le 3$），就合成 $A$ 的 note echo：taps $=\max j$，delay $d$，transpose $\tau$，decay $=\big(\prod_j g_j/g_A\big)^{1/\sum j}$ 的几何平均（夹到 $[0.35, 0.75]$）。每合并一组产生一个新候选，所以中间状态也参与打分。在真值 L2 分解上，合并后 97% 的场景恰好回到 L1 数量，渲染距离不变（$|\Delta D| < 10^{-3}$），音符数下降。

**打分。** 每个候选用原生 DSP 渲染，
$$
\mathcal J(S) = D + \lambda_I K + \lambda_N N + \lambda_F (F + B),
$$
$N$ 是存下来的音符数（echo tap 不存音符，这正是合并更便宜的原因），$F$ 是插入效果数加 note echo 数，$B$ 是总线效果数。手动模式去掉 $\lambda_I K$ 项，只在恰好 $K$ 件乐器的候选里选。

**调参。** 每个候选的 $(D, K, N, F, B)$ 只算一次并缓存，λ 在网格上离线搜索（验证集 200 场景）：先尽量达到 echo 场景自动数量 = L0 的比例 ≥ 90%，再最大化整体自动数量准确率，最后取更小的中位 $D$。在测试集 200 场景上报告，并单独报告“不同音色叠奏”场景的数量准确率和过度合并率，确保没有把真实的第二件乐器合并掉。Kaggle CPU 任务：`make_kernels.py --mix` 生成的 `amo-mix-rescore`。

## 12. 两段式：分轨 + 单乐器编码器（Sinin 2026-11-12 选定）

**为什么。** §11 的重打分没起作用，原因是每件乐器的音色参数接近瞎猜（u1 误差 0.227，瞎猜 0.25），整体重渲染距离 $D\approx1.4$，远大于不同候选之间的差别，$\mathcal J$ 没有依据。单乐器编码器（run 3）在单音上的重渲染距离中位数是 0.18，它已经学会了音色；混音模型擅长的是结构、数量和音符。两段式把两件事分开。

**流程。** 输入混音 $x$（STFT 记作 $X(t,f)$）：

1. 混音模型给出 $K$ 个槽：音符 $N_k$、粗分轨能量 $\hat P_k(t,b)=10^{\hat s_k(t,b)}$（64 个对数频带，hop 2048）、总线 FX。
2. **分轨（软掩码）。** 把 $\hat P_k$ 在时间上插值到 STFT 帧、在频率上按频带展开到每个 bin，取
$$
M_k(t,f)=\frac{\hat P_k(t,b(f))}{\sum_j \hat P_j(t,b(f))+\varepsilon},\qquad y_k=\mathrm{iSTFT}\big(M_k\,X\big),
$$
两个声道用同一个掩码。$\sum_k M_k = 1$，所以 $\sum_k y_k = x$。
3. **参考音。** 在 $N_k$ 里选最多 3 个“干净”的音：音高在编码器训练范围 34–69 内优先，到同一槽下一个音的间隔最长。每个参考音截取 $[t_0-5\,\text{ms},\ t_0+\min(2.4\,\text{s},\ \text{间隔})]$，不足 1.2 s 补零，音高和力度取自 $N_k$，note-off 取音长夹到 $[0.32, 0.62]$ s（编码器训练时的范围）。
4. **编码与挑选。** 每个参考音给编码器猜一次（最好的参考音再加第二候选结构族），得到至多 4 个候选构造 $c$。每个候选用该槽完整的音符 $N_k$ 渲染，增益按 RMS 对齐到 $y_k$，选分轨距离 $D_k(c)=D\big(y_k, g\,r(c,N_k)\big)$ 最小的。
5. **组装。** 每个槽是一件乐器：构造 $c_k^\*$、增益 $g_k$、音符 $N_k$；保留混音模型预测的时间类效果（插入 echo、note echo），其余静态音色效果已被编码器吸收进构造，不再叠加。总线 FX 用混音模型的预测。整体渲染后算 $D(x,\hat x)$，然后再走 §11 的重打分。

**先测上限（oracle）。** 用真值 L2 原子分轨（每层每个 echo tap 一轨，带插入 FX 和增益）和真值音符代替第 1–2 步，只测第 3–5 步：如果这时整体 $D$ 仍然接近 1.4，说明编码器在多音乐句上不够用，两段式不值得继续；如果明显降低（目标 < 0.8），再接上真实的分轨。同时报告“真实分轨 + 混音模型自己的音色参数（增益重估）”作为对照，分清改进来自编码器还是来自增益重估。

**已知限制。** 64 个频带的掩码分不开同一频带里重叠的两个和声；编码器只认识 24 个乐器结构族、单音、34–69 的音高范围，超出范围的音会更差；插入 FX 里的滤波和失真被编码器近似吸收，导出时不再是单独的 FX 节点。

## 13. 分轨编码器（Sinin 2026-11-12 选定）

**为什么。** §12 的上限测试里，就算给 run 3 编码器一个干净的、和它训练格式一样的单音，结构族也只猜对 31%（它自己的测试集上是 87%），分轨距离 1.19；而真值构造对同一分轨的距离只有 0.125。所以瓶颈是分布不匹配：混音场景里的乐器带插入效果（滤波、失真、phaser、FIR、echo），音域 24–88，参数 $u$ 均匀采样，演奏的是整段乐句。分轨编码器直接在同一个生成器产出的“单件乐器乐句”上训练。

**一个样本 = 一个 L2 原子。** 原子是一件乐器的一层的一个 echo tap（§3.3），它的标签是 `level_units(scene, "L2")` 里对应的单元：结构族 $f$、坐标 $u\in[0,1]^{64}$（只监督 `used_dims(f)`）、插入效果集合和参数。层的移调已折进音符，所以构造本身不带移调。

**输入。** 分轨 $y$ 的 Mid/Side 对数频带谱（128 + 32 个频带，hop 1024，最多 188 帧，相对分轨自身的 RMS），加上该原子的钢琴卷帘（起音、持续、力度三个通道，85 个音高），两者逐帧拼接。音符是输入，不是输出：推理时来自混音模型，训练时用真值并加扰动（起音 ±20 ms，力度 ±0.1，以 10% 的概率删掉或多出一个音）。

**分轨的两种来源（数据增强）。** 40% 的样本用干净的原子分轨；60% 用 §12 的软掩码从混音里分出来、掩码用真值频带能量。这样模型见过掩码分轨带来的泄漏和空洞，推理时混音模型给出的掩码只会更差，所以训练里再以 50% 的概率给真值频带能量加 $\mathcal N(0, 0.3)$ 的对数噪声。

**模型。** 钢琴卷帘（起音、持续、力度 × 85 个音高，hop 1024）投影到 64 维后和频带特征拼接，线性投影到 256 维，2 个步长为 2 的一维卷积块（189 帧 → 48 个 token），4 层 Transformer，注意力池化，然后四个头：结构族（24 类）、每个结构族一组 64 维 $u$（sigmoid，取真值族那一组算损失，推理时取预测族）、插入效果存在（7 个，BCE）、插入效果参数（只在存在时算 L1）。约 5M 参数。

**损失。**
$$
L = \mathrm{CE}(f) + 2\,\overline{|u-\hat u|}_{\text{used}(f)} + 0.5\,\mathrm{BCE}(\text{fx}) + 0.5\,\overline{|v-\hat v|}_{\text{present}}
$$

**数据量。** 每个场景平均约 4 个原子。生成 4 万个场景（索引从 200000 起，和评估语料 0–1999 不重叠），约 16 万个样本，特征 fp16 约 60 KB/样本，共约 9 GB，分两个 Kaggle CPU 任务各 2 万场景。

**评估。** 在测试集原子上：结构族准确率；把预测（取前两个结构族）重建成构造，用真值音符渲染，和干净分轨比距离 $D$，分干净 / 掩码两种输入报告。最后接回 §12 的 `mixstage2`，替换 run 3 编码器，报告上限（真值分轨 + 真值音符）和真实流程的整体距离，和混音模型单独的 1.51 比。

**实现。** `training/amo/corpus/mixparts.py`：`build`（每个分片存 `features.npy` [n, 189, 160] fp16 和 `parts.jsonl`：场景、原子、划分、来源、标签、音符）、`train`（和 `mixtrain` 一样可续训：`last.pt` / `best.pt` / `progress.json`，时间预算到了退出码 2，早停后导出 `model.pt`）、`evaluate`。训练时音符加抖动（±20 ms、力度 ±0.1、10% 删一个音、10% 加一个音），模拟混音模型的音符误差。Kaggle：`make_kernels.py --parts` 写出 `amo-parts-generate-a/b`（CPU，场景 200000–219999 和 220000–239999，结尾用 64 个样本跑一次模型冒烟测试）、`amo-parts-train-a/b`（T4，`kaggle_push.py parts-train` 轮流续训）和 `amo-parts-evaluate`（CPU）。

**接回两段式。** `mixstage2 evaluate CORPUS MIX_MODEL none --parts-encoder PARTS_MODEL`：每个分出来的分轨连同它的整段音符直接交给分轨编码器，取前两个结构族；分轨编码器预测的时间效果（echo）和混音模型给的各试一次，按分轨距离选。报告 `oracle_parts`（真值分轨 + 真值音符，上限）和 `two_stage_parts`（真实流程）。Kaggle CPU 任务 `amo-parts-stage2`。

**第一次结果（2026-11-13）。** 训练 75 分钟（T4，第 13 轮最好，早停在第 21 轮），验证集结构族准确率 0.79，插入效果存在准确率 0.93，$u$ 的 MAE 0.21（瞎猜约 0.25，仍然弱）。测试集 600 个原子：干净输入结构族准确率 0.88（前两名 0.98），分轨距离中位数 0.78；掩码输入 0.75（前两名 0.87），0.89。接回两段式（64 个测试场景）：真值分轨 + 真值音符的上限从 run 3 的 1.07 降到 0.81（分轨距离 1.09 → 0.74）；真实流程 1.53，和混音模型单独的 1.51 持平，因为混音模型给的频带能量和音符分出来的分轨离真值很远（分轨距离中位数 2.2）。瓶颈从“每件乐器猜成什么”移到了第一段的分离和音符。

**合成反推细化（2026-11-13）。** 用分轨编码器猜的构造渲染每件乐器（过预测的总线效果），用渲染结果做全分辨率维纳掩码重新分离，再猜一次。64 个测试场景：一轮 1.46（分轨距离 2.20 → 1.72），两轮 1.57（漂移变差）；混音模型单独 1.51。只有一点改善，说明第一段给的音符和能量本身离真值太远，靠迭代救不回来。注意：分轨距离拿总线前的渲染和总线后的分离结果比，总线效果会把它抬高，这也是“真值掩码也有约 2”的原因；全分辨率掩码不能加底噪（任何泄漏都会主导对数谱距离）。

## 14. 分离网络（Sinin 2026-11-13 选定）

**为什么。** §13 的结果把问题分成了两半：第二段（分轨 → 预设）在真值分轨上已经能把整体距离降到 0.81；真实流程停在 1.5，是因为第一段只给每个槽位 64 个频带、每 2048 个采样一帧的粗能量，做出来的掩码在谐波之间、在别的乐器发声的时刻都会漏声。分离网络直接在 STFT 的每个频点上为每个槽位估计掩码，并同时给出这个槽位的音符。

**问题。** 混音 STFT $X(t,f)$（`N_FFT` 2048、hop 512，1025 个频点）。场景里有 $K \le 8$ 个原子（L2，§3），原子 $k$ 单独过总线后的谱是 $S_k(t,f)$，$\sum_k S_k \approx X$（总线有 tanh，不是严格线性；实测对数谱距离 0.08）。网络输出 $N = 8$ 个槽位的掩码 $M_n(t,f) \ge 0$，加一个“剩余”通道 $M_0$，用 softmax 保证
$$
\sum_{n=0}^{8} M_n(t,f) = 1 ,\qquad \hat S_n = M_n X ,
$$
所以分出来的分轨加起来永远等于混音。槽位没有固定的乐器类别，用 Hungarian 匹配（置换不变训练）：
$$
\pi^\ast = \arg\min_\pi \sum_{k=1}^{K} c\big(\hat S_{\pi(k)}, S_k\big), \qquad
c(\hat S, S) = \overline{\big|\,|\hat S|^{0.3} - |S|^{0.3}\big|} ,
$$
没匹配上的槽位目标是 0。0.3 次方压缩让安静的部分也有分量，又不像对数那样被近零的频点主导（§13 末尾：对数谱距离对泄漏极敏感）。

**音符。** 每个槽位再输出一张钢琴卷帘（起音、持续、力度 × 85 个音高，hop 1024），和它的掩码共用同一个槽位特征，所以分轨和音符天然对齐，不再依赖混音模型的音符。损失是 BCE（起音、持续）+ 起音处的力度 L1，按同一个 $\pi^\ast$ 配对。

**数量。** 一个槽位是否有声音 = 它匹配到原子与否，用一个存在概率头（BCE）。自动数量 = 存在概率 > 0.5 的槽位数（L2 层级）；再往 L0 合并（同一件乐器的 echo、叠层）用 §11 的回声合并和 MDL 打分，这一步不变。

**模型（band-split）。** 1025 个频点按“低频窄、高频宽”切成 48 个子带；每个子带的复数谱（实部、虚部，按混音 RMS 归一）经线性层嵌入到 128 维，得到 $[T, 48, 128]$。6 个块，每块先沿时间做双向 GRU（每个子带独立），再沿子带做双向 GRU（每帧独立），残差 + LayerNorm。掩码头：每个子带一个小 MLP，输出 $9 \times$（子带宽度）个 logit，在 9 个通道上做 softmax。槽位特征：用掩码把子带特征加权池化成每个槽位每帧一个 128 维向量，接音符头和存在头。约 8M 参数。

**数据。** 生成器不变（mixscene），每个场景随机取一段 4 秒（$T = 188$ 帧），存混音和每个原子单独过总线后的波形（单声道 Mid，int16），加原子的音符。每场景约 1 MB，2 万个场景约 20 GB，分两个 Kaggle CPU 任务。训练时 50% 的样本做“重混”增广：从两个场景里各取部分原子、随机增益重新相加成新混音（分轨是线性相加的，标签仍然准确），等于把 2 万个场景扩成几乎无限的组合。

**评估。** (1) 每个分轨的 SI-SDR 和 §13 的分轨对数谱距离；(2) 接回 `mixstage2`：分离网络的分轨和音符 → 分轨编码器 → 合成，和混音模型单独的 1.51、上限 0.81 比；(3) 自动数量准确率（L2 层级），以及合并后在回声测试集上的 L0 准确率。

**风险。** 单声道丢了立体声线索（声像不同的乐器更难分），先这样省一半存储，效果不够再加 Side。4 秒片段比完整场景短，推理时按 4 秒窗、2 秒重叠滑动，槽位跨窗口用分轨编码器的嵌入相似度对齐。

**实现。** `training/amo/corpus/mixsep.py`：`build`（每个分片存 `mix.npy` [n, 96000] 和 `stems.npy` [原子数, 96000]，int16，加 `scenes.jsonl`：窗口起点、量化比例、每个原子的音符和结构族）、`train`（和 §13 一样可续训）、`evaluate`（SI-SDR、对数谱距离、L2 数量准确率、音符起音 F1）。推理时整段一次过网络（循环网络，长度不限），掩码在 Mid 上估计、同样乘到 L 和 R 上。`mixstage2 evaluate ... --separator SEP_MODEL --parts-encoder PARTS_MODEL` 报告 `two_stage_sep`（分离网络的分轨和音符 → 分轨编码器）和细化一轮的 `two_stage_sep_refined1`；总线效果暂时仍用混音模型的预测。Kaggle：`make_kernels.py --sep` 写出 `amo-sep-generate-a/b`（CPU，场景 300000–309999 和 310000–319999）、`amo-sep-train-a/b`（T4，`kaggle_push.py sep-train`）、`amo-sep-evaluate`（CPU，两项评估一起做）。

### 14.x Run 1 results (2026-11-15)

amo-sep-train-a: 7.36 M parameters, early stop at epoch 36 (best validation loss 0.315 at epoch 28); the separation term only fell from 0.073 to 0.065 and count accuracy stayed near 0.3.

amo-sep-evaluate v1 (300 test windows): median SI-SDR -14.6 dB per matched slot, median log D 2.39, count accuracy 0.31, note onset F1 0.02. Two-stage with the separator (64 scenes): two_stage_sep 3.53 (refined once 2.93), against network_only 1.51, two_stage_parts 1.53 and oracle_parts 0.81. Run 1 does not separate: -14.6 dB is worse than handing back the mix itself (about -5 dB for four sources). Before more training, evaluate v2 measures the mix-as-estimate baseline, the ideal-ratio-mask ceiling on the same STFT grid and the best of all 8 slots ignoring presence, to tell a pipeline bug from a model that has not learned.

Evaluate v2 diagnostics (same 300 windows): mix as every estimate -12.7 dB, ideal ratio mask 7.7 dB, network -14.6 dB (all 8 slots ignoring presence -16.6 dB). The data and the masking pipeline are sound (the ideal mask reaches 7.7 dB on the same STFT grid); the network has not learned to separate and its masks behave roughly like passing the mix through. Next: an overfit check (amo-sep-train-b, 256 windows, no remix, 300 epochs) to tell an optimisation or loss problem from a capacity or data-difficulty problem.

Overfit check (amo-sep-train-b v1, 256 windows, no remix, 300 epochs, 111 min): presence and piano roll memorise (count accuracy 1.0, roll 0.17) but the separation term only goes 0.073 -> 0.063, the same plateau as run 1. The mask path cannot fit even 256 windows, so this is an optimisation or loss problem, not data difficulty. Suspects: the |S|^0.3 loss (gradient 0.3 m^-0.7 explodes on near-silent bins, and with gradient clipping those bins dominate the update) and fp16 autocast. A/B overfit runs (150 epochs each): amo-sep-train-a v2 with an L1 loss on the complex spectrum relative to the mix level (`--loss-weights '{"kind": "complex"}'`), amo-sep-train-b v2 with the |S|^0.3 loss in fp32 (`--no-amp`). Both now log a matched-slot SI-SDR so the two losses are comparable.

Loss A/B (150 epochs on the same 256 windows): neither fits. Complex-spectrum L1 stalls at 0.132; |S|^0.3 in fp32 goes 0.073 -> 0.064, the same as fp16. Matched-slot SI-SDR falls from -14 dB at initialisation to -27 dB (complex) and -30 dB (fp32), on training and validation alike. So fp16 and the loss form are not the cause. A local check of the stored data shows that the mix is exactly the sum of the stems. The windows hold many very quiet atoms, often 20-35 dB under the mix, and every one of them is a PIT target. A third A/B (100 epochs) keeps only atoms within 12 dB of the mix as targets and sends the rest to the residual channel (`--min-level-db -12`): amo-sep-train-a v3 with the complex loss, amo-sep-train-b v3 with |S|^0.3.

Quiet-atom test (100 epochs, `--min-level-db -12`, at most about 3 targets per window): still no fit. SI-SDR starts at -3 dB, which is what uniform masks give, and falls to -22 dB (complex loss) and -17 dB (|S|^0.3). Over the same epochs count accuracy climbs to 0.86-0.98. So the masks get actively worse while the presence and roll heads learn. Diagnosis: the slot features pool band features with the masks as attention weights, so the roll and presence losses (piano-roll BCE with onset weight 30) backpropagate into the masks and bend them into whatever helps those heads, overpowering the separation loss. Fix (commit 2d2eacd): the pooling uses `masks.detach()`. Re-test: amo-sep-train-a v4 (complex, -12 dB), amo-sep-train-b v4 (|S|^0.3, all atoms).

Debug probes (amo-sep-debug, `mixsep_debug.py`, one fixed batch of 4 windows, fp32, roll and presence weights 0). Ideal masks score 34-44 dB SI-SDR with a near-zero loss, so the targets, matching and metric are correct. Free masks optimised directly fit to 28-46 dB under both losses. The network fits the same batch: 27.6 dB (complex, -12 dB atoms), 18.5 dB (complex, all atoms), 3.8 dB / 14.3 dB with |S|^0.3. The complex loss fits faster. So the loss path is sound, and in training something else steers the trunk. Detaching the masks alone was not enough, because the roll/presence losses still trained the shared band features through the pooling. Commit 9e51dc5 also detaches the band features, so those heads train only the slot GRU and their own layers. Re-test (100 epochs, 256 windows, all atoms, complex loss): amo-sep-train-a v5 with roll/presence weights 0, and amo-sep-train-b v5 with the normal weights and the detach.

Training-loop probes (amo-sep-debug v2, complex loss, roll 0, 400 steps). With 4 windows the network fits whether AMP is on or off: 19.3 dB, and the two curves are identical. With 64 windows (batch 8) it does not fit: SI-SDR goes from -10 to -21 dB, again identical with and without AMP. So AMP, the loss form and the roll/presence heads are all cleared. The failure is 8-slot PIT itself. With more than a handful of windows the slots settle into a degenerate split, for example each slot taking a frequency region. Hungarian matching then pairs atoms with whichever slot overlaps them most, and the matched estimate ends up worse than the mix.

### 14.y One-and-rest extraction (replaces 8-slot PIT)

The network extracts one atom at a time. Channel 1 is "one", channel 0 is "the rest", and the other channels are trained to stay silent. Loss (one-and-rest PIT, Takahashi et al. 2019):

  L = min_j [ ||M_1 X - S_j||_1 + ||M_0 X - (X - S_j)||_1 ] / mean|X|,

taken over the present atoms j (complex spectra). The network picks whichever atom it can extract best, so there is no permutation problem. The presence logit of slot 0 predicts whether anything remains after this extraction, which gives the stop signal and therefore the count in auto mode. Fixed-K mode runs exactly K-1 extractions. The roll head of slot 0 predicts the notes of the extracted atom. Inference is recursive: X_0 = mix, then (s_i, X_{i+1}) = net(X_i) until the stop logit says nothing remains (at most 8 steps). Training sees what the recursion sees through sub-mixes (`--subset p`: with probability p, a random subset of the window's atoms, re-summed). Cost: up to 8 forward passes per clip, which is fine offline in AMO Centre. Overfit check (256 windows, 100 epochs, `--subset 0.5`): amo-sep-train-a v6 with the full loss, amo-sep-train-b v6 with roll/presence 0.

One-and-rest overfit v6 (min over all atoms, absolute L1): SI-SDR -40 dB, worse than before. The network extracts nothing and "chooses" the quietest atom: then the "one" error is just that atom's small level and the rest is the mix itself, which is the cheapest answer. The 8-slot run shows the same pathology, because silent outputs paired with quiet atoms are cheap. Fix (commit 0fd0689): only atoms within 3 dB of the loudest are candidates, and the extraction error is divided by the candidate's own level. Overfit re-test: amo-sep-train-a v7 (256 windows, 100 epochs), amo-sep-train-b v7 (64 windows, 200 epochs).

One-and-rest v7 (loudest-first, relative error) fits. With 256 windows, train SI-SDR goes 5.8 -> 11.6 dB and validation peaks at 7.7 dB, against about 4 dB for returning the mix itself, which is what the epoch-0 values show. With 64 windows (200 epochs), train reaches 13 dB and validation falls back below 0 dB: overfitting, as expected with so little data. The stop head stays at the majority class (0.91), so auto mode also stops when the rest is 24 dB under the mix. Inference (commit b57e339) extracts recursively: `Separator.separate(mix, count=None|K)`. Full run 2 (amo-sep-train-a v8, kernels dir kaggle-sep-run2): all windows, `--remix 0.3 --subset 0.5`, orpit loss, 60 epochs, 11 h budget per slot.

Run 2 (amo-sep-train-a v8, 2026-11-16 06:10-17:09Z, about 12.5 min per epoch): it hit the 11 h budget at epoch 52 of 60. Best validation loss 1.230 at epoch 49. Validation SI-SDR of the extracted atom is 8-9 dB for the last 15 epochs (train 15.8 dB). The stop head is still at the majority class (0.93). model.pt is in /mnt/project-files/mix-decomposition/sep-run2/run/. Pushed amo-sep-evaluate v3, which runs the separator metrics plus the two-stage pipeline with recursive extraction on 64 scenes, and amo-sep-train-b v8, which resumes the last 8 epochs.

Run 2 evaluation (amo-sep-evaluate v3, run 2 at epoch 52). On 300 test windows the median SI-SDR over all atoms, quiet ones included, is -5.6 dB. That compares with -12.7 dB for returning the mix and -14.6 dB for run 1. Count accuracy is 0.20, with 1.4 fewer tracks than atoms on average, because quiet atoms are not extracted. Note onset F1 is 0.006, so the roll head produces almost no notes. Its trunk features are detached and the slot GRU alone cannot transcribe. The two-stage pipeline keeps only tracks that have notes, so two_stage_sep failed on 61 of 64 scenes. Resuming for the last 8 epochs (amo-sep-train-b v8) brought validation to 8.6 dB and loss 1.226.

Notes from a dedicated transcriber. The same architecture is trained on single atoms (`--transcriber`: one atom within 12 dB of the loudest, roll loss only, trunk not detached). It reads each separated track; see `Transcriber` and `separate(..)`, which take notes from it, and `mixstage2 --transcriber`. Kernel amo-sep-transcribe v1 (30 epochs). Then amo-sep-evaluate runs from kernels dir kaggle-sep-run3, mounting sep-train-b (run 2 at epoch 60) and the transcriber.

Transcriber v1 (amo-sep-transcribe, 30 epochs on single atoms): the roll loss sat at the prior (0.54-0.555) from epoch 1. Cause: slot features averaged the band features over frequency, so the roll head never learned which band holds the energy, that is, the pitch. This also explains the near-zero note F1 of both separator runs. Fix (commit b79e8b0, `band_pool`): each band keeps a 16-dim summary, the summaries are weighted by the slot mask and concatenated across bands, then projected. Models without `band_pool` in their config, such as the run 2 separator, load as before. The Kaggle weekly GPU quota (30 h) is used up, so the retrain waits. A CPU check runs meanwhile: amo-sep-transcribe-check (200 windows, 40 epochs).

## 15. 导出（AMO Centre “Mix to Presets”，`mixexport.py`）

把 §5 第 5 步落地。输入一个混音 WAV（任意长度、任意采样率，转成 24 kHz 立体声、峰值归一），输出一个文件夹：

| 文件 | 内容 |
|---|---|
| `01 <结构族>.amo.json` … | 每个乐器一个复音 instrument 预设（voice_indexed，8 复音），包含全部 layer、insert FX，乐器增益写进 outputMix |
| `01 <结构族>.mid` … | 该乐器的音符，SMF format 1，120 BPM（1 s = 960 tick），通道 1 |
| `bus.amo.json` | 总线 FX 链作为 FX 预设（`preferred_mode` 1，`performance.mode` = fx，`tail_seconds` 由混响 T60 / 回声反馈估计）；无总线 FX 时不写 |
| `report.json` | 每个乐器的结构族、移调、insert FX、note echo、增益、音符数、警告；每个窗口的来源（网络 / 重打分、候选数、选中的 K/N/F/B/D） |
| `preview.wav`、`01.preview.wav` …（`--preview`） | 解码场景的整体渲染和每个乐器单独的渲染，`report.json` 里给出与输入的对数谱距离 $D$ |

**数量。** `--count auto`：网络的数量头；`--rescore` 时按 §11 的 $\mathcal J$ 在候选里选（λ 用 run 2 调好的值）。`--count N`：恰好 N 个乐器（§2 的约束目标）。

**音高回声。** 一个带 note echo 的乐器始终是一个乐器、一个预设。运行时还没有 note-echo 原语（§8），所以默认把回声 tap 作为额外音符写进 `.mid`（力度乘 decay^tap），`report.json` 和预设的 `authoring.note_echo` 记录参数；`--echo-metadata-only` 则只写原始音符。将来有了原语，预设里直接带回声，MIDI 只留原始音符。

**长曲目。** 切成 ≤ 8 s 的窗（训练场景的最长长度），末尾不足 1 s 时把最后两窗平分（每窗仍 ≤ 8 s，网络输入按语料方式补齐到 376 帧）。每窗独立分解；相邻窗之间按预设距离做匈牙利匹配：

$$c(a,b) = [\text{family}_a \ne \text{family}_b] + \overline{|u_a - u_b|} + 0.3\,[\text{层数不同}] + 0.02\,|g_a - g_b|_{\text{dB}}$$

$c \le 1.5$ 视为同一乐器（固定 K 时总是连接），否则新开一个乐器，超过 8 个时并入最近的。音符按窗口偏移拼接，预设取该乐器最响（增益 + 音符数）那一窗的构造。总线链取各窗中最常见的那种。v1 不做跨窗边界上的音符缝合（跨边界的长音会被截成两段）。

**已知限制。**
- 乐器构造来自混音模型的 24 族解码（network-only，测试集中位距离 1.51）；两段式（分离 + 单乐器编码器）就绪后换成它，导出格式不变。
- 预设在 48 kHz 编译校验；`playable()` 不通过（空闲 voice 或低音不发声）时只写警告，不换族。
- 采样数表示的延迟（合唱、梳状、回声、混响）按 24 kHz 拟合，宿主采样率不同时时长会按比例变化；需要运行时把这些参数改成秒或按采样率换算（另开任务）。

**验证。** `training/tests/test_amo_mixexport.py`（MIDI 往返、回声 tap、分窗、跨窗连接、文件夹内容）；Kaggle CPU 内核 `amo-mix-export` 在测试集场景上端到端跑 auto / 重打分 / 固定 K，外加一个 16 s 场景检查跨窗连接。

**实测（2026-11-17，`amo-mix-export` v2，run 2 混音模型，CPU）。** 5 个测试场景 × 3 种模式全部导出成功，0 个报错、0 个警告，所有预设通过原生编译。

| 场景 | 真实 K | auto | 重打分 | 固定 K | D（auto / 重打分 / 固定） |
|---|---|---|---|---|---|
| 7 | 2 | 2 | 3 | 2 | 1.51 / 1.48 / 1.74 |
| 59（含音高回声） | 4 | 5 | 5 | 4 | 1.52 / 1.52 / 1.50 |
| 61 | 1 | 1 | 1 | 1 | 2.68 / 2.68 / 2.59 |
| 78 | 2 | 2 | 2 | 2 | 2.13 / 2.13 / 2.25 |
| 7×2（16 s，两窗） | 2 | 2 | 4 | 2 | 1.49 / 1.46 / 1.73 |

导出链路本身没问题；质量就是混音模型的质量（结构族常猜错，比如 59 的回声乐器没被识别成 note echo，而是多出一个乐器）。16 s 场景两窗的乐器被正确连成 2 条轨。下一步质量提升来自两段式（分离 + 转录器 + 单乐器编码器），导出格式不变。结果在 `/mnt/project-files/mix-decomposition/export-check/`。

## 16. 音符转录器 v2 与分离网络 run 3（Sinin 2026-12-04：分离网络继续开发和训练）

**现状。** 分离网络 run 2（一个一个提取）对被提取的那个原子验证集 SI-SDR 约 8.6 dB，但整条链路卡在两处：(a) 音符出不来（分离网络自带的卷帘头 F1 0.006；§14 的 band-split 转录器在 CPU 检查里总损失停在 0.53）；(b) 安静的原子不被提取、停止头一直猜多数类（数量准确率 0.2）。两段式 two_stage_sep 因为没有音符，64 个场景里 61 个失败，所以至今没有一个能和 network_only 1.51 比的数。先解决 (a)，拿到第一个两段式数字，再做 (b)。

**为什么 band-split 不适合转录。** 音高是“谐波梳在对数频率轴上的位置”。band-split 把 1025 个线性频点切成 48 个子带，低频每个子带 47 Hz 宽，而 MIDI 40 附近一个半音只有 4.6 Hz，音高信息只能藏在子带内部 128 维嵌入的细节里，再经 16 维摘要拼接，网络很难学到平移不变的“梳状”模式。另外 §14 的卷帘损失把起音/持续的 BCE 和力度、起音偏移、时长三项 L1 加在一起，后三项在随机初始化时就约 0.45，“总损失 0.53”看不出起音和持续到底学没学，监控指标本身有问题。

**转录器 v2（`mixnotes.py`）。** 输入单轨音频 $x$（24 kHz，单声道）。

1. 对数频谱：STFT $N=4096$（5.9 Hz 每个频点）、hop 512（和卷帘帧对齐，$T=188$）。对数频率轴每半音 3 个点，MIDI 15–127，共 $L=337$ 个点，中心 $f_i = 440\cdot 2^{(m_i-69)/12}$。滤波器是对数轴上宽 ±1/3 半音的三角形
$$W_{ki} = \max\!\big(0,\ 1 - 3\,|12\log_2(f_k/f_i)|\big),$$
三角形里一个 STFT 频点都没有时（低音），在相邻两个频点间线性插值；每列归一到和为 1。特征 $Y = \log\!\big(1 + 100\,|X|W / \overline{|X|W}\big)$。
2. 谐波堆叠：$H = \{0.5, 1, 2, 3, 4, 5, 6\}$，第 $h$ 个通道在输出网格（MIDI 16–100，每半音 3 点，255 点）的位置 $j$ 取 $Y$ 的第 $j + 3 + \mathrm{round}(36\log_2 h)$ 个点，超出范围补 0。于是一个音高为 $p$ 的谐波音在所有通道的同一位置 $j(p)$ 上都亮，卷积核只需学“这一列在多个通道上同时亮” —— 这是平移不变的，和音高无关。
3. 网络：3 层 2-D 卷积（5×5、5×5、3×75，约两个八度宽，BatchNorm + ReLU，32 通道）→ 步长 3 的 1×3 卷积把每半音 3 点汇成一个音高（48 通道）+ 每个音高一个可学习偏置（音区）→ 每个音高沿时间一个双向 GRU（共享权重）→ 4 个输出：起音、持续、力度、起音的帧内偏移。约 0.2 M 参数。
4. 损失：起音 BCE（正类权重 20）+ 持续 BCE（正类权重 2）+ 力度 L1（持续帧上）+ 偏移 L1（起音帧上）。各项单独记录，另外每轮在 512 个验证窗口上解码出音符、算起音 F1（50 ms、同音高），按 F1 选最好的模型、早停。
5. 数据：§14 的分离语料（2 万个 4 秒窗口），每次取一个原子（离最响的原子 30 dB 以内），70% 的概率把同窗口其他原子按 −30…−6 dB（相对这个原子）混进来，模拟分离残留；整体增益随机 −12…+6 dB。目标只有这个原子的音符。
6. 解码（单音，mixscene 的每个原子都是单音）：每帧音高 = 持续头的 argmax；起音峰、音高变化或持续头在没有起音时升起（窗口前开始的长音）开始一个音，持续头低于阈值时结束；没有起音的短于 3 帧的片段丢掉。阈值在测试集上按小网格报告（起音 0.3/0.5/0.7 × 持续 0.3/0.5），干净和带残留两种输入都报。

`mixsep.Transcriber` 按模型 schema 自动加载 v2，`mixstage2 --transcriber` 和 `mixsep evaluate --transcriber` 不用改。Kaggle：`amo-sep-transcribe`（T4）现在训练 v2，结束时跑 `mixnotes evaluate`；然后 `amo-sep-evaluate` 挂载 sep-train-b（run 2 第 60 轮）+ 转录器，给出第一个 two_stage_sep。

**分离网络 run 3（转录器有结果后做）。** 两个改动：

- 递归感知训练。推理时第二步看到的是网络自己留下的“剩余” $X' = M_0 X$，里面有第一步的残留；训练时只见过干净的子混音。做法：以概率 $q$ 先在当前混音上前向一次（不求梯度），取它选中的原子 $j^\ast$ 和剩余 $X'$，再在 $X'$ 上做一次一个一个提取的损失，候选是其余原子，“剩余”目标是 $X' - S_{j'}$（softmax 保证一和剩余加起来正好是 $X'$，所以残留自动算进剩余）：
$$\mathcal L' = \min_{j' \ne j^\ast}\Big[\tfrac{\|M_1' X' - S_{j'}\|_1}{\|S_{j'}\|_1} + \tfrac{\|M_0' X' - (X' - S_{j'})\|_1}{\overline{|X'|}}\Big].$$
- 停止判断。停止头的正类（“还有东西”）占 93%，BCE 学成常数。改成类别平衡的 BCE（正类权重 = 负/正比例），并且递归训练让“只剩残留”的样本变多；推理时另加一条：提取出来的轨道转录器给不出任何音符就停止。

指标也改：除了所有原子的中位 SI-SDR，再报按能量加权的 SI-SDR 和“离最响 20 dB 以内的原子”的召回，因为很安静的原子对预设几乎没有影响。

**转录器 v2 结果（amo-sep-transcribe v3，2026-12-04）。** 第一次（v2）在 fp16 下 `100·|X|` 溢出，第 1 步起全是 NaN；特征改成 fp32 后正常。0.30 M 参数，每轮 3.2 分钟（T4），第 6 轮验证 note F1 最好 0.724，第 12 轮早停（验证损失还在降，下次 patience 可放宽）。测试集 400 个窗口：干净单轨 note F1 0.83，混入 −30…−6 dB 其他乐器的单轨 0.66（阈值 0.5–0.7 之间差别很小）。对比 §14 的分离网络卷帘头 0.006。模型在 `/mnt/project-files/mix-decomposition/notes-v3/`。接着 amo-sep-evaluate v4：run 2 分离网络（sep-train-b）+ 这个转录器，给出第一个 two_stage_sep。

**第一个两段式结果（amo-sep-evaluate v4：run 2 分离网络 + 转录器 v2）。** 分离（300 个测试窗口）：所有原子中位 SI-SDR −4.5 dB（run 2 自带音符时 −5.6），能量加权 SI-SDR 8.6 dB，离最响 20 dB 以内的原子只有 28% 被分出来（SI-SDR > 0），数量准确率 0.17，平均少 1.8 条轨，匹配轨道的 note F1 0.34。两段式（64 个场景）：two_stage_sep 1.58，细化一轮 1.53，0 个失败（之前 61/64 失败）；对比 network_only 1.51、two_stage_parts 1.53、oracle_parts 0.81。结论：音符问题解决了，瓶颈变成“少分了乐器”，分出来的轨道本身（能量加权 8.6 dB）质量尚可。

**Run 3（amo-sep-train-a v9）。** 从 run 2 续训 25 轮（每轮约 17 分钟，递归训练让每轮慢 30%），验证损失最好在第 20 轮，提取 SI-SDR 7.8 dB（验证不跑递归，和 run 2 的 8.6 不完全可比），停止头准确率 0.89（类别平衡之后不再是常数）。模型在 `sep-run3/`。评估 amo-sep-evaluate v5 挂载 run 3 + 转录器。

**Run 3 评估（amo-sep-evaluate v5：run 3 + 转录器）。** 两段式 two_stage_sep 1.55，细化一轮 1.51（v4 为 1.58 / 1.53），第一次和 network_only 1.51 持平，0 个失败。分离：数量准确率 0.30（v4 0.17），平均轨数差 +0.09（v4 −1.8），但分布是两极的：300 个窗口里 93 个只提取 1 条就停，160 个一直提取到 8 条上限；多出的轨道几乎是残留，所以所有原子的中位 SI-SDR 降到 −11.1 dB，能量加权 6.1 dB，响原子召回 0.25。也就是说类别平衡后停止头的概率整体偏高，0.5 这个阈值不再对，转录器“听不到音符就停”也没触发（残留里转录器仍听得出音符）。下一步：停止规则扫描（`mixsep evaluate --sweep 阈值:安静dB …`，每个场景只做一次完整递归，各规则取前缀），amo-sep-evaluate v6 在 200 个测试窗口上扫 10 条规则，选出最好的再跑两段式。

**停止规则扫描（amo-sep-evaluate v6，run 3，200 个测试窗口）。** 阈值 0.5→0.99 时，平均轨数差从 +0.29 变到 −3.6，能量加权 SI-SDR 从 4.9 升到 8.4 dB，但响原子召回（离最响 20 dB 以内、SI-SDR > 0）一直在 0.21–0.24，数量准确率最好的仍是 0.5（0.30）。也就是说：提取到第 8 条也找不回更多响的乐器，第 2 步以后的提取多半只是残留。停止规则不是瓶颈，不再按规则重跑两段式；瓶颈在递归后几步的提取质量。

**下一步：数据。** run 2/3 训练集 SI-SDR 15.8 dB、验证 7.8–8.6 dB，明显过拟合，而训练集只有 1.5 万个窗口（remix 增广也只是同一批原子的重组）。先把分离语料翻倍：amo-sep-generate-c/d（场景 320000–339999，CPU，免费），然后 run 4 从 run 3 续训在 4 万个窗口上（`make_kernels.py --sep --sep-generate-parts 4 --sep-init-from 0`）。如果数据翻倍后验证仍停在 8 dB 左右，再考虑结构上的改动：用转录器在混音上找到的音符作为查询，条件化提取（score-informed），把“提取哪一件”从网络的隐式选择变成显式输入。

**Run 4（amo-sep-train-b v9，4 万个窗口，从 run 3 续训）。** 每轮约 38 分钟，到第 17 轮时用完 11 小时预算；最好的验证损失 0.923（第 15 轮，run 3 为 0.959），提取 SI-SDR 8.5 dB（run 3 为 7.8），停止头准确率 0.89，结束时仍在下降。模型在 `sep-run4/`。评估 amo-sep-evaluate v7（run 4 + 转录器，含两段式）。

**Run 4 评估（amo-sep-evaluate v7）。** two_stage_sep 1.58，细化一轮 1.51；响原子召回 0.27（run 3 0.25），能量加权 SI-SDR 6.6 dB（6.1），数量准确率 0.29，提取数仍两极（87 个窗口 1 条、142 个到 8 条）。数据翻倍让单步提取好了一点，端到端几乎不变。结论：一个一个提取 + 停止头这条路到顶了，问题是结构性的（网络必须自己决定“下一个提取谁”和“还有没有”，两者在递归残留上都不可靠）。

## 17. 以音符为查询的提取（提案，待 Sinin 看过再写代码）

**想法。** 把“提取哪一件”从网络的隐式选择变成显式输入：给网络混音 $X$ 和一个种子音符 $q = (t_0, t_1, p)$，让它提取“演奏这个音的那件乐器”的整条轨道（包括它的其他音）。数量问题变成“还有没有没被解释的音符”，这在转录结果里是可以直接数的。

**推理。**
1. 多音转录：转录器 v2 在混音上训练（目标是所有原子卷帘的并集，多音解码），得到音符集合 $\mathcal N$。
2. 循环：取 $\mathcal N$ 里能量最大、尚未被覆盖的音 $q$；$\hat S = f(X, q)$；转录 $\hat S$ 得到它的音符 $\mathcal N_{\hat S}$，把 $\mathcal N$ 中与之匹配（同音高、起音 ±50 ms）的音标记为已覆盖；$X \leftarrow X - \hat S$。直到 $\mathcal N$ 全被覆盖或剩余低于 −24 dB，最多 8 次。固定 K 模式：取前 K 次。
3. 音高回声（§11）：回声 tap 是同一乐器，种子在原音上时网络应连回声一起提取；合并仍走 §11 的 L0 合并。

**条件化（band-split 上）。** 查询卷帘 $Q(t, p)$（只有种子音）经谐波模板映射到子带：$H_{pk} = \sum_{h=1}^{16} \tfrac1h [\,h f_p \in \text{band}_k\,]$，$Q_b(t,k) = \sum_p Q(t,p) H_{pk}$，作为每个子带的额外输入通道（告诉网络“种子的能量在哪些子带、哪些帧”）。第一个块之后，在种子覆盖的 $(t,k)$ 上对子带特征做加权平均，得到种子的音色向量 $z_q$，再以 FiLM（$\gamma(z_q) \odot h + \beta(z_q)$）调制后面每个块：这样网络能顺着音色找到同一乐器的其他音。

**训练。** 每个样本随机取一个原子 $j$（离最响 20 dB 以内）和它在窗口里的一个音作种子，目标 $S_j$，剩余 $X - S_j$：
$$\mathcal L = \frac{\|M_1 X - S_j\|_1}{\|S_j\|_1} + \frac{\|M_0 X - (X - S_j)\|_1}{\overline{|X|}} .$$
没有置换、没有停止头。递归感知同 §16（以概率 0.5 在网络自己的剩余上再查询一个别的原子）。主干从 run 4 初始化，新增的只有查询通道和 FiLM 层。

**评估。** 同 §16（SI-SDR、响原子召回、数量、two_stage_sep），另报混音多音转录的 note F1，它是召回的上限。

**成本。** 混音转录器约 2 GPU 小时；查询分离网络从 run 4 续训约 11 小时（一个 T4 预算）；评估 CPU。
