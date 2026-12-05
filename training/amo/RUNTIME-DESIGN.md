# 实时神经编译器（`amo.runtime.gru/1`）的第一次真实训练：设计稿 v1（待确认）

状态：v1.1，代码已写（`runtime_space.py`、`runtime_teacher.py`、`runtime_dataset.py`、
`runtime_train.py`、`runtime_factory.py`），§9 记录第一次试跑后对方案的修改。目标是让出厂声音第一次带上训练好的 `runtimeModel`。出厂声音的
线性 `wave_features` 回退块（gap 清单第 7 项）由另一个线程做（`factory_wave.py`）；本方案
复用它的分组、渲染、雅可比测量和校准文件，不重复实现。

## 1. 现在的情况（已核对 main df8c5df）

- 插件每 `period_samples` 个采样调用一次 GRU，GRU 输出 **基础张量**（activation /
  parameters / routing / modulation），然后用户的 X 矩阵叠加在上面，锁定参数保持原值
  （`TensorExecution.cpp`，`TensorModel::applyScoped`）。所以模型取代的是“静态基础值”，
  X 旋钮照常可用。
- 模型读波形特征旋钮（`input_widths.wave_feature > 0`）时，插件忽略程序里的
  `wave_features` 线性块。读 MIDI 时必须是 `voice_indexed`（每声部 10 个数）。
- 出厂乐器（glass-partials、harmonic-field、subharmonic-field、audio-motion-field）
  各约 106–122 个参数，但真正可调、不被 MIDI 驱动的只有 6–7 组（ADSR 四个时间/电平按
  声部联动、共享滤波器 cutoff/Q、输入宽度）；分音振幅和比例放在 routing 里。效果器
  （moving-delay 5 个、short-diffuse-space 2 个、stereo-field 1 个、fir-sculpt 0 个）更少。
- 原生库 `alfa_tensor_c` 在云端容器里能编译和渲染（glass-partials 8 声部 2 秒约 0.3 秒），
  所以**数据集生成不需要 GPU，也不需要 torch**；只有 GRU 训练要 torch。

结论：在出厂声音上，模型唯一有意义的“任务”是 **把 8 个波形特征旋钮（和当前音高）
映射到基础张量**。没有别的老师信号（没有“这个声音随时间应该怎么变”的数据），所以 v1
不发明别的任务。

## 2. 要学的函数

对一个声音，记可调坐标为 u ∈ R^K（联动参数组共享一个坐标；对数单位的参数用 log，
沿用 `perceptual.Coordinates`），基础点 u₀ 是作者给的值（加上默认 X 的贡献）。
记 d(u, q) ∈ R^8 为在音高 q 下渲染、相对 u₀ 渲染测得的 8 个描述量的分位数
（`wave_features.measure` + 背景 `Calibration`）。旋钮 c ∈ [-1,1]^8 要求

```text
d_k(u, q) → clip(d_k(u₀, q) + 0.35 c_k, 0, 1)      对每个被转动的 k
```

其他描述量不设目标（Sinin 2026-10-15）。老师给出 u*(c, q)，GRU 学

```text
h_t = GRU(x_t, h_{t-1}),   x_t = [c_t, MIDI 行_t]
基础张量_t = W h_t + b  ≈ T(u*(c_t, q_t)) − X 默认贡献
```

T 把 u 写回 parameters / routing 的对应元素（联动组展开到每个声部），其余元素保持作者值。

## 3. 老师：主方向积分 + 组合校正

度量 M = diag(λ) + U S² Uᵀ（`perceptual.parameter_metric` 的有限差分 J，λ 为小的单位权）。
单旋钮的局部老师已有实现（`teacher_directions`）：

```text
dp_k = M⁻¹ j_k / (j_kᵀ M⁻¹ j_k),    j_k = ∂d_k/∂u
```

1. **单旋钮路径**：对每个音高 q ∈ {36, 48, 60, 72, 84}（效果器用一组输入素材代替音高）
   和每个有效旋钮 k，用 `follow_main_direction` 从 u₀ 分别向 ±1 积分 8 步，每步重新
   线性化。路径在分位数单位上按到达的目标重新参数化，得到 path_k(c_k, q)。
   到达边界或该描述量不再动（行范数 < 阈值）就停，记录“该旋钮在这个方向的可达范围”。
2. **多旋钮组合**：一阶叠加 u_c = u₀ + Σ_k (path_k(c_k) − u₀)，再做一步受度量约束的
   高斯–牛顿校正，只约束被转动的那些描述量 Tc：

   ```text
   e  = target_Tc − d_Tc(u_c)                       （渲染一次测得）
   δ  = M⁻¹ J_Tcᵀ (J_Tc M⁻¹ J_Tcᵀ + εI)⁻¹ e          （J 取最近格点的雅可比）
   u* = clip(u_c + δ, 边界)
   ```

   校正后再渲染一次，记录残差。残差大的样本保留但降权（权重 = 1 / (1 + |e|/0.05)），
   不丢弃，因为可达性本身是要学的。
3. **音高依赖性先测再决定**：比较同一旋钮在不同 q 的方向余弦。若所有有效旋钮的最小余弦
   > 0.95 且路径终点差 < 0.02 分位，就判定该声音与音高无关，模型不读 MIDI
   （`midi` 宽度 0，更小更稳）。否则读 MIDI，训练时 q 取当前按下声部的平均 log 音高，
   没有音符时保持上一个值。

代价估计（乐器，K ≈ 6–14）：每个雅可比 2K 次渲染；5 音高 × 8 旋钮 × 16 步 ≈ 640 个雅可比，
约 1.3 万次 1.5 秒渲染；再加每个样本 2 次渲染 × 2000 个组合样本 × 5 音高。单声音在 4 核上
约 1–2 小时，可在云端容器或 Kaggle CPU 内核跑，**不占 GPU 配额**。

## 4. 事件序列数据集

- 每个声音一个 `runtime` manifest（`workflow.prepare_runtime` 的现有格式），输入宽度：
  `wave_feature` 8；`midi` 80 或 0（见 §3.3）；其余 0。`context` 不读，因为它的第 0 维是
  绝对时间，无界增长。
- 序列：64 个模型事件。旋钮轨迹由老师样本串成：随机选样本，保持随机 1–12 个事件（阶跃、
  保持、近邻样本串成的“斜坡”），对应 `sample_knob_curves` 的 still / step / ramp 三类；
  音符序列随机（单音、和弦、无音符段）。目标是每个事件对应老师样本的基础张量。
- 3000 条训练序列 + 300 条验证序列（验证用独立的老师样本，不共享组合点）。
- 加入 20% 的“全零旋钮”事件，保证 c = 0 时精确回到作者声音（硬约束：c = 0 时误差
  < 1e-3 归一化单位，否则不发布）。

## 5. 模型和训练

- `RuntimeTensorModel`，hidden 32（乐器）/ 16（效果器）。乐器输出 ≈ 220 维，总参数约 2.6 万，
  每次推理约 3 万次乘加；period 128 采样（48 kHz 下 2.7 ms）时每实例 < 0.02 GFLOP/s。
- 需要两处小改动：
  1. **输入归一化折叠**：MIDI 频率是 Hz（到几千），直接进 GRU 会饱和。训练时用
     x' = (x − μ)/σ，训练后把 μ、σ 折进 `weight_ih`/`bias_ih`，导出仍吃原始单位，C++ 不改。
     和现有输出端折叠同一做法。
  2. **小批量 + 截断时间反传**：现有 `objective` 每步遍历全部序列，3000 条太慢。改为每步
     随机 64 条、整条反传（64 事件很短）。损失用老师权重加权。
- 存在头（presence）在出厂声音里是常量，必须 100% 正确，否则插件拒绝该事件；
  导出前逐元素检查。
- 训练在 Kaggle CPU（或 GPU，如果配额允许；模型太小，CPU 就够）。

## 6. 验收（原生闭环，不只看张量误差）

对每个声音、每个音高、300 个随机旋钮向量，用 `alfa_tensor_c` 渲染三种情况：
(a) 老师 u*，(b) 训练好的 runtimeModel，(c) 线性 `wave_features` 回退块。
测 `knob_losses` 的 target / dominance / monotone 三项。发布条件：

1. c = 0 时 (b) 与作者原声的谱距离 < 0.01（`perceptual.spectral_distance`）。
2. (b) 的 target 损失 ≤ (c) 的 target 损失，且在 |c| > 0.5 的样本上明显更好。
3. 原生 reset 精确一致、golden 向量与 PyTorch 一致（现有导出检查）。

不满足就不写进出厂声音，只报告。

## 7. 接入出厂声音

- 声音由 `FactoryPrograms.cpp` 生成，`programs/factory/*.json` 是副本。模型 JSON 较大
  （乐器约 2.6 万个浮点），计划放到 `models/runtime/<sound>.runtime.json`，构建时嵌入
  （BinaryData），`FactoryPrograms.cpp` 在生成文档时挂上 `runtimeModel`；`budget` 加
  `compiler_model_bytes`。
- 回退块由第 7 项线程写进出厂声音；模型读旋钮时插件忽略回退块，模型被拒或删除时回退块生效。
  验收 §6 (c) 用的就是那个回退块。
- 用户自己的声音、WAV 导入的声音不受影响；以后可以用同一流水线给它们训练（AMO Centre 按钮，
  不在 v1 范围）。

## 8. 需要 Sinin 确认的点

1. v1 只训练“旋钮（+ 音高）→ 基础张量”这个任务，不发明随时间演化的声音行为。
2. 每个出厂声音一个小模型，而不是一个跨声音的大模型（跨声音需要统一的张量结构，现在没有）。
3. 训练和数据生成都用 CPU（云端容器 + Kaggle CPU），不等 GPU 配额。
4. fir-sculpt（0 个可调参数）不训练；stereo-field 只有 1 个参数，只给回退块，不训练模型。

## 9. 试跑后的修改（2026-12-05）

1. **路径要有信赖域。** 第一次试跑里，描述量对某个坐标很不敏感时，单位移动方向
   dp_k = M⁻¹j_k/(j_kᵀM⁻¹j_k) 非常大，一步就把 cutoff 推到边界，而旋钮只转了 1%。
   现在每步每个坐标最多移动其范围的 8%，每步后渲染一次，用实测的进度
   f = (P(d) − P₀)/(目标 − P₀)（取累计最大值，单调）给路径参数化：path_k(c) 在 f = |c| 处插值。
2. **默认不做高斯–牛顿校正。** 校正让老师在 c 上不连续（同一组旋钮在相邻音高给出 194 Hz
   和 6 kHz 的 cutoff），模型学不到，闭环结果和“什么都不动”一样。v1 用纯叠加（对 c 连续、
   分段线性），残差照实报告；校正保留为选项。
3. **可达目标。** 某方向只能走到 40% 的旋钮，在 |c| = 1 时只要求 40% 的移动，避免为了追
   不可达的目标扭曲声音。
4. **存在头固定为常数**（权重 0，偏置 ±12），不训练，保证插件从不拒绝模型事件。
5. **c = 0 的事件权重 ×4**，让旋钮归零时回到作者原声。
6. 校准用第 7 项线程提交的 `factory_wave_calibration.json`，让有模型和只有回退块时，旋钮
   代表同样的分位数移动。
7. glass-partials 的旋钮方向在 MIDI 36 和 84 之间余弦低到 −0.6，所以乐器模型读 MIDI
   （只读每个声部的力度、门和音符号，其余列的输入权重为 0，因为时长和起始时间在宿主里无界增长）。
8. 训练全部在云端 CPU 上完成（PyPI 现在能装 torch），每个声音约 1 分钟，不需要 Kaggle。
