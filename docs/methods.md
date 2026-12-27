# 方法细节 / Methods

本页把四个任务、评分方式和我们用过的核心方法写清楚；逐日实验细节见 `reports/daily/`。

## 1. 评分与任务

官方 evaluator 使用 OCF（objective contour fidelity）度量 64×64 重建图与真实图的相似度，单任务均值在 0–100 之间。2026-12-25 之后：

```
S_final = (S1 + S2 + S3) / 3 + 0.5 * S4     (满分 150)
```

- **T1**：340 个训练集中没见过的汉字。测试 8 个 recording（每鼠标 4 个）× 340 个候选（2720 行）。
- **T2**：训练中见过的 2748 个字符，每只鼠 8 个 block / 4 个重复（5,496 行）。
- **T3**：单试次、见过字符。8 个 session 各 2748 行（21,984 行）；每个 recording 中每个字符四次的已知 trial 与一个缺口（“单试次”），理论上是 2748 的 permutation。
- **T4**（2026-12-25 加入）：novel glyph，dictionary-free。session6，两只鼠各 300 个新字形 × 20 trials（600 行）；没有 T1–T3 的呈现顺序可用（主办方允许顺序只适用于 T1–T3）。

提交格式为 30,800 行 CSV，每行 `id,base64(PNG 64×64 grayscale)`。

---

## 2. 从一开始自己训练的第一代模型（v1–v5）

### 2.1 数据与特征

- Trial 区间 40–250 ms，切成 5 个 42 ms 的时间箱；对 raw spike counts 做 count transform（如 Anscombe / sqrt 后按 session/unit/bin z-score），再估计 per-session 噪声协方差。
- 四个任务各自的 block 大小、重复数、是否要 permutation 与是否要候选书限制不同，我们在 `siclink_lab` 的 evaluation scaffold 中把它们都显式化了。
- T1 的候选书：从训练字符与 font glyph 重建出 340 个 unseen 候选（`siclink_day10_report.md` 有完整字形渲染的精确 round 说明）。最终候选来自官方/公开字形 bank + `t1_extra40.txt`。

### 2.2 KRR 与 CNN encoder

- **KRR**：从 trial 的响应特征预测各候选图片的响应（kernel ridge regression）。对每个候选，给出 likelihood / score matrix。
- **CNN glyph→response encoder**：输入是 64×64 的二值/灰度 glyph，预测 5 个 time bin 的响应；架构为 4 层卷积（32/32/64/64）→ 2 个 residual block → spatial 16×16；每个 session 有自己的 channel/spatial readout 权重和 gain/bias。训练目标为 whitened / Anscombe 变换后的响应。
- 多 seed（v1 的 3 seeds → v3 的 10 seeds，90 epochs each）取平均；TTA（9 shifts）在部分版本中加入。
- 最终 score 为 KRR 与 CNN 的错误校准 likelihood 组合（融合 α 通过 proxy grid 选；v5 采用 `2.0*zrow(KRR_raw) + 0.5*ll_CNN_raw`）。
- 在 30,200 行时代最好的自己的模型是 **v5 = 53.00738**，比我们的 KRR+CNN 起点 50.57975 提升约 2.43。

### 2.3 后验、Sinkhorn 与 expected-OCF MBR

- 部分任务 block 已知是一个 permutation（T1 每组 340、T2/T3 每组 2748）。我们先对 score/likelihood 做 **Sinkhorn**（行/列交替归一化，T=1，最多 500 iterations）得到近似 doubly-stochastic 后验 `P`。
- 对每个可能提交的字符 `j` 定义 **expected OCF**：
  - `E[OCF(j)] = Σ_c P(c) U[j, c]`，其中 `U[j,c]` 是提交 `j` 对真实 `c` 的官方 OCF。
  - 选择 `argmax_j E[OCF(j)]`（MBR / expected-OCF 决策）。
- 为 T2/T3 我们计算了 **精确 2748×2748 的官方 OCF 效用矩阵**（6 个 GPU shard，约 19.7 min，7,552,704 个 ordered pairs），而不是只用 contour 代理。T1 使用 340×340 候选的 utility。
- 探针显示 v3 的 T3≈20.75、T2≈37.9（由 v3=52.70033 与 T3-black probe 45.78372 反推）；v5 则用了更好的 raw-likelihood + exact utility MBR。
- v5 的另一个改动：T1 使用 **self-trained per-session readout slot** 的 raw-fused Hungarian；不再做最后的 row-zscore。详细消融在 Day-15 和 Day-17 报告。

### 2.4 失败/未采用的方向（第一代）

- 直接 hard-fit 到 session6（Task4）的 baseline、linear inversion、改 T2/T3 的决策规则等，见 [`negative_results.md`](negative_results.md)。
- T1 的 empirical-Bayes 模板（Day-17）在 proxy 上有提高，但 strong EB 有过拟合风险，最终未进 v5。

---

## 3. 公开 v10 open solution 与 Task-3 复现

### 3.1 63.03739 公开解法

- 使用了 `shipeixing/siclink-v10-open-solution-lb-63-03739`（Apache-2.0；Shipei Xing / Xing Lab），它主要是一套基于 v10 架构的 Task-1–3 模型 + 训练栈。
- 我们下载公开 code，运行其 `rebuild_submission.py`；重建的 30,200 行解码图像与公布 submission 的 **pixel SHA 一致**（`b41c259a…4ed61`）。提交后得 **63.03739**，确认重建正确。

### 3.2 Day-20 Task-3 Round 10.4 stack

- 复现其 T3 管线：v5/v6 → FK1/FK2 → UNet v10 → neuroclip → v10 → target；约 5.35 h、30 GB checkpoints。
- 从头训练得到 T3 OOF 26.1591（公开宣称 26.419，script reference 25.643）；v10 后融合把 T3 OOF 提高 0.516。
- 与已锁定的 63.04 T1/T2 合成，T3 改变 14,850/21,984 行；提交得 **63.23343**。
- 之后 Day-21 的 T3 margin=0 候选 OOF 26.3381，在 30,200 行时代尚未提交就遇到 Task 4 发布和 30,800 行要求。

---

## 4. 公开 presentation-order 解法（110.87）及其重建

### 4.1 关键假设

公开作者（moranzavdi）发现：**所有 recording 使用同一套固定的 5-pass 刺激呈现顺序**。相邻 trial 的开头与结尾的神经响应可以对齐；汇总 10 个 recording 足够恢复一条共同的呈现顺序。主办方在 forum 讨论里明确说可以用从 spike recordings 推断的顺序（但只适用于 T1–3；Task 4 不行）。

由这个 order 可以同时用于：

- **T1**：340 个未见字符在 order 中的位置/分组；恢复后 character 与 group 分配大幅改善。
- **T2**：每个 group of four trials 的位置；
- **T3**：每个 session 的 2748 个缺口（五 pass 中每字符四已知 + 一缺失）填入哪个 trial；
- 配合网络给出的 per-block 概率，做 belief propagation / 分配与 MBR。

### 4.2 Task 4 部分

公开解法的 Task 4 大致由两部分组成：

1. **Response model**：一个从图像到 session6 响应（和 recordings 1–4 的 units）的 vision model (architecture based on CrossMouse / v10 lineage)，配合 Gabor/DoG 前端，在多个 recording 上一同训练；使用 session 6 的 5 repeats 及 recordings 1–4 的 16 repeats 的 measured response 构造 clean targets。
2. **Drawing / selection**：对 288k 或更大的 practice-image pool 计算 response likelihood，抽取 posterior 样本；用 drawing network 或从 best practice 开始，直接对 differentiable OCF 做梯度上升，最大化 expected OCF。

公开作者自己在 rehearsal（343 个 held-out 字符、5 repeats）上报告：closest image ~33.2/24.9，最终 drawing 后约 38.0/30.5 OCF；hidden Task4 约 34.4。它贡献了 110.87374 中约 17 分。

### 4.3 我们做了什么

- 用公开的 `reference.npz`（T1–3 最终 30,200 个字符）和 `answers_task4.npz` 重建完整 30,800 行；官方 adapter `--check` 通过。
- 我们没有把公开答案直接当作最终结果：验证是否与已有提交 rows 对齐、解码 pixel SHA、行数/图片尺寸、adapter 检查；然后在额度重置后提交，复现 **110.87374**，与公开 notebook 一致。
- 之后展开了独立的 Task-4 重训：见下节与 [`retraining-2026-12-27.md`](retraining-2026-12-27.md)。

---

## 5. 我们重建的 Task 4 response model（截至 2026-12-27）

细节和数字见专门文档；这里给一个方法概览：

- **特征**：`feats.py` 对每个 recording 的 trial 做 12 个平滑时间步（38–245 ms），count^0.75，per-unit/per-step 用训练 trial z-score；mice1 维度 1500，mice2 816。
- **训练集**：10 个 recording = session1–4 两只鼠 + session6 两只鼠；每个模型预测各自 recording 的 response readout；在 session6 使用 `w6=2` 权重增强。
- **clean targets**：session 6 每位字符只有 5 repeats，而 recordings 1–4 每鼠有 16 repeats。按公开源码 `clean.py` 的思路，用 measured response of recordings 1–4（both mice）对 session6 的平均响应做 out-of-fold ridge 预测，再以误差方差加权混合 session6 measured mean 与预测；避免同一个 noise 重复计算。这个步骤把 session6 held-out explained 从近 0/负数提高到约 0.44/0.50。
- **模型**：V6CrossMouseModel + DifferentiableGaborDoG；fine channel 64 / core 128 / temperature rank 6；ours 4 seeds，均为 `hold=8`（同一套 343 字符 held-out）。
- **ensembling**：`predict.py` 将每个模型的 own prediction 与基于其 features 的 ridge 预测各取一半；4 个 seed 再平均。held-out explained 为 mice1≈0.463–0.464、mice2≈0.528–0.532。
- **practice image pool**：2748 training pictures + 5353 SourceHan font extras（我们渲染了 8099 个 table chars；6 个出现 Pillow raster overflow 的字符被跳过）+ 由公开 `pool2.py` 生成的 110k 变形、110k 半字重组、40k 三字重组、20k 随机笔画；共 **288,102** 张。另确认字体 extra 与训练/check 的最小 binary Hamming 距离为 77（不存在直接近邻泄露）。
- **held-out 验证**：343 个 check 字符（`np.random.default_rng(9).permutation(2748)[:343]`，与公开 split 相同），用官方 OCF 评估；不使用 check 标签进入模型训练，只用于 likelihood 的 slope/error 校准（与公开 rehearsal 协议一致）。

**验证数值**（5 repeats/字符，官方 OCF；5-repeat check 的 noise 用 `/5`，不是 `/20`）：

| 方法 | mice1 | mice2 | 平均 |
|---|---:|---:|---:|
| 公开 author 的 "closest practice image"（报告值） | 33.2 | 24.9 | 29.05 |
| **我们的 weighted best-practice start** | **33.05** | **25.98** | **29.52** |
| MBR temp=1 | 37.58 | 30.29 | 33.94 |
| MBR temp=2（推荐） | **38.55** | **30.33** | **34.44** |
| 公开 author 的最终 drawing（报告值） | 38.0 | 30.5 | 34.25 |
| uniform kinds 的 MBR（对比） | 37.50 | 29.48 | 33.49 |
| ~~invalid: 错用 noise²/20 的 best-practice~~ | ~~39.57~~ | ~~30.22~~ | — |

正确设置下，我们的 MBR 复现与公开作者 validation（34.25）基本一致：temperature=2 时 **34.44**。`kinds` 权重是有效的：uniform 的 MBR 反而更差。

> 重要限定：这些是 343 个 held-out 字符上的 **local validation**。hidden Task 4 是另外 600 个 novel glyphs，不能用本地验证代替隐藏分数；必须提交才能确认。

---

## 6. 公式速查

- Sinkhorn：对 score 矩阵 `S`，迭代 `P ← exp(S/τ)` 后 row normalize、column normalize。
- Gaussian likelihood（公开 Task4 的 best-practice 阶段）：`ll = −0.5||ℓ(y)−ℓ(μ_j)||²`，其中 `ℓ` 是用 `H`（模型误差协方差）和 `noise²/rep` 构造的 Cholesky 白化；`rep` 是实际平均的 trial 数（5-repeat check → `/5`；hidden test 20 repeats → `/20`）。
- MBR：`argmax_j Σ_c P(c|y) OCF(j,c)`。
- 官方 OCF：`ocf.score.score(pred, target)`；我们本地评估一律用它，而不是只靠 contour proxy。
- T3-black probe：`S3 = 3*(52.70033 − 45.78372) = 20.74983`。
- Task4 DDPM：`67.88622 = 63.23343 + 0.5*9.30558`。
