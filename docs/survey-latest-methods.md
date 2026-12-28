# 最近神经视觉重建方法调研（2026-12-27）

> 调研范围：公开论文/代码（重点 2025–2026）、Kaggle SiClink 公开 notebook；目标是从中找到能迁移到当前 Task 4（session6 + 600 novel glyph）的方法。
> **注意**：这些论文大多在自然图像/钙成像/fMRI/EEG 上评估，和 SiClink 的 64×64 汉字、spiking 数据、固定字体先验并不完全可比。下面的“可迁移性”是我们的判断，不是论文结论。

## 0. 一句话结论

截至 2026-12-27，SiClink Kaggle 上**没有比 110.87 更新的公开解法**；社区层面仍是“presentation order + Task 4 response model + practice-image/drawing”的组合。论文界最相关的三条线：

1. **合成 response 数据做生成式解码**（Sensorium-Viz, Advanced Science 2026）；
2. **用 neuron-specific MEI（most exciting inputs）作为先验**（MEIcoder, NeurIPS 2025）；
3. **temporal dynamics / 多尺度 spike 表征比架构复杂度更关键**（Simple Models, Rich Representations, arXiv 2026；WISA, Neural Networks 2025）。

对当前 Task 4，最直接可试的是第 1 条（放大 synthetic practice pool）；第 2 条需要 MEI 生成和读入模块；第 3 条要改 response model 的输入/时序部分。

---

## 1. Kaggle 社区现状（2026-12-27 查）

- 最新公开 SiClink kernel 仍是 `moranzavdi/siclink-all-four-tasks-lb-110-87`（12-25）；`devraai/siclink-sequence-and-link-certainty-analysis`（12-26）是 EDA；没有新的 Task 4 方案。
- `moranzavdi` 的 “OCF Audit V1 Drift 14 Point Verifier” 是 11-24 的早期审计 notebook，不是新解法。
- GitHub 上 `yangyyangg/siclink-mouse-visual-reconstruction-bci-challenge` 目前只是一个“截止后发布代码”的空仓库；没有新内容。
- 因此**社区的 baseline 还是我们已复现/提交的 110.87**。要做新东西，只能从公开论文的想法或者自己的实验出发。

---

## 2. Sensorium-Viz（最相关）— DiT + 空间 embedding + synthetic responses

**论文**：Kaiwen Deng, Peter S Schwendeman, Yuanfang Guan, *Learnable Diffusion Framework for Mouse V1 Neural Decoding*, Advanced Science 13(30):e20220, 2026-03-05；DOI `10.1002/advs.202520220`；PMC13248838。
**代码**：<https://github.com/GuanLab/sensorium-viz>；数据 SENSORIUM 2022。

核心做法：

- **空间神经元 embedding**：用 inverse-distance weighting (IDW) 把不规则记录的神经元活动按解剖坐标投到 32×32 grid；再用 grid response projector 作为 DiT 的 condition。
- **Diffusion Transformer (DiT-XL/2)**：以 response embedding 为条件，adaLN-Zero block；从 256×256 图像 latent 去噪。
- **synthetic-response augmentation**：先练一个 encoding model（image→mouse response），对 82,784 张 COCO 图像生成合成 response，再加到真实数据里训练 decoder。论文报告这是最大增益之一：加 80k synthetic 后，中位 pixel correlation ↑30.43%、SSIM ↑38.20%；相比 MinD-Vis，训练时间减少 **11.36×**、平均指标 +5.57%。cross-mouse fine-tune 也接近 from-scratch。
- 结果：median pixel correlation 0.4581，SSIM 0.4236，pairwise corr similarity 0.9191；他们强调 generative model 的 hallucination 问题并做了对比。

**对 SiClink Task4 的启发 / 限制**

- 我们已经有 `poolx` 的 288,102 张 practice images，并给每张算了 response prediction；这其实就是一种“synthetic response augmentation”——只是我们把它用在 **non-parametric candidate search + MBR**，没训练 DiT。
- 论文没用的关键：**spatial neuron coordinates**。SiClink 的 `session6.npz` 只有 `unit_index`、`spike_samples`，没有电极/解剖坐标；IDW 2D embedding 无法直接做，只能用 unit 顺序或 1D 近似。
- 我们的任务图像只有 64×64 二值汉字，不是 256×256 复杂自然图；DiT 的 image prior 优势可能没那么大。
- 可以迁移的一条：**更多 synthetic response 数据通常有帮助** → 见第 4 节的放大 experiment。

---

## 3. MEIcoder（NeurIPS 2025）— Most Exciting Inputs 作为神经先验

**论文**：Jan Sobotka, Luca Baroni, Ján Antolík, *MEIcoder: Decoding Visual Stimuli from Neural Activity by Leveraging Most Exciting Inputs*, NeurIPS 2025, arXiv 2510.20762；**代码**：<https://github.com/Johnny1188/meicoder>。

核心：

- 对每个 neuron 预先求 **MEI**：在 encoding model 下最能让该 neuron 响应的图像。把 response 标量 `r_i` 经 readin 嵌入成 context map `C_i ∈ R^{h×w}`，与 MEI `M_i` 逐像素相乘得到 neural map `H_i = M_i ⊙ C_i`；所有 neuron 的 H 经 pointwise conv 压缩后，送入共享的 6 层 CNN core 生成图像。
- 损失是 **SSIM + LS-GAN 对抗**（0.9/0.1）；MEI 固定，readin/core 才训练；多鼠共享 core。MEI 生成约 70 min，decoder 训练约 11 h。
- 结果：SENSORIUM SSIM 0.331 / Alex(5) 0.896；在 **小数据集、低 neuron 数**（1000 样本、1000–2500 neurons）特别强；MEI 消融是最大影响。
- 与 diffusion 形成对照：作者认为 diffusion 的 hallucination/space inaccuracy 代价大；MEI 先验来自编码模型，更贴神经信号。

**对 SiClink Task4 的启发 / 限制**

- 我们 session6 只有 125 / 68 units，每个字符 5 repeats — 正好属于 MEIcoder 擅长的小数据区。
- 但 SiClink 的 response 是 12 个时间 bin 的 125/68 维；要挑一个标量 per neuron、生成 MEI、再训练 MEI readin+CNN core。需要额外做 MEI 生成（我们有自己的 response model，可反向优化图像）。
- 我们没有神经解剖坐标，但 MEI 本身来自 image→response 模型，不需要坐标。
- 可能值得做一个 **MEI prior/retrieval** 的 pilot，但训练完整 MEIcoder 是数小时级；还要自己实现 readin 和 CNN core。

---

## 4. 我们从这些方法中实际试的：synthetic practice pool 2× 放大

Sensorium-Viz 的结论是 synthetic-response augmentation 有显著收益；我们已经用 288,102 张 practice images 做了 weighted MBR validation（38.55 / 30.33，平均 34.44）。自然的下一步是 **把 synthetic practice pool 从 288k 放大到 548k**，看 MBR validation 是否继续提升。

- 仍用 `pool2.py`，但 `variants=220000, halves=220000, thirds=80000`（随机笔画仍是 20k）
- 新 `poolx_big.npz`: **548,102** images；kind 计数 `[2748, 5353, 1, 0, 220000, 220000, 80000, 20000]`
- 重新用 4 个 clean response model (c0–c3) 在 548k pool 上跑 `predict.py` + ridge，再平均（check explained 与 288k 时一致）
- 然后用同一加权 MBR（weighted `kinds`，temp=2）在 343 check 上测 OCF

**结果（已回读，343 check，5 repeats，weighted MBR temp=2）**：

| 候选 pool | mice1 OCF | mice2 OCF | 平均 |
|---|---:|---:|---:|
| 288,102（原 8101 base + synthetic） | 38.55 | 30.33 | 34.44 |
| 548,102（110k/110k/40k → 220k/220k/80k） | 39.28 | 30.29 | 34.79 |
| **569,923（full cmap + 220k/220k/80k）** | **40.54** | **29.48** | **35.01** |
| **1,214,652（上述 pool 的 dedup union）** | **41.64** | **29.79** | **35.72** |

- 548k 相比 288k：mice1 +0.73，mice2 −0.04；平均 +0.35。
- **full-cmap font base**：用 fontTools 读 SourceHan 的 29,953 个 CJK codepoint，成功渲染 29,922 个；去掉 2748 张与 training pictures 完全相同的图后，base = 29,922（2748 train + 27,174 font extras），再 `pool2` 生成 540k → 569,923 张。
  - 在 343 check 上：**40.54 / 29.48**（average 35.01），相比 288k 的 34.44 有 +0.57；但 mice2 从 30.33 降到 29.48（可能 distractor 变多）。
- **温度 sweep（548k）**：mice1 temp=2 最优（39.28），2.5→39.18，3→38.79，3.5→38.29；mice2 同样 temp=2 最优（30.29），2.5→29.32，3→28.61，3.5→27.51。**temp=2 保留。**
- **union**：把 288k / 548k / 569k 三个 pool 按图像 bytes 去重，得到 1,214,652 unique images；对应的 e pred 也合并。MBR temp=2：start **35.72 / 26.60** → **41.64 / 29.79**（平均 **35.72**）。mice1 从 40.54 再升到 41.64；mice2 比 548k 的 30.29 略低。
- **按 mouse 选 pool**：mice1 union 41.64 + mice2 548k 30.29 ⇒ 平均 **35.97**（local check）。注意这是在同一 343 check 上挑的，用 hidden 验证前不能把它当作真实提升。
- 这些都是 local validation（343 held-out chars）结果，不能保证 hidden 600 novel glyph 同样提升。需要 test=1 生成 600 张图 + 提交确认。

> **Day-28 提交结果（2026-12-28 08:00 北京）**：hybrid 候选 Public LB **109.52413**（ref 60582522），比 110.87374 低 1.34961。T1–T3 未变，`ΔS4=2×Δ= −2.699`，约等于 cross-fit 预期的 −2.7；说明 five-fold 交叉验证的绝对值可信，而表格里同批 check 校准的 35.97/41.64 不能作为 hidden 预期。
>
> **方法学提醒（2026-12-27 21:10 北京，Codex 交叉校准复核）**：上面表格里的 local validation 数字，其斜率/误差协方差/噪声都在同一批 343 check 上估计后又在同一批上打分，会偏高。对校准量做五折交叉拟合后，m1 `union` 的对照值从 41.64 降到 35.03；新的跨折校准 + 后验投票把 m1 从 35.03 提高到 36.26（两种子均值 35.06→36.42）。**跨协议数字不能直接相减**；详见 [`code/analysis/task4_hybrid/README.md`](../code/analysis/task4_hybrid/README.md) 与 [`submission_history.md`](submission_history.md) 4.4。

---

## 5. 其他值得关注的 2025–2026 工作

### 5.1 Reconstructing Natural Images from Brain Activity during Natural Vision

- arXiv:2611.31989（2026）；五只猕猴 LGN/V1 高密电极；把 spike 窗口与 eye tracking 的 patch mosaic 组合，加 1/f 图像先验，使用 tokenized spikes + transformer/diffusion，作者称 new state-of-the-art across fMRI/EEG/MEG/electrophysiology。
- 对我们主要是方法学启发：**跨 trial/session/眼动累积证据** 与 **合适的 image prior** 决定重建；我们的 20 repeats 已经取均值，缺 eye tracking（也和我们任务无关）。

### 5.2 Simple Models, Rich Representations: Visual Decoding from Primate Intracortical Neural Signals

- arXiv:2601.11108（2026-01）；THINGS 猴腹侧流 spiking；结论：**时间动态的建模比架构复杂度更重要**；temporal attention + shallow MLP 就达 ~70% top-1 image retrieval，超过 linear / recurrent / conv 基线；并接低分辨率 latent reconstruction + semantic-conditioned diffusion 的 generative pipeline。
- 启发：给 response model 加 temporal attention、使用多尺度时序表征可能是低成本改进。

### 5.3 WISA — Decoding natural visual scenes via learnable representations of neural spiking sequences

- Neural Networks 2025（DOI 10.1016/j.neunet.2025.107863）；对 spike trains 做 multilevel wavelet transforms，学紧凑表征，用于 retinal spike 视频重建，细粒度细节更好。
- 启发：当前我们用 `rc12` 平滑时间窗；小波类多尺度时域 features 可作为 response model 的替代/补充输入。

### 5.4 生成式侧：alignment 不够，需要 generator supervision

- *Beyond Alignment: Supervising the Generator for EEG-to-Image Reconstruction*（2026）：更强的 EEG–image embedding alignment 不一定等于更好的生成；REPA 思想（用预训练 vision encoder 的中间特征监督 diffusion transformer）有用。
- *EEG-CLIP*（Neural Networks 2026, DOI 10.1016/j.neunet.2025.108167）：transformer/对比学习 + conditional diffusion。
- 对我们：如果未来训练 drawing network/DiT，除了对齐，应加入 **像素级/结构级损失（OCF/SSIM）、feature alignment**，并对生成结果做 held-out 验证。

---

## 6. 优先级建议

| 方法 | 可迁移性 | 成本 | 我们当前状态 |
|---|---|---|---|
| Synthetic practice pool 放大 / full-cmap font / union | 高（已做 288k→548k→569k→1.21M） | 30–120 min | **local validation 35.97；待 hidden** |
| MEIcoder 式 MEI prior / readin | 中高（small-data, 125/68 units） | 数小时 | 尚未开始 |
| Temporal attention / 小波时序特征 | 中（需重训 response model） | 数小时 | 尚未开始 |
| DiT / diffusion decoder | 中低（无坐标、64×64 汉字、算力） | 数小时–1 天 | 尚未开始 |
| Test-time self-training on 20-repeat test responses | 中（需要无标签适配） | 1–2 h | 未试 |

## 7. 参考链接

- Sensorium-Viz: <https://advanced.onlinelibrary.wiley.com/doi/full/10.1002/advs.202520220> / <https://pmc.ncbi.nlm.nih.gov/articles/PMC13248838/>；code: <https://github.com/GuanLab/sensorium-viz>
- MEIcoder: <https://arxiv.org/abs/2510.20762>；code: <https://github.com/Johnny1188/meicoder>；NeurIPS 2025
- Reconstructing Natural Images from Brain Activity during Natural Vision: <https://arxiv.org/abs/2611.31989>
- Simple Models, Rich Representations: <https://arxiv.org/abs/2601.11108>；code: <https://github.com/fidelioc55/primates-mua-decode>
- WISA: <https://doi.org/10.1016/j.neunet.2025.107863>
- EEG-CLIP: <https://doi.org/10.1016/j.neunet.2025.108167>
- Beyond Alignment: <https://sinoxiv.napstic.cn/article/26504948>
