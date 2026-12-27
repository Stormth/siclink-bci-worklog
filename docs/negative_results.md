# 无效、否定与未采用的结果

记录这些同样重要：它们能说明“110.87 的分数不是靠这些方法”，也为后续实验省时间。

## Task 3 / 决策层

- **重算 expected-OCF MBR**：用公开 `order_answers_task3.npz` 的 top-64 概率与 `similarity.npy` 计算，所有 8 个 recording 的 `reference` 均与逐行 MBR 结果一致，0 行不同；说明这个决策规则已用满。
- **强加 permutation 的 Hungarian**：对 `order_answers_task3` 的 2748 行概率矩阵做 linear sum assignment。它给出一个合法 permutation，但 expected accuracy（sum P）比逐行最优略低（mice2 约 0.66→0.65），所以没有替换。
- **T2 MBR**：8 个 mice 的 T1/T2 概率上，reference 与 argmax 完全一致，T2 的 MBR 也无行变化。
- **T1**：choices 基本等于 argmax（平均 max prob 0.995–1.0），340 个唯一；没有可改空间。
- **order 链接**：`order.npz` 中 99.87% 的 link certainty >0.5；没有低确定性的 order 链接可单独修。
- **`devraai/siclink-sequence-and-link-certainty-analysis`**：读了其决策/EDA 内容；没有可直接用于提升我们分数的步骤。
- **`exp261_t3`**：公开 source code 中有一组未写进 110.87 notebook 的实验（用 response model 预测 T3 重复响应、session-specific response 等）；我们还没有可用的中间缓存，因此没有验证；不能算成功。

## Task 4

### 线性反演（PCA + ridge）— 14.6 / 12.7

- 用 session6 训练集训练 image PCA + ridge 响应模型，然后从响应反推图像。
- 300 字符 held-out、5 repeats/字符、官方 OCF：**mice1 14.6、mice2 12.7**。
- 公开解法对应指标约 38 / 30.5；差太远，放弃。

### Hard-train response model without clean targets — 近 0 / 负

- 用全部 10 recordings 训练 core（`hold=8`, 8 seeds，60 epochs），new-session held-out explained：mice1 约 0.025–0.077，mice2 约 −0.57 到 −0.88。
- 完全不能泛化到 session6 held-out 字符；必须用 `clean.py` 的 cross-recording cleaned targets。
- 用 clean targets 后同架构达 0.44/0.50，才进入正确轨道。

### 早期 DDPM starter — T4≈9.31

- 官方 starter 的 conditional DDPM，session6 上 10 epochs 两鼠；T4 OCF 约 9.31（对应总分 67.88622）。
- 远远不够；Task 4 是后面 110.87 中最大的增量。

### 其他未采用

- 尝试 `answers_task4` 的 further ensemble / blending / 像素 OCF 调整：缺少独立 validation，无足够证据，不做无依据提交。
- 公开 `final_g.sh` 的 kinds 权重：final 回读后，weighted MBR 达 38.55 / 30.33，uniform 只有 37.50 / 29.48，所以公开权重是有用的，不能去掉。
- **noise 归一化错误（已修）**：5-repeat check 曾错误地用 `noise²/20`，得到虚高的 best-practice 39.57 / 30.22。正确使用 `noise²/5` 后是 33.05 / 25.98；该“未加权大幅优于公开”的结论作废。

## 早期 T1–T3 的未采用结果

- **T1 empirical-Bayes 模板（Day-17）**：proxy 有提高但强 EB 可能过拟合；最终 v5 没用 EB 版本。
- **Day-21 T3 margin=0 候选**：OOF 26.3381 比当前 26.1591 略好，但是 30,200 行旧格式；Task 4 更新后作废/未提交。
- **Day-20 Round 10.4 R11 Part A**：无净增益，未替换。
- **Day-24 v4 exact utility**：只有细微增益（T2/T3 的 proxy +0.01 级），未提交，v5 采用别的方法。
- **v2 (5 seeds)**：被 10-seed v3 替代，未上传。
- **旧 T3-black 探针 A**：45.78372 只是用于推导 S3，不是有效最佳成绩；当日最佳仍 v3。

## 提交错误

- **30,200 行旧格式 upload**：`ERROR` ref 60477519，`Submission has 30200 rows but 30800 were expected.`。错误上传不消耗当天额度；之后的 Task-4 DDPM 30,800 行提交成功。旧格式 zip 不再使用。

## 反证/未确认

- 在修正 noise 归一化后，我们的 weighted MBR validation 为 **38.55 / 30.33**（平均 34.44），与公开作者的 final validation **38.0 / 30.5**（平均 34.25）基本一致；这不是一个已确认的 hidden 提升。
  - 只用了 343 check chars 的 held-out 协议；
  - 还没在 hidden 600 novel glyphs 上提交验证；
  - 先前出现的 “unweighted best 39.57 / 30.22” 是 noise/20 的 bug 值，已作废。
- 唯一在 hidden 上确认的 Task 4 数字是公开解法复现：110.87374 的 0.5×S4 约 17 分；S4 本身未由我们自己的探针直接测量（T4-blank probe 已准备但未提交）。
- 110.87 的 T1/T2/T3 精确拆分是推断，不是官方给出；不要把它当作已测量事实。
