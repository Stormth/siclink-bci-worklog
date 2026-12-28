# SiClink Mouse Visual Reconstruction BCI Challenge — Team Huuuky 工作记录

> **状态快照：2026-12-28（Asia/Shanghai）**。Kaggle 榜单、公开 notebook 和数据会随时间变化；文中数字均标明观测时间。
>
> **当前最佳 Public LB：`110.87374`** — Kaggle ref `60534280`，2026-12-27 03:49:58 UTC 提交，30,800 行。
>
> 当时排名 **59 / 693**；榜首 122.15550，Top10 门槛 118.94728。
>
> Team：Huuuky（teamId 17657075）
>
> **2026-12-27 21:10 北京更新**　[Task 4 五折交叉校准与候选投票](code/analysis/task4_hybrid/README.md)在 343 个留出字上将第一只鼠的两种子平均 OCF 从 **35.058 提高到 36.421（+1.363）**。第二只鼠保留原预测。新候选已通过格式检查，尚未提交 Kaggle。
>
> **Day 28 提交结果（2026-12-28 08:00 北京）**　hybrid 候选自动提交成功，ref **60582522**，Public LB **109.52413**，比当前最佳 110.87374 **低 1.34961**。因此最佳仍是 **110.87374**（ref 60534280）；当前排名 **76 / 711**（顶部 127.79923，Top10 门槛 120.80700）。
>
> 新提交的 T1–T3 不变，只改了 600 个 Task 4 行；所以 `ΔS4 = 2 × (−1.34961) = −2.69922`。这与事先的五折交叉验证 31.57（对手方案自身小基线 30.95 +1.23 后）基本吻合；与公开 110.87 的 hidden T4（约34.4）相比，我们自己的 response-model/MBR 管线仍低约2.7 OCF。此前按 35.97 或 41.64 外推的 +0.3 不成立（那些是同批 check 校准的高估值，且对照不是 34.4 的公开基线）。
>
> 更好的「同批 check 高估」说明见 `docs/survey-latest-methods.md`；该次提交重用了 Day-28 的原 mice2（548k MBR）和 Codex 的 cross-fitted mice1。

这个仓库记录我们在 [SiClink Mouse Visual Reconstruction BCI Challenge](https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge) 上从零开始到 110.87374 的完整工作过程：数据理解、建模、提交、公开解法的重建，以及 12 月 27 日开始的 Task 4 response model / practice-image 独立重训实验。

**这不是官方提交包，也不是一份“最终答案”**：它是一份可追溯的研究/工程日志，含成功与失败的结果。仓库里没有 Kaggle token、访问令牌或私有数据。

---

## 1. 结果速览

比赛在 2026-12-25 增加了 Task 4（`session6`），并改为 30,800 行提交：

```
S_final = (S1 + S2 + S3) / 3 + 0.5 * S4        (满分 150)
```

每个任务分数是该任务在官方 OCF 指标上的均值。

| 日期（UTC） | 提交 | Kaggle ref | 行数 | Public LB | 关键改动 |
|---|---|---:|---:|---:|---|
| 2026-12-20 | v1 | 60152206 | 30,200 | **50.57975** | KRR + 3-seed CNN TTA 融合；T1 Hungarian，T2/T3 MBR |
| 2026-12-21 | v3 | 60196351 | 30,200 | **52.70033** | 10-seed 全量数据 CNN/KRR 重新训练 |
| 2026-12-22 | 诊断探针 A | 60250003 | 30,200 | **45.78372** | v3 但 Task 3 全黑；用来反推 S3=20.74983 |
| 2026-12-23 | v5 | 60307381 | 30,200 | **53.00738** | 原始校准 likelihood 进 Sinkhorn；T1 self-trained readout |
| 2026-12-24 | open63 | 60368004 | 30,200 | **63.03739** | 重建并提交公开 v10 open solution 63.03739 |
| 2026-12-25 | Day-20 T3 | 60429308 | 30,200 | **63.23343** | 自建 open63 Task-3 Round10.4 stack，T3 OOF 26.1591 |
| 2026-12-26 | Task-4 DDPM | 60479506 | 30,800 | **67.88622** | 官方 Task-4 DDPM starter（session6，10 epochs），T4≈9.31 |
| **2026-12-27** | **110.87 重建** | **60534280** | **30,800** | **110.87374** | 重建公开 presentation-order + Task-4 全四任务解法 |

更完整的提交、探针和被拒提交记录见 [`docs/submission_history.md`](docs/submission_history.md) 和 [`reports/submission_log_snapshot.md`](reports/submission_log_snapshot.md)。

### 关键排名/门槛快照

| 时间 | 我们的排名 | 榜首 | Top-10 门槛 |
|---|---:|---:|---:|
| v1 提交后 | 209 / 505 | 68.76929 | 64.19242 |
| v5 提交后 | 236 / 588 | 92.25271 | 69.52552 |
| open63 提交后 | 66 / 608 | 98.45671 | 94.83312 |
| Day-20 T3 提交后 | 85 / 642 | 98.60520 | 97.76021 |
| Task-4 DDPM 提交后 | 119 / 663 | 121.20256 | 114.14711 |
| **110.87 提交后（12-27）** | **59 / 693** | **122.15550** | **118.94728** |

---

## 2. 工作脉络

1. **评估基础设施（Day 1–10）**：实现 5×42 ms 脉冲计数、官方 OCF 包装、代理 CV 切分、对 2,748×2,748 的精确 expected-OCF 效用矩阵（约 19.7 min，GPU 6 shards）以及 T1 的 340 个候选字形重建。
2. **自己训练的 T1–T3 模型（Day 2–18）**：KRR 编码模型 → CNN glyph→response encoder → 多 seed ensemble → 校准的误差感知 Gaussian likelihood → Sinkhorn 后验 → expected-OCF MBR；最终在 30,200 行时代达到 **53.00738**。
3. **公开 v10 open solution 重建（Day 19–21）**：公开 `shipeixing/siclink-v10-open-solution-lb-63-03739` 可用后，重建其 T1–T3 管线；随后独立复现其 Task-3 Round 10.4 stack（约 5.35 h、30 GB checkpoints），把 T3 OOF 从 25.64 提到 26.1591，LB 到 **63.23343**。
4. **Task 4 发布（Day 22 / 12-26）**：比赛扩充为 30,800 行，加入 session6 的 600 个 novel glyph（2 mice × 300，20 trials/字）。用官方 DDPM starter 训 10 epochs，得 **67.88622**。
5. **Presentation-order 公开解法重建（12-26/27）**：公开解法 `moranzavdi/siclink-all-four-tasks-lb-110-87` 利用同一套 5-pass 刺激顺序（从 recordings 推断，主办方允许用于 Task 1–3）加 Task-4 response 模型。将其 30,800 行重建并校验后，提交得 **110.87374**。
6. **12-27 起：独立重训（进行中）**：不满足于只复制公开答案，重建了他们 Task 4 的 10-recording 特征、cleaned session6 target、response model、practice image 池，并在 343 个 held-out 字符上做验证。详见 [`docs/retraining-2026-12-27.md`](docs/retraining-2026-12-27.md)。

---

## 3. 关键发现

- **同一套 presentation order 贯穿所有 recording**：五个 pass 的刺激呈现顺序固定；相邻 trial 的神经活动可以跨 trial 连接。用全部 10 个 recording 汇总出的 order 能同时帮助 T1 分组/字符、T2 分组、T3 的 “每个字符恰缺一次” 定位。主办方讨论（forum 770969、772036）允许用从 spike recordings 推断的呈现顺序来处理 Task 1–3。
- **Task 3 的 decision 层基本没有白捡的空间**：在公开 `order_answers_task3` 的概率表上，我们的 recalculation 表明 `reference` 等于逐行 expected-OCF MBR；强行改为 permutation 约束的 Hungarian 会降低 expected accuracy（mouse2 约 0.66→0.65）。T1/T2 的答案也已是 argmax。
- **官方 Task 4 starter 的 DDPM 只有约 9.3 OCF**（我们 67.88622 的分解：`67.88622 = 63.23343 + 0.5×9.30558`）。公开解法的 Task 4 约 34.4 OCF，是其 110.87 的核心增量。
- **Task 4 的 response model 是该任务的瓶颈**（公开作者也这么说）。我们独立重训验证：
  - 直接 hard-train session6（8 seeds）→ held-out 新 session explained 接近 0 / 负数；
  - 用 recordings 1–4 的 measured response 生成 **cleaned session6 targets** 后 → 4 seeds 达到 **0.439–0.443 (mice1) / 0.499–0.510 (mice2)**；
  - 加上 per-model ridge/own 融合 → **0.463–0.464 / 0.528–0.532**；
  - 在 288,102 张 practice image 上，按公开 `final_g.sh` 的 `kinds=1,1,1,.5,.05,.1,.1,.1,0,0` 先验和 MBR，343 字符 held-out OCF：
    - best-practice start：**33.05 / 25.98**（公开作者报告分别为 33.2 / 24.9）
    - MBR temp=2：**38.55 / 30.33**（平均 34.44；公开作者报告最终 drawing 为 38.0 / 30.5）
    - 即：**我们复现的 Task 4 validation 与公开解法基本相当**，没有确认到 hidden 上的新提升。
- **practice-kind 权重是有用的**：`kinds=1,1,1,.5,.05,.1,.1,.1,0,0` 会给变体/重组候选较低权重；改成 uniform 的 MBR 结果更低（mice1 best 31.71→37.50；mice2 24.73→29.48）。没有找到靠改权重白捡的增益。
- **更正（重要）**：在 12-27 的中途我们曾报告 best-practice 39.57 / 30.22，并把原因归给“public kinds 权重保守”。该数字是一个 **bug**：5-repeat check 的噪声协方差应使用 `noise²/5`，却误用了 `noise²/20`，导致 likelihood 过度自信、starting OCF 虚高。更正后 best-practice 为 33.05 / 25.98（与公开 33.2 / 24.9 一致），且 uniform 并不更好。详情见 [`docs/retraining-2026-12-27.md`](docs/retraining-2026-12-27.md) 的“更正”节。
- **新方法尝试（12-27 晚，Sensorium-Viz 的 synthetic augmentation 思路）**：在 343 check（weighted MBR temp=2）上，practice pool 从 288,102 → 548,102 → full-cmap font 569,923 → dedup union 1,214,652 的 OCF 平均分别为 **34.44 / 34.79 / 35.01 / 35.72**。mice1 union 达 41.64；按 mouse 选 pool（mice1 union + mice2 548k）平均 **35.97**。都是 local validation，**未做 hidden 提交**；详见 [`docs/survey-latest-methods.md`](docs/survey-latest-methods.md)。
- **失败的/被否定的路线** 也写进了 [`docs/negative_results.md`](docs/negative_results.md)：直接线性反演（14.6/12.7）、简单的 Hamming 近邻、不正确的 30,200 行提交、被比赛更新打乱的旧 T3 margin=0 等。

---

## 4. 仓库结构

```
README.md                          # 本文件
docs/
  submission_history.md            # 全部提交/探针/被拒记录
  methods.md                       # T1–T4 方法细节与公式
  retraining-2026-12-27.md         # Task 4 response-model 重训实验记录
  survey-latest-methods.md         # 最近 2025–2026 神经视觉重建方法调研 + 本轮尝试
  negative_results.md              # 无效/否定/不采用的结果
  reproducibility.md               # 环境、数据、脚本与产物哈希
  references.md                    # 公开 notebook、数据集、许可与引用
reports/
  daily/                           # Day-1 到 Day-21 的原始报告归档（不改写）
  submission_log_snapshot.md       # 提交日志快照（截至 2026-12-27）
code/analysis/                     # 12-26/27 公开解法重建与验证的小脚本
code/analysis/task4_hybrid/        # Task 4 交叉校准、投票重建、逐字分数与复现说明
data/submissions.csv               # 机器可读提交历史
```

> `reports/daily/` 是当时的快照，里面有的判断后来被更新（例如 Day-20 时还不知道 Task 4 发布，or 公开 110.87 解法）。最终结论以 `README.md`、`docs/` 为准。

---

## 5. 复现范围与限制

- **完全可复现的公开基线**：`shipeixing/siclink-v10-open-solution-lb-63-03739`（30,200 行时代）与我们重建的 `moranzavdi/siclink-all-four-tasks-lb-110-87` 的 30,800 行答案；详见 [`docs/reproducibility.md`](docs/reproducibility.md)。
- **需要公开数据集/notebook 作为输入**：本仓库不打包原始比赛数据、模型权重或完整任务数据（体积大、受 Kaggle 规则约束）；只提供引用、哈希与步骤。
- **本仓库中的 `code/analysis/` 脚本**是在集群上用的研究脚本，含 `/work/...` 绝对路径，需要改路径后使用；它们不是 polished package。
- **当前未提交的改进**：12-27 重训得到的 Task 4 response-model / practice-image 结果只是 held-out 验证；尚未在 hidden split 上确认，也没有新的提交。
- 所有分数数字是 Kaggle 上实际 Public LB 或本地使用官方 OCF 的验证；本文没有把本地验证当作隐藏分数。

---

## 6. 第三方资源与许可

本项目大量借用了公开分享的解法与数据（仅作为比赛研究使用；不声称拥有其版权）：

- `moranzavdi/siclink-all-four-tasks-lb-110-87`（notebook）与 `moranzavdi/siclink-four-tasks-data`（dataset），Apache-2.0 source code included；我们的 `source_code` 复现基于其公开数据。
- `shipeixing/siclink-v10-open-solution-lb-63-03739`（notebook/代码，Apache-2.0；来源 Xing Lab / Shipei Xing）。
- `moranzavdi/siclink-full-solution-how-lb-59-31402`（早期 59.31 参考）。
- `devraai/siclink-sequence-and-link-certainty-analysis`（EDA 参考）。
- 官方 SiClink 比赛包、DDPM starter、OCF scorer 与 Kaggle competition rules。

完整链接与许可说明见 [`docs/references.md`](docs/references.md)。

---

## 7. 说明

这份记录由 team Huuuky 在 2026-12-18 至 2026-12-27 的对话与实验中整理。分数/排名可能因 Kaggle 排行榜后续刷新而变化。若需要引用或复用，请遵守原比赛规则和第三方代码的许可证。
