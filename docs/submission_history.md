# 提交历史 / Submission history

本页记录所有实际上传过的 Kaggle submission、诊断探针，以及提交失败/已准备但未上传的候选。时间均为 UTC；括号里为北京时间。

数据来源：`reports/submission_log_snapshot.md` 与最后一次排行榜查询（2026-12-27）。

## 1. 实际计分提交一览

| # | 提交时间（UTC） | Kaggle ref | 行数 | Public LB | 相对上一最佳 | 说明 |
|---:|---|---:|---:|---:|---:|---|
| 1 | 2026-12-20 06:35:36 | 60152206 | 30,200 | **50.57975** | — | v1：KRR + 3-seed CNN TTA 融合；T1 Hungarian，T2/T3 MBR |
| 2 | 2026-12-21 02:55:46 | 60196351 | 30,200 | **52.70033** | +2.12058 | v3：10-seed 全量数据重新训练 |
| — | 2026-12-22 02:29:33 | 60250003 | 30,200 | 45.78372 | — | **诊断探针 A**：v3 但 T3 全黑；不是最佳分数 |
| 3 | 2026-12-23 02:23:10 | 60307381 | 30,200 | **53.00738** | +0.30705 | v5：original calibrated LL in Sinkhorn + T1 self-trained readout |
| 4 | 2026-12-24 02:23:49 | 60368004 | 30,200 | **63.03739** | +10.03001 | open63 公开 v10 open solution 重建（pixel SHA match） |
| 5 | 2026-12-25 05:44:59 | 60429308 | 30,200 | **63.23343** | +0.19604 | Day-20 Task-3 Round10.4 stack，T3 OOF 26.1591 |
| 6 | 2026-12-26 04:34 | 60479506 | 30,800 | **67.88622** | +4.65279 | Task-4 发布后：官方 DDPM starter（session6，10 epochs）；T4≈9.31 |
| **7** | **2026-12-27 03:49:58** | **60534280** | **30,800** | **110.87374** | **+42.98752** | 公开 presentation-order + Task-4 全四任务解法重建（moranzavdi） |
| 8 | 2026-12-28 00:00:25 | 60582522 | 30,800 | **109.52413** | −1.34961 | Day-28 自主 Task-4 hybrid（Codex cross-fit vote mice1 + 548k MBR mice2）；未超过最佳 |

> **当前最佳：110.87374，Kaggle ref 60534280。**
> 2026-12-27 03:49:58 UTC 提交；COMPLETE。读取时排名 **59 / 693**，Top1 **122.15550**，Top10 门槛 **118.94728**。

### 1.1 排行榜上下文（每次提交时读取）

| 提交 | rank | n | 榜首 | Top-10 门槛 |
|---|---:|---:|---:|---:|
| v1 (50.57975) | 209 | 505 | 68.76929 | 64.19242 |
| v3 (52.70033) | 202 | 535 | 68.76929 | 65.12479 |
| v5 (53.00738) | 236 | 588 | 92.25271 | 69.52552 |
| open63 (63.03739) | 66 | 608 | 98.45671 | 94.83312 |
| Day-20 T3 (63.23343) | 85 | 642 | 98.60520 | 97.76021 |
| Task-4 DDPM (67.88622) | 119 | 663 | 121.20256 | 114.14711 |
| **110.87 (110.87374)** | **59** | **693** | **122.15550** | **118.94728** |

排行榜变化很大（尤其 Task 4 发布后），所以“当时排名”和“现在排名”不能直接比较。

---

## 2. 每次提交的细节

### 2.1 v1 — 50.57975（2026-12-20）

- 文件：`outputs/actual_v1/kaggle_submission.zip`，7,590,751 B
- SHA-256：`06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0`
- 内容：KRR baseline + 3-seed CNN TTA 融合；T1 Hungarian，T2/T3 pure MBR。
- 提交 06:35:36 UTC；COMPLETE。
- Proxy 预测 51.8636，实测 50.57975（差 −1.28）。
- 排名 209 / 505。

### 2.2 v3 — 52.70033（2026-12-21）

- 内容：10 seeds per mouse/task，90 epochs，full-data 重新训练；T1/T2/T3 均用全数据模型与 KRR refit；T2 使用无标签 session5 shift（mice1 (−1,0)，mice2 (0,−1)）。
- 相对 v2（5 seeds）改动 5,297 行（17.54%）。
- 提交 02:55:46 UTC；COMPLETE。
- **+2.12058**；排名 202 / 535。

### 2.3 诊断探针 A — 45.78372（2026-12-22）

- 文件：`outputs/probes/probe_v3_black_t3_submission.zip`，2,061,416 B
- SHA-256：`d9a52a584dc9da874a3087f74069163de3334e4a8cd7c9761abdf3a80bf1076b`
- 构造：把 v3 的 21,984 个 Task-3 预测全换成 64×64 全黑图，其余不变。
- 提交 02:29:33 UTC；COMPLETE，**45.78372**。
- 由 v3=52.70033 反推：
  - `S3 = 3 × (52.70033 − 45.78372) = 20.74983`
  - `S1 + S2 = 137.35116`；若 T1≈99.49，则 T2≈37.86。
- 这证明 T3 的实际值接近当时 proxy，而 T2 是 v3 的主要增益。
- 该探针只用于诊断，最佳成绩仍是 v3；当天额度用掉。

### 2.4 v5 — 53.00738（2026-12-23）

- 文件：`outputs/actual_v5/kaggle_submission.zip`，5,272,968 B
- SHA-256：`8ac5a177a1c6f1658cf59c29931340ae13f06a51c5b00a17df97cefd35a51c44`
- Task 2/3：`S = 2.0*zrow(KRR_raw) + 0.5*ll_CNN_raw`，不再做最后 row-zscore；Sinkhorn T=1, 500 iter；pure MBR + 精确 2748×2748 expected-OCF 效用矩阵 `U`。
- Task 1：Day-17 self-trained per-session readout slot；raw-fused Hungarian，无 EB。
- 相对 v3 改 20,669 / 30,200 行（68.44%）。
- 提交 02:23:10 UTC；COMPLETE；**+0.30705**。
- 排名 236 / 588。

### 2.5 open63 — 63.03739（2026-12-24）

- 公开解法：`shipeixing/siclink-v10-open-solution-lb-63-03739`（LB 63.03739，ref 60246391，来源 Xing Lab / Shipei Xing，Apache-2.0）。
- 下载其 code dataset 到 `assets/63_open_solution`，用其 `rebuild_submission.py` 重建。
- **像素 SHA 精确匹配** `b41c259a…4ed61`；转换后的 archive 26,530,767 B。
- 提交 02:23:49 UTC；COMPLETE，**63.03739**，**+10.03001**。
- 排名 66 / 608。

### 2.6 Day-20 Task-3 Round 10.4 — 63.23343（2026-12-25）

- 自己复现 open63 的 Task-3 stack（约 5.35 h、30 GB checkpoints）：v5/v6 → FK1/FK2 → UNet v10 → neuroclip → v10 → target。
- 新 T3 OOF 26.1591（公开声称 26.419；比 script reference 的 25.643 高 0.516）。
- 文件：`open63_repro/work/day20_staggered/siclink_day20_t3_r104_v10_kaggle_submission.zip`，20,002,790 B
- SHA-256：`ba4cbf1474a9927e4e8077b275750fe015b9f087dfe90b4cf389fbae915ee570`
- T1/T2 锁在 63.04 基础上；T3 改 14,850 / 21,984 行。
- 提交 05:44:59 UTC，COMPLETE，**63.23343**，**+0.19604**。
- 排名 85 / 642。

### 2.7 Task-4 DDPM baseline — 67.88622（2026-12-26）

- 2026-12-25 比赛更新：Task 4（session6, 2 mice × 300 novel glyphs × 20 trials），必须 **30,800** 行，`S_final = (S1+S2+S3)/3 + 0.5*S4`。
- 用官方 `participant_package_en` 的 conditional DDPM starter，在 session6 上为两只鼠各训 10 epochs（约 3 分钟），合并 63.23343 的 T1–T3 base。
- 文件：`kaggle_submission_merged_ddpm.zip`，SHA-256 `0e55d9c2d5ce3fb52835bd4ce2414f9f6b0509a301fd26662ff1f3a6400a080b`
- 提交 04:34 UTC，ref **60479506**，COMPLETE，**67.88622**。
- 等价于：**63.23343 + 0.5×9.30558**，即 Task-4 DDPM 的 OCF≈9.31。
- 排名 119 / 663。

### 2.8 公开 presentation-order 全四任务解法重建 — 110.87374（2026-12-27）

- 公开解法：`moranzavdi/siclink-all-four-tasks-lb-110-87`（notebook，2026-12-25 19:13 UTC，Public LB 110.87374）
- 数据：`moranzavdi/siclink-four-tasks-data`（18.5 MB，下载解压到 `new_dec25/public_task4/four_tasks_data/`）
- 关键内容：
  - 从 spike recordings 推断固定 5-pass 的 presentation order（主办方允许用于 Task 1–3）；旧 30,200 任务公开版本 LB 91.54087。
  - Task 4：训练 response model + 候选图概率 + expected OCF，生成 600 张图（约贡献 17 分）。
  - 作品/源码：`reference.npz`、`answers_task4.npz`、`source_code.zip.bin` 等。
- 我们重建：
  - 用 `reference.npz`（T1–3 的 30,200 个字符编号）与 `answers_task4.npz`（600 张 Task-4 图）拼 30,800 行
  - 让官方 `kaggle_submission_adapter/convert_to_kaggle.py --check` 通过
  - 文件：`submission_moranzavdi_110.zip`，8,771,208 B；zip SHA-256 `51eea2789eff57c4e9a6a3552c33b1e5c96430c115cf9fccde0e0172724c6d60`
  - 解码 image pixel SHA-256 `4e0f8f1575cccef8b06125e639992d019fa42459ca105ee755249451a8b75fb6`
  - 重建脚本：`build_moranzavdi_110.py`（见 `code/analysis/`）
- 提交 03:49:58 UTC，ref **60534280**，COMPLETE，**110.87374**。
- 排名 **59 / 693**；Top1 122.15550，Top10 门槛 118.94728。
- **+42.98752**，新的最佳。

---

## 3. 提交失败 / 被拒

| 时间 | 尝试 | 结果 | 说明 |
|---|---|---|---|
| 2026-12-26 ~11:50 北京 | Day-21 T3 margin=0 候选（30,200 行，旧格式） | **ERROR** ref 60477519 | `Submission has 30200 rows but 30800 were expected.` 比赛已改成 Task4 30,800 行。**错误提交未消耗当天额度**（之后 12:34 北京成功提交 Task-4 DDPM）。 |
| formerly | v2, v4, Day-21 T3 margin=0 | 已构造但未上传 | 因为比赛 update / 策略变化或旧格式不再有效。 |

> 2026-12-26 早上的旧 30,200 行候选在 Task-4 更新后全部作废；其 `.zip` 仍留在本地，但不再作为有效提交。

---

## 4. 已准备但未提交的候选（截至 2026-12-27）

### 4.1 T4 全黑探针（诊断用）

- 从 110.87374 submission 出发，把 600 个 Task-4 预测全部置黑。
- 文件：`probe_110_t4_blank_submission.zip`，7,650,460 B
- SHA-256：`dd77f4e977928b9851a4b83c23ec98f6d387f8a4f37a2a0b4dda4793f8451fcf`
- 官方 adapter check 通过：30,800 valid 64×64 grayscale PNGs。
- 若提交，分数 P=`mean(S1,S2,S3)`，则 `S4=2×(110.87374−P)`。
- **尚未上传**；截至 2026-12-27 额度已用（110.87 提交）。

### 4.2 12-27 独立重训的候选

- 4 个 clean response model + practice-image pool 的 held-out 验证已完成（见 [`retraining-2026-12-27.md`](retraining-2026-12-27.md)）。
- 在 343 check 上，weighted MBR 的 local OCF 从 288k pool 的 38.55/30.33（avg 34.44）逐步提高到 union pool 的 41.64/29.79（avg 35.72）；按 mouse 选 best（m1 union + m2 548k）为 41.64/30.29（avg 35.97）。详见 [`survey-latest-methods.md`](survey-latest-methods.md)。

### 4.3 Day-28 Task-4 candidate（已生成，计划 2026-12-28 08:00 北京自动提交）

- 文件名：`submission_day28_task4_m1union_m2big.zip`；本地：`siclink_day28_task4_m1union_m2big_submission.zip`
- 大小：**8,587,538 B**；zip SHA-256：`5336d615d255a120e59d02a1c0557b0ce5401dd867b66237f90682017e5fc28e`
- Task-4 解码图片 pixel SHA-256：`792299a1c48cf162602699230c5bdff747ebbf4fa62e0099b6a81907a4599d87`
- 官方 adapter check：**30,800 valid 64×64 grayscale PNGs**（通过）
- 构造：以 110.87374 提交（ref 60534280）的 T1–T3 不变，只替换 600 个 Task-4 行：
  - mice1：**union pool 1,214,652**，weighted MBR temp=2
  - mice2：**548k pool**，weighted MBR temp=2
  - 参数：`M=300, shr=.5, rep=20, temp=2, steps=60, n=24, lr=.15, oof=0, test=1`
- Local validation（343 check hold-out，5 repeats）：mice1 **41.64** / mice2 **30.29**，平均 **35.97**（此前公开作者 `final` validation 34.25）。注意是在同一 check 上选的 per-mouse pool，存在选择偏差。
- **原计划 2026-12-28 08:00 北京自动提交**（`day28_auto_submit.py`）。但 12-27 21:54 北京已将自动提交切换到 4.4 的 Codex hybrid 候选（原脚本已停用）；本 zip 保留作为 offline fallback。
- 仍未提交；结果待回来补充。

### 4.4 Task 4 交叉校准与投票候选（2026-12-28 08:00 北京已提交）

- `submission_t4_m1_hybrid_vote.zip` 共 8,691,025 字节，SHA-256 为 `ee6ef097f62dac00c32802a5577d398b733c9306e4f3029e91793611cbd36d36`。官方 adapter 验证了全部 30,800 张 64×64 灰度 PNG。
- 相比 4.3 的原候选，只改动第一只鼠的 300 行；其余 30,500 行保持不变（已独立重开 zip 核对 T1–T3 = 0 行变化、mice2 = 0 行变化）。
- **2026-12-28 08:00 北京自动提交成功**：ref **60582522**，COMPLETE，Public LB **109.52413**。T1–T3 与 110.87374 相同；相对最佳 −1.34961，即 `ΔS4 = −2.69922`。最佳仍 110.87374；今日额度已用。
- [实验记录和逐字得分](../code/analysis/task4_hybrid/README.md)中，第一只鼠的五折交叉校准结果在两个采样种子下分别提高 1.226 和 1.500 OCF；对同批字跨种子配对 bootstrap 的 95% 区间为 +0.577 至 +2.145。完整对照下（m1 五折 + m2 原预测）两种子均值从 35.058 提高到 36.421。打包使用种子 0。提交后实测 **109.52413**，与五折交叉验证 31.57 的预期吻合（见下）。

### 4.5 Day-28 结果解读

- `110.87374 → 109.52413`，差 **−1.34961**；T1–T3 未变，所以 `ΔS4 = 2×(−1.34961) = −2.69922`。
- 若公开 110.87 的 hidden S4 约为 34.4，则本次隐藏 S4 约 **31.7**；这与 cross-fit validation 31.57 非常接近。**因此五折交叉验证的绝对值是可信的**；之前的 35.97/41.64 是同批 check 校准的高估值，不能拿去和公开 34.4 比较。
- 另外，Codex hybrid 的 +1.23 是相对「我们自己的 Day28 原候选」（其 fair baseline 30.95），不是相对 public 110.87。提交仍替换了全部 600 个 Task4 行（m1 hybrid + m2 548k MBR），而 m2 的 fair 值 26.87 明显低于 public。结果是**相对公开 baseline −2.7 OCF**。
- 下一个候选必须至少追回这 2.7 OCF：公开的 Task4 答案仍是当前最强 baseline；我们的独立 response-model 还需 drawing network/更好流程才可能超越。 

---

## 5. 备注：数字之间的关系

- 30,200 行时代（v1–Day-20），提交是 2,720 + 5,496 + 21,984；评分是三个任务均值。
- Task 4 更新后（30,800 行），多了 600 行 Task-4；`S_final=(S1+S2+S3)/3+0.5*S4`，满分 150。
- 因此 63.23343 和 110.87374 不能简单比较；110.87 的提升主要来自公开 presentation-order 解法的 T1–T3 提高 + Task 4≈34.4。
- **110.87 的任务级精确分解并未由探针确认**。若取公开作者的 T3 验证约 81.4、旧版约 91.54，则 T1–T3 均值约 93.8，反推 S4≈34.4；这是推断，不是官方 breakdown。
