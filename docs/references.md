# 公开资源、引用与许可

访问/使用时间为 2026-12-18 至 2026-12-27。链接可能随时间变化；Kaggle 的 notebook/dataset 路径以下面记录为准。

## 1. 比赛与官方材料

- **SiClink Mouse Visual Reconstruction BCI Challenge** — <https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge>
  - 官方 evaluator / OCF scorer、Task 4 DDPM starter、比赛规则均来自比赛数据与 `participant_package_en`。
  - 2026-12-25 的 Task 4 更新：`session6`、600 novel glyphs、30,800 行提交、`S_final=(S1+S2+S3)/3+0.5*S4`。
- **Host forum clarifications**:
  - `https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/770969` — presentation-order / using spike recordings.
  - `https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/772036` — confirmation / discussion of allowed inference from spikes.
  - `https://www.kaggle.com/competitions/siclink-mouse-visual-reconstruction-bci-challenge/discussion/771660` — high-score review discussion.
  - 关键边界：主办方明确允许从 **spike recordings** 推断 presentation order，用于 **Tasks 1–3**；Task 4 不能用这个 order，且只从 training trials 学 response model（公开作者的说明）。引用时请以原帖/最新规则为准。

## 2. 公开解法与数据

### 2.1 moranzavdi — All Four Tasks, LB 110.87（我们 110.87374 的主要依据）

- Notebook: <https://www.kaggle.com/code/moranzavdi/siclink-all-four-tasks-lb-110-87>
  - 2026-12-25 19:13 UTC；LB **110.87374**。
  - 旧 30,200 行版本约 91.54087。
  - 采用 presentation order + Task 4 response model + candidate probability/expected-OCF drawings。
- Dataset: <https://www.kaggle.com/datasets/moranzavdi/siclink-four-tasks-data>
  - 我们使用的文件：`reference.npz`, `order.npz`, `order_answers_task2.npz`, `order_answers_task3.npz`, `answers_task1.npz`, `answers_task4.npz`, `similarity.npy`, `source_code.zip.bin` 等。
- 源码许可（摘自其 `HOW_TO_RUN.md`）：
  - “Our code is under Apache-2.0.”
  - `v10_blocks.py` / `v10_encoder.py` 含 SiClink v10 Open Solution 的函数，Copyright 2026 Shipei Xing / Xing Lab，Apache-2.0；license notice in `LICENSE_APACHE2_for_v10_architectures.txt`。
  - `earlier_work/siclink/exp28_krr_assign` ports ideas of the public notebook by mufasasimon。
- 我们将其 Apache-2.0 source 复制到 `/work/.../moranzavdi_repro` 进行 Task 4 重训；仓库中的 `code/analysis/` 是我们自己写的重建/验证脚本，不改用其为其他用途。

### 2.2 shipeixing — v10 Open Solution, LB 63.03739（30,200 行时代）

- Notebook: <https://www.kaggle.com/code/shipeixing/siclink-v10-open-solution-lb-63-03739>
- 我们下载其公开 code dataset（`assets/63_open_solution`），按 `rebuild_submission.py` 重建，像素 SHA 与公开提交一致；得到 63.03739。
- 其 v10 architecture / code 是 Apache-2.0 许可（见公开 notebook/dataset）；v10 属于 Shipei Xing / Xing Lab。

### 2.3 其他被参考的公开解法

- `moranzavdi/siclink-full-solution-how-lb-59-31402` — <https://www.kaggle.com/code/moranzavdi/siclink-full-solution-how-lb-59-31402>：早期 59.31 reference；Day-16/17 用于 T1 诊断对照。
- `moranzavdi/siclink-identify-self-train-lb-48-144` — <https://www.kaggle.com/code/moranzavdi/siclink-identify-self-train-lb-48-144>（历史）。
- `itzzomkar/siclink-dualnet-anscombe-mbr-lb-45-23693` — <https://www.kaggle.com/code/itzzomkar/siclink-dualnet-anscombe-mbr-lb-45-23693>（更早的公开 reference）。
- `devraai/siclink-sequence-and-link-certainty-analysis` — <https://www.kaggle.com/code/devraai/siclink-sequence-and-link-certainty-analysis>：2026-12-26 的 order/link-certainty EDA；我们读过，未采用其结果作为模型输入。
- `user344023/siclink-unseen-5357-glyphs` — <https://www.kaggle.com/datasets/user344023/siclink-unseen-5357-glyphs>：见到过该数据集，但最终未使用（我们的 font extras 由 SourceHan 自行渲染）。

### 2.4 字体

- **Source Han Sans SC Regular**（`SourceHanSansSC-Regular.otf`；Adobe/Google；SIL Open Font License 1.1）— 用于生成 Task 4 的 practice images 和 Task 1/Task 4 相关 glyph 重建。
- 字体与 `table_chars.txt` 从公开渠道/此前工作取得；字体本身不包含在此仓库。

## 3. 引用建议

如果引用我们的工作，可以写：

> Team Huuuky, “SiClink Mouse Visual Reconstruction BCI Challenge — Team Huuuky 工作记录,” GitHub repository, 2026. 基于 Kaggle competition SiClink Mouse Visual Reconstruction BCI Challenge 及 moranzavdi/shipeixing 的公开分享。

由于本仓库是比赛研究记录，并非同行评审论文，引用时请把它作为 technical report / worklog 处理。复现/二次使用请同时遵守：

- Kaggle competition rules、官方数据条款；
- moranzavdi 源码的 Apache-2.0 及其中 v10 的 Apache-2.0 attribution；
- shipeixing / Shipei Xing / Xing Lab 的 v10 code 许可；
- Source Han Sans 的 SIL OFL 1.1；
- 任何其他公开数据/notebook 的原始许可。

我们没有打包或重新分发原始比赛数据、第三方 source code 的完整副本或模型权重；如需要，请从上面链接自行获取。
