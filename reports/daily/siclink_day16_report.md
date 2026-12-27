# SiClink Day-16 report — diagnostic comparison against the public 59.31 release

Date: 2026-12-22 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`.
The public 59.31 v40 predictions were used **for diagnostics only**: they were
not used as labels/training targets, were not blended into any model, and were
not copied into any submission. Existing archives (`outputs/actual_v1`,
`actual_v3`, `actual_v4_exactutil`), `data/`, `baseline/`, caches, and score
stores were left untouched. **Nothing was uploaded.** New artifacts are
`compare_5931.py`, `scripts/compare_to_5931.py`,
`scripts/analyze_day16_disagreement.py`, `tests/test_day16.py`,
`reports/day16_comparison.json`, `reports/day16_disagreement.json`, and
`reports/day16_logs/` (plus this report).

## What was implemented

| File | Purpose |
|---|---|
| `compare_5931.py` | Reconstruct all 30,200 59.31 prediction images from `predictions_index.csv` + `own_pixels.npz` + `pictures.npz` (pixels looked up by `sample_id`; index rows resolve `form=bin` as `(picture>=128)*255` and also handles `raw`); strict release-count checks; resolved-array SHA-256 checksums; decode our submission zips by `sample_id`; official-OCF pseudo-reference scoring; exact/binary/candidate agreement; per-task, per-task×mouse, per-block, and per-task×kind summaries; pairwise comparisons among our versions and agreement-transition counts. |
| `scripts/compare_to_5931.py` | CLI that reconstructs the release, verifies expected counts/forms, decodes v1/v3/v4, runs official GPU OCF scoring against the `>=128`-binarised 59.31 images, prints tables, and writes `reports/day16_comparison.json`. |
| `scripts/analyze_day16_disagreement.py` | Read-only supplementary disagreement analysis: approximate nearest-crisp candidate agreement for 59.31 gray `pixels` rows; row-level T1/T3 score-margin, posterior-entropy, and 59.31-candidate top-k rank analysis reconstructed from existing caches/counts (with reproduction gates); block-level confidence-vs-agreement correlation from saved diagnostics. Writes `reports/day16_disagreement.json`. |
| `tests/test_day16.py` | 9 new tests: synthetic index `bin`/`raw`/pixels reconstruction and error cases, archive alignment, real-release counts/checksums, candidate lookup/resolution, fake-scorer metric/grouping/transition logic, and committed-report reconciliation/gates. |

### Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`. GPUs 2/3 were idle and used.

```bash
# 1. Reconstruct 59.31 release + decode v1/v3/v4 + official OCF pseudo-reference comparison (96.9 s on GPU 2)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 $PY \
  -m siclink_lab.scripts.compare_to_5931 --device cuda:0 --batch-size 512 \
  --out siclink_lab/reports/day16_comparison.json \
  > siclink_lab/reports/day16_logs/compare_to_5931.log 2>&1

# 2. Supplementary gray-row candidate + T1/T3 row-level margins/top-k + block correlation (43.0 s on GPU 2)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 $PY \
  -m siclink_lab.scripts.analyze_day16_disagreement --device cuda:0 \
  --out siclink_lab/reports/day16_disagreement.json \
  > siclink_lab/reports/day16_logs/analyze_day16_disagreement.log 2>&1

# 3. Full test suite (176 tests)
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=3 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day16_logs/tests_all.log 2>&1
```

## 1. Reconstruction of the 59.31 release (all assertions passed)

`predictions_index.csv` has 30,200 unique `sample_id`s whose set equals our
test-ID set. Its row order is task1→task2→task3 numeric `pic*` order (the
README's official `sample_submission` order); our archives/`load_test_sample_ids`
use catalog-block order. Both orders cover the exact same IDs, and all
comparisons below align by `sample_id`. No archive was changed.

| Task | total rows | `kind=index` | `kind=pixels` |
|---|---:|---:|---:|
| task1 | 2,720 | 0 | 2,720 (binary font renders) |
| task2 | 5,496 | 4,170 | 1,326 (gray) |
| task3 | 21,984 | 2,802 | 19,182 (gray) |
| **all** | **30,200** | **6,972** | **23,228** |

- Index forms: **6,972 `bin`, 0 `raw`** (all index rows `form=bin`, exactly as README).
- `own_pixels.npz`: 23,228 unique `sample_ids`, exactly the 23,228 `pixels` rows, no missing/extra; images `(23228,64,64)` uint8.
- `pictures.npz`: `(2748,64,64)` uint8; all 2,748 crisp masks unique; index `train_index` range 1..2747 (0 unused), all valid.
- Resolved arrays are `(30200,64,64)` uint8, task1 binary 0/255.
- SHA-256 of resolved arrays:
  - all rows (CSV order): `6677a1a196ee817aa749ad5705705502f651f0c31c4dd8fa00b9c083188db07e`
  - task1: `8cde792bf708fb4a12a3d1badc4ed1030767d398ea15c634a0ec744a6cd2a011`
  - task2: `b70164a72e379b980628e0dc927d568130188f0b99a3a2bd1240f0c68c99bd86`
  - task3: `fb322790d1972ef1e8781206b927c43f46ffd00bd9f71884008001c3fd843ddc`
  - per task×kind hashes are in `reports/day16_comparison.json`.

Our archive SHA-256s (verified/unchanged): v1 `06cea3a8…`, v3 `f548837e…`, v4 `dd0dbeb444790f2c567db6b3baecb7b6ad7b85788b469404b72001497d3b86b4`.

## 2. Our v1/v3/v4 vs the 59.31 pseudo-reference

**Pseudo-reference caveat (central):** every OCF number below is
`OCF(our_prediction, 59.31_prediction >= 128)` through the official scorer.
The target is **another model's prediction, not ground truth**. Absolute
pseudo-OCF is therefore NOT our actual leaderboard score. This is clear from
the numbers themselves: our actual LB scores are v1 50.57975 and v3 52.70033,
while pseudo equal-task means are v1 **56.0197** and v3 **59.0786** (+5.4 to
+6.4 inflated). Agreement with 59.31 is also not correctness: a disagreement
may be our error, their error, or both wrong. T2/T3 `pixels` reference rows are
gray MBR outputs thresholded at ≥128, so their binary masks are approximate;
only `index` rows are exact crisp training-picture copies (still a predicted
label). All relative comparisons are diagnostic, not submission guidance.

### Overall and per task

Official OCF, `>=128`-binarised 59.31 reference; agreement is image-mask equality.

| Version | Equal-task mean OCF | Row-weighted mean OCF | Exact-image agr. | Binary-mask agr. | Binary-agree rows / disagree |
|---|---:|---:|---:|---:|---:|
| v1 | 56.0197 | 39.8249 | 15.48% | 16.44% | 4,964 / 25,236 |
| v3 | 59.0786 | 42.8493 | 17.34% | 18.51% | 5,589 / 24,611 |
| v4 | 59.1048 | 42.9557 | 17.32% | 18.49% | 5,584 / 24,616 |

| Version | Task | n | Mean OCF | Exact agr. | Binary agr. | Binary-agree / disagree | Mean OCF on disagreement rows |
|---|---|---:|---:|---:|---:|---:|---:|
| v1 | task1 | 2,720 | 94.2300 | 92.06% | 92.06% | 2,504 / 216 | 27.3407 |
| v1 | task2 | 5,496 | 41.0391 | 23.40% | 23.62% | 1,298 / 4,198 | 22.8087 |
| v1 | task3 | 21,984 | 32.7900 | 4.02% | 5.29% | 1,162 / 20,822 | 29.0392 |
| **v3** | **task1** | 2,720 | **94.3899** | **92.24%** | **92.24%** | **2,509 / 211** | **27.6802** |
| **v3** | **task2** | 5,496 | **47.5483** | **30.90%** | **31.06%** | **1,707 / 3,789** | **23.9181** |
| **v3** | **task3** | 21,984 | **35.2976** | **4.69%** | **6.25%** | **1,373 / 20,611** | **30.9874** |
| v4 | task1 | 2,720 | 94.3899 | 92.24% | 92.24% | 2,509 / 211 | 27.6802 |
| v4 | task2 | 5,496 | 47.4583 | 30.82% | 31.00% | 1,704 / 3,792 | 23.8478 |
| v4 | task3 | 21,984 | 35.4663 | 4.68% | 6.24% | 1,371 / 20,613 | 31.1741 |

v3/v1 pseudo equal-task deltas: +3.0589 (+3.06) over v1; v4 is +0.0262 over
v3 (T2 −0.0900, T3 +0.1688, T1 unchanged). Note these pseudo deltas are larger
than the actual v1→v3 LB delta (+2.1206); direction agrees, magnitude is
inflated by the pseudo-reference.

### Per task × mouse (v1/v3/v4)

| Cell | n | v1 OCF | v1 bin agr. | v3 OCF | v3 bin agr. | v4 OCF | v4 bin agr. |
|---|---:|---:|---:|---:|---:|---:|---:|
| task1/mice1 | 1,360 | 98.2766 | 97.43% | 97.8616 | 96.69% | 97.8616 | 96.69% |
| task1/mice2 | 1,360 | 90.1833 | 86.69% | 90.9182 | 87.79% | 90.9182 | 87.79% |
| task2/mice1 | 2,748 | 51.8527 | 37.77% | 62.4607 | 50.91% | 62.2093 | 50.55% |
| task2/mice2 | 2,748 | 30.2255 | 9.46% | 32.6360 | 11.21% | 32.7073 | 11.46% |
| task3/mice1 | 10,992 | 35.0970 | 7.86% | 38.2906 | 9.37% | 38.4497 | 9.33% |
| task3/mice2 | 10,992 | 30.4830 | 2.71% | 32.3045 | 3.12% | 32.4830 | 3.14% |

v3 improves pseudo OCF/agreement over v1 in all six cells (T1 mice1 is the
exception on pseudo OCF/agreement: v1 97.43% vs v3 96.69% agreement, though
v3 OCF 97.86 vs 98.28 is also slightly lower there; T1 mice2 improves). The
striking cell imbalance is T2 mice1 vs mice2 (v3 62.46 vs 32.64 OCF; 50.9%
vs 11.2% agreement) and mice2 T1 vs mice1 (87.8% vs 96.7% agreement).
T3 per-session binary agreement is very low everywhere (v3 mice1 sessions1–4
OCF 36.63/42.61/34.18/39.74, agreement 8.04/12.45/6.51/10.48%; mice2 sessions1–4
OCF 33.48/30.73/34.90/30.12, agreement 3.28/2.77/4.33/2.11%).

### By task × reference kind (v3; v4 nearly identical)

Exact agreement equals binary agreement on all crisp reference rows; it is 0%
on gray `pixels` rows because our arrays are crisp binary and 59.31's are gray.

| Task/kind | n | Mean OCF (v3) | Binary agr. count/rate | Exact agr. rate | Explicit-index candidate agr. |
|---|---:|---:|---:|---:|---:|
| task1/pixels | 2,720 | 94.3899 | 2,509 / 92.24% | 92.24% | n/a (all map to T1 candidates) |
| task2/index | 4,170 | 53.7968 | 1,698 / 40.72% | 40.72% | 1,698 / 40.72% |
| task2/pixels | 1,326 | 27.8983 | 9 / 0.68% | 0.00% | gray, no explicit index |
| task3/index | 2,802 | 50.0984 | 1,030 / 36.76% | 36.76% | 1,030 / 36.76% |
| task3/pixels | 19,182 | 33.1355 | 343 / 1.79% | 0.00% | gray, no explicit index |

v4: T2 index 53.7295/40.62%, T2 pixels 27.7364/0.75%, T3 index
50.1026/36.72%, T3 pixels 33.3283/1.78%, T1 same as v3.

The `kind=index` rows are 75.9% of T2 and only 12.7% of T3 rows; they resolve
to exact crisp training pictures, so their pseudo-reference mask is exact
(no gray-threshold approximation). On those exact rows our candidate agreement
is 40.7% (T2) and 36.8% (T3), and pseudo OCF is ~50–54; gray `pixels` rows
have lower OCF (~28–33) and cannot be judged by exact-mask equality alone.

Gray-row candidate approximation (supplementary): thresholded 59.31 gray masks
exactly match a training picture on only 6.94% of T2 pixels rows and 5.34% of
T3 pixels rows, so 0.68%/1.79% binary agreement understates semantic
agreement. Approximating their candidate by the crisp training picture with
maximum cosine similarity to their ≥128 mask gives nearest-crisp agreement
v3 T2 9.43% / T3 15.01% (v4 9.05% / 15.26%); combined with exact index rows,
approximate candidate agreement is T2 33.17% / T3 17.78% (v4 33.01% / 17.99%).
Our candidate is in their top-10 nearest crisp pictures for 15.7% (T2) / 22.2%
(T3) of gray rows, median rank 393.5 / 305 among 2,748 pictures (chance top-10
= 0.36%); v4 improves T3 slightly (22.4%) and is slightly lower on T2 (15.5%).

## 3. Is our T1 really ~99.5? Strong evidence it is not

Both our T1 outputs and 59.31's T1 outputs are binary renders of the **same**
340-candidate glyph set: 100% of rows (all 2,720 for both) resolve exactly to
one of the 340 `images_bin` candidates, and our archived predictions reproduce
the model's decoded candidate columns. Therefore exact-image agreement and
candidate-glyph agreement are identical here.

- v3/v4 exact = candidate agreement with 59.31: **2,509 / 2,720 = 92.24%**
  (211 disagreements); v1: 2,504 / 2,720 = 92.06%.
- Per mouse: mice1 **96.69%** (1,315/1,360; 45 disagreements), mice2
  **87.79%** (1,194/1,360; 166 disagreements).
- Per T1 block (v3 agreement / diagnostic `fused_top2_zscore_margin_mean`):
  mice1 s1 98.24%/0.2195, s2 99.41%/0.2949, s3 90.29%/0.1672, s4
  98.82%/0.2012; mice2 s1 77.65%/0.0493, s2 96.76%/0.0854, s3
  83.24%/0.0740, s4 93.53%/0.0960.
- Mean pseudo-OCF v3 T1 = 94.3899 (100 on the 92.24% agreement rows, 27.68
  on disagreement rows).

Interpretation: if 59.31's T1 score/accuracy is q≈98.8%, then from observed
agreement A=0.9224 (and letting b = rows where ours is right and theirs wrong,
d = both wrong), our accuracy p is bounded by
`A + q - 1 ≤ p ≤ A + 1 - q` = **91.04%–93.44%**. Under independent errors
p≈93.3%. That is **far below the ~99.5 proxy assumption** (Day-9/6 proxy T1
Hungarian 99.4878, mice1 ~100, mice2 ~98.98). Conversely, if our T1 truly were
99.5%, union-bound disagreement would force 59.31's T1 accuracy ≤92.74%,
contradicting the ~98.8 estimate. The two published/proxy assumptions cannot
both be true: observed agreement is a hard fact, and the most likely reading
is our hidden-test T1 is roughly **91–93%**, with mice2 sessions 1 and 3 the
weakest blocks. This also reconciles the LB arithmetic: with T1≈92–93%,
T3=20.74983, and v3 LB 52.70033 = mean of the three task scores,
`T2 = 137.35116 - T1 ≈ 43.9–46.3` (at least ≥37.35 even if T1 were 100), so
our actual hidden T2 is probably higher than the old ~35 proxy, not lower.

## 4. Pairwise v1/v3/v4 and agreement transitions vs 59.31

Binary/exact agreement among our own versions (all are crisp binary):

| Pair | Scope | n | Binary agr. | Changed rows |
|---|---|---:|---:|---:|
| v1 vs v3 | overall | 30,200 | 50.16% | 15,051 |
| | task1 | 2,720 | 94.04% | 162 |
| | task2 | 5,496 | 50.82% | 2,703 |
| | task3 | 21,984 | 44.57% | 12,186 |
| v1 vs v4 | overall | 30,200 | 50.10% | 15,071 |
| v3 vs v4 | overall | 30,200 | **96.12%** | **1,173** |
| | task1 | 2,720 | 100.00% | 0 |
| | task2 | 5,496 | 94.01% | 329 |
| | task3 | 21,984 | 96.16% | 844 |

Agreement transitions vs 59.31 (binary mask):

| Pair | both agree | only first | only second | neither |
|---|---:|---:|---:|---:|
| v1 → v3 (all) | 4,474 | 490 | 1,115 | 24,121 |
| v1 → v3 task1 | 2,444 | 60 | 65 | 151 |
| v1 → v3 task2 | 1,120 | 178 | 587 | 3,611 |
| v1 → v3 task3 | 910 | 252 | 463 | 20,359 |
| v3 → v4 (all) | 5,536 | 53 | 48 | 24,563 |
| v3 → v4 task2 | 1,674 | 33 | 30 | 3,759 |
| v3 → v4 task3 | 1,353 | 20 | 18 | 20,593 |

v3's 10-seed ensemble moves net +625 rows toward 59.31 (mostly T2 +409, T3
+211). v4 (exact utility) changes 1,173 rows from v3; relative to 59.31 it is
nearly neutral on agreement/net OCF (+0.026 overall; T2 slightly down, T3
slightly up), and it gains T3 OCF despite two fewer exact-agreement rows
because exact-utility MBR selects visually closer non-identical glyphs on some
rows.

## 5. Disagreement-row analysis (supplementary; read-only)

- **T1 row-level margins/top-k** (reconstructed scores reproduce saved
  diagnostics exactly: max margin diff 0.0; candidate columns match archive;
  candidate agreement matches image equality). Disagreement rows have much
  lower score margin: mean 0.0554 / median 0.0351 vs agreement rows 0.1563 /
  0.0913. 59.31's candidate is in our row-score top-1 for 12.3% of
  disagreement rows (vs 55.9% of agreement rows), top-5 46.0% (vs 86.0%),
  top-10 66.8% (vs 93.0%), top-50 95.3% (vs 99.7%), median rank 6 vs 1.
  Note our final decision uses a per-block Hungarian permutation; per-row
  top-1 equals 59.31 on 52.5% of rows while the permuted prediction agrees on
  92.24%. Thus on most T1 disagreement rows 59.31's glyph is still somewhere
  high in our score list (top-10 for two-thirds, top-50 for 95%), which points
  to ambiguity/permutation-constrained choice and/or systematic session shift,
  not simply a missing candidate.
- **T3 row-level posterior** (reconstructed fused scores/Sinkhorn posterior
  reproduce saved `posterior_mean_row_entropy` and `posterior_mean_row_max` to
  0.0 abs diff; v3/v4 share the same scores/posterior, only MBR decisions
  differ). Agreement rows vs disagreement rows: posterior entropy 0.9249 vs
  1.7652, row max 0.6882 vs 0.4700, score top-2 margin 0.6805 vs 0.2939;
  row-level Pearson of margin/row-max with agreement +0.262/+0.247 and
  entropy −0.247. 59.31's candidate (exact train index for index rows,
  nearest-crisp approximation for gray rows) is in our posterior top-1/5/10/50
  for 17.9/44.0/56.3/79.9% of all rows and 14.4/40.4/53.4/78.5% of
  disagreement rows (median rank 9 vs 1). Our posterior is much less certain
  on disagreement rows, and a majority of the time still gives 59.31's
  candidate non-trivial top-10/top-50 mass.
- **Block-level confidence:** saved diagnostic confidence correlates strongly
  with agreement vs 59.31 — T1 8 blocks Spearman ρ=0.881 (confidence vs binary
  agreement) and 0.905 (vs mean pseudo-OCF); T3 8 blocks ρ=0.714 / 0.643
  (v3; v4 essentially identical). T2 has only 2 blocks so the correlation is
  trivially 1.0. This confirms low-margin blocks are exactly where our
  predictions differ from a strong public model.
- **T2 row-level final posterior margins were not recomputed** (recovering the
  final T2 posterior would require re-running the ~108 s self-training
  adaptation). Overall T2 disagreement counts/transitions are in the tables
  above; its block diagnostics agree with the same trend (mice1 block higher
  agreement 50.9% / posterior max than mice2 11.2%).

No 59.31 answer was used to alter our predictions, rerank outputs, or build
any archive.

## Conclusions — where our likely bottleneck is

1. **T1 is very likely the biggest surprise / proxy optimism:** v3 agreement
   with a ~98.8%-accurate T1 model is only 92.24%, bounding our T1 near
   91–93% if that estimate holds — not 99.5%. The weakest blocks are
   T1/mice2/session1 (77.7% agreement) and mice2/session3 (83.2%), both with
   low saved margins. This alone would explain most of the LB gap vs 59.31
   and implies our actual T2 is ~44–46 (from T1+T2=137.35116), likely much
   better than the old T2 proxy suggested.
2. **T2 mice2 is the clearest cell-level weakness:** pseudo OCF 32.64 vs mice1
   62.46 (agreement 11.2% vs 50.9%). If 59.31's published T2 mice1 is ~66.8
   and total/T1/T3 imply a task-2 mean around ~53–54, their mice2 is likely
   ~40 vs our much lower pseudo-relative mice2. T2 mice1 is our closest cell
   to 59.31 (pseudo OCF 62.46 vs their ~66.8). On exact T2 `index` rows our
   candidate agreement is only 40.7%.
3. **T3 is weak in both agreement and confidence:** 93.8% of T3 rows differ
   from 59.31 (only 6.25% binary agreement; 36.8% on exact index rows, ~15%
   approximate nearest-crisp on gray rows), pseudo OCF 35.30 (inflated;
   actual probe 20.75 vs their published ~25–26), high posterior entropy on
   disagreement rows, and our T3 gaps are broad across all 8 blocks/mice.
   T3 remains a major bottleneck alongside T1 and T2 mice2.
4. **Evidence quality:** total pseudo equal-task means (v1 56.02, v3 59.08,
   v4 59.10) are inflated relative to actual LB (50.58, 52.70) and must not be
   read as score estimates. The useful signals are relative: version-to-version
   direction, per-cell/per-kind disagreement patterns, margin/confidence
   relationships, and the T1 consistency check/bound.

## What this does and does not tell us

- **Does:** verifies exact release reconstruction/counts/checksums; quantifies
  where our versions differ from a strong public prediction; separates crisp
  exact-index rows from approximate gray rows; shows v3 improves over v1 and
  v4's exact-utility change is small (mostly T3 OCF up, T2 down); demonstrates
  disagreement concentrates in low-margin/low-posterior-max rows and in
  specific T1/T2/T3 cells; flags the T1 proxy/estimate inconsistency and likely
  bottleneck cells.
- **Does not:** measure our actual LB score or true accuracy; treat 59.31 as
  ground truth; distinguish "we are wrong" from "they are wrong" on any
  individual row; give exact candidate identity on gray T2/T3 reference rows
  (nearest-crisp mapping is approximate); provide T2 final-posterior row
  diagnostics; validate that changing anything toward 59.31 would help the
  hidden target (and doing so is explicitly out of scope/forbidden). All
  outputs are diagnostic only; nothing was uploaded.

## Artifacts and tests

- `reports/day16_comparison.json` — full release counts/checksums/archive
  hashes, per-version overall/by-task/by-task×mouse/by-block/by-task×kind/by-
  task×mouse×kind metrics, pairwise version comparisons, agreement transitions.
- `reports/day16_disagreement.json` — gray nearest-crisp analysis, T1/T3
  row-level margin/top-k summaries with reproduction gates, block confidence
  correlations.
- Logs: `reports/day16_logs/compare_to_5931.log`,
  `analyze_day16_disagreement.log`, `tests_all.log`.
- Code: `compare_5931.py`, `scripts/compare_to_5931.py`,
  `scripts/analyze_day16_disagreement.py`, `tests/test_day16.py`.
- Tests: **176 tests pass in 76.207 s** (167 prior + 9 new Day-16 tests).
