# SiClink Day-8 report — T2 target-session adaptation / self-training (pilot)

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified and nothing was uploaded. Caches and
adapted checkpoints/score stores live under `runs/` (git-ignored); result JSONs
and logs live under `reports/`. No KRR model or full CNN was retrained: existing
T2 checkpoints `runs/cnn_task2_{mouse}_seed{0,1,2}_ep90.pt` were reused with a
new fourth readout slot.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| 3→4 slot expansion | `t2_adapt.py` | `expand_state_dict_to_4_sessions` copies backbone/shared `C,M,T` and slots 0–2 unchanged; appends slot 3 for `dC`, `dM`, `gain`, `bias` equal to the mean of slots 0–2. `build_4session_model_from_checkpoint` builds `GlyphEncoder(n_sessions=4)`; verified `model4(x)[:,3] == model3.forward_averaged_sessions(x)` and feature/checkpoint predictions match the cached baseline `pred_avg` to ≤1.3e-6. |
| Frozen features + slot training | `t2_adapt.py` | Backbone/shared readout are frozen; `compute_mean_tta_features` caches the exact ±1-px 9-shift mean feature map (readout is linear in feature map, so mean-shift features equal TTA mean prediction). Only slot-4 `dC`, `dM`, `gain`, `bias` are optimised with AdamW + OneCycleLR (`lr=1e-3`, `weight_decay=0`, batch 256) and L2 penalty `l2_pull*(‖dC‖²+‖dM‖²)`. |
| Soft-target math | `t2_adapt.py` | Row posterior `P[r,c]` from Sinkhorn on `zrow(fused)/T`; candidate weights `n_c=Σ_r P[r,c]`, soft targets `t_c=(Σ_r P[r,c] y_r)/n_c`; weighted squared error over candidates equals the direct soft-label double sum `Σ_r Σ_c P[r,c]‖f_c-y_r‖²` up to a prediction-independent constant (unit-tested). Optional hard-threshold mode is implemented but soft mode was stable and used. |
| Self-training loop | `t2_adapt.py`, `scripts/run_t2_adapt.py` | Round 1 uses the starting fused KRR + calibrated-CNN posterior; later rounds reassign posteriors from updated slot predictions using the **frozen** Day-6 calibration parameters `(a,b,H,U,V)` plus KRR scores (no re-fit during adaptation). Slot parameters continue across rounds; snapshots and official OCF are evaluated after each round. |
| Final evaluation / calibration | `t2_adapt.py`, `scripts/run_t2_adapt.py` | Only after adaptation, Day-6 calibration `(a,b,H)` is re-fitted on labelled T2 proxy pairs with the new ensemble slot prediction (`kappa=0.5`, fixed eigenbasis, same settings as Day 6), scored, fused with KRR (`zrow(KRR)+α·zrow(CNN)`), decoded with `zrow`+Hungarian, and evaluated with exact official OCF. T1/T3 are unchanged. |
| Extras / checks | `scripts/run_t2_adapt.py` | Baseline gates (T2 standalone, T2 fused α=2.5, full six-cell fused α=2.5), candidate/row-order checks, rows-changed diagnostics, full T2 α grid, cross-fitted half-split sanity (standalone + fused), label-free uncalibrated-prior mode, T2-only Day-5 MBR check, checkpoint and full score-store export. |
| Tests | `tests/test_t2_adapt.py` | 9 new tests: 3→4 shapes and exact averaged-slot initialisation; TTA mean-feature/checkpoint/readout equivalence; soft-target/direct math equivalence, one-hot/hard threshold and validation; label-leak test via corrupted label metadata/true_cols and identical adaptation outputs; checkpoint save/load/apply shape validation; 3-session-dict builder; cached T2 baseline gate (candidate order, calibrated score reproduction ≤1e-9, standalone and fused α=2.5 Hungarian top-1 reproduction). |

### No-label statement and documented nuances

- The adaptation/self-training path (`run_self_training`, `soft_targets_from_posterior`,
  `train_slot_from_soft_targets`, `score_mu_with_frozen_params`) receives only
  unlabeled session-4 observed mean responses `y`, candidate feature maps and a
  score-derived posterior matrix. Session-4 picture-identity labels
  (`splits["t2"]["val_rows_*"]` targets / true candidate pairing) are never passed
  into training or posterior reassignment. `recalibrated_scores_for_evaluation`
  reads `true_cols` and is called only for final evaluation/half-split, consistent
  with Day 6.
- **Calibration-prior nuance:** the brief's requested starting posterior is the
  existing fused KRR + calibrated CNN likelihood. Its frozen Day-6 calibration
  parameters `(a,b,H)` were originally fitted on labelled proxy pairs in Day 6;
  we treat them as a fixed prior scoring artefact and never re-fit them during
  adaptation. To check that adaptation is not dependent on this, a fully
  label-free variant using uncalibrated `a=0, b=1, H=0, D=V_diag/n` (only the
  label-free session-4 repeat covariance `V`) was also run; it still improves
  (below).
- T2 `y` is the session-4 4-repeat mean in the existing averaged-session z-space
  (training sessions 1–3 mean/std); no session-4 self-normalisation or labels
  were used. Slot fine-tuning uses mean-TTA features without random shift
  augmentation.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python` and idle GPU 7
(`CUDA_VISIBLE_DEVICES=7`, `cuda:0`; other GPUs were occupied by other users).

```bash
# Full T=4 x L2 {3,10,30} x 5-round grid + gates/export/MBR/half-split (524.2 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_adapt --device cuda:0 \
  --temperatures 4 --l2s 3 10 30 --rounds 5 --epochs-per-round 20 --lr 0.001 \
  --out siclink_lab/reports/t2_adapt_cnn.json \
  > siclink_lab/reports/day8_logs/main_grid.log 2>&1

# Temperature exploration at L2=10, 3 rounds (383.2 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_adapt --device cuda:0 \
  --temperatures 1.0 0.5 0.25 0.1 --l2s 10 --rounds 3 --epochs-per-round 20 \
  --lr 0.001 --skip-full-baseline-gate --skip-halfsplit --skip-mbr-check \
  --no-save-best-scores --out siclink_lab/reports/t2_adapt_temp_grid.json \
  > siclink_lab/reports/day8_logs/temp_grid.log 2>&1

# T x L2 refinement around T=0.35–0.7, L2 10/30, 3 rounds (458.5 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_adapt --device cuda:0 \
  --temperatures 0.35 0.5 0.7 --l2s 10 30 --rounds 3 --epochs-per-round 20 \
  --lr 0.001 --skip-baseline-gate --skip-full-baseline-gate \
  --skip-halfsplit --skip-mbr-check --no-save-best-scores \
  --out siclink_lab/reports/t2_adapt_refine.json \
  > siclink_lab/reports/day8_logs/refine_grid.log 2>&1

# Final selected setting T=0.35, L2=30, 2 rounds (174.1 s), with gates,
# half-split, MBR check, checkpoint and score-store export:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_adapt --device cuda:0 \
  --temperatures 0.35 --l2s 30 --rounds 2 --epochs-per-round 20 --lr 0.001 \
  --out siclink_lab/reports/t2_adapt_final.json \
  > siclink_lab/reports/day8_logs/final_selected.log 2>&1

# Fully label-free uncalibrated prior check at the same setting (121.2 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_t2_adapt --device cuda:0 \
  --temperatures 0.35 --l2s 30 --rounds 2 --epochs-per-round 20 --lr 0.001 \
  --posterior-calibration uncalibrated_label_free \
  --skip-baseline-gate --skip-full-baseline-gate --skip-halfsplit \
  --skip-mbr-check --no-save-best-scores \
  --out siclink_lab/reports/t2_adapt_label_free_prior.json \
  > siclink_lab/reports/day8_logs/label_free_prior.log 2>&1

# Tests (83 tests, 199.1 s):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v > siclink_lab/reports/run_tests_day8.log 2>&1
```

## Results

### 1. Baseline reproduction gate

`reports/t2_adapt_final.json` / `reports/t2_adapt_cnn.json`,
`baseline_gate.passed = true`, **`max_abs_diff = 0.0`** vs stored report values:

| Check | Got | Expected |
|---|---:|---:|
| T2 standalone official OCF, mice1 / mice2 | 40.2893 / 22.8869 | same |
| **T2 standalone mean** | **31.5881** | **31.5881** |
| T2 fused α=2.5, mice1 / mice2 | 43.2730 / 25.5087 | same |
| **T2 fused α=2.5 mean** | **34.3908** | **34.3908** |
| Full six-cell fused α=2.5 (T1/T2/T3) | 99.4878 / 34.3908 / 20.4896 | same |
| **Full six-cell mean3** | **51.4561** | **51.4561** |

Candidate/row order verified: T2 `val_rows_*` shape (2748, 4) grouped by
picture index `0..2747`, candidates/targets/true_cols all `0..2747`; recomputed
baseline calibrated score matrix vs stored matrix max abs diff `0.0`; initial
slot-4 feature prediction vs cached per-seed `pred_avg` max abs diff
`1.07e-6–1.31e-6` (ensemble `≤8.7e-7`).

### 2. Reference setting T=4 (L2 × round grid, 5 rounds × 20 epochs)

On row-z-scored fused scores, T=4 gives a nearly uniform Sinkhorn posterior
(mean row entropy **7.899 / 7.900** vs `log 2748 = 7.918`; mean row max
**0.00072 / 0.00070**), so soft targets are dominated by the global mean
response. Only tiny changes result; L2=3 with mice2 is unstable by round 3
(MSE collapses, OCF falls sharply), while L2=10/30 stay stable.

T2 task mean (standalone / fused α=2.5) and mean3 with unchanged T1/T3:

| L2 | Round | Standalone T2 | Fused T2 | Mean3 |
|---:|---:|---:|---:|---:|
| 3 | 1 | 31.5153 | 34.2947 | 51.4240 |
| 3 | 2 | 31.5628 | 34.1315 | 51.3696 |
| 3 | 3 | 28.9530 | 31.6183 | 50.5319 |
| 3 | 4 | 28.4763 | 30.7534 | 50.2436 |
| 3 | 5 | 28.1904 | 30.3948 | 50.1241 |
| 10 | 1 | 31.8274 | 34.2745 | 51.4173 |
| 10 | 2 | 32.1131 | 34.2598 | 51.4124 |
| 10 | 3 | 31.6274 | 34.3447 | 51.4407 |
| 10 | 4 | 32.0070 | 34.2281 | 51.4018 |
| 10 | 5 | 31.5993 | 33.6605 | 51.2126 |
| 30 | 1 | 31.7372 | 34.2430 | 51.4068 |
| 30 | 2 | 32.0944 | 34.3454 | 51.4409 |
| 30 | 3 | **31.7399** | **34.4353** | **51.4709** |
| 30 | 4 | 31.9268 | 34.3921 | 51.4565 |
| 30 | 5 | 31.7234 | 33.8696 | 51.2823 |

Best T=4 grid setting: L2=30, round 3, fused T2 **34.4353** (+0.0445 T2,
+0.0148 mean3); standalone-best T=4 is L2=10 round 2 at 32.1131. T=4 performs
almost no useful discrimination; the lower-temperature exploration below is a
scale adjustment because our `zrow` fused logits need a much smaller temperature
than the reference's raw-scale T=4.

### 3. Temperature exploration (L2=10, 3 rounds × 20 epochs)

Posterior diagnostics on the initial fused matrix (mice1 / mice2):

| T | Mean row entropy | Mean row max | Sinkhorn iters (max 200) | Top-1 diagnostic |
|---:|---:|---:|---:|---:|
| 4.0 | 7.899 / 7.900 | 0.00072 / 0.00070 | 4 / 4 | 0.092 / 0.023 |
| 1.0 | 7.597 / 7.638 | 0.00422 / 0.00273 | 16 / 13 | 0.168 / 0.053 |
| 0.5 | 6.957 / 7.132 | 0.01746 / 0.00842 | 36 / 29 | 0.238 / 0.081 |
| 0.25 | 5.658 / 6.116 | 0.07388 / 0.0350 | 200 / 63 | 0.285 / 0.098 |
| 0.1 | 3.192 / 3.802 | 0.2870 / 0.1918 | 200 / 200 | 0.299 / 0.103 |

(Top-1 diagnostic is reported only for interpretation; posterior construction
uses only scores, never labels.) Results:

| T | Round | Standalone T2 | Fused T2 | Mean3 |
|---:|---:|---:|---:|---:|
| 1.0 | 1 / 2 / 3 | 31.7290 / 31.9743 / 31.7785 | 34.1829 / 34.2226 / 34.3717 | 51.3868 / 51.4000 / 51.4497 |
| 0.5 | 1 / 2 / 3 | 31.9738 / **32.0753** / 32.0390 | 34.5121 / **34.6339** / 34.5095 | 51.4965 / **51.5371** / 51.4956 |
| 0.25 | 1 / 2 / 3 | 31.8466 / 31.9350 / 31.9481 | 34.3780 / 34.4581 / 34.2140 | 51.4518 / 51.4785 / 51.3971 |
| 0.1 | 1 / 2 / 3 | 31.9482 / 32.1620 / 32.1215 | 34.3410 / 34.4298 / 34.4419 | 51.4395 / 51.4691 / 51.4731 |

Better posteriors appear around T≈0.35–0.5. Refinement grid (3 rounds,
L2=10/30):

| T | L2 | Round 1 fused / mean3 | Round 2 fused / mean3 | Round 3 fused / mean3 |
|---:|---:|---:|---:|---:|
| 0.35 | 10 | 34.3873 / 51.4549 | 34.5644 / 51.5140 | 34.4483 / 51.4752 |
| 0.35 | 30 | 34.5207 / 51.4994 | **34.6826 / 51.5534** | 34.5068 / 51.4947 |
| 0.50 | 10 | 34.5121 / 51.4965 | 34.6339 / 51.5371 | 34.5095 / 51.4956 |
| 0.50 | 30 | 34.5312 / 51.5029 | 34.6766 / 51.5513 | 34.5612 / 51.5129 |
| 0.70 | 10 | 34.2229 / 51.4001 | 34.6557 / 51.5444 | 34.3005 / 51.4260 |
| 0.70 | 30 | 34.4310 / 51.4695 | 34.5758 / 51.5177 | 34.5107 / 51.4960 |

Standalone T2 at the best setting (T=0.35, L2=30, round 2) is **32.1395**
(mice1 40.8194, mice2 23.4595; baseline 31.5881).

### 4. Final selected setting: T=0.35, L2=30, round 2, lr=1e-3, 20 epochs/round

`reports/t2_adapt_final.json`, log `reports/day8_logs/final_selected.log`.
Per-cell official OCF, top-1, rows changed and re-fitted calibration:

| Cell | Standalone OCF | Standalone top-1 | Fused α=2.5 OCF | Fused top-1 | Rows changed vs baseline Hungarian | b_mean (baseline) | H_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| T2 mice1 | 40.8194 | 0.2544 | **43.4652** | 0.2828 | 730 / 2748 (26.56%) | 1.0359 (0.8466) | 0.0165 |
| T2 mice2 | 23.4595 | 0.0717 | **25.9000** | 0.0943 | 940 / 2748 (34.21%) | 0.9117 (0.7434) | 0.1031 |
| **T2 mean** | **32.1395** | | **34.6826** | | | | |
| Baseline T2 | 31.5881 | | 34.3908 | | | | |

3-task comparison with unchanged Day-6 T1=99.4878, T3=20.4896:

| Model | T1 | T2 | T3 | **Mean3** | vs 51.4561 |
|---|---:|---:|---:|---:|---:|
| Day-6/7 baseline (KRR + calibrated CNN, α=2.5) | 99.4878 | 34.3908 | 20.4896 | **51.4561** | — |
| Day-8 adapted session-4 slot, α=2.5 | 99.4878 | **34.6826** | 20.4896 | **51.5534** | **+0.0973** |

Both mice improve in standalone and fused; the larger gain is mice2 fused
(+0.3913) plus mice1 fused (+0.1922). T2 standalone improves +0.5514
(mice1 +0.5301, mice2 +0.5726). Rows changed 26.6% / 34.2% relative to baseline.

Full T2 α grid for the selected store (T1/T3 unchanged at their own values):

| α | T2 mice1 | T2 mice2 | T2 mean | Mean3 |
|---:|---:|---:|---:|---:|
| 0 (KRR only) | 34.5649 | 23.9072 | 29.2361 | 44.8046 |
| 0.25 | 38.4553 | 26.3431 | 32.3992 | 47.9517 |
| 0.5 | 40.1383 | 26.4488 | 33.2935 | 49.8101 |
| 1.0 | 41.4200 | 26.7474 | 34.0837 | 50.6519 |
| 1.5 | 42.5442 | 26.0601 | 34.3021 | 51.2972 |
| 2.0 | 42.9801 | 26.3538 | 34.6669 | 51.5015 |
| **2.5** | **43.4652** | **25.9000** | **34.6826** | **51.5534** |
| 3.0 | 43.4769 | 25.5469 | 34.5119 | 51.4889 |
| 4.0 | 43.2865 | 25.2145 | 34.2505 | 51.3460 |

Best global α remains **2.5** (mean3 51.5534); on the original brief grid
(α≤2.0) α=2.0 gives 51.5015. Keeping α=2.5 is therefore both the stated main
check and the grid optimum.

### 5. Half-split sanity (cross-fitted calibration; disjoint rows)

Deterministic 2-fold split (seed 20261219): fit Day-6 `(a,b,H)` on one half of
the labelled proxy rows, score/decode the other half (rectangular
`zrow+Hungarian`), pool both folds; baseline and adapted use identical rows.

| Decoder block | Baseline half-split mice1 / mice2 | Adapted half-split mice1 / mice2 |
|---|---:|---:|
| Standalone T2 | 39.7972 / 22.4872 (mean 31.1422) | 40.0414 / 22.9925 (mean 31.5170, **+0.3747**) |
| Fused α=2.5 T2 | 42.1094 / 25.1351 (mean 33.6222) | 41.9915 / 25.6183 (mean 33.8049, **+0.1827**) |

The standalone improvement survives disjoint calibration rows in both mice
(+0.2442, +0.5053). Fused half-split is positive on average (+0.1827) but
split across mice: mice1 −0.1179, mice2 +0.4832, so the fused gain is modest
and partly one-cell-driven. Adaptation hyperparameters were selected on the
full labelled proxy, so half-split is a calibration sanity check, not a fully
nested unbiased estimate of adaptation gain.

### 6. Label-free uncalibrated-prior variant

`reports/t2_adapt_label_free_prior.json`, same setting (T=0.35, L2=30, round 2),
using `a=0, b=1, H=0, D=V_diag/n` (only label-free session-4 repeat covariance)
for both the starting posterior and round updates:

| Model | Standalone T2 | Fused T2 α=2.5 | Mean3 (unchanged T1/T3) |
|---|---:|---:|---:|
| Baseline | 31.5881 | 34.3908 | 51.4561 |
| Label-free-prior adapted | 32.0736 (mice1 40.9222, mice2 23.2250) | 34.5506 (mice1 43.3301, mice2 25.7711) | 51.5093 (+0.0532) |

So the adaptation works even without any label-derived calibration prior, though
the gain is smaller than with the brief's frozen Day-6 calibrated prior.

### 7. Day-5 MBR check on adapted T2 fused scores

T2-only Day-5 decoder check using the cached contour-proxy utility
(`T=0.05`, 500 Sinkhorn iterations, β=0; T2 utility is a contour proxy,
Spearman 0.7238 vs exact OCF):

| Decoder on adapted fused α=2.5 T2 | T2 mice1 | T2 mice2 | T2 mean |
|---|---:|---:|---:|
| Hungarian baseline | 43.4652 | 25.9000 | **34.6826** |
| Pure MBR | 44.4151 | 26.5073 | **35.4612** (+0.7786 T2) |
| Sinkhorn MAP | 44.4054 | 26.2297 | 35.3175 (+0.6349 T2) |

Pure MBR improves adapted T2 by +0.7786 (and is +0.0664 over the Day-6 baseline
T2 pure-MBR 35.3948, which had +1.004 over its own Hungarian). However Day-6
showed pure MBR hurts T1/T3 overall (Mbr on all tasks 51.4404 vs Hungarian
51.4561 on baseline), and T1/T3 are unchanged here; plain Hungarian on the
adapted matrix (**51.5534**) remains the best overall honest configuration.
Sinkhorn reached the 500-iteration cap (max row-sum error 0.0022 / 0.0020).

### 8. Exports and verification

- Best checkpoints (6 files: 2 mice × 3 seeds, 4-session state dicts with slot-4
  adapted) saved under
  `runs/t2_adapt/cnn_task2_{mouse}_seed{0,1,2}_s4adapt_t2_adapt_fused_best_T0.35_l230_r2.pt`
  (git-ignored). Reloading them and running real-image slot-3 TTA predictions
  reproduced the stored selected T2 calibrated score matrices to max abs diff
  `2.3e-5` (mice1) / `1.3e-5` (mice2), consistent with float32 checkpoint
  round-trip.
- Selected full six-cell calibrated score store exported to
  `runs/calibrated/scores/t2_adapt_fused_best_T0.35_l230_r2/` (T1/T3 copied
  unchanged from `full_eig_calibrated`, T2 adapted/recalibrated), compatible
  with existing `fuse_scores.py`/`run_mbr_cv.py` CLIs.
- Test suite: **83 tests pass** in 199.1 s (`reports/run_tests_day8.log`), 74
  prior tests + 9 new Day-8 tests in `tests/test_t2_adapt.py`.

## Verdict

- **Did T2 adaptation beat T2=34.3908 and overall 51.4561?** Yes, modestly on
  the T2 proxy: at the best proxied setting **T=0.35, L2=30, round 2,
  lr=1e-3** (20 epochs/round, 2 rounds, frozen backbone/shared readout), T2
  standalone **32.1395** (vs 31.5881, **+0.5514**), T2 fused α=2.5 **34.6826**
  (vs 34.3908, **+0.2918**; mice1 43.4652, mice2 25.9000), and overall mean3
  **51.5534** (vs 51.4561, **+0.0973**) with T1/T3 unchanged. Best global α
  remains 2.5; on the original α≤2 grid α=2.0 gives mean3 51.5015.
- The Day-8 gain is small and at/near proxy noise scale, with fused half-split
  positive on average (+0.1827 T2) but mice1 negative (−0.1179) and mice2
  positive (+0.4832); standalone half-split is positive in both mice (+0.3747
  T2 mean). Hyperparameters were selected on the labelled proxy cells, which
  makes these numbers optimistic as hidden-test estimates. Plain Hungarian
  remains best overall (MBR improves T2 alone to 35.4612 but not overall).
- Reference T=4 on `zrow`-normalized fused scores is nearly uniform; the
  informative posterior requires a smaller temperature (≈0.35–0.5). A fully
  label-free uncalibrated prior variant still improves (mean3 51.5093,
  +0.0532), supporting that the direction is not solely an artifact of the
  frozen Day-6 calibration parameters.
- **What remains:** global glyph-shift search {−6..6}², time-shift TTA of the
  5×42 ms counts, session-4 self-normalisation, per-trial gain term, and
  high-confidence hard pseudo-labels were not run (soft targets were stable);
  no exact 2748×2748 utility for MBR, and no nested cross-fitted selection of
  adaptation hyperparameters. No upload was performed.
