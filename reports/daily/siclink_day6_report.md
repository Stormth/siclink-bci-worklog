# SiClink Day-6 report — calibrated, error-aware Gaussian likelihood (pilot)

Date: 2026-12-19 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified and nothing was uploaded. Caches and
score stores live under `runs/` (git-ignored); result JSONs and logs live under
`reports/`. No CNN encoder was retrained: all predictions use the existing
90-epoch seed-0/1/2 checkpoints and 9-shift TTA.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Calibration math | `calibrated.py` | Single-trial noise covariance `S` from same-character training-repeat residuals; fixed eigenbasis `U` of `Σ_a = 0.7 S + 0.3 diag(S)` (`α=0.3`); projection `Uᵀ y`, `Uᵀ μ`; per-direction OLS slope `b`, intercept `a`, and model-error variance `H` fitted on labelled proxy pairs; diagonal Gaussian in the eigenbasis `y ~ N(a + b⊙μ_c, V/n + κH)`; BLAS quadratic likelihood; diagonal-original-basis control; uncalibrated controls (`a=0, b=1, H=0`). |
| Prediction / input cache | `calibrated.py`, `scripts/run_calibrated_cv.py` | Re-evaluates existing checkpoints only; caches per-seed TTA predictions `μ_c` under `runs/calibrated/preds/` and per-cell observed `y`, candidate `μ_c`, `U`, `V` diagonals under `runs/calibrated/inputs/` (git-ignored). Ensemble prediction `μ_c` is the mean over seeds 0,1,2 of the TTA z-space predictions. |
| Evaluation CLI | `scripts/run_calibrated_cv.py` | Baseline simple-Poisson reproduction gate from Day-4 score stores; global T3 `κ` grid; standalone variants (full-eigen calibrated, diagonal-original calibrated, optional uncalibrated controls); half-split calibration sanity; exports full-eigen calibrated score store for existing Day-4 fusion / Day-5 MBR CLIs. |
| Fusion / MBR reuse | existing `scripts/fuse_scores.py`, `scripts/run_mbr_cv.py` | Same global α grid `zrow(KRR) + α·zrow(calibrated CNN)` and Day-5 Sinkhorn/MBR decoder (T=0.05, 500 iters) on the new calibrated CNN store; no changes to those CLIs. |
| Tests | `tests/test_calibrated.py` | 9 new tests: covariance shape/symmetry/residual formula/no cross-picture mixing; fixed-basis eigen/whitening identity; projection and diagonal variance floors; slope/intercept/H recovery, H floor, validation; likelihood parity with direct quadratic, orientation, logdet row constant, finiteness; no-leak calibration (fit rows/true pairs only); half-split disjoint cover; cache-dependent T1 seed-ensemble+TTA baseline reproduction gate. |

### Model details and documented simplifications

- **Target space / y**: `z = per-session, per-unit-bin z-score of Anscombe(sqrt(count + 3/8))`, using the existing training-row `mean/std` from `cnn.fit_target_transform`. Observed response `y` is the mean over the repeated trials' z-transformed responses (T1: 4 repeats per session, `n=4`; T2: 4 session-4 repeats, `n=4`; T3: single held-out trial, `n=1`).
- **Prediction ensemble**: `μ_c` is the 3-seed ensemble mean of the existing TTA (9-shift) z-space predictions. For T1, the four per-session Gaussian log-likelihood matrices are summed (raw accumulation before any row-scoring), mirroring the existing T1 sum over sessions. For T2, `μ_c` is the existing averaged-session readout prediction in the averaged session z-space (training-session mean/std average, as in Day-3 `run_cnn_cv.py`). T3 has four independent per-session blocks decoded separately.
- **S and V**: `S` is always from training rows only (same-character repeat residuals: T1 non-heldout rows, T2 sessions 1–3 all rows, T3 the 3 training repeats per picture). For T2, `S` is the average of the three training-session repeat covariances in the averaged z-space. `V` (single-trial noise) is estimated from the test-block repeats for T1 (held-out rows, 4 repeats per session) and T2 (session-4 proxy repeats), and from training-repeat residuals for T3 (`V = S` in that session's z-space), following the brief/reference. `V` diagonals in the fixed `U` basis are floored at `1e-8 × max(diag)` for numerical safety.
- **Calibration b/a/H**: per direction, OLS regression of `ỹ` on `μ̃_true` (intercept + slope) over labelled proxy pairs: T1 340 held-out rows per session; T2 2748 session-4 proxy rows; T3 2748 validation rows per session. Unbiased residual variance `s2 = RSS / (n-2)` (or `n-1` without intercept); `H = max(s2 - V_diag/n, 0.05·V_diag/n, 1e-8)`; `D = V_diag/n + κ H`. The `0.05` relative floor is one global setting (documented choice; prevents zero-H over-confidence when the residual variance is at/below trial noise). `D` is floored at `1e-12 × max(D)`.
- **Likelihood / score**: candidate score `-0.5 Σ_d (ỹ_d - a_d - b_d μ̃_cd)² / D_d`; candidate-independent row terms (including the Gaussian log-determinant) do not affect row z-scoring or Hungarian and are dropped from the stored score matrices (optionally included for checks). Candidate scores are higher-is-better. Primary evaluation applies `zrow` + Hungarian + official OCF for all six cells exactly as Days 4–5.
- **Baseline controls**: (i) existing simple Poisson LL for CNN alone is taken from the Day-4 stored score stores, with a full six-cell reproduction gate (`reports/eval_cnn_seed_ens_tta_day6_gate.json`, log `reports/day6_logs/baseline_gate_seed_ens_tta.log`), matching Day-4 `reports/eval_cnn_seed_ens_tta.json` exactly (max abs diff 0.0; seed0+TTA Day-3 baseline also 43.8883 from `cv_cnn_tta.json`). (ii) diagonal Gaussian in the original basis uses the same calibration estimator but `V_diag = diag(V)` in the original z-space and no `U` rotation/whitening. (iii) full noise covariance / whitened calibrated model uses the fixed `Σ_a` eigenbasis above.
- **T3 κ grid**: one global κ for task 3 selected across both mouse cells from `{0, 0.25, 0.5, 1, 2}` (T1 κ=1.0, T2 κ=0.5 fixed), marked optimistic because selection uses the same proxy cells.
- **Half-split sanity**: deterministic 2-fold split (`seed=20261219`) of labelled proxy rows per cell/session; fit `b,a,H` on one half, score and decode (rectangular `zrow`+Hungarian) the other half, pool both folds; the simple-Poisson baseline is decoded on the exact same row halves for a fair comparison. Primary full-proxy calibration numbers remain optimistic because `b,a,H` (and T3 κ) are fitted/selected on the proxy labels.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python` and GPU 7
(`CUDA_VISIBLE_DEVICES=7`, `cuda:0`; other GPUs were occupied by other users).

```bash
# Baseline gate alone (reproduces Day-4 simple Poisson CNN seed-ensemble+TTA):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 $PY \
  -m siclink_lab.scripts.fuse_scores \
  --cnn-dir siclink_lab/runs/scores/cnn_seed0_tta1 \
            siclink_lab/runs/scores/cnn_seed1_tta1 \
            siclink_lab/runs/scores/cnn_seed2_tta1 \
  --out siclink_lab/reports/eval_cnn_seed_ens_tta_day6_gate.json \
  > siclink_lab/reports/day6_logs/baseline_gate_seed_ens_tta.log 2>&1

# Full Day-6 standalone pilot:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 PYTHONUNBUFFERED=1 $PY \
  -m siclink_lab.scripts.run_calibrated_cv --device cuda:0 \
  --include-uncalibrated \
  --out siclink_lab/reports/calibrated_cnn.json \
  > siclink_lab/reports/day6_logs/calibrated_cnn.log 2>&1

# Fusion with existing KRR score store (global alpha grid):
$PY -m siclink_lab.scripts.fuse_scores \
  --krr-dir siclink_lab/runs/scores/krr \
  --cnn-dir siclink_lab/runs/calibrated/scores/full_eig_calibrated \
  --alphas 0 0.1 0.25 0.5 0.75 1 1.5 2 \
  --out siclink_lab/reports/fusion_krr_calibrated_cnn.json \
  > siclink_lab/reports/day6_logs/fusion_krr_calibrated_cnn.log 2>&1

# Post-hoc extended alpha check (2.5/3/4; best extended alpha=2.5):
$PY -m siclink_lab.scripts.fuse_scores \
  --krr-dir siclink_lab/runs/scores/krr \
  --cnn-dir siclink_lab/runs/calibrated/scores/full_eig_calibrated \
  --alphas 2.5 3 4 \
  --out siclink_lab/reports/fusion_krr_calibrated_cnn_alpha_ext.json \
  > siclink_lab/reports/day6_logs/fusion_krr_calibrated_cnn_alpha_ext.log 2>&1

# Day-5 Sinkhorn/MBR at T=0.05, 500 iters for alpha=2.0 (requested grid
# best) and alpha=2.5 (extended-grid best):
for alpha_out in "2.0 alpha2" "2.5 alpha2p5"; do
  set -- $alpha_out; alpha=$1; tag=$2
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 $PY \
    -m siclink_lab.scripts.run_mbr_cv \
    --krr-dir siclink_lab/runs/scores/krr \
    --cnn-dir siclink_lab/runs/calibrated/scores/full_eig_calibrated \
    --alpha $alpha --device cuda:0 --batch-size 512 \
    --temperatures 0.05 --betas 0 --sinkhorn-iters 500 \
    --out siclink_lab/reports/mbr_krr_calibrated_cnn_${tag}_t005_iters500.json \
    > siclink_lab/reports/day6_logs/mbr_krr_calibrated_cnn_${tag}_t005_iters500.log 2>&1
done

# Tests:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/run_tests_day6.log 2>&1
```

## Results

### 1. Baseline reproduction gate

Full six-cell reproduction of the Day-4 simple-Poisson CNN seed-ensemble+TTA
baseline from stored raw score matrices with `zrow`+Hungarian+official OCF:
`reports/eval_cnn_seed_ens_tta_day6_gate.json` (66.3 s; log
`reports/day6_logs/baseline_gate_seed_ens_tta.log`). Every cell matches Day-4
`reports/eval_cnn_seed_ens_tta.json` exactly (`max_abs_diff = 0.0`):

| Cell | Gate OCF | Day-4 reference | Top-1 |
|---|---:|---:|---:|
| T1 mice1 | 97.4052 | 97.4052 | 0.9676 |
| T1 mice2 | 82.7371 | 82.7371 | 0.7882 |
| T2 mice1 | 35.2667 | 35.2667 | 0.1940 |
| T2 mice2 | 21.5070 | 21.5070 | 0.0549 |
| T3 mice1 | 19.2584 | 19.2584 | 0.0363 |
| T3 mice2 | 17.0852 | 17.0852 | 0.0192 |
| **Task means (T1/T2/T3)** | **90.0711 / 28.3869 / 18.1718** | same | |
| **3-task mean** | **45.5433** | 45.5433 | |

The full Day-6 calibration pilot run itself also re-checks this gate inside
`reports/calibrated_cnn.json` (`baseline_gate.passed = true`,
`max_abs_diff = 0.0`). Day-3 seed-0+TTA simple Poisson baseline from
`reports/cv_cnn_tta.json` is 86.7330 / 27.0384 / 17.8935 → **43.8883**.

### 2. Standalone CNN likelihood comparison (all six proxy cells)

Primary metric: `zrow` + Hungarian + official OCF (crisp predicted glyphs),
per-cell values then mouse mean per task, equal-weight 3-task mean. 3-seed
ensemble mean `μ_c` + 9-shift TTA; T3 κ=2.0 (grid below; T1 κ=1.0, T2 κ=0.5).

| Method | T1 mean | T2 mean | T3 mean | **3-task mean** | vs simple Poisson |
|---|---:|---:|---:|---:|---:|
| (i) Simple Poisson LL (seed ensemble+TTA, gate) | 90.0711 | 28.3869 | 18.1718 | **45.5433** | — |
| Gaussian diagonal original basis, uncalibrated control | 84.3343 | 28.0649 | 18.0267 | **43.4753** | −2.0680 |
| (ii) Gaussian diagonal original basis, calibrated | 89.2689 | 29.7157 | 18.2546 | **45.7464** | +0.2031 |
| Full noise covariance / whitened eigenbasis, uncalibrated control | 97.9415 | 31.1061 | 18.7128 | **49.2535** | +3.7102 |
| **(iii) Full noise covariance / whitened eigenbasis, calibrated** | **99.1749** | **31.5881** | **19.6321** | **50.1317** | **+4.5884** |

Per-cell official OCF (top-1 picture accuracy in parentheses for the primary
calibrated model):

| Cell | Simple Poisson | Diag orig uncal | Diag orig cal | Whitened uncal | **Whitened cal** | Whitened cal top-1 |
|---|---:|---:|---:|---:|---:|---:|
| T1 mice1 | 97.4052 | 96.9495 | 98.6548 | 100.0000 | **100.0000** | 1.0000 (340/340) |
| T1 mice2 | 82.7371 | 71.7191 | 79.8831 | 95.8830 | **98.3499** | 0.9735 |
| T2 mice1 | 35.2667 | 32.6348 | 35.3610 | 39.2075 | **40.2893** | 0.2456 |
| T2 mice2 | 21.5070 | 23.4950 | 24.0704 | 23.0047 | **22.8869** | 0.0655 |
| T3 mice1 | 19.2584 | 19.2051 | 19.3317 | 20.0260 | **21.2058** | 0.0521 |
| T3 mice2 | 17.0852 | 16.8483 | 17.1774 | 17.3997 | **18.0583** | 0.0253 |
| **Task means** | **90.0711 / 28.3869 / 18.1718** | 84.3343 / 28.0649 / 18.0267 | 89.2689 / 29.7157 / 18.2546 | 97.9415 / 31.1061 / 18.7128 | **99.1749 / 31.5881 / 19.6321** | |

Key observations:
- Moving from the diagonal-original-basis model to the full-noise-covariance
  eigenbasis is the largest gain (calibrated 45.7464 → 50.1317, +4.3853
  mean3), consistent with the disclosure's "largest early gain"; calibration
  adds a further +0.8782 mean3 over the uncalibrated eigenbasis model
  (49.2535 → 50.1317).
- The whitened calibrated CNN standalone (**50.1317**) beats the previous best
  overall honest proxy (KRR+CNN fused + MBR, 48.0210) on its own, and improves
  every task mean and five of six cells over simple Poisson; the exception is
  T2 mice2 where diagonal-original calibrated is better (24.0704 vs 22.8869).
  For T2 mice2, `V` in the training-session `S` eigenbasis has 97.2% of its
  squared norm off-diagonal (`V_eigen_offdiag_frac = 0.9721`), reflecting the
  new-day session-4 noise mismatch; a global full-eigenbasis choice still wins
  overall (T2 mice1 gains +5.02 over simple Poisson). This is an honest
  per-cell trade-off, not hidden.
- Fitted median slopes `b` are ~0.75–0.92 across cells/sessions (predictions
  are slightly overconfident in scale); `H` accounts for ~2.5–8% of predictive
  variance in T1/T2 and ~16–22% in single-trial T3. Full per-session parameter
  summaries are in `reports/calibrated_cnn.json` (`variants.*.params`).

### 3. Task-3 κ global grid (whitened calibrated CNN)

One global κ for both task-3 cells (optimistic selection on proxy OCF):

| κ | T3 mice1 | T3 mice2 | T3 mean |
|---:|---:|---:|---:|
| 0 | 20.7865 | 17.7810 | 19.2837 |
| 0.25 | 20.9671 | 17.7950 | 19.3810 |
| 0.5 (reference) | 21.0052 | 17.9705 | 19.4878 |
| 1.0 | 21.2113 | 18.0487 | 19.6300 |
| **2.0 (grid best)** | 21.2058 | 18.0583 | **19.6321** |

The initial grid selected κ=2.0 at the upper grid boundary, so a post-hoc
extended check at κ∈{3,4,6,8} was run (same T3 proxy cells with cached inputs):
T3 mean 19.6387 (3.0), 19.5951 (4.0), 19.4976 (6.0), 19.3760 (8.0). The
difference 2.0→3.0 is only +0.0066 T3 mean (+0.0022 mean3), so we kept the
pre-declared grid selection κ=2.0 and report the extended check as a
sensitivity note; the κ optimum is broad near 2–3.

### 4. Half-split calibration sanity (cross-fitted; disjoint calibration rows)

2-fold split of labelled proxy rows (`seed=20261219`): fit `b,a,H` on one half
of rows, score the other half, decode with rectangular `zrow`+Hungarian, pool
both folds. Baseline simple Poisson is decoded on the exact same row halves.
Absolute half-block OCF is lower than full-block OCF for both methods because
decoding a half-size rectangular block loses the global permutation constraint;
the paired delta is the fair sanity check.

| Cell | Calibrated half-split | Simple Poisson same rows | Δ |
|---|---:|---:|---:|
| T1 mice1 | 96.4519 | 92.5278 | +3.9241 |
| T1 mice2 | 84.2798 | 73.7826 | +10.4972 |
| T2 mice1 | 39.7972 | 35.4031 | +4.3941 |
| T2 mice2 | 22.4872 | 21.3118 | +1.1754 |
| T3 mice1 | 20.4593 | 19.6604 | +0.7989 |
| T3 mice2 | 17.5005 | 17.2265 | +0.2740 |
| **Task means** | **90.3658 / 31.1422 / 18.9799** | **83.1552 / 28.3575 / 18.4434** | **+7.2106 / +2.7848 / +0.5365** |
| **3-task mean** | **46.8293** | **43.3187** | **+3.5106** |

**Verdict of sanity check:** the gain survives disjoint-half calibration —
all six cells have positive Δ and mean3 improves by +3.5106 (versus +4.5884
for the optimistic full-proxy full-block comparison). The full-proxy primary
number 50.1317 is optimistic because `b,a,H` and T3 κ are fitted/selected on
the same proxy rows; the honest cross-fitted absolute estimate is 46.8293
(half-block decoding), and the gain over simple Poisson remains large.

### 5. Fusion with KRR (`zrow(KRR) + α·zrow(calibrated CNN)`) and Day-5 MBR

The full-eigenbasis calibrated score store
`runs/calibrated/scores/full_eig_calibrated/` (raw calibrated Gaussian
log-likelihood matrices, higher is better) was fused with the existing KRR
store using the existing `fuse_scores.py` CLI and the same global α grid
`{0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2}` (605.6 s; log
`reports/day6_logs/fusion_krr_calibrated_cnn.log`, JSON
`reports/fusion_krr_calibrated_cnn.json`). Decoding is `zrow(fused)` +
Hungarian + official OCF per block.

| α | T1 mean | T2 mean | T3 mean | **3-task mean** |
|---:|---:|---:|---:|---:|
| 0 (KRR alone) | 87.1994 | 29.2361 | 17.9783 | 44.8046 |
| 0.1 | 89.3983 | 30.7780 | 18.5790 | 46.2517 |
| 0.25 | 92.3571 | 32.4654 | 19.0987 | 47.9738 |
| 0.5 | 96.4335 | 33.4820 | 19.7032 | 49.8729 |
| 0.75 | 96.5845 | 33.7569 | 20.0096 | 50.1170 |
| 1.0 | 97.6836 | 34.0547 | 20.1883 | 50.6422 |
| 1.5 | 99.2926 | 34.4684 | 20.2970 | 51.3527 |
| **2.0 (best in brief grid)** | **99.4878** | **34.3906** | **20.3499** | **51.4094** |
| 2.5 (extended check) | 99.4878 | 34.3908 | 20.4896 | **51.4561** |
| 3.0 (extended check) | 99.4878 | 34.1418 | 20.4669 | 51.3655 |
| 4.0 (extended check) | 99.3705 | 33.7566 | 20.4171 | 51.1814 |

The best global α on the requested grid is **α=2.0** (at the grid boundary);
a post-hoc extended check α∈{2.5,3,4} (`reports/fusion_krr_calibrated_cnn_alpha_ext.json`,
170.0 s; log `reports/day6_logs/fusion_krr_calibrated_cnn_alpha_ext.log`) found
the slightly higher **α=2.5, mean3=51.4561**. We report both: the same-grid
result is 51.4094; the extended-grid best is 51.4561. Exploratory per-cell
oracle α on the requested grid is 51.5995 (not a fair single setting). For
reference, the Day-4 old-CNN fusion at α=1 was 47.5484, so the calibrated
likelihood raises fused Hungarian proxy by +3.09 at the same α=1.0 and +3.91
at the best extended α.

Per-cell OCF for the best same-grid setting α=2.0 (and extended α=2.5):

| Cell | KRR alone (α=0) | Fused α=2.0 | Fused α=2.5 |
|---|---:|---:|---:|
| T1 mice1 | 96.9138 | 100.0000 | 100.0000 |
| T1 mice2 | 77.4849 | 98.9756 | 98.9756 |
| T2 mice1 | 34.5649 | 42.9450 | 43.2730 |
| T2 mice2 | 23.9072 | 25.8361 | 25.5087 |
| T3 mice1 | 19.3468 | 22.3238 | 22.4421 |
| T3 mice2 | 16.6099 | 18.3760 | 18.5372 |
| **Task means** | **87.1994 / 29.2361 / 17.9783** | **99.4878 / 34.3906 / 20.3499** | **99.4878 / 34.3908 / 20.4896** |
| **3-task mean** | **44.8046** | **51.4094** | **51.4561** |

**Day-5 Sinkhorn/MBR at its best setting (T=0.05, 500 Sinkhorn iterations,
pure MBR; utilities cached from Day 5 — exact T1, contour proxy T2/T3):**

| Setting | T1 | T2 | T3 | **3-task mean** | vs fused Hungarian |
|---|---:|---:|---:|---:|---:|
| α=2.0 fused baseline `zrow`+Hungarian | 99.4878 | 34.3906 | 20.3499 | **51.4094** | — |
| α=2.0 Sinkhorn MAP | 98.1777 | 35.2936 | 20.5945 | 51.3553 | −0.0541 |
| α=2.0 Sinkhorn+Hungarian | 99.4878 | 34.3906 | 20.3499 | 51.4094 | 0.0000 |
| α=2.0 pure MBR | 97.9435 | 35.5345 | 20.7102 | 51.3961 | −0.0133 |
| α=2.5 fused baseline `zrow`+Hungarian | 99.4878 | 34.3908 | 20.4896 | **51.4561** | — |
| α=2.5 Sinkhorn MAP | 98.6491 | 35.1107 | 20.5091 | 51.4230 | −0.0331 |
| α=2.5 Sinkhorn+Hungarian | 99.4878 | 34.3908 | 20.4896 | 51.4561 | 0.0000 |
| α=2.5 pure MBR | 98.2845 | 35.3948 | 20.6419 | 51.4404 | −0.0157 |

Logs/JSONs: `reports/mbr_krr_calibrated_cnn_alpha2_t005_iters500.json`
(76.0 s) and `reports/mbr_krr_calibrated_cnn_alpha2p5_t005_iters500.json`
(75.8 s); logs under `reports/day6_logs/`. Sinkhorn max row-sum error was
0.0046 at the 500-iteration cap (same caveat as Day 5). Unlike Day 5 on the
old fused matrix, pure MBR here **slightly hurts** the new fused matrix overall
(−0.013 to −0.016 mean3): it improves T2 (+1.00 to +1.14 task mean) and T3
(+0.15 to +0.36), but hurts near-ceiling T1 (−1.20 to −1.54) where calibrated
CNN already gets 100.0000 / 98.9756. Sinkhorn+Hungarian is exactly unchanged.

### 6. Verdict vs 48.0210

- **Calibrated CNN standalone:** full-eigenbasis whitened calibrated CNN
  **50.1317** (T1 99.1749 / T2 31.5881 / T3 19.6321), +4.5884 over the
  reproduced Day-4 simple-Poisson CNN seed-ensemble+TTA (45.5433); diagonal
  original basis calibrated is 45.7464 and uncalibrated controls are 49.2535
  (whitened) / 43.4753 (diagonal).
- **Half-split calibration sanity:** disjoint-half `b,a,H` fit still gives
  **+3.5106 mean3** over simple Poisson on identical row halves (46.8293 vs
  43.3187), positive in all six cells, so the gain is not an artifact of
  fitting calibration on the evaluation rows.
- **Fused + decoder:** fused KRR + calibrated CNN reaches **51.4094** on the
  requested global α grid (α=2.0) and **51.4561** with extended α=2.5, both
  before/with Day-5 MBR at T=0.05/500 iterations (pure MBR gives 51.3961 /
  51.4404; plain `zrow`+Hungarian remains best). This **beats the previous
  honest proxy 48.0210 by +3.39 to +3.44 absolute** (51.46 vs 48.02).
- **Honesty caveat:** these are proxy numbers where `b,a,H` (and T3 κ / α
  selection) use the labelled proxy cells; 50.1317 / 51.4561 are therefore
  optimistic as hidden-test estimates. The cross-fitted half-split sanity
  confirms a large real gain over simple Poisson, but we cannot estimate the
  hidden-test calibration-shift effect from these proxy splits. No upload was
  performed.

## Limitations and honesty notes

- The labelled proxy is used for calibration: `b,a,H` (and T3 κ via its global
  grid) are fitted on the same proxy cells evaluated in the primary standalone
  table. This is calibration/hyperparameter fitting on the proxy, not encoder
  training, but it is optimistic as a final test-set estimate. The cross-fitted
  half-split table is the honest check of whether the gain survives when the
  calibration rows and evaluation rows are disjoint; it decodes half-blocks
  (rectangular Hungarian) so its absolute OCF is not directly comparable to the
  full-block numbers, but its delta versus the simple-Poisson baseline on the
  exact same row halves is fair.
- `V` for T1/T2 is label-free but estimated from the test/held-session repeats
  as allowed by the reference; for T3 `V` is the training-repeat `S`. The
  encoder checkpoints and target transforms never saw held-out validation or
  held-out character labels. `S`/basis never uses test/held-out rows.
- The disclosure's full noise covariance is represented by the fixed eigenbasis
  of `Σ_a = 0.7 S + 0.3 diag(S)` with a per-direction diagonal Gaussian in that
  basis (the reference's fixed-eigenbasis model); off-diagonal `V` terms in
  that basis are not retained (their energy fraction is reported in the JSON
  diagnostics). T2 uses the existing averaged-session z-space simplification.
- Only one relative H-floor setting (`0.05`) and intercept-on setting were
  evaluated; no per-cell hyperparameter tuning beyond the single global T3 κ
  grid and global fusion α selection. T3 κ selection and fusion α selection are
  optimistic proxy selections; exact hidden test-set performance is unknown.
- T1/T2/T3 proxy splits, candidates, metrics (official OCF) and averaging
  (per-task mouse mean then equal-weight 3-task mean) are unchanged from Days
  1–5. No upload was performed.
