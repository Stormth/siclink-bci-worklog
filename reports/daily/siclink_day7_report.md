# SiClink Day-7 report — empirical-Bayes templates for T2/T3 (calibrated likelihood)

Date: 2026-12-20 (node03; started 2026-12-19). Work is in
`/work/2026/guotianhang/siclink/siclink_lab`; `data/` and `baseline/` were not
modified and nothing was uploaded. Caches and score stores live under `runs/`
(git-ignored); result JSONs and logs live under `reports/`. No CNN or KRR model
was retrained: all predictions reuse the existing Day-6 prediction/input
caches and the existing Day-4 KRR score store.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Empirical-Bayes templates | `empirical_bayes.py` | Training-only T2/T3 templates in the Day-6 target z-space; scalar blend `μ_eb = (1−λ)μ_enc + λ m_c`; T3 `same` / `cross` / `both_avg` template modes; calibration re-fit on `μ_eb` (or original Day-6 calibration control); half-split row maps. |
| Evaluation CLI | `scripts/run_eb_templates_cv.py` | Loads cached Day-6 predictions/inputs, attaches templates, reproduces Day-6 standalone gate, evaluates T2/T3 standalone λ/mode grids, no-refit control, KRR fusion at α=2.5 and full α grid, cross-fitted half-split λ/calibration sanity, and exports the selected best score store. |
| Tests | `tests/test_empirical_bayes.py` | 6 new tests: shrink λ=0 identity / λ=1 template-only / validation; T2/T3 template shape, formula, no-leak (validation rows and labels perturbed without changing templates), train/val overlap rejection; EB→likelihood shape/finite, λ=0 exact Day-6 identity, λ=1 template equivalence; half-split calibration fit not using eval truth; cached λ=0 reproduction of Day-6 calibrated T2 scores (`max_abs_diff ≤ 1e-9`). |

### Template definitions and no-leak checks

- **Target space**: same as Day 6 — per-session, per-unit-bin z-score of
  Anscombe `sqrt(count + 3/8)` using training-row `mean/std` from
  `cnn.fit_target_transform` (for T2, the averaged-session `mean_avg/std_avg`
  used by the T2 proxy target).
- **T2 template** (`avg_train`): sessions 1–3, all training rows (4 repeats
  per picture per session), transformed in the averaged-session z-space,
  averaged per picture over repeats and then across the 3 sessions. Session-4
  proxy validation rows and labels are never read (builder checks declared
  training sessions and validation session metadata; unit test perturbs
  session-4 counts and labels to confirm identical templates). Shape
  `(2748, d)` with `d=670` (`mice1`) / `390` (`mice2`).
- **T3 templates**: only `train_rows_*` from `t3_proxy.npz` (3 training
  repeats per picture per session); builder explicitly checks
  `train_rows ∩ val_rows = ∅` and rejects overlap. `same` = per-session
  per-picture training-repeat mean in that session's z-space; `cross` = mean
  across sessions 1–4 of the per-session training-repeat means (each in its own
  session z-space); `both_avg` = `0.5·same + 0.5·cross`. Unit test perturbs all
  validation-row counts/labels and confirms identical templates.
- **T1**: held-out unseen characters, no templates; λ fixed at 0 and T1 is
  identical to Day 6.
- **Shrinkage**: one global λ per task (same across both mice), requested grid
  `{0, 0.1, 0.25, 0.5, 0.75, 1.0}`. T3 also compares template modes `same`,
  `cross`, `both_avg` under one global mode across both mice. Selection is on
  the labelled proxy task mean (optimistic; see half-split sanity).
- **Calibration**: primary results re-fit Day-6 `a, b, H` on the proxy pairs
  after replacing `μ_enc` with `μ_eb`; Day-6 chosen `κ` kept fixed
  (`T1=1.0, T2=0.5, T3=2.0`). Original-calibration control is reported below.
- **Decoder**: `zrow + Hungarian + official OCF` exactly as Days 4–6; fusion is
  `zrow(KRR) + α·zrow(calibrated CNN)` with the existing KRR store.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python` and GPU 7
(`CUDA_VISIBLE_DEVICES=7`, `cuda:0`; other GPUs were occupied by other users).

```bash
# Full Day-7 evaluation (standalone grids, no-refit control, fusion, alpha grid,
# half-split sanity, best score-store export; 1963.0 s total):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 PYTHONUNBUFFERED=1 \
  $PY -m siclink_lab.scripts.run_eb_templates_cv --device cuda:0 \
  --out siclink_lab/reports/eb_templates_cnn.json \
  > siclink_lab/reports/day7_logs/eb_templates_cnn.log 2>&1

# Extended small-lambda check + meaningful no-refit calibration control at λ>0:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 PYTHONUNBUFFERED=1 \
  $PY -m siclink_lab.scripts.run_eb_templates_cv --device cuda:0 \
  --lambdas 0.02 0.05 0.1 --t3-modes same cross \
  --skip-baseline-gate --skip-fusion --skip-halfsplit --no-save-best-scores \
  --out siclink_lab/reports/eb_templates_ext_check.json \
  > siclink_lab/reports/day7_logs/eb_templates_ext_check.log 2>&1

# Tests:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/run_tests_day7.log 2>&1
```

## Results

### 1. Baseline reproduction gate (Day-6 calibrated standalone)

With λ=0 the EB pipeline reproduces Day-6 `full_eig_calibrated` exactly
(`reports/eb_templates_cnn.json`, `baseline_gate.passed = true`,
`max_abs_diff = 0.0`, 38.0 s; log `reports/day7_logs/eb_templates_cnn.log`):

| Cell | EB λ=0 OCF | Day-6 reference |
|---|---:|---:|
| T1 mice1 / mice2 | 100.0000 / 98.3499 | same |
| T2 mice1 / mice2 | 40.2893 / 22.8869 | same |
| T3 mice1 / mice2 | 21.2058 / 18.0583 | same |
| **Task means (T1/T2/T3)** | **99.1749 / 31.5881 / 19.6321** | same |
| **3-task mean** | **50.1317** | 50.1317 |

### 2. Standalone T2 λ grid (official OCF, zrow + Hungarian)

T2 template mode `avg_train`; calibration re-fitted on `μ_eb`.

| λ | T2 mice1 | T2 mice2 | **T2 mean** | top-1 (m1/m2) | vs λ=0 |
|---:|---:|---:|---:|---:|---:|
| 0 | 40.2893 | 22.8869 | **31.5881** | 0.2456 / 0.0655 | — |
| 0.1 | 40.2846 | 22.8563 | 31.5704 | 0.2475 / 0.0666 | −0.0177 |
| 0.25 | 36.3845 | 21.3865 | 28.8855 | 0.2067 / 0.0560 | −2.7026 |
| 0.5 | 30.8854 | 19.2607 | 25.0731 | 0.1539 / 0.0386 | −6.5150 |
| 0.75 | 26.8795 | 18.0934 | 22.4864 | 0.1172 / 0.0313 | −9.1017 |
| 1.0 | 24.5661 | 16.7349 | 20.6505 | 0.0964 / 0.0218 | −10.9376 |

Best global λ=0. Every positive requested λ worsens T2; λ=1 is template-only
and far below the calibrated CNN (31.5881).

### 3. Standalone T3 template-mode × λ grid (official OCF, zrow + Hungarian)

| Mode | λ | T3 mice1 | T3 mice2 | **T3 mean** | vs λ=0 |
|---|---:|---:|---:|---:|---:|
| same | 0 | 21.2058 | 18.0583 | **19.6321** | — |
| same | 0.1 | 19.9198 | 16.8771 | 18.3984 | −1.2337 |
| same | 0.25 | 17.8930 | 15.5525 | 16.7228 | −2.9093 |
| same | 0.5 | 16.5357 | 14.7425 | 15.6391 | −3.9930 |
| same | 0.75 | 15.5707 | 14.1691 | 14.8699 | −4.7622 |
| same | 1.0 | 14.9277 | 13.7951 | 14.3614 | −5.2707 |
| cross | 0.1 | 20.7066 | 17.7009 | **19.2038** | −0.4283 |
| cross | 0.25 | 19.5621 | 16.8226 | 18.1923 | −1.4398 |
| cross | 0.5 | 17.8612 | 15.7188 | 16.7900 | −2.8421 |
| cross | 0.75 | 16.6763 | 15.2323 | 15.9543 | −3.6778 |
| cross | 1.0 | 15.7593 | 14.6744 | 15.2169 | −4.4152 |
| both_avg | 0.1 | 20.6571 | 17.4984 | 19.0778 | −0.5543 |
| both_avg | 0.25 | 18.9847 | 16.2213 | 17.6030 | −2.0291 |
| both_avg | 0.5 | 17.5368 | 15.3207 | 16.4288 | −3.2033 |
| both_avg | 0.75 | 16.4302 | 14.7744 | 15.6023 | −4.0298 |
| both_avg | 1.0 | 15.6742 | 14.3679 | 15.0211 | −4.6110 |

λ=0 is identical across all three modes (same predictions; top-1
0.0521 / 0.0253). Best global (mode, λ) is λ=0; among positive λ the least bad
is `cross` λ=0.1 at 19.2038 (still −0.4283 below λ=0); `cross` is slightly
better than `same`/`both_avg` at every positive λ but cannot recover the
encoder baseline at the requested grid. The extended small-λ check below
confirms the optimum is near zero.

### 4. No-refit calibration control (original Day-6 a/b/H)

The main run selected λ=0 for both tasks, so its no-refit control is trivially
identical to the refit pipeline (`reports/eb_templates_cnn.json`,
`no_refit_calibration_control`, 15.2 s). The extended check
(`reports/eb_templates_ext_check.json`, small positive λ) reports the
non-trivial comparison at λ>0 — results in §7 below. Refitting `a, b, H` on
`μ_eb` is used for all primary numbers above.

### 5. Fusion with KRR at main check α=2.5 (official OCF)

`S = zrow(KRR) + 2.5·zrow(EB calibrated CNN)`; per-task means for the varying
task with the other task held at its own baseline:

| T2 setting | T2 mice1 | T2 mice2 | **T2 mean** | vs λ=0 |
|---|---:|---:|---:|---:|
| λ=0 | 43.2730 | 25.5087 | **34.3908** | — |
| λ=0.1 | 43.2145 | 25.3076 | 34.2610 | −0.1298 |
| λ=0.25 | 39.7458 | 23.9531 | 31.8494 | −2.5414 |
| λ=0.5 | 34.7017 | 21.5343 | 28.1180 | −6.2728 |
| λ=0.75 | 30.9750 | 19.9030 | 25.4390 | −8.9518 |
| λ=1.0 | 28.7048 | 19.0451 | 23.8750 | −10.5158 |

| T3 setting | T3 mice1 | T3 mice2 | **T3 mean** | vs λ=0 |
|---|---:|---:|---:|---:|
| λ=0 (any mode) | 22.4421 | 18.5372 | **20.4896** | — |
| same λ=0.1 | 21.1165 | 17.5711 | 19.3438 | −1.1458 |
| same λ=0.25 | 19.2839 | 16.4118 | 17.8479 | −2.6417 |
| same λ=0.5 | 17.8689 | 15.5053 | 16.6871 | −3.8025 |
| same λ=0.75 | 17.0666 | 15.1281 | 16.0973 | −4.3923 |
| same λ=1.0 | 16.5571 | 14.7667 | 15.6619 | −4.8277 |
| cross λ=0.1 | 22.0377 | 18.2982 | 20.1679 | −0.3217 |
| cross λ=0.25 | 20.6805 | 17.4910 | 19.0858 | −1.4038 |
| cross λ=0.5 | 19.4596 | 16.5637 | 18.0117 | −2.4779 |
| cross λ=0.75 | 18.3689 | 15.9388 | 17.1539 | −3.3357 |
| cross λ=1.0 | 17.7723 | 15.5744 | 16.6733 | −3.8163 |
| both_avg λ=0.1 | 21.7798 | 18.0313 | 19.9056 | −0.5840 |
| both_avg λ=0.25 | 20.1706 | 16.9868 | 18.5787 | −1.9109 |
| both_avg λ=0.5 | 18.7642 | 15.9697 | 17.3670 | −3.1226 |
| both_avg λ=0.75 | 18.0077 | 15.5592 | 16.7835 | −3.7061 |
| both_avg λ=1.0 | 17.3383 | 15.2976 | 16.3180 | −4.1716 |

Again λ=0 wins in both T2 and T3 fusion; the best positive request-grid
combined setting (T2 λ=0.1, T3 cross λ=0.1) gives T1 99.4878 / T2 34.2610 /
T3 20.1679 → mean3 ≈ **51.3056**, below 51.4561.

### 6. Full global α grid at the selected setting (λ=0, Hungarian)

The selected setting is λ_T2=0, λ_T3=0, i.e. the Day-6 calibrated CNN store;
its full α grid reproduces Day-6 exactly (including T1/task means):

| α | T1 mean | T2 mean | T3 mean | **3-task mean** |
|---:|---:|---:|---:|---:|
| 0 (KRR alone) | 87.1994 | 29.2361 | 17.9783 | 44.8046 |
| 0.1 | 89.3983 | 30.7780 | 18.5790 | 46.2517 |
| 0.25 | 92.3571 | 32.4654 | 19.0987 | 47.9738 |
| 0.5 | 96.4335 | 33.4820 | 19.7032 | 49.8729 |
| 0.75 | 96.5845 | 33.7569 | 20.0096 | 50.1170 |
| 1.0 | 97.6836 | 34.0547 | 20.1883 | 50.6422 |
| 1.5 | 99.2926 | 34.4684 | 20.2970 | 51.3527 |
| 2.0 | 99.4878 | 34.3906 | 20.3499 | 51.4094 |
| **2.5 (main check)** | **99.4878** | **34.3908** | **20.4896** | **51.4561** |

Per-cell OCF at α=2.5: T1 mice1/mice2 100.0000 / 98.9756; T2 43.2730 /
25.5087; T3 22.4421 / 18.5372 (top-1 1.0000 / 0.9882, 0.2813 / 0.0884,
0.0630 / 0.0286). Best α on this grid remains 2.5 with mean3 51.4561; plain
Hungarian remains the decoder (no improvement → no MBR rerun; Day-6 already
showed pure MBR slightly hurts this fused matrix: 51.4404 at α=2.5).

### 7. Extended small-λ check and non-trivial no-refit control

Because the requested λ grid starts at 0.1 and the eigenbasis two-predictor
regression suggested a much smaller optimum (λ≈0.02–0.05), a post-hoc
extended standalone check at λ ∈ {0.02, 0.05, 0.1} was run
(`reports/eb_templates_ext_check.json`, 172.2 s; log
`reports/day7_logs/eb_templates_ext_check.log`):

| Task / mode | λ | Cell 1 | Cell 2 | Task mean | vs λ=0 |
|---|---:|---:|---:|---:|---:|
| T2 avg_train | 0.02 | 40.3226 | 23.2505 | 31.7865 | +0.1984 |
| T2 avg_train | **0.05** | 40.6249 | 23.5211 | **32.0730** | **+0.4849** |
| T2 avg_train | 0.1 | 40.2846 | 22.8563 | 31.5704 | −0.0177 |
| T3 cross | 0.02 | 21.3151 | 17.9436 | 19.6294 | −0.0027 |
| T3 cross | 0.05 | 21.1701 | 17.8289 | 19.4995 | −0.1326 |
| T3 same | 0.02 | 21.2955 | 17.7964 | 19.5459 | −0.0862 |
| T3 same | 0.05 | 20.7497 | 17.4926 | 19.1211 | −0.5110 |

So a small **T2** λ=0.05 gives a modest standalone T2 gain **+0.4849**
(32.0730 vs 31.5881; +0.16 mean3 standalone), while T3 stays best at λ=0
(best positive λ=0.02 cross is −0.0027, essentially tied/noise). The T3
optimum at λ=0 suggests the cross/same templates add no useful independent
signal beyond the calibrated CNN on this proxy. The extended fusion check for
T2 λ=0.05 is reported in §7b below.

**Non-trivial original-calibration (no-refit) control at λ>0**: at the
extended-check selected settings, original Day-6 calibration vs re-fitted
calibration gave:

| Task / setting | No-refit (original a,b,H) | Re-fit on μ_eb | Δ refit − no-refit |
|---|---:|---:|---:|
| T2 avg_train λ=0.05 | 32.0579 (40.6546 / 23.4612) | 32.0730 | +0.0151 |
| T3 cross λ=0.02 | 19.6683 (21.4062 / 17.9305) | 19.6294 | −0.0389 |

Differences are small (~0.01–0.04 task OCF, at/near the noise level of single
proxy evaluations); re-fitting is the principled choice for changed residuals
and is used for all primary numbers. No-refit T3 cross λ=0.02 is slightly
above λ=0 (19.6683 vs 19.6321, +0.0362) but still negligible and does not
change any conclusion.

### 7b. Extended small-λ fusion check at α=2.5

Because standalone T2 λ=0.05 gained, the extended small-λ settings were also
evaluated fused with KRR at main α=2.5 (official OCF;
`reports/eb_templates_ext_fusion_check.json`, 192.9 s; log
`reports/day7_logs/eb_templates_ext_fusion_check.log`):

| Task setting | Cell 1 | Cell 2 | Task mean | vs λ=0 |
|---|---:|---:|---:|---:|
| T2 λ=0 | 43.2730 | 25.5087 | 34.3908 | — |
| T2 λ=0.02 | 43.1612 | 25.7955 | **34.4783** | **+0.0875** |
| T2 λ=0.05 | 42.9887 | 25.5342 | 34.2615 | −0.1294 |
| T2 λ=0.1 | 43.2145 | 25.3076 | 34.2610 | −0.1298 |
| T3 λ=0 | 22.4421 | 18.5372 | 20.4896 | — |
| T3 cross λ=0.02 | 22.3971 | 18.3472 | 20.3722 | −0.1175 |
| T3 cross λ=0.05 | 22.4296 | 18.2860 | 20.3578 | −0.1319 |
| T3 cross λ=0.1 | 22.0377 | 18.2982 | 20.1679 | −0.3217 |
| T3 same λ=0.02 | 22.2563 | 18.5107 | 20.3835 | −0.1061 |
| T3 same λ=0.05 | 21.9774 | 18.1125 | 20.0450 | −0.4447 |
| T3 same λ=0.1 | 21.1165 | 17.5711 | 19.3438 | −1.1458 |

So the standalone T2 λ=0.05 gain does **not** translate to fusion; however a
much smaller **T2 λ=0.02** fusion improves T2 mean by +0.0875 (mice2 +0.2868,
mice1 −0.1118) and, with T1 (99.4878) and T3 λ=0 (20.4896), gives mean3
**(99.4878 + 34.4783 + 20.4896)/3 = 51.4852**, i.e. **+0.0291 above 51.4561**
at α=2.5. This is a tiny, post-hoc, single-setting, one-cell-driven gain
outside the requested λ grid and not cross-fitted; it is at the noise level
of a single proxy evaluation (compare fold-half selection fluctuations). T3
small λ is negative even at 0.02. Extended full six-cell α check and MBR test
are in §7c.

### 7c. Full six-cell check and MBR for the post-hoc extended T2 λ=0.02 setting

The post-hoc extended setting (T2 `avg_train` λ=0.02, T3 λ=0, re-fitted
calibration, all else as Day 6) was exported to
`runs/calibrated/scores/eb_t2_l0.02_avg_train_t3_l0_same/` and evaluated on all
six cells (`reports/eb_templates_ext_store_grid.json`, 137.7 s; log
`reports/day7_logs/eb_templates_ext_store_grid.log`, from a one-off script
using the Day-7 module/CLI helpers):

| α | T1 mean | T2 mean | T3 mean | **3-task mean** | vs λ=0 at same α |
|---:|---:|---:|---:|---:|---:|
| 2.0 | 99.4878 | 34.3958 | 20.3499 | 51.4112 | +0.0018 (51.4094) |
| **2.5** | **99.4878** | **34.4783** | **20.4896** | **51.4853** | **+0.0291 (51.4561)** |
| 3.0 | 99.4878 | 34.2052 | 20.4669 | 51.3866 | +0.0211 (51.3655) |

Per-cell OCF at α=2.5: T1 100.0000 / 98.9756; T2 43.1612 / 25.7955 (top-1
0.2787 / 0.0924); T3 22.4421 / 18.5372 (top-1 0.0630 / 0.0286). The gain is
tiny (+0.0291 mean3), mostly T2 mice2 (+0.2868 cell OCF vs λ=0 while T2 mice1
is −0.1118), and only α ∈ {2, 2.5, 3} were checked for this post-hoc setting.

Because this extended setting numerically improved over 51.4561, the Day-5
Sinkhorn/MBR decoder was re-tested at the Day-6 best setting (T=0.05, β=0,
500 Sinkhorn iterations; official OCF; `reports/mbr_krr_eb_t2l002_t005_iters500.json`,
78.6 s; log `reports/day7_logs/mbr_krr_eb_t2l002_t005_iters500.log`):

| Decoder (α=2.5) | T1 mean | T2 mean | T3 mean | **3-task mean** | vs Hungarian |
|---|---:|---:|---:|---:|---:|
| Baseline `zrow`+Hungarian | 99.4878 | 34.4783 | 20.4896 | **51.4853** | — |
| Sinkhorn MAP | 98.6491 | 35.5035 | 20.5091 | **51.5539** | **+0.0686** |
| Sinkhorn+Hungarian | 99.4878 | 34.4783 | 20.4896 | 51.4853 | 0.0000 |
| Pure MBR | 98.2845 | 35.6165 | 20.6419 | 51.5143 | +0.0291 |
| MBR blend (β=0) | 99.4878 | 34.4783 | 20.4896 | 51.4853 | 0.0000 |

Sinkhorn MAP per-cell: T1 100.0000 / 97.2983; T2 44.4674 / 26.5396; T3
22.5914 / 18.4268. Sinkhorn reached the 500-iteration cap with max row-sum
error 0.00485 (same caveat as Day 6). **So on the post-hoc extended λ=0.02
setting, MBR/Sinkhorn MAP helps again** (+0.0686 over Hungarian) and Sinkhorn
MAP reaches **51.5539**, +0.0978 above the previous best 51.4561. Caveat:
this contains a post-hoc, single-cell-driven EB λ=0.02 outside the requested
grid, raw Hungarian gain only +0.0291, and the Sinkhorn MAP gain is evaluated
at one pre-selected (T=0.05) setting; all numbers are proxy-optimistic and the
EB component is not cross-fitted at λ=0.02.

### 8. Half-split sanity (cross-fitted λ and calibration; disjoint rows)

Deterministic 2-fold split (`seed=20261219`) of labelled proxy rows per
cell/session. Per fold: select one global λ per task using **fit-half only**
official-OCF task mean (calibration fit on fit half; rectangular
`zrow+Hungarian`), then score/decode the disjoint eval half with calibration
fit on fit half only. T1 λ=0. T2/T3 template modes fixed to the mode selected
on full proxy (`avg_train` for T2, `same` for T3); note mode selection itself
is not cross-fitted (here λ=0 won full proxy anyway).

Selection on fit halves:

| Fold | T2 fit-half grid (λ=0 / 0.1 / 0.25 / 0.5 / 0.75 / 1.0) | T2 selected | T3 fit-half grid (same λ order) | T3 selected |
|---:|---|---:|---|---:|
| 0 | 32.3767 / **32.4497** / 29.8353 / 25.9457 / 23.2242 / 21.2924 | 0.1 | **19.9253** / 18.7591 / 17.0504 / 15.5910 / 14.9576 / 14.4910 | 0 |
| 1 | 31.8895 / **32.0936** / 28.8364 / 25.3669 / 22.5832 / 20.9325 | 0.1 | **20.0760** / 18.7043 / 17.2997 / 15.9574 / 15.3557 / 14.7961 | 0 |

Eval-half pooled results (both folds combined; half-block rectangular decode,
same-row λ=0 calibrated baseline and same-row simple-Poisson baseline):

| Cell | EB-selected half-split | Calibrated λ=0 same rows | Δ vs cal λ=0 | Simple-Poisson same rows | Δ vs simple Poisson |
|---|---:|---:|---:|---:|---:|
| T1 mice1 | 96.4519 | 96.4519 | 0.0000 | 92.5278 | +3.9241 |
| T1 mice2 | 84.2798 | 84.2798 | 0.0000 | 73.7826 | +10.4972 |
| T2 mice1 | 39.3401 | 39.7972 | −0.4571 | 35.4031 | +3.9370 |
| T2 mice2 | 22.9918 | 22.4872 | +0.5045 | 21.3118 | +1.6800 |
| T3 mice1 | 20.4593 | 20.4593 | 0.0000 | 19.6604 | +0.7989 |
| T3 mice2 | 17.5005 | 17.5005 | 0.0000 | 17.2265 | +0.2740 |
| **Task means** | **90.3658 / 31.1659 / 18.9799** | **90.3658 / 31.1422 / 18.9799** | **0 / +0.0237 / 0** | **83.1552 / 28.3575 / 18.4434** | **+7.2106 / +2.8085 / +0.5365** |
| **3-task mean** | **46.8372** | **46.8293** | **+0.0079** | **43.3187** | **+3.5185** |

Interpretation: the half-split sanity reproduces Day-6 calibrated and simple
Poisson half-split baselines exactly. Fit-half selection chose λ=0.1 for T2
in both folds (noisy fit-half gain ≈ +0.07–0.20 T2) but the eval-half effect
is inconsistent (fold 0 T2 −0.0044, fold 1 T2 +0.0518) and nets only +0.0237
T2 / +0.0079 mean3 — negligible and contradicted by the full-proxy T2 table
where λ=0.1 is −0.0177. T3 selection chose λ=0 in both folds, so T3 is
unchanged. The large +3.5185 mean3 vs simple Poisson is the Day-6 calibrated
likelihood gain, not an EB gain.

## Verdict

- **Did EB beat 51.4561 on the requested λ grid? No.** The best EB λ on the
  requested grid is **λ_T2=0, λ_T3=0** (T3 template mode irrelevant at λ=0),
  which is exactly the Day-6 calibrated CNN and reproduces **51.4561** at
  α=2.5 (`51.4094` on the requested grid at α=2.0; 50.1317 standalone). Every
  positive requested λ (0.1…1.0) hurts both standalone T2/T3 and fused T2/T3.
- **Best positive requested-grid setting**: T2 λ=0.1 (−0.0177 standalone T2,
  −0.1298 fused T2), T3 `cross` λ=0.1 (−0.4283 standalone T3, −0.3217 fused
  T3), combined fused mean3 ≈ **51.3056** → **−0.1505 vs 51.4561**.
- **Post-hoc extended small-λ result**: a tiny T2 λ=0.02 (outside the requested
  grid) gives standalone T2 31.7865 (+0.1984) and, more importantly, fused T2
  **34.4783** (+0.0875) at α=2.5, full six-cell mean3 **51.4853** (+0.0291 vs
  51.4561; α=2.0 51.4112, α=3.0 51.3866). Including this setting, Sinkhorn MAP
  (T=0.05, 500 iters) helps again and reaches **51.5539** (+0.0686 over its
  Hungarian baseline, +0.0978 vs 51.4561); pure MBR reaches 51.5143. This is a
  tiny, post-hoc, not-cross-fitted, one-cell-driven gain (T2 mice1 −0.1118 vs
  T2 mice2 +0.2868) at the noise scale of a single proxy evaluation; T3 small
  λ is negative even at λ=0.02, and standalone T2 peak λ=0.05 does not carry to
  fusion. It should be treated as a weak/exploratory positive signal, not a
  robust 59.31-style EB gain.
- **Explanation**: the training-trial empirical template is weakly informative
  and noisy in single-trial z-space. On the proxy, per-row correlation of the
  true response `y` with the T2 template is mean ≈0.114 (vs ≈0.211 with `μ_enc`);
  for T3 same-session template it is ≈0.037–0.045 (cross ≈0.054–0.068 vs
  `μ_enc` ≈0.110–0.132). Template-only decoded OCF (λ=1) is ≈14–21 vs
  ≈19.6–31.6 for the calibrated CNN. A direct two-predictor regression in the
  eigenbasis puts the optimal template coefficient only ~0.01–0.03 on the
  μ scale (RSS gain ≤0.18%), i.e. λ near ~0.02–0.05; the requested grid
  starts at λ=0.1, which already overweights the noisy template, and even the
  OLS upper bound is tiny. CNN predictions were trained on the same training
  repeats, so much of any shared training signal is already captured.
- **Half-split**: EB-selected half-split on the requested grid is **46.8372**
  vs calibrated λ=0 **46.8293** on identical row halves (+0.0079 mean3,
  fold-inconsistent; T3 unchanged λ=0); it remains +3.5185 above the same-row
  simple-Poisson baseline 43.3187 (the calibrated-likelihood gain). The
  post-hoc λ=0.02 setting was not included in the half-split selection grid.
- **MBR**: not run for λ=0 (no improvement); for the post-hoc extended T2
  λ=0.02 setting it was run and Sinkhorn MAP helps again (51.5539 vs 51.4853
  Hungarian). Plain Hungarian remains best for the requested-grid setting.

## Tests

Full suite (`reports/run_tests_day7.log`): **74 tests pass** (`Ran 74 tests in
23.676s`, OK) — 68 prior tests plus 6 new Day-7 tests in
`tests/test_empirical_bayes.py`: λ=0 identity / λ=1 template-only / validation;
T2 and T3 template shape/formula/no-leak with perturbed validation rows and
labels; EB→likelihood shape/finite and λ=0 exact `score_model` identity;
half-split calibration fit not using eval truth; cached λ=0 reproduction of
Day-6 calibrated T2 scores (`max_abs_diff ≤ 1e-9`). The CLI also ran the full
six-cell Day-6 calibrated gate (`passed=true`, `max_abs_diff=0.0`).

## Limitations and honesty notes

- Proxy numbers select λ/template mode on the same labelled proxy cells used
  for evaluation and are optimistic as hidden-test estimates. The half-split
  selection is cross-fitted (fit half selection vs disjoint eval half) but
  decodes half-size rectangular blocks, so its absolute OCF is not comparable
  to full-block OCF; paired deltas are the fair check.
- Template modes are fixed to the full-proxy selected mode in the half-split;
  T3 mode selection is not cross-fitted (though λ=0 made mode irrelevant here).
- No variance-based per-direction empirical-Bayes weighting was implemented;
  the documented scalar-λ and T3 template-mode variants were evaluated, plus
  an extended small-λ check. Other template definitions (e.g. averaging in
  count/Anscombe space before z-scoring, or weighting by estimated template
  sampling covariance) were not exhaustively explored; given the weak
  template-vs-response correlation and small OLS upper bound, the gain from
  scalar EB on this proxy is at most marginal.
- T2 template uses the existing averaged-session z-space simplification and
  session-4 new-day statistics are not used for templates. T3 `cross` averages
  same-coordinate per-session standardized training-repeat means across
  sessions 1–4.
- All calibration/hyperparameter choices (`κ` from Day 6, λ/mode selection,
  α selection) are proxy-selected; no hidden test-set estimate is claimed.
  No upload was performed.
