# SiClink Day-11 report — actual test inference v1 and validated submission archive

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified. No model was retrained from scratch,
and **nothing was uploaded**. The validated archive is
`siclink_lab/outputs/actual_v1/kaggle_submission.zip` (git-ignored). Diagnostics
were written to `outputs/actual_v1/diagnostics.json` and mirrored (committed) at
`reports/day11_diagnostics.json`.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Actual inference computation layer | `actual_inference.py` | Repeated-test-trial grouping and Day-6 z transforms without labels; `D=V/n+kappa*H` rescale for T1's `n=20`; `zrow(KRR)+alpha*zrow(calibrated-CNN)` + Hungarian; pure MBR decode helper; 3→5 readout-slot expansion with new session-5 slot 4 = mean of trained slots 0–2; cached Day-6 proxy input loading/parameter fitting; deterministic Day-2 KRR re-fits/scoring; checkpoint/TTA ensemble prediction; compact class-distribution summaries. |
| End-to-end CLI | `scripts/run_actual_v1.py` | Runs T1 per-block decoding with Day-10 candidate glyphs, T2 session-5 adaptation + MBR, T3 single-trial blocks + MBR; packs `kaggle_submission.zip`; runs basic + extended validation; writes diagnostics JSON and report copy. Auto-builds missing six-window test count caches (18 test blocks under `cache/counts6/test/`, 243 MB, git-ignored). |
| Tests | `tests/test_day11.py` | 15 new tests (123 total): trial grouping/validation, exact Day-6 z-transform parity, observed mean z, `n`-trial variance formula, calibrated score parity, fusion+Hungarian optimum/invariance, pure MBR diagnostics, class distribution, 3→5 slot expansion identity and model builder, multi-seed/multi-session CNN ensemble prediction, synthetic T1/T2/T3 KRR scoring, cached Day-6 T2 score reproduction gate. |
| Diagnostics mirror | `reports/day11_diagnostics.json` | Full JSON diagnostics from the actual run (counts, validations, gates, per-block distributions, timings, approximations). |

### Exact T1 path (new ground)

For each of 8 independent T1 blocks (2 mice × 4 sessions, 340 samples × 20
trials):

1. Group test counts5 by `group_ptr` into `(340, 20, U, 5)`; transform with
   that mouse/session's Day-6 target transform (`Anscombe(sqrt(c+3/8))` then
   training mean/std z-score) and average over the 20 trials → observed
   `y` `(340, U*5)`. No labels or sample-ID parsing are used.
2. Candidate `mu_c` `(340, 670/390)`: existing T1 proxy CNN checkpoints
   (seeds 0,1,2, 9-shift TTA radius 1) evaluated on the Day-10
   `images_gray` (340 candidates, canonical npz order).
3. KRR candidate scores: deterministic re-fit of the Day-2 T1 KRR recipe on
   the 2,408 proxy-train (non-heldout) pictures, with glyph features
   standardised on those 2,408 pictures; candidate features computed from
   `images_gray`, prediction per session, reliability weights as Day 2,
   gain-invariant weighted Poisson LL against session-specific pooled six-window
   test counts (20 trials summed per sample).
4. Day-6 calibrated CNN likelihood: reuse per-session Day-6 `(a, b, H, U, V)`
   fitted on the labelled heldout proxy; actual block uses `n=20` in
   `D = V/n + kappa*H` with `kappa=1.0` (T1 `a,b,H` and `V` unchanged from Day 6,
   only the single-trial noise term divided by 20 instead of 4).
5. Fused score `zrow(KRR) + 2.5 * zrow(CNN_calibrated)`; Hungarian assignment
   on the 340×340 block; outputs `images_bin[cols]` (uint8 0/255), assigned to
   the block's test `sample_ids` row order.

Candidate order is the npz order consistently for CNN columns, KRR columns and
`images_bin` rows; `load_t1_candidates()` validates the asset invariants.
The `chars` field is not used for inference.

### T1 per-block proxy diagnostic (heldout 340 × 4 held-out repeats/session)

Same code path (per-session KRR score, per-session calibrated CNN score,
`alpha=2.5`, Hungarian 340×340, official OCF), using each heldout picture's
4 held-out repeats per session (not 16 aggregated and not summed over sessions).
Labels are used only to compute this diagnostic OCF/top-1. All 8 blocks are
340×340 permutations of the 340 heldout candidates.

| Mouse/session | OCF | Top-1 picture acc | Unique preds |
|---|---:|---:|---:|
| mice1/session1 | 81.2138 | 0.7676 | 340 |
| mice1/session2 | 84.5678 | 0.8029 | 340 |
| mice1/session3 | 67.6052 | 0.6029 | 340 |
| mice1/session4 | 82.2061 | 0.7794 | 340 |
| mice2/session1 | 56.7746 | 0.4794 | 340 |
| mice2/session2 | 48.0237 | 0.3794 | 340 |
| mice2/session3 | 61.9409 | 0.5294 | 340 |
| mice2/session4 | 54.6666 | 0.4529 | 340 |
| **Mouse mean: mice1 / mice2** | **78.8982 / 55.3515** | | |
| **Task mean across mice** | **67.1248** | | |

This is intentionally much lower than Day-6's T1 proxy 99.4878 because Day 6
summed calibrated likelihood evidence across all four sessions (4× data) before
one 340×340 Hungarian, whereas this per-block diagnostic decodes one session
with only 4 repeats. Actual blocks have 20 trials per sample (~5× the diagnostic
evidence), so their expected accuracy should be higher than this 67.12
reference, but no actual-label score exists.

### T2 session-5 adaptation + MBR

For each mouse test block (`session5`, 2,748 samples × 4 trials):

1. Observed `y` `(2748, U*5)`: Day-6 averaged-training-session transform
   (`mean_avg`/`std_avg` from checkpoint `target_stats`) on 4 test repeats;
   same averaged-session z-space as Day 6/8.
2. KRR test scores: Day-2 T2 recipe re-fitted on training sessions 1–3
   (2,748 pictures), mean prediction over 3 train sessions with per-output gain
   rescale from the unlabeled session-5 mean count, pooled reliability weights.
3. 5-session expansion: existing 3-session checkpoints copied unchanged for
   slots 0–2 and shared backbone/readout; new slot 4 (and identical slot 3)
   initialised to the mean of trained slots 0–2, matching the Day-8 3→4 slot
   expansion identity `model5(x)[:,4] == model3.forward_averaged_sessions(x)`.
   Only new slot 4 `dC,dM,gain,bias` are trained; backbone/shared readout frozen;
   mean ±1-px TTA features cached per seed.
4. Self-training reuses `t2_adapt.run_self_training` unchanged: initial
   posterior from fused KRR + calibrated CNN likelihood using **frozen Day-6
   session-4 proxy calibration params** (`kappa=0.5, a,b,H,D,U`; `T=0.35`,
   100 Sinkhorn iters); soft posterior-weighted targets; 2 rounds × 20 epochs,
   `lr=1e-3`, AdamW one-cycle, L2 pull 30, batch 256, seed 0; round-2 posterior
   reassigned from updated predictions + same frozen prior and KRR scores.
5. Final calibrated likelihood uses the same frozen session-4 proxy calibration
   parameters applied to adapted `mu` (no actual labels exist to re-fit);
   fuse `zrow(KRR) + 2.5 * zrow(CNN_calibrated)`; **pure MBR** (`T=0.05`,
   500 Sinkhorn iterations, contour-proxy 2748×2748 utility); output
   `(pictures[cols] >= 128) * 255`.

Adaptation diagnostics: initial posterior Sinkhorn converged in 73 iterations
(mice1) / 40 (mice2), posterior mean row entropy 6.310 / 6.822, mean row max
0.0428 / 0.0151; relative `mu` change round 1→2 = 0.4969 / 0.5182 and round
2→final snapshot delta norm 0.2961 / 0.3718; final training MSE 0.0108 /
0.0161. All slots/features are deterministic given the fixed seed.

### T3 single-trial blocks + MBR

For each of 8 blocks (2 mice × training sessions 1–4, 2,748 single-trial
samples):

1. Observed single-trial `y` with the Day-6 per-session target transform
   (`n=1`).
2. Candidate `mu_c`: existing T3 3-seed 9-shift TTA checkpoints, selecting that
   session's readout slot and predicting the 2,748 training pictures (TTA mean
   over 9 shifts, seed ensemble mean).
3. KRR scores: deterministic Day-2 T3 recipe re-fit on the 3 training repeats
   per picture/session from sessions 1–4, per-session prediction and
   reliability weights, gain-invariant weighted Poisson LL on the single-trial
   six-window test counts.
4. Frozen Day-6 T3 per-session calibration `(a,b,H,U,V)` with `kappa=2.0`
   (`n=1`, no actual labels), likelihood in the fixed eigenbasis.
5. Fuse `zrow(KRR) + 2.5 * zrow(CNN_calibrated)`; **pure MBR** (`T=0.05`,
   500 Sinkhorn iterations, contour-proxy utility); output binarised training
   picture `(pictures[cols] >= 128) * 255`.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`, idle GPU 7.

```bash
mkdir -p siclink_lab/reports/day11_logs
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v1 \
  --device cuda:0 --out-dir siclink_lab/outputs/actual_v1 \
  > siclink_lab/reports/day11_logs/run_actual_v1.log 2>&1

# Day-11 tests:
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 $PY -m unittest \
  siclink_lab.tests.test_day11 -v \
  > siclink_lab/reports/day11_logs/tests_day11.log 2>&1

# Full suite:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY -m unittest discover \
  -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day11_logs/tests_all.log 2>&1
```

Heavy deterministic KRR prediction/weight caches are stored under
`runs/actual_v1/cache/` (git-ignored; `--rebuild-cache` recomputes). This run
fitted T1 KRR in 21.3/10.4 s, T2 in 14.1/19.3 s, T3 in 27.0/19.9 s; a cached
rerun skips those fits.

## Results (actual)

### Runtime and artifacts

Total runtime **237.3 s** (cached-after-first-stage breakdown in
`diagnostics.json`): Day-6 params/score gate 6.8 s, KRR fits + proxy gates
117.7 s, T1 CNN candidate predictions 1.6 s, T1 proxy diagnostic 3.2 s,
T1 actual blocks 4.3 s, T2 adaptation + MBR 49.7 s, T3 blocks + MBR 35.7 s,
submission pack + validation 17.7 s. The first run also built 18 missing
six-window test count caches under `cache/counts6/test/` (243 MB).

Submission archive: `siclink_lab/outputs/actual_v1/kaggle_submission.zip`,
size **7,590,751 bytes**, SHA-256
`06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0`.
Diagnostics JSON: `outputs/actual_v1/diagnostics.json` (68,886 bytes; mirror
`reports/day11_diagnostics.json`, SHA-256
`033651223e0ec3c28a5d69211da00f9ff925e192151b94580e2ceac81179d03b`).

### Row counts

| Task | Blocks | Samples/block | Trials/sample | Total rows |
|---|---:|---:|---:|---:|
| task1 | 8 | 340 | 20 | 2,720 |
| task2 | 2 | 2,748 | 4 | 5,496 |
| task3 | 8 | 2,748 | 1 | 21,984 |
| **Total** | **18** | | | **30,200** |

All 18 blocks are present; `sample_id -> uint8 image` mapping covers exactly
the 30,200 unique test IDs from `load_test_sample_ids` (no missing, no
duplicates).

### Validation (re-opened zip)

Basic `submission.validate_submission` and extended validation both **passed**:

- Archive contains exactly `submission.csv`; header `sample_id,prediction`;
  30,200 data rows / 30,201 lines; 30,200 unique IDs equal the union of test
  block `sample_ids` from the count loader.
- Every prediction decodes as a valid 64×64 mode-L PNG; every pixel is crisp
  binary `{0,255}`; every decoded array equals the packed prediction array.
- Per-task counts 2,720 / 5,496 / 21,984; per-block counts match the expected
  340/2,748/2,748.
- **T1**: all 8 block predictions are exact permutations of the 340 candidate
  `images_bin` glyphs (hash multiset equality post-zip).
- **T2/T3**: all decoded images are binarised official training pictures.
- Base64 payload lengths: min 136, max 576, mean 400.29, 98 distinct lengths.
- `uploaded = false`.

### Actual T1 per-block statistics

Each block is a 340-column permutation (`unique_predicted_classes=340`; each
candidate appears exactly once). Mean fused top-2 row-z-score margin:

| Block | Unique | Permutation | Mean top-2 margin | Median margin |
|---|---:|---|---:|---:|
| mice1/session1 | 340 | true | 0.2044 | 0.1517 |
| mice1/session2 | 340 | true | 0.2768 | 0.2116 |
| mice1/session3 | 340 | true | 0.1585 | 0.1129 |
| mice1/session4 | 340 | true | 0.1895 | 0.1294 |
| mice2/session1 | 340 | true | 0.0489 | 0.0303 |
| mice2/session2 | 340 | true | 0.0876 | 0.0567 |
| mice2/session3 | 340 | true | 0.0733 | 0.0452 |
| mice2/session4 | 340 | true | 0.0964 | 0.0663 |

Actual T1 calibration uses `n_trials=20`; e.g. mice1/session1 keeps Day-6
`b_mean=0.8500`, `H_mean=0.0211` with `D_median=0.0577` (vs 0.2348 at n=4).

### Actual T2/T3 MBR predicted-class distributions

Pure MBR is not constrained to a permutation, so predicted classes repeat
(some pictures are never predicted). Summary per block:

| Block | Unique classes | Class entropy | Top class (count, frac) | Sinkhorn iters | Max row-sum err | Mean row entropy | Mean row max |
|---|---:|---:|---|---:|---:|---:|---:|
| task2/mice1/session5 | 2335 | 7.7060 | 284 (4, 0.0015) | 500 | 0.0041 | 1.5771 | 0.52757 |
| task2/mice2/session5 | 2154 | 7.6065 | 219 (5, 0.0018) | 500 | 0.0044 | 2.3747 | 0.37219 |
| task3/mice1/session1 | 2389 | 7.7368 | 894 (3, 0.0011) | 500 | 0.0036 | 1.3015 | 0.56537 |
| task3/mice1/session2 | 2340 | 7.7099 | 251 (3, 0.0011) | 500 | 0.0024 | 1.3826 | 0.54458 |
| task3/mice1/session3 | 2334 | 7.7081 | 158 (3, 0.0011) | 500 | 0.0049 | 1.4462 | 0.53423 |
| task3/mice1/session4 | 2340 | 7.7105 | 140 (3, 0.0011) | 500 | 0.0027 | 1.4406 | 0.53529 |
| task3/mice2/session1 | 2161 | 7.6112 | 219 (5, 0.0018) | 500 | 0.0000 | 2.3103 | 0.37943 |
| task3/mice2/session2 | 2301 | 7.6901 | 35 (3, 0.0011) | 500 | 0.0023 | 1.6852 | 0.48802 |
| task3/mice2/session3 | 2281 | 7.6796 | 24 (3, 0.0011) | 500 | 0.0020 | 1.7790 | 0.46965 |
| task3/mice2/session4 | 2310 | 7.6960 | 269 (3, 0.0011) | 500 | 0.0013 | 1.6201 | 0.49473 |

Class entropy is over the 2,748 possible classes (maximum `log 2748 = 7.918`).
Sinkhorn reached the 500-iteration cap on all 10 MBR blocks; column-sum errors
are ~1e-15 while max row-sum errors are 0–0.0049 (same convergence caveat as
Days 5/6/8; results are the expected 500-iteration outputs).

## Reproducibility gates and tests

- Re-fitting Day-6 calibration parameters from cached proxy inputs and
  recomputing the Gaussian score matrices reproduced the stored
  `runs/calibrated/scores/full_eig_calibrated` scores with **max abs diff 0.0**
  for all six cells (T1 sum over 4 sessions; T2 session4 proxy; T3 4 sessions).
- Re-fitting the deterministic Day-2 KRR recipes from training counts6
  reproduced the stored KRR proxy scores: T1/T3 max abs diff **0.0** for both
  mice; T2 mice1 **6.89e-6**, mice2 **3.49e-6** (small float32/CPU ordering
  difference; gate tolerance 1e-5, passed). All gates reported passed in
  `diagnostics.json`.
- Existing tests plus Day-11 tests: **123 tests pass** in 220.5 s
  (`reports/day11_logs/tests_all.log`); Day-11 suite alone 15 tests pass in
  3.6 s (`reports/day11_logs/tests_day11.log`). Existing Day-6/8/9 baseline
  gates remain intact.

## Honest approximations and warnings

- **Proxy models reused unchanged**: T1 checkpoints were trained on 2,408
  non-heldout pictures (not all 2,748); T2 checkpoints on sessions 1–3 (no
  session-5 data); T3 checkpoints on 3 repeats per picture/session (not all 4
  training repeats). No CNN was retrained on the full training data. KRR models
  are deterministic re-fits of the same Day-2 proxy recipes (same proxy
  splits), not full-data refits.
- **T1** uses Day-6 calibration `(a,b,H,U,V)` fitted on labelled heldout proxy
  rows; actual blocks change only the trial count to 20 in `D=V/20+kappa*H`
  while reusing the heldout-repeat `V` and `H` (we do not estimate a fresh
  `V` from the unlabeled test repeats, although that would be label-free).
- **T2 session-5 adaptation** uses the Day-8 hyperparameters selected on the
  labelled proxy (T=0.35, L2=30, 2 rounds) and a **frozen label-derived Day-6
  session-4 proxy calibration prior** for the posterior updates; no actual
  labels exist and final T2 calibration is not re-fitted on session 5 (it reuses
  session-4 proxy `a,b,H,D,U,V`). The new slot initialization / architecture is
  the Day-8 3→4 expansion generalized to 5 conceptual slots; only the new slot
  readout is trained, with backbone/shared readout frozen. Session-5 `V`/noise
  mismatch from session 4 is not re-estimated.
- **T3** uses frozen Day-6 calibration parameters fitted on labelled proxy
  validation rows (same-session `n=1`), so any hidden session shift is
  unaccounted for.
- **MBR utility** for T2/T3 is the cached fast 2748×2748 contour-proxy overlap
  matrix (Day 5; Spearman 0.7238 vs exact OCF on random pairs), not exact OCF.
- **No hidden labels** were read or used anywhere in inference (sample IDs are
  treated only as opaque keys; T1 glyph chars are not used as predictions).
  T1 proxy diagnostic OCF uses heldout labels only for reporting, never in
  inference. Hidden-test score is unknown; the archived submission is not an
  estimate of accuracy.
- The submission archive and diagnostics are on disk but were **not uploaded**.
