# SiClink Day-12 report — full-data final models (v2) and validated actual submission archive

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified, previous checkpoints/caches/outputs
were kept untouched (v1 fallback), and **nothing was uploaded**. New
checkpoints/caches live under git-ignored `runs/final_v2/`; the validated
archive is `outputs/actual_v2/kaggle_submission.zip` (git-ignored). Diagnostics
were written to `outputs/actual_v2/diagnostics.json`, mirrored (committed) at
`reports/day12_diagnostics.json`; the shift-search JSON is
`reports/day12_t2_shift_search.json`, and training metadata is
`reports/day12_training_manifest.json`.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Full-data target transforms / CNN training | `final_v2.py`, `scripts/run_final_v2_train.py` | Fixed Day-6 coordinate system: T1/T3 reuse exact stored proxy per-session mean/std (parity max abs diff 0) and proxy-split whitening; T2 slots 0–2 use stored per-session transforms, slot 3 uses a Day-3-recipe per-session transform fit on full session-4 repeats, while the exact Day-6 averaged sessions1–3 transform is stored in checkpoint metadata (`day6_mean_avg/std_avg`) and used unchanged for actual session-5 y/calibration. All models train on all 2,748 pictures × sessions 1–4 × 4 repeats (T1 no held-out exclusion; T2 session 4 included; T3 all 4 repeats) with the Day-3 CNN architecture/loss/optimizer (90 epochs, batch 64, lr 3e-3, WD 1e-4, ±1 px shift augmentation, L1 mask 1e-3, session pull 3). |
| Full-data KRR refits | `final_v2.py`, `scripts/run_actual_v2.py` | Day-2 features/hyperparams/reliability-weight recipe refit on: T1 all 2,748 pictures (feature standardization on all 2,748, candidate columns = Day-10 `images_gray` 340 order); T2 sessions 1–4 all repeats (mean train-session prediction + unlabeled session-5 gain rescale); T3 all 4 repeats per picture/session. Row/candidate order conventions identical to Day 11. |
| 4→5 T2 slot variant | `actual_inference.py` | `expand_state_dict_4_to_5_sessions` / `build_5session_model_from_4session_checkpoint`: copies slots 0–3/shared backbone/readout and initializes new slot 4 (`dC,dM,gain,bias`) to the exact mean of the four trained slots; verified `model5(x)[:,4] == model4.forward_averaged_sessions(x)`. Existing 3→5 v1 helper left unchanged. |
| Actual v2 inference / validation | `scripts/run_actual_v2.py` | Loads final checkpoints/full KRR fits, verifies Day-6 calibration and target-transform parity gates, runs label-free actual session-5 T2 shift search, T1 per-block Hungarian on candidates, T2 session-5 frozen-prior self-training (T=0.35, L2=30, 2 rounds × 20 epochs, lr 1e-3, 100 Sinkhorn iters) + pure MBR, T3 single-trial blocks + pure MBR; packs/validates `outputs/actual_v2/kaggle_submission.zip`; writes diagnostics and comparison vs v1. |
| Label-free actual T2 shift search | `final_v2.py`, `scripts/run_actual_v2.py` | Day-9 frozen-calibration marginal log-likelihood `sum_r logsumexp_c L[r,c]` over `{−6..6}²` (169 shifts/mouse; TTA radius 1 via 225 raw shifts averaged per shift), 5-seed final T2 model, observed unlabeled session-5 `y` + frozen Day-6 params; no labels exist or are used. Winning nonzero shifts applied to T2 CNN candidate glyphs and full-data T2 KRR glyph features (training+candidate shifted). |
| Tests | `tests/test_day12.py` | 9 new tests (132 total): full-data target assembly shapes/all-pictures/all-repeats/fixed-transform parity and missing-repeat rejection; 4-session/4-repeat 1-epoch training path; 4→5 slot expansion shapes/mean identity/forward identity and model builder + old 3→5 intact; unlabeled 4→5 self-training path; KRR full-data target indexing 4 sessions/4 repeats + all-picture T1 standardization; real cached fixed-transform parity (T1 stored stats, T2 sessions 1–3 stored + averaged metadata + session-4 normalized transform); synthetic label-free actual shift search. |

### Target-transform / calibration mapping (T2 session-4 nuance)

The Day-6 calibration parameters `(a,b,H,U,V)` for T2 were fitted in the
**averaged sessions 1–3 z-space** (mean/std = mean of stored session 1–3
`target_stats`). T1/T3 and T2 sessions 1–3 reuse the exact stored transforms;
the averaged T2 transform is recovered exactly for actual session-5 `y` and
frozen calibration (metadata parity max abs diff 0.0).

For the newly added trained session-4 slot we use the same Day-3 recipe as the
existing per-session slots: a per-session transform fitted on full session-4
training repeats (mean/std/whitening). **Why not use the averaged transform as
the session-4 target directly:** on training session 4 of mice2, a few units
(unit 56 dims 280–284) are almost silent in sessions 1–3 but active in session 4
(raw dimension mean ~10 vs ~0.5), so under the frozen sessions1–3 statistics
their z-score is ~45 (session-4 `target_z` std 5.64, variance 31.75). Training
directly on that target produces a dominated loss (final MSE ~2.5 vs ~0.91),
distorted T2 mice2 predictions/shift criterion (MLL negative ~−1.2M, selected
corner shift `(6,−6)`), and a collapsed posterior in actual inference. Using a
per-session session-4 transform (Day-3 convention) keeps all training losses
comparable (~0.91–0.93), matches the Day-6 convention where each trained slot
predicts in its own per-session z space and is averaged (the calibration prior
is fitted on the averaged-slot prediction vs averaged-session `y`), and leaves
the Day-6 `y`/calibration coordinate system untouched. The exact Day-6 averaged
transform is still stored in every final T2 checkpoint and verified against the
proxy checkpoint. No Day-6 calibration parameter was re-tuned or re-fitted.

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`; only idle GPU 7 was used
(`CUDA_VISIBLE_DEVICES=7`, `cuda:0`), `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`.

```bash
mkdir -p siclink_lab/reports/day12_logs

# Full-data final CNNs: task shards were run concurrently on idle GPU 7
# (logs: reports/day12_logs/train_task{1,2,3}.log):
for task in task1 task2 task3; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
    PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_final_v2_train \
    --tasks $task --mice mice1 mice2 --seeds 0 1 2 3 4 --epochs 90 \
    --device cuda:0 --final-dir siclink_lab/runs/final_v2 \
    --report-json siclink_lab/reports/day12_training_manifest_${task}.json \
    > siclink_lab/reports/day12_logs/train_${task}.log 2>&1
done

# Final T2 recipe correction (per-session session-4 transform, Day-6 averaged
# transform preserved in metadata), both mice concurrently (~11.2 min):
for mouse in mice1 mice2; do
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
    PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_final_v2_train \
    --tasks task2 --mice $mouse --seeds 0 1 2 3 4 --epochs 90 \
    --device cuda:0 --final-dir siclink_lab/runs/final_v2 \
    --report-json siclink_lab/reports/day12_training_manifest_task2_${mouse}.json \
    --overwrite > siclink_lab/reports/day12_logs/train_task2_${mouse}_v2.log 2>&1
done
# Merged into reports/day12_training_manifest.json (30 cell/seed entries).
# (task1/mice1/seed0 entry recovered from its checkpoint after sharding restart.)

# Actual v2 inference + validation + diagnostics/shift report (no upload):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v2 \
  --device cuda:0 --out-dir siclink_lab/outputs/actual_v2 \
  > siclink_lab/reports/day12_logs/run_actual_v2.log 2>&1

# Day-11 v1 baseline reproduction gate (temp output; original v1 untouched):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v1 \
  --device cuda:0 --out-dir /tmp/opencode/actual_v1_gate \
  --report-copy /tmp/opencode/day11_diag_gate.json \
  > siclink_lab/reports/day12_logs/v1_baseline_gate.log 2>&1

# Tests:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day12_logs/tests_all.log 2>&1
```

## Results

### 1. Full-data final CNN training

30 checkpoints (2 mice × 3 tasks × 5 seeds) trained 90 epochs on all 2,748
pictures × 4 sessions × all 4 repeats; per-model train wall in parallel shards
~131–153 s; manifest sum ~4,302 s (71.7 model-minutes), observed sharded wall
~25 min (task1/task3/task2 shards) + ~11.2 min final T2 re-run.

| Cell | Seeds | Mean train s/model | Final train whitened MSE (min–max over seeds) | Mean |
|---|---:|---:|---:|---:|
| task1/mice1 | 5 | 141.5 | 0.9253–0.9308 | 0.9277 |
| task1/mice2 | 5 | 151.7 | 0.9078–0.9110 | 0.9100 |
| task2/mice1 | 5 | 132.7 | 0.9232–0.9281 | 0.9254 |
| task2/mice2 | 5 | 134.0 | 0.9067–0.9099 | 0.9089 |
| task3/mice1 | 5 | 152.8 | 0.9297–0.9343 | 0.9318 |
| task3/mice2 | 5 | 147.7 | 0.9097–0.9130 | 0.9119 |

Training loss curves/hashes/transform sources per cell-seed are in
`reports/day12_training_manifest.json`; checkpoints are under
`runs/final_v2/checkpoints/cnn_{task}_{mouse}_seed{0..4}_ep90.pt`
(git-ignored). **Validation note:** because these models use all training
labels, supervised proxy/holdout accuracy on training-derived splits is no
longer an honest estimate; validation here consists of structural/parity
gates, finite/decreasing loss curves, shape/invariant tests, and comparison of
actual predicted-class distributions with v1.

### 2. Full-data KRR refits

Deterministic Day-2 recipe refit within actual v2 inference (cached under
`runs/final_v2/actual_cache/krr_*_full_*.npz`): T1 all 2,748 pictures (feature
standardization on all 2,748 + candidate 340, median squared distance
1936.84), T2 sessions 1–4 (median D² 1934.0 mice1 / 1944.7 mice2 after selected
shifted glyph features), T3 all 4 repeats per session (median D² 1936.84).
`krr_full_data` in diagnostics records all-picture/session/shape checks.

### 3. Label-free actual session-5 T2 shift search

Grid `{−6..6}²` = 169 shifts/mouse, TTA radius 1 (225 raw shifts averaged per
searched shift), 5-seed final T2 model, frozen Day-6 session-4 proxy calibration
parameters, observed unlabeled session-5 `y`; criterion `sum_r logsumexp_c L[r,c]`
(higher better; no labels exist or used).

| Mouse | Selected shift | MLL selected | MLL at (0,0) | Gain vs zero | Next best | MLL at disclosure-like (2,−1) / (2,0) | Search time |
|---|---:|---:|---:|---:|---|---:|---:|
| mice1 | **(−1, 0)** | 49,608.89 | 49,563.13 | +45.77 | (0,0) 49,563.13 | 46,976.84 / 47,388.50 | 168.2 s |
| mice2 | **(0, −1)** | 36,596.29 | 36,025.13 | +571.16 | (1,−1) 36,500.11 | 35,910.42 / 35,454.08 | 150.5 s |

Top-5 by MLL — mice1: (−1,0) 49,608.89, (0,0) 49,563.13, (−1,1) 49,263.42,
(0,1) 49,211.83, (−1,−1) 49,191.32. mice2: (0,−1) 36,596.29, (1,−1)
36,500.11, (−1,−1) 36,221.53, (1,0) 36,031.27, (0,0) 36,025.13. Both selected
small nonzero shifts are label-free and were applied to T2 CNN candidate glyph
predictions/features and T2 full KRR glyph features (training+candidate).
Disclosure-like shifts (2,−1)/(2,0) were lower under our label-free criterion;
no per-shift OCF diagnostic exists (no labels). Full 169-record per mouse JSON:
`reports/day12_t2_shift_search.json`.

### 4. Actual v2 runtime and artifacts (final run, 441.2 s; cached T1/T3)

Stage timings: setup 0.3 s, Day-6 calibrated-score gate 4.6 s, final transform
parity gate 0.5 s, full KRR fits 23.1 s (T1/T3 cached; all fits cold ~62.6 s
earlier), T1 candidate CNN pred 0.1 s (cached), T1 actual blocks 1.2 s, T2
shift search 319.2 s, T2 adaptation+MBR 58.1 s, T3 blocks+MBR 16.5 s, pack +
validation 17.5 s. First full run also built 18 test counts6 caches (already
present this session).

Submission archive: `outputs/actual_v2/kaggle_submission.zip`, size
**7,585,612 bytes**, SHA-256
`7b51217154fd4bd1879fcacfc9b584c64e36a17b46ddee757224c591cca66c27`.
Diagnostics: `outputs/actual_v2/diagnostics.json` (89,469 bytes; mirror
`reports/day12_diagnostics.json`, SHA-256
`08896d6ca78110ca8b8b2265df3d58ed6fbcebfa7e2ef778686eb6eb3f9d041c`);
shift report SHA-256
`2b8f5d0d66dfe6e42a2fb80692882854b629032e7798e40f58aa505b6ff87c39`.

### 5. Validation (re-opened zip)

Basic `submission.validate_submission` and extended validation both **passed**:

- Archive contains exactly `submission.csv`; header `sample_id,prediction`;
  30,200 data rows / 30,201 lines; 30,200 unique IDs equal expected test block
  ID union (task counts 2,720 / 5,496 / 21,984; blocks 8/2/8).
- Every prediction decodes as valid 64×64 mode-L PNG, crisp binary `{0,255}`,
  equal to packed prediction array.
- T1: all 8 blocks are exact permutations of 340 candidate `images_bin` glyphs.
- T2/T3: all decoded images are binarised official training pictures.
- Base64 payload lengths min 136 / max 576 / mean 400.25 / 98 distinct.
- `uploaded = false`.

### 6. Predicted-class distributions vs v1 (sanity, no collapse)

- T1: all 8 blocks remain 340/340 candidate permutations. Mean fused top-2
  z-score margins v2 vs v1: mice1 0.2206/0.2898/0.1654/0.2015 vs
  0.2044/0.2768/0.1585/0.1895; mice2 0.0493/0.0856/0.0736/0.0963 vs
  0.0489/0.0876/0.0733/0.0964. Calibration params unchanged (fixed Day-6;
  D_median ~0.055–0.058 at n=20).
- T2 adaptation initial posteriors closely match v1: mice1 iterations 95
  (v1 73), entropy 6.3323 (6.310), mean row max 0.0448 (0.0428); mice2
  iterations 41 (v1 40), entropy 6.8153 (6.822), mean row max 0.0157 (0.0151).
  Round histories: mice1 MSE 0.0155→0.0108, rel delta 0.4988/0.2967 (v1
  0.0108, 0.4969/0.2961); mice2 MSE 0.0273→0.0156, rel delta 0.5502/0.3899
  (v1 0.0161, 0.5182/0.3718). Calibration b/H frozen identical to v1.

| Block | Unique classes | Class entropy | Top class (count, frac) | Sinkhorn iters | Max row-sum err | Mean row entropy | Mean row max |
|---|---:|---:|---|---:|---:|---:|---:|
| task2/mice1/session5 (shift −1,0) | 2329 | 7.7029 | 18 (3, 0.0011) | 500 | 0.0059 | 1.6035 | 0.53199 |
| task2/mice2/session5 (shift 0,−1) | 2147 | 7.5994 | 2462 (6, 0.0022) | 500 | 0.0022 | 2.4564 | 0.36279 |
| task3/mice1/session1 | 2354 | 7.7183 | 511 (3, 0.0011) | 500 | 0.0026 | 1.3441 | 0.55132 |
| task3/mice1/session2 | 2363 | 7.7236 | 1110 (3, 0.0011) | 500 | 0.0023 | 1.4216 | 0.54019 |
| task3/mice1/session3 | 2331 | 7.7069 | 420 (3, 0.0011) | 500 | 0.0055 | 1.5348 | 0.51559 |
| task3/mice1/session4 | 2318 | 7.6994 | 114 (3, 0.0011) | 500 | 0.0024 | 1.4963 | 0.52646 |
| task3/mice2/session1 | 2136 | 7.5974 | 2462 (5, 0.0018) | 433 | 0.0000 | 2.4305 | 0.35803 |
| task3/mice2/session2 | 2234 | 7.6548 | 78 (3, 0.0011) | 500 | 0.0021 | 1.7875 | 0.46497 |
| task3/mice2/session3 | 2248 | 7.6620 | 1490 (4, 0.0015) | 500 | 0.0021 | 1.8990 | 0.44634 |
| task3/mice2/session4 | 2298 | 7.6889 | 0 (3, 0.0011) | 500 | 0.0023 | 1.7087 | 0.47899 |

v1 reference: T2 unique 2335 / 2154 (entropy 7.706 / 7.606), T3 unique
2161–2389 (entropy 7.606–7.737). v2 is consistent with v1; no collapses/oddities
(earlier buggy averaged-transform T2 attempt collapsed mice2 to 1486 unique and
was discarded; see target-transform note above).

### 7. Reproducibility gates and tests

- Day-6 calibrated input re-fit reproduced stored `full_eig_calibrated` scores
  with max abs diff 0.0 for all six cells.
- Final target-transform parity with proxy/Day-6: max abs diff 0.0 across seeds
  and vs proxy for T1/T3 all 4 sessions and T2 sessions 1–3; T2 checkpoint
  `day6_mean_avg/std_avg` metadata parity vs proxy averaged transform max abs
  diff 0.0. All gates passed in `diagnostics.json`.
- Existing Day-11 actual v1 path (`run_actual_v1.py`, code unchanged) re-ran to
  a temporary directory in 87.2 s using existing caches: produced zip SHA-256
  `06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0` exactly
  equal to the Day-11 archive, and diagnostics fields `counts`, `model`,
  `reproducibility_gates`, `t1_proxy_per_block_diagnostic`, `actual_blocks`,
  `t2_session5_adaptation`, `uploaded` identical to
  `reports/day11_diagnostics.json` after stripping timings/seconds. Original v1
  outputs/caches/checkpoints were not modified.
- Full suite: **132 tests pass in 53.921 s** with cached GPU tests
  (`reports/day12_logs/tests_all.log`; includes 9 new Day-12 tests in
  `tests/test_day12.py`); Day-12 suite alone 9 tests pass in ~25 s.

## Approximations and warnings

- All 30 CNN models are full-data final models trained on all available
  training data; no held-out validation labels remain, so hidden-test score is
  unknown and supervised proxy estimates are unavailable for v2.
- Fixed Day-6 calibration parameters were reused unchanged (no re-tuning on
  training data): T1 n=20 adjustment `D=V/20+kappa*H`, T2 n=4, T3 n=1 kappa=2.0.
- T2 session-4 trained slot uses a Day-3-recipe per-session transform (not the
  averaged sessions1–3 transform) to avoid pathological outlier z~45 dims in
  mice2; the exact Day-6 averaged transform for `y`/calibration/prior is
  preserved in metadata and parity-verified. See mapping note above. This does
  not change any Day-6 calibration parameters; the model's averaged-slot
  prediction convention matches Day 6/8, and new slot 4 is initialized from the
  mean of 4 trained per-session slots.
- T2 label-free shift selection used observed unlabeled session5 responses plus
  frozen Day-6 calibration params only; selected small nonzero shifts
  (−1,0)/(0,−1) were applied to CNN candidate glyphs and KRR glyph features.
  No per-shift OCF/top-1 exists (no labels) and no labels were used.
- T2/T3 MBR utility is the cached fast 2748×2748 contour-proxy overlap matrix
  (Day 5; Spearman 0.7238 vs exact OCF), not exact OCF.
- T3 uses frozen Day-6 per-session calibration parameters fitted on labelled
  proxy validation rows (same-session n=1); any hidden session shift is
  unaccounted for.
- Archive and diagnostics are on disk but **not uploaded**.
