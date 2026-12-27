# SiClink Day-13 report — 10-seed full-data CNN ensemble (v3) and validated actual v3 archive

Date: 2026-12-20 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/`, `baseline/`, previous outputs (`outputs/actual_v1`, `outputs/actual_v2`),
seeds 0–4 checkpoints/caches and `reports/day12_*` were left untouched, and
**nothing was uploaded**. The validated new archive is
`outputs/actual_v3/kaggle_submission.zip` (git-ignored); diagnostics mirror is
`reports/day13_diagnostics.json`, shift-reuse report is
`reports/day13_t2_shift_search.json`, the merged 10-seed manifest is
`reports/day13_training_manifest.json` (verification:
`reports/day13_training_manifest_verification.json`), and the v2→v3 row
comparison is `reports/day13_v2_v3_comparison.json`.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Seeds 5–9 training | `scripts/run_final_v2_train.py` (unchanged) | 30 new full-data CNNs (2 mice × 3 tasks × seeds 5–9), identical Day-12 recipe/architecture/optimizer/90 epochs/batch 64/lr 3e-3/WD 1e-4/±1 px shift/L1 1e-3/pull 3/fixed Day-6 target transforms, written to `runs/final_v2/checkpoints/cnn_{task}_{mouse}_seed{5..9}_ep90.pt` and `runs/final_v2/cells/*.json`. Seeds 0–4 were skipped/untouched. |
| 10-seed manifest merge/verify | `final_v2.py`, `scripts/merge_training_manifests.py` | `merge_training_manifests` combines shard manifests, rejects missing/unexpected cells, wrong seeds/epochs and conflicting duplicates, and never mutates source manifests; `verify_training_manifest` checks 60 cell-seed entries, 10 seeds per cell, epochs and optionally re-hashes all 60 checkpoints. New `reports/day13_training_manifest.json` has 60 cells (10 seeds × 6 cells), `total_train_seconds=8586.6`; old `reports/day12_training_manifest.json` preserved byte-for-byte. |
| v3 actual inference | `scripts/run_actual_v3.py`, `scripts/run_actual_v2.py` | v3 wrapper defaults to `--version v3`, auto-discovered seeds 0–9, reuse of the Day-12 fixed T2 shifts (`mice1 (-1,0)`, `mice2 (0,-1)`; no new shift search, no labels), v3 output/report/cache paths (`runs/final_v3/actual_cache` so v2 caches stay untouched), and comparison against `reports/day12_diagnostics.json`. Pipeline settings unchanged: Day-6 calibration, fusion α=2.5, T1 Hungarian / T2 adapted pure MBR / T3 pure MBR, 4→5 slot expansion, T2 self-training (T=0.35, L2=30, 2 rounds × 20 epochs, lr 1e-3, 100 Sinkhorn iters). T2 adaptation builds 5-session models/features for every seed 0–9 and averages all 10 seed slot predictions after each round (`seed_slots_trained_per_round=[10,10]`). |
| Archive comparison | `submission.py`, `scripts/compare_submissions.py` | `read_submission_archive` / `compare_submission_archives` compare two validated zips row-by-row (decoded image-level changed rows, per-task and per-block counts/fractions), plus SHA-256 and basic validation of both archives. |
| Tests | `tests/test_day13.py` | 9 new tests (141 total): 10-seed manifest merge/completeness/source immutability, duplicate/missing/epoch/unexpected rejection, manifest verification, fixed shift reuse loading (shift report + diagnostics formats + malformed rejection), v3 wrapper defaults, exact 10-seed CNN ensemble mean, 10-seed T2 slot ensemble mean + one self-training round training all 10 slots with ensemble consistency, archive changed-row comparison, committed Day-13 manifest 10-seed check. |
| Docs | `README.md`, `reports/DAY13.md` | Commands/results/limitations updated. |

## Commands

Run from `/work/2026/guotianhang/siclink` with
`PY=/home/2026/guotianhang/venvs/RL/bin/python`; `OMP_NUM_THREADS=4`,
`OPENBLAS_NUM_THREADS=4`. At launch both GPU 7 and GPU 1 were idle
(`nvidia-smi`: 1 MiB used, 0% util, no compute apps); only those two GPUs were
used (`CUDA_VISIBLE_DEVICES=7` or `1`, each process `--device cuda:0`).

```bash
# 1. Train seeds 5–9: 6 cell shards concurrently, 3 per idle GPU
#    (logs: reports/day13_logs/train_task{1,2,3}_{mice1,mice2}.log).
#    Actual launch script /tmp/opencode/run_day13_train.sh ran:
run_one() {  # $1=task $2=mouse $3=gpu
  OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=$3 \
    PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_final_v2_train \
    --tasks $1 --mice $2 --seeds 5 6 7 8 9 --epochs 90 \
    --device cuda:0 --final-dir siclink_lab/runs/final_v2 \
    --report-json siclink_lab/reports/day13_training_manifest_${1}_${2}.json \
    > siclink_lab/reports/day13_logs/train_${1}_${2}.log 2>&1
}
run_one task1 mice1 7 & run_one task1 mice2 7 & run_one task3 mice1 7 &
run_one task2 mice1 1 & run_one task2 mice2 1 & run_one task3 mice2 1 &
wait

# 2. Merge old 5-seed manifest + 6 new shard manifests into a 10-seed manifest
#    and verify all 60 checkpoint files/hashes:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY \
  -m siclink_lab.scripts.merge_training_manifests \
  --inputs siclink_lab/reports/day12_training_manifest.json \
    siclink_lab/reports/day13_training_manifest_task1_mice1.json \
    siclink_lab/reports/day13_training_manifest_task1_mice2.json \
    siclink_lab/reports/day13_training_manifest_task2_mice1.json \
    siclink_lab/reports/day13_training_manifest_task2_mice2.json \
    siclink_lab/reports/day13_training_manifest_task3_mice1.json \
    siclink_lab/reports/day13_training_manifest_task3_mice2.json \
  --out siclink_lab/reports/day13_training_manifest.json \
  --verify-checkpoints \
  --verify-report siclink_lab/reports/day13_training_manifest_verification.json \
  > siclink_lab/reports/day13_logs/merge_manifest.log 2>&1

# 3. Seed-deterministic full-data KRR caches: copy the unchanged Day-12 KRR
#    caches (same full-data fits) into the separate v3 cache dir.
mkdir -p siclink_lab/runs/final_v3/actual_cache
cp -n siclink_lab/runs/final_v2/actual_cache/krr_*_full_*.npz \
      siclink_lab/runs/final_v3/actual_cache/

# 4. Actual v3 inference (10-seed ensemble, fixed reuse of v2 T2 shifts, no upload):
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v3 \
  --device cuda:0 > siclink_lab/reports/day13_logs/run_actual_v3.log 2>&1

# 5. Row-level v2 vs v3 archive comparison:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 $PY \
  -m siclink_lab.scripts.compare_submissions \
  --zip-a siclink_lab/outputs/actual_v2/kaggle_submission.zip \
  --zip-b siclink_lab/outputs/actual_v3/kaggle_submission.zip \
  --json siclink_lab/reports/day13_v2_v3_comparison.json \
  > siclink_lab/reports/day13_logs/compare_v2_v3.log 2>&1

# 6. Day-11 v1 baseline reproduction gate (temp dir; original v1 untouched):
mkdir -p /tmp/opencode/actual_v1_gate_day13
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=1 \
  PYTHONUNBUFFERED=1 $PY -m siclink_lab.scripts.run_actual_v1 \
  --device cuda:0 --out-dir /tmp/opencode/actual_v1_gate_day13 \
  --report-copy /tmp/opencode/day13_v1_diag_gate.json \
  > siclink_lab/reports/day13_logs/v1_baseline_gate.log 2>&1

# 7. Full test suite:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=7 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v \
  > siclink_lab/reports/day13_logs/tests_all.log 2>&1
```

## Results

### 1. Seeds 5–9 full-data CNN training

30 new checkpoints trained successfully (all 6 shards exit 0); 60 checkpoints
and 60 cell JSONs now exist under `runs/final_v2/`. Parallel training wall:
`2026-12-20T10:57:14Z` → `2026-12-20T11:09:51Z` (**757 s ≈ 12.6 min**; shard
script walls 619.5–752.8 s). Sum of new model train times = 4,284.3 s
(71.4 model-min; old 30 = 4,302.2 s; merged 60 = 8,586.6 s); mean new-model
train time ≈ 142.8 s/model (shard contention ranged 95.6–155.6 s). Every new
seed ran 90 epochs with finite decreasing/stable whitened MSE curves; full
per-epoch histories (`epoch, elapsed, mse, l1, pull, lr`) are in
`runs/final_v2/cells/cnn_*_seed{5..9}_ep90.json`.

| Cell | Old seeds 0–4 mean train s | New seeds 5–9 mean train s | New seed5–9 (final MSE / train s) | 10-seed final MSE min–max (mean) |
|---|---:|---:|---|---|
| task1/mice1 | 141.5 | 140.5 | 0.9244/151.4, 0.9300/150.3, 0.9261/149.9, 0.9258/120.6, 0.9290/130.4 | 0.9244–0.9308 (0.9274) |
| task1/mice2 | 151.7 | 148.9 | 0.9117/153.1, 0.9088/149.3, 0.9114/149.9, 0.9114/148.3, 0.9103/144.0 | 0.9078–0.9117 (0.9103) |
| task2/mice1 | 132.7 | 147.8 | 0.9223/153.9, 0.9276/150.7, 0.9239/150.1, 0.9237/151.4, 0.9268/133.1 | 0.9223–0.9281 (0.9251) |
| task2/mice2 | 134.0 | 123.1 | 0.9106/152.3, 0.9077/96.1, 0.9103/137.1, 0.9102/95.6, 0.9091/134.5 | 0.9067–0.9106 (0.9092) |
| task3/mice1 | 152.8 | 149.0 | 0.9287/152.5, 0.9338/149.9, 0.9301/150.1, 0.9301/149.2, 0.9332/143.3 | 0.9287–0.9343 (0.9315) |
| task3/mice2 | 147.7 | 147.5 | 0.9136/155.6, 0.9107/150.2, 0.9131/149.6, 0.9133/151.2, 0.9122/130.8 | 0.9097–0.9136 (0.9123) |

New-seed losses are consistent with seeds 0–4 (no collapsed/diverged seed;
all transform sources and target stats match the fixed Day-6 transforms).
Checkpoints/cell JSONs for seeds 0–4 were not overwritten or modified.

### 2. 10-seed manifest verification

`reports/day13_training_manifest.json` has 60 cell/seed entries, seeds
`[0..9]` for each of the 6 task×mouse cells, `epochs=90`,
`total_train_seconds=8586.6`, and `source_manifests` pointing to the Day-12
manifest plus the 6 Day-13 shard manifests. `verify_training_manifest` passed
with `errors=[]`, `checkpoint_hashes_verified=true` (all 60 checkpoint files
exist and their SHA-256 match the manifest). Manifest SHA-256
`e1326978fbf4f2a60caf7f7827b8e5f292efc6ad72c43d2190031fb65a21c793`.

### 3. Actual v3 runtime, gates and artifacts

Run: 174.5 s total on GPU 7. Stage timings: setup 0.3 s, Day-6 calibrated-score
gate 4.4 s, final transform parity gate 0.9 s, shift reuse 0.3 s, KRR cache
hits 0.8 s, T1 CNN candidate predictions 3.7 s (10-seed, newly computed),
T1 actual blocks 1.5 s, T2 adaptation+MBR 107.7 s (10 seeds × 2 mice),
T3 blocks+MBR 37.4 s (10-seed CNN 10.5/10.3 s + 8 blocks), pack+validation
17.5 s.

Gates all passed with max abs diff 0.0: Day-6 calibrated score reproduction
for all 6 cells; final target-transform parity across all 10 seeds and vs the
proxy checkpoint (T1/T3 all sessions; T2 sessions 1–3 + exact Day-6 averaged
transform metadata) for both mice. T2 shifts were fixed to the Day-12
label-free result (`mice1=(-1,0)`, `mice2=(0,-1)`) from
`reports/day12_t2_shift_search.json` (SHA-256 `2b8f5d0d…87c39`); no search was
rerun and no labels were used. The Day-12 shift report was preserved;
`reports/day13_t2_shift_search.json` records the reused policy/source and the
reused v2 shift-search diagnostics.

Submission archive: `outputs/actual_v3/kaggle_submission.zip`, size
**7,588,758 bytes**, SHA-256
`f548837e72ba95cbb33c00f7181201b51b69d8cc6a55248258f3d232bb777ca1`.
Diagnostics: `outputs/actual_v3/diagnostics.json` (105,037 bytes; mirror
`reports/day13_diagnostics.json`, SHA-256
`3184881527c2307bcf92524719e6380389df5ccbf9d08b5af4ba5364fe91fbf4`);
shift report SHA-256
`c649512e6712885ca9b5c950ae5b682c9c3c9c352ad7fb59c5da3fde88c3e352`;
comparison report SHA-256
`6c2aba982e1cb032275d662422b7c0954c319e48d6e5c602606f77a0f156214c`.

### 4. Validation (re-opened zip)

Basic `submission.validate_submission` and extended validation both **passed**:

- Archive contains exactly `submission.csv`; header `sample_id,prediction`;
  30,200 data rows / 30,201 lines; 30,200 unique IDs equal the expected test
  ID union (task counts 2,720 / 5,496 / 21,984; blocks 8/2/8).
- Every prediction decodes as valid 64×64 mode-L PNG, crisp binary `{0,255}`,
  equal to the packed prediction array.
- T1: all 8 blocks are exact permutations of 340 candidate `images_bin` glyphs.
- T2/T3: all decoded images are binarised official training pictures.
- Base64 payload lengths min 136 / max 576 / mean 400.17 / 98 distinct.
- `uploaded = false`; v2 archive unchanged (SHA-256
  `7b51217154fd4bd1879fcacfc9b584c64e36a17b46ddee757224c591cca66c27`).

### 5. v2 → v3 row agreement (`reports/day13_v2_v3_comparison.json`)

Overall **5,297 / 30,200 rows changed = 17.540%** (24,903 unchanged =
82.460%; payload-changed rows equal image-changed rows). By task:
T1 92/2,720 (3.382%), T2 879/5,496 (15.993%), T3 4,326/21,984 (19.678%).
By block:

| Block | Changed/rows | Fraction |
|---|---:|---:|
| task1/mice1/session1 | 0/340 | 0.000% |
| task1/mice1/session2 | 0/340 | 0.000% |
| task1/mice1/session3 | 31/340 | 9.118% |
| task1/mice1/session4 | 0/340 | 0.000% |
| task1/mice2/session1 | 13/340 | 3.824% |
| task1/mice2/session2 | 4/340 | 1.176% |
| task1/mice2/session3 | 25/340 | 7.353% |
| task1/mice2/session4 | 19/340 | 5.588% |
| task2/mice1/session5 | 321/2748 | 11.681% |
| task2/mice2/session5 | 558/2748 | 20.306% |
| task3/mice1/session1 | 593/2748 | 21.579% |
| task3/mice1/session2 | 528/2748 | 19.214% |
| task3/mice1/session3 | 582/2748 | 21.179% |
| task3/mice1/session4 | 509/2748 | 18.523% |
| task3/mice2/session1 | 523/2748 | 19.032% |
| task3/mice2/session2 | 539/2748 | 19.614% |
| task3/mice2/session3 | 553/2748 | 20.124% |
| task3/mice2/session4 | 499/2748 | 18.159% |

T1 blocks remain valid 340/340 candidate permutations despite row changes
(31/92 changed rows in the T1 blocks that moved). Changes are moderate and
plausible for adding 5 new seeds to a full-data ensemble; no collapse.

### 6. Predicted-class distributions and v2 vs v3 diagnostics

`comparison_vs_v2_diagnostics` in the v3 diagnostics matches all 18 blocks;
calibration b means are identical to v2 (frozen Day-6 params unchanged).
T1 margins changed slightly with the 10-seed CNN; T2/T3 unique classes and
class entropies remain close to v2 with no collapse:

| Block | Unique v3 / v2 | Class entropy v3 / v2 | Top class v3 (count) / v2 (count) | T1 margin mean v3 / v2 | Sinkhorn iters v3 / v2 |
|---|---|---:|---|---:|---:|
| task1/mice1/session1 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.2195 / 0.2206 | - |
| task1/mice1/session2 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.2949 / 0.2898 | - |
| task1/mice1/session3 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.1672 / 0.1654 | - |
| task1/mice1/session4 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.2012 / 0.2015 | - |
| task1/mice2/session1 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.0493 / 0.0493 | - |
| task1/mice2/session2 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.0854 / 0.0856 | - |
| task1/mice2/session3 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.0740 / 0.0736 | - |
| task1/mice2/session4 | 340 / 340 | perm / perm | 0 (1) / 0 (1) | 0.0960 / 0.0963 | - |
| task2/mice1/session5 | 2338 / 2329 | 7.7081 / 7.7029 | 284 (4) / 18 (3) | - | 500 / 500 |
| task2/mice2/session5 | 2137 / 2147 | 7.5940 / 7.5994 | 2462 (5) / 2462 (6) | - | 500 / 500 |
| task3/mice1/session1 | 2359 / 2354 | 7.7207 / 7.7183 | 404 (3) / 511 (3) | - | 500 / 500 |
| task3/mice1/session2 | 2343 / 2363 | 7.7128 / 7.7236 | 382 (3) / 1110 (3) | - | 500 / 500 |
| task3/mice1/session3 | 2324 / 2331 | 7.7028 / 7.7069 | 8 (3) / 420 (3) | - | 500 / 500 |
| task3/mice1/session4 | 2305 / 2318 | 7.6925 / 7.6994 | 170 (3) / 114 (3) | - | 500 / 500 |
| task3/mice2/session1 | 2131 / 2136 | 7.5962 / 7.5974 | 2462 (5) / 2462 (5) | - | 423 / 433 |
| task3/mice2/session2 | 2250 / 2234 | 7.6634 / 7.6548 | 78 (3) / 78 (3) | - | 500 / 500 |
| task3/mice2/session3 | 2251 / 2248 | 7.6639 / 7.6620 | 24 (3) / 1490 (4) | - | 500 / 500 |
| task3/mice2/session4 | 2271 / 2298 | 7.6736 / 7.6889 | 0 (3) / 0 (3) | - | 500 / 500 |

T2 session-5 adaptation with 10 seeds (all 10 seed models' slots trained each
round; ensemble mean over all 10 seeds after each round):

| Mouse | n seeds v3 / v2 | Slot4 init (mean of slots 0–3 per seed) | Initial posterior v3 / v2 | Round history MSE, mu-delta v3 / v2 |
|---|---|---|---|---|
| mice1 | 10 / 5 | per-seed; ensemble of 10 | 97 iters, entropy 6.3324, row max 0.04489 / 95, 6.3323, 0.04483 | (0.0155, 0.5004)→(0.0108, 0.2973) / (0.0155, 0.4988)→(0.0108, 0.2967) |
| mice2 | 10 / 5 | per-seed; ensemble of 10 | 42 iters, entropy 6.8209, row max 0.01560 / 41, 6.8153, 0.01571 | (0.0274, 0.5514)→(0.0156, 0.3903) / (0.0273, 0.5502)→(0.0156, 0.3899) |

`seed_seeds=[0,1,2,3,4,5,6,7,8,9]` and
`seed_slots_trained_per_round=[10,10]` are recorded per mouse in
`t2_session5_adaptation`; v3 fits/adapts the new slot for every seed from its
full-data checkpoint and averages predictions across all 10 adapted seeds.

### 7. Reproducibility gates and tests

- Day-6 calibrated input gate: per-block calibration score reproduction max
  abs diff **0.0** for all six cells (v2/v3 calibration parameters unchanged).
- Final target-transform parity: max abs diff **0.0** across all 10 final
  seeds and vs proxy seed 0 for T1/T3 all sessions and T2 sessions 1–3;
  T2 `day6_mean_avg/std_avg` metadata parity vs proxy averaged transform
  **0.0**.
- Day-11 v1 baseline gate (`run_actual_v1.py` unchanged, temp output dir,
  91.3 s on GPU 1): reproduced Day-11 archive SHA-256
  `06cea3a81c3555911276d9c00121fa1dadba0cddc441c8a5aff3736ed6fb53b0`
  (equal to both Day-11 archive and untouched `outputs/actual_v1/`), and
  diagnostics fields `counts`, `model`, `reproducibility_gates`,
  `t1_proxy_per_block_diagnostic`, `actual_blocks`, `t2_session5_adaptation`,
  `uploaded` equal Day-11 diagnostics after stripping timing fields.
- Full test suite: **141 tests pass in 58.945 s** with cached GPU tests
  (`reports/day13_logs/tests_all.log`), including all 9 new Day-13 tests
  (`tests/test_day13.py`).

## Approximations and warnings

- **Full-data ensembles cannot have honest local/OCV validation:** all 60 CNN
  models (and full-data KRR refits) use all available training labels; no
  held-out validation labels remain, so supervised proxy/holdout/OCV accuracy
  is not an honest estimate of hidden-test score. Validation here is limited
  to structural/parity gates, finite/decreasing training curves, invariant
  tests, archive validation and sanity comparison with v1/v2.
- T2 glyph shifts are **fixed/reused** from the Day-12 5-seed label-free
  search — `mice1 (-1,0)`, `mice2 (0,-1)` — and were not re-searched with the
  10-seed ensemble (clean seed-only v2→v3 comparison). No labels were used;
  no per-shift OCF/top-1 exists.
- T1/T3/T2 use frozen Day-6 calibration parameters unchanged (no re-tuning on
  full training data); T2 uses the exact Day-6 averaged sessions1–3 transform
  for actual session-5 `y`/calibration and a per-session Day-3-recipe
  session-4 slot target transform (Day-12 convention).
- T2 slot4 is initialised per seed to the mean of that seed's trained slots
  0–3; only new slot `dC,dM,gain,bias` are trained; all 10 seed predictions
  are averaged after each round. T2/T3 MBR uses the cached fast 2748×2748
  contour-proxy overlap utility (Spearman 0.7238 vs exact OCF), not exact OCF.
- Only idle GPUs 1 and 7 were used (three cell-training shards each), then
  GPU 7/1 for inference/validation; other users' GPU processes were untouched.
- v3 archive/diagnostics are on disk and validated but **not uploaded**; v2
  archive and all earlier outputs remain untouched for when quota permits.
