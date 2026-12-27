# SiClink Day-4 report — KRR+CNN likelihood fusion and CNN seed ensemble

Date: 2026-12-19 (node03). Work is in `/work/2026/guotianhang/siclink/siclink_lab`;
`data/` and `baseline/` were not modified. Nothing was uploaded. Checkpoints and
score-matrix caches live under `runs/` (git-ignored); JSON results and logs are
under `reports/`.

## Summary (actual results)

| Method | T1 | T2 | T3 | **Equal-weight 3-task mean** | vs KRR 44.8046 |
|---|---:|---:|---:|---:|---:|
| Day-2 KRR Hungarian | 87.1994 | 29.2361 | 17.9783 | **44.8046** | — |
| CNN seed0 Hungarian (no TTA) | 85.9707 | 26.4252 | 17.7744 | 43.3901 | −1.4145 |
| CNN seed0 + 9-shift TTA | 86.7330 | 27.0384 | 17.8935 | 43.8883 | −0.9163 |
| CNN seed1 Hungarian (no TTA) | 87.5020 | 26.5096 | 17.8599 | 43.9572 | −0.8474 |
| CNN seed2 Hungarian (no TTA) | 86.5114 | 25.9273 | 17.7422 | 43.3937 | −1.4109 |
| CNN seed1 + TTA | 87.6223 | 26.6966 | 17.8231 | 44.0473 | −0.7573 |
| CNN seed2 + TTA | 87.7297 | 26.0213 | 17.7978 | 43.8496 | −0.9550 |
| CNN seed ensemble (seeds 0+1+2, no TTA) | 88.8487 | 28.1113 | 18.2313 | **45.0638** | **+0.2592** |
| CNN seed ensemble + TTA | 90.0711 | 28.3869 | 18.1718 | **45.5433** | **+0.7387** |
| **KRR + CNN seed0+TTA, global α=1.0** | 92.4593 | 30.7826 | 18.9862 | **47.4094** | **+2.6048** |
| **KRR + CNN seed-ensemble+TTA, global α=1.0** | 92.6013 | 31.0145 | 19.0292 | **47.5484** | **+2.7438 (+6.12%)** |

**Verdict:** yes — we finally beat the Day-2 KRR proxy mean **44.8046**:
score-level fusion reaches **47.4094** with the single seed0 CNN+TTA
(+2.6048) and **47.5484** with the 3-seed CNN ensemble+TTA (+2.7438, +6.12%).
The CNN seed ensemble+TTA alone also beats KRR (45.5433, +0.7387), and even the
no-TTA seed ensemble beats it slightly (45.0638, +0.2592). At the best global
α=1.0 for the seed-ensemble fusion, **all six proxy cells** improve over KRR.

## What was implemented

| Area | Files | Notes |
|---|---|---|
| Score-matrix pathway | `krr.py`, `scripts/run_cnn_cv.py`, `scores.py` | Added optional `score_sink` dict and `compute_ocf=False` to `run_krr_cv` and `run_cnn_cv`; raw float64 score matrices are captured in the existing `record(...)` call before z-scoring/decoding. Models, targets, predictions, and likelihoods are untouched. `scores.py` holds canonical alignment metadata, validation, and `.npz` cell stores. |
| Export CLI | `scripts/export_scores.py` | Builds KRR stores (all tasks/mice in one process) or CNN stores from saved checkpoints (per task/mouse/seed/TTA radius); `--skip-existing` supported. |
| Fusion / ensemble module | `fusion.py` | `fuse_score_matrices` = `zrow(KRR) + α zrow(CNN)`; `fuse_evidence` for already-standardized evidence; `fuse_raw_likelihoods` for the raw-LL variant; `ensemble_cnn_scores` = mean over seeds of per-block `zrow(score)`; `ensemble_cnn_store`, `zscore_store`; `evaluate_store` decodes each block with `zrow` + Hungarian and scores official OCF; global α grid + exploratory per-cell oracle. |
| Fusion CLI | `scripts/fuse_scores.py` | Evaluates one CNN store, a multi-directory seed ensemble, or a KRR+CNN α grid (`--fusion zrow` primary, `--fusion raw` optional). |
| Tests | `tests/test_fusion.py` | Added 11 tests: canonical T1/T2/T3 layout & manifest ordering; saved-store validation; save/load roundtrip; shape/finite checks; α=0 identity and linearity; monotone fusion margin/decode switch; deterministic seed ensemble (exact repeat, permutation-invariant to 1e-12, single-seed identity, shape/key errors); ensemble-store fusion; oracle helper; plus cache-dependent alignment and T1 baseline-reproduction tests (skipped if `runs/scores/` absent). Prior 37 tests pass → **48 tests total**. |
| Results / logs | `reports/cv_cnn_seed1.json`, `reports/cv_cnn_seed2.json`, `reports/eval_cnn_seed*.json`, `reports/fusion_krr_cnn_seed0_tta.json`, `reports/fusion_krr_cnn_seed_ens_tta.json`, `reports/fusion_raw_krr_cnn_seed0_tta.json`, `reports/day4_logs/`, `reports/run_tests_day4.log`, `reports/DAY4.md` | Exact measured outputs. New checkpoints: `runs/cnn_*_seed{1,2}_ep90.pt`; score caches: `runs/scores/<variant>/task*_mice*.npz` (not committed). |

Python: `/home/2026/guotianhang/venvs/RL/bin/python`. `OMP_NUM_THREADS=4
OPENBLAS_NUM_THREADS=4`; GPUs 2–7 were free and used (`CUDA_VISIBLE_DEVICES`
per process); GPUs 0–1 were occupied by other users and were not touched.

## Score-matrix alignment, sign and definitions

- Raw score matrix orientation: `scores[row_sample, col_candidate]`, raw
  gain-invariant reliability-weighted Poisson log-likelihood from
  `krr.poisson_ll(x, mu, weights)`. **Higher is better**; decode with
  `zrow(S)` (subtract row mean, divide by row std + 1e-9) and
  `linear_sum_assignment(-zrow(S))`, matching Days 2–3.
- **T1:** rows and columns are the 340 held-out pictures in manifest order
  (the split builder sorts `heldout_pictures` ascending; asserted in
  `block_layout`), so both row targets and candidate columns are `heldout`.
- **T2:** 2748×2748; rows are the 4-repeat validation groups in picture order
  0..2747, columns are candidate pictures 0..2747.
- **T3:** four independent 2748×2748 blocks per mouse (session1..4), picture
  order 0..2747; each block is z-scored and Hungarian-decoded independently,
  and per-(task, mouse) OCF pools the 4 blocks (10992 rows).
- **Single-model fusion:** `S(α) = zrow(KRR) + α * zrow(CNN)`.
- **Seed ensemble evidence:** `E_seed = mean_s zrow(CNN_s)` computed per block
  over the same cell; `ensemble_cnn_scores` documents this. CNN-only ensemble
  evaluation decodes `zrow(E_seed)`. **Ensemble fusion** is
  `S_ens(α) = zrow(KRR) + α * E_seed` (the averaged evidence is already
  row-standardized, so it is not re-z-scored); decoding then applies the usual
  `zrow(S_ens)`.
- **Response-level equivalent:** not directly straightforward — KRR predicts
  6-window counts with windows `[40,60,80,100,130,170,250]` ms and log-count
  targets, while the CNN predicts 5×42 ms `[40,82,124,166,208,250]` ms
  Anscombe z-scored counts; there is no shared response grid without remapping
  counts across windows. As a cheap likelihood-level alternative we tested
  unnormalized `S(α) = KRR_raw + α * CNN_raw` on seed0+TTA (below): best
  sampled α=0.25 gave 47.2269, slightly below the zrow fusion 47.4094, so
  row standardization helps. Score-level zrow fusion remains the primary
  deliverable.

## Commands and actual results

### 1. Sanity gate: save/load matrices → zrow + Hungarian → official OCF

Exports (logs in `reports/day4_logs/`):

```bash
# KRR all six cells, 54.5 s, no OCF:
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  $PY -m siclink_lab.scripts.export_scores --model krr \
  --out-dir siclink_lab/runs/scores

# CNN seed0 no-TTA / TTA, six cells each (one process per cell on GPUs 2-7):
$PY -m siclink_lab.scripts.export_scores --model cnn \
  --tasks TASK --mice MOUSE --seed 0 --tta-radius TTA \
  --out-dir siclink_lab/runs/scores
```

Per-cell CNN export time was 7.2–18.3 s (T1 ~7–12 s, T2 ~12–13 s, T3
~15–18 s); seeds 1–2 exports were 6.0–16.3 s per cell. Evaluating each store
from disk with `fusion.evaluate_store` (zrow + Hungarian + official OCF,
`cuda:0` on GPU 2) took 62.0 s (KRR), 60.9 s (CNN seed0 no-TTA), 60.3 s
(CNN seed0 TTA) and **reproduced every cell exactly to 4 decimals**:

| Cell | KRR saved-matrix / JSON | CNN seed0 no-TTA saved / JSON | CNN seed0 TTA saved / JSON |
|---|---:|---:|---:|
| T1 mice1 | 96.9138 / 96.9138 | 96.8839 / 96.8839 | 96.9304 / 96.9304 |
| T1 mice2 | 77.4849 / 77.4849 | 75.0574 / 75.0574 | 76.5355 / 76.5355 |
| T2 mice1 | 34.5649 / 34.5649 | 32.8368 / 32.8368 | 33.6553 / 33.6553 |
| T2 mice2 | 23.9072 / 23.9072 | 20.0136 / 20.0136 | 20.4214 / 20.4214 |
| T3 mice1 | 19.3468 / 19.3468 | 18.8699 / 18.8699 | 19.0090 / 19.0090 |
| T3 mice2 | 16.6099 / 16.6099 | 16.6790 / 16.6790 | 16.7780 / 16.7780 |
| **3-task mean** | **44.8046** | **43.3901** | **43.8883** |

### 2. Fusion: global α grid KRR + CNN seed0-TTA

Command pattern (one α per process, two waves of 6/2 on free GPUs 2–7, then
merged; the same CLI also accepts all `--alphas` in one process):

```bash
$PY -m siclink_lab.scripts.fuse_scores \
  --krr-dir siclink_lab/runs/scores/krr \
  --cnn-dir siclink_lab/runs/scores/cnn_seed0_tta1 \
  --alphas 0 0.1 0.25 0.5 0.75 1 1.5 2 \
  --out siclink_lab/reports/fusion_krr_cnn_seed0_tta.json
```

Each α evaluation took 72.0–82.8 s (loading cached matrices + decoding + OCF);
two parallel waves took roughly 2.5 min wall on GPUs 2–7. Full per-cell table:

| α | T1 m1 | T1 m2 | T2 m1 | T2 m2 | T3 m1 | T3 m2 | T1 | T2 | T3 | **3-task mean** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96.9138 | 77.4849 | 34.5649 | 23.9072 | 19.3468 | 16.6099 | 87.1994 | 29.2361 | 17.9783 | **44.8046** |
| 0.1 | 99.3175 | 79.0671 | 35.5189 | 24.5419 | 19.7890 | 16.9423 | 89.1923 | 30.0304 | 18.3656 | **45.8628** |
| 0.25 | 99.3175 | 80.5313 | 36.2443 | 24.7324 | 19.9423 | 17.2417 | 89.9244 | 30.4883 | 18.5920 | **46.3349** |
| 0.5 | 99.3175 | 83.2049 | 37.4543 | 24.2962 | 20.3670 | 17.4589 | 91.2612 | 30.8752 | 18.9130 | **47.0165** |
| 0.75 | 99.3175 | 84.8948 | 37.5688 | 24.1509 | 20.5048 | 17.3538 | 92.1062 | 30.8598 | 18.9293 | **47.2984** |
| **1** | 99.3175 | 85.6010 | 37.7632 | 23.8019 | 20.5019 | 17.4706 | 92.4593 | 30.7826 | 18.9862 | **47.4094** |
| 1.5 | 99.2654 | 85.1058 | 37.2964 | 22.8813 | 20.5653 | 17.5793 | 92.1856 | 30.0889 | 19.0723 | **47.1156** |
| 2 | 98.8857 | 85.1058 | 37.2634 | 22.6916 | 20.4685 | 17.3864 | 91.9958 | 29.9775 | 18.9275 | **46.9669** |

- **Best global α (honest, same α for every cell): α = 1.0, 3-task mean
  = 47.4094**, improving over KRR 44.8046 by **+2.6048**.
- Clearly marked **oracle/exploratory** per-cell best α:
  T1 m1 α=0.1 (99.3175), T1 m2 α=1.0 (85.6010), T2 m1 α=1.0 (37.7632),
  T2 m2 α=0.25 (24.7324), T3 m1 α=1.5 (20.5653), T3 m2 α=1.5 (17.5793);
  oracle task means 92.4593 / 31.2478 / 19.0723 → oracle mean 47.5931.
  This is not a fair single model (it tunes α on the proxy cells).
- Fusion improves the near-perfect T1 cells strongly too (T1 m1 96.9138 →
  99.3175; T1 m2 77.4849 → 85.6010), so the optional "T2/T3-only" or no-TTA
  variant was not needed. At α=1 only T2 mice2 is marginally below KRR
  (23.8019 vs 23.9072); the other five cells improve.
- **Raw-likelihood variant** (`--fusion raw`, seed0+TTA, full same grid,
  61.6–70.9 s/eval, two waves ~2.2 min wall): best α=0.25 →
  T1 92.0242, T2 30.8618, T3 18.7947, **mean 47.2269** (+2.4223 over KRR);
  results in `reports/fusion_raw_krr_cnn_seed0_tta.json`. It is slightly worse
  than zrow fusion; α=0.5 was 47.2214 and α=1.0 46.9324.

### 3. Multi-seed CNN training (seeds 1 and 2, all six cells)

Seeds 1 and 2 were trained with the exact Day-3 configuration/CLI: 90 epochs,
batch 64, lr 3e-3, weight decay 1e-4, L1 1e-3, session pull 3.0, ±1 px shift
augmentation, existing splits and checkpoints to `runs/`. Each seed was run as
one process per cell concurrently on GPUs 2–7 (`CUDA_VISIBLE_DEVICES` 2..7),
with OCF evaluation included in the training CLI.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  $PY -m siclink_lab.scripts.run_cnn_cv --device cuda:0 \
  --tasks task3 --mice mice1 --epochs 90 --seed 1 \
  --out siclink_lab/runs/cell_task3_mice1_seed1.json --run-dir siclink_lab/runs
```

Timings from the cell JSONs (`train_seconds` / total including prep+eval+OCF):

| Cell | Seed1 train / total | Seed2 train / total |
|---|---:|---:|
| T1 mice1 | 106.5 / 112.7 s | 103.8 / 110.0 s |
| T1 mice2 | 105.8 / 109.9 s | 107.2 / 111.2 s |
| T2 mice1 | 107.8 / 121.5 s | 109.3 / 123.3 s |
| T2 mice2 | 109.5 / 124.6 s | 95.8 / 111.3 s |
| T3 mice1 | 120.4 / 162.7 s | 120.4 / 162.4 s |
| T3 mice2 | 120.2 / 161.2 s | 87.6 / 128.5 s |

Parallel wall time was one wave per seed, ~2.8 min for seed 1 and ~2.7 min
for seed 2 (slowest cell totals 162.7 s / 162.4 s). Merged JSONs:
`reports/cv_cnn_seed1.json` (43.9572 no-TTA) and `reports/cv_cnn_seed2.json`
(43.3937 no-TTA). All 12 new checkpoints are under `runs/`
(`cnn_<task>_<mouse>_seed{1,2}_ep90.pt`).

### 4. Seed ensemble and seed-ensemble+TTA

Exported score stores for seeds 1–2 no-TTA and TTA (same per-cell export CLI,
6.0–16.3 s per cell; four waves of six parallel jobs). Evaluations (official OCF,
all four in parallel on GPUs 2–5; 64.5–79.4 s each):

```bash
$PY -m siclink_lab.scripts.fuse_scores \
  --cnn-dir siclink_lab/runs/scores/cnn_seed0_tta1 \
           siclink_lab/runs/scores/cnn_seed1_tta1 \
           siclink_lab/runs/scores/cnn_seed2_tta1 \
  --out siclink_lab/reports/eval_cnn_seed_ens_tta.json
```

| Store | T1 | T2 | T3 | 3-task mean |
|---|---:|---:|---:|---:|
| CNN seed0 no-TTA (`cv_cnn.json`) | 85.9707 | 26.4252 | 17.7744 | 43.3901 |
| CNN seed1 no-TTA (`cv_cnn_seed1.json`) | 87.5020 | 26.5096 | 17.8599 | 43.9572 |
| CNN seed2 no-TTA (`cv_cnn_seed2.json`) | 86.5114 | 25.9273 | 17.7422 | 43.3937 |
| CNN seed0 + TTA (`cv_cnn_tta.json`) | 86.7330 | 27.0384 | 17.8935 | 43.8883 |
| CNN seed1 + TTA (`eval_cnn_seed1_tta1.json`) | 87.6223 | 26.6966 | 17.8231 | 44.0473 |
| CNN seed2 + TTA (`eval_cnn_seed2_tta1.json`) | 87.7297 | 26.0213 | 17.7978 | 43.8496 |
| **Seed ensemble no-TTA** (`eval_cnn_seed_ens.json`) | 88.8487 | 28.1113 | 18.2313 | **45.0638** |
| **Seed ensemble + TTA** (`eval_cnn_seed_ens_tta.json`) | 90.0711 | 28.3869 | 18.1718 | **45.5433** |

Seed variance is real (no-TTA seed range 43.39–43.96) and averaging the
per-seed z-scored matrices helps every task; TTA adds a further +0.48.

### 5. Fused KRR + CNN seed-ensemble+TTA

Global α grid using the same 8 α values (one α per process on GPUs 2–7, two
waves; 66.9–97.2 s per α, ~2.5 min wall; final JSON
`reports/fusion_krr_cnn_seed_ens_tta.json`):

| α | T1 m1 | T1 m2 | T2 m1 | T2 m2 | T3 m1 | T3 m2 | T1 | T2 | T3 | **3-task mean** |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 96.9138 | 77.4849 | 34.5649 | 23.9072 | 19.3468 | 16.6099 | 87.1994 | 29.2361 | 17.9783 | **44.8046** |
| 0.1 | 99.3175 | 79.0671 | 35.5866 | 24.4569 | 19.7240 | 16.9304 | 89.1923 | 30.0217 | 18.3272 | **45.8471** |
| 0.25 | 99.3175 | 82.3507 | 36.7669 | 24.9238 | 19.9799 | 17.3403 | 90.8341 | 30.8453 | 18.6601 | **46.7799** |
| 0.5 | 99.3175 | 85.1690 | 37.5292 | 24.7261 | 20.3217 | 17.4406 | 92.2433 | 31.1276 | 18.8812 | **47.4174** |
| 0.75 | 99.3175 | 84.5442 | 37.6659 | 24.6516 | 20.5120 | 17.5334 | 91.9309 | 31.1587 | 19.0227 | **47.3708** |
| **1** | 99.3175 | 85.8851 | 37.7650 | 24.2641 | 20.4613 | 17.5971 | 92.6013 | 31.0145 | 19.0292 | **47.5484** |
| 1.5 | 98.9634 | 86.6743 | 37.4896 | 23.7502 | 20.4668 | 17.5716 | 92.8188 | 30.6199 | 19.0192 | **47.4860** |
| 2 | 99.2654 | 86.5556 | 37.0340 | 23.7693 | 20.3382 | 17.6106 | 92.9105 | 30.4017 | 18.9744 | **47.4289** |

- **Best global α = 1.0, 3-task mean = 47.5484**, +2.7438 over KRR 44.8046
  and +2.0051 over CNN seed-ensemble+TTA alone. All six cells improve over
  KRR at this α (T1 m1 99.3175, T1 m2 85.8851, T2 m1 37.7650, T2 m2 24.2641,
  T3 m1 20.4613, T3 m2 17.5971).
- Exploratory oracle per-cell α: T1 m1 0.1 (99.3175), T1 m2 1.5 (86.6743),
  T2 m1 1.0 (37.7650), T2 m2 0.25 (24.9238), T3 m1 0.75 (20.5120),
  T3 m2 2.0 (17.6106) → task means 92.9959 / 31.3444 / 19.0613, oracle mean
  47.8005 (not a fair single model).

### 6. Unit tests

```bash
cd /work/2026/guotianhang/siclink
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=2 \
  SICLINK_TEST_DEVICE=cuda:0 $PY -m unittest discover -s siclink_lab/tests -t . -v \
  2>&1 | tee siclink_lab/reports/run_tests_day4.log
```

Result: **48 tests passed in 14.200 s** (37 prior + 11 new; the two cache-based
baseline-reproduction/alignment tests ran against `runs/scores/` here and are
skipped on a clean checkout; with the default CPU device those two took ~147 s
total in an earlier run). Log: `reports/run_tests_day4.log`.

## Decisions, pitfalls and limitations

- **Sign/order**: raw scores are log-likelihoods where higher is better; fusion
  adds row-standardized matrices; Hungarian maximizes via `-zrow(S)`. No sign
  flips or transposes were needed; T1 manifest order is sorted and verified.
- **Refactor safety**: the score-sink hook sits inside the existing `record`
  function before the existing `zrow`/decode/OCF logic. With
  `compute_ocf=False` only the OCF scoring call is skipped; the exact
  4-decimal reproduction of all 18 single-model cells from cached matrices
  confirms model/prediction parity.
- **Median/memory**: score stores are float64 (T3 per mouse 4×~60 MB, full
  KRR/CNN variant ~605 MB; all seeded variants total several GB under
  `runs/scores/`, git-ignored). Exporting matrices without OCF took 54.5 s for
  all KRR cells; CNN exports 6–18 s per cell.
- **Raw fusion multi-seed CLI restriction**: `--fusion raw` requires one CNN
  directory (raw matrices are not combined with the z-scored seed ensemble by
  design). An initial raw grid launch with three CNN dirs failed cleanly with
  "raw fusion requires one CNN dir"; reran the raw grid for seed0+TTA only,
  which is what is reported. This is not a model failure.
- **Orchestration note**: one early export shell command accidentally
  backgrounded the whole `cd && mkdir && ...` list, so the CNN logs directory
  was not ready before the loop; rerunning the CNN export wave cleanly after
  `mkdir -p` fixed it (no code change needed).
- **No response-level averaging** implemented because the two encoders predict
  different temporal window definitions (6 vs 5 bins) and target transforms;
  the cheap unnormalized likelihood-sum variant is reported instead.
- **Proxy-only / no upload**: all numbers are on the existing seed-0 proxy
  splits (T1 pseudo-samples, T2 session-4 proxy, T3 held-out rows); global α=1
  was selected on these proxies and could be optimistic for real test data.
  T2 still uses unsupervised session-4 mean gain calibration for both models.
  No test-set predictions or submission were produced, and nothing was
  uploaded.
